"""Thread-safe live bookmark (chapter marker) storage for recordings."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def format_mmss(seconds: float) -> str:
    """Format elapsed seconds as [MM:SS] (or [HH:MM:SS] when >= 1 hour)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


class BookmarkItem(BaseModel):
    """A timestamped live marker added during recording."""

    id: str = Field(..., min_length=1)
    job_id: str = Field(..., min_length=1)
    timestamp_sec: float = Field(..., ge=0.0)
    timestamp_str: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1, max_length=64)
    note: str = Field(default="", max_length=500)
    source: Literal["desktop", "remote"] = "desktop"
    created_at: str = Field(..., min_length=1)


class BookmarkStore:
    """Persists per-job live bookmarks into workspace_data/recordings/{job_id}/bookmarks.json."""

    def __init__(self, recordings_root: Path | str) -> None:
        self.recordings_root = Path(recordings_root)
        self._lock = threading.RLock()

    def bookmarks_path(self, job_id: str) -> Path:
        """Return the bookmarks.json path for a given job_id."""
        safe_id = Path(job_id).name
        return self.recordings_root / safe_id / "bookmarks.json"

    def list_bookmarks(self, job_id: str) -> list[BookmarkItem]:
        """Read all bookmarks for a job, returning an empty list if none exist."""
        path = self.bookmarks_path(job_id)
        with self._lock:
            if not path.exists():
                return []
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return []
            if not isinstance(raw, list):
                return []
            items: list[BookmarkItem] = []
            for entry in raw:
                try:
                    items.append(BookmarkItem.model_validate(entry))
                except Exception:
                    continue
            return items

    def add_bookmark(
        self,
        *,
        job_id: str,
        timestamp_sec: float,
        label: str,
        note: str = "",
        source: Literal["desktop", "remote"] = "desktop",
    ) -> BookmarkItem:
        """Append a bookmark to recordings/{job_id}/bookmarks.json atomically."""
        cleaned_label = label.strip() or "Önemli An"
        cleaned_note = note.strip()
        ts = round(max(0.0, float(timestamp_sec)), 2)

        item = BookmarkItem(
            id=f"bm_{uuid.uuid4().hex[:10]}",
            job_id=job_id,
            timestamp_sec=ts,
            timestamp_str=format_mmss(ts),
            label=cleaned_label,
            note=cleaned_note,
            source=source,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        path = self.bookmarks_path(job_id)
        with self._lock:
            existing = self.list_bookmarks(job_id)
            existing.append(item)
            path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(
                [b.model_dump() for b in existing],
                ensure_ascii=False,
                indent=2,
            )
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(serialized, encoding="utf-8")
            tmp_path.replace(path)

        return item


def load_job_bookmarks(recordings_root: Path | str, job_id: str) -> list[dict]:
    """Convenience reader returning raw dicts for MCP/analysis consumers."""
    store = BookmarkStore(recordings_root)
    return [b.model_dump() for b in store.list_bookmarks(job_id)]
