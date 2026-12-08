"""SQLite-backed persistent job store for MeetingCore."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.queue.models import Job, JobStatus, SourceType

_UNSET: Any = object()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """Thread-safe SQLite persistence layer for meeting jobs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS jobs (
                            id TEXT PRIMARY KEY,
                            title TEXT NOT NULL,
                            source_type TEXT NOT NULL,
                            status TEXT NOT NULL,
                            audio_dir TEXT,
                            mic_path TEXT,
                            loopback_path TEXT,
                            merged_path TEXT,
                            duration_sec REAL NOT NULL DEFAULT 0.0,
                            progress INTEGER NOT NULL DEFAULT 0,
                            error_message TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_jobs_status_created
                        ON jobs (status, created_at)
                        """
                    )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            title=row["title"],
            source_type=row["source_type"],
            status=JobStatus(row["status"]),
            audio_dir=row["audio_dir"],
            mic_path=row["mic_path"],
            loopback_path=row["loopback_path"],
            merged_path=row["merged_path"],
            duration_sec=float(row["duration_sec"]),
            progress=int(row["progress"]),
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_job(
        self,
        *,
        title: str,
        source_type: SourceType,
        status: JobStatus = JobStatus.QUEUED,
        job_id: str | None = None,
        audio_dir: str | None = None,
        mic_path: str | None = None,
        loopback_path: str | None = None,
        merged_path: str | None = None,
        duration_sec: float = 0.0,
        progress: int = 0,
        error_message: str | None = None,
    ) -> Job:
        """Insert a new job row and return the persisted Job."""
        now = _utc_now()
        assigned_id = job_id or f"job_{uuid.uuid4().hex[:12]}"
        job = Job(
            id=assigned_id,
            title=title,
            source_type=source_type,
            status=status,
            audio_dir=audio_dir,
            mic_path=mic_path,
            loopback_path=loopback_path,
            merged_path=merged_path,
            duration_sec=duration_sec,
            progress=max(0, min(100, progress)),
            error_message=error_message,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            id, title, source_type, status, audio_dir,
                            mic_path, loopback_path, merged_path,
                            duration_sec, progress, error_message,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job.id,
                            job.title,
                            job.source_type,
                            job.status.value,
                            job.audio_dir,
                            job.mic_path,
                            job.loopback_path,
                            job.merged_path,
                            job.duration_sec,
                            job.progress,
                            job.error_message,
                            job.created_at,
                            job.updated_at,
                        ),
                    )
        return job

    def get_job(self, job_id: str) -> Job | None:
        """Fetch a single job by ID."""
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE id = ?",
                    (job_id,),
                ).fetchone()
                return self._row_to_job(row) if row is not None else None

    def list_jobs(self, status: JobStatus | None = None) -> list[Job]:
        """List jobs ordered newest first, optionally filtered by status."""
        with self._lock:
            with closing(self._connect()) as conn:
                if status is not None:
                    rows = conn.execute(
                        "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC",
                        (status.value,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM jobs ORDER BY created_at DESC"
                    ).fetchall()
                return [self._row_to_job(row) for row in rows]

    def update_job(
        self,
        job_id: str,
        *,
        title: str | Any = _UNSET,
        status: JobStatus | Any = _UNSET,
        audio_dir: str | None | Any = _UNSET,
        mic_path: str | None | Any = _UNSET,
        loopback_path: str | None | Any = _UNSET,
        merged_path: str | None | Any = _UNSET,
        duration_sec: float | Any = _UNSET,
        progress: int | Any = _UNSET,
        error_message: str | None | Any = _UNSET,
    ) -> Job | None:
        """Update selected fields on a job and refresh updated_at."""
        updates: list[str] = []
        values: list[Any] = []

        field_map: list[tuple[str, Any]] = [
            ("title", title),
            ("status", status.value if isinstance(status, JobStatus) else status),
            ("audio_dir", audio_dir),
            ("mic_path", mic_path),
            ("loopback_path", loopback_path),
            ("merged_path", merged_path),
            ("duration_sec", duration_sec),
            (
                "progress",
                max(0, min(100, int(progress))) if progress is not _UNSET else _UNSET,
            ),
            ("error_message", error_message),
        ]

        for col, val in field_map:
            if val is not _UNSET:
                updates.append(f"{col} = ?")
                values.append(val)

        if not updates:
            return self.get_job(job_id)

        updates.append("updated_at = ?")
        values.append(_utc_now())
        values.append(job_id)

        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        f"UPDATE jobs SET {', '.join(updates)} WHERE id = ?",
                        values,
                    )
                row = conn.execute(
                    "SELECT * FROM jobs WHERE id = ?",
                    (job_id,),
                ).fetchone()
                return self._row_to_job(row) if row is not None else None

    def delete_job(self, job_id: str) -> bool:
        """Remove a job record from SQLite (raw audio files are left untouched)."""
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    cursor = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                    return cursor.rowcount > 0

    def claim_next_queued_job(self) -> Job | None:
        """Atomically transition the oldest QUEUED job into PROCESSING_AUDIO."""
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    row = conn.execute(
                        """
                        SELECT * FROM jobs
                        WHERE status = ?
                        ORDER BY created_at ASC
                        LIMIT 1
                        """,
                        (JobStatus.QUEUED.value,),
                    ).fetchone()
                    if row is None:
                        return None
                    now = _utc_now()
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = ?, progress = 0, error_message = NULL, updated_at = ?
                        WHERE id = ? AND status = ?
                        """,
                        (
                            JobStatus.PROCESSING_AUDIO.value,
                            now,
                            row["id"],
                            JobStatus.QUEUED.value,
                        ),
                    )
                    updated = conn.execute(
                        "SELECT * FROM jobs WHERE id = ?",
                        (row["id"],),
                    ).fetchone()
                    return self._row_to_job(updated) if updated is not None else None

    def recover_interrupted_jobs(self) -> dict[str, int]:
        """Move jobs left in RECORDING or PROCESSING_AUDIO on crash into safe states."""
        now = _utc_now()
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    rec_cursor = conn.execute(
                        """
                        UPDATE jobs
                        SET status = ?,
                            error_message = COALESCE(
                                error_message,
                                'Kayıt oturumu motor kapanışı nedeniyle kesintiye uğradı.'
                            ),
                            updated_at = ?
                        WHERE status = ?
                        """,
                        (JobStatus.PAUSED.value, now, JobStatus.RECORDING.value),
                    )
                    proc_cursor = conn.execute(
                        """
                        UPDATE jobs
                        SET status = ?,
                            error_message = COALESCE(
                                error_message,
                                'Ses işleme motor kapanışı nedeniyle kesintiye uğradı.'
                            ),
                            updated_at = ?
                        WHERE status = ?
                        """,
                        (JobStatus.FAILED.value, now, JobStatus.PROCESSING_AUDIO.value),
                    )
                    return {
                        "recovered_recording": rec_cursor.rowcount,
                        "recovered_processing": proc_cursor.rowcount,
                    }
