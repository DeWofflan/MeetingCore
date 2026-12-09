"""Standard stdio MCP server exposing MeetingCore jobs, transcripts, protocols, and staging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from engine.adapters.config import VaultConfigStore
from engine.adapters.obsidian_git import ObsidianGitAdapter
from engine.adapters.ports import VaultZone, ZoneSecurityError
from engine.adapters.protocol_loader import ProtocolLoader
from engine.analysis.schemas import GapItem, SelfAuditResult
from engine.analysis.staging_writer import StagingWriter
from engine.audio.bookmarks import load_job_bookmarks
from engine.audio.pipeline_local import (
    TranscriptDocument,
    apply_repaired_turns,
    ensure_transcript_turns,
    save_transcript_atomic,
)
from engine.queue.models import JobStatus
from engine.queue.store import JobStore


def format_timestamp_mmss(seconds: float) -> str:
    """Convert float seconds into [MM:SS] format."""
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    return f"[{minutes:02d}:{secs:02d}]"


def format_transcript_lines(raw_transcript: dict[str, Any]) -> str:
    """Format transcript.json turns (or fallback segments) into '[MM:SS] Speaker: text' lines."""
    turns = raw_transcript.get("turns")
    items = turns if isinstance(turns, list) and turns else (raw_transcript.get("segments") or [])
    lines: list[str] = []
    for seg in items:
        ts = format_timestamp_mmss(float(seg.get("start", 0.0)))
        speaker = str(seg.get("speaker") or "Bilinmeyen Konuşmacı")
        text = str(seg.get("text") or "").strip()
        if text:
            lines.append(f"{ts} {speaker}: {text}")
    return "\n".join(lines)


class MeetingCoreMcpService:
    """Core logic behind MeetingCore MCP tools.

    Security invariant:
        This service NEVER exposes any write or promotion operation targeting
        ``03_Approved/``. All analysis outputs are strictly confined to
        ``02_Staging/{job_id}/``.
    """

    ALLOWED_CONTEXT_ZONES: frozenset[str] = frozenset(
        {VaultZone.INBOX.value, VaultZone.APPROVED.value}
    )

    def __init__(
        self,
        *,
        workspace_dir: Path | str | None = None,
        protocols_dir: Path | str | None = None,
        vault_root: Path | str | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.workspace_dir = (
            Path(workspace_dir) if workspace_dir else (project_root / "workspace_data")
        )
        self.protocols_dir = (
            Path(protocols_dir) if protocols_dir else (project_root / "protocols")
        )
        self._explicit_vault_root = Path(vault_root) if vault_root else None
        self.job_store = JobStore(db_path=self.workspace_dir / "meetingcore.db")
        self.config_store = VaultConfigStore(self.workspace_dir)
        self.protocol_loader = ProtocolLoader(self.protocols_dir)

    def _get_adapter(self) -> ObsidianGitAdapter:
        if self._explicit_vault_root is not None:
            return ObsidianGitAdapter(self._explicit_vault_root, auto_init_zones=True)
        return self.config_store.get_adapter()

    def list_ready_jobs(self) -> list[dict[str, Any]]:
        """List jobs currently in READY_FOR_AGENT or STAGING_READY status."""
        ready = self.job_store.list_jobs(status=JobStatus.READY_FOR_AGENT)
        staged = self.job_store.list_jobs(status=JobStatus.STAGING_READY)
        combined = sorted(
            [*ready, *staged],
            key=lambda j: j.created_at,
            reverse=True,
        )
        return [
            {
                "id": job.id,
                "title": job.title,
                "status": job.status.value,
                "duration_sec": job.duration_sec,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
            }
            for job in combined
        ]

    def get_job_transcript(self, job_id: str) -> dict[str, Any]:
        """Return timestamped and speaker-labeled transcript for a job."""
        job = self.job_store.get_job(job_id)
        if job is None:
            raise ValueError(f"İş bulunamadı: {job_id}")

        transcript_path = self.workspace_dir / "jobs" / job_id / "transcript.json"
        if not transcript_path.exists():
            raise FileNotFoundError(
                f"Bu iş için henüz transkript üretilmedi: {job_id}"
            )

        raw = json.loads(transcript_path.read_text(encoding="utf-8"))
        doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))
        doc_dict = doc.model_dump()
        formatted_text = format_transcript_lines(doc_dict)
        bookmarks = load_job_bookmarks(self.workspace_dir / "recordings", job_id)
        return {
            "job_id": job.id,
            "title": job.title,
            "status": job.status.value,
            "language": doc.language,
            "duration_sec": doc.duration_sec or job.duration_sec,
            "repaired": doc.repaired,
            "formatted_transcript": formatted_text,
            "turns": doc_dict.get("turns", []),
            "segments": doc_dict.get("segments", []),
            "bookmarks": bookmarks,
        }

    def submit_repaired_transcript(
        self,
        *,
        job_id: str,
        repaired_turns: list[dict[str, Any]] | str,
    ) -> dict[str, Any]:
        """Persist contextually repaired turn texts and corrections without touching raw_text."""
        job = self.job_store.get_job(job_id)
        if job is None:
            raise ValueError(f"İş bulunamadı: {job_id}")

        transcript_path = self.workspace_dir / "jobs" / job_id / "transcript.json"
        if not transcript_path.exists():
            raise FileNotFoundError(
                f"Bu iş için henüz transkript üretilmedi: {job_id}"
            )

        parsed_turns: Any = repaired_turns
        if isinstance(repaired_turns, str):
            try:
                parsed_turns = json.loads(repaired_turns)
            except json.JSONDecodeError as exc:
                raise ValueError(f"repaired_turns geçerli JSON değil: {exc}") from exc
        if not isinstance(parsed_turns, list):
            raise ValueError("repaired_turns bir JSON dizisi (list) olmalıdır.")

        raw = json.loads(transcript_path.read_text(encoding="utf-8"))
        doc = TranscriptDocument.model_validate(raw)
        updated = apply_repaired_turns(doc, parsed_turns)
        save_transcript_atomic(transcript_path, updated)

        corrections_count = sum(len(t.corrections) for t in updated.turns)
        return {
            "job_id": job_id,
            "repaired": updated.repaired,
            "turns_count": len(updated.turns),
            "corrections_count": corrections_count,
        }

    def get_analysis_protocol(self) -> dict[str, Any]:
        """Return merged core-protocol.md + optional local domain-profile.md."""
        bundle = self.protocol_loader.load()
        return {
            "has_domain_profile": bundle.has_domain_profile,
            "instructions": bundle.combined_instructions,
        }

    def read_vault_context(
        self,
        zone: str = VaultZone.APPROVED.value,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read-only context lookup from 01_Inbox or 03_Approved."""
        if zone not in self.ALLOWED_CONTEXT_ZONES:
            allowed = ", ".join(sorted(self.ALLOWED_CONTEXT_ZONES))
            raise ZoneSecurityError(
                f"Salt-okunur bağlam okuma yalnızca şu bölgelerden yapılabilir: {allowed}"
            )
        adapter = self._get_adapter()
        docs = adapter.read_context(zone=zone, query=query)
        return [doc.model_dump() for doc in docs]

    def submit_staging_analysis(
        self,
        *,
        job_id: str,
        summary_md: str,
        tasks_md: str,
        gaps_json: str,
        self_audit_json: str,
    ) -> dict[str, Any]:
        """Validate analysis payloads and write ONLY into 02_Staging/{job_id}/."""
        job = self.job_store.get_job(job_id)
        if job is None:
            raise ValueError(f"İş bulunamadı: {job_id}")

        try:
            raw_gaps = json.loads(gaps_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"gaps_json geçerli JSON değil: {exc}") from exc
        if not isinstance(raw_gaps, list):
            raise ValueError("gaps_json bir JSON dizisi (list) olmalıdır.")
        validated_gaps = [GapItem.model_validate(item) for item in raw_gaps]

        try:
            raw_audit = json.loads(self_audit_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"self_audit_json geçerli JSON değil: {exc}") from exc
        validated_audit = SelfAuditResult.model_validate(raw_audit)

        adapter = self._get_adapter()
        writer = StagingWriter(sink=adapter, store=self.job_store)
        written = writer.write_raw(
            job_id=job_id,
            summary_md=summary_md,
            tasks_md=tasks_md,
            gaps=validated_gaps,
            self_audit=validated_audit,
        )

        return {
            "job_id": job_id,
            "status": JobStatus.STAGING_READY.value,
            "zone": VaultZone.STAGING.value,
            "written_files": [item.relative_path for item in written],
            "gaps_count": len(validated_gaps),
            "self_audit_passed": validated_audit.passed,
        }


def create_mcp_server(
    *,
    workspace_dir: Path | str | None = None,
    protocols_dir: Path | str | None = None,
    vault_root: Path | str | None = None,
) -> FastMCP:
    """Create and configure the MeetingCore stdio FastMCP server."""
    service = MeetingCoreMcpService(
        workspace_dir=workspace_dir,
        protocols_dir=protocols_dir,
        vault_root=vault_root,
    )
    server = FastMCP(
        name="MeetingCore",
        instructions=(
            "MeetingCore MCP Server. Read analysis protocols first, inspect ready jobs "
            "and transcripts, read 01_Inbox/03_Approved context, and submit draft "
            "results exclusively to 02_Staging via submit_staging_analysis."
        ),
    )

    @server.tool()
    def list_ready_jobs() -> list[dict[str, Any]]:
        """List jobs in READY_FOR_AGENT and STAGING_READY states."""
        return service.list_ready_jobs()

    @server.tool()
    def get_job_transcript(job_id: str) -> dict[str, Any]:
        """Return timestamped and speaker-labeled transcript for the given job_id."""
        return service.get_job_transcript(job_id)

    @server.tool()
    def get_analysis_protocol() -> dict[str, Any]:
        """Return merged core-protocol.md and optional local domain-profile.md instructions."""
        return service.get_analysis_protocol()

    @server.tool()
    def read_vault_context(
        zone: str = "03_Approved",
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read-only lookup of documents in 01_Inbox or 03_Approved."""
        return service.read_vault_context(zone=zone, query=query)

    @server.tool()
    def submit_repaired_transcript(
        job_id: str,
        repaired_turns: list[dict[str, Any]] | str,
    ) -> dict[str, Any]:
        """Submit contextually repaired turns and corrections while preserving raw_text."""
        return service.submit_repaired_transcript(
            job_id=job_id,
            repaired_turns=repaired_turns,
        )

    @server.tool()
    def submit_staging_analysis(
        job_id: str,
        summary_md: str,
        tasks_md: str,
        gaps_json: str,
        self_audit_json: str,
    ) -> dict[str, Any]:
        """Validate and write draft analysis ONLY to 02_Staging/{job_id}/ and mark STAGING_READY."""
        return service.submit_staging_analysis(
            job_id=job_id,
            summary_md=summary_md,
            tasks_md=tasks_md,
            gaps_json=gaps_json,
            self_audit_json=self_audit_json,
        )

    return server


def main() -> None:
    """Run the MeetingCore MCP server over standard stdio transport."""
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
