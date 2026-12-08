"""Staging artifact writer producing Markdown + YAML frontmatter in 02_Staging/{job_id}/."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import yaml

from engine.adapters.ports import ArtifactSinkPort, ArtifactWriteResult
from engine.analysis.schemas import (
    GapItem,
    MeetingSummary,
    SelfAuditResult,
    StagingAnalysisPayload,
)
from engine.queue.models import JobStatus
from engine.queue.store import JobStore


def _build_frontmatter(meta: dict[str, Any]) -> str:
    dumped = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{dumped}\n---\n\n"


def _ensure_draft_frontmatter(markdown: str, job_id: str, artifact_type: str) -> str:
    stripped = markdown.lstrip()
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        return markdown
    meta = {
        "status": "draft",
        "job_id": job_id,
        "artifact_type": artifact_type,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return _build_frontmatter(meta) + markdown


def render_summary_markdown(
    job_id: str,
    summary: MeetingSummary,
    gaps: list[GapItem],
    self_audit: SelfAuditResult,
) -> str:
    """Render MeetingSummary into standardized draft Markdown with YAML frontmatter."""
    open_count = sum(1 for d in summary.decisions if d.status == "OPEN_ENDED")
    skipped_count = sum(1 for d in summary.decisions if d.status == "SKIPPED")
    conflicted_count = sum(1 for d in summary.decisions if d.status == "CONFLICTED")

    meta = {
        "status": "draft",
        "job_id": job_id,
        "meeting_id": summary.meeting_id,
        "title": summary.title,
        "date": summary.date,
        "participants": summary.participants,
        "open_items_count": open_count,
        "skipped_items_count": skipped_count,
        "conflicted_items_count": conflicted_count,
        "gaps_count": len(gaps),
        "self_audit_passed": self_audit.passed,
    }

    lines: list[str] = [_build_frontmatter(meta).rstrip(), ""]
    lines.append(f"# {summary.title}")
    lines.append("")
    if summary.executive_summary:
        lines.append(summary.executive_summary.strip())
        lines.append("")

    lines.append("## 1. Eksik, Ucu Açık ve Çelişen Noktalar")
    flagged = [d for d in summary.decisions if d.status != "RESOLVED"]
    if not flagged and not gaps:
        lines.append("- Tespit edilen açık veya çelişen madde yok.")
    else:
        for item in flagged:
            ag = f"[{item.agenda_id}] " if item.agenda_id else ""
            spk = f" ({item.speaker})" if item.speaker else ""
            lines.append(
                f"- **{item.status}** {ag}{item.title}: {item.decision} {item.source_timestamp}{spk}"
            )
        for gap in gaps:
            ts = f" {gap.evidence_timestamp}" if gap.evidence_timestamp else ""
            lines.append(
                f"- **[{gap.severity.upper()} / {gap.category}]** {gap.description}{ts} — Soru: *{gap.suggested_question}*"
            )
    lines.append("")

    lines.append("## 2. Alınan Kararlar")
    resolved = [d for d in summary.decisions if d.status == "RESOLVED"]
    if not resolved:
        lines.append("- Kesinleşmiş karar kaydedilmedi.")
    else:
        for item in resolved:
            ag = f"[{item.agenda_id}] " if item.agenda_id else ""
            spk = f" ({item.speaker})" if item.speaker else ""
            scope = f" (Kapsam: {item.scope})" if item.scope else ""
            lines.append(
                f"- {ag}**{item.title}**: {item.decision}{scope} {item.source_timestamp}{spk}"
            )
    lines.append("")

    lines.append("## 3. Açık Sorular")
    if not summary.open_questions:
        lines.append("- Açık soru kaydedilmedi.")
    else:
        for question in summary.open_questions:
            lines.append(f"- {question}")
    lines.append("")

    lines.append("## 4. Yeni Fikirler")
    if not summary.new_ideas:
        lines.append("- Yeni fikir kaydedilmedi.")
    else:
        for idea in summary.new_ideas:
            lines.append(f"- {idea}")
    lines.append("")

    if self_audit.warnings:
        lines.append("## 5. Öz-Denetim Uyarıları")
        for warn in self_audit.warnings:
            lines.append(f"- [ÖZ-DENETİM UYARISI] {warn}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_tasks_markdown(job_id: str, summary: MeetingSummary) -> str:
    """Render action items into a Markdown checklist with YAML frontmatter."""
    meta = {
        "status": "draft",
        "job_id": job_id,
        "meeting_id": summary.meeting_id,
        "date": summary.date,
        "task_count": len(summary.action_items),
    }
    lines: list[str] = [_build_frontmatter(meta).rstrip(), ""]
    lines.append(f"# Görev Dağılımı — {summary.title}")
    lines.append("")
    if not summary.action_items:
        lines.append("- [ ] Bu toplantıdan çıkarılan somut görev bulunmuyor.")
    else:
        for item in summary.action_items:
            owner = item.owner.strip() or "TBD"
            owner_tag = owner if owner.startswith("@") else f"@{owner}"
            deadline = f" | Teslim: {item.deadline}" if item.deadline else " | Teslim: Belirsiz"
            lines.append(
                f"- [ ] {owner_tag} — {item.task} (Öncelik: {item.priority}{deadline}) {item.source_timestamp}"
            )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def render_gaps_markdown(
    job_id: str,
    gaps: list[GapItem],
    self_audit: SelfAuditResult,
) -> str:
    """Render Gap Analysis and Self-Audit verification report as Markdown."""
    meta = {
        "status": "draft",
        "job_id": job_id,
        "gaps_count": len(gaps),
        "self_audit_passed": self_audit.passed,
        "contradictions_count": len(self_audit.contradictions),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    lines: list[str] = [_build_frontmatter(meta).rstrip(), ""]
    lines.append(f"# Gap Analysis & Öz-Sorgulama Raporu ({job_id})")
    lines.append("")
    lines.append(
        f"**Öz-Denetim Sonucu:** {'GEÇTİ' if self_audit.passed else 'UYARILAR VAR'}"
    )
    lines.append("")

    lines.append("## Tespit Edilen Eksikler (Gaps)")
    if not gaps:
        lines.append("- Kritik veya orta seviye eksik tespit edilmedi.")
    else:
        for idx, gap in enumerate(gaps, start=1):
            ts = f" {gap.evidence_timestamp}" if gap.evidence_timestamp else ""
            ag = f" ({gap.related_agenda_id})" if gap.related_agenda_id else ""
            lines.append(
                f"{idx}. **[{gap.severity.upper()}] `{gap.category}`{ag}**{ts}\n"
                f"   - Açıklama: {gap.description}\n"
                f"   - Önerilen Soru: {gap.suggested_question}"
            )
    lines.append("")

    if self_audit.contradictions:
        lines.append("## Çelişkiler (Transkript / 03_Approved Bağlamı)")
        for item in self_audit.contradictions:
            lines.append(f"- {item}")
        lines.append("")

    if self_audit.checks:
        lines.append("## Öz-Sorgulama Kriterleri")
        for chk in self_audit.checks:
            mark = "x" if chk.passed else " "
            lines.append(f"- [{mark}] **{chk.criterion}**: {chk.details}")
        lines.append("")

    if self_audit.warnings:
        lines.append("## Uyarılar")
        for warn in self_audit.warnings:
            lines.append(f"- [ÖZ-DENETİM UYARISI] {warn}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


class StagingWriter:
    """Writes validated draft analysis outputs exclusively to 02_Staging/{job_id}/."""

    def __init__(
        self,
        sink: ArtifactSinkPort,
        store: JobStore | None = None,
    ) -> None:
        self.sink = sink
        self.store = store

    def write_structured(
        self,
        job_id: str,
        summary: MeetingSummary,
        gaps: list[GapItem],
        self_audit: SelfAuditResult,
    ) -> list[ArtifactWriteResult]:
        """Format structured schemas into Markdown + JSON artifacts and stage them."""
        merged_gaps = gaps if gaps else self_audit.gaps
        summary_md = render_summary_markdown(job_id, summary, merged_gaps, self_audit)
        tasks_md = render_tasks_markdown(job_id, summary)
        return self.write_raw(
            job_id=job_id,
            summary_md=summary_md,
            tasks_md=tasks_md,
            gaps=merged_gaps,
            self_audit=self_audit,
        )

    def write_raw(
        self,
        *,
        job_id: str,
        summary_md: str,
        tasks_md: str,
        gaps: list[GapItem],
        self_audit: SelfAuditResult,
    ) -> list[ArtifactWriteResult]:
        """Write pre-rendered Markdown + structured gap/audit JSON to 02_Staging/{job_id}/."""
        safe_summary = _ensure_draft_frontmatter(summary_md, job_id, "summary")
        safe_tasks = _ensure_draft_frontmatter(tasks_md, job_id, "tasks")
        gaps_md = render_gaps_markdown(job_id, gaps, self_audit)

        gaps_json_str = json.dumps(
            [g.model_dump() for g in gaps],
            ensure_ascii=False,
            indent=2,
        )
        audit_json_str = json.dumps(
            self_audit.model_dump(),
            ensure_ascii=False,
            indent=2,
        )

        results = [
            self.sink.write_staging(job_id, "summary.md", safe_summary),
            self.sink.write_staging(job_id, "tasks.md", safe_tasks),
            self.sink.write_staging(job_id, "gaps.md", gaps_md),
            self.sink.write_staging(job_id, "gaps.json", gaps_json_str),
            self.sink.write_staging(job_id, "self_audit.json", audit_json_str),
        ]

        if self.store is not None:
            self.store.update_job(
                job_id,
                status=JobStatus.STAGING_READY,
                progress=100,
                error_message=None,
            )

        return results

    def read_staging_payload(self, job_id: str) -> StagingAnalysisPayload | None:
        """Read staged Markdown and parsed Gap/SelfAudit data for a job."""
        files = self.sink.read_staging(job_id)
        if not files:
            return None

        gaps: list[GapItem] = []
        if "gaps.json" in files:
            try:
                raw_gaps = json.loads(files["gaps.json"])
                if isinstance(raw_gaps, list):
                    gaps = [GapItem.model_validate(item) for item in raw_gaps]
            except Exception:
                gaps = []

        self_audit: SelfAuditResult | None = None
        if "self_audit.json" in files:
            try:
                raw_audit = json.loads(files["self_audit.json"])
                self_audit = SelfAuditResult.model_validate(raw_audit)
            except Exception:
                self_audit = None

        return StagingAnalysisPayload(
            job_id=job_id,
            summary_md=files.get("summary.md", ""),
            tasks_md=files.get("tasks.md", ""),
            gaps_md=files.get("gaps.md", ""),
            gaps=gaps,
            self_audit=self_audit,
            files=files,
        )
