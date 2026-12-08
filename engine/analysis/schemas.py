"""Structured Pydantic schemas for meeting analysis, gap detection, and self-audit."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PriorityLevel = Literal["low", "medium", "high", "critical"]
AgendaResolutionStatus = Literal["RESOLVED", "OPEN_ENDED", "SKIPPED", "CONFLICTED"]
GapCategory = Literal[
    "missing_owner",
    "missing_deadline",
    "unresolved_conflict",
    "ambiguous_decision",
    "missing_context",
]
GapSeverity = Literal["low", "medium", "high", "critical"]


class ActionItem(BaseModel):
    """Concrete follow-up task grounded in a transcript timestamp."""

    owner: str = Field(default="TBD", description="Assigned owner or TBD if unassigned")
    task: str = Field(..., min_length=1)
    deadline: str | None = Field(default=None, description="Target due date if stated")
    priority: PriorityLevel = Field(default="medium")
    source_timestamp: str = Field(..., description="Evidence timestamp such as [02:15]")


class DecisionItem(BaseModel):
    """Decision or agenda outcome recorded during the meeting."""

    agenda_id: str | None = Field(default=None, description="Agenda ID e.g. AG-01")
    title: str = Field(..., min_length=1)
    decision: str = Field(..., min_length=1)
    scope: str | None = None
    status: AgendaResolutionStatus = Field(default="RESOLVED")
    speaker: str | None = None
    source_timestamp: str = Field(..., description="Evidence timestamp such as [04:30]")


class MeetingSummary(BaseModel):
    """Structured meeting summary produced in Pass 1 or submitted via MCP."""

    meeting_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    date: str = Field(..., description="ISO date YYYY-MM-DD")
    participants: list[str] = Field(default_factory=list)
    executive_summary: str = Field(default="")
    decisions: list[DecisionItem] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    new_ideas: list[str] = Field(default_factory=list)


class GapItem(BaseModel):
    """Single gap, ambiguity, or contradiction identified during gap analysis."""

    category: GapCategory
    severity: GapSeverity = Field(default="medium")
    description: str = Field(..., min_length=1)
    evidence_timestamp: str | None = Field(
        default=None,
        description="Transcript timestamp supporting the gap finding, if available",
    )
    suggested_question: str = Field(..., min_length=1)
    related_agenda_id: str | None = None


class SelfAuditCheck(BaseModel):
    """Result of a single verification criterion in the self-audit loop."""

    criterion: str
    passed: bool
    details: str


class SelfAuditResult(BaseModel):
    """Self-verification report auditing the draft against transcript and 03_Approved context."""

    passed: bool
    checked_against_transcript: bool = True
    checked_against_approved_context: bool = True
    checks: list[SelfAuditCheck] = Field(default_factory=list)
    gaps: list[GapItem] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    revised_notes: str | None = None


class StagingAnalysisPayload(BaseModel):
    """Complete analysis output stored in 02_Staging/{job_id}/."""

    job_id: str
    summary_md: str
    tasks_md: str
    gaps_md: str
    gaps: list[GapItem] = Field(default_factory=list)
    self_audit: SelfAuditResult | None = None
    files: dict[str, str] = Field(default_factory=dict)
