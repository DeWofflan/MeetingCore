"""Hexagonal port definitions for MeetingCore external context and artifact adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class VaultZone(str, Enum):
    """Strict three-zone security boundary for local knowledge vaults."""

    INBOX = "01_Inbox"
    STAGING = "02_Staging"
    APPROVED = "03_Approved"


class ZoneSecurityError(PermissionError):
    """Raised when an operation violates zone boundaries or attempts path traversal."""


class ContextDocument(BaseModel):
    """Read-only document retrieved from an external context source."""

    zone: str
    relative_path: str
    title: str
    content: str
    frontmatter: dict[str, Any] = Field(default_factory=dict)
    updated_at: str


class ArtifactWriteResult(BaseModel):
    """Metadata returned after writing an artifact into the staging zone."""

    zone: str
    relative_path: str
    full_path: str
    bytes_written: int


class PromotionResult(BaseModel):
    """Outcome of a human-approved promotion from staging into approved documentation."""

    job_id: str
    promoted_files: list[str] = Field(default_factory=list)
    destination_dir: str
    git_committed: bool = False
    git_commit_sha: str | None = None
    git_message: str | None = None


class GitCommitEntry(BaseModel):
    """Lightweight representation of a local Git commit in the vault history."""

    sha: str
    date: str
    author: str
    message: str


class ContextSourcePort(ABC):
    """Abstract read-only port for fetching existing documents, inbox notes, and decisions."""

    @abstractmethod
    def list_documents(self, zone: str = VaultZone.APPROVED.value) -> list[str]:
        """List relative paths of readable documents in the given zone."""

    @abstractmethod
    def read_context(
        self,
        zone: str = VaultZone.APPROVED.value,
        query: str | None = None,
        max_items: int = 20,
    ) -> list[ContextDocument]:
        """Read documents from a read-accessible zone, optionally filtered by keyword."""


class ArtifactSinkPort(ABC):
    """Abstract write/promotion port enforcing draft-only agent writes and human promotion."""

    @abstractmethod
    def write_staging(
        self,
        job_id: str,
        relative_path: str,
        content: str,
    ) -> ArtifactWriteResult:
        """Write a draft artifact exclusively inside 02_Staging/{job_id}/."""

    @abstractmethod
    def read_staging(self, job_id: str) -> dict[str, str]:
        """Read all staged files for a given job_id as {relative_path: content}."""

    @abstractmethod
    def approve_and_promote(
        self,
        job_id: str,
        *,
        commit_message: str | None = None,
        auto_git_commit: bool = True,
    ) -> PromotionResult:
        """Promote human-approved files from 02_Staging/{job_id}/ to 03_Approved/."""

    @abstractmethod
    def get_git_history(self, limit: int = 10) -> list[GitCommitEntry]:
        """Return recent local Git commit entries if the sink is version-controlled."""


# Architectural aliases aligned with docs/ARCHITECTURE.md
SourceAdapter = ContextSourcePort
SinkAdapter = ArtifactSinkPort
