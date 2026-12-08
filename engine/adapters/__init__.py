"""Hexagonal adapter ports and concrete implementations for MeetingCore."""

from engine.adapters.obsidian_git import ObsidianGitAdapter
from engine.adapters.ports import (
    ArtifactSinkPort,
    ArtifactWriteResult,
    ContextDocument,
    ContextSourcePort,
    GitCommitEntry,
    PromotionResult,
    SinkAdapter,
    SourceAdapter,
    VaultZone,
    ZoneSecurityError,
)
from engine.adapters.protocol_loader import ProtocolBundle, ProtocolLoader

__all__ = [
    "ArtifactSinkPort",
    "ArtifactWriteResult",
    "ContextDocument",
    "ContextSourcePort",
    "GitCommitEntry",
    "ObsidianGitAdapter",
    "PromotionResult",
    "ProtocolBundle",
    "ProtocolLoader",
    "SinkAdapter",
    "SourceAdapter",
    "VaultZone",
    "ZoneSecurityError",
]
