"""Data models for the MeetingCore persistent job queue."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["live_dual_track", "uploaded_file"]


class JobStatus(str, Enum):
    """Deterministic lifecycle states for a meeting processing job."""

    RECORDING = "RECORDING"
    PAUSED = "PAUSED"
    QUEUED = "QUEUED"
    PROCESSING_AUDIO = "PROCESSING_AUDIO"
    READY_FOR_AGENT = "READY_FOR_AGENT"
    ANALYZING = "ANALYZING"
    STAGING_READY = "STAGING_READY"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class Job(BaseModel):
    """Persistent representation of a single meeting audio job."""

    id: str
    title: str
    source_type: SourceType
    status: JobStatus
    audio_dir: str | None = None
    mic_path: str | None = None
    loopback_path: str | None = None
    merged_path: str | None = None
    duration_sec: float = 0.0
    progress: int = Field(default=0, ge=0, le=100)
    error_message: str | None = None
    created_at: str
    updated_at: str
