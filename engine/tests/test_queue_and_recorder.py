"""Tests for SQLite job queue, cancellation, upload conversion, and audio devices."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engine.api.main import create_app
from engine.queue.models import Job, JobStatus
from engine.queue.pipeline import (
    AudioPipeline,
    CancellationToken,
    PipelineCancelledError,
    StubAudioPipeline,
)
from engine.queue.store import JobStore
from engine.queue.worker import JobWorker


class BlockingPipeline(AudioPipeline):
    """Test pipeline that pauses until cancelled, signaling when processing starts."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.cancelled_cleanly = threading.Event()

    def process(
        self,
        job: Job,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> None:
        on_progress(25)
        self.started.set()
        if cancel_token.event.wait(timeout=10.0):
            self.cancelled_cleanly.set()
            raise PipelineCancelledError(f"Cancelled {job.id}")
        on_progress(100)


class RecordingOrderPipeline(AudioPipeline):
    """Test pipeline that records exact execution order and verifies sequential runs."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.overlap_detected = False
        self._active_count = 0
        self._lock = threading.Lock()

    def process(
        self,
        job: Job,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> None:
        with self._lock:
            self._active_count += 1
            if self._active_count > 1:
                self.overlap_detected = True
            self.order.append(job.id)
        try:
            on_progress(50)
            if cancel_token.event.wait(timeout=0.05):
                raise PipelineCancelledError()
            on_progress(100)
        finally:
            with self._lock:
                self._active_count -= 1


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_job_lifecycle_cancellation_preserves_raw_audio(tmp_path: Path) -> None:
    """QUEUED -> PROCESSING_AUDIO -> CANCELLED must stop cleanly and keep raw audio."""
    raw_dir = tmp_path / "recordings" / "job_cancel_test"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_audio = raw_dir / "original.wav"
    raw_audio.write_bytes(b"RIFF-raw-audio-sentinel")

    pipeline = BlockingPipeline()
    app = create_app(workspace_dir=tmp_path, pipeline=pipeline, start_worker=True)

    with TestClient(app) as client:
        store: JobStore = app.state.job_store
        worker: JobWorker = app.state.job_worker

        job = store.create_job(
            job_id="job_cancel_test",
            title="Cancellation Test",
            source_type="uploaded_file",
            status=JobStatus.QUEUED,
            audio_dir=str(raw_dir),
            merged_path=str(raw_audio),
        )
        worker.notify()

        assert pipeline.started.wait(timeout=3.0), "Worker did not start processing job."
        in_progress = client.get(f"/api/jobs/{job.id}").json()
        assert in_progress["status"] == "PROCESSING_AUDIO"

        cancel_res = client.post(f"/api/jobs/{job.id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["status"] == "CANCELLED"
        assert pipeline.cancelled_cleanly.wait(timeout=3.0)

        assert _wait_until(lambda: worker.active_job_id is None, timeout=3.0)
        final_job = client.get(f"/api/jobs/{job.id}").json()
        assert final_job["status"] == "CANCELLED"

        # Raw audio file must remain intact on disk
        assert raw_audio.exists()
        assert raw_audio.read_bytes() == b"RIFF-raw-audio-sentinel"


def test_recovery_marks_interrupted_jobs_safely(tmp_path: Path) -> None:
    """Engine startup recovery moves RECORDING -> PAUSED and PROCESSING_AUDIO -> FAILED."""
    store = JobStore(tmp_path / "meetingcore.db")
    rec_job = store.create_job(
        title="Interrupted Recording",
        source_type="live_dual_track",
        status=JobStatus.RECORDING,
    )
    proc_job = store.create_job(
        title="Interrupted Processing",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
    )

    result = store.recover_interrupted_jobs()
    assert result["recovered_recording"] == 1
    assert result["recovered_processing"] == 1

    assert store.get_job(rec_job.id).status == JobStatus.PAUSED  # type: ignore[union-attr]
    assert store.get_job(proc_job.id).status == JobStatus.FAILED  # type: ignore[union-attr]


def test_multiple_jobs_processed_sequentially(tmp_path: Path) -> None:
    """Multiple queued jobs must be processed one-by-one in FIFO order."""
    store = JobStore(tmp_path / "meetingcore.db")
    pipeline = RecordingOrderPipeline()
    worker = JobWorker(store=store, pipeline=pipeline, poll_interval_sec=0.05)

    j1 = store.create_job(title="Job 1", source_type="uploaded_file", status=JobStatus.QUEUED)
    time.sleep(0.01)
    j2 = store.create_job(title="Job 2", source_type="uploaded_file", status=JobStatus.QUEUED)
    time.sleep(0.01)
    j3 = store.create_job(title="Job 3", source_type="uploaded_file", status=JobStatus.QUEUED)

    worker.start()
    try:
        done = _wait_until(
            lambda: all(
                store.get_job(jid).status == JobStatus.READY_FOR_AGENT  # type: ignore[union-attr]
                for jid in (j1.id, j2.id, j3.id)
            ),
            timeout=5.0,
        )
        assert done, "Jobs did not finish within timeout."
        assert pipeline.overlap_detected is False
        assert pipeline.order == [j1.id, j2.id, j3.id]
        for jid in (j1.id, j2.id, j3.id):
            job = store.get_job(jid)
            assert job is not None
            assert job.progress == 100
    finally:
        worker.stop()


def test_upload_converts_synthetic_wav_to_16k_mono(tmp_path: Path) -> None:
    """Upload a 2-second 44.1kHz stereo WAV generated by FFmpeg and verify 16kHz mono output."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg is required for upload conversion test.")

    synthetic_wav = tmp_path / "synthetic_44k_stereo.wav"
    gen = subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(synthetic_wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, f"FFmpeg failed to synthesize WAV: {gen.stderr}"

    workspace = tmp_path / "ws"
    pipeline = StubAudioPipeline(step_delay_sec=0.01, steps=2)
    app = create_app(workspace_dir=workspace, pipeline=pipeline, start_worker=True)

    with TestClient(app) as client:
        with synthetic_wav.open("rb") as fh:
            res = client.post(
                "/api/jobs/upload",
                files={"file": ("sample_meeting.wav", fh, "audio/wav")},
                data={"title": "Sentetik Test Kaydı", "auto_enqueue": "true"},
            )
        assert res.status_code == 201, res.text
        created = res.json()
        assert created["title"] == "Sentetik Test Kaydı"
        assert created["source_type"] == "uploaded_file"
        assert created["merged_path"] is not None

        converted_path = Path(created["merged_path"])
        assert converted_path.exists()
        with wave.open(str(converted_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            duration = wf.getnframes() / float(wf.getframerate())
            assert 1.8 <= duration <= 2.2

        # Wait for stub worker to mark READY_FOR_AGENT
        assert _wait_until(
            lambda: client.get(f"/api/jobs/{created['id']}").json()["status"]
            == "READY_FOR_AGENT",
            timeout=5.0,
        )


def test_audio_devices_endpoint(tmp_path: Path) -> None:
    """GET /api/audio/devices returns structured microphone and loopback lists."""
    app = create_app(workspace_dir=tmp_path, start_worker=False)
    with TestClient(app) as client:
        res = client.get("/api/audio/devices")
        assert res.status_code == 200
        payload = res.json()
        assert isinstance(payload["backend_available"], bool)
        assert isinstance(payload["microphones"], list)
        assert isinstance(payload["loopbacks"], list)
        for dev in payload["microphones"]:
            assert dev["kind"] == "microphone"
            assert isinstance(dev["index"], int)
            assert isinstance(dev["name"], str)
        for dev in payload["loopbacks"]:
            assert dev["kind"] == "loopback"
            assert isinstance(dev["index"], int)
            assert isinstance(dev["name"], str)
