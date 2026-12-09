"""Background sequential worker for processing queued MeetingCore jobs."""

from __future__ import annotations

import threading
from pathlib import Path

from engine.queue.models import Job, JobStatus
from engine.queue.pipeline import (
    AudioPipeline,
    CancellationToken,
    PipelineCancelledError,
)
from engine.queue.store import JobStore


def _default_pipeline(
    workspace_dir: Path | None = None,
    secrets_store: object | None = None,
) -> AudioPipeline:
    from engine.audio.pipeline_local import SequentialLocalAudioPipeline  # noqa: PLC0415

    return SequentialLocalAudioPipeline(
        workspace_dir=workspace_dir,
        secrets_store=secrets_store,  # type: ignore[arg-type]
    )


class JobWorker:
    """Single-threaded sequential worker ensuring deterministic resource usage."""

    def __init__(
        self,
        store: JobStore,
        pipeline: AudioPipeline | None = None,
        poll_interval_sec: float = 0.5,
        workspace_dir: Path | None = None,
        secrets_store: object | None = None,
    ) -> None:
        self.store = store
        self.pipeline = pipeline or _default_pipeline(
            workspace_dir=workspace_dir,
            secrets_store=secrets_store,
        )
        self.poll_interval_sec = max(0.05, poll_interval_sec)

        self._stop_event = threading.Event()
        self._wakeup_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._state_lock = threading.Lock()
        self._active_job_id: str | None = None
        self._active_cancel_token: CancellationToken | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def active_job_id(self) -> str | None:
        with self._state_lock:
            return self._active_job_id

    def start(self) -> None:
        """Start the background worker thread if not already running."""
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wakeup_event.set()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="meetingcore-job-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Cancel any active job processing and join the worker thread."""
        self._stop_event.set()
        self._wakeup_event.set()
        with self._state_lock:
            token = self._active_cancel_token
            thread = self._thread
        if token is not None:
            token.cancel()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._state_lock:
            self._thread = None

    def notify(self) -> None:
        """Wake the worker immediately when a new job is enqueued."""
        self._wakeup_event.set()

    def enqueue_job(self, job_id: str) -> Job | None:
        """Place an eligible job into QUEUED and wake the worker."""
        job = self.store.get_job(job_id)
        if job is None:
            return None
        if job.status in {JobStatus.RECORDING, JobStatus.PROCESSING_AUDIO}:
            raise ValueError(
                f"Job {job_id} cannot be enqueued from state {job.status.value}."
            )
        updated = self.store.update_job(
            job_id,
            status=JobStatus.QUEUED,
            progress=0,
            error_message=None,
        )
        self.notify()
        return updated

    def cancel_job(self, job_id: str) -> Job | None:
        """Cancel a QUEUED or PROCESSING_AUDIO job without touching raw audio files."""
        job = self.store.get_job(job_id)
        if job is None:
            return None

        if job.status == JobStatus.QUEUED:
            return self.store.update_job(
                job_id,
                status=JobStatus.CANCELLED,
                error_message=None,
            )

        with self._state_lock:
            is_active = self._active_job_id == job_id
            token = self._active_cancel_token if is_active else None

        if is_active and token is not None:
            token.cancel()
            return self.store.update_job(
                job_id,
                status=JobStatus.CANCELLED,
                error_message=None,
            )

        if job.status in {
            JobStatus.PROCESSING_AUDIO,
            JobStatus.PAUSED,
            JobStatus.ANALYZING,
        }:
            return self.store.update_job(
                job_id,
                status=JobStatus.CANCELLED,
                error_message=None,
            )

        return job

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self.store.claim_next_queued_job()
            if job is None:
                self._wakeup_event.wait(timeout=self.poll_interval_sec)
                self._wakeup_event.clear()
                continue

            self._process_single_job(job)

    def _process_single_job(self, job: Job) -> None:
        cancel_token = CancellationToken()
        with self._state_lock:
            self._active_job_id = job.id
            self._active_cancel_token = cancel_token

        def report_progress(percent: int) -> None:
            if cancel_token.is_cancelled():
                return
            current = self.store.get_job(job.id)
            if current is None or current.status == JobStatus.CANCELLED:
                cancel_token.cancel()
                return
            self.store.update_job(job.id, progress=percent)

        try:
            self.pipeline.process(job, cancel_token, report_progress)
            if cancel_token.is_cancelled():
                self.store.update_job(
                    job.id,
                    status=JobStatus.CANCELLED,
                    error_message=None,
                )
            else:
                current = self.store.get_job(job.id)
                if current is not None and current.status != JobStatus.CANCELLED:
                    self.store.update_job(
                        job.id,
                        status=JobStatus.READY_FOR_AGENT,
                        progress=100,
                        error_message=None,
                    )
        except PipelineCancelledError:
            self.store.update_job(
                job.id,
                status=JobStatus.CANCELLED,
                error_message=None,
            )
        except Exception as exc:  # noqa: BLE001
            if cancel_token.is_cancelled():
                self.store.update_job(
                    job.id,
                    status=JobStatus.CANCELLED,
                    error_message=None,
                )
            else:
                self.store.update_job(
                    job.id,
                    status=JobStatus.FAILED,
                    error_message=str(exc),
                )
        finally:
            with self._state_lock:
                self._active_job_id = None
                self._active_cancel_token = None
