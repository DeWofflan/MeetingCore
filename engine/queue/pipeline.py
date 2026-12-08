"""Abstract audio processing pipeline interface and Phase 1A stub."""

from __future__ import annotations

import subprocess
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable

from engine.queue.models import Job


class PipelineCancelledError(Exception):
    """Raised when an active audio pipeline run is cancelled."""


class CancellationToken:
    """Thread-safe cancellation signal with optional subprocess cleanup."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._subprocesses: list[subprocess.Popen[bytes] | subprocess.Popen[str]] = []

    @property
    def event(self) -> threading.Event:
        """Underlying threading.Event for wait/polling."""
        return self._event

    def is_cancelled(self) -> bool:
        """Return True once cancellation has been requested."""
        return self._event.is_set()

    def check(self) -> None:
        """Raise PipelineCancelledError immediately if cancellation was requested."""
        if self._event.is_set():
            raise PipelineCancelledError("Pipeline execution was cancelled.")

    def register_subprocess(
        self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]
    ) -> None:
        """Track a child process so cancel() can terminate it cleanly."""
        with self._lock:
            self._subprocesses.append(proc)
            already_cancelled = self._event.is_set()
        if already_cancelled:
            self._terminate_process(proc)

    def unregister_subprocess(
        self, proc: subprocess.Popen[bytes] | subprocess.Popen[str]
    ) -> None:
        """Stop tracking a finished child process."""
        with self._lock:
            if proc in self._subprocesses:
                self._subprocesses.remove(proc)

    def cancel(self) -> None:
        """Signal cancellation and terminate any registered subprocesses."""
        self._event.set()
        with self._lock:
            procs = list(self._subprocesses)
        for proc in procs:
            self._terminate_process(proc)

    @staticmethod
    def _terminate_process(
        proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    ) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass


class AudioPipeline(ABC):
    """Pluggable deterministic audio processing pipeline contract.

    Phase 1A binds a deterministic stub; Phase 1B plugs the sequential
    Silero VAD -> Whisper -> Voiceprint pipeline into this exact interface.
    """

    @abstractmethod
    def process(
        self,
        job: Job,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> None:
        """Execute audio processing for a single job."""


class StubAudioPipeline(AudioPipeline):
    """Phase 1A deterministic stub simulating stepped progress with fast cancellation."""

    def __init__(self, step_delay_sec: float = 0.25, steps: int = 10) -> None:
        self.step_delay_sec = max(0.0, step_delay_sec)
        self.steps = max(1, steps)

    def process(
        self,
        job: Job,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> None:
        on_progress(0)
        for step in range(1, self.steps + 1):
            if cancel_token.event.wait(timeout=self.step_delay_sec):
                raise PipelineCancelledError(f"Job {job.id} cancelled during processing.")
            percent = min(100, int((step / self.steps) * 100))
            on_progress(percent)
