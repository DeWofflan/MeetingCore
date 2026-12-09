"""Dual-track audio recorder (Microphone + WASAPI Loopback) and FFmpeg utilities."""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from engine.audio.process_loopback import (
    ProcessLoopbackCapture,
    is_process_loopback_supported,
)
from engine.queue.models import Job, JobStatus
from engine.queue.store import JobStore
from engine.queue.worker import JobWorker

try:
    import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows or missing optional dep
    pyaudio = None


class AudioDeviceInfo(BaseModel):
    """Describes an available microphone or WASAPI loopback device."""

    index: int
    name: str
    kind: Literal["microphone", "loopback"]
    channels: int
    default_sample_rate: int
    host_api: str
    is_default: bool = False


class AudioDevicesResponse(BaseModel):
    """Lists available input microphones and WASAPI loopback output devices."""

    backend_available: bool
    microphones: list[AudioDeviceInfo]
    loopbacks: list[AudioDeviceInfo]
    error: str | None = None


class RecorderStatus(BaseModel):
    """Live state of the dual-track recorder."""

    state: Literal["idle", "recording", "paused"]
    job_id: str | None = None
    title: str | None = None
    mic_device_index: int | None = None
    loopback_device_index: int | None = None
    capture_mode: Literal["process_loopback", "device_loopback", "mic_only", "idle"] = "idle"
    target_process_id: int | None = None
    target_process_name: str | None = None
    elapsed_sec: float = 0.0
    mic_chunks: int = 0
    loopback_chunks: int = 0
    error: str | None = None


def list_audio_devices() -> AudioDevicesResponse:
    """Enumerate system microphones and Windows WASAPI loopback devices."""
    if pyaudio is None:
        return AudioDevicesResponse(
            backend_available=False,
            microphones=[],
            loopbacks=[],
            error="PyAudioWPatch yüklü değil veya bu platformda desteklenmiyor.",
        )

    pa = None
    try:
        pa = pyaudio.PyAudio()
        host_api_names: dict[int, str] = {}
        wasapi_index: int | None = None
        for idx in range(pa.get_host_api_count()):
            info = pa.get_host_api_info_by_index(idx)
            name = str(info.get("name", f"HostAPI-{idx}"))
            host_api_names[idx] = name
            if info.get("type") == getattr(pyaudio, "paWASAPI", -1):
                wasapi_index = idx

        default_mic_index: int | None = None
        try:
            if wasapi_index is not None:
                wasapi_info = pa.get_host_api_info_by_index(wasapi_index)
                raw_default = int(wasapi_info.get("defaultInputDevice", -1))
                if raw_default >= 0:
                    default_mic_index = raw_default
            if default_mic_index is None:
                default_mic_index = int(pa.get_default_input_device_info()["index"])
        except Exception:  # noqa: BLE001
            default_mic_index = None

        default_loopback_index: int | None = None
        try:
            if hasattr(pa, "get_default_wasapi_loopback"):
                default_loopback_index = int(pa.get_default_wasapi_loopback()["index"])
        except Exception:  # noqa: BLE001
            default_loopback_index = None

        wasapi_mics: list[AudioDeviceInfo] = []
        fallback_mics: list[AudioDeviceInfo] = []
        loopbacks: list[AudioDeviceInfo] = []
        seen_loopback_indices: set[int] = set()

        for dev_idx in range(pa.get_device_count()):
            dev = pa.get_device_info_by_index(dev_idx)
            max_in = int(dev.get("maxInputChannels", 0))
            if max_in <= 0:
                continue

            host_idx = int(dev.get("hostApi", -1))
            host_name = host_api_names.get(host_idx, "Unknown")
            rate = int(round(float(dev.get("defaultSampleRate", 48000))))
            is_loopback = bool(dev.get("isLoopbackDevice", False))

            if is_loopback:
                seen_loopback_indices.add(dev_idx)
                loopbacks.append(
                    AudioDeviceInfo(
                        index=dev_idx,
                        name=str(dev.get("name", f"Loopback {dev_idx}")),
                        kind="loopback",
                        channels=max_in,
                        default_sample_rate=rate,
                        host_api=host_name,
                        is_default=(dev_idx == default_loopback_index),
                    )
                )
            else:
                item = AudioDeviceInfo(
                    index=dev_idx,
                    name=str(dev.get("name", f"Mic {dev_idx}")),
                    kind="microphone",
                    channels=max_in,
                    default_sample_rate=rate,
                    host_api=host_name,
                    is_default=(dev_idx == default_mic_index),
                )
                if wasapi_index is not None and host_idx == wasapi_index:
                    wasapi_mics.append(item)
                else:
                    fallback_mics.append(item)

        if hasattr(pa, "get_loopback_device_info_generator"):
            try:
                for dev in pa.get_loopback_device_info_generator():
                    dev_idx = int(dev["index"])
                    if dev_idx in seen_loopback_indices:
                        continue
                    seen_loopback_indices.add(dev_idx)
                    host_idx = int(dev.get("hostApi", -1))
                    loopbacks.append(
                        AudioDeviceInfo(
                            index=dev_idx,
                            name=str(dev.get("name", f"Loopback {dev_idx}")),
                            kind="loopback",
                            channels=int(dev.get("maxInputChannels", 2)),
                            default_sample_rate=int(
                                round(float(dev.get("defaultSampleRate", 48000)))
                            ),
                            host_api=host_api_names.get(host_idx, "WASAPI"),
                            is_default=(dev_idx == default_loopback_index),
                        )
                    )
            except Exception:  # noqa: BLE001
                pass

        microphones = wasapi_mics if wasapi_mics else fallback_mics
        microphones.sort(key=lambda d: (not d.is_default, d.name.lower()))
        loopbacks.sort(key=lambda d: (not d.is_default, d.name.lower()))

        return AudioDevicesResponse(
            backend_available=True,
            microphones=microphones,
            loopbacks=loopbacks,
        )
    except Exception as exc:  # noqa: BLE001
        return AudioDevicesResponse(
            backend_available=False,
            microphones=[],
            loopbacks=[],
            error=str(exc),
        )
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:  # noqa: BLE001
                pass


def require_ffmpeg() -> str:
    """Return the FFmpeg executable path or raise RuntimeError."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("FFmpeg PATH içinde bulunamadı.")
    return ffmpeg_path


def probe_wav_duration(wav_path: Path) -> float:
    """Measure duration in seconds of a WAV file using the stdlib wave module."""
    if not wav_path.exists():
        return 0.0
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 3) if rate > 0 else 0.0
    except (OSError, wave.Error):
        return 0.0


def probe_media_duration(media_path: Path | str) -> float:
    """Measure exact duration in seconds of any audio file using ffprobe (with WAV fallback)."""
    path = Path(media_path)
    if not path.exists():
        return 0.0
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip())
                if val > 0.0:
                    return round(val, 4)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if path.suffix.lower() == ".wav":
        return probe_wav_duration(path)
    return 0.0


def convert_to_16k_mono_wav(input_path: Path, output_path: Path) -> Path:
    """Convert any FFmpeg-supported audio file to 16 kHz mono 16-bit PCM WAV."""
    ffmpeg_path = require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg ses dönüştürme hatası: {proc.stderr.strip() or proc.returncode}"
        )
    return output_path


def concat_chunks_to_16k_mono(chunks: list[Path], output_path: Path) -> Path | None:
    """Concatenate ordered WAV chunks via FFmpeg into a 16 kHz mono WAV file."""
    valid_chunks = [c for c in chunks if c.exists() and c.stat().st_size > 44]
    if not valid_chunks:
        return None

    ffmpeg_path = require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(valid_chunks) == 1:
        return convert_to_16k_mono_wav(valid_chunks[0], output_path)

    concat_list = output_path.parent / f".concat_{output_path.stem}.txt"
    lines = [
        "file '" + str(path.resolve()).replace("'", "'\\''") + "'"
        for path in valid_chunks
    ]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        cmd = [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=300
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg parça birleştirme hatası: {proc.stderr.strip() or proc.returncode}"
            )
        return output_path
    finally:
        if concat_list.exists():
            try:
                concat_list.unlink()
            except OSError:
                pass


def mix_tracks_to_combined(
    mic_wav: Path | None,
    loopback_wav: Path | None,
    combined_path: Path,
) -> Path | None:
    """Produce combined.wav (16 kHz mono) from mic.wav and/or loopback.wav."""
    has_mic = mic_wav is not None and mic_wav.exists()
    has_loop = loopback_wav is not None and loopback_wav.exists()

    if not has_mic and not has_loop:
        return None
    if has_mic and not has_loop and mic_wav is not None:
        return convert_to_16k_mono_wav(mic_wav, combined_path)
    if has_loop and not has_mic and loopback_wav is not None:
        return convert_to_16k_mono_wav(loopback_wav, combined_path)

    assert mic_wav is not None and loopback_wav is not None
    ffmpeg_path = require_ffmpeg()
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mic_wav),
        "-i",
        str(loopback_wav),
        "-filter_complex",
        "[0:a]asetpts=PTS-STARTPTS[a0];[1:a]asetpts=PTS-STARTPTS[a1];[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(combined_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg kanal miksleme hatası: {proc.stderr.strip() or proc.returncode}"
        )
    return combined_path


class _TrackCapture:
    """Captures a single PyAudio stream into periodic WAV chunks on disk."""

    def __init__(
        self,
        *,
        pa: Any,
        device_index: int,
        track_name: str,
        chunks_dir: Path,
        chunk_duration_sec: float,
        pause_event: threading.Event,
        on_pcm_chunk: Any = None,
    ) -> None:
        self.pa = pa
        self.device_index = device_index
        self.track_name = track_name
        self.chunks_dir = chunks_dir
        self.chunk_duration_sec = max(1.0, chunk_duration_sec)
        self.pause_event = pause_event
        self.on_pcm_chunk = on_pcm_chunk

        dev_info = pa.get_device_info_by_index(device_index)
        max_channels = int(dev_info.get("maxInputChannels", 1))
        self.channels = max(1, min(2, max_channels))
        self.sample_rate = int(round(float(dev_info.get("defaultSampleRate", 48000))))
        self.sample_width = pa.get_sample_size(pyaudio.paInt16)
        self.bytes_per_chunk = int(
            self.sample_rate * self.channels * self.sample_width * self.chunk_duration_sec
        )

        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._stream: Any = None
        self._writer_thread: threading.Thread | None = None
        self.chunk_paths: list[Path] = []
        self.error: str | None = None

    def start(self) -> None:
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name=f"meetingcore-writer-{self.track_name}",
            daemon=True,
        )
        self._writer_thread.start()

        def _callback(
            in_data: bytes | None,
            frame_count: int,  # noqa: ARG001
            time_info: Any,  # noqa: ARG001
            status: int,  # noqa: ARG001
        ) -> tuple[None, int]:
            if self._stop_event.is_set():
                return (None, pyaudio.paComplete)
            if in_data and not self.pause_event.is_set():
                self._queue.put(in_data)
            return (None, pyaudio.paContinue)

        self._stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            input_device_index=self.device_index,
            frames_per_buffer=1024,
            stream_callback=_callback,
        )
        self._stream.start_stream()

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

        self._queue.put(None)
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=5.0)

    def _open_next_chunk(self, index: int) -> tuple[Path, wave.Wave_write]:
        chunk_path = self.chunks_dir / f"{self.track_name}_{index:04d}.wav"
        wf = wave.open(str(chunk_path), "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.sample_width)
        wf.setframerate(self.sample_rate)
        self.chunk_paths.append(chunk_path)
        return chunk_path, wf

    def _writer_loop(self) -> None:
        chunk_index = 1
        current_wf: wave.Wave_write | None = None
        bytes_in_chunk = 0
        is_loopback = self.track_name == "loopback"
        silence_interval_sec = 0.25
        frame_bytes = self.channels * self.sample_width
        silence_frames = max(1, int(self.sample_rate * silence_interval_sec))
        silence_bytes = b"\x00" * (silence_frames * frame_bytes)
        try:
            while True:
                try:
                    item = self._queue.get(
                        timeout=silence_interval_sec if is_loopback else None
                    )
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    if self.pause_event.is_set():
                        continue
                    item = silence_bytes
                if item is None:
                    break
                if current_wf is None:
                    _, current_wf = self._open_next_chunk(chunk_index)
                    chunk_index += 1
                    bytes_in_chunk = 0
                current_wf.writeframes(item)
                if self.on_pcm_chunk is not None:
                    try:
                        self.on_pcm_chunk(item, self.sample_rate, self.channels)
                    except Exception:  # noqa: BLE001
                        pass
                bytes_in_chunk += len(item)
                if bytes_in_chunk >= self.bytes_per_chunk:
                    current_wf.close()
                    current_wf = None
                    bytes_in_chunk = 0
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            if current_wf is not None:
                try:
                    current_wf.close()
                except Exception:  # noqa: BLE001
                    pass


class DualTrackRecorder:
    """Coordinates simultaneous Microphone + WASAPI Loopback chunked recording."""

    def __init__(
        self,
        *,
        store: JobStore,
        worker: JobWorker,
        recordings_root: Path,
        chunk_duration_sec: float = 15.0,
    ) -> None:
        self.store = store
        self.worker = worker
        self.recordings_root = Path(recordings_root)
        self.recordings_root.mkdir(parents=True, exist_ok=True)
        self.chunk_duration_sec = chunk_duration_sec

        self._lock = threading.RLock()
        self._state: Literal["idle", "recording", "paused"] = "idle"
        self._pause_event = threading.Event()
        self._pa: Any = None
        self._mic_capture: _TrackCapture | None = None
        self._loopback_capture: Any = None
        self._active_job_id: str | None = None
        self._active_title: str | None = None
        self._mic_device_index: int | None = None
        self._loopback_device_index: int | None = None
        self._capture_mode: Literal["process_loopback", "device_loopback", "mic_only", "idle"] = "idle"
        self._target_process_id: int | None = None
        self._target_process_name: str | None = None
        self._accumulated_sec: float = 0.0
        self._segment_started_at: float | None = None
        self._last_error: str | None = None
        self._live_tap: Any = None
        self._session_hooks: list[Any] = []

    def attach_live_tap(self, live_tap: Any) -> None:
        """Attach a non-blocking LiveAudioTap to receive copies of live PCM buffers."""
        with self._lock:
            self._live_tap = live_tap

    def register_session_hook(self, hook: Any) -> None:
        """Register a callback object with on_session_start(job_id) / on_session_stop(job_id)."""
        with self._lock:
            self._session_hooks.append(hook)

    def _make_pcm_tap_callback(self, channel_label: Literal["Sen", "Karşı Taraf"]) -> Any:
        def _tap(pcm_bytes: bytes, sample_rate: int, channels: int) -> None:
            tap = self._live_tap
            if tap is not None and tap.enabled:
                tap.push_pcm(
                    channel_label=channel_label,
                    pcm_bytes=pcm_bytes,
                    sample_rate=sample_rate,
                    channels=channels,
                    timestamp_sec=self._current_elapsed_sec(),
                )
        return _tap

    def _current_elapsed_sec(self) -> float:
        elapsed = self._accumulated_sec
        if self._state == "recording" and self._segment_started_at is not None:
            elapsed += max(0.0, time.monotonic() - self._segment_started_at)
        return round(elapsed, 2)

    def status(self) -> RecorderStatus:
        """Return a snapshot of the current recording session."""
        with self._lock:
            return RecorderStatus(
                state=self._state,
                job_id=self._active_job_id,
                title=self._active_title,
                mic_device_index=self._mic_device_index,
                loopback_device_index=self._loopback_device_index,
                capture_mode=self._capture_mode,
                target_process_id=self._target_process_id,
                target_process_name=self._target_process_name,
                elapsed_sec=self._current_elapsed_sec(),
                mic_chunks=len(self._mic_capture.chunk_paths) if self._mic_capture else 0,
                loopback_chunks=(
                    len(self._loopback_capture.chunk_paths)
                    if self._loopback_capture
                    else 0
                ),
                error=self._last_error,
            )

    def start(
        self,
        *,
        title: str | None = None,
        mic_device_index: int | None = None,
        loopback_device_index: int | None = None,
        target_process_id: int | None = None,
        target_process_name: str | None = None,
    ) -> tuple[Job, RecorderStatus]:
        """Start a new dual-track chunked recording session (with optional Process Loopback)."""
        with self._lock:
            if self._state != "idle":
                raise RuntimeError("Aktif bir kayıt oturumu zaten devam ediyor.")
            if pyaudio is None and target_process_id is None:
                raise RuntimeError("PyAudioWPatch yüklü değil; canlı kayıt başlatılamaz.")
            if (
                mic_device_index is None
                and loopback_device_index is None
                and target_process_id is None
            ):
                devices = list_audio_devices()
                default_mic = next((d for d in devices.microphones if d.is_default), None)
                default_loop = next((d for d in devices.loopbacks if d.is_default), None)
                mic_device_index = (
                    default_mic.index
                    if default_mic
                    else (devices.microphones[0].index if devices.microphones else None)
                )
                loopback_device_index = (
                    default_loop.index
                    if default_loop
                    else (devices.loopbacks[0].index if devices.loopbacks else None)
                )
            if (
                mic_device_index is None
                and loopback_device_index is None
                and target_process_id is None
            ):
                raise RuntimeError("Kayıt için kullanılabilir ses cihazı bulunamadı.")

            session_title = (title or "").strip() or time.strftime(
                "Toplantı Kaydı %Y-%m-%d %H:%M"
            )
            job = self.store.create_job(
                title=session_title,
                source_type="live_dual_track",
                status=JobStatus.RECORDING,
            )
            audio_dir = self.recordings_root / job.id
            chunks_dir = audio_dir / "chunks"
            chunks_dir.mkdir(parents=True, exist_ok=True)
            job = self.store.update_job(job.id, audio_dir=str(audio_dir)) or job

            self._pause_event.clear()
            self._last_error = None
            pa = pyaudio.PyAudio() if pyaudio is not None else None
            mic_cap: _TrackCapture | None = None
            loop_cap: Any = None
            active_capture_mode: Literal[
                "process_loopback", "device_loopback", "mic_only", "idle"
            ] = "mic_only"
            effective_target_pid: int | None = None
            effective_target_name: str | None = None

            try:
                if mic_device_index is not None:
                    if pa is None:
                        raise RuntimeError("Mikrofon kaydı için PyAudioWPatch gereklidir.")
                    mic_cap = _TrackCapture(
                        pa=pa,
                        device_index=mic_device_index,
                        track_name="mic",
                        chunks_dir=chunks_dir,
                        chunk_duration_sec=self.chunk_duration_sec,
                        pause_event=self._pause_event,
                        on_pcm_chunk=self._make_pcm_tap_callback("Sen"),
                    )
                    mic_cap.start()

                # Channel 2: Try isolated Process Loopback first if target_process_id is specified;
                # cleanly fall back to device-level WASAPI loopback if unsupported or activation fails.
                process_loopback_ok = False
                if target_process_id is not None and is_process_loopback_supported():
                    try:
                        proc_cap = ProcessLoopbackCapture(
                            target_pid=target_process_id,
                            chunks_dir=chunks_dir,
                            chunk_duration_sec=self.chunk_duration_sec,
                            pause_event=self._pause_event,
                            on_pcm_chunk=self._make_pcm_tap_callback("Karşı Taraf"),
                        )
                        proc_cap.start()
                        loop_cap = proc_cap
                        process_loopback_ok = True
                        active_capture_mode = "process_loopback"
                        effective_target_pid = target_process_id
                        effective_target_name = (target_process_name or "").strip() or None
                    except Exception:  # noqa: BLE001
                        process_loopback_ok = False

                if not process_loopback_ok:
                    fallback_loop_idx = loopback_device_index
                    if fallback_loop_idx is None and target_process_id is not None and pa is not None:
                        devices = list_audio_devices()
                        def_loop = next((d for d in devices.loopbacks if d.is_default), None)
                        fallback_loop_idx = (
                            def_loop.index
                            if def_loop
                            else (devices.loopbacks[0].index if devices.loopbacks else None)
                        )
                    if fallback_loop_idx is not None and pa is not None:
                        loop_cap = _TrackCapture(
                            pa=pa,
                            device_index=fallback_loop_idx,
                            track_name="loopback",
                            chunks_dir=chunks_dir,
                            chunk_duration_sec=self.chunk_duration_sec,
                            pause_event=self._pause_event,
                            on_pcm_chunk=self._make_pcm_tap_callback("Karşı Taraf"),
                        )
                        loop_cap.start()
                        loopback_device_index = fallback_loop_idx
                        active_capture_mode = "device_loopback"
            except Exception as exc:
                if mic_cap is not None:
                    mic_cap.stop()
                if loop_cap is not None:
                    loop_cap.stop()
                if pa is not None:
                    try:
                        pa.terminate()
                    except Exception:  # noqa: BLE001
                        pass
                self.store.update_job(
                    job.id,
                    status=JobStatus.FAILED,
                    error_message=f"Ses cihazı açılamadı: {exc}",
                )
                raise RuntimeError(f"Ses cihazı açılamadı: {exc}") from exc

            self._pa = pa
            self._mic_capture = mic_cap
            self._loopback_capture = loop_cap
            self._active_job_id = job.id
            self._active_title = job.title
            self._mic_device_index = mic_device_index
            self._loopback_device_index = loopback_device_index
            self._capture_mode = active_capture_mode
            self._target_process_id = effective_target_pid
            self._target_process_name = effective_target_name
            self._accumulated_sec = 0.0
            self._segment_started_at = time.monotonic()
            self._state = "recording"

            for hook in list(self._session_hooks):
                try:
                    hook.on_session_start(job.id)
                except Exception:  # noqa: BLE001
                    pass

            return job, self.status()

    def pause(self) -> RecorderStatus:
        """Pause active recording without closing streams."""
        with self._lock:
            if self._state != "recording":
                raise RuntimeError("Duraklatılacak aktif kayıt yok.")
            if self._segment_started_at is not None:
                self._accumulated_sec += max(
                    0.0, time.monotonic() - self._segment_started_at
                )
                self._segment_started_at = None
            self._pause_event.set()
            self._state = "paused"
            if self._active_job_id:
                self.store.update_job(
                    self._active_job_id,
                    status=JobStatus.PAUSED,
                    duration_sec=round(self._accumulated_sec, 2),
                )
            return self.status()

    def resume(self) -> RecorderStatus:
        """Resume a paused recording session."""
        with self._lock:
            if self._state != "paused":
                raise RuntimeError("Devam ettirilecek duraklatılmış kayıt yok.")
            self._pause_event.clear()
            self._segment_started_at = time.monotonic()
            self._state = "recording"
            if self._active_job_id:
                self.store.update_job(self._active_job_id, status=JobStatus.RECORDING)
            return self.status()

    def stop(self, *, auto_enqueue: bool = True) -> Job:
        """Stop recording, merge chunks with FFmpeg, and optionally enqueue the job."""
        with self._lock:
            if self._state == "idle" or self._active_job_id is None:
                raise RuntimeError("Durdurulacak aktif kayıt yok.")

            job_id = self._active_job_id
            elapsed = self._current_elapsed_sec()
            mic_cap = self._mic_capture
            loop_cap = self._loopback_capture
            pa = self._pa

            self._mic_capture = None
            self._loopback_capture = None
            self._pa = None
            self._active_job_id = None
            self._active_title = None
            self._mic_device_index = None
            self._loopback_device_index = None
            self._capture_mode = "idle"
            self._target_process_id = None
            self._target_process_name = None
            self._accumulated_sec = 0.0
            self._segment_started_at = None
            self._pause_event.clear()
            self._state = "idle"

        if mic_cap is not None:
            mic_cap.stop()
        if loop_cap is not None:
            loop_cap.stop()
        if pa is not None:
            try:
                pa.terminate()
            except Exception:  # noqa: BLE001
                pass

        audio_dir = self.recordings_root / job_id
        mic_chunks = mic_cap.chunk_paths if mic_cap is not None else []
        loop_chunks = loop_cap.chunk_paths if loop_cap is not None else []

        try:
            mic_wav = concat_chunks_to_16k_mono(mic_chunks, audio_dir / "mic.wav")
            loop_wav = concat_chunks_to_16k_mono(loop_chunks, audio_dir / "loopback.wav")
            combined_wav = mix_tracks_to_combined(
                mic_wav, loop_wav, audio_dir / "combined.wav"
            )
        except Exception as exc:
            self._last_error = str(exc)
            failed_job = self.store.update_job(
                job_id,
                status=JobStatus.FAILED,
                duration_sec=elapsed,
                error_message=str(exc),
            )
            if failed_job is None:
                raise RuntimeError(str(exc)) from exc
            return failed_job

        measured_duration = max(
            elapsed,
            probe_wav_duration(combined_wav) if combined_wav else 0.0,
            probe_wav_duration(mic_wav) if mic_wav else 0.0,
            probe_wav_duration(loop_wav) if loop_wav else 0.0,
        )

        target_status = JobStatus.QUEUED if auto_enqueue else JobStatus.PAUSED
        updated = self.store.update_job(
            job_id,
            status=target_status,
            audio_dir=str(audio_dir),
            mic_path=str(mic_wav) if mic_wav else None,
            loopback_path=str(loop_wav) if loop_wav else None,
            merged_path=str(combined_wav) if combined_wav else None,
            duration_sec=round(measured_duration, 2),
            error_message=None,
        )
        if auto_enqueue:
            self.worker.notify()
        for hook in list(self._session_hooks):
            try:
                hook.on_session_stop(job_id)
            except Exception:  # noqa: BLE001
                pass
        assert updated is not None
        return updated

    def shutdown(self) -> None:
        """Safely stop any active stream during engine shutdown."""
        with self._lock:
            is_active = self._state != "idle"
        if is_active:
            try:
                self.stop(auto_enqueue=False)
            except Exception:  # noqa: BLE001
                pass
