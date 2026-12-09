"""Non-blocking live audio tap and utterance chunker for real-time Co-Pilot listening.

Design invariants:
- Strictly non-blocking: ``push_pcm`` uses a bounded deque/queue and drops the
  oldest packet on overflow so DualTrackRecorder disk writes are NEVER stalled.
- Quota-safe: silent buffers below the RMS speech gate are dropped without
  ever issuing an STT API request.
- 4 GB VRAM safe: live transcription uses configured remote cloud STT (0 VRAM)
  and never loads a second GPU Whisper model during active recording.
"""

from __future__ import annotations

import queue
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from engine.analysis.identity_extractor import (
    _SELF_INTRO_PATTERNS,
    _THIRD_PERSON_FOLLOW_RE,
    _is_valid_name_token,
    turkish_title_name,
)
from engine.audio.pipeline_local import format_timestamp
from engine.audio.stt_remote import (
    RemoteSttClient,
    RuntimeSecretsStore,
    SttConfigStore,
)

ChannelLabel = Literal["Sen", "Karşı Taraf"]


class LiveTranscriptLine(BaseModel):
    """Single real-time transcript utterance captured by LiveAudioTap."""

    id: str
    timestamp_sec: float
    timestamp_str: str
    channel_label: ChannelLabel
    text: str
    detected_intro_name: str | None = None


@dataclass
class _PcmPacket:
    channel_label: ChannelLabel
    pcm_bytes: bytes
    sample_rate: int
    channels: int
    timestamp_sec: float


def _detect_live_self_intro(text: str) -> str | None:
    """Lightweight deterministic check for 'Merhaba ben X' (display hint only, never enrolls)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    for pat in _SELF_INTRO_PATTERNS:
        match = pat.search(cleaned)
        if not match:
            continue
        token = match.group(1).strip()
        if not _is_valid_name_token(token):
            continue
        tail = cleaned[match.end(1) :]
        if _THIRD_PERSON_FOLLOW_RE.match(tail):
            continue
        return turkish_title_name(token)
    return None


def _pcm16_rms(pcm_bytes: bytes) -> float:
    if len(pcm_bytes) < 2:
        return 0.0
    samples = np.frombuffer(pcm_bytes[: (len(pcm_bytes) // 2) * 2], dtype=np.int16).astype(
        np.float32
    ) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


def _write_pcm_wav(path: Path, pcm_bytes: bytes, sample_rate: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(max(1, channels))
        wf.setsampwidth(2)
        wf.setframerate(max(8000, sample_rate))
        wf.writeframes(pcm_bytes)


class LiveAudioTap:
    """Bounded non-blocking PCM tap with energy-gated utterance chunking and cloud STT."""

    def __init__(
        self,
        *,
        stt_config_store: SttConfigStore,
        secrets_store: RuntimeSecretsStore,
        on_live_line: Callable[[LiveTranscriptLine], None] | None = None,
        remote_stt_client: RemoteSttClient | None = None,
        transcribe_wav_fn: Callable[[Path, ChannelLabel], str] | None = None,
        max_queue_size: int = 64,
        rms_speech_threshold: float = 0.006,
        min_chunk_sec: float = 4.0,
        max_chunk_sec: float = 14.0,
        silence_split_sec: float = 1.1,
    ) -> None:
        self.stt_config_store = stt_config_store
        self.secrets_store = secrets_store
        self.on_live_line = on_live_line
        self.remote_stt_client = remote_stt_client or RemoteSttClient(timeout_sec=30.0)
        self._transcribe_wav_fn = transcribe_wav_fn

        self.max_queue_size = max(4, int(max_queue_size))
        self.rms_speech_threshold = float(rms_speech_threshold)
        self.min_chunk_sec = float(min_chunk_sec)
        self.max_chunk_sec = float(max_chunk_sec)
        self.silence_split_sec = float(silence_split_sec)

        self._queue: queue.Queue[_PcmPacket | None] = queue.Queue(maxsize=self.max_queue_size)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._enabled = False
        self._lock = threading.RLock()
        self.dropped_packets: int = 0
        self.stt_calls: int = 0
        self.last_status: str = "idle"  # idle | listening | key_required | error

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            if not self._enabled:
                self.last_status = "idle"
            elif self._has_stt_capability():
                self.last_status = "listening"
            else:
                self.last_status = "key_required"

    def _has_stt_capability(self) -> bool:
        if self._transcribe_wav_fn is not None:
            return True
        cfg = self.stt_config_store.load()
        if cfg.mode != "remote_api":
            return False
        key = self.secrets_store.get_stt_key(cfg.provider)
        return bool(key and key.strip())

    def start(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="meetingcore-live-tap",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None

    def push_pcm(
        self,
        *,
        channel_label: ChannelLabel,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        timestamp_sec: float,
    ) -> bool:
        """Non-blocking push from recorder audio thread; drops oldest packet if queue is full."""
        if not self.enabled or not pcm_bytes:
            return False

        pkt = _PcmPacket(
            channel_label=channel_label,
            pcm_bytes=pcm_bytes,
            sample_rate=sample_rate,
            channels=channels,
            timestamp_sec=max(0.0, float(timestamp_sec)),
        )
        try:
            self._queue.put_nowait(pkt)
            return True
        except queue.Full:
            # Drop oldest packet so recording thread is NEVER blocked
            try:
                self._queue.get_nowait()
                self.dropped_packets += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(pkt)
                return True
            except queue.Full:
                self.dropped_packets += 1
                return False

    def _transcribe_buffer(
        self,
        channel_label: ChannelLabel,
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        start_ts: float,
    ) -> LiveTranscriptLine | None:
        if not pcm_bytes:
            return None
        if _pcm16_rms(pcm_bytes) < self.rms_speech_threshold:
            return None

        if not self._has_stt_capability():
            self.last_status = "key_required"
            return None

        self.last_status = "listening"
        self.stt_calls += 1

        with tempfile.TemporaryDirectory(prefix="mc_live_chunk_") as tmp_dir:
            wav_path = Path(tmp_dir) / "chunk.wav"
            _write_pcm_wav(wav_path, pcm_bytes, sample_rate, channels)
            try:
                if self._transcribe_wav_fn is not None:
                    text = (self._transcribe_wav_fn(wav_path, channel_label) or "").strip()
                else:
                    cfg = self.stt_config_store.load()
                    api_key = self.secrets_store.get_stt_key(cfg.provider) or ""
                    res = self.remote_stt_client.transcribe(
                        wav_path,
                        settings=cfg,
                        api_key=api_key,
                        language=cfg.language,
                    )
                    text = " ".join(s.text.strip() for s in res.segments if s.text.strip()).strip()
            except Exception:  # noqa: BLE001
                self.last_status = "error"
                return None

        if not text:
            return None

        line = LiveTranscriptLine(
            id=f"live_{uuid.uuid4().hex[:10]}",
            timestamp_sec=round(start_ts, 2),
            timestamp_str=format_timestamp(start_ts),
            channel_label=channel_label,
            text=text,
            detected_intro_name=_detect_live_self_intro(text),
        )
        if self.on_live_line is not None:
            try:
                self.on_live_line(line)
            except Exception:  # noqa: BLE001
                pass
        return line

    def _worker_loop(self) -> None:
        # Per-channel rolling utterance buffers
        buffers: dict[ChannelLabel, dict[str, Any]] = {}

        def _flush_channel(ch: ChannelLabel) -> None:
            state = buffers.pop(ch, None)
            if not state or not state["has_speech"]:
                return
            pcm = b"".join(state["chunks"])
            self._transcribe_buffer(
                ch,
                pcm,
                state["sample_rate"],
                state["channels"],
                state["start_ts"],
            )

        while not self._stop_event.is_set():
            try:
                pkt = self._queue.get(timeout=0.35)
            except queue.Empty:
                # Flush any buffered channel that has been silent past silence_split_sec
                now = time.monotonic()
                for ch in list(buffers.keys()):
                    st = buffers[ch]
                    if st["has_speech"] and (now - st["last_speech_at"]) >= self.silence_split_sec:
                        if st["duration_sec"] >= self.min_chunk_sec:
                            _flush_channel(ch)
                continue

            if pkt is None:
                break

            ch = pkt.channel_label
            rms = _pcm16_rms(pkt.pcm_bytes)
            frame_bytes = max(2, pkt.channels * 2)
            pkt_dur = len(pkt.pcm_bytes) / float(max(1, pkt.sample_rate * frame_bytes))
            is_speech = rms >= self.rms_speech_threshold

            st = buffers.get(ch)
            if st is None:
                if not is_speech:
                    # Do not accumulate leading silence
                    continue
                st = {
                    "chunks": [],
                    "sample_rate": pkt.sample_rate,
                    "channels": pkt.channels,
                    "start_ts": pkt.timestamp_sec,
                    "duration_sec": 0.0,
                    "silence_sec": 0.0,
                    "has_speech": False,
                    "last_speech_at": time.monotonic(),
                }
                buffers[ch] = st

            st["chunks"].append(pkt.pcm_bytes)
            st["duration_sec"] += pkt_dur
            if is_speech:
                st["has_speech"] = True
                st["silence_sec"] = 0.0
                st["last_speech_at"] = time.monotonic()
            else:
                st["silence_sec"] += pkt_dur

            should_flush = (
                st["has_speech"]
                and (
                    st["duration_sec"] >= self.max_chunk_sec
                    or (
                        st["duration_sec"] >= self.min_chunk_sec
                        and st["silence_sec"] >= self.silence_split_sec
                    )
                )
            )
            if should_flush:
                _flush_channel(ch)

        # Drain remaining speech on stop
        for ch in list(buffers.keys()):
            _flush_channel(ch)
