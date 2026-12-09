"""Hybrid cloud/local 4 GB VRAM-safe audio pipeline (VAD + STT + ECAPA-TDNN + Turn Grouping)."""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from engine.audio.hardware import HardwareProfile, HardwareProfiler
from engine.audio.recorder import probe_wav_duration
from engine.audio.stt_remote import (
    RemoteSttClient,
    RemoteSttError,
    RuntimeSecretsStore,
    SttConfigStore,
    SttSettings,
    format_vocabulary_prompt,
    preprocess_audio_for_stt,
    preprocess_audio_for_voiceprint,
)
from engine.audio.voiceprint import (
    DEFAULT_MATCH_THRESHOLD,
    MIN_NEW_CLUSTER_DURATION_SEC,
    ECAPAEmbeddingExtractor,
    SpeakerProfileStore,
    cluster_and_match_segments,
    is_audio_silent,
    l2_normalize,
    load_wav_mono_16k,
    match_centroids_against_profiles,
)
from engine.audio.vram import release_vram
from engine.queue.models import Job
from engine.queue.pipeline import AudioPipeline, CancellationToken

DEFAULT_TURN_MAX_GAP_SEC = 2.5
_DEDUP_WHITESPACE_RE = re.compile(r"\s+")
_DEDUP_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_REPEATED_PHRASE_RE = re.compile(r"\b(.{2,40}?)(?:[\s,.;!?]+\1){2,}\b", re.IGNORECASE | re.UNICODE)


class TranscriptWord(BaseModel):
    """Word-level timestamp entry inside a segment or turn sub-segment."""

    word: str
    start: float
    end: float


class TranscriptCorrection(BaseModel):
    """Audit trail entry for a single contextual/semantic transcript repair."""

    original: str
    corrected: str
    reason: str = ""


class TranscriptSegment(BaseModel):
    """Single diarized and speaker-matched transcript segment."""

    start: float
    end: float
    timestamp_str: str = ""
    speaker: str = "Konuşmacı 1"
    confidence: float = 0.0
    channel: str = "mixed"
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)


class TurnSubSegment(BaseModel):
    """Sub-segment preserved inside a grouped turn for millisecond-accurate 60 FPS sync."""

    start: float
    end: float
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)


class TranscriptTurn(BaseModel):
    """Grouped speaker turn combining consecutive utterances within <= 2.5s."""

    turn_id: str
    start: float
    end: float
    timestamp_range: str
    speaker: str
    avg_confidence: float
    channel: str
    raw_text: str
    text: str
    corrections: list[TranscriptCorrection] = Field(default_factory=list)
    segments: list[TurnSubSegment] = Field(default_factory=list)


class TranscriptDocument(BaseModel):
    """Standard transcript.json output schema for downstream analysis and UI reading."""

    job_id: str
    language: str = "tr"
    duration_sec: float = 0.0
    hardware_tier: str = "gpu_none"
    model_used: str = "small"
    stt_mode: str = "local"
    stt_provider: str = "faster_whisper"
    stt_engine_used: str = ""
    stt_fallback_used: bool = False
    stt_fallback_reason: str | None = None
    fallback_reason: str | None = None
    repaired: bool = False
    segments: list[TranscriptSegment] = Field(default_factory=list)
    turns: list[TranscriptTurn] = Field(default_factory=list)


@dataclass
class _RawSegment:
    start: float
    end: float
    text: str
    channel: str
    wav_path: Path
    words: list[TranscriptWord] = field(default_factory=list)


def tighten_segment_timestamps(
    start: float,
    end: float,
    words: list[TranscriptWord],
) -> tuple[float, float]:
    """Snap segment start/end to first/last word timestamps to eliminate leading silence drift."""
    if words:
        w_start = max(0.0, float(words[0].start))
        w_end = max(w_start, float(words[-1].end))
        return round(w_start, 3), round(w_end, 3)
    s = max(0.0, float(start))
    e = max(s, float(end))
    return round(s, 3), round(e, 3)


def format_timestamp(seconds: float) -> str:
    """Format seconds as [MM:SS] (or [HH:MM:SS] if >= 1 hour)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def format_timestamp_plain(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS if >= 1 hour) without brackets."""
    return format_timestamp(seconds).strip("[]")


def format_timestamp_range(start_sec: float, end_sec: float) -> str:
    """Format a turn start/end range as 'MM:SS – MM:SS' (or 'MM:SS' if identical)."""
    s = format_timestamp_plain(start_sec)
    e = format_timestamp_plain(end_sec)
    return s if s == e else f"{s} – {e}"


def _normalize_for_dedup(text: str) -> str:
    cleaned = _DEDUP_PUNCT_RE.sub(" ", text.casefold())
    return _DEDUP_WHITESPACE_RE.sub(" ", cleaned).strip()


def clean_hallucinated_repeats(text: str) -> str:
    """Collapse 3+ consecutive repetitions of the exact same word/phrase inside a segment."""
    cleaned = _DEDUP_WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ""
    return _REPEATED_PHRASE_RE.sub(r"\1", cleaned).strip()


def _is_garbage_segment(text: str, duration_sec: float) -> bool:
    """Drop empty, pure-punctuation, or ultra-short broken single-character noise segments."""
    norm = _normalize_for_dedup(text)
    if not norm:
        return True
    compact = norm.replace(" ", "")
    if len(compact) <= 1 and duration_sec < 0.35:
        return True
    return False


def deduplicate_raw_segments(
    segments: list[_RawSegment],
    *,
    similarity_threshold: float = 0.90,
) -> list[_RawSegment]:
    """Drop garbage micro-fragments and consecutive identical/hallucinated Whisper repetitions."""
    kept: list[_RawSegment] = []
    prev_norm = ""

    for seg in segments:
        cleaned_text = clean_hallucinated_repeats(seg.text)
        if not cleaned_text:
            continue
        seg_dur = max(0.0, float(seg.end) - float(seg.start))
        if _is_garbage_segment(cleaned_text, seg_dur):
            continue
        norm = _normalize_for_dedup(cleaned_text)
        if not norm:
            continue

        if prev_norm:
            if norm == prev_norm:
                continue
            # Only apply fuzzy near-duplicate removal to multi-word/longer hallucinations
            # so distinct short replies are never mistakenly dropped
            if len(norm) >= 8 and len(prev_norm) >= 8:
                ratio = difflib.SequenceMatcher(None, prev_norm, norm).ratio()
                if ratio >= similarity_threshold:
                    continue

        kept.append(
            _RawSegment(
                start=seg.start,
                end=seg.end,
                text=cleaned_text,
                channel=seg.channel,
                wav_path=seg.wav_path,
                words=list(seg.words),
            )
        )
        prev_norm = norm

    return kept


def group_segments_into_turns(
    segments: list[TranscriptSegment],
    *,
    max_gap_sec: float = DEFAULT_TURN_MAX_GAP_SEC,
) -> list[TranscriptTurn]:
    """Combine consecutive same-speaker segments separated by <= max_gap_sec into fluent turns."""
    if not segments:
        return []

    turns: list[TranscriptTurn] = []
    bucket: list[TranscriptSegment] = [segments[0]]

    def _flush(items: list[TranscriptSegment], turn_index: int) -> TranscriptTurn:
        start = round(items[0].start, 3)
        end = round(items[-1].end, 3)
        joined = " ".join(s.text.strip() for s in items if s.text.strip()).strip()
        confs = [float(s.confidence) for s in items if float(s.confidence) > 0.0]
        avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        sub_segments = [
            TurnSubSegment(
                start=round(s.start, 3),
                end=round(s.end, 3),
                text=s.text.strip(),
                words=list(s.words),
            )
            for s in items
            if s.text.strip()
        ]
        return TranscriptTurn(
            turn_id=f"turn_{turn_index:03d}",
            start=start,
            end=end,
            timestamp_range=format_timestamp_range(start, end),
            speaker=items[0].speaker,
            avg_confidence=avg_conf,
            channel=items[0].channel,
            raw_text=joined,
            text=joined,
            corrections=[],
            segments=sub_segments,
        )

    for seg in segments[1:]:
        prev = bucket[-1]
        gap = seg.start - prev.end
        if seg.speaker == prev.speaker and gap <= max_gap_sec:
            bucket.append(seg)
        else:
            turns.append(_flush(bucket, len(turns) + 1))
            bucket = [seg]

    if bucket:
        turns.append(_flush(bucket, len(turns) + 1))

    return turns


def ensure_transcript_turns(doc: TranscriptDocument) -> TranscriptDocument:
    """Populate turns (and sub-segments) from segments for legacy transcript.json files."""
    if not doc.turns and doc.segments:
        doc = doc.model_copy(update={"turns": group_segments_into_turns(doc.segments)})
    elif doc.turns:
        needs_sub = any(not t.segments for t in doc.turns)
        if needs_sub:
            patched_turns: list[TranscriptTurn] = []
            for t in doc.turns:
                if t.segments:
                    patched_turns.append(t)
                    continue
                overlapping = [
                    TurnSubSegment(
                        start=round(s.start, 3),
                        end=round(s.end, 3),
                        text=s.text.strip(),
                        words=list(s.words),
                    )
                    for s in doc.segments
                    if s.speaker == t.speaker and s.start >= t.start - 0.05 and s.end <= t.end + 0.05
                ]
                if not overlapping:
                    overlapping = [
                        TurnSubSegment(
                            start=round(t.start, 3),
                            end=round(t.end, 3),
                            text=t.text,
                            words=[],
                        )
                    ]
                patched_turns.append(t.model_copy(update={"segments": overlapping}))
            doc = doc.model_copy(update={"turns": patched_turns})
    return doc


def rename_speaker_in_transcript(
    doc: TranscriptDocument,
    *,
    old_name: str,
    new_name: str,
) -> TranscriptDocument:
    """Rename a speaker label across all segments and turns in a TranscriptDocument."""
    clean_old = old_name.strip()
    clean_new = new_name.strip()
    if not clean_old or not clean_new:
        raise ValueError("Eski ve yeni konuşmacı adları boş olamaz.")

    doc = ensure_transcript_turns(doc)
    updated_segments = [
        seg.model_copy(update={"speaker": clean_new}) if seg.speaker == clean_old else seg
        for seg in doc.segments
    ]
    updated_turns = [
        turn.model_copy(update={"speaker": clean_new}) if turn.speaker == clean_old else turn
        for turn in doc.turns
    ]
    return doc.model_copy(update={"segments": updated_segments, "turns": updated_turns})


def apply_repaired_turns(
    doc: TranscriptDocument,
    repaired_turns: list[dict[str, Any]],
) -> TranscriptDocument:
    """Apply contextual/semantic repairs to turns while preserving raw_text untouched."""
    doc = ensure_transcript_turns(doc)
    repair_map: dict[str, dict[str, Any]] = {}
    repair_by_num: dict[int, dict[str, Any]] = {}
    for item in repaired_turns:
        if not isinstance(item, dict):
            continue
        raw_tid = item.get("turn_id")
        tid = str(raw_tid if raw_tid is not None else "").strip()
        if tid:
            repair_map[tid] = item
            digits = re.sub(r"\D", "", tid)
            if digits:
                repair_by_num[int(digits)] = item

    new_turns: list[TranscriptTurn] = []
    for idx, turn in enumerate(doc.turns, start=1):
        patch = repair_map.get(turn.turn_id)
        if patch is None:
            digits = re.sub(r"\D", "", turn.turn_id)
            num_key = int(digits) if digits else idx
            patch = repair_by_num.get(num_key)
        if patch is None:
            new_turns.append(turn)
            continue

        repaired_text = str(
            patch.get("repaired_text") if "repaired_text" in patch else patch.get("text", turn.text)
        ).strip()
        if not repaired_text:
            repaired_text = turn.raw_text

        raw_corrections = patch.get("corrections") or []
        validated_corrections: list[TranscriptCorrection] = []
        if isinstance(raw_corrections, list):
            for c in raw_corrections:
                if isinstance(c, dict) and c.get("original") and c.get("corrected"):
                    validated_corrections.append(
                        TranscriptCorrection(
                            original=str(c["original"]),
                            corrected=str(c["corrected"]),
                            reason=str(c.get("reason") or ""),
                        )
                    )

        # Preserve raw_text strictly; update only text and corrections
        new_turns.append(
            turn.model_copy(
                update={
                    "text": repaired_text,
                    "corrections": validated_corrections,
                }
            )
        )

    return doc.model_copy(update={"turns": new_turns, "repaired": True})


def save_transcript_atomic(path: Path, doc: TranscriptDocument) -> None:
    """Atomically write a TranscriptDocument to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(doc.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def save_embeddings_npz(
    path: Path,
    *,
    segment_starts: list[float],
    segment_ends: list[float],
    segment_cluster_ids: list[int],
    segment_embeddings: list[np.ndarray | None],
    cluster_ids: np.ndarray,
    cluster_centroids: np.ndarray,
    cluster_first_starts: np.ndarray,
) -> Path:
    """Atomically persist segment embeddings, cluster IDs, and centroids into embeddings.npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dim = 0
    for vec in segment_embeddings:
        if vec is not None and vec.size > 0:
            dim = int(vec.size)
            break
    if dim == 0 and cluster_centroids.ndim == 2 and cluster_centroids.shape[1] > 0:
        dim = int(cluster_centroids.shape[1])

    n_segs = len(segment_starts)
    emb_mat = np.zeros((n_segs, dim), dtype=np.float32) if dim > 0 else np.zeros((n_segs, 0), dtype=np.float32)
    has_emb = np.zeros((n_segs,), dtype=bool)
    for i, vec in enumerate(segment_embeddings):
        if vec is not None and dim > 0 and vec.size == dim:
            emb_mat[i] = l2_normalize(vec)
            has_emb[i] = True

    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        segment_starts=np.asarray(segment_starts, dtype=np.float32),
        segment_ends=np.asarray(segment_ends, dtype=np.float32),
        segment_cluster_ids=np.asarray(segment_cluster_ids, dtype=np.int32),
        segment_embeddings=emb_mat,
        segment_has_embedding=has_emb,
        cluster_ids=np.asarray(cluster_ids, dtype=np.int32),
        cluster_centroids=np.asarray(cluster_centroids, dtype=np.float32),
        cluster_first_starts=np.asarray(cluster_first_starts, dtype=np.float32),
    )
    tmp_path.replace(path)
    return path


def rematch_job_transcript(
    job_dir: Path,
    speaker_store: SpeakerProfileStore,
    *,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> TranscriptDocument:
    """Zero-VRAM, zero-API CPU rematch of saved cluster centroids against current SpeakerProfileStore.

    Updates speaker labels in transcript.json atomically while strictly preserving
    raw_text, text, corrections, repaired flag, and word-level timestamps.
    """
    transcript_path = job_dir / "transcript.json"
    embeddings_path = job_dir / "embeddings.npz"
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transkript dosyası bulunamadı: {transcript_path}")
    if not embeddings_path.exists():
        raise FileNotFoundError(
            "Bu kayıt için embeddings.npz ses vektörleri bulunamadı. Önce 'Baştan Tara' çalıştırın."
        )

    raw = json.loads(transcript_path.read_text(encoding="utf-8"))
    doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))

    with np.load(embeddings_path) as data:
        cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int32)
        cluster_centroids = np.asarray(data["cluster_centroids"], dtype=np.float32)
        cluster_first_starts = np.asarray(data["cluster_first_starts"], dtype=np.float32)
        seg_cluster_ids = [int(x) for x in data["segment_cluster_ids"].tolist()]

    enrolled_cache = speaker_store.load_embeddings()
    centroid_map = match_centroids_against_profiles(
        cluster_ids,
        cluster_centroids,
        cluster_first_starts,
        enrolled_cache,
        threshold=threshold,
    )

    updated_segments: list[TranscriptSegment] = []
    for idx, seg in enumerate(doc.segments):
        cid = seg_cluster_ids[idx] if idx < len(seg_cluster_ids) else -1
        if cid in centroid_map:
            new_speaker, new_conf = centroid_map[cid]
            updated_segments.append(
                seg.model_copy(update={"speaker": new_speaker, "confidence": new_conf})
            )
        else:
            updated_segments.append(seg)

    # Map existing turn repairs so contextual text & corrections survive rematch intact
    old_turns_by_raw: dict[str, TranscriptTurn] = {}
    old_turns_list = list(doc.turns)
    for t in old_turns_list:
        old_turns_by_raw[t.raw_text.strip()] = t

    rebuilt_turns = group_segments_into_turns(updated_segments)
    preserved_turns: list[TranscriptTurn] = []
    for turn in rebuilt_turns:
        exact = old_turns_by_raw.get(turn.raw_text.strip())
        if exact is not None:
            preserved_turns.append(
                turn.model_copy(
                    update={
                        "text": exact.text,
                        "corrections": list(exact.corrections),
                    }
                )
            )
            continue

        # If two old turns merged into one turn after rematch, combine their repaired text & corrections
        overlapping_old = [
            ot
            for ot in old_turns_list
            if ot.start >= turn.start - 0.05 and ot.end <= turn.end + 0.05
        ]
        if overlapping_old and any(ot.text != ot.raw_text or ot.corrections for ot in overlapping_old):
            merged_text = " ".join(ot.text.strip() for ot in overlapping_old if ot.text.strip()).strip()
            merged_corr: list[TranscriptCorrection] = []
            for ot in overlapping_old:
                merged_corr.extend(ot.corrections)
            preserved_turns.append(
                turn.model_copy(
                    update={
                        "text": merged_text or turn.text,
                        "corrections": merged_corr,
                    }
                )
            )
        else:
            preserved_turns.append(turn)

    updated_doc = doc.model_copy(
        update={
            "segments": updated_segments,
            "turns": preserved_turns,
        }
    )
    save_transcript_atomic(transcript_path, updated_doc)
    return updated_doc


def _register_windows_cuda_dll_dirs() -> None:
    """Ensure PyTorch/NVIDIA CUDA DLL folders are discoverable by ctranslate2 on Windows."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    try:
        import torch  # noqa: PLC0415

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception:  # noqa: BLE001
        pass


def _torch_cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _default_whisper_factory(
    model_name: str,
    device: str,
    compute_type: str,
    download_root: Path,
) -> Any:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    _register_windows_cuda_dll_dirs()
    from faster_whisper import WhisperModel  # noqa: PLC0415

    download_root.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=str(download_root),
    )


class SequentialLocalAudioPipeline(AudioPipeline):
    """Hybrid cloud/local sequential audio pipeline designed for 4 GB VRAM GPUs.

    Enforces strict single-model GPU residency:
      Phase A: Cloud STT (48 kbps MP3) OR Silero VAD + faster-whisper (GPU int8) -> full VRAM release
      Phase B: ECAPA-TDNN voiceprint extraction on raw 16 kHz WAV & cluster merge -> full VRAM release
    """

    def __init__(
        self,
        *,
        workspace_dir: Path | None = None,
        speaker_store: SpeakerProfileStore | None = None,
        hardware_profiler: HardwareProfiler | None = None,
        language: str = "tr",
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        whisper_model_override: str | None = None,
        whisper_factory: Callable[[str, str, str], Any] | None = None,
        embedding_extractor_factory: Callable[[], Any] | None = None,
        vram_cleaner: Callable[[], None] | None = None,
        cuda_available_fn: Callable[[], bool] | None = None,
        secrets_store: RuntimeSecretsStore | None = None,
        stt_config_store: SttConfigStore | None = None,
        remote_stt_client: RemoteSttClient | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.workspace_dir = (
            Path(workspace_dir) if workspace_dir else (project_root / "workspace_data")
        )
        self.models_dir = self.workspace_dir / "models"
        self.speaker_store = speaker_store or SpeakerProfileStore(
            voiceprints_dir=self.workspace_dir / "voiceprints"
        )
        self.hardware_profiler = hardware_profiler or HardwareProfiler()
        self.language = language
        self.match_threshold = match_threshold
        self.whisper_model_override = whisper_model_override
        self._whisper_factory = whisper_factory
        self._embedding_extractor_factory = embedding_extractor_factory
        self._vram_cleaner = vram_cleaner or release_vram
        self._cuda_available_fn = cuda_available_fn or _torch_cuda_available
        self.secrets_store = secrets_store or RuntimeSecretsStore()
        self.stt_config_store = stt_config_store or SttConfigStore(self.workspace_dir)
        self.remote_stt_client = remote_stt_client or RemoteSttClient()

    def _resolve_tracks(self, job: Job) -> list[tuple[str, Path]]:
        """Select active audio tracks for dual-track recordings or uploaded files."""
        tracks: list[tuple[str, Path]] = []

        if job.source_type == "live_dual_track":
            if job.mic_path:
                mic_p = Path(job.mic_path)
                if mic_p.exists() and not is_audio_silent(mic_p):
                    tracks.append(("room_mic", mic_p))
            if job.loopback_path:
                loop_p = Path(job.loopback_path)
                if loop_p.exists() and not is_audio_silent(loop_p):
                    tracks.append(("remote_loopback", loop_p))
            if not tracks and job.merged_path:
                merged_p = Path(job.merged_path)
                if merged_p.exists():
                    tracks.append(("mixed", merged_p))
        else:
            if job.merged_path:
                merged_p = Path(job.merged_path)
                if merged_p.exists():
                    tracks.append(("mixed", merged_p))
            elif job.mic_path:
                mic_p = Path(job.mic_path)
                if mic_p.exists():
                    tracks.append(("room_mic", mic_p))

        if not tracks:
            raise FileNotFoundError(
                f"İş '{job.id}' için işlenecek geçerli bir ses dosyası bulunamadı."
            )
        return tracks

    def _is_whisper_model_cached(self, model_name: str) -> bool:
        """Return True if a Faster-Whisper model snapshot with model.bin is cached locally."""
        whisper_dir = self.models_dir / "whisper"
        if not whisper_dir.is_dir():
            return False
        needle = f"faster-whisper-{model_name}".lower()
        for entry in whisper_dir.iterdir():
            if entry.is_dir() and needle in entry.name.lower():
                if any(entry.rglob("model.bin")):
                    return True
        return False

    def resolve_local_whisper_config(self, hardware: HardwareProfile) -> tuple[str, str, str]:
        """Select (model_name, device, compute_type) from HardwareProfile and CUDA state."""
        cuda_ok = self._cuda_available_fn()
        env_override = os.environ.get("MEETINGCORE_WHISPER_MODEL", "").strip() or None
        explicit_override = self.whisper_model_override or env_override

        if hardware.tier_level == 0 or not cuda_ok:
            model_name = explicit_override or "small"
            return model_name, "cpu", "int8"

        recommended = explicit_override or hardware.recommended_whisper

        # Avoid stalling real local runs on a multi-GB download when a fast cached model is ready.
        if (
            self._whisper_factory is None
            and explicit_override is None
            and not self._is_whisper_model_cached(recommended)
        ):
            for fallback in ("medium", "small"):
                if self._is_whisper_model_cached(fallback):
                    recommended = fallback
                    break

        if hardware.tier_level == 1:
            return recommended, "cuda", "int8"

        return recommended, "cuda", hardware.compute_type

    def _select_whisper_config(self, hardware: HardwareProfile) -> tuple[str, str, str]:
        return self.resolve_local_whisper_config(hardware)

    def _create_whisper_model(
        self,
        model_name: str,
        device: str,
        compute_type: str,
    ) -> Any:
        if self._whisper_factory is not None:
            return self._whisper_factory(model_name, device, compute_type)
        return _default_whisper_factory(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            download_root=self.models_dir / "whisper",
        )

    def _create_embedding_extractor(self) -> Any:
        if self._embedding_extractor_factory is not None:
            return self._embedding_extractor_factory()
        return ECAPAEmbeddingExtractor(
            model_cache_dir=self.models_dir / "ecapa_tdnn",
        )

    def _clear_vram(self) -> None:
        self._vram_cleaner()

    def transcript_path_for(self, job_id: str) -> Path:
        """Return the canonical transcript.json output path for a job."""
        return self.workspace_dir / "jobs" / job_id / "transcript.json"

    def embeddings_path_for(self, job_id: str) -> Path:
        """Return the canonical embeddings.npz output path for a job."""
        return self.workspace_dir / "jobs" / job_id / "embeddings.npz"

    def _transcribe_local(
        self,
        *,
        tracks: list[tuple[str, Path]],
        duration_sec: float,
        hardware: HardwareProfile,
        stt_settings: SttSettings,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> tuple[list[_RawSegment], str, str]:
        """Run Phase A locally with FFmpeg acoustic preprocessing + Silero VAD + faster-whisper."""
        model_name, device, compute_type = self._select_whisper_config(hardware)
        raw_segments: list[_RawSegment] = []
        detected_language = stt_settings.language or self.language
        whisper_model: Any = None
        vocab_prompt = format_vocabulary_prompt(stt_settings.vocabulary_prompt) or None

        try:
            whisper_model = self._create_whisper_model(model_name, device, compute_type)
            total_tracks = len(tracks)

            with tempfile.TemporaryDirectory(prefix="mc_local_stt_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                for track_idx, (channel, wav_path) in enumerate(tracks):
                    cancel_token.check()
                    # Create a temporary cleaned 16 kHz mono WAV for STT; raw wav_path stays untouched
                    stt_wav_path = wav_path
                    try:
                        stt_wav_path = preprocess_audio_for_stt(
                            wav_path,
                            tmp_root / str(track_idx) / wav_path.name,
                        )
                    except Exception:  # noqa: BLE001
                        stt_wav_path = wav_path

                    if self._whisper_factory is None:
                        audio_input: Any = load_wav_mono_16k(stt_wav_path)[0]
                    else:
                        audio_input = str(stt_wav_path)

                    transcribe_kwargs: dict[str, Any] = {
                        "language": detected_language,
                        "vad_filter": True,
                        "vad_parameters": {
                            "threshold": 0.25,
                            "min_speech_duration_ms": 150,
                            "min_silence_duration_ms": 400,
                            "speech_pad_ms": 300,
                        },
                        "condition_on_previous_text": False,
                        "word_timestamps": True,
                        "temperature": 0.0,
                        "no_speech_threshold": 0.75,
                        "hallucination_silence_threshold": 1.5,
                    }
                    if vocab_prompt:
                        transcribe_kwargs["initial_prompt"] = vocab_prompt

                    try:
                        segments_iter, info = whisper_model.transcribe(audio_input, **transcribe_kwargs)
                    except TypeError:
                        # Compatibility fallback if a custom or older whisper wrapper rejects newer kwargs
                        for opt_key in ("hallucination_silence_threshold", "word_timestamps", "temperature"):
                            transcribe_kwargs.pop(opt_key, None)
                        segments_iter, info = whisper_model.transcribe(audio_input, **transcribe_kwargs)

                    if info is not None and getattr(info, "language", None):
                        detected_language = str(info.language)

                    track_base = 15.0 + (45.0 * track_idx / total_tracks)
                    track_span = 45.0 / total_tracks
                    track_segments: list[_RawSegment] = []

                    for seg in segments_iter:
                        cancel_token.check()
                        text = str(getattr(seg, "text", "")).strip()
                        if not text:
                            continue
                        raw_start = max(0.0, float(getattr(seg, "start", 0.0)))
                        raw_end = max(raw_start, float(getattr(seg, "end", raw_start)))
                        seg_words: list[TranscriptWord] = []
                        raw_words = getattr(seg, "words", None)
                        if isinstance(raw_words, list):
                            for w in raw_words:
                                w_text = str(getattr(w, "word", "") if not isinstance(w, dict) else w.get("word", "")).strip()
                                if not w_text:
                                    continue
                                w_s = float(getattr(w, "start", raw_start) if not isinstance(w, dict) else w.get("start", raw_start))
                                w_e = float(getattr(w, "end", w_s) if not isinstance(w, dict) else w.get("end", w_s))
                                seg_words.append(
                                    TranscriptWord(
                                        word=w_text,
                                        start=round(max(0.0, w_s), 3),
                                        end=round(max(max(0.0, w_s), w_e), 3),
                                    )
                                )
                        start, end = tighten_segment_timestamps(raw_start, raw_end, seg_words)
                        track_segments.append(
                            _RawSegment(
                                start=start,
                                end=end,
                                text=text,
                                channel=channel,
                                wav_path=wav_path,  # ALWAYS original untouched WAV for ECAPA-TDNN
                                words=seg_words,
                            )
                        )
                        ratio = min(1.0, end / max(duration_sec, 0.1))
                        on_progress(min(60, int(track_base + ratio * track_span)))

                    raw_segments.extend(deduplicate_raw_segments(track_segments))
        finally:
            del whisper_model
            self._clear_vram()

        return raw_segments, detected_language, model_name

    def _transcribe_remote(
        self,
        *,
        tracks: list[tuple[str, Path]],
        stt_settings: SttSettings,
        api_key: str,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> tuple[list[_RawSegment], str, str]:
        """Run Phase A via remote cloud STT (preprocessed + CBR 64 kbps MP3 + >20 MB ffprobe chunking)."""
        raw_segments: list[_RawSegment] = []
        detected_language = stt_settings.language or self.language
        used_model = stt_settings.model
        total_tracks = len(tracks)

        for track_idx, (channel, wav_path) in enumerate(tracks):
            cancel_token.check()
            result = self.remote_stt_client.transcribe(
                wav_path,
                settings=stt_settings,
                api_key=api_key,
                language=detected_language,
            )
            detected_language = result.language or detected_language
            used_model = result.model or used_model

            track_segments: list[_RawSegment] = []
            for seg in result.segments:
                if not seg.text.strip():
                    continue
                seg_words = [
                    TranscriptWord(word=w.word, start=round(w.start, 3), end=round(w.end, 3))
                    for w in seg.words
                    if w.word.strip()
                ]
                start, end = tighten_segment_timestamps(seg.start, seg.end, seg_words)
                track_segments.append(
                    _RawSegment(
                        start=start,
                        end=end,
                        text=seg.text,
                        channel=channel,
                        wav_path=wav_path,  # ALWAYS original untouched WAV for ECAPA-TDNN
                        words=seg_words,
                    )
                )
            raw_segments.extend(deduplicate_raw_segments(track_segments))
            on_progress(min(60, int(15 + ((track_idx + 1) / total_tracks) * 45)))

        return raw_segments, detected_language, used_model

    def process(
        self,
        job: Job,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> None:
        """Execute Phase A (Cloud or Local STT) -> Phase B (Local ECAPA-TDNN + Merge) -> transcript.json."""
        cancel_token.check()
        on_progress(5)

        tracks = self._resolve_tracks(job)
        durations = [probe_wav_duration(path) for _, path in tracks]
        duration_sec = max(durations) if durations else float(job.duration_sec or 0.0)
        if duration_sec <= 0.0:
            duration_sec = float(job.duration_sec or 1.0)

        hardware = self.hardware_profiler.profile()
        stt_settings = self.stt_config_store.load()
        runtime_stt_key = self.secrets_store.get_stt_key(stt_settings.provider)

        cancel_token.check()
        on_progress(10)

        # ------------------------------------------------------------------
        # Phase A: Hybrid STT (Remote Cloud API with optional local fallback)
        # ------------------------------------------------------------------
        stt_mode_used = "local"
        stt_provider_used = "faster_whisper"
        stt_fallback_used = False
        stt_fallback_reason: str | None = None

        use_remote = stt_settings.mode == "remote_api" and bool(runtime_stt_key)
        if use_remote and runtime_stt_key:
            try:
                raw_segments, detected_language, model_name = self._transcribe_remote(
                    tracks=tracks,
                    stt_settings=stt_settings,
                    api_key=runtime_stt_key,
                    cancel_token=cancel_token,
                    on_progress=on_progress,
                )
                stt_mode_used = "remote_api"
                stt_provider_used = stt_settings.provider
            except RemoteSttError as exc:
                if not stt_settings.fallback_to_local:
                    raise
                stt_fallback_used = True
                stt_fallback_reason = str(exc)
                raw_segments, detected_language, model_name = self._transcribe_local(
                    tracks=tracks,
                    duration_sec=duration_sec,
                    hardware=hardware,
                    stt_settings=stt_settings,
                    cancel_token=cancel_token,
                    on_progress=on_progress,
                )
                stt_mode_used = "local"
                stt_provider_used = "faster_whisper"
        else:
            raw_segments, detected_language, model_name = self._transcribe_local(
                tracks=tracks,
                duration_sec=duration_sec,
                hardware=hardware,
                stt_settings=stt_settings,
                cancel_token=cancel_token,
                on_progress=on_progress,
            )

        cancel_token.check()
        on_progress(65)

        # ------------------------------------------------------------------
        # Phase B: Local ECAPA-TDNN Embedding Extraction + Global Clustering
        # ------------------------------------------------------------------
        final_segments: list[TranscriptSegment] = []
        raw_segments.sort(key=lambda item: (item.start, item.end))

        if raw_segments:
            enrolled_cache = self.speaker_store.load_embeddings()
            extracted_embeddings: list[np.ndarray | None] = []
            segment_energies: list[float] = []
            extractor: Any = None

            try:
                extractor = self._create_embedding_extractor()
                if hasattr(extractor, "load"):
                    extractor.load()

                total_segs = len(raw_segments)
                with tempfile.TemporaryDirectory(prefix="mc_ecapa_prep_") as ecapa_tmp:
                    ecapa_root = Path(ecapa_tmp)
                    prepared_wav_cache: dict[Path, Path] = {}
                    for track_i, unique_wav in enumerate(
                        dict.fromkeys(seg.wav_path for seg in raw_segments)
                    ):
                        try:
                            prepared_wav_cache[unique_wav] = preprocess_audio_for_voiceprint(
                                unique_wav,
                                ecapa_root / str(track_i) / unique_wav.name,
                            )
                        except Exception:  # noqa: BLE001
                            prepared_wav_cache[unique_wav] = unique_wav

                    for idx, raw_seg in enumerate(raw_segments):
                        cancel_token.check()
                        ecapa_wav = prepared_wav_cache.get(raw_seg.wav_path, raw_seg.wav_path)
                        seg_energy = 0.0
                        try:
                            seg_audio, _ = load_wav_mono_16k(
                                ecapa_wav,
                                start_sec=raw_seg.start,
                                end_sec=raw_seg.end,
                            )
                            if seg_audio.size > 0:
                                seg_energy = float(np.sqrt(np.mean(seg_audio * seg_audio)))
                        except Exception:  # noqa: BLE001
                            seg_energy = 0.0
                        segment_energies.append(seg_energy)

                        try:
                            embedding = extractor.extract(
                                ecapa_wav,
                                start_sec=raw_seg.start,
                                end_sec=raw_seg.end,
                                trim_silence=False,
                            )
                            extracted_embeddings.append(l2_normalize(embedding))
                        except Exception:  # noqa: BLE001
                            extracted_embeddings.append(None)

                        progress_val = 65 + int(((idx + 1) / total_segs) * 25)
                        on_progress(min(90, progress_val))
            finally:
                if extractor is not None and hasattr(extractor, "unload"):
                    extractor.unload()
                del extractor
                self._clear_vram()

            cancel_token.check()

            # Two-pass global hierarchical clustering (scipy average cosine) + orphan consolidation
            clustering = cluster_and_match_segments(
                embeddings=extracted_embeddings,
                starts=[s.start for s in raw_segments],
                ends=[s.end for s in raw_segments],
                channels=[s.channel for s in raw_segments],
                enrolled_cache=enrolled_cache,
                match_threshold=self.match_threshold,
                min_cluster_duration_sec=MIN_NEW_CLUSTER_DURATION_SEC,
                room_acoustics_mode=bool(stt_settings.room_acoustics_mode),
                energies=segment_energies,
            )

            for idx, raw_seg in enumerate(raw_segments):
                final_segments.append(
                    TranscriptSegment(
                        start=round(raw_seg.start, 3),
                        end=round(raw_seg.end, 3),
                        timestamp_str=format_timestamp(raw_seg.start),
                        speaker=clustering.labels[idx],
                        confidence=round(float(clustering.confidences[idx]), 4),
                        channel=raw_seg.channel,
                        text=raw_seg.text,
                        words=list(raw_seg.words),
                    )
                )

            save_embeddings_npz(
                self.embeddings_path_for(job.id),
                segment_starts=[s.start for s in final_segments],
                segment_ends=[s.end for s in final_segments],
                segment_cluster_ids=clustering.segment_cluster_ids,
                segment_embeddings=extracted_embeddings,
                cluster_ids=clustering.cluster_ids,
                cluster_centroids=clustering.cluster_centroids,
                cluster_first_starts=clustering.cluster_first_starts,
            )
            on_progress(95)

        cancel_token.check()

        # Group chronologically sorted segments into fluent turns with preserved sub-segments
        turns = group_segments_into_turns(final_segments)

        if stt_mode_used == "remote_api":
            stt_engine_used = f"{stt_provider_used}/{model_name}"
        elif stt_fallback_used:
            stt_engine_used = f"local/{model_name} (fallback)"
        else:
            stt_engine_used = f"local/{model_name}"

        transcript = TranscriptDocument(
            job_id=job.id,
            language=detected_language,
            duration_sec=round(duration_sec, 2),
            hardware_tier=hardware.tier_id,
            model_used=model_name,
            stt_mode=stt_mode_used,
            stt_provider=stt_provider_used,
            stt_engine_used=stt_engine_used,
            stt_fallback_used=stt_fallback_used,
            stt_fallback_reason=stt_fallback_reason,
            fallback_reason=stt_fallback_reason,
            repaired=False,
            segments=final_segments,
            turns=turns,
        )

        save_transcript_atomic(self.transcript_path_for(job.id), transcript)
        on_progress(100)
