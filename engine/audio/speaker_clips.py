"""Per-speaker clean audio clip generation and meeting-based voiceprint enrollment."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from engine.audio.pipeline_local import (
    TranscriptDocument,
    TranscriptSegment,
    ensure_transcript_turns,
    rename_speaker_in_transcript,
    save_transcript_atomic,
)
from engine.audio.recorder import (
    concat_chunks_to_16k_mono,
    probe_wav_duration,
    require_ffmpeg,
)
from engine.audio.voiceprint import (
    DEFAULT_MATCH_THRESHOLD,
    SpeakerProfile,
    SpeakerProfileStore,
    cosine_similarity,
    extract_embedding,
    l2_normalize,
)
from engine.queue.models import Job
from engine.queue.store import JobStore

_UNKNOWN_SPEAKER_LABEL_RE = re.compile(r"^(?:konuşmacı|speaker)\s+\d+$", re.IGNORECASE)

DEFAULT_MAX_SPEAKER_CLIP_SEC = 45.0

_TURKISH_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "Ç": "c",
        "Ğ": "g",
        "İ": "i",
        "I": "i",
        "Ö": "o",
        "Ş": "s",
        "Ü": "u",
    }
)
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def safe_speaker_slug(speaker_name: str) -> str:
    """Convert any speaker label into a deterministic filesystem-safe ASCII slug."""
    trans = (speaker_name or "").strip().translate(_TURKISH_ASCII_MAP).lower()
    slug = _SLUG_NON_ALNUM_RE.sub("_", trans).strip("_")
    return slug or "speaker"


def find_non_overlapping_segments(
    doc: TranscriptDocument,
    speaker_name: str,
) -> list[TranscriptSegment]:
    """Return all segments for `speaker_name` that do not overlap any other speaker."""
    target_cf = speaker_name.strip().casefold()
    own_segs: list[TranscriptSegment] = []
    other_spans: list[tuple[float, float]] = []

    for seg in doc.segments:
        if seg.end <= seg.start:
            continue
        if seg.speaker.strip().casefold() == target_cf:
            own_segs.append(seg)
        else:
            other_spans.append((float(seg.start), float(seg.end)))

    clean: list[TranscriptSegment] = []
    for seg in own_segs:
        s_start = float(seg.start)
        s_end = float(seg.end)
        overlaps = any(
            not (s_end <= o_start + 0.05 or s_start >= o_end - 0.05)
            for o_start, o_end in other_spans
        )
        if not overlaps:
            clean.append(seg)
    return clean


def select_best_speaker_segments(
    doc: TranscriptDocument,
    speaker_name: str,
    *,
    max_total_sec: float = DEFAULT_MAX_SPEAKER_CLIP_SEC,
) -> list[TranscriptSegment]:
    """Select cleanest non-overlapping segments for a speaker up to `max_total_sec`."""
    candidates = find_non_overlapping_segments(doc, speaker_name)
    if not candidates:
        # Fallback to all segments by this speaker if every utterance slightly overlaps
        target_cf = speaker_name.strip().casefold()
        candidates = [
            s
            for s in doc.segments
            if s.speaker.strip().casefold() == target_cf and s.end > s.start
        ]
    if not candidates:
        return []

    # Rank by quality (longer + higher confidence utterances first), then re-order chronologically
    ranked = sorted(
        candidates,
        key=lambda s: ((s.end - s.start) * (0.6 + 0.4 * max(0.0, float(s.confidence))), s.end - s.start),
        reverse=True,
    )
    chosen: list[TranscriptSegment] = []
    accumulated = 0.0
    for seg in ranked:
        dur = max(0.0, float(seg.end) - float(seg.start))
        if dur < 0.25:
            continue
        if chosen and accumulated + dur > max_total_sec:
            continue
        chosen.append(seg)
        accumulated += dur
        if accumulated >= max_total_sec:
            break

    if not chosen:
        chosen = ranked[:1]
    chosen.sort(key=lambda s: (s.start, s.end))
    return chosen


def _resolve_channel_audio_path(job: Job, channel: str) -> Path | None:
    if channel == "room_mic" and job.mic_path and Path(job.mic_path).is_file():
        return Path(job.mic_path)
    if channel == "remote_loopback" and job.loopback_path and Path(job.loopback_path).is_file():
        return Path(job.loopback_path)
    for cand in (job.merged_path, job.mic_path, job.loopback_path):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def build_speaker_clip(
    *,
    job: Job,
    workspace_dir: Path,
    speaker_name: str,
    max_total_sec: float = DEFAULT_MAX_SPEAKER_CLIP_SEC,
    force_rebuild: bool = False,
) -> tuple[Path, float]:
    """Extract and concatenate a speaker's cleanest non-overlapping utterances via FFmpeg.

    Writes ``workspace_data/jobs/{job_id}/speakers/{safe_slug}.wav`` (16 kHz mono PCM-16).
    """
    job_dir = workspace_dir / "jobs" / job.id
    transcript_path = job_dir / "transcript.json"
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transkript dosyası bulunamadı: {job.id}")

    raw = json.loads(transcript_path.read_text(encoding="utf-8"))
    doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))

    slug = safe_speaker_slug(speaker_name)
    out_path = job_dir / "speakers" / f"{slug}.wav"
    if out_path.is_file() and out_path.stat().st_size > 44 and not force_rebuild:
        return out_path, probe_wav_duration(out_path)

    selected = select_best_speaker_segments(doc, speaker_name, max_total_sec=max_total_sec)
    if not selected:
        raise ValueError(f"'{speaker_name}' için bu toplantıda ses segmenti bulunamadı.")

    ffmpeg_bin = require_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mc_spk_clip_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        slices: list[Path] = []
        for idx, seg in enumerate(selected):
            src_wav = _resolve_channel_audio_path(job, seg.channel)
            if src_wav is None:
                continue
            dur = max(0.15, float(seg.end) - float(seg.start))
            slice_path = tmp_root / f"slice_{idx:03d}.wav"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, float(seg.start)):.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(src_wav),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(slice_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode == 0 and slice_path.is_file() and slice_path.stat().st_size > 44:
                slices.append(slice_path)

        if not slices:
            raise RuntimeError(f"'{speaker_name}' için ses kesiti FFmpeg ile oluşturulamadı.")

        merged = concat_chunks_to_16k_mono(slices, out_path)
        if merged is None or not merged.is_file():
            raise RuntimeError(f"'{speaker_name}' ses kesiti birleştirilemedi.")

    return out_path, probe_wav_duration(out_path)


def extract_speaker_vector_from_npz(
    *,
    job_dir: Path,
    doc: TranscriptDocument,
    speaker_name: str,
) -> tuple[np.ndarray | None, float]:
    """Compute weighted L2-normalized embedding for `speaker_name` from saved embeddings.npz."""
    npz_path = job_dir / "embeddings.npz"
    if not npz_path.is_file():
        return None, 0.0

    target_cf = speaker_name.strip().casefold()
    clean_segs = find_non_overlapping_segments(doc, speaker_name)
    clean_spans = {(round(s.start, 3), round(s.end, 3)) for s in clean_segs}

    try:
        with np.load(npz_path) as data:
            emb_mat = np.asarray(data["segment_embeddings"], dtype=np.float32)
            has_emb = np.asarray(data["segment_has_embedding"], dtype=bool)
    except Exception:  # noqa: BLE001
        return None, 0.0

    if emb_mat.ndim != 2 or emb_mat.shape[1] == 0:
        return None, 0.0

    clean_vecs: list[tuple[float, np.ndarray]] = []
    all_vecs: list[tuple[float, np.ndarray]] = []
    clean_total_dur = 0.0
    all_total_dur = 0.0

    for idx, seg in enumerate(doc.segments):
        if idx >= emb_mat.shape[0] or not bool(has_emb[idx]):
            continue
        if seg.speaker.strip().casefold() != target_cf:
            continue
        vec = l2_normalize(emb_mat[idx])
        if float(np.linalg.norm(vec)) <= 1e-6:
            continue
        dur = max(0.1, float(seg.end) - float(seg.start))
        all_vecs.append((dur, vec))
        all_total_dur += dur
        if (round(seg.start, 3), round(seg.end, 3)) in clean_spans:
            clean_vecs.append((dur, vec))
            clean_total_dur += dur

    chosen = clean_vecs if clean_vecs else all_vecs
    total_dur = clean_total_dur if clean_vecs else all_total_dur
    if not chosen:
        return None, 0.0

    # Weight by segment duration (top clean utterances carry higher weight)
    weighted_sum = np.zeros_like(chosen[0][1], dtype=np.float32)
    weight_total = 0.0
    for dur, vec in chosen:
        weighted_sum += vec * float(dur)
        weight_total += float(dur)
    if weight_total <= 0.0:
        return None, 0.0
    return l2_normalize(weighted_sum / weight_total), round(total_dur, 2)


def enroll_speaker_from_job(
    *,
    job: Job,
    workspace_dir: Path,
    speaker_store: SpeakerProfileStore,
    source_speaker: str,
    target_name: str,
    embedding_fn: Callable[[Path], np.ndarray] | None = None,
    model_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Create or reinforce a speaker voiceprint from a job's clean utterances and rename in transcript."""
    clean_source = source_speaker.strip()
    clean_target = target_name.strip()
    if not clean_source or not clean_target:
        raise ValueError("Kaynak konuşmacı ve hedef isim boş olamaz.")

    job_dir = workspace_dir / "jobs" / job.id
    transcript_path = job_dir / "transcript.json"
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Bu iş için transkript bulunamadı: {job.id}")

    raw = json.loads(transcript_path.read_text(encoding="utf-8"))
    doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))

    # 1. Try instant 0-VRAM vector from embeddings.npz first
    vec, clean_dur = extract_speaker_vector_from_npz(
        job_dir=job_dir,
        doc=doc,
        speaker_name=clean_source,
    )

    # 2. Fallback: build FFmpeg clean clip and extract ECAPA embedding
    if vec is None:
        clip_path, clip_dur = build_speaker_clip(
            job=job,
            workspace_dir=workspace_dir,
            speaker_name=clean_source,
            force_rebuild=False,
        )
        clean_dur = clip_dur
        if embedding_fn is not None:
            vec = l2_normalize(embedding_fn(clip_path))
        else:
            vec = extract_embedding(
                clip_path,
                trim_silence=True,
                model_cache_dir=model_cache_dir or (workspace_dir / "models" / "ecapa_tdnn"),
            )

    profile: SpeakerProfile = speaker_store.enroll_speaker(
        name=clean_target,
        embedding=vec,
        sample_duration_sec=max(0.1, clean_dur),
    )

    renamed = False
    if clean_source != clean_target:
        updated_doc = rename_speaker_in_transcript(
            doc,
            old_name=clean_source,
            new_name=clean_target,
        )
        save_transcript_atomic(transcript_path, updated_doc)
        renamed = True

    return {
        "profile": profile,
        "renamed_in_job": renamed,
        "clean_duration_sec": round(clean_dur, 2),
    }


def rematch_speaker_across_jobs(
    *,
    workspace_dir: Path,
    job_store: JobStore,
    speaker_store: SpeakerProfileStore,
    speaker_name: str,
    dry_run: bool = False,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    exclude_job_id: str | None = None,
) -> dict[str, Any]:
    """Zero-VRAM CPU batch rematch of a speaker profile against all past jobs' embeddings.npz.

    Only replaces unknown speaker clusters ('Konuşmacı N') while strictly preserving
    raw_text, text, corrections, words, and repaired flags.
    """
    target_cf = speaker_name.strip().casefold()
    enrolled = speaker_store.load_embeddings()
    target_profile: SpeakerProfile | None = None
    target_vec: np.ndarray | None = None
    for prof, vec in enrolled:
        if prof.name.strip().casefold() == target_cf:
            target_profile = prof
            target_vec = l2_normalize(vec)
            break

    if target_profile is None or target_vec is None:
        raise FileNotFoundError(f"Kayıtlı ses profili bulunamadı: {speaker_name}")

    matches: list[dict[str, Any]] = []
    updated_jobs_count = 0

    for job in job_store.list_jobs():
        if exclude_job_id and job.id == exclude_job_id:
            continue
        job_dir = workspace_dir / "jobs" / job.id
        npz_path = job_dir / "embeddings.npz"
        transcript_path = job_dir / "transcript.json"
        if not npz_path.is_file() or not transcript_path.is_file():
            continue

        try:
            raw = json.loads(transcript_path.read_text(encoding="utf-8"))
            doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))
            with np.load(npz_path) as data:
                cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int32)
                cluster_centroids = np.asarray(data["cluster_centroids"], dtype=np.float32)
                seg_cluster_ids = [int(x) for x in data["segment_cluster_ids"].tolist()]
        except Exception:  # noqa: BLE001
            continue

        if cluster_centroids.ndim != 2 or cluster_centroids.shape[0] == 0:
            continue

        # Determine current speaker label for each cluster id in this job
        cluster_label_counts: dict[int, dict[str, int]] = {}
        for idx, seg in enumerate(doc.segments):
            if idx >= len(seg_cluster_ids):
                continue
            cid = seg_cluster_ids[idx]
            if cid < 0:
                continue
            lbl = seg.speaker.strip()
            cluster_label_counts.setdefault(cid, {})
            cluster_label_counts[cid][lbl] = cluster_label_counts[cid].get(lbl, 0) + 1

        matched_labels: dict[str, float] = {}
        for pos in range(cluster_ids.shape[0]):
            cid = int(cluster_ids[pos])
            counts = cluster_label_counts.get(cid)
            if not counts:
                continue
            dominant_label = max(counts.items(), key=lambda kv: kv[1])[0]
            if not _UNKNOWN_SPEAKER_LABEL_RE.match(dominant_label):
                continue
            sim = cosine_similarity(cluster_centroids[pos], target_vec)
            if sim >= threshold:
                prev_sim = matched_labels.get(dominant_label, -1.0)
                if sim > prev_sim:
                    matched_labels[dominant_label] = sim

        if not matched_labels:
            continue

        for old_label, sim in matched_labels.items():
            turn_count = sum(1 for t in doc.turns if t.speaker == old_label)
            matches.append(
                {
                    "job_id": job.id,
                    "title": job.title,
                    "matched_speaker": old_label,
                    "similarity": round(float(sim), 4),
                    "turn_count": turn_count,
                }
            )

        if not dry_run:
            updated_doc = doc
            for old_label, sim in matched_labels.items():
                updated_doc = rename_speaker_in_transcript(
                    updated_doc,
                    old_name=old_label,
                    new_name=target_profile.name,
                )
                # Update confidence on segments that belonged to old_label
                new_segs = [
                    seg.model_copy(update={"confidence": round(float(sim), 4)})
                    if seg.speaker == target_profile.name and seg.confidence < sim
                    else seg
                    for seg in updated_doc.segments
                ]
                updated_doc = updated_doc.model_copy(update={"segments": new_segs})
            save_transcript_atomic(transcript_path, updated_doc)
            updated_jobs_count += 1

    return {
        "speaker_name": target_profile.name,
        "dry_run": dry_run,
        "matched_jobs_count": len({m["job_id"] for m in matches}),
        "updated_jobs_count": updated_jobs_count,
        "matches": matches,
    }


def build_speaker_history(
    *,
    workspace_dir: Path,
    job_store: JobStore,
    speaker_name: str,
) -> dict[str, Any]:
    """Aggregate cross-meeting archive for a speaker across all currently existing jobs."""
    clean_name = speaker_name.strip()
    target_cf = clean_name.casefold()
    meetings: list[dict[str, Any]] = []
    total_duration = 0.0
    total_turns = 0

    for job in job_store.list_jobs():
        transcript_path = workspace_dir / "jobs" / job.id / "transcript.json"
        if not transcript_path.is_file():
            continue
        try:
            raw = json.loads(transcript_path.read_text(encoding="utf-8"))
            doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))
        except Exception:  # noqa: BLE001
            continue

        speaker_turns = [
            t for t in doc.turns if t.speaker.strip().casefold() == target_cf
        ]
        if not speaker_turns:
            continue

        spk_dur = round(
            sum(max(0.0, float(t.end) - float(t.start)) for t in speaker_turns),
            2,
        )
        total_duration += spk_dur
        total_turns += len(speaker_turns)

        highlights = [
            {
                "turn_id": t.turn_id,
                "start": t.start,
                "timestamp_range": t.timestamp_range,
                "text": (t.text or t.raw_text or "").strip()[:260],
            }
            for t in speaker_turns[:5]
        ]
        meetings.append(
            {
                "job_id": job.id,
                "title": job.title,
                "created_at": job.created_at,
                "duration_sec": doc.duration_sec or job.duration_sec,
                "speaker_duration_sec": spk_dur,
                "turn_count": len(speaker_turns),
                "highlights": highlights,
            }
        )

    return {
        "speaker_name": clean_name,
        "total_meetings": len(meetings),
        "total_duration_sec": round(total_duration, 2),
        "total_turns": total_turns,
        "meetings": meetings,
    }
