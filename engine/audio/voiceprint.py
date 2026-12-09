"""Speaker voiceprint enrollment, ECAPA-TDNN embedding extraction, and cosine matching."""

from __future__ import annotations

import json
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from engine.audio.vram import release_vram

ECAPA_SOURCE_REPO = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MATCH_THRESHOLD = 0.45
MIN_NEW_CLUSTER_DURATION_SEC = 1.8
POST_MERGE_CLUSTER_THRESHOLD = 0.55
ROOM_MIC_CLUSTER_DISTANCE_DEFAULT = 0.52
ROOM_MIC_CLUSTER_DISTANCE_ACOUSTICS_MODE = 0.60
ORPHAN_CLUSTER_MAX_DURATION_SEC = 4.5
ORPHAN_CLUSTER_MAX_SEGMENTS = 2
ORPHAN_CLUSTER_MERGE_MIN_SIM = 0.32
ACOUSTIC_BARRIER_MIN_CLEAN_SEC = 15.0
ACOUSTIC_BARRIER_MIN_CONSISTENCY = 0.55
ACOUSTIC_BARRIER_CONFLICT_THRESHOLD = 0.65
MIN_SPEECH_SAMPLES = 4000  # 0.25s at 16kHz


class SpeakerProfile(BaseModel):
    """Metadata for a registered team member voiceprint."""

    id: str
    name: str
    embedding_file: str
    sample_duration_sec: float = 0.0
    sample_count: int = 1
    created_at: str
    updated_at: str


class SpeakerMatch(BaseModel):
    """Result of matching a speech segment embedding against known/unknown speakers."""

    speaker: str
    speaker_id: str | None = None
    confidence: float
    is_enrolled: bool


@dataclass
class UnknownSpeakerCluster:
    """Running centroid for an un-enrolled speaker within a session."""

    label: str
    centroid: np.ndarray
    count: int = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized 1-D float32 vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors in [-1.0, 1.0]."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def load_wav_mono_16k(
    wav_path: Path | str,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[np.ndarray, int]:
    """Read a 16 kHz mono WAV file (or time slice) into a float32 array in [-1, 1]."""
    path = Path(wav_path)
    if not path.exists():
        raise FileNotFoundError(f"Ses dosyası bulunamadı: {path}")

    try:
        import soundfile as sf  # noqa: PLC0415

        info = sf.info(str(path))
        sr = int(info.samplerate)
        start_frame = max(0, int(round(start_sec * sr))) if start_sec is not None else 0
        stop_frame = (
            min(info.frames, int(round(end_sec * sr)))
            if end_sec is not None
            else info.frames
        )
        if stop_frame <= start_frame:
            return np.zeros(0, dtype=np.float32), sr
        audio, sr = sf.read(
            str(path),
            start=start_frame,
            stop=stop_frame,
            dtype="float32",
            always_2d=False,
        )
        if audio.ndim > 1:
            audio = audio.mean(axis=1, dtype=np.float32)
        return np.asarray(audio, dtype=np.float32), int(sr)
    except ImportError:
        # Pure stdlib fallback for PCM-16 WAV when soundfile is unavailable
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            n_frames = wf.getnframes()
            start_frame = max(0, int(round(start_sec * sr))) if start_sec is not None else 0
            stop_frame = (
                min(n_frames, int(round(end_sec * sr))) if end_sec is not None else n_frames
            )
            if stop_frame <= start_frame:
                return np.zeros(0, dtype=np.float32), sr
            wf.setpos(start_frame)
            raw = wf.readframes(stop_frame - start_frame)
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)
        return pcm, sr


def trim_silence_with_vad(audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Drop silent regions using faster-whisper's bundled Silero VAD (CPU/ONNX).

    Falls back to a gentle energy gate if Silero VAD is unavailable, while
    preserving raw speech samples untouched for accurate voiceprint extraction.
    """
    if audio.size == 0:
        return audio

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: PLC0415

        timestamps = get_speech_timestamps(
            audio.astype(np.float32),
            vad_options=VadOptions(min_silence_duration_ms=300),
            sampling_rate=sample_rate,
        )
        if timestamps:
            chunks = [
                audio[int(seg["start"]) : int(seg["end"])]
                for seg in timestamps
                if int(seg["end"]) > int(seg["start"])
            ]
            if chunks:
                return np.concatenate(chunks)
    except Exception:  # noqa: BLE001
        pass

    # Lightweight RMS frame energy fallback
    frame_len = max(1, int(sample_rate * 0.03))
    n_frames = audio.size // frame_len
    if n_frames == 0:
        return audio
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(0.005, float(np.percentile(rms, 25)) * 1.5)
    active = frames[rms >= threshold]
    if active.size == 0:
        return audio
    return active.reshape(-1)


def is_audio_silent(wav_path: Path | str, rms_threshold: float = 0.002) -> bool:
    """Return True if a WAV file is missing, empty, or effectively silent."""
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size <= 44:
        return True
    try:
        audio, _ = load_wav_mono_16k(path)
    except Exception:  # noqa: BLE001
        return True
    if audio.size < MIN_SPEECH_SAMPLES:
        return True
    rms = float(np.sqrt(np.mean(audio * audio)))
    return rms < rms_threshold


class ECAPAEmbeddingExtractor:
    """Context-managed SpeechBrain ECAPA-TDNN extractor with strict VRAM cleanup.

    Uses ``LocalStrategy.COPY`` to avoid Windows symlink permission errors
    when downloading HuggingFace/SpeechBrain checkpoints.
    """

    def __init__(
        self,
        model_cache_dir: Path | None = None,
        device: str | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.model_cache_dir = (
            Path(model_cache_dir)
            if model_cache_dir
            else (project_root / "workspace_data" / "models" / "ecapa_tdnn")
        )
        self.device = device
        self._classifier: Any = None
        self._resolved_device: str = "cpu"

    def load(self) -> None:
        """Load ECAPA-TDNN into CUDA (if available) or CPU."""
        if self._classifier is not None:
            return

        import torch  # noqa: PLC0415
        from speechbrain.inference.speaker import EncoderClassifier  # noqa: PLC0415
        from speechbrain.utils.fetching import LocalStrategy  # noqa: PLC0415

        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        resolved = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._resolved_device = resolved

        try:
            self._classifier = EncoderClassifier.from_hparams(
                source=ECAPA_SOURCE_REPO,
                savedir=str(self.model_cache_dir),
                run_opts={"device": resolved},
                local_strategy=LocalStrategy.COPY,
            )
        except RuntimeError:
            if resolved != "cpu":
                # Safe fallback to CPU if CUDA allocation fails
                release_vram()
                self._resolved_device = "cpu"
                self._classifier = EncoderClassifier.from_hparams(
                    source=ECAPA_SOURCE_REPO,
                    savedir=str(self.model_cache_dir),
                    run_opts={"device": "cpu"},
                    local_strategy=LocalStrategy.COPY,
                )
            else:
                raise

    def unload(self) -> None:
        """Unload ECAPA-TDNN and explicitly clear VRAM."""
        classifier = self._classifier
        self._classifier = None
        del classifier
        release_vram()

    def __enter__(self) -> ECAPAEmbeddingExtractor:
        self.load()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    def extract_from_array(self, audio: np.ndarray) -> np.ndarray:
        """Compute a normalized ECAPA-TDNN speaker embedding from a 16kHz mono float array."""
        if self._classifier is None:
            self.load()
        if audio.size == 0:
            raise ValueError("Ses verisi boş; ses vektörü çıkarılamadı.")

        import torch  # noqa: PLC0415

        # Pad very short segments to at least 0.25s so ECAPA pooling layers stay stable
        if audio.size < MIN_SPEECH_SAMPLES:
            padded = np.zeros(MIN_SPEECH_SAMPLES, dtype=np.float32)
            padded[: audio.size] = audio
            audio = padded

        waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
        waveform = waveform.to(self._resolved_device)

        with torch.no_grad():
            emb_tensor = self._classifier.encode_batch(waveform)
            vec = emb_tensor.squeeze().detach().cpu().numpy().astype(np.float32)

        del waveform
        del emb_tensor
        return l2_normalize(vec)

    def extract(
        self,
        wav_path: Path | str,
        start_sec: float | None = None,
        end_sec: float | None = None,
        trim_silence: bool = False,
    ) -> np.ndarray:
        """Extract a normalized speaker embedding from a WAV file (or slice)."""
        audio, sr = load_wav_mono_16k(wav_path, start_sec=start_sec, end_sec=end_sec)
        if trim_silence and audio.size > 0:
            audio = trim_silence_with_vad(audio, sample_rate=sr)
        if audio.size == 0:
            raise ValueError("Seçilen aralıkta konuşma bulunamadı.")
        return self.extract_from_array(audio)


def extract_embedding(
    wav_path: Path | str,
    start_sec: float | None = None,
    end_sec: float | None = None,
    *,
    trim_silence: bool = False,
    model_cache_dir: Path | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Extract a normalized ECAPA-TDNN embedding from 16kHz mono audio and clear VRAM."""
    with ECAPAEmbeddingExtractor(
        model_cache_dir=model_cache_dir,
        device=device,
    ) as extractor:
        return extractor.extract(
            wav_path,
            start_sec=start_sec,
            end_sec=end_sec,
            trim_silence=trim_silence,
        )


class SpeakerProfileStore:
    """Persistent store for enrolled team member voiceprints (profiles.json + .npy vectors)."""

    def __init__(self, voiceprints_dir: Path | None = None) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.voiceprints_dir = (
            Path(voiceprints_dir)
            if voiceprints_dir
            else (project_root / "workspace_data" / "voiceprints")
        )
        self.voiceprints_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.voiceprints_dir / "profiles.json"
        self._unknown_clusters: list[UnknownSpeakerCluster] = []

    def _read_index(self) -> list[SpeakerProfile]:
        if not self.index_path.exists():
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        return [SpeakerProfile.model_validate(item) for item in raw]

    def _write_index(self, profiles: list[SpeakerProfile]) -> None:
        self.voiceprints_dir.mkdir(parents=True, exist_ok=True)
        payload = [p.model_dump() for p in profiles]
        self.index_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_profiles(self) -> list[SpeakerProfile]:
        """Return all enrolled speaker profiles sorted by creation time."""
        return self._read_index()

    def get_profile(self, speaker_id: str) -> SpeakerProfile | None:
        """Fetch a single speaker profile by ID."""
        for profile in self._read_index():
            if profile.id == speaker_id:
                return profile
        return None

    def load_embeddings(self) -> list[tuple[SpeakerProfile, np.ndarray]]:
        """Load all enrolled profiles along with their L2-normalized .npy vectors."""
        loaded: list[tuple[SpeakerProfile, np.ndarray]] = []
        for profile in self._read_index():
            vec_path = self.voiceprints_dir / profile.embedding_file
            if not vec_path.exists():
                continue
            try:
                vec = l2_normalize(np.load(vec_path))
                loaded.append((profile, vec))
            except Exception:  # noqa: BLE001
                continue
        return loaded

    def enroll_speaker(
        self,
        name: str,
        embedding: np.ndarray,
        sample_duration_sec: float = 0.0,
    ) -> SpeakerProfile:
        """Save or update a speaker voiceprint vector on disk."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Konuşmacı adı boş olamaz.")

        norm_vec = l2_normalize(embedding)
        if norm_vec.size == 0:
            raise ValueError("Geçersiz ses vektörü.")

        profiles = self._read_index()
        now = _utc_now_iso()

        # If a speaker with the same name already exists, average the new vector into it
        for idx, existing in enumerate(profiles):
            if existing.name.casefold() == clean_name.casefold():
                vec_path = self.voiceprints_dir / existing.embedding_file
                if vec_path.exists():
                    prev_vec = np.load(vec_path)
                    merged = l2_normalize(
                        (prev_vec * existing.sample_count + norm_vec)
                        / float(existing.sample_count + 1)
                    )
                else:
                    merged = norm_vec
                np.save(vec_path, merged.astype(np.float32))
                updated = existing.model_copy(
                    update={
                        "name": clean_name,
                        "sample_duration_sec": round(
                            existing.sample_duration_sec + max(0.0, sample_duration_sec), 2
                        ),
                        "sample_count": existing.sample_count + 1,
                        "updated_at": now,
                    }
                )
                profiles[idx] = updated
                self._write_index(profiles)
                return updated

        speaker_id = f"spk_{uuid.uuid4().hex[:10]}"
        emb_filename = f"{speaker_id}.npy"
        np.save(self.voiceprints_dir / emb_filename, norm_vec.astype(np.float32))

        profile = SpeakerProfile(
            id=speaker_id,
            name=clean_name,
            embedding_file=emb_filename,
            sample_duration_sec=round(max(0.0, sample_duration_sec), 2),
            sample_count=1,
            created_at=now,
            updated_at=now,
        )
        profiles.append(profile)
        self._write_index(profiles)
        return profile

    def delete_profile(self, speaker_id: str) -> bool:
        """Delete a speaker profile and its .npy embedding file."""
        profiles = self._read_index()
        kept: list[SpeakerProfile] = []
        removed: SpeakerProfile | None = None
        for profile in profiles:
            if profile.id == speaker_id:
                removed = profile
            else:
                kept.append(profile)

        if removed is None:
            return False

        vec_path = self.voiceprints_dir / removed.embedding_file
        if vec_path.exists():
            try:
                vec_path.unlink()
            except OSError:
                pass

        self._write_index(kept)
        return True

    def reset_unknown_speakers(self) -> None:
        """Clear in-memory unknown speaker clusters between processing runs."""
        self._unknown_clusters.clear()

    def match_speaker(
        self,
        embedding: np.ndarray,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        *,
        unknown_clusters: list[UnknownSpeakerCluster] | None = None,
        enrolled_cache: list[tuple[SpeakerProfile, np.ndarray]] | None = None,
        allow_new_cluster: bool = True,
    ) -> SpeakerMatch:
        """Match an embedding against enrolled profiles, or cluster unknown speakers.

        Returns the enrolled team member name when cosine similarity >= threshold.
        Otherwise groups similar unknown segments into ``Konuşmacı 1``, ``Konuşmacı 2``, etc.
        When ``allow_new_cluster`` is False (e.g. for very short segments < 1.8s), returns
        an empty speaker label if no enrolled profile or existing cluster matches so the
        caller can inherit the nearest neighbor speaker.
        """
        query = l2_normalize(embedding)
        enrolled = enrolled_cache if enrolled_cache is not None else self.load_embeddings()

        best_profile: SpeakerProfile | None = None
        best_score = -1.0
        for profile, ref_vec in enrolled:
            sim = cosine_similarity(query, ref_vec)
            if sim > best_score:
                best_score = sim
                best_profile = profile

        if best_profile is not None and best_score >= threshold:
            return SpeakerMatch(
                speaker=best_profile.name,
                speaker_id=best_profile.id,
                confidence=round(max(0.0, best_score), 4),
                is_enrolled=True,
            )

        clusters = unknown_clusters if unknown_clusters is not None else self._unknown_clusters
        best_cluster: UnknownSpeakerCluster | None = None
        best_cluster_score = -1.0
        for cluster in clusters:
            sim = cosine_similarity(query, cluster.centroid)
            if sim > best_cluster_score:
                best_cluster_score = sim
                best_cluster = cluster

        if best_cluster is not None and best_cluster_score >= threshold:
            # Update running centroid
            new_count = best_cluster.count + 1
            best_cluster.centroid = l2_normalize(
                (best_cluster.centroid * best_cluster.count + query) / float(new_count)
            )
            best_cluster.count = new_count
            return SpeakerMatch(
                speaker=best_cluster.label,
                speaker_id=None,
                confidence=round(max(0.0, best_cluster_score), 4),
                is_enrolled=False,
            )

        if not allow_new_cluster:
            return SpeakerMatch(
                speaker="",
                speaker_id=None,
                confidence=round(max(0.0, best_score) if best_score > 0 else 0.0, 4),
                is_enrolled=False,
            )

        new_label = f"Konuşmacı {len(clusters) + 1}"
        clusters.append(UnknownSpeakerCluster(label=new_label, centroid=query, count=1))
        return SpeakerMatch(
            speaker=new_label,
            speaker_id=None,
            confidence=round(max(0.0, best_score) if best_score > 0 else 0.0, 4),
            is_enrolled=False,
        )


def merge_unknown_clusters(
    clusters: list[UnknownSpeakerCluster],
    merge_threshold: float = POST_MERGE_CLUSTER_THRESHOLD,
) -> dict[str, str]:
    """Post-recording agglomerative merge of unknown speaker clusters.

    Compares mean centroid vectors of unknown clusters; any pair with cosine
    similarity >= ``merge_threshold`` (default 0.55) is merged into a single
    cluster. Returns a mapping from original cluster labels to normalized
    sequential labels (``Konuşmacı 1``, ``Konuşmacı 2``, ...).
    """
    if not clusters:
        return {}

    groups: list[dict[str, Any]] = [
        {
            "members": [c.label],
            "centroid": l2_normalize(c.centroid),
            "count": max(1, int(c.count)),
        }
        for c in clusters
    ]

    merged = True
    while merged and len(groups) > 1:
        merged = False
        best_pair: tuple[int, int] | None = None
        best_sim = -1.0

        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                sim = cosine_similarity(groups[i]["centroid"], groups[j]["centroid"])
                if sim >= merge_threshold and sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)

        if best_pair is not None:
            i, j = best_pair
            g_a = groups[i]
            g_b = groups[j]
            total_count = g_a["count"] + g_b["count"]
            g_a["centroid"] = l2_normalize(
                (g_a["centroid"] * g_a["count"] + g_b["centroid"] * g_b["count"])
                / float(total_count)
            )
            g_a["count"] = total_count
            g_a["members"].extend(g_b["members"])
            groups.pop(j)
            merged = True

    label_map: dict[str, str] = {}
    for idx, grp in enumerate(groups, start=1):
        normalized = f"Konuşmacı {idx}"
        for old_label in grp["members"]:
            label_map[old_label] = normalized
    return label_map


@dataclass
class GlobalClusteringResult:
    """Output of two-pass global hierarchical clustering + centroid profile matching."""

    labels: list[str]
    confidences: list[float]
    segment_cluster_ids: list[int]
    cluster_ids: np.ndarray
    cluster_centroids: np.ndarray
    cluster_first_starts: np.ndarray


def match_centroids_against_profiles(
    cluster_ids: np.ndarray,
    cluster_centroids: np.ndarray,
    cluster_first_starts: np.ndarray,
    enrolled_cache: list[tuple[SpeakerProfile, np.ndarray]],
    *,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> dict[int, tuple[str, float]]:
    """Match cluster centroids against enrolled SpeakerProfileStore vectors (0 VRAM, CPU-only).

    Unmatched clusters receive sequential labels ('Konuşmacı 1', 'Konuşmacı 2', ...)
    strictly in chronological order of their first appearance.
    """
    order = np.argsort(cluster_first_starts) if cluster_first_starts.size > 0 else np.arange(0)
    mapping: dict[int, tuple[str, float]] = {}
    unknown_idx = 1

    for pos in order:
        cid = int(cluster_ids[pos])
        centroid = l2_normalize(cluster_centroids[pos])

        best_profile: SpeakerProfile | None = None
        best_score = -1.0
        for profile, ref_vec in enrolled_cache:
            sim = cosine_similarity(centroid, ref_vec)
            if sim > best_score:
                best_score = sim
                best_profile = profile

        if best_profile is not None and best_score >= threshold:
            mapping[cid] = (best_profile.name, round(max(0.0, best_score), 4))
        else:
            mapping[cid] = (f"Konuşmacı {unknown_idx}", round(max(0.0, best_score), 4) if best_score > 0 else 0.0)
            unknown_idx += 1

    return mapping


def _inherit_nearest_speaker(
    idx: int,
    starts: list[float],
    ends: list[float],
    channels: list[str],
    labels: list[str],
    cluster_ids: list[int],
) -> tuple[str, int]:
    """Inherit label and cluster_id from the nearest labeled neighbor (same channel first)."""
    target_mid = (starts[idx] + ends[idx]) * 0.5
    best_label = ""
    best_cid = -1
    best_dist = float("inf")

    for cand_idx, cand_label in enumerate(labels):
        if cand_idx == idx or not cand_label:
            continue
        if channels[cand_idx] != channels[idx]:
            continue
        cand_mid = (starts[cand_idx] + ends[cand_idx]) * 0.5
        dist = abs(cand_mid - target_mid)
        if dist < best_dist:
            best_dist = dist
            best_label = cand_label
            best_cid = cluster_ids[cand_idx]

    if not best_label:
        for cand_idx, cand_label in enumerate(labels):
            if cand_idx == idx or not cand_label:
                continue
            cand_mid = (starts[cand_idx] + ends[cand_idx]) * 0.5
            dist = abs(cand_mid - target_mid)
            if dist < best_dist:
                best_dist = dist
                best_label = cand_label
                best_cid = cluster_ids[cand_idx]

    return (best_label or "Konuşmacı 1"), best_cid


def _compute_weighted_cluster_centroid(
    members: list[int],
    embeddings: list[np.ndarray | None],
    durations: list[float],
    energies: list[float] | None = None,
) -> np.ndarray:
    """Compute cluster centroid blending all members with top-3 cleanest/highest-energy segments."""
    valid_members = [m for m in members if embeddings[m] is not None]
    vecs = [l2_normalize(embeddings[m]) for m in valid_members]  # type: ignore[arg-type]
    full_centroid = l2_normalize(np.mean(np.vstack(vecs), axis=0))
    if len(valid_members) <= 3:
        return full_centroid

    def _cleanliness_score(seg_idx: int) -> float:
        if energies is not None and seg_idx < len(energies) and energies[seg_idx] > 0.0:
            return float(energies[seg_idx])
        return float(durations[seg_idx])

    ranked = sorted(valid_members, key=_cleanliness_score, reverse=True)[:3]
    top3_vecs = [l2_normalize(embeddings[m]) for m in ranked]  # type: ignore[arg-type]
    top3_centroid = l2_normalize(np.mean(np.vstack(top3_vecs), axis=0))
    return l2_normalize(0.55 * full_centroid + 0.45 * top3_centroid)


def cluster_and_match_segments(
    *,
    embeddings: list[np.ndarray | None],
    starts: list[float],
    ends: list[float],
    channels: list[str],
    enrolled_cache: list[tuple[SpeakerProfile, np.ndarray]],
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    cluster_distance_threshold: float | None = None,
    min_cluster_duration_sec: float = MIN_NEW_CLUSTER_DURATION_SEC,
    room_acoustics_mode: bool = False,
    energies: list[float] | None = None,
    orphan_max_duration_sec: float = ORPHAN_CLUSTER_MAX_DURATION_SEC,
    orphan_merge_min_sim: float = ORPHAN_CLUSTER_MERGE_MIN_SIM,
) -> GlobalClusteringResult:
    """Two-pass global hierarchical clustering (scipy average cosine) + orphan consolidation.

    1. Collects all clean segments with ``duration >= min_cluster_duration_sec`` (1.8s)
       and clusters their L2-normalized embeddings in a single global pass using
       ``scipy.cluster.hierarchy`` (cosine distance, average linkage).
    2. Applies adaptive cosine distance thresholding for room microphones
       (0.52 default for room_mic; 0.60 when ``room_acoustics_mode`` is enabled).
    3. Consolidates small orphan unknown clusters (< 4.5s total duration or <= 2 segments)
       into the closest existing cluster/profile when similarity >= 0.32.
    4. Weights each cluster centroid with its top-3 highest-energy (cleanest) segments
       for stable enrolled-profile matching.
    5. Short segments (< 1.8s) NEVER open a new cluster; they match an existing cluster
       or enrolled profile if confident, otherwise inherit the nearest neighbor speaker.
    """
    n_total = len(embeddings)
    if n_total == 0:
        return GlobalClusteringResult(
            labels=[],
            confidences=[],
            segment_cluster_ids=[],
            cluster_ids=np.zeros((0,), dtype=np.int32),
            cluster_centroids=np.zeros((0, 0), dtype=np.float32),
            cluster_first_starts=np.zeros((0,), dtype=np.float32),
        )

    has_room_mic = any(ch == "room_mic" for ch in channels)
    if cluster_distance_threshold is not None:
        dist_thresh = float(cluster_distance_threshold)
    elif room_acoustics_mode:
        dist_thresh = ROOM_MIC_CLUSTER_DISTANCE_ACOUSTICS_MODE
    elif has_room_mic:
        dist_thresh = ROOM_MIC_CLUSTER_DISTANCE_DEFAULT
    else:
        dist_thresh = max(0.05, min(0.95, 1.0 - float(match_threshold)))

    durations = [max(0.0, float(e) - float(s)) for s, e in zip(starts, ends)]
    eligible_indices = [
        i
        for i in range(n_total)
        if embeddings[i] is not None and durations[i] >= min_cluster_duration_sec
    ]

    # Fallback: if every segment is shorter than 1.8s, allow any valid embedding to form a cluster
    if not eligible_indices:
        eligible_indices = [i for i in range(n_total) if embeddings[i] is not None]

    if not eligible_indices:
        return GlobalClusteringResult(
            labels=["Konuşmacı 1"] * n_total,
            confidences=[0.0] * n_total,
            segment_cluster_ids=[-1] * n_total,
            cluster_ids=np.zeros((0,), dtype=np.int32),
            cluster_centroids=np.zeros((0, 0), dtype=np.float32),
            cluster_first_starts=np.zeros((0,), dtype=np.float32),
        )

    from scipy.cluster.hierarchy import fcluster, linkage  # noqa: PLC0415
    from scipy.spatial.distance import pdist  # noqa: PLC0415

    norm_eligible = [l2_normalize(embeddings[i]) for i in eligible_indices]  # type: ignore[arg-type]
    emb_dim = int(norm_eligible[0].size)

    if len(eligible_indices) == 1:
        raw_assignments = np.array([1], dtype=np.int32)
    else:
        mat = np.vstack(norm_eligible).astype(np.float64)
        dists = pdist(mat, metric="cosine")
        dists = np.nan_to_num(dists, nan=1.0, posinf=2.0, neginf=0.0)
        dists = np.clip(dists, 0.0, 2.0)
        z_mat = linkage(dists, method="average")
        raw_assignments = fcluster(z_mat, t=dist_thresh, criterion="distance").astype(np.int32)

    # Group eligible indices by raw cluster id, then order clusters chronologically by first start
    raw_groups: dict[int, list[int]] = {}
    for pos, seg_idx in enumerate(eligible_indices):
        raw_cid = int(raw_assignments[pos])
        raw_groups.setdefault(raw_cid, []).append(seg_idx)

    groups: list[list[int]] = sorted(
        raw_groups.values(),
        key=lambda members: min(starts[m] for m in members),
    )

    # Orphan cluster consolidation: absorb small unknown clusters (<4.5s or <=2 segments)
    # into the closest existing cluster/profile when cosine similarity >= orphan_merge_min_sim (0.32)
    def _best_enrolled_score(centroid: np.ndarray) -> tuple[str | None, float]:
        best_name: str | None = None
        best_sim = -1.0
        for prof, ref_vec in enrolled_cache:
            sim = cosine_similarity(centroid, ref_vec)
            if sim > best_sim:
                best_sim = sim
                best_name = prof.name
        return best_name, best_sim

    consolidated = True
    while consolidated and len(groups) > 1:
        consolidated = False
        centroids = [
            _compute_weighted_cluster_centroid(m, embeddings, durations, energies)
            for m in groups
        ]
        group_durs = [sum(durations[idx] for idx in m) for m in groups]
        group_enrolled = [_best_enrolled_score(c) for c in centroids]

        # Try merging the smallest orphan unknown cluster first
        orphan_candidates = [
            i
            for i in range(len(groups))
            if group_enrolled[i][1] < match_threshold
            and (
                group_durs[i] < orphan_max_duration_sec
                or len(groups[i]) <= ORPHAN_CLUSTER_MAX_SEGMENTS
            )
        ]
        orphan_candidates.sort(key=lambda idx: (group_durs[idx], len(groups[idx])))

        for orphan_idx in orphan_candidates:
            best_target = -1
            best_sim = -1.0
            for target_idx in range(len(groups)):
                if target_idx == orphan_idx:
                    continue
                sim = cosine_similarity(centroids[orphan_idx], centroids[target_idx])
                if sim >= orphan_merge_min_sim and sim > best_sim:
                    best_sim = sim
                    best_target = target_idx

            if best_target >= 0:
                groups[best_target] = sorted(groups[best_target] + groups[orphan_idx])
                groups.pop(orphan_idx)
                consolidated = True
                break

    sorted_groups = sorted(
        groups,
        key=lambda members: min(starts[m] for m in members),
    )

    k_clusters = len(sorted_groups)
    cluster_ids_arr = np.arange(k_clusters, dtype=np.int32)
    cluster_centroids = np.zeros((k_clusters, emb_dim), dtype=np.float32)
    cluster_first_starts = np.zeros((k_clusters,), dtype=np.float32)

    seg_cluster_ids = [-1] * n_total
    for cid, members in enumerate(sorted_groups):
        centroid = _compute_weighted_cluster_centroid(members, embeddings, durations, energies)
        cluster_centroids[cid] = centroid
        cluster_first_starts[cid] = float(min(starts[m] for m in members))
        for m in members:
            seg_cluster_ids[m] = cid

    centroid_matches = match_centroids_against_profiles(
        cluster_ids_arr,
        cluster_centroids,
        cluster_first_starts,
        enrolled_cache,
        threshold=match_threshold,
    )

    labels = [""] * n_total
    confidences = [0.0] * n_total

    for seg_idx in eligible_indices:
        cid = seg_cluster_ids[seg_idx]
        lbl, conf = centroid_matches[cid]
        labels[seg_idx] = lbl
        confidences[seg_idx] = conf

    # Assign short (< 1.8s) or non-eligible segments without EVER creating a new cluster
    for seg_idx in range(n_total):
        if labels[seg_idx]:
            continue
        emb = embeddings[seg_idx]
        if emb is not None and k_clusters > 0:
            query = l2_normalize(emb)
            # Check enrolled profiles first
            best_prof_name = ""
            best_prof_sim = -1.0
            for prof, ref_vec in enrolled_cache:
                sim = cosine_similarity(query, ref_vec)
                if sim > best_prof_sim:
                    best_prof_sim = sim
                    best_prof_name = prof.name
            # Check existing cluster centroids
            best_cid = -1
            best_c_sim = -1.0
            for cid in range(k_clusters):
                sim = cosine_similarity(query, cluster_centroids[cid])
                if sim > best_c_sim:
                    best_c_sim = sim
                    best_cid = cid

            if best_prof_sim >= match_threshold and best_prof_sim >= best_c_sim:
                labels[seg_idx] = best_prof_name
                confidences[seg_idx] = round(max(0.0, best_prof_sim), 4)
                # Link to matching cluster if one has the same speaker label
                if best_cid >= 0 and centroid_matches[best_cid][0] == best_prof_name:
                    seg_cluster_ids[seg_idx] = best_cid
                continue
            if best_cid >= 0 and best_c_sim >= match_threshold:
                lbl, _ = centroid_matches[best_cid]
                labels[seg_idx] = lbl
                confidences[seg_idx] = round(max(0.0, best_c_sim), 4)
                seg_cluster_ids[seg_idx] = best_cid
                continue

        inherited_label, inherited_cid = _inherit_nearest_speaker(
            seg_idx, starts, ends, channels, labels, seg_cluster_ids
        )
        labels[seg_idx] = inherited_label
        seg_cluster_ids[seg_idx] = inherited_cid
        confidences[seg_idx] = 0.0

    return GlobalClusteringResult(
        labels=labels,
        confidences=confidences,
        segment_cluster_ids=seg_cluster_ids,
        cluster_ids=cluster_ids_arr,
        cluster_centroids=cluster_centroids,
        cluster_first_starts=cluster_first_starts,
    )


@dataclass
class AcousticBarrierResult:
    """Three-criterion acoustic verification for a candidate speaker profile."""

    acoustic_clean_seconds: float
    acoustic_consistency: float
    conflict_with_profile: str | None
    acoustic_ready: bool


def evaluate_candidate_acoustics(
    *,
    job_dir: Path,
    segments: list[Any],
    source_speaker: str,
    suggested_name: str,
    speaker_store: SpeakerProfileStore,
    min_clean_sec: float = ACOUSTIC_BARRIER_MIN_CLEAN_SEC,
    min_consistency: float = ACOUSTIC_BARRIER_MIN_CONSISTENCY,
    conflict_threshold: float = ACOUSTIC_BARRIER_CONFLICT_THRESHOLD,
) -> AcousticBarrierResult:
    """Audit a candidate speaker's voice data in embeddings.npz against the 3-criterion barrier.

    1. ``acoustic_clean_seconds``: total non-overlapping clean speaking duration (>= 15.0s).
    2. ``acoustic_consistency``: mean cosine similarity of speaker's segment embeddings
       against their centroid (>= 0.55 prevents two speakers merged into one cluster).
    3. ``conflict_with_profile``: warns if centroid matches an existing enrolled profile
       at >= 0.65 cosine similarity (excluding exact match with ``suggested_name``).
    """
    target_cf = source_speaker.strip().casefold()
    suggested_cf = suggested_name.strip().casefold()

    own_indices: list[int] = []
    other_spans: list[tuple[float, float]] = []
    for idx, seg in enumerate(segments):
        s_start = float(getattr(seg, "start", 0.0) if not isinstance(seg, dict) else seg.get("start", 0.0))
        s_end = float(getattr(seg, "end", 0.0) if not isinstance(seg, dict) else seg.get("end", 0.0))
        s_spk = str(getattr(seg, "speaker", "") if not isinstance(seg, dict) else seg.get("speaker", "")).strip()
        if s_end <= s_start:
            continue
        if s_spk.casefold() == target_cf:
            own_indices.append(idx)
        else:
            other_spans.append((s_start, s_end))

    clean_indices: list[int] = []
    clean_seconds = 0.0
    for idx in own_indices:
        seg = segments[idx]
        s_start = float(getattr(seg, "start", 0.0) if not isinstance(seg, dict) else seg.get("start", 0.0))
        s_end = float(getattr(seg, "end", 0.0) if not isinstance(seg, dict) else seg.get("end", 0.0))
        overlaps = any(
            not (s_end <= o_start + 0.05 or s_start >= o_end - 0.05)
            for o_start, o_end in other_spans
        )
        if not overlaps:
            clean_indices.append(idx)
            clean_seconds += max(0.0, s_end - s_start)

    clean_seconds = round(clean_seconds, 2)
    consistency = 0.0
    conflict_profile: str | None = None

    npz_path = job_dir / "embeddings.npz"
    if npz_path.is_file():
        try:
            with np.load(npz_path) as data:
                emb_mat = np.asarray(data["segment_embeddings"], dtype=np.float32)
                has_emb = np.asarray(data["segment_has_embedding"], dtype=bool)

            vecs: list[np.ndarray] = []
            check_indices = clean_indices if clean_indices else own_indices
            for idx in check_indices:
                if idx < emb_mat.shape[0] and bool(has_emb[idx]):
                    v = l2_normalize(emb_mat[idx])
                    if float(np.linalg.norm(v)) > 1e-6:
                        vecs.append(v)

            if vecs:
                centroid = l2_normalize(np.mean(np.vstack(vecs), axis=0))
                if len(vecs) >= 2:
                    sims = [cosine_similarity(v, centroid) for v in vecs]
                    consistency = round(float(np.mean(sims)), 4)
                else:
                    consistency = 1.0 if clean_seconds >= min_clean_sec else 0.75

                best_conflict_name: str | None = None
                best_conflict_sim = -1.0
                for prof, ref_vec in speaker_store.load_embeddings():
                    if prof.name.strip().casefold() == suggested_cf:
                        continue
                    sim = cosine_similarity(centroid, ref_vec)
                    if sim >= conflict_threshold and sim > best_conflict_sim:
                        best_conflict_sim = sim
                        best_conflict_name = prof.name
                conflict_profile = best_conflict_name
        except Exception:  # noqa: BLE001
            consistency = 0.0

    acoustic_ready = (
        clean_seconds >= min_clean_sec
        and consistency >= min_consistency
        and conflict_profile is None
    )
    return AcousticBarrierResult(
        acoustic_clean_seconds=clean_seconds,
        acoustic_consistency=consistency,
        conflict_with_profile=conflict_profile,
        acoustic_ready=acoustic_ready,
    )
