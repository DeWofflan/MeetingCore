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
    ) -> SpeakerMatch:
        """Match an embedding against enrolled profiles, or cluster unknown speakers.

        Returns the enrolled team member name when cosine similarity >= threshold.
        Otherwise groups similar unknown segments into ``Konuşmacı 1``, ``Konuşmacı 2``, etc.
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

        new_label = f"Konuşmacı {len(clusters) + 1}"
        clusters.append(UnknownSpeakerCluster(label=new_label, centroid=query, count=1))
        return SpeakerMatch(
            speaker=new_label,
            speaker_id=None,
            confidence=round(max(0.0, best_score) if best_score > 0 else 0.0, 4),
            is_enrolled=False,
        )
