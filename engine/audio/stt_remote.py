"""Hybrid cloud/local STT configuration, in-memory runtime secrets, and remote STT client."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from engine.audio.recorder import probe_media_duration, probe_wav_duration

SttMode = Literal["local", "remote_api"]
SttProvider = Literal["groq", "cloudflare", "openai_compatible", "gemini"]

MAX_REMOTE_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB chunk split threshold
DEFAULT_CHUNK_DURATION_SEC = 1800.0  # 30 minutes at 64 kbps (~14.4 MB)
DEFAULT_REMOTE_MP3_BITRATE = "64k"
STT_PREPROCESS_AF = "highpass=f=85,lowpass=f=7600,afftdn=nf=-25:tn=1,dynaudnorm=f=200:g=9:m=10:p=0.92:s=5"
ECAPA_PREPROCESS_AF = "highpass=f=85,lowpass=f=7600,dynaudnorm=f=250:g=11:m=8:p=0.90:s=5"

STT_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "groq": {
        "model": "whisper-large-v3-turbo",
        "base_url": "https://api.groq.com/openai/v1/audio/transcriptions",
    },
    "cloudflare": {
        "model": "@cf/openai/whisper",
        "base_url": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/audio/transcriptions",
    },
    "openai_compatible": {
        "model": "whisper-1",
        "base_url": "https://api.openai.com/v1/audio/transcriptions",
    },
    "gemini": {
        "model": "gemini-3.8-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
    },
}

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


class RemoteSttError(RuntimeError):
    """Raised when a remote cloud STT API request fails."""


class SttSettings(BaseModel):
    """Persisted STT configuration stored under the 'stt' key of workspace_data/config.json.

    Security invariant: API keys are NEVER part of this schema and are NEVER written to disk.
    """

    mode: SttMode = "local"
    provider: SttProvider = "groq"
    model: str = "whisper-large-v3-turbo"
    base_url: str | None = None
    account_id: str | None = None
    language: str = "tr"
    vocabulary_prompt: str = ""
    fallback_to_local: bool = True
    room_acoustics_mode: bool = True


class SttSettingsResponse(SttSettings):
    """API response model enriching SttSettings with non-sensitive runtime key status."""

    has_runtime_key: bool = False


class SttConfigStore:
    """Reads and writes the 'stt' block inside workspace_data/config.json."""

    def __init__(self, workspace_dir: Path | str) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.config_path = self.workspace_dir / "config.json"

    def _read_raw(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        try:
            loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def load(self) -> SttSettings:
        """Load persisted STT settings or return safe local defaults."""
        raw = self._read_raw()
        stt_block = raw.get("stt")
        if not isinstance(stt_block, dict):
            return SttSettings()
        try:
            return SttSettings.model_validate(stt_block)
        except Exception:  # noqa: BLE001
            return SttSettings()

    def save(self, settings: SttSettings) -> SttSettings:
        """Persist STT settings into workspace_data/config.json without touching other keys."""
        existing = self._read_raw()
        clean = SttSettings.model_validate(settings.model_dump())
        existing["stt"] = clean.model_dump()
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.config_path)
        return clean


class RuntimeSecretsStore:
    """Thread-safe in-memory secret store for STT and LLM API keys.

    Keys are synchronized at startup from OS Keychain via localhost-only API and
    kept strictly in Python process RAM. They are never serialized to disk or logs.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stt_keys: dict[str, str] = {}
        self._llm_keys: dict[str, str] = {}

    def set_stt_key(self, provider: str, api_key: str | None) -> None:
        clean_provider = provider.strip().lower()
        if not clean_provider:
            return
        with self._lock:
            if api_key and api_key.strip():
                self._stt_keys[clean_provider] = api_key.strip()
            else:
                self._stt_keys.pop(clean_provider, None)

    def get_stt_key(self, provider: str) -> str | None:
        with self._lock:
            return self._stt_keys.get(provider.strip().lower())

    def set_llm_key(self, provider: str, api_key: str | None) -> None:
        clean_provider = provider.strip().lower()
        if not clean_provider:
            return
        with self._lock:
            if api_key and api_key.strip():
                self._llm_keys[clean_provider] = api_key.strip()
            else:
                self._llm_keys.pop(clean_provider, None)

    def get_llm_key(self, provider: str) -> str | None:
        with self._lock:
            return self._llm_keys.get(provider.strip().lower())

    def update_bulk(
        self,
        *,
        stt_keys: dict[str, str | None] | None = None,
        llm_keys: dict[str, str | None] | None = None,
    ) -> dict[str, list[str]]:
        with self._lock:
            if stt_keys:
                for provider, val in stt_keys.items():
                    self.set_stt_key(provider, val)
            if llm_keys:
                for provider, val in llm_keys.items():
                    self.set_llm_key(provider, val)
            return self.status()

    def status(self) -> dict[str, list[str]]:
        """Return only provider names that currently have a key loaded in RAM."""
        with self._lock:
            return {
                "stt_providers_loaded": sorted(self._stt_keys.keys()),
                "llm_providers_loaded": sorted(self._llm_keys.keys()),
            }


def format_vocabulary_prompt(vocabulary_prompt: str) -> str:
    """Format custom terms as a natural Turkish hint for Whisper/cloud STT models."""
    cleaned = (vocabulary_prompt or "").strip()
    if not cleaned:
        return ""
    prefix = "Toplantı terimleri ve isimler:"
    if cleaned.casefold().startswith(prefix.casefold()):
        return cleaned
    return f"{prefix} {cleaned}"


def _run_ffmpeg_preprocess(
    wav_path: Path | str,
    output_path: Path | str,
    *,
    audio_filter: str,
) -> Path:
    """Create a temporary 16 kHz mono filtered WAV copy without modifying the raw source WAV."""
    src = Path(wav_path)
    dst = Path(output_path)
    if not src.exists():
        raise RemoteSttError(f"Ön işleme için ses dosyası bulunamadı: {src}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RemoteSttError("Akustik ön işleme için FFmpeg bulunamadı.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-af",
        audio_filter,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        err = (proc.stderr or "").strip() or f"exit={proc.returncode}"
        raise RemoteSttError(f"FFmpeg akustik ön işleme hatası: {err}")
    return dst


def preprocess_audio_for_stt(
    wav_path: Path | str,
    output_path: Path | str,
) -> Path:
    """Create a temporary 16 kHz mono cleaned copy for STT without altering the raw WAV.

    Applies highpass (85 Hz), lowpass (7600 Hz), gentle FFT denoising (afftdn),
    and smooth dynamic audio normalization (dynaudnorm) to suppress room noise
    floor and lift distant/quiet voices without pumping background hiss.
    """
    return _run_ffmpeg_preprocess(wav_path, output_path, audio_filter=STT_PREPROCESS_AF)


def preprocess_audio_for_voiceprint(
    wav_path: Path | str,
    output_path: Path | str,
) -> Path:
    """Create a temporary 16 kHz mono gently normalized copy for ECAPA-TDNN extraction.

    Removes 50/60 Hz room hum and levels quiet/distant voices while preserving
    vocal timbre and leaving the original raw WAV untouched on disk.
    """
    return _run_ffmpeg_preprocess(wav_path, output_path, audio_filter=ECAPA_PREPROCESS_AF)


@dataclass
class RemoteSttWord:
    """Single word-level timestamp returned by a remote STT provider."""

    word: str
    start: float
    end: float


@dataclass
class RemoteSttSegment:
    """Single timestamped text segment returned by a remote STT provider."""

    start: float
    end: float
    text: str
    words: list[RemoteSttWord] = field(default_factory=list)


@dataclass
class RemoteSttResult:
    """Aggregated transcription result from a remote STT provider."""

    segments: list[RemoteSttSegment]
    language: str
    provider: str
    model: str


def compress_wav_to_mp3(
    wav_path: Path | str,
    mp3_path: Path | str,
    *,
    bitrate: str = DEFAULT_REMOTE_MP3_BITRATE,
) -> Path:
    """Compress a WAV file to bandwidth-friendly 16 kHz mono CBR 64 kbps MP3 via FFmpeg."""
    src = Path(wav_path)
    dst = Path(mp3_path)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RemoteSttError("Bulut STT sıkıştırması için FFmpeg bulunamadı.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        bitrate,
        "-f",
        "mp3",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        err = (proc.stderr or "").strip() or f"exit={proc.returncode}"
        raise RemoteSttError(f"FFmpeg MP3 sıkıştırma hatası: {err}")
    return dst


def split_audio_for_remote(
    wav_path: Path | str,
    work_dir: Path,
    *,
    max_bytes: int = MAX_REMOTE_UPLOAD_BYTES,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    bitrate: str = DEFAULT_REMOTE_MP3_BITRATE,
) -> list[tuple[Path, float]]:
    """Compress WAV to 16 kHz mono CBR 64 kbps MP3; split into ffprobe-measured offset chunks if > max_bytes."""
    src = Path(wav_path)
    full_mp3 = work_dir / "upload_full.mp3"
    compress_wav_to_mp3(src, full_mp3, bitrate=bitrate)

    if full_mp3.stat().st_size <= max_bytes:
        return [(full_mp3, 0.0)]

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RemoteSttError("Büyük ses dosyasını bölmek için FFmpeg bulunamadı.")

    total_duration = probe_media_duration(src) or probe_wav_duration(src)
    if total_duration <= 0.0:
        return [(full_mp3, 0.0)]

    # Compute safe chunk duration proportional to max_bytes if needed
    estimated_bps = full_mp3.stat().st_size / max(total_duration, 1.0)
    safe_chunk_sec = min(chunk_duration_sec, max(60.0, (max_bytes * 0.85) / max(estimated_bps, 1.0)))

    chunks: list[tuple[Path, float]] = []
    cumulative_offset = 0.0
    idx = 0
    while cumulative_offset < total_duration - 0.05:
        chunk_path = work_dir / f"chunk_{idx:03d}.mp3"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{cumulative_offset:.4f}",
            "-t",
            f"{safe_chunk_sec:.4f}",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            bitrate,
            "-f",
            "mp3",
            str(chunk_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode != 0 or not chunk_path.exists() or chunk_path.stat().st_size == 0:
            err = (proc.stderr or "").strip() or f"exit={proc.returncode}"
            raise RemoteSttError(f"FFmpeg parçalama hatası (parça {idx}): {err}")
        chunks.append((chunk_path, round(cumulative_offset, 4)))
        actual_dur = probe_media_duration(chunk_path)
        step = actual_dur if actual_dur > 0.05 else safe_chunk_sec
        cumulative_offset += step
        idx += 1

    return chunks


def _parse_words_list(raw_words: Any, offset_sec: float) -> list[RemoteSttWord]:
    words: list[RemoteSttWord] = []
    if not isinstance(raw_words, list):
        return words
    for item in raw_words:
        if not isinstance(item, dict):
            continue
        token = str(item.get("word") or item.get("text") or "").strip()
        if not token:
            continue
        w_start = max(0.0, float(item.get("start", 0.0))) + offset_sec
        w_end = max(w_start, float(item.get("end", w_start - offset_sec)) + offset_sec)
        words.append(
            RemoteSttWord(
                word=token,
                start=round(w_start, 3),
                end=round(w_end, 3),
            )
        )
    return words


def _parse_openai_verbose_segments(
    payload: dict[str, Any],
    offset_sec: float,
    fallback_duration_sec: float,
) -> tuple[list[RemoteSttSegment], str | None]:
    """Parse OpenAI/Groq/Cloudflare verbose_json transcription response with word timestamps."""
    # Cloudflare Workers AI sometimes wraps payloads inside {"result": {...}}
    body = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    detected_lang = body.get("language")
    raw_segments = body.get("segments")
    top_words = _parse_words_list(body.get("words"), offset_sec)

    parsed: list[RemoteSttSegment] = []
    if isinstance(raw_segments, list) and raw_segments:
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            raw_start = max(0.0, float(seg.get("start", 0.0))) + offset_sec
            raw_end = max(raw_start, float(seg.get("end", raw_start - offset_sec)) + offset_sec)

            seg_words = _parse_words_list(seg.get("words"), offset_sec)
            if not seg_words and top_words:
                seg_words = [
                    w
                    for w in top_words
                    if (w.start + w.end) * 0.5 >= raw_start - 0.05
                    and (w.start + w.end) * 0.5 <= raw_end + 0.05
                ]

            if seg_words:
                start = round(seg_words[0].start, 3)
                end = round(max(seg_words[0].start, seg_words[-1].end), 3)
            else:
                start = round(raw_start, 3)
                end = round(raw_end, 3)

            parsed.append(RemoteSttSegment(start=start, end=end, text=text, words=seg_words))
        if parsed:
            return parsed, str(detected_lang) if detected_lang else None

    top_text = str(body.get("text") or "").strip()
    if top_text:
        if top_words:
            start_ts = round(top_words[0].start, 3)
            end_ts = round(max(top_words[0].start, top_words[-1].end), 3)
        else:
            start_ts = round(offset_sec, 3)
            end_ts = round(offset_sec + max(1.0, fallback_duration_sec), 3)
        parsed.append(RemoteSttSegment(start=start_ts, end=end_ts, text=top_text, words=top_words))
    return parsed, str(detected_lang) if detected_lang else None


def _parse_gemini_audio_segments(
    raw_text: str,
    offset_sec: float,
    fallback_duration_sec: float,
) -> list[RemoteSttSegment]:
    cleaned = raw_text.strip()
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        if cleaned:
            return [
                RemoteSttSegment(
                    start=offset_sec,
                    end=offset_sec + max(1.0, fallback_duration_sec),
                    text=cleaned,
                )
            ]
        return []

    seg_list = data.get("segments") if isinstance(data, dict) else data
    results: list[RemoteSttSegment] = []
    if isinstance(seg_list, list):
        for item in seg_list:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            start = max(0.0, float(item.get("start", 0.0))) + offset_sec
            end = max(start, float(item.get("end", start - offset_sec)) + offset_sec)
            results.append(RemoteSttSegment(start=start, end=end, text=text))
    return results


class RemoteSttClient:
    """Cloud STT client supporting Groq, Cloudflare Workers AI, OpenAI-compatible, and Gemini."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        timeout_sec: float = 180.0,
        max_upload_bytes: int = MAX_REMOTE_UPLOAD_BYTES,
    ) -> None:
        self._external_client = http_client
        self.timeout_sec = timeout_sec
        self.max_upload_bytes = max_upload_bytes

    def _resolve_endpoint(self, settings: SttSettings) -> tuple[str, str]:
        defaults = STT_PROVIDER_DEFAULTS.get(settings.provider, STT_PROVIDER_DEFAULTS["groq"])
        model = (settings.model or defaults["model"]).strip() or defaults["model"]

        if settings.provider == "groq":
            url = (settings.base_url or defaults["base_url"]).strip()
            return url, model

        if settings.provider == "cloudflare":
            if settings.base_url and settings.base_url.strip():
                return settings.base_url.strip(), model
            account_id = (settings.account_id or "").strip()
            if not account_id:
                raise RemoteSttError("Cloudflare STT için Account ID gereklidir.")
            return defaults["base_url"].format(account_id=account_id), model

        if settings.provider == "gemini":
            base = (settings.base_url or defaults["base_url"]).strip().rstrip("/")
            return f"{base}/models/{model}:generateContent", model

        # openai_compatible
        base = (settings.base_url or defaults["base_url"]).strip().rstrip("/")
        if not base.endswith("/audio/transcriptions"):
            base = f"{base}/audio/transcriptions"
        return base, model

    def _transcribe_chunk_openai_style(
        self,
        client: httpx.Client,
        *,
        url: str,
        model: str,
        api_key: str,
        mp3_path: Path,
        language: str,
        vocabulary_prompt: str,
        offset_sec: float,
        fallback_duration_sec: float,
    ) -> tuple[list[RemoteSttSegment], str | None]:
        headers = {"Authorization": f"Bearer {api_key}"}
        data: dict[str, Any] = {
            "model": model,
            "response_format": "verbose_json",
            "temperature": "0.0",
            "timestamp_granularities[]": ["segment", "word"],
        }
        if language:
            data["language"] = language
        formatted_prompt = format_vocabulary_prompt(vocabulary_prompt)
        if formatted_prompt:
            data["prompt"] = formatted_prompt

        try:
            with mp3_path.open("rb") as audio_fh:
                files = {"file": (mp3_path.name, audio_fh, "audio/mpeg")}
                resp = client.post(url, headers=headers, data=data, files=files)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            raise RemoteSttError(f"Bulut STT isteği başarısız ({url}): {exc}") from exc

        return _parse_openai_verbose_segments(payload, offset_sec, fallback_duration_sec)

    def _transcribe_chunk_gemini(
        self,
        client: httpx.Client,
        *,
        url: str,
        api_key: str,
        mp3_path: Path,
        language: str,
        vocabulary_prompt: str,
        offset_sec: float,
        fallback_duration_sec: float,
    ) -> tuple[list[RemoteSttSegment], str | None]:
        audio_b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
        vocab_hint = (
            f"\nÖzel terimler ve isimler (doğru yazım için referans): {vocabulary_prompt.strip()}"
            if vocabulary_prompt.strip()
            else ""
        )
        prompt = (
            f"Bu ses kaydını '{language or 'tr'}' dilinde eksiksiz metne dök ve yalnızca geçerli JSON döndür.\n"
            "Şema: {\"language\": \"tr\", \"segments\": [{\"start\": 0.0, \"end\": 4.2, \"text\": \"...\"}]}\n"
            "Zaman damgalarını saniye cinsinden gerçekçi ver; metni özetleme, olduğu gibi aktar."
            f"{vocab_hint}"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "audio/mp3", "data": audio_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        try:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            candidates = body.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            raw_text = "".join(str(p.get("text", "")) for p in parts)
        except Exception as exc:
            raise RemoteSttError(f"Gemini STT isteği başarısız: {exc}") from exc

        segments = _parse_gemini_audio_segments(raw_text, offset_sec, fallback_duration_sec)
        return segments, language or "tr"

    def transcribe(
        self,
        wav_path: Path | str,
        *,
        settings: SttSettings,
        api_key: str,
        language: str | None = None,
    ) -> RemoteSttResult:
        """Compress WAV to 48 kbps MP3, split if >20 MB, and transcribe via cloud STT API."""
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise RemoteSttError(f"{settings.provider} bulut STT için API anahtarı bulunamadı.")

        src = Path(wav_path)
        if not src.exists():
            raise RemoteSttError(f"Ses dosyası bulunamadı: {src}")

        url, model = self._resolve_endpoint(settings)
        lang = (language or settings.language or "tr").strip()
        total_duration = probe_wav_duration(src) or 1.0

        with tempfile.TemporaryDirectory(prefix="mc_remote_stt_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            preprocessed_wav = preprocess_audio_for_stt(src, tmp_root / "preprocessed_16k.wav")
            chunks = split_audio_for_remote(
                preprocessed_wav,
                tmp_root,
                max_bytes=self.max_upload_bytes,
            )

            all_segments: list[RemoteSttSegment] = []
            detected_language = lang

            def _run_chunks(client: httpx.Client) -> None:
                nonlocal detected_language
                for chunk_path, offset_sec in chunks:
                    if settings.provider == "gemini":
                        segs, chunk_lang = self._transcribe_chunk_gemini(
                            client,
                            url=url,
                            api_key=clean_key,
                            mp3_path=chunk_path,
                            language=lang,
                            vocabulary_prompt=settings.vocabulary_prompt,
                            offset_sec=offset_sec,
                            fallback_duration_sec=total_duration,
                        )
                    else:
                        segs, chunk_lang = self._transcribe_chunk_openai_style(
                            client,
                            url=url,
                            model=model,
                            api_key=clean_key,
                            mp3_path=chunk_path,
                            language=lang,
                            vocabulary_prompt=settings.vocabulary_prompt,
                            offset_sec=offset_sec,
                            fallback_duration_sec=total_duration,
                        )
                    if chunk_lang:
                        detected_language = chunk_lang
                    all_segments.extend(segs)

            if self._external_client is not None:
                _run_chunks(self._external_client)
            else:
                with httpx.Client(timeout=self.timeout_sec) as client:
                    _run_chunks(client)

        return RemoteSttResult(
            segments=all_segments,
            language=detected_language,
            provider=settings.provider,
            model=model,
        )
