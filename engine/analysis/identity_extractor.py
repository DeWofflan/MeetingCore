"""Two-layer conversational speaker identity extraction with acoustic barrier verification.

Layer 1: Deterministic Turkish self-introduction rules (0 API, instant) with strict
         3rd-person mention rejection.
Layer 2: Optional BYOK LLM / MCP contextual address-response chain analysis.

Security invariant:
    Candidate profiles are NEVER written directly to SpeakerProfileStore.
    They are stored strictly in ``workspace_data/jobs/{job_id}/candidates.json``
    and require explicit human approval before voiceprint enrollment.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from engine.analysis.byok_runner import ByokRunner, _extract_json_any
from engine.audio.pipeline_local import TranscriptDocument, ensure_transcript_turns, format_timestamp
from engine.audio.voiceprint import SpeakerProfileStore, evaluate_candidate_acoustics

UNKNOWN_SPEAKER_RE = re.compile(r"^(?:konuşmacı|speaker)\s+\d+$", re.IGNORECASE)

# Direct first-person Turkish self-introduction patterns
_SELF_INTRO_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:merhaba|selam|selamlar|günaydın|iyi\s+günler|iyi\s+akşamlar|hoş\s+bulduk)"
        r"[,!.\s]+ben\s+([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})\b",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"\b(?:benim\s+adım|adım)\s+([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})\b",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"(?:^|[.!?]\s+)ben\s+([A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,23})(?=\s*(?:[,!.]|$|\s+(?:olarak|konuşuyorum|katılıyorum|geldim|buradayım)))",
        re.UNICODE,
    ),
]

# Reject 3rd-person suffixes or verbs immediately following the candidate token
_THIRD_PERSON_FOLLOW_RE = re.compile(
    r"^\s*(?:['’](?:in|ın|un|ün|nin|nın|nun|nün|e|a|ye|ya|i|ı|u|ü|de|da|te|ta|den|dan|ten|tan|la|le|yla|yle)\b"
    r"|\b(?:bana|bize|sana|ona|dün|bugün|yarın|attı|dedi|söyledi|gönderdi|gelecek|geldi|gitti|yaptı|yazdı|aradı|dosyası|raporu|hakkında|ile|da|de)\b)",
    re.IGNORECASE | re.UNICODE,
)

_TURKISH_NON_NAME_WORDS: frozenset[str] = frozenset(
    {
        "burada",
        "buradayım",
        "şimdi",
        "böyle",
        "şöyle",
        "tamam",
        "evet",
        "hayır",
        "hazırım",
        "değil",
        "bir",
        "bu",
        "şu",
        "çok",
        "iyi",
        "kötü",
        "yeni",
        "eski",
        "hemen",
        "yarın",
        "dün",
        "bugün",
        "önce",
        "sonra",
        "zaten",
        "aslında",
        "galiba",
        "sanırım",
        "bence",
        "biz",
        "siz",
        "onlar",
        "herkes",
        "kimse",
        "kendim",
        "biraz",
        "fazla",
        "yok",
        "var",
        "geldim",
        "gittim",
        "baktım",
        "yaptım",
        "dedim",
        "konuşuyorum",
        "dinliyorum",
        "katılıyorum",
        "başlıyorum",
        "devam",
        "şey",
        "arkadaşlar",
        "ekip",
        "hocam",
        "abi",
        "abla",
        "müdürüm",
        "bey",
        "hanım",
    }
)


class SpeakerCandidate(BaseModel):
    """Human-approval candidate mapping an unknown speaker cluster to a real person name."""

    candidate_id: str
    source_speaker: str
    suggested_name: str
    confidence_label: Literal["high", "medium", "low"] = "medium"
    evidence_type: Literal["self_intro", "address_response", "context"] = "self_intro"
    evidence_timestamp: str = "[00:00]"
    evidence_quote: str = ""
    acoustic_clean_seconds: float = 0.0
    acoustic_consistency: float = 0.0
    conflict_with_profile: str | None = None
    acoustic_ready: bool = False
    status: Literal["pending", "approved", "rejected"] = "pending"


def is_unknown_speaker_label(speaker: str) -> bool:
    """Return True if the label is an un-enrolled cluster like 'Konuşmacı 2' or 'Speaker 1'."""
    return bool(UNKNOWN_SPEAKER_RE.match((speaker or "").strip()))


def turkish_title_name(raw_name: str) -> str:
    """Capitalize a Turkish personal name properly (handling i -> İ and ı -> I)."""
    parts: list[str] = []
    for token in (raw_name or "").strip().split():
        if not token:
            continue
        first = token[0]
        if first == "i":
            head = "İ"
        elif first == "ı":
            head = "I"
        else:
            head = first.upper()
        rest = token[1:].replace("İ", "i").replace("I", "ı").lower()
        parts.append(head + rest)
    return " ".join(parts)


def _is_valid_name_token(token: str) -> bool:
    clean = token.strip()
    if len(clean) < 2 or len(clean) > 24:
        return False
    if not clean.isalpha():
        return False
    if clean.casefold() in _TURKISH_NON_NAME_WORDS:
        return False
    return True


def extract_deterministic_candidates(doc: TranscriptDocument) -> list[SpeakerCandidate]:
    """Layer 1: Extract high-confidence speaker names from direct Turkish self-introductions.

    Strictly ignores 3rd-person mentions (e.g. 'Yasemin dün dosyayı attı').
    """
    doc = ensure_transcript_turns(doc)
    found_by_speaker: dict[str, SpeakerCandidate] = {}

    for turn in doc.turns:
        if not is_unknown_speaker_label(turn.speaker):
            continue
        if turn.speaker in found_by_speaker:
            continue

        text = (turn.text or turn.raw_text or "").strip()
        if not text:
            continue

        for pat in _SELF_INTRO_PATTERNS:
            match = pat.search(text)
            if not match:
                continue
            raw_token = match.group(1).strip()
            if not _is_valid_name_token(raw_token):
                continue

            # Guard against 3rd-person suffix or action immediately after the matched name
            tail = text[match.end(1) :]
            if _THIRD_PERSON_FOLLOW_RE.match(tail):
                continue

            suggested = turkish_title_name(raw_token)
            quote = text[:160].strip()
            found_by_speaker[turn.speaker] = SpeakerCandidate(
                candidate_id=f"cand_{uuid.uuid4().hex[:10]}",
                source_speaker=turn.speaker,
                suggested_name=suggested,
                confidence_label="high",
                evidence_type="self_intro",
                evidence_timestamp=format_timestamp(turn.start),
                evidence_quote=quote,
                status="pending",
            )
            break

    return list(found_by_speaker.values())


def extract_llm_candidates(
    doc: TranscriptDocument,
    runner: ByokRunner,
) -> list[SpeakerCandidate]:
    """Layer 2: Contextual address-response chain analysis via optional BYOK LLM."""
    doc = ensure_transcript_turns(doc)
    unknowns = sorted({t.speaker for t in doc.turns if is_unknown_speaker_label(t.speaker)})
    if not unknowns:
        return []

    lines: list[str] = []
    for t in doc.turns[:80]:
        ts = format_timestamp(t.start)
        txt = (t.text or t.raw_text or "").strip()
        if txt:
            lines.append(f"{ts} {t.speaker}: {txt}")

    system_prompt = (
        "Sen MeetingCore Konuşmacı Kimlik Tespit uzmanısın. "
        "Transkriptteki bilinmeyen konuşmacıların ('Konuşmacı 1', 'Konuşmacı 2'...) gerçek isimlerini "
        "yalnızca güçlü kanıtlara (kendini tanıtma veya doğrudan hitap-yanıt zinciri: ör. bir kişi "
        "'Yasemin sen ne diyorsun?' diye sorup hemen ardından Konuşmacı 2 yanıtlıyorsa) dayanarak çıkar. "
        "3. şahıs bahsetmelerini ('Yasemin dün attı', 'Ahmet gelecek' gibi) KESİNLİKLE reddet. "
        "Emin değilsen öneri üretme. Yalnızca geçerli JSON üret."
    )
    user_prompt = (
        f"Bilinmeyen konuşmacılar: {', '.join(unknowns)}\n\n"
        "Beklenen JSON şeması:\n"
        "{\n"
        '  "candidates": [\n'
        "    {\n"
        '      "source_speaker": "Konuşmacı 2",\n'
        '      "suggested_name": "Yasemin",\n'
        '      "confidence_label": "high|medium|low",\n'
        '      "evidence_type": "self_intro|address_response|context",\n'
        '      "evidence_timestamp": "[01:12]",\n'
        '      "evidence_quote": "kısa kanıt alıntısı"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Transkript:\n"
        + "\n".join(lines)
    )

    raw = runner._call_llm(system_prompt, user_prompt)
    parsed = _extract_json_any(raw)
    raw_items: list[Any] = []
    if isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        for key in ("candidates", "identities", "speakers", "items"):
            val = parsed.get(key)
            if isinstance(val, list):
                raw_items = val
                break

    results: list[SpeakerCandidate] = []
    seen_speakers: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        src = str(item.get("source_speaker") or "").strip()
        name = turkish_title_name(str(item.get("suggested_name") or "").strip())
        if not src or not name or src not in unknowns or src in seen_speakers:
            continue
        if not _is_valid_name_token(name.split()[0]):
            continue

        conf_raw = str(item.get("confidence_label") or "medium").strip().lower()
        conf: Literal["high", "medium", "low"] = (
            conf_raw if conf_raw in ("high", "medium", "low") else "medium"
        )
        ev_raw = str(item.get("evidence_type") or "context").strip().lower()
        ev_type: Literal["self_intro", "address_response", "context"] = (
            ev_raw if ev_raw in ("self_intro", "address_response", "context") else "context"
        )
        results.append(
            SpeakerCandidate(
                candidate_id=f"cand_{uuid.uuid4().hex[:10]}",
                source_speaker=src,
                suggested_name=name,
                confidence_label=conf,
                evidence_type=ev_type,
                evidence_timestamp=str(item.get("evidence_timestamp") or "[00:00]").strip(),
                evidence_quote=str(item.get("evidence_quote") or "").strip()[:180],
                status="pending",
            )
        )
        seen_speakers.add(src)
    return results


def enrich_candidates_with_acoustics(
    *,
    candidates: list[SpeakerCandidate],
    job_dir: Path,
    doc: TranscriptDocument,
    speaker_store: SpeakerProfileStore,
) -> list[SpeakerCandidate]:
    """Run every candidate through the 3-criterion acoustic barrier."""
    enriched: list[SpeakerCandidate] = []
    for cand in candidates:
        barrier = evaluate_candidate_acoustics(
            job_dir=job_dir,
            segments=doc.segments,
            source_speaker=cand.source_speaker,
            suggested_name=cand.suggested_name,
            speaker_store=speaker_store,
        )
        enriched.append(
            cand.model_copy(
                update={
                    "acoustic_clean_seconds": barrier.acoustic_clean_seconds,
                    "acoustic_consistency": barrier.acoustic_consistency,
                    "conflict_with_profile": barrier.conflict_with_profile,
                    "acoustic_ready": barrier.acoustic_ready,
                }
            )
        )
    return enriched


def load_candidates(job_dir: Path) -> list[SpeakerCandidate]:
    """Load persisted candidates.json for a job (or return empty list)."""
    path = job_dir / "candidates.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [SpeakerCandidate.model_validate(item) for item in raw]
    except Exception:  # noqa: BLE001
        return []


def save_candidates_atomic(job_dir: Path, candidates: list[SpeakerCandidate]) -> Path:
    """Atomically persist candidates.json inside workspace_data/jobs/{job_id}/."""
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "candidates.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps([c.model_dump() for c in candidates], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def merge_candidates(
    existing: list[SpeakerCandidate],
    incoming: list[SpeakerCandidate],
) -> list[SpeakerCandidate]:
    """Merge newly detected candidates while preserving already approved/rejected decisions."""
    by_speaker: dict[str, SpeakerCandidate] = {c.source_speaker: c for c in existing}
    for cand in incoming:
        prev = by_speaker.get(cand.source_speaker)
        if prev is not None and prev.status in ("approved", "rejected"):
            continue
        by_speaker[cand.source_speaker] = cand
    return list(by_speaker.values())
