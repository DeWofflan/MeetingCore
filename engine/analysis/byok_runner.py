"""Optional BYOK / Local LLM two-pass analysis runner using httpx."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from engine.analysis.schemas import (
    GapItem,
    MeetingSummary,
    SelfAuditResult,
)

ByokProvider = Literal["groq", "gemini", "nvidia_nim", "openai_compatible", "ollama"]
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)

BYOK_PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "nvidia_nim": "https://integrate.api.nvidia.com/v1",
    "openai_compatible": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "ollama": "http://127.0.0.1:11434",
}


class ByokConfigurationError(ValueError):
    """Raised when BYOK runner configuration is incomplete or invalid."""


class ByokExecutionError(RuntimeError):
    """Raised when an upstream LLM call fails or returns unparseable output."""


class ByokConfig(BaseModel):
    """Runtime configuration for an optional BYOK or local Ollama analysis run.

    Note: API keys are held only in memory for the duration of the request and
    are never persisted to disk or logged.
    """

    provider: ByokProvider = "ollama"
    model: str = "llama3.1"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    timeout_sec: float = Field(default=120.0, ge=5.0, le=600.0)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)


class ByokAnalysisOutput(BaseModel):
    """Combined two-pass output from ByokRunner."""

    summary: MeetingSummary
    gaps: list[GapItem] = Field(default_factory=list)
    self_audit: SelfAuditResult
    provider: ByokProvider
    model: str


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw LLM text, tolerating fenced markdown code blocks."""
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
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ByokExecutionError(f"LLM çıktısı geçerli JSON değil: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ByokExecutionError("LLM JSON çıktısı kök nesne (dict) olmalıdır.")
    return parsed


class ByokRunner:
    """Two-pass cognitive runner: (1) Draft extraction -> (2) Self-audit Gap Analysis."""

    def __init__(
        self,
        config: ByokConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._external_client = http_client

    def _validate_config(self) -> None:
        if self.config.provider in {"gemini", "groq", "nvidia_nim"} and not (
            self.config.api_key or ""
        ).strip():
            raise ByokConfigurationError(
                f"{self.config.provider} sağlayıcısı için API anahtarı gereklidir."
            )
        if self.config.provider == "openai_compatible":
            base = (self.config.base_url or "https://api.openai.com/v1").strip()
            is_local = any(
                host in base.lower()
                for host in ("127.0.0.1", "localhost", "0.0.0.0")
            )
            if not is_local and not (self.config.api_key or "").strip():
                raise ByokConfigurationError(
                    "OpenAI-uyumlu uzak uç nokta için API anahtarı gereklidir."
                )

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        self._validate_config()
        if self._external_client is not None:
            return self._dispatch(self._external_client, system_prompt, user_prompt)
        with httpx.Client(timeout=self.config.timeout_sec) as client:
            return self._dispatch(client, system_prompt, user_prompt)

    def _dispatch(
        self,
        client: httpx.Client,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if self.config.provider in {"openai_compatible", "groq", "nvidia_nim"}:
            return self._call_openai_compatible(client, system_prompt, user_prompt)
        if self.config.provider == "gemini":
            return self._call_gemini(client, system_prompt, user_prompt)
        return self._call_ollama(client, system_prompt, user_prompt)

    def _call_openai_compatible(
        self,
        client: httpx.Client,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        default_base = BYOK_PROVIDER_BASE_URLS.get(
            self.config.provider, "https://api.openai.com/v1"
        )
        base_url = (self.config.base_url or default_base).rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])
        except Exception as exc:
            raise ByokExecutionError(
                f"OpenAI-uyumlu uç nokta çağrısı başarısız: {exc}"
            ) from exc

    def _call_gemini(
        self,
        client: httpx.Client,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        base_url = (
            self.config.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        url = f"{base_url}/models/{self.config.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.config.api_key or "",
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "responseMimeType": "application/json",
            },
        }
        try:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            return "".join(str(p.get("text", "")) for p in parts)
        except Exception as exc:
            raise ByokExecutionError(f"Gemini REST API çağrısı başarısız: {exc}") from exc

    def _call_ollama(
        self,
        client: httpx.Client,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        base_url = (self.config.base_url or "http://127.0.0.1:11434").rstrip("/")
        url = f"{base_url}/api/chat"
        payload = {
            "model": self.config.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.config.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["message"]["content"])
        except Exception as exc:
            raise ByokExecutionError(f"Ollama çağrısı başarısız: {exc}") from exc

    def run_two_pass(
        self,
        *,
        job_id: str,
        title: str,
        transcript_text: str,
        protocol_text: str,
        approved_context: str = "",
        meeting_date: str | None = None,
    ) -> ByokAnalysisOutput:
        """Execute Pass 1 (Draft Summary) followed by Pass 2 (Self-Audit Gap Analysis)."""
        date_str = meeting_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # --- Pass 1: Draft Extraction ---
        pass1_system = (
            "Sen MeetingCore analiz motorusun. Yalnızca geçerli JSON üret. "
            "Aşağıdaki analiz protokolüne harfiyen uy:\n\n"
            f"{protocol_text}"
        )
        pass1_user = (
            f"Görev: Aşağıdaki toplantı transkriptinden yapısal taslak çıkar.\n"
            f"meeting_id: {job_id}\n"
            f"title: {title}\n"
            f"date: {date_str}\n\n"
            "Beklenen JSON şeması:\n"
            "{\n"
            '  "meeting_id": "string",\n'
            '  "title": "string",\n'
            '  "date": "YYYY-MM-DD",\n'
            '  "participants": ["string"],\n'
            '  "executive_summary": "string",\n'
            '  "decisions": [{"agenda_id": "AG-01", "title": "string", "decision": "string", '
            '"scope": "string|null", "status": "RESOLVED|OPEN_ENDED|SKIPPED|CONFLICTED", '
            '"speaker": "string|null", "source_timestamp": "[MM:SS]"}],\n'
            '  "action_items": [{"owner": "string", "task": "string", "deadline": "string|null", '
            '"priority": "low|medium|high|critical", "source_timestamp": "[MM:SS]"}],\n'
            '  "open_questions": ["string"],\n'
            '  "new_ideas": ["string"]\n'
            "}\n\n"
            f"--- MEVCUT ONAYLI BAĞLAM (03_Approved) ---\n{approved_context or '(Boş)'}\n\n"
            f"--- TOPLANTI TRANSKRİPTİ ---\n{transcript_text}"
        )

        pass1_raw = self._call_llm(pass1_system, pass1_user)
        pass1_data = _extract_json_payload(pass1_raw)
        pass1_data.setdefault("meeting_id", job_id)
        pass1_data.setdefault("title", title)
        pass1_data.setdefault("date", date_str)
        summary = MeetingSummary.model_validate(pass1_data)

        # --- Pass 2: Self-Audit & Gap Analysis ---
        pass2_system = (
            "Sen MeetingCore Öz-Sorgulama (Verifier / Critic) denetçisisin. "
            "Üretilen taslağı ham transkript ve mevcut 03_Approved dokümanlarına göre eleştirel "
            "biçimde denetle; eksik sahip, eksik teslim tarihi, muğlak karar, çelişki ve eksik "
            "bağlamları yakala. Yalnızca geçerli JSON üret."
        )
        pass2_user = (
            "Aşağıdaki Pass 1 taslağını ham transkript ve onaylı bağlamla karşılaştırarak denetle.\n"
            "Beklenen JSON şeması:\n"
            "{\n"
            '  "passed": true/false,\n'
            '  "checked_against_transcript": true,\n'
            '  "checked_against_approved_context": true,\n'
            '  "checks": [{"criterion": "string", "passed": true/false, "details": "string"}],\n'
            '  "gaps": [{"category": "missing_owner|missing_deadline|unresolved_conflict|'
            'ambiguous_decision|missing_context", "severity": "low|medium|high|critical", '
            '"description": "string", "evidence_timestamp": "[MM:SS]|null", '
            '"suggested_question": "string", "related_agenda_id": "string|null"}],\n'
            '  "contradictions": ["string"],\n'
            '  "warnings": ["string"],\n'
            '  "revised_notes": "string|null"\n'
            "}\n\n"
            f"--- PASS 1 TASLAĞI ---\n{summary.model_dump_json(indent=2)}\n\n"
            f"--- MEVCUT ONAYLI BAĞLAM (03_Approved) ---\n{approved_context or '(Boş)'}\n\n"
            f"--- HAM TRANSKRİPT ---\n{transcript_text}"
        )

        pass2_raw = self._call_llm(pass2_system, pass2_user)
        pass2_data = _extract_json_payload(pass2_raw)
        self_audit = SelfAuditResult.model_validate(pass2_data)

        return ByokAnalysisOutput(
            summary=summary,
            gaps=list(self_audit.gaps),
            self_audit=self_audit,
            provider=self.config.provider,
            model=self.config.model,
        )

    def repair_transcript(
        self,
        *,
        turns: list[dict[str, Any]],
        vocabulary_prompt: str = "",
        speakers: list[str] | None = None,
        approved_context: str = "",
    ) -> list[dict[str, Any]]:
        """Contextually repair phonetic/STT distortions in grouped transcript turns.

        Never summarizes or drops content; returns per-turn repaired text and an
        explicit corrections list ([{original, corrected, reason}]).
        """
        if not turns:
            return []

        system_prompt = (
            "Sen MeetingCore Bağlamsal Transkript Onarım uzmanısın. "
            "Yalnızca fonetik/STT kaynaklı kelime bozulmalarını, yanlış yazılmış özel isimleri, "
            "teknik terimleri ve yutulmuş ekleri bağlamdan çıkararak düzelt. "
            "Konuşmacının anlamını değiştirme, özetleme yapma ve yeni bilgi uydurma. "
            "Yalnızca geçerli JSON üret."
        )
        compact_turns = [
            {
                "turn_id": t.get("turn_id"),
                "speaker": t.get("speaker"),
                "raw_text": t.get("raw_text") or t.get("text") or "",
            }
            for t in turns
        ]
        user_prompt = (
            "Aşağıdaki konuşma bloklarını (turns) özel sözlük, konuşmacı listesi ve onaylı bağlam "
            "ışığında onar. Her değişiklik için `corrections` dizisinde original, corrected ve reason yaz.\n\n"
            "Beklenen JSON şeması:\n"
            "{\n"
            '  "repaired_turns": [\n'
            "    {\n"
            '      "turn_id": "turn_001",\n'
            '      "repaired_text": "düzeltilmiş metin",\n'
            '      "corrections": [{"original": "eski", "corrected": "yeni", "reason": "kısa gerekçe"}]\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Özel Terim Sözlüğü: {vocabulary_prompt.strip() or '(Yok)'}\n"
            f"Kayıtlı Konuşmacılar: {', '.join(speakers or []) or '(Yok)'}\n"
            f"Onaylı Bağlam Özeti: {approved_context[:2500] if approved_context else '(Yok)'}\n\n"
            f"Konuşma Blokları (JSON):\n{json.dumps(compact_turns, ensure_ascii=False, indent=2)}"
        )

        raw = self._call_llm(system_prompt, user_prompt)
        parsed = _extract_json_payload(raw)
        repaired_turns = parsed.get("repaired_turns")
        if not isinstance(repaired_turns, list):
            raise ByokExecutionError("LLM onarım yanıtı 'repaired_turns' dizisi içermiyor.")
        return [item for item in repaired_turns if isinstance(item, dict)]
