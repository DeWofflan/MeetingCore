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
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)
DEFAULT_REPAIR_CHUNK_SIZE = 10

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


def _find_balanced_json_span(text: str) -> str | None:
    """Locate the first balanced outermost JSON object {...} or array [...] in text."""
    first_obj = text.find("{")
    first_arr = text.find("[")
    candidates = [pos for pos in (first_obj, first_arr) if pos != -1]
    if not candidates:
        return None

    for start in sorted(candidates):
        open_ch = text[start]
        close_ch = "}" if open_ch == "{" else "]"
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def _extract_json_any(raw_text: str) -> dict[str, Any] | list[Any]:
    """Parse JSON object or array from raw LLM output, tolerating fences and surrounding prose."""
    cleaned = (raw_text or "").lstrip("\ufeff").strip()
    if not cleaned:
        raise ByokExecutionError("Model boş yanıt döndürdü; geçerli JSON alınamadı.")

    attempts: list[str] = []

    # 1. Extract content inside fenced markdown blocks if present
    for match in _FENCED_BLOCK_RE.finditer(cleaned):
        block = match.group(1).strip()
        if block:
            attempts.append(block)
            span = _find_balanced_json_span(block)
            if span and span != block:
                attempts.append(span)

    # 2. Direct full string and outermost balanced {...} or [...] span
    attempts.append(cleaned)
    outer_span = _find_balanced_json_span(cleaned)
    if outer_span and outer_span != cleaned:
        attempts.append(outer_span)

    # 3. Broad first-open to last-close fallback
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        s = cleaned.find(open_ch)
        e = cleaned.rfind(close_ch)
        if s != -1 and e != -1 and e > s:
            slice_str = cleaned[s : e + 1]
            if slice_str not in attempts:
                attempts.append(slice_str)

    last_err: Exception | None = None
    for candidate in attempts:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError as exc:
            last_err = exc
            continue

    raise ByokExecutionError(
        f"Model geçerli JSON yanıtı döndürmedi: {last_err or 'Ayrıştırma başarısız'}"
    )


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object (dict) from raw LLM text, tolerating fenced markdown code blocks."""
    parsed = _extract_json_any(raw_text)
    if not isinstance(parsed, dict):
        raise ByokExecutionError("Model geçerli JSON nesnesi (dict) döndürmedi.")
    return parsed


def _format_http_error(provider: str, base_url: str, model: str, exc: Exception) -> str:
    """Translate low-level httpx errors into clear, actionable Turkish user messages."""
    if isinstance(exc, httpx.ConnectError):
        if provider == "ollama":
            host = base_url.replace("http://", "").replace("https://", "").rstrip("/")
            return f"Seçili yerel Ollama sunucusuna ({host}) ulaşılamadı. Ollama servisinin çalıştığından emin olun."
        return f"Seçili sağlayıcıya ({base_url}) bağlanılamadı. İnternet bağlantısını ve uç nokta adresini kontrol edin."
    if isinstance(exc, httpx.TimeoutException):
        return "Dil modeli isteği zaman aşımına uğradı. Daha hızlı bir model deneyin veya tekrar deneyin."
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return f"Seçili sağlayıcı ({provider}) API anahtarını reddetti (HTTP {status}). Ayarlar → Analiz & LLM bölümünden anahtarı kontrol edin."
        if status == 404:
            return f"Seçili model veya uç nokta bulunamadı (HTTP 404): {model}"
        if status == 429:
            return f"Sağlayıcı ({provider}) hız veya kota sınırına ulaşıldı (HTTP 429). Kısa süre sonra tekrar deneyin."
        detail_snippet = ""
        try:
            err_body = exc.response.json()
            if isinstance(err_body, dict):
                err_obj = err_body.get("error")
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    detail_snippet = f" ({str(err_obj['message'])[:140]})"
                elif isinstance(err_obj, str):
                    detail_snippet = f" ({err_obj[:140]})"
        except Exception:  # noqa: BLE001
            pass
        return f"Sağlayıcı sunucusu hata döndürdü (HTTP {status}){detail_snippet}."
    return f"Dil modeli çağrısı başarısız oldu: {exc}"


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
                f"Seçili sağlayıcı ({self.config.provider}) için API anahtarı tanımlı değil. "
                "Ayarlar → Analiz & LLM bölümünden API anahtarı ekleyin."
            )
        if self.config.provider == "openai_compatible":
            base = (self.config.base_url or "https://api.openai.com/v1").strip()
            is_local = any(
                host in base.lower()
                for host in ("127.0.0.1", "localhost", "0.0.0.0")
            )
            if not is_local and not (self.config.api_key or "").strip():
                raise ByokConfigurationError(
                    "Seçili sağlayıcı (openai_compatible) için API anahtarı tanımlı değil. "
                    "Ayarlar → Analiz & LLM bölümünden API anahtarı ekleyin."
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
            if resp.status_code == 400 and "response_format" in payload:
                # Some OpenAI-compatible endpoints/models reject response_format=json_object
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                resp = client.post(url, headers=headers, json=fallback_payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])
        except Exception as exc:
            raise ByokExecutionError(
                _format_http_error(self.config.provider, base_url, self.config.model, exc)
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
            raise ByokExecutionError(
                _format_http_error("gemini", base_url, self.config.model, exc)
            ) from exc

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
            raise ByokExecutionError(
                _format_http_error("ollama", base_url, self.config.model, exc)
            ) from exc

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

    def _normalize_repaired_items(
        self,
        raw_items: list[Any],
        chunk_turns: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Normalize turn_id types, tolerate missing fields, and preserve omitted turns."""
        canonical_by_exact: dict[str, dict[str, Any]] = {}
        canonical_by_num: dict[int, str] = {}
        for idx, t in enumerate(chunk_turns):
            tid = str(t.get("turn_id") or "").strip()
            if not tid:
                continue
            canonical_by_exact[tid] = t
            digits = re.sub(r"\D", "", tid)
            if digits:
                canonical_by_num[int(digits)] = tid
            canonical_by_num.setdefault(idx + 1, tid)

        repaired_by_id: dict[str, dict[str, Any]] = {}
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            raw_tid = item.get("turn_id")
            if raw_tid is None:
                continue
            tid_str = str(raw_tid).strip()
            resolved_tid = tid_str
            if resolved_tid not in canonical_by_exact:
                digits = re.sub(r"\D", "", tid_str)
                if digits and int(digits) in canonical_by_num:
                    resolved_tid = canonical_by_num[int(digits)]
                else:
                    continue

            orig_turn = canonical_by_exact[resolved_tid]
            orig_text = str(orig_turn.get("raw_text") or orig_turn.get("text") or "").strip()
            repaired_text = str(
                item.get("repaired_text")
                if item.get("repaired_text") is not None
                else item.get("text", orig_text)
            ).strip()
            if not repaired_text:
                repaired_text = orig_text

            raw_corrs = item.get("corrections")
            normalized_corrs: list[dict[str, str]] = []
            if isinstance(raw_corrs, list):
                for corr in raw_corrs:
                    if not isinstance(corr, dict):
                        continue
                    orig_val = str(corr.get("original") or "").strip()
                    corr_val = str(corr.get("corrected") or "").strip()
                    if orig_val and corr_val:
                        normalized_corrs.append(
                            {
                                "original": orig_val,
                                "corrected": corr_val,
                                "reason": str(corr.get("reason") or "").strip(),
                            }
                        )

            repaired_by_id[resolved_tid] = {
                "turn_id": resolved_tid,
                "repaired_text": repaired_text,
                "corrections": normalized_corrs,
            }

        # Preserve any turns omitted by the model without failing the request
        merged: list[dict[str, Any]] = []
        for t in chunk_turns:
            tid = str(t.get("turn_id") or "").strip()
            if not tid:
                continue
            if tid in repaired_by_id:
                merged.append(repaired_by_id[tid])
            else:
                orig_text = str(t.get("raw_text") or t.get("text") or "").strip()
                merged.append(
                    {
                        "turn_id": tid,
                        "repaired_text": orig_text,
                        "corrections": [],
                    }
                )
        return merged

    def repair_transcript(
        self,
        *,
        turns: list[dict[str, Any]],
        vocabulary_prompt: str = "",
        speakers: list[str] | None = None,
        approved_context: str = "",
        chunk_size: int = DEFAULT_REPAIR_CHUNK_SIZE,
    ) -> list[dict[str, Any]]:
        """Contextually repair phonetic/STT distortions in grouped transcript turns.

        Processes long transcripts in safe chunks, tolerates Markdown fences,
        prose wrappers, int/str turn_id mismatches, and missing optional fields,
        and preserves any turns omitted by the LLM.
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

        safe_chunk_size = max(1, int(chunk_size))
        all_repaired: list[dict[str, Any]] = []

        for offset in range(0, len(turns), safe_chunk_size):
            chunk = turns[offset : offset + safe_chunk_size]
            compact_turns = [
                {
                    "turn_id": t.get("turn_id"),
                    "speaker": t.get("speaker"),
                    "raw_text": t.get("raw_text") or t.get("text") or "",
                }
                for t in chunk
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
            parsed = _extract_json_any(raw)

            raw_items: list[Any] | None = None
            if isinstance(parsed, list):
                raw_items = parsed
            elif isinstance(parsed, dict):
                for key in ("repaired_turns", "turns", "items", "results"):
                    candidate = parsed.get(key)
                    if isinstance(candidate, list):
                        raw_items = candidate
                        break

            if raw_items is None:
                raise ByokExecutionError(
                    "Model geçerli JSON yanıtı döndürmedi ('repaired_turns' dizisi bulunamadı)."
                )

            all_repaired.extend(self._normalize_repaired_items(raw_items, chunk))

        return all_repaired
