"""Rolling-memory real-time Co-Pilot engine (Proactive Pulse + Instant Q&A).

Architecture:
- Short-term memory: last ~40 live transcript lines (or last 8 minutes).
- Long-term memory: compressed rolling summary paragraph keeping token usage
  bounded even in multi-hour meetings.
- Read-only Vault context: pulls relevant excerpts from ``03_Approved`` via
  VaultConfigStore/ObsidianGitAdapter (max ~1500 chars, never writes to vault).
- Persistence: atomically writes session insights & Q&A to
  ``workspace_data/recordings/{job_id}/copilot_notes.json``.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from engine.adapters.config import VaultConfigStore
from engine.adapters.ports import VaultZone
from engine.analysis.byok_runner import ByokConfig, ByokRunner, _extract_json_any
from engine.audio.live_stream import LiveTranscriptLine
from engine.audio.pipeline_local import format_timestamp

InsightCategory = Literal["perspective", "contradiction", "blind_spot", "risk", "question"]
QuickActionType = Literal["answer_last_question", "alternative_view", "clarify_decision"]

_KEYWORD_TOKEN_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]{4,}", re.UNICODE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CopilotConfig(BaseModel):
    """Live Co-Pilot session configuration."""

    enabled: bool = False
    proactive_enabled: bool = True
    pulse_interval_sec: Literal[45, 60, 90] = 60


class CopilotInsight(BaseModel):
    """Single proactive perspective / contradiction / blind-spot / risk insight card."""

    id: str
    timestamp_sec: float
    timestamp_str: str
    category: InsightCategory = "perspective"
    title: str
    body: str
    suggested_question: str = ""
    created_at: str


class CopilotAnswer(BaseModel):
    """Single interactive Q&A or quick-action response."""

    id: str
    timestamp_sec: float
    timestamp_str: str
    question: str
    quick_action: QuickActionType | None = None
    answer: str
    created_at: str


class CopilotNotesDocument(BaseModel):
    """Persisted Co-Pilot insights and Q&A saved for a meeting job."""

    job_id: str
    rolling_summary: str = ""
    insights: list[CopilotInsight] = Field(default_factory=list)
    answers: list[CopilotAnswer] = Field(default_factory=list)
    updated_at: str = Field(default_factory=_utc_now_iso)


def copilot_notes_path(recordings_root: Path, job_id: str) -> Path:
    """Return canonical copilot_notes.json path for a job."""
    return Path(recordings_root) / job_id / "copilot_notes.json"


def load_copilot_notes(recordings_root: Path, job_id: str) -> CopilotNotesDocument:
    """Load persisted copilot_notes.json for a job (or empty document if absent)."""
    path = copilot_notes_path(recordings_root, job_id)
    if not path.is_file():
        return CopilotNotesDocument(job_id=job_id)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return CopilotNotesDocument.model_validate(raw)
    except Exception:  # noqa: BLE001
        return CopilotNotesDocument(job_id=job_id)


def save_copilot_notes_atomic(recordings_root: Path, doc: CopilotNotesDocument) -> Path:
    """Atomically write copilot_notes.json inside workspace_data/recordings/{job_id}/."""
    path = copilot_notes_path(recordings_root, doc.job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(doc.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


class LiveCopilotEngine:
    """Rolling-memory real-time Co-Pilot coordinator with Proactive Pulse and Instant Q&A."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        recordings_root: Path | None = None,
        max_short_lines: int = 40,
        short_window_sec: float = 480.0,
        max_approved_context_chars: int = 1500,
        runner_factory: Callable[[ByokConfig], ByokRunner] | None = None,
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.recordings_root = Path(recordings_root) if recordings_root else (self.workspace_dir / "recordings")
        self.config_store = VaultConfigStore(self.workspace_dir)
        self.max_short_lines = max(6, int(max_short_lines))
        self.short_window_sec = max(60.0, float(short_window_sec))
        self.max_approved_context_chars = max(300, int(max_approved_context_chars))
        self._runner_factory = runner_factory or (lambda cfg: ByokRunner(config=cfg))
        self._event_callback = event_callback

        self._lock = threading.RLock()
        self._config = CopilotConfig()
        self._active_job_id: str | None = None
        self._short_lines: list[LiveTranscriptLine] = []
        self._rolling_summary: str = ""
        self._insights: list[CopilotInsight] = []
        self._answers: list[CopilotAnswer] = []
        self._lines_since_last_pulse: int = 0

    def set_event_callback(self, callback: Callable[[str, dict[str, Any]], None] | None) -> None:
        with self._lock:
            self._event_callback = callback

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        cb = self._event_callback
        if cb is not None:
            try:
                cb(event_type, payload)
            except Exception:  # noqa: BLE001
                pass

    def get_config(self) -> CopilotConfig:
        with self._lock:
            return self._config.model_copy()

    def update_config(
        self,
        *,
        enabled: bool | None = None,
        proactive_enabled: bool | None = None,
        pulse_interval_sec: Literal[45, 60, 90] | None = None,
    ) -> CopilotConfig:
        with self._lock:
            data = self._config.model_dump()
            if enabled is not None:
                data["enabled"] = bool(enabled)
            if proactive_enabled is not None:
                data["proactive_enabled"] = bool(proactive_enabled)
            if pulse_interval_sec is not None:
                data["pulse_interval_sec"] = pulse_interval_sec
            self._config = CopilotConfig.model_validate(data)
            cfg = self._config.model_copy()
        self._emit("copilot_status", {"config": cfg.model_dump(), "active_job_id": self._active_job_id})
        return cfg

    def on_session_start(self, job_id: str) -> None:
        """Reset transient rolling buffers when a new live recording starts."""
        with self._lock:
            self._active_job_id = job_id
            self._short_lines = []
            self._rolling_summary = ""
            self._insights = []
            self._answers = []
            self._lines_since_last_pulse = 0
        self._emit("copilot_status", {"config": self._config.model_dump(), "active_job_id": job_id})

    def on_session_stop(self, job_id: str) -> None:
        """Persist final copilot_notes.json if any insights or answers were recorded."""
        with self._lock:
            if self._active_job_id == job_id and (self._insights or self._answers):
                self._persist_locked()
            if self._active_job_id == job_id:
                self._active_job_id = None
        self._emit("copilot_status", {"config": self._config.model_dump(), "active_job_id": None})

    def _persist_locked(self) -> None:
        if not self._active_job_id:
            return
        doc = CopilotNotesDocument(
            job_id=self._active_job_id,
            rolling_summary=self._rolling_summary,
            insights=list(self._insights),
            answers=list(self._answers),
            updated_at=_utc_now_iso(),
        )
        save_copilot_notes_atomic(self.recordings_root, doc)

    def add_live_line(self, line: LiveTranscriptLine) -> None:
        """Append a live transcript line and compress overflow into long-term rolling summary."""
        with self._lock:
            self._short_lines.append(line)
            self._lines_since_last_pulse += 1
            self._compact_memory_locked()
        self._emit("live_transcript", line.model_dump())

    def _compact_memory_locked(self) -> None:
        """Compress overflow lines (> max_short_lines or > short_window_sec) into rolling_summary."""
        if not self._short_lines:
            return

        overflow: list[LiveTranscriptLine] = []
        latest_ts = self._short_lines[-1].timestamp_sec

        # Age-based eviction (> 8 minutes old) while keeping at least 6 recent lines
        while (
            len(self._short_lines) > 6
            and (latest_ts - self._short_lines[0].timestamp_sec) > self.short_window_sec
        ):
            overflow.append(self._short_lines.pop(0))

        # Count-based eviction (> max_short_lines)
        if len(self._short_lines) > self.max_short_lines:
            excess = len(self._short_lines) - self.max_short_lines
            # Evict a small batch to amortize compaction
            evict_count = max(excess, min(8, len(self._short_lines) - 6))
            overflow.extend(self._short_lines[:evict_count])
            self._short_lines = self._short_lines[evict_count:]

        if not overflow:
            return

        # Deterministic concise compression keeps token budget strictly bounded (0 extra API latency)
        snippets = [
            f"{ln.timestamp_str} {ln.channel_label}: {ln.text[:110].strip()}"
            for ln in overflow
            if ln.text.strip()
        ]
        if not snippets:
            return
        combined = f"{self._rolling_summary}\n" if self._rolling_summary else ""
        combined += " | ".join(snippets)
        # Keep rolling summary compact (~1400 chars max)
        if len(combined) > 1400:
            combined = "..." + combined[-1397:]
        self._rolling_summary = combined.strip()

    def _read_approved_context(self) -> str:
        """Read-only lookup of relevant 03_Approved docs matching recent conversation keywords."""
        with self._lock:
            recent_text = " ".join(ln.text for ln in self._short_lines[-10:])
        tokens = _KEYWORD_TOKEN_RE.findall(recent_text)
        query = tokens[-1] if tokens else None
        try:
            adapter = self.config_store.get_adapter()
            docs = adapter.read_context(
                zone=VaultZone.APPROVED.value,
                query=query,
                max_items=4,
            )
            if not docs and query is not None:
                docs = adapter.read_context(zone=VaultZone.APPROVED.value, max_items=3)
            if not docs:
                return ""
            chunks: list[str] = []
            total = 0
            for doc in docs:
                snippet = f"### {doc.relative_path}\n{doc.content[:450].strip()}"
                if total + len(snippet) > self.max_approved_context_chars:
                    remaining = max(0, self.max_approved_context_chars - total)
                    if remaining > 40:
                        chunks.append(snippet[:remaining])
                    break
                chunks.append(snippet)
                total += len(snippet)
            return "\n\n".join(chunks)
        except Exception:  # noqa: BLE001
            return ""

    def _build_context_block(self) -> tuple[str, float]:
        with self._lock:
            lines_copy = list(self._short_lines)
            summary = self._rolling_summary
        latest_ts = lines_copy[-1].timestamp_sec if lines_copy else 0.0
        formatted_lines = "\n".join(
            f"{ln.timestamp_str} {ln.channel_label}: {ln.text}" for ln in lines_copy
        )
        approved = self._read_approved_context()
        block = (
            f"--- ÖNCEKİ KONUŞMA ÖZETİ (UZUN BELLEK) ---\n{summary or '(Henüz yok)'}\n\n"
            f"--- SON KONUŞMA AKIŞI (KISA BELLEK) ---\n{formatted_lines or '(Henüz canlı konuşma yok)'}\n\n"
            f"--- ONAYLI BİLGİ TABANI (03_Approved - SALT OKUNUR) ---\n{approved or '(Yok)'}"
        )
        return block, latest_ts

    def get_state(self, *, stt_status: str = "idle") -> dict[str, Any]:
        with self._lock:
            return {
                "config": self._config.model_dump(),
                "active_job_id": self._active_job_id,
                "stt_status": stt_status,
                "rolling_summary": self._rolling_summary,
                "live_lines": [ln.model_dump() for ln in self._short_lines],
                "insights": [ins.model_dump() for ins in self._insights],
                "answers": [ans.model_dump() for ans in self._answers],
            }

    def run_proactive_pulse(
        self,
        *,
        byok_cfg: ByokConfig,
        force: bool = False,
        min_new_lines: int = 2,
    ) -> CopilotInsight | None:
        """Evaluate rolling memory for high-value perspective, contradiction, blind spot, or risk.

        Respects the noise gate: if the LLM returns ``{"skip": true}``, no card is emitted.
        """
        with self._lock:
            if not force and self._lines_since_last_pulse < min_new_lines:
                return None
            if not self._short_lines and not self._rolling_summary:
                return None

        context_block, latest_ts = self._build_context_block()
        system_prompt = (
            "Sen toplantıyı canlı dinleyen sessiz ve keskin bir Co-Pilot asistansın. "
            "Yalnızca gerçekten yeni ve yüksek değerli bir çelişki, risk, kör nokta veya farklı bakış açısı "
            "yakalarsan kısa bir içgörü üret. Gereksiz, sıradan veya tekrar eden yorum ASLA yapma; "
            'önemli yeni bir şey yoksa kesinlikle {"skip": true} döndür. Yalnızca geçerli JSON üret.'
        )
        user_prompt = (
            "Aşağıdaki canlı toplantı bağlamını ve onaylı bilgi tabanını incele.\n"
            "Eğer önemli bir çelişki, kör nokta, risk veya değerli farklı bakış açısı YOKSA:\n"
            '{"skip": true}\n\n'
            "Eğer VARSA (3 saniyede okunabilecek kadar kısa ve net):\n"
            "{\n"
            '  "skip": false,\n'
            '  "category": "perspective|contradiction|blind_spot|risk|question",\n'
            '  "title": "En fazla 6 kelimelik net başlık",\n'
            '  "body": "En fazla 2-3 cümlelik özlü bakış açısı",\n'
            '  "suggested_question": "Toplantıda sorulabilecek tek cümlelik soru (opsiyonel)"\n'
            "}\n\n"
            f"{context_block}"
        )

        runner = self._runner_factory(byok_cfg)
        raw = runner._call_llm(system_prompt, user_prompt)
        parsed = _extract_json_any(raw)
        if not isinstance(parsed, dict):
            return None

        with self._lock:
            self._lines_since_last_pulse = 0

        if bool(parsed.get("skip", False)):
            return None

        title = str(parsed.get("title") or "").strip()
        body = str(parsed.get("body") or "").strip()
        if not title or not body:
            return None

        raw_cat = str(parsed.get("category") or "perspective").strip().lower()
        category: InsightCategory = (
            raw_cat
            if raw_cat in ("perspective", "contradiction", "blind_spot", "risk", "question")
            else "perspective"
        )
        insight = CopilotInsight(
            id=f"ins_{uuid.uuid4().hex[:10]}",
            timestamp_sec=round(latest_ts, 2),
            timestamp_str=format_timestamp(latest_ts),
            category=category,
            title=title[:120],
            body=body[:500],
            suggested_question=str(parsed.get("suggested_question") or "").strip()[:240],
            created_at=_utc_now_iso(),
        )
        with self._lock:
            self._insights.append(insight)
            self._persist_locked()
        self._emit("copilot_insight", insight.model_dump())
        return insight

    def ask(
        self,
        *,
        byok_cfg: ByokConfig,
        question: str | None = None,
        quick_action: QuickActionType | None = None,
    ) -> CopilotAnswer:
        """Answer an instant user question or execute a one-tap quick action using rolling memory."""
        clean_q = (question or "").strip()
        if not clean_q and quick_action is None:
            raise ValueError("Soru metni veya hızlı aksiyon belirtilmelidir.")

        if quick_action == "answer_last_question":
            display_q = "Son soruyu yanıtla"
            instruction = (
                "Son 30–60 saniyede karşı taraftan veya sohbetten gelen son soruyu tespit et ve "
                "toplantıda hemen okunabilecek 2–4 maddelik net, doğrudan bir yanıt taslağı yaz."
            )
        elif quick_action == "alternative_view":
            display_q = "Farklı bir bakış açısı sun"
            instruction = (
                "Şu an tartışılan konuya yapıcı ama zıt/farklı bir bakış açısı, alternatif çözüm ve "
                "gözden kaçan en kritik 2 riski 3 saniyede okunacak netlikte maddelerle yaz."
            )
        elif quick_action == "clarify_decision":
            display_q = "Eksikleri ve belirsizlikleri yakala"
            instruction = (
                "Şu an konuşulan kararda eksik kalan sahip (kim yapacak), teslim tarihi (ne zaman), "
                "kapsam belirsizliği veya onaylı belgelerle çelişki varsa tek bakışta maddelerle çıkar."
            )
        else:
            display_q = clean_q
            instruction = f"Kullanıcının canlı toplantı sorusunu yanıtla: {clean_q}"

        context_block, latest_ts = self._build_context_block()
        system_prompt = (
            "Sen canlı toplantı içindeki bir yöneticiye anlık destek veren Co-Pilot asistansın. "
            "Yanıtların Türkçe, çok kısa, net, maddeli ve 3 saniyede gözle taranabilir olmalıdır. "
            "Gereksiz giriş/selamlama yazma. Yalnızca geçerli JSON üret: {\"answer\": \"...\"}"
        )
        user_prompt = (
            f"Görev: {instruction}\n\n"
            'Beklenen JSON: {"answer": "Kısa, net ve maddeli yanıt"}\n\n'
            f"{context_block}"
        )

        runner = self._runner_factory(byok_cfg)
        raw = runner._call_llm(system_prompt, user_prompt)
        answer_text = ""
        try:
            parsed = _extract_json_any(raw)
            if isinstance(parsed, dict):
                answer_text = str(parsed.get("answer") or parsed.get("response") or "").strip()
        except Exception:  # noqa: BLE001
            answer_text = raw.strip()

        if not answer_text:
            answer_text = "Şu anki konuşma bağlamında net bir yanıt üretilemedi."

        ans = CopilotAnswer(
            id=f"ans_{uuid.uuid4().hex[:10]}",
            timestamp_sec=round(latest_ts, 2),
            timestamp_str=format_timestamp(latest_ts),
            question=display_q,
            quick_action=quick_action,
            answer=answer_text[:1500],
            created_at=_utc_now_iso(),
        )
        with self._lock:
            self._answers.append(ans)
            self._persist_locked()
        self._emit("copilot_answer", ans.model_dump())
        return ans
