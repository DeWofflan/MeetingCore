"""Comprehensive tests for MeetingCore v0.7 (Paket 3 — Live Co-Pilot Assistant).

Covers:
1. Two-layer rolling memory compaction + read-only 03_Approved vault context lookup.
2. Proactive Pulse noise gate ({"skip": true} emits nothing; real insight persists
   atomically to copilot_notes.json).
3. Instant Q&A (ask + quick_action="answer_last_question") and GET /api/jobs/{id}/copilot-notes.
4. Non-blocking LiveAudioTap (bounded queue drops oldest without blocking; silent
   buffers never trigger STT calls).
5. LAN security isolation: non-localhost clients receive 403 Forbidden on
   /api/copilot/state, /api/copilot/ask, and WebSocket close on /ws/copilot.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine.adapters.config import VaultConfigStore
from engine.adapters.obsidian_git import ObsidianGitAdapter
from engine.analysis.byok_runner import ByokConfig, ByokRunner
from engine.analysis.live_copilot import LiveCopilotEngine, load_copilot_notes
from engine.api.main import create_app
from engine.audio.live_stream import LiveAudioTap, LiveTranscriptLine
from engine.audio.stt_remote import RuntimeSecretsStore, SttConfigStore


# ---------------------------------------------------------------------------
# 1. Rolling Memory Compaction & Read-Only 03_Approved Vault Context
# ---------------------------------------------------------------------------


def test_rolling_memory_compaction_and_approved_context(tmp_path: Path) -> None:
    ws = tmp_path / "ws_mem"
    vault = tmp_path / "vault"
    ObsidianGitAdapter(vault, auto_init_zones=True)
    (vault / "03_Approved" / "adr-auth.md").write_text(
        "---\nstatus: approved\n---\nOAuth2 yerine mTLS kullanılmasına karar verildi.\n",
        encoding="utf-8",
    )
    VaultConfigStore(ws).save(vault_path=str(vault), auto_git_commit=False)

    engine = LiveCopilotEngine(workspace_dir=ws, max_short_lines=8, short_window_sec=300.0)
    engine.on_session_start("job_mem_1")

    for i in range(12):
        engine.add_live_line(
            LiveTranscriptLine(
                id=f"l_{i}",
                timestamp_sec=float(i * 10),
                timestamp_str=f"[00:{i * 10:02d}]",
                channel_label="Sen" if i % 2 == 0 else "Karşı Taraf",
                text=f"Konuşma satırı {i}: OAuth2 ve mTLS geçişini tartışıyoruz.",
            )
        )

    state = engine.get_state()
    assert len(state["live_lines"]) <= 8
    assert state["rolling_summary"] != ""
    assert "Konuşma satırı 0" in state["rolling_summary"]

    context_block, _ts = engine._build_context_block()
    assert "mTLS" in context_block
    assert "03_Approved" in context_block


# ---------------------------------------------------------------------------
# 2. Proactive Pulse Noise Gate (skip=True vs Real Insight -> copilot_notes.json)
# ---------------------------------------------------------------------------


def test_proactive_pulse_noise_gate_and_persistence(tmp_path: Path) -> None:
    ws = tmp_path / "ws_pulse"
    responses = [
        '{"skip": true}',
        (
            '{"skip": false, "category": "contradiction", '
            '"title": "Takvim Çelişkisi", '
            '"body": "Geçen hafta Cuma hedefi konuşulmuştu, şimdi Pazartesi deniyor.", '
            '"suggested_question": "Teslim tarihi Cuma mı Pazartesi mi?"}'
        ),
    ]
    idx = [0]

    def _handler(_req: httpx.Request) -> httpx.Response:
        content = responses[idx[0]]
        idx[0] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    engine = LiveCopilotEngine(
        workspace_dir=ws,
        runner_factory=lambda cfg: ByokRunner(config=cfg, http_client=mock_client),
    )
    engine.on_session_start("job_pulse_1")
    engine.add_live_line(
        LiveTranscriptLine(
            id="l1",
            timestamp_sec=12.0,
            timestamp_str="[00:12]",
            channel_label="Karşı Taraf",
            text="Bunu Pazartesi teslim edelim.",
        )
    )
    engine.add_live_line(
        LiveTranscriptLine(
            id="l2",
            timestamp_sec=20.0,
            timestamp_str="[00:20]",
            channel_label="Sen",
            text="Tamam bakalım.",
        )
    )

    cfg = ByokConfig(provider="groq", model="llama-3.3-70b-versatile", api_key="k")
    # 1st pulse returns skip=True -> must emit NO insight card
    skipped = engine.run_proactive_pulse(byok_cfg=cfg, force=True)
    assert skipped is None
    assert len(engine.get_state()["insights"]) == 0

    # 2nd pulse returns real contradiction -> persisted to copilot_notes.json
    insight = engine.run_proactive_pulse(byok_cfg=cfg, force=True)
    assert insight is not None
    assert insight.category == "contradiction"
    assert insight.title == "Takvim Çelişkisi"

    saved = load_copilot_notes(ws / "recordings", "job_pulse_1")
    assert len(saved.insights) == 1
    assert saved.insights[0].title == "Takvim Çelişkisi"


# ---------------------------------------------------------------------------
# 3. Instant Q&A (ask + quick_action) & GET /api/jobs/{job_id}/copilot-notes
# ---------------------------------------------------------------------------


def test_copilot_ask_quick_action_and_notes_endpoint(tmp_path: Path) -> None:
    ws = tmp_path / "ws_qa"
    app = create_app(workspace_dir=ws, start_worker=False)
    store = app.state.job_store
    job = store.create_job(job_id="job_qa_1", title="Canlı Planlama", source_type="live_dual_track")

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"answer": "- Bütçe onayı için Finans onayı gerekli.\\n- Hedef tarih Perşembe."}'
                        }
                    }
                ]
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
    app.state.copilot_engine._runner_factory = lambda cfg: ByokRunner(
        config=cfg, http_client=mock_client
    )
    app.state.copilot_engine.on_session_start(job.id)
    app.state.copilot_engine.add_live_line(
        LiveTranscriptLine(
            id="l1",
            timestamp_sec=35.0,
            timestamp_str="[00:35]",
            channel_label="Karşı Taraf",
            text="Bütçe onayı ne zaman çıkar?",
        )
    )

    client = TestClient(app)
    resp = client.post(
        "/api/copilot/ask",
        json={
            "quick_action": "answer_last_question",
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "api_key": "k",
        },
    )
    assert resp.status_code == 200
    ans = resp.json()
    assert ans["quick_action"] == "answer_last_question"
    assert "Finans onayı" in ans["answer"]

    notes_res = client.get(f"/api/jobs/{job.id}/copilot-notes")
    assert notes_res.status_code == 200
    notes = notes_res.json()
    assert notes["job_id"] == job.id
    assert len(notes["answers"]) == 1


# ---------------------------------------------------------------------------
# 4. Non-Blocking LiveAudioTap (Overflow Drop + Silence Quota Guard)
# ---------------------------------------------------------------------------


def test_live_audio_tap_non_blocking_overflow_and_silence_guard(tmp_path: Path) -> None:
    ws = tmp_path / "ws_tap"
    stt_store = SttConfigStore(ws)
    secrets = RuntimeSecretsStore()
    received: list[LiveTranscriptLine] = []

    tap = LiveAudioTap(
        stt_config_store=stt_store,
        secrets_store=secrets,
        on_live_line=received.append,
        transcribe_wav_fn=lambda _wav, _ch: "Merhaba ben Yasemin",
        max_queue_size=4,
        min_chunk_sec=0.2,
        max_chunk_sec=0.4,
        silence_split_sec=0.1,
    )
    tap.set_enabled(True)

    # 1) Push 12 packets into a 4-slot queue WITHOUT starting consumer -> must NEVER block
    silent_pcm = b"\x00" * 3200  # 0.1s at 16 kHz mono
    t0 = time.monotonic()
    for i in range(12):
        tap.push_pcm(
            channel_label="Sen",
            pcm_bytes=silent_pcm,
            sample_rate=16000,
            channels=1,
            timestamp_sec=float(i),
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.2
    assert tap.dropped_packets >= 8

    # 2) Start consumer on purely silent buffer -> STT must NEVER be called (quota guard)
    tap.start()
    time.sleep(0.35)
    assert tap.stt_calls == 0

    # 3) Push audible speech tone -> STT IS called and intro hint is detected
    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    tone_pcm = (0.25 * np.sin(2.0 * np.pi * 320.0 * t) * 32767.0).astype(np.int16).tobytes()
    tap.push_pcm(
        channel_label="Karşı Taraf",
        pcm_bytes=tone_pcm,
        sample_rate=16000,
        channels=1,
        timestamp_sec=5.0,
    )
    time.sleep(0.45)
    tap.stop()

    assert tap.stt_calls >= 1
    assert len(received) >= 1
    assert received[0].channel_label == "Karşı Taraf"
    assert received[0].detected_intro_name == "Yasemin"


# ---------------------------------------------------------------------------
# 5. LAN Security Isolation (403 Forbidden on /api/copilot/* and /ws/copilot)
# ---------------------------------------------------------------------------


def test_copilot_endpoints_blocked_from_lan_ip(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_sec", start_worker=False)
    lan_client = TestClient(app, client=("192.168.1.77", 54321))

    res_state = lan_client.get("/api/copilot/state")
    assert res_state.status_code == 403

    res_ask = lan_client.post(
        "/api/copilot/ask",
        json={"question": "test", "provider": "groq", "model": "llama-3.3-70b-versatile"},
    )
    assert res_ask.status_code == 403

    with pytest.raises(Exception):
        with lan_client.websocket_connect("/ws/copilot"):
            pass
