"""Regression tests for MeetingCore v0.5.2 Hotfix.

Covers:
1. Resilient JSON parsing, chunked repair, partial turn preservation, and
   actionable Turkish error details in ByokRunner and POST /api/jobs/{id}/repair.
2. Adaptive room-mic clustering (room_acoustics_mode=True), orphan cluster
   consolidation (< 4.5s / <= 2 segments with similarity >= 0.32), and
   GET/POST /api/settings/stt persistence for room_acoustics_mode.
3. Updated FFmpeg acoustic preprocessing chain (afftdn + smooth dynaudnorm)
   and voiceprint preprocessing leaving the original raw WAV byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine.analysis.byok_runner import (
    ByokConfig,
    ByokConfigurationError,
    ByokExecutionError,
    ByokRunner,
)
from engine.api.main import create_app
from engine.audio.pipeline_local import (
    TranscriptDocument,
    TranscriptSegment,
    apply_repaired_turns,
    ensure_transcript_turns,
    save_transcript_atomic,
)
from engine.audio.stt_remote import (
    STT_PREPROCESS_AF,
    preprocess_audio_for_stt,
    preprocess_audio_for_voiceprint,
)
from engine.audio.voiceprint import cluster_and_match_segments


def _write_sine_wav(path: Path, duration_sec: float = 2.0, freq_hz: float = 260.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    n = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    samples = (0.18 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. Resilient JSON Parsing, Chunked Repair & Meaningful Turkish Errors
# ---------------------------------------------------------------------------


def test_byok_repair_resilient_json_partial_turns_and_chunking() -> None:
    """Markdown fences, prose wrappers, int turn_id, missing fields, partial turns, and chunking."""
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        # Simulate messy LLM output: prose before/after, fenced JSON, int turn_id,
        # missing 'reason', missing 'corrections', and omitted turns
        if call_count == 1:
            content = (
                "Elbette! İşte bağlamsal olarak onarılmış konuşma blokları:\n"
                "```json\n"
                "{\n"
                '  "repaired_turns": [\n'
                "    {\n"
                '      "turn_id": 1,\n'
                '      "repaired_text": "FastAPI servisi hazır.",\n'
                '      "corrections": [{"original": "fest api", "corrected": "FastAPI"}]\n'
                "    },\n"
                "    {\n"
                '      "turn_id": "turn_003",\n'
                '      "repaired_text": "Sprint planı onaylandı."\n'
                "    }\n"
                "  ]\n"
                "}\n"
                "```\n"
                "Not: turn_002 değişiklik gerektirmediği için atlandı."
            )
        else:
            # Second chunk returns a bare JSON array instead of an object wrapper
            content = (
                "Düzeltmeler aşağıdadır:\n"
                '[{"turn_id": "turn_004", "repaired_text": "Q3 bütçesi netleşti.", '
                '"corrections": [{"original": "kü üç", "corrected": "Q3", "reason": "terim"}]}]'
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport = httpx.MockTransport(_handler)
    client = httpx.Client(transport=transport)
    runner = ByokRunner(
        config=ByokConfig(provider="groq", model="llama-3.3-70b-versatile", api_key="test-key"),
        http_client=client,
    )

    turns = [
        {"turn_id": "turn_001", "speaker": "Deniz", "raw_text": "fest api servisi hazır."},
        {"turn_id": "turn_002", "speaker": "Zeynep", "raw_text": "Tamam, devam edelim."},
        {"turn_id": "turn_003", "speaker": "Deniz", "raw_text": "Siprint planı onaylandı."},
        {"turn_id": "turn_004", "speaker": "Zeynep", "raw_text": "kü üç bütçesi netleşti."},
    ]

    # Force 2 chunks (chunk_size=3)
    repaired = runner.repair_transcript(turns=turns, vocabulary_prompt="FastAPI, Sprint, Q3", chunk_size=3)
    assert call_count == 2
    assert len(repaired) == 4

    by_id = {item["turn_id"]: item for item in repaired}
    assert by_id["turn_001"]["repaired_text"] == "FastAPI servisi hazır."
    assert by_id["turn_001"]["corrections"] == [
        {"original": "fest api", "corrected": "FastAPI", "reason": ""}
    ]
    # Omitted turn_002 must be preserved intact
    assert by_id["turn_002"]["repaired_text"] == "Tamam, devam edelim."
    assert by_id["turn_002"]["corrections"] == []
    assert by_id["turn_003"]["repaired_text"] == "Sprint planı onaylandı."
    assert by_id["turn_004"]["repaired_text"] == "Q3 bütçesi netleşti."

    # Verify apply_repaired_turns also tolerates int turn_id directly
    doc = ensure_transcript_turns(
        TranscriptDocument(
            job_id="job_r1",
            segments=[
                TranscriptSegment(start=0.0, end=2.0, speaker="Deniz", text="fest api servisi hazır."),
            ],
        )
    )
    applied = apply_repaired_turns(doc, [{"turn_id": 1, "repaired_text": "FastAPI servisi hazır."}])
    assert applied.repaired is True
    assert applied.turns[0].text == "FastAPI servisi hazır."
    assert applied.turns[0].raw_text == "fest api servisi hazır."


def test_byok_repair_meaningful_turkish_errors_and_api_detail(tmp_path: Path) -> None:
    """Missing API key, unreachable Ollama, and non-JSON responses produce clear Turkish messages."""
    # 1) Missing key error
    runner_no_key = ByokRunner(config=ByokConfig(provider="groq", model="llama-3.3-70b-versatile", api_key=None))
    with pytest.raises(ByokConfigurationError) as exc_key:
        runner_no_key.repair_transcript(turns=[{"turn_id": "turn_001", "raw_text": "Merhaba"}])
    assert "API anahtarı tanımlı değil" in str(exc_key.value)

    # 2) Unreachable local Ollama error
    def _connect_error(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    runner_ollama = ByokRunner(
        config=ByokConfig(provider="ollama", model="llama3.1", base_url="http://127.0.0.1:11434"),
        http_client=httpx.Client(transport=httpx.MockTransport(_connect_error)),
    )
    with pytest.raises(ByokExecutionError) as exc_conn:
        runner_ollama.repair_transcript(turns=[{"turn_id": "turn_001", "raw_text": "Merhaba"}])
    assert "127.0.0.1:11434" in str(exc_conn.value)
    assert "ulaşılamadı" in str(exc_conn.value)

    # 3) Non-JSON LLM response error
    def _bad_json(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "Üzgünüm, bunu yapamam."}}]})

    runner_bad = ByokRunner(
        config=ByokConfig(provider="groq", model="llama-3.3-70b-versatile", api_key="k"),
        http_client=httpx.Client(transport=httpx.MockTransport(_bad_json)),
    )
    with pytest.raises(ByokExecutionError) as exc_json:
        runner_bad.repair_transcript(turns=[{"turn_id": "turn_001", "raw_text": "Merhaba"}])
    assert "geçerli JSON" in str(exc_json.value)

    # 4) FastAPI route returns 400 with clear Turkish detail (never raw 500) when key is missing
    app = create_app(workspace_dir=tmp_path / "ws", start_worker=False)
    store = app.state.job_store
    job = store.create_job(title="Onarım Testi", source_type="uploaded_file")
    t_path = tmp_path / "ws" / "jobs" / job.id / "transcript.json"
    save_transcript_atomic(
        t_path,
        ensure_transcript_turns(
            TranscriptDocument(
                job_id=job.id,
                segments=[TranscriptSegment(start=0.0, end=2.0, speaker="Konuşmacı 1", text="deneme")],
            )
        ),
    )
    client = TestClient(app)
    resp = client.post(
        f"/api/jobs/{job.id}/repair",
        json={"provider": "groq", "model": "llama-3.3-70b-versatile", "api_key": None},
    )
    assert resp.status_code == 400
    assert "API anahtarı tanımlı değil" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# 2. Adaptive Room-Mic Clustering, Orphan Consolidation & room_acoustics_mode
# ---------------------------------------------------------------------------


def test_room_acoustics_mode_and_orphan_cluster_consolidation(tmp_path: Path) -> None:
    """Distant/reverberant same speaker stays unified and <4.5s orphan clusters consolidate (>=0.32)."""
    # Speaker A speaks near the mic, then farther away in the room (cosine sim ~0.46, dist ~0.54).
    # In room_acoustics_mode=True (threshold 0.60), they cluster together immediately.
    vec_a_near = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_a_far = np.array([0.46, 0.8879, 0.0, 0.0], dtype=np.float32)  # cos sim with near = 0.46 (dist 0.54)
    # A short 3.0s orphan utterance from Speaker A with heavy room reverb (cos sim ~0.36 with A centroid)
    vec_a_orphan = np.array([0.38, 0.25, 0.89, 0.0], dtype=np.float32)

    res = cluster_and_match_segments(
        embeddings=[vec_a_near, vec_a_far, vec_a_orphan],
        starts=[0.0, 10.0, 25.0],
        ends=[5.0, 15.0, 28.0],  # seg 2 is 3.0s (< 4.5s orphan)
        channels=["room_mic", "room_mic", "room_mic"],
        enrolled_cache=[],
        match_threshold=0.45,
        room_acoustics_mode=True,
        energies=[0.25, 0.12, 0.06],
    )

    assert res.labels == ["Konuşmacı 1", "Konuşmacı 1", "Konuşmacı 1"]
    assert res.cluster_centroids.shape[0] == 1

    # Verify GET/POST /api/settings/stt persists room_acoustics_mode (default True)
    app = create_app(workspace_dir=tmp_path / "ws_stt", start_worker=False)
    client = TestClient(app)
    get_res = client.get("/api/settings/stt")
    assert get_res.status_code == 200
    assert get_res.json()["room_acoustics_mode"] is True

    post_payload = get_res.json()
    post_payload.pop("has_runtime_key", None)
    post_payload["room_acoustics_mode"] = False
    post_res = client.post("/api/settings/stt", json=post_payload)
    assert post_res.status_code == 200
    assert post_res.json()["room_acoustics_mode"] is False


# ---------------------------------------------------------------------------
# 3. FFmpeg Acoustic Chain (afftdn + Smooth dynaudnorm) Preserves Raw WAV
# ---------------------------------------------------------------------------


def test_ffmpeg_v052_acoustic_chain_preserves_original_wav(tmp_path: Path) -> None:
    """Verify new afftdn + smooth dynaudnorm filter chain runs cleanly and leaves raw WAV untouched."""
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg kurulu değil.")

    assert "afftdn=nf=-25:tn=1" in STT_PREPROCESS_AF
    assert "dynaudnorm=f=200:g=9:m=10:p=0.92:s=5" in STT_PREPROCESS_AF

    raw_wav = _write_sine_wav(tmp_path / "raw_room.wav", duration_sec=1.5, freq_hz=300.0)
    before_sha = hashlib.sha256(raw_wav.read_bytes()).hexdigest()

    stt_out = preprocess_audio_for_stt(raw_wav, tmp_path / "tmp_stt.wav")
    vp_out = preprocess_audio_for_voiceprint(raw_wav, tmp_path / "tmp_vp.wav")

    after_sha = hashlib.sha256(raw_wav.read_bytes()).hexdigest()
    assert before_sha == after_sha

    for out_path in (stt_out, vp_out):
        assert out_path.exists()
        assert out_path.stat().st_size > 44
        with wave.open(str(out_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
