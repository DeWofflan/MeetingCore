"""Comprehensive tests for MeetingCore v0.6 (Paket 2).

Covers:
1. Deterministic Turkish identity extraction (direct self-intro vs strict 3rd-person guard).
2. Three-criterion acoustic barrier (clean duration, cluster consistency, profile conflict).
3. Candidate approval + enroll-from-job weighted reinforcement + batch rematch-all
   (dry_run & apply preserving raw_text/corrections) + per-speaker clean audio clip.
4. MCP submit_speaker_candidates (strictly candidates.json, never SpeakerProfileStore)
   and cross-meeting GET /api/speakers/{name}/history archive.
5. GET /api/recorder/audio-apps and clean fallback from Process Loopback to device loopback.
"""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine.analysis.identity_extractor import extract_deterministic_candidates
from engine.api.main import create_app
from engine.audio import recorder as recorder_mod
from engine.audio.pipeline_local import (
    TranscriptCorrection,
    TranscriptDocument,
    TranscriptSegment,
    ensure_transcript_turns,
    save_embeddings_npz,
    save_transcript_atomic,
)
from engine.audio.voiceprint import (
    SpeakerProfileStore,
    cosine_similarity,
    evaluate_candidate_acoustics,
    l2_normalize,
)
from engine.mcp.server import MeetingCoreMcpService


def _write_sine_wav(path: Path, duration_sec: float = 4.0, freq_hz: float = 280.0) -> Path:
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
# 1. Deterministic Turkish Identity Extraction & 3rd-Person Protection
# ---------------------------------------------------------------------------


def test_deterministic_identity_extraction_self_intro_vs_third_person() -> None:
    doc = ensure_transcript_turns(
        TranscriptDocument(
            job_id="job_id1",
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=4.0,
                    speaker="Konuşmacı 1",
                    text="Yasemin dün dosyayı attı, toplantıya birazdan katılacak.",
                ),
                TranscriptSegment(
                    start=5.0,
                    end=9.0,
                    speaker="Konuşmacı 2",
                    text="Merhaba, ben Yasemin. Tasarım taslağını şimdi paylaşıyorum.",
                ),
                TranscriptSegment(
                    start=10.0,
                    end=14.0,
                    speaker="Konuşmacı 3",
                    text="Ahmet'in raporu hazır ama bana dedi ki yarına kalsın.",
                ),
                TranscriptSegment(
                    start=15.0,
                    end=19.0,
                    speaker="Konuşmacı 4",
                    text="Selamlar benim adım Kerem, backend tarafındayım.",
                ),
            ],
        )
    )

    cands = extract_deterministic_candidates(doc)
    by_spk = {c.source_speaker: c for c in cands}

    assert "Konuşmacı 2" in by_spk
    assert by_spk["Konuşmacı 2"].suggested_name == "Yasemin"
    assert by_spk["Konuşmacı 2"].evidence_type == "self_intro"
    assert by_spk["Konuşmacı 2"].confidence_label == "high"

    assert "Konuşmacı 4" in by_spk
    assert by_spk["Konuşmacı 4"].suggested_name == "Kerem"

    # 3rd-person mentions MUST NOT produce candidates
    assert "Konuşmacı 1" not in by_spk
    assert "Konuşmacı 3" not in by_spk


# ---------------------------------------------------------------------------
# 2. Three-Criterion Acoustic Barrier
# ---------------------------------------------------------------------------


def test_acoustic_barrier_clean_short_inconsistent_and_conflict(tmp_path: Path) -> None:
    ws = tmp_path / "ws_barrier"
    spk_store = SpeakerProfileStore(voiceprints_dir=ws / "voiceprints")
    vec_existing = l2_normalize(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
    spk_store.enroll_speaker("MevcutKişi", vec_existing, sample_duration_sec=20.0)

    job_dir = ws / "jobs" / "job_b1"
    # Segments:
    # - Konuşmacı 1: 3 clean 6s segments (18s total) with tightly consistent vector -> acoustic_ready=True
    # - Konuşmacı 2: 2 short 3s segments (6s total) with scattered orthogonal vectors -> acoustic_ready=False
    # - Konuşmacı 3: 3 clean 6s segments matching MevcutKişi (>=0.65) -> conflict_with_profile="MevcutKişi"
    segs = [
        TranscriptSegment(start=0.0, end=6.0, speaker="Konuşmacı 1", text="a"),
        TranscriptSegment(start=7.0, end=13.0, speaker="Konuşmacı 1", text="b"),
        TranscriptSegment(start=14.0, end=20.0, speaker="Konuşmacı 1", text="c"),
        TranscriptSegment(start=21.0, end=24.0, speaker="Konuşmacı 2", text="d"),
        TranscriptSegment(start=25.0, end=28.0, speaker="Konuşmacı 2", text="e"),
        TranscriptSegment(start=30.0, end=36.0, speaker="Konuşmacı 3", text="f"),
        TranscriptSegment(start=37.0, end=43.0, speaker="Konuşmacı 3", text="g"),
        TranscriptSegment(start=44.0, end=50.0, speaker="Konuşmacı 3", text="h"),
    ]

    v1 = l2_normalize(np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32))
    v1b = l2_normalize(np.array([0.98, 0.08, 0.0, 0.0], dtype=np.float32))
    v2a = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    v2b = l2_normalize(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    v3 = l2_normalize(np.array([0.0, 0.05, 0.99, 0.0], dtype=np.float32))

    save_embeddings_npz(
        job_dir / "embeddings.npz",
        segment_starts=[s.start for s in segs],
        segment_ends=[s.end for s in segs],
        segment_cluster_ids=[0, 0, 0, 1, 1, 2, 2, 2],
        segment_embeddings=[v1, v1b, v1, v2a, v2b, v3, v3, v3],
        cluster_ids=np.array([0, 1, 2], dtype=np.int32),
        cluster_centroids=np.vstack([v1, l2_normalize(v2a + v2b), v3]),
        cluster_first_starts=np.array([0.0, 21.0, 30.0], dtype=np.float32),
    )

    res_ready = evaluate_candidate_acoustics(
        job_dir=job_dir,
        segments=segs,
        source_speaker="Konuşmacı 1",
        suggested_name="Yasemin",
        speaker_store=spk_store,
    )
    assert res_ready.acoustic_clean_seconds == 18.0
    assert res_ready.acoustic_consistency >= 0.95
    assert res_ready.conflict_with_profile is None
    assert res_ready.acoustic_ready is True

    res_weak = evaluate_candidate_acoustics(
        job_dir=job_dir,
        segments=segs,
        source_speaker="Konuşmacı 2",
        suggested_name="Can",
        speaker_store=spk_store,
    )
    assert res_weak.acoustic_clean_seconds == 6.0
    assert res_weak.acoustic_ready is False

    res_conflict = evaluate_candidate_acoustics(
        job_dir=job_dir,
        segments=segs,
        source_speaker="Konuşmacı 3",
        suggested_name="Bambaşkaİsim",
        speaker_store=spk_store,
    )
    assert res_conflict.conflict_with_profile == "MevcutKişi"
    assert res_conflict.acoustic_ready is False


# ---------------------------------------------------------------------------
# 3. End-to-End: Detect -> Approve -> Reinforce -> Batch Rematch -> Clip Audio
# ---------------------------------------------------------------------------


def test_candidate_approval_reinforcement_batch_rematch_and_speaker_clip(tmp_path: Path) -> None:
    ws = tmp_path / "ws_e2e"
    app = create_app(workspace_dir=ws, start_worker=False)
    store = app.state.job_store
    client = TestClient(app)

    vec_yasemin_1 = l2_normalize(np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32))
    vec_yasemin_2 = l2_normalize(np.array([0.88, 0.47, 0.0, 0.0], dtype=np.float32))
    vec_other = l2_normalize(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))

    # Past job (job_past) where Yasemin is still labeled "Konuşmacı 2" with a contextual repair
    wav_past = _write_sine_wav(ws / "recordings" / "job_past" / "audio.wav", duration_sec=6.0)
    job_past = store.create_job(
        job_id="job_past",
        title="Geçmiş Sprint Toplantısı",
        source_type="uploaded_file",
        merged_path=str(wav_past),
        duration_sec=6.0,
    )
    past_doc = ensure_transcript_turns(
        TranscriptDocument(
            job_id=job_past.id,
            repaired=True,
            segments=[
                TranscriptSegment(start=0.0, end=2.5, speaker="Konuşmacı 1", text="Başlayalım."),
                TranscriptSegment(start=3.0, end=5.5, speaker="Konuşmacı 2", text="FastAPI servisi hazır."),
            ],
        )
    )
    # Attach repair metadata that MUST survive batch rematch untouched
    patched_turns = list(past_doc.turns)
    patched_turns[1] = patched_turns[1].model_copy(
        update={
            "raw_text": "fest api servisi hazır.",
            "text": "FastAPI servisi hazır.",
            "corrections": [
                TranscriptCorrection(original="fest api", corrected="FastAPI", reason="terim")
            ],
        }
    )
    past_doc = past_doc.model_copy(update={"turns": patched_turns})
    save_transcript_atomic(ws / "jobs" / job_past.id / "transcript.json", past_doc)
    save_embeddings_npz(
        ws / "jobs" / job_past.id / "embeddings.npz",
        segment_starts=[0.0, 3.0],
        segment_ends=[2.5, 5.5],
        segment_cluster_ids=[0, 1],
        segment_embeddings=[vec_other, vec_yasemin_1],
        cluster_ids=np.array([0, 1], dtype=np.int32),
        cluster_centroids=np.vstack([vec_other, vec_yasemin_1]),
        cluster_first_starts=np.array([0.0, 3.0], dtype=np.float32),
    )

    # New job (job_now) where Konuşmacı 2 introduces herself as Yasemin
    wav_now = _write_sine_wav(ws / "recordings" / "job_now" / "audio.wav", duration_sec=20.0)
    job_now = store.create_job(
        job_id="job_now",
        title="Güncel Tasarım Toplantısı",
        source_type="uploaded_file",
        merged_path=str(wav_now),
        duration_sec=20.0,
    )
    now_doc = ensure_transcript_turns(
        TranscriptDocument(
            job_id=job_now.id,
            segments=[
                TranscriptSegment(start=0.0, end=9.0, speaker="Konuşmacı 2", text="Merhaba ben Yasemin."),
                TranscriptSegment(start=10.0, end=19.0, speaker="Konuşmacı 2", text="Tasarımı bitirdim."),
            ],
        )
    )
    save_transcript_atomic(ws / "jobs" / job_now.id / "transcript.json", now_doc)
    save_embeddings_npz(
        ws / "jobs" / job_now.id / "embeddings.npz",
        segment_starts=[0.0, 10.0],
        segment_ends=[9.0, 19.0],
        segment_cluster_ids=[0, 0],
        segment_embeddings=[vec_yasemin_1, vec_yasemin_1],
        cluster_ids=np.array([0], dtype=np.int32),
        cluster_centroids=np.vstack([vec_yasemin_1]),
        cluster_first_starts=np.array([0.0], dtype=np.float32),
    )

    # 1) Detect identities
    det_res = client.post(f"/api/jobs/{job_now.id}/detect-identities", json={"use_llm": False})
    assert det_res.status_code == 200
    cands = det_res.json()
    assert len(cands) == 1
    assert cands[0]["suggested_name"] == "Yasemin"
    assert cands[0]["acoustic_ready"] is True
    cand_id = cands[0]["candidate_id"]

    # 2) Approve candidate -> enrolls Yasemin, renames job_now, previews 1 matching past job
    app_res = client.post(
        f"/api/jobs/{job_now.id}/candidates/{cand_id}/approve",
        json={"rename_only": False},
    )
    assert app_res.status_code == 200
    app_data = app_res.json()
    assert app_data["candidate"]["status"] == "approved"
    assert app_data["transcript"]["turns"][0]["speaker"] == "Yasemin"
    assert app_data["matching_past_jobs_count"] == 1
    assert app_data["matching_past_jobs"][0]["job_id"] == job_past.id

    # 3) Reinforce Yasemin's profile from another meeting vector via /api/speakers/enroll-from-job
    save_embeddings_npz(
        ws / "jobs" / job_now.id / "embeddings.npz",
        segment_starts=[0.0, 10.0],
        segment_ends=[9.0, 19.0],
        segment_cluster_ids=[0, 0],
        segment_embeddings=[vec_yasemin_2, vec_yasemin_2],
        cluster_ids=np.array([0], dtype=np.int32),
        cluster_centroids=np.vstack([vec_yasemin_2]),
        cluster_first_starts=np.array([0.0], dtype=np.float32),
    )
    reinf_res = client.post(
        "/api/speakers/enroll-from-job",
        json={
            "job_id": job_now.id,
            "source_speaker": "Yasemin",
            "target_name": "Yasemin",
            "mode": "create_or_reinforce",
        },
    )
    assert reinf_res.status_code == 200
    assert reinf_res.json()["profile"]["sample_count"] == 2
    enrolled_vec = app.state.speaker_store.load_embeddings()[0][1]
    assert cosine_similarity(enrolled_vec, l2_normalize((vec_yasemin_1 + vec_yasemin_2) / 2.0)) > 0.99

    # 4) Batch rematch-all dry_run=True then dry_run=False
    dry_res = client.post("/api/speakers/Yasemin/rematch-all", json={"dry_run": True})
    assert dry_res.status_code == 200
    assert dry_res.json()["matched_jobs_count"] == 1
    assert dry_res.json()["updated_jobs_count"] == 0

    apply_res = client.post("/api/speakers/Yasemin/rematch-all", json={"dry_run": False})
    assert apply_res.status_code == 200
    assert apply_res.json()["updated_jobs_count"] == 1

    # Verify past job transcript updated speaker to Yasemin while strictly preserving raw_text & corrections
    updated_past = TranscriptDocument.model_validate(
        json.loads((ws / "jobs" / job_past.id / "transcript.json").read_text(encoding="utf-8"))
    )
    assert updated_past.turns[1].speaker == "Yasemin"
    assert updated_past.turns[1].raw_text == "fest api servisi hazır."
    assert updated_past.turns[1].text == "FastAPI servisi hazır."
    assert len(updated_past.turns[1].corrections) == 1

    # 5) Clean per-speaker audio clip endpoint (if FFmpeg is installed)
    if shutil.which("ffmpeg"):
        clip_res = client.get(f"/api/jobs/{job_now.id}/speakers/Yasemin/audio")
        assert clip_res.status_code == 200
        assert clip_res.headers["content-type"].startswith("audio/wav")
        assert len(clip_res.content) > 44


# ---------------------------------------------------------------------------
# 4. MCP submit_speaker_candidates & Cross-Meeting Speaker History Archive
# ---------------------------------------------------------------------------


def test_mcp_submit_speaker_candidates_and_speaker_history(tmp_path: Path) -> None:
    ws = tmp_path / "ws_mcp"
    app = create_app(workspace_dir=ws, start_worker=False)
    store = app.state.job_store
    client = TestClient(app)

    job = store.create_job(job_id="job_m1", title="Mimari Oturum", source_type="uploaded_file", duration_sec=12.0)
    doc = ensure_transcript_turns(
        TranscriptDocument(
            job_id=job.id,
            duration_sec=12.0,
            segments=[
                TranscriptSegment(start=0.0, end=5.0, speaker="Konuşmacı 2", text="Öneri sunuyorum."),
                TranscriptSegment(start=6.0, end=11.0, speaker="Deniz", text="Harika, onaylıyorum."),
            ],
        )
    )
    save_transcript_atomic(ws / "jobs" / job.id / "transcript.json", doc)

    # Submit candidate via MCP tool -> writes ONLY to candidates.json, NEVER SpeakerProfileStore
    mcp_svc = MeetingCoreMcpService(workspace_dir=ws)
    res = mcp_svc.submit_speaker_candidates(
        job_id=job.id,
        candidates=[
            {
                "source_speaker": "Konuşmacı 2",
                "suggested_name": "Yasemin",
                "confidence_label": "medium",
                "evidence_type": "address_response",
                "evidence_timestamp": "[00:00]",
                "evidence_quote": "Yasemin sen ne diyorsun?",
            }
        ],
    )
    assert res["candidates_count"] == 1
    assert (ws / "jobs" / job.id / "candidates.json").is_file()
    assert app.state.speaker_store.list_profiles() == []

    # Verify GET /api/speakers/Deniz/history returns Deniz's meeting archive
    hist_res = client.get("/api/speakers/Deniz/history")
    assert hist_res.status_code == 200
    hist = hist_res.json()
    assert hist["total_meetings"] == 1
    assert hist["total_turns"] == 1
    assert hist["meetings"][0]["job_id"] == job.id
    assert hist["meetings"][0]["highlights"][0]["text"] == "Harika, onaylıyorum."


# ---------------------------------------------------------------------------
# 5. GET /api/recorder/audio-apps & Process Loopback Clean Fallback
# ---------------------------------------------------------------------------


def test_audio_apps_endpoint_and_process_loopback_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws_rec"
    app = create_app(workspace_dir=ws, start_worker=False)
    client = TestClient(app)

    apps_res = client.get("/api/recorder/audio-apps")
    assert apps_res.status_code == 200
    body = apps_res.json()
    assert "process_loopback_supported" in body
    assert isinstance(body["apps"], list)

    # Simulate unsupported OS for Process Loopback -> DualTrackRecorder falls back cleanly to device_loopback
    class _FakeStream:
        def start_stream(self) -> None:
            pass

        def is_active(self) -> bool:
            return False

        def stop_stream(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakePyAudio:
        paInt16 = 8

        def get_device_info_by_index(self, idx: int) -> dict[str, Any]:
            return {"index": idx, "name": f"Dev {idx}", "maxInputChannels": 2, "defaultSampleRate": 48000}

        def get_sample_size(self, _fmt: int) -> int:
            return 2

        def open(self, **_kwargs: Any) -> _FakeStream:
            return _FakeStream()

        def terminate(self) -> None:
            pass

    class _FakePyAudioMod:
        paInt16 = 8
        paContinue = 0
        paComplete = 1

        @staticmethod
        def PyAudio() -> _FakePyAudio:
            return _FakePyAudio()

    monkeypatch.setattr(recorder_mod, "pyaudio", _FakePyAudioMod)
    monkeypatch.setattr(recorder_mod, "is_process_loopback_supported", lambda: False)

    rec = app.state.recorder
    _job, status = rec.start(
        title="Fallback Testi",
        mic_device_index=0,
        loopback_device_index=1,
        target_process_id=99999,
        target_process_name="Discord",
    )
    try:
        assert status.state == "recording"
        assert status.capture_mode == "device_loopback"
        assert status.target_process_id is None
    finally:
        rec.shutdown()
