"""Phase 3 tests: PIN-protected LAN remote API, live bookmarks, WebSocket status, and PWA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from engine.api.main import create_app
from engine.audio.recorder import RecorderStatus
from engine.mcp.server import MeetingCoreMcpService
from engine.queue.models import JobStatus


@pytest.fixture()
def phase3_client(tmp_path: Path) -> tuple[TestClient, Path]:
    workspace = tmp_path / "workspace_data"
    app = create_app(workspace_dir=workspace, start_worker=False)
    with TestClient(app) as client:
        yield client, workspace


def test_remote_pin_auth_and_rotation(phase3_client: tuple[TestClient, Path]) -> None:
    """Verify 401 without valid PIN, 200 with valid PIN, and invalidation after rotate-pin."""
    client, _workspace = phase3_client

    info_res = client.get("/api/remote/info")
    assert info_res.status_code == 200
    info = info_res.json()
    pin = info["remote_pin"]
    assert len(pin) == 6 and pin.isdigit()
    assert info["remote_url"].endswith("/remote")

    # Missing PIN -> 401
    assert client.get("/api/remote/status").status_code == 401
    assert client.post("/api/remote/verify-pin").status_code == 401
    assert client.post("/api/remote/start", json={"title": "Test"}).status_code == 401
    assert client.post("/api/remote/bookmark", json={"label": "Karar"}).status_code == 401

    # Wrong PIN -> 401
    wrong_pin = "000000" if pin != "000000" else "999999"
    assert (
        client.get("/api/remote/status", headers={"X-Remote-Pin": wrong_pin}).status_code
        == 401
    )

    # Correct PIN -> 200
    ok_verify = client.post("/api/remote/verify-pin", headers={"X-Remote-Pin": pin})
    assert ok_verify.status_code == 200
    assert ok_verify.json() == {"valid": True}

    ok_status = client.get("/api/remote/status", headers={"X-Remote-Pin": pin})
    assert ok_status.status_code == 200
    assert ok_status.json()["type"] == "status"

    # Rotate PIN -> old PIN invalidated, new PIN accepted
    rot_res = client.post("/api/remote/rotate-pin")
    assert rot_res.status_code == 200
    new_pin = rot_res.json()["remote_pin"]
    assert len(new_pin) == 6 and new_pin.isdigit()
    assert new_pin != pin

    assert (
        client.get("/api/remote/status", headers={"X-Remote-Pin": pin}).status_code == 401
    )
    assert (
        client.get("/api/remote/status", headers={"X-Remote-Pin": new_pin}).status_code
        == 200
    )


def test_live_bookmarks_write_read_and_mcp(
    phase3_client: tuple[TestClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify writing/reading bookmarks.json from desktop + remote and MCP visibility."""
    client, workspace = phase3_client
    pin = client.get("/api/remote/info").json()["remote_pin"]

    # Idle recorder cannot add bookmark
    idle_res = client.post("/api/recorder/bookmark", json={"label": "Karar", "note": "x"})
    assert idle_res.status_code == 409

    # Create a job and simulate an active recording at 75.4 seconds
    store = client.app.state.job_store
    job = store.create_job(
        job_id="job_bm_test01",
        title="Sprint Planlama",
        source_type="live_dual_track",
        status=JobStatus.RECORDING,
        duration_sec=75.4,
    )

    fake_status = RecorderStatus(
        state="recording",
        job_id=job.id,
        title=job.title,
        elapsed_sec=75.4,
    )
    monkeypatch.setattr(client.app.state.recorder, "status", lambda: fake_status)

    # Desktop bookmark
    bm1_res = client.post(
        "/api/recorder/bookmark",
        json={"label": "Karar", "note": "Teslim tarihi Cuma olarak belirlendi"},
    )
    assert bm1_res.status_code == 201
    bm1 = bm1_res.json()
    assert bm1["timestamp_str"] == "[01:15]"
    assert bm1["source"] == "desktop"

    # Remote bookmark (PIN protected)
    bm2_res = client.post(
        "/api/remote/bookmark",
        headers={"X-Remote-Pin": pin},
        json={"label": "Soru", "note": "Test ortamı hazır mı?"},
    )
    assert bm2_res.status_code == 201
    bm2 = bm2_res.json()
    assert bm2["source"] == "remote"

    # Verify bookmarks.json on disk
    bm_file = workspace / "recordings" / job.id / "bookmarks.json"
    assert bm_file.is_file()
    raw_disk = json.loads(bm_file.read_text(encoding="utf-8"))
    assert len(raw_disk) == 2

    # Verify read endpoints
    active_list = client.get("/api/recorder/bookmarks").json()
    job_list = client.get(f"/api/jobs/{job.id}/bookmarks").json()
    assert len(active_list) == 2
    assert len(job_list) == 2

    # Verify MCP get_job_transcript exposes the saved bookmarks
    transcript_dir = workspace / "jobs" / job.id
    transcript_dir.mkdir(parents=True, exist_ok=True)
    (transcript_dir / "transcript.json").write_text(
        json.dumps(
            {
                "job_id": job.id,
                "language": "tr",
                "duration_sec": 80.0,
                "segments": [
                    {"start": 74.0, "end": 78.0, "speaker": "Ali", "text": "Cuma günü çıkıyoruz."}
                ],
            }
        ),
        encoding="utf-8",
    )
    mcp_service = MeetingCoreMcpService(workspace_dir=workspace)
    mcp_transcript = mcp_service.get_job_transcript(job.id)
    assert len(mcp_transcript["bookmarks"]) == 2
    assert mcp_transcript["bookmarks"][0]["label"] == "Karar"


def test_websocket_live_status_and_pin_guard(phase3_client: tuple[TestClient, Path]) -> None:
    """Verify /ws/status rejects invalid PINs and streams status JSON for valid PINs."""
    client, _workspace = phase3_client
    pin = client.get("/api/remote/info").json()["remote_pin"]
    wrong_pin = "000000" if pin != "000000" else "999999"

    # Invalid PIN is rejected with 4401
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/ws/status?pin={wrong_pin}") as ws:
            ws.receive_json()
    assert exc_info.value.code == 4401

    # Valid PIN connects and receives live status snapshot immediately
    with client.websocket_connect(f"/ws/status?pin={pin}") as ws:
        initial = ws.receive_json()
        assert initial["type"] == "status"
        assert "recorder" in initial
        assert "jobs" in initial
        assert "bookmarks" in initial

        ws.send_text("refresh")
        refreshed = ws.receive_json()
        assert refreshed["type"] == "status"
        assert refreshed["recorder"]["state"] == "idle"


def test_remote_pwa_static_serving(phase3_client: tuple[TestClient, Path]) -> None:
    """Verify /remote PWA HTML, manifest.json, CSS, JS, and SVG icon are served."""
    client, _workspace = phase3_client

    html_res = client.get("/remote")
    assert html_res.status_code == 200
    assert "text/html" in html_res.headers["content-type"]
    assert "MeetingCore" in html_res.text

    manifest_res = client.get("/remote/manifest.json")
    assert manifest_res.status_code == 200
    manifest = manifest_res.json()
    assert manifest["start_url"] == "/remote"
    assert manifest["display"] == "standalone"

    js_res = client.get("/remote/app.js")
    assert js_res.status_code == 200
    assert "X-Remote-Pin" in js_res.text

    css_res = client.get("/remote/styles.css")
    assert css_res.status_code == 200

    icon_res = client.get("/remote/icon.svg")
    assert icon_res.status_code == 200
