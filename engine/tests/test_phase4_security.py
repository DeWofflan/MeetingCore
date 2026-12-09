"""Phase 4 tests: LocalhostOnlyMiddleware LAN security hardening."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from engine.api.main import create_app


def test_lan_client_blocked_on_desktop_endpoints_and_allowed_on_remote(
    tmp_path: Path,
) -> None:
    """Verify LAN clients receive 403 on desktop routes and 200 on /remote + PIN routes."""
    workspace = tmp_path / "workspace_data"
    app = create_app(workspace_dir=workspace, start_worker=False)

    with (
        TestClient(app, client=("127.0.0.1", 50000)) as local_client,
        TestClient(app, client=("192.168.1.42", 50001)) as lan_client,
    ):
        # Localhost has full access to desktop endpoints
        assert local_client.get("/health").status_code == 200
        assert local_client.get("/api/vault/config").status_code == 200
        assert local_client.get("/api/jobs").status_code == 200

        # Obtain active 6-digit PIN from localhost-only info endpoint
        info_res = local_client.get("/api/remote/info")
        assert info_res.status_code == 200
        pin = info_res.json()["remote_pin"]

        # LAN client MUST be rejected with 403 on all desktop/admin endpoints
        for blocked_path in (
            "/api/vault/config",
            "/api/jobs",
            "/api/preflight",
            "/api/speakers",
            "/api/recorder/status",
            "/health",
            "/api/remote/info",
        ):
            res = lan_client.get(blocked_path)
            assert res.status_code == 403, f"Expected 403 for LAN GET {blocked_path}, got {res.status_code}"

        assert lan_client.post("/api/remote/rotate-pin").status_code == 403

        # LAN client is allowed on /remote PWA assets
        remote_page = lan_client.get("/remote")
        assert remote_page.status_code == 200
        assert "text/html" in remote_page.headers.get("content-type", "")
        assert lan_client.get("/remote/manifest.json").status_code == 200

        # LAN client requires PIN on /api/remote/*
        assert lan_client.get("/api/remote/status").status_code == 401
        ok_status = lan_client.get("/api/remote/status", headers={"X-Remote-Pin": pin})
        assert ok_status.status_code == 200
        assert ok_status.json()["type"] == "status"

        # LAN WebSocket requires valid PIN
        with pytest.raises(WebSocketDisconnect):
            with lan_client.websocket_connect("/ws/status") as ws:
                ws.receive_json()

        with lan_client.websocket_connect(f"/ws/status?pin={pin}") as ws:
            snapshot = ws.receive_json()
            assert snapshot["type"] == "status"
            assert "recorder" in snapshot


def test_ipv4_mapped_localhost_and_tauri_cors_preflight(tmp_path: Path) -> None:
    """Verify ::ffff:127.0.0.1 and Tauri v2 desktop CORS preflight succeed."""
    workspace = tmp_path / "workspace_data"
    app = create_app(workspace_dir=workspace, start_worker=False)

    with TestClient(app, client=("::ffff:127.0.0.1", 50002)) as mapped_client:
        res = mapped_client.get(
            "/health",
            headers={"Origin": "http://tauri.localhost"},
        )
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") == "http://tauri.localhost"

        opt_res = mapped_client.options(
            "/api/preflight",
            headers={
                "Origin": "https://tauri.localhost",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert opt_res.status_code == 200
        assert opt_res.headers.get("access-control-allow-origin") == "https://tauri.localhost"
