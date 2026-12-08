"""Unit and API tests for HardwareProfiler and PreflightChecker."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from engine.api.main import create_app
from engine.api.preflight import PreflightChecker
from engine.audio.hardware import GpuInfo, HardwareProfiler


def test_hardware_tier_0_no_gpu() -> None:
    profile = HardwareProfiler.classify_gpu(
        gpu=GpuInfo(detected=False),
        system_ram_total_mb=16384,
        system_ram_available_mb=8192,
    )
    assert profile.tier_level == 0
    assert profile.tier_id == "gpu_none"
    assert profile.sequential_loading is True
    assert profile.execution_mode == "cpu_int8"
    assert profile.recommended_whisper == "small"
    assert profile.compute_type == "int8"


def test_hardware_tier_0_low_vram() -> None:
    profile = HardwareProfiler.classify_gpu(
        gpu=GpuInfo(
            detected=True,
            name="Test Low VRAM GPU",
            total_vram_mb=2048,
            free_vram_mb=1800,
            driver_version="560.00",
        ),
        system_ram_total_mb=16384,
        system_ram_available_mb=8192,
    )
    assert profile.tier_level == 0
    assert profile.tier_id == "gpu_none"


def test_hardware_tier_1_mid_vram_sequential() -> None:
    profile = HardwareProfiler.classify_gpu(
        gpu=GpuInfo(
            detected=True,
            name="NVIDIA GeForce RTX 3050 Laptop GPU",
            total_vram_mb=4096,
            free_vram_mb=3600,
            driver_version="610.88",
        ),
        system_ram_total_mb=16384,
        system_ram_available_mb=9000,
    )
    assert profile.tier_level == 1
    assert profile.tier_id == "gpu_mid_sequential"
    assert profile.sequential_loading is True
    assert profile.recommended_whisper in {"medium", "large-v3-turbo"}
    assert profile.compute_type == "int8"


def test_hardware_tier_2_high_vram() -> None:
    profile = HardwareProfiler.classify_gpu(
        gpu=GpuInfo(
            detected=True,
            name="NVIDIA GeForce RTX 4070",
            total_vram_mb=12288,
            free_vram_mb=11000,
            driver_version="610.88",
        ),
        system_ram_total_mb=32768,
        system_ram_available_mb=20000,
    )
    assert profile.tier_level == 2
    assert profile.tier_id == "gpu_high"
    assert profile.sequential_loading is False
    assert profile.recommended_whisper == "large-v3"
    assert profile.compute_type == "float16"


def test_preflight_workspace_permission_check(tmp_path: Path) -> None:
    checker = PreflightChecker(workspace_dir=tmp_path / "workspace_data")
    result = checker.check_workspace_permissions()
    assert result.status == "ok"
    assert result.id == "workspace"
    assert list((tmp_path / "workspace_data").iterdir()) == []


def test_health_endpoint() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "meetingcore-engine"
    assert isinstance(payload["pid"], int)


def test_preflight_endpoint() -> None:
    client = TestClient(create_app())
    response = client.get("/api/preflight")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"ok", "warn", "error"}
    check_ids = {item["id"] for item in payload["checks"]}
    assert check_ids == {"python", "ffmpeg", "workspace", "hardware", "ai_engine"}
    assert payload["hardware"]["tier_level"] in {0, 1, 2}
    assert payload["hardware"]["tier_id"] in {
        "gpu_none",
        "gpu_mid_sequential",
        "gpu_high",
    }
