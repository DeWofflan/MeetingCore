"""Startup Preflight Self-Check diagnostics for MeetingCore."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from engine.audio.hardware import HardwareProfile, HardwareProfiler

CheckStatus = Literal["ok", "warn", "error"]


class PreflightCheckItem(BaseModel):
    """Single diagnostic check result."""

    id: str
    label: str
    status: CheckStatus
    summary: str
    detail: str | None = None
    remediation: str | None = None


class PreflightReport(BaseModel):
    """Aggregate startup self-check report."""

    status: CheckStatus
    timestamp_utc: str
    checks: list[PreflightCheckItem]
    hardware: HardwareProfile
    recommendations: list[str] = Field(default_factory=list)


class PreflightChecker:
    """Runs deterministic startup diagnostics for runtime, FFmpeg, storage, and GPU."""

    SUPPORTED_PYTHON_MINORS = {(3, 11), (3, 12)}

    def __init__(
        self,
        workspace_dir: Path | None = None,
        hardware_profiler: HardwareProfiler | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.workspace_dir = workspace_dir or (project_root / "workspace_data")
        self.hardware_profiler = hardware_profiler or HardwareProfiler()

    def check_python(self) -> PreflightCheckItem:
        """Verify Python runtime is 3.11 or 3.12."""
        major, minor, micro = sys.version_info[:3]
        version_str = f"{major}.{minor}.{micro}"
        if (major, minor) in self.SUPPORTED_PYTHON_MINORS:
            return PreflightCheckItem(
                id="python",
                label="Python Çalışma Zamanı",
                status="ok",
                summary=f"Python {version_str}",
                detail=sys.executable,
            )

        return PreflightCheckItem(
            id="python",
            label="Python Çalışma Zamanı",
            status="warn",
            summary=f"Python {version_str} (Önerilen: 3.11 veya 3.12)",
            detail=sys.executable,
            remediation=(
                "Ses motoru (PyTorch/WhisperX) uyumluluğu için proje sanal ortamını "
                "Python 3.11 veya 3.12 ile oluşturun."
            ),
        )

    def check_ffmpeg(self) -> PreflightCheckItem:
        """Verify FFmpeg is reachable in PATH and executable."""
        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path:
            return PreflightCheckItem(
                id="ffmpeg",
                label="FFmpeg",
                status="error",
                summary="FFmpeg PATH içinde bulunamadı",
                remediation="FFmpeg kurun ve sistem PATH değişkenine ekleyin.",
            )

        try:
            proc = subprocess.run(
                [ffmpeg_path, "-version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return PreflightCheckItem(
                id="ffmpeg",
                label="FFmpeg",
                status="error",
                summary="FFmpeg çalıştırılamadı",
                detail=str(exc),
                remediation="FFmpeg kurulumunu ve çalıştırma izinlerini kontrol edin.",
            )

        first_line = (
            proc.stdout.strip().splitlines()[0]
            if proc.returncode == 0 and proc.stdout.strip()
            else ""
        )
        if proc.returncode != 0 or not first_line:
            return PreflightCheckItem(
                id="ffmpeg",
                label="FFmpeg",
                status="error",
                summary="FFmpeg sürüm yanıtı alınamadı",
                detail=ffmpeg_path,
                remediation="FFmpeg ikili dosyasını yeniden kurun.",
            )

        return PreflightCheckItem(
            id="ffmpeg",
            label="FFmpeg",
            status="ok",
            summary=first_line,
            detail=ffmpeg_path,
        )

    def check_workspace_permissions(self) -> PreflightCheckItem:
        """Verify workspace_data/ is readable and writable via a temporary probe file."""
        probe_file = self.workspace_dir / f".preflight_probe_{uuid.uuid4().hex}.tmp"
        try:
            self.workspace_dir.mkdir(parents=True, exist_ok=True)
            probe_file.write_text("meetingcore-preflight-ok", encoding="utf-8")
            content = probe_file.read_text(encoding="utf-8")
            probe_file.unlink()
            if content != "meetingcore-preflight-ok":
                raise OSError("Probe file verification mismatch.")
        except OSError as exc:
            if probe_file.exists():
                try:
                    probe_file.unlink()
                except OSError:
                    pass
            return PreflightCheckItem(
                id="workspace",
                label="Workspace Okuma/Yazma İzni",
                status="error",
                summary="workspace_data/ erişim testi başarısız",
                detail=f"{self.workspace_dir} ({exc})",
                remediation="workspace_data/ klasörü için yazma izinlerini kontrol edin.",
            )

        return PreflightCheckItem(
            id="workspace",
            label="Workspace Okuma/Yazma İzni",
            status="ok",
            summary="Okuma ve yazma doğrulandı",
            detail=str(self.workspace_dir),
        )

    def check_hardware(self, hardware: HardwareProfile) -> PreflightCheckItem:
        """Convert HardwareProfile into a preflight status check."""
        if hardware.tier_level == 0:
            return PreflightCheckItem(
                id="hardware",
                label="GPU / VRAM Profili",
                status="warn",
                summary=f"{hardware.tier_label} — Önerilen: faster-whisper ({hardware.recommended_whisper}, {hardware.compute_type})",
                detail=hardware.notes,
                remediation="Daha hızlı yerel ses işleme için NVIDIA CUDA destekli GPU veya BYOK Bulut STT kullanabilirsiniz.",
            )

        gpu_name = hardware.gpu.name or "NVIDIA GPU"
        total_vram = hardware.gpu.total_vram_mb or 0
        free_vram = hardware.gpu.free_vram_mb or 0
        mode_note = (
            "Ardışık Yükleme AKTİF" if hardware.sequential_loading else "Paralel / Yüksek Yığın"
        )
        return PreflightCheckItem(
            id="hardware",
            label="GPU / VRAM Profili",
            status="ok",
            summary=f"{gpu_name} ({total_vram} MB toplam, {free_vram} MB boş) — {hardware.tier_label}",
            detail=f"{mode_note} | Model: {hardware.recommended_whisper} ({hardware.compute_type})",
        )

    def check_ai_engine(self) -> PreflightCheckItem:
        """Verify local AI audio dependencies (PyTorch CUDA, faster-whisper, speechbrain)."""
        has_torch = importlib.util.find_spec("torch") is not None
        has_whisper = importlib.util.find_spec("faster_whisper") is not None
        has_speechbrain = importlib.util.find_spec("speechbrain") is not None

        missing: list[str] = []
        if not has_torch:
            missing.append("torch")
        if not has_whisper:
            missing.append("faster-whisper")
        if not has_speechbrain:
            missing.append("speechbrain")

        if missing:
            return PreflightCheckItem(
                id="ai_engine",
                label="AI Ses Motoru (VAD / STT / Voiceprint)",
                status="warn",
                summary=f"Eksik AI paketleri: {', '.join(missing)}",
                detail="Yerel ardışık ses işleme hattı için requirements-ai.txt kurulmalıdır.",
                remediation="AI bağımlılıklarını kurun: pip install -r engine/requirements-ai.txt",
            )

        cuda_available = False
        torch_version = "unknown"
        cuda_version: str | None = None
        cuda_device: str | None = None
        try:
            import torch  # noqa: PLC0415

            torch_version = str(getattr(torch, "__version__", "unknown"))
            cuda_version = getattr(torch.version, "cuda", None)
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                cuda_device = str(torch.cuda.get_device_name(0))
        except Exception as exc:  # noqa: BLE001
            return PreflightCheckItem(
                id="ai_engine",
                label="AI Ses Motoru (VAD / STT / Voiceprint)",
                status="warn",
                summary="PyTorch yüklenirken hata oluştu",
                detail=str(exc),
                remediation="PyTorch CUDA kurulumunu kontrol edin: pip install -r engine/requirements-ai.txt",
            )

        if cuda_available:
            return PreflightCheckItem(
                id="ai_engine",
                label="AI Ses Motoru (VAD / STT / Voiceprint)",
                status="ok",
                summary=f"CUDA Aktif — PyTorch {torch_version}, faster-whisper ve speechbrain hazır",
                detail=f"CUDA {cuda_version or '-'} | Cihaz: {cuda_device or 'NVIDIA GPU'}",
            )

        return PreflightCheckItem(
            id="ai_engine",
            label="AI Ses Motoru (VAD / STT / Voiceprint)",
            status="warn",
            summary=f"CPU Modu — PyTorch {torch_version}, faster-whisper ve speechbrain kurulu (CUDA kapalı)",
            detail="torch.cuda.is_available() == False; işlemler CPU üzerinde daha yavaş çalışacaktır.",
            remediation="NVIDIA GPU hızlandırması için CUDA destekli PyTorch wheel kurun (requirements-ai.txt).",
        )

    def run(self) -> PreflightReport:
        """Execute all startup self-checks and assemble the report."""
        hardware = self.hardware_profiler.profile()
        checks = [
            self.check_python(),
            self.check_ffmpeg(),
            self.check_workspace_permissions(),
            self.check_hardware(hardware),
            self.check_ai_engine(),
        ]

        statuses = {item.status for item in checks}
        if "error" in statuses:
            overall: CheckStatus = "error"
        elif "warn" in statuses:
            overall = "warn"
        else:
            overall = "ok"

        recommendations = [
            item.remediation for item in checks if item.remediation is not None
        ]

        return PreflightReport(
            status=overall,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            checks=checks,
            hardware=hardware,
            recommendations=recommendations,
        )
