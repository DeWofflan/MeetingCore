"""Hardware and VRAM profiler for dynamic audio pipeline configuration."""

from __future__ import annotations

import shutil
import subprocess
from typing import Literal

import psutil
from pydantic import BaseModel, Field

TierId = Literal["gpu_none", "gpu_mid_sequential", "gpu_high"]


class GpuInfo(BaseModel):
    """Detected NVIDIA GPU hardware telemetry."""

    detected: bool = False
    name: str | None = None
    total_vram_mb: int | None = None
    free_vram_mb: int | None = None
    driver_version: str | None = None


class HardwareProfile(BaseModel):
    """Resolved execution tier and audio model recommendations."""

    tier_level: int = Field(..., ge=0, le=2)
    tier_id: TierId
    tier_label: str
    sequential_loading: bool
    recommended_whisper: str
    whisper_alternatives: list[str] = Field(default_factory=list)
    compute_type: str
    execution_mode: str
    system_ram_total_mb: int
    system_ram_available_mb: int
    gpu: GpuInfo
    notes: str


class HardwareProfiler:
    """Inspects host GPU/VRAM and RAM to select the safe MeetingCore execution tier."""

    TIER_1_MIN_VRAM_MB = 3500
    TIER_2_MIN_VRAM_MB = 6501

    def detect_gpu(self) -> GpuInfo:
        """Query nvidia-smi for GPU model, VRAM, and driver version with safe fallback."""
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            return GpuInfo(detected=False)

        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return GpuInfo(detected=False)

        if proc.returncode != 0 or not proc.stdout.strip():
            return GpuInfo(detected=False)

        first_line = proc.stdout.strip().splitlines()[0]
        parts = [part.strip() for part in first_line.split(",")]
        if len(parts) < 4:
            return GpuInfo(detected=False)

        try:
            total_vram_mb = int(float(parts[1]))
            free_vram_mb = int(float(parts[2]))
        except ValueError:
            return GpuInfo(detected=False)

        return GpuInfo(
            detected=True,
            name=parts[0],
            total_vram_mb=total_vram_mb,
            free_vram_mb=free_vram_mb,
            driver_version=parts[3],
        )

    @classmethod
    def classify_gpu(
        cls,
        gpu: GpuInfo,
        system_ram_total_mb: int,
        system_ram_available_mb: int,
    ) -> HardwareProfile:
        """Build a HardwareProfile from GPU telemetry and host RAM."""
        vram = gpu.total_vram_mb if gpu.detected and gpu.total_vram_mb is not None else 0

        if not gpu.detected or vram < cls.TIER_1_MIN_VRAM_MB:
            return HardwareProfile(
                tier_level=0,
                tier_id="gpu_none",
                tier_label="Seviye 0 — CPU / Bulut",
                sequential_loading=True,
                recommended_whisper="small",
                whisper_alternatives=["tiny", "base"],
                compute_type="int8",
                execution_mode="cpu_int8",
                system_ram_total_mb=system_ram_total_mb,
                system_ram_available_mb=system_ram_available_mb,
                gpu=gpu,
                notes=(
                    "Yeterli CUDA VRAM tespit edilmedi. CPU üzerinde faster-whisper "
                    "(small, int8) veya BYOK Bulut STT API önerilir."
                ),
            )

        if vram < cls.TIER_2_MIN_VRAM_MB:
            return HardwareProfile(
                tier_level=1,
                tier_id="gpu_mid_sequential",
                tier_label="Seviye 1 — 4-6 GB VRAM (Ardışık Yükleme)",
                sequential_loading=True,
                recommended_whisper="large-v3-turbo",
                whisper_alternatives=["medium"],
                compute_type="int8",
                execution_mode="gpu_sequential",
                system_ram_total_mb=system_ram_total_mb,
                system_ram_available_mb=system_ram_available_mb,
                gpu=gpu,
                notes=(
                    "Ardışık yükleme zorunlu: Silero VAD (CPU) -> faster-whisper (GPU int8, "
                    "bellek temizliği) -> ECAPA-TDNN (GPU, bellek temizliği)."
                ),
            )

        return HardwareProfile(
            tier_level=2,
            tier_id="gpu_high",
            tier_label="Seviye 2 — 8 GB+ VRAM (Yüksek Kapasite)",
            sequential_loading=False,
            recommended_whisper="large-v3",
            whisper_alternatives=["large-v3-turbo"],
            compute_type="float16",
            execution_mode="gpu_high_batch",
            system_ram_total_mb=system_ram_total_mb,
            system_ram_available_mb=system_ram_available_mb,
            gpu=gpu,
            notes=(
                "Yüksek VRAM tespit edildi. faster-whisper (large-v3, float16) "
                "ve yüksek yığın boyutu kullanılabilir."
            ),
        )

    def profile(self) -> HardwareProfile:
        """Inspect current machine hardware and return its active HardwareProfile."""
        mem = psutil.virtual_memory()
        total_ram_mb = int(mem.total // (1024 * 1024))
        available_ram_mb = int(mem.available // (1024 * 1024))
        gpu = self.detect_gpu()
        return self.classify_gpu(
            gpu=gpu,
            system_ram_total_mb=total_ram_mb,
            system_ram_available_mb=available_ram_mb,
        )
