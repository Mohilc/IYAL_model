"""Hardware probing and automatic model-tier selection for zero-lag execution."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from enum import Enum

import psutil


class DeviceTier(str, Enum):
    """Hardware capability tiers for on-device SLM selection."""

    TINY = "tiny"  # <3 GB total RAM (low-end phone / Pi Zero / 2 GB board)
    MOBILE_PI = "mobile_pi"  # 3-6 GB RAM or low battery / Pi 4-5 / mid phone
    LAPTOP_8GB = "laptop_8gb"  # 6-12 GB RAM (standard ultrabook / 8 GB phone)
    WORKSTATION_16GB = "workstation_16gb"  # >=12 GB RAM (dev laptop / desktop)


@dataclass(frozen=True)
class DeviceProfile:
    """Detected hardware properties relevant to local LLM speed."""

    os_name: str
    machine: str
    total_ram_gb: float
    available_ram_gb: float
    physical_cores: int
    logical_cores: int
    on_battery: bool
    battery_percent: float | None
    has_apple_silicon: bool


@dataclass(frozen=True)
class ModelRecommendation:
    """Optimal model and runtime settings for a DeviceProfile."""

    tier: DeviceTier
    primary_model: str
    ollama_tag: str
    hf_repo: str
    quant: str
    router_model: str | None
    draft_model: str | None
    preferred_runtime: str
    n_ctx: int
    n_threads: int
    kv_cache: str
    flash_attn: bool
    use_neural_router: bool
    thinking_default: str
    estimated_ram_mb: int
    reason: str


def detect_device() -> DeviceProfile:
    """Probe CPU physical cores, RAM, OS, and battery status without lag."""
    mem = psutil.virtual_memory()
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 2
    logical = psutil.cpu_count(logical=True) or physical

    on_battery = False
    battery_pct: float | None = None
    try:
        bat = psutil.sensors_battery()
        if bat is not None:
            on_battery = not bool(bat.power_plugged)
            battery_pct = float(bat.percent)
    except Exception:
        pass

    os_name = platform.system()
    machine = platform.machine().lower()
    has_apple_silicon = os_name == "Darwin" and ("arm" in machine or "aarch64" in machine)

    return DeviceProfile(
        os_name=os_name,
        machine=machine,
        total_ram_gb=round(mem.total / (1024**3), 2),
        available_ram_gb=round(mem.available / (1024**3), 2),
        physical_cores=max(1, int(physical)),
        logical_cores=max(1, int(logical)),
        on_battery=on_battery,
        battery_percent=battery_pct,
        has_apple_silicon=has_apple_silicon,
    )


def recommend_model(profile: DeviceProfile | None = None) -> ModelRecommendation:
    """Select the fastest reliable SLM and llama.cpp/Ollama settings for the device."""
    prof = profile or detect_device()
    runtime = "mlx" if prof.has_apple_silicon else "llama.cpp / ollama"

    # Battery saver downgrade: step down when unplugged & battery < 20%
    low_battery = prof.on_battery and (prof.battery_percent is not None and prof.battery_percent < 20.0)

    if prof.total_ram_gb < 3.0 or prof.available_ram_gb < 1.3:
        return ModelRecommendation(
            tier=DeviceTier.TINY,
            primary_model="Qwen3.5-0.8B",
            ollama_tag="qwen3.5:0.8b",
            hf_repo="Qwen/Qwen3.5-0.8B-GGUF",
            quant="Q4_K_M",
            router_model=None,
            draft_model=None,
            preferred_runtime=runtime,
            n_ctx=2048,
            n_threads=prof.physical_cores,
            kv_cache="q8_0",
            flash_attn=True,
            use_neural_router=False,
            thinking_default="off",
            estimated_ram_mb=650,
            reason="Ultra-low RAM (<3 GB total or <1.3 GB free); rules router + sub-1B Q4 avoids swapping.",
        )

    if prof.total_ram_gb < 6.0 or prof.available_ram_gb < 2.2 or low_battery:
        return ModelRecommendation(
            tier=DeviceTier.MOBILE_PI,
            primary_model="MiniCPM5-1B",
            ollama_tag="minicpm5:1b",
            hf_repo="openbmb/MiniCPM5-1B-GGUF",
            quant="Q4_K_M",
            router_model=None,
            draft_model=None,
            preferred_runtime=runtime,
            n_ctx=4096,
            n_threads=prof.physical_cores,
            kv_cache="q8_0",
            flash_attn=True,
            use_neural_router=False,
            thinking_default="off",
            estimated_ram_mb=950,
            reason="Mobile / Pi / battery-saver profile: 1B native tool-calling model keeps TTFT fast.",
        )

    if prof.total_ram_gb < 12.0 or prof.available_ram_gb < 5.5:
        return ModelRecommendation(
            tier=DeviceTier.LAPTOP_8GB,
            primary_model="LFM2.5-2.6B",
            ollama_tag="lfm2.5:2.6b",
            hf_repo="LiquidAI/LFM2.5-2.6B-GGUF",
            quant="Q4_K_M",
            router_model=None,  # Avoid 2-model RAM swapping on 8 GB hosts
            draft_model=None,
            preferred_runtime=runtime,
            n_ctx=4096,
            n_threads=prof.physical_cores,
            kv_cache="q8_0",
            flash_attn=True,
            use_neural_router=False,
            thinking_default="auto",
            estimated_ram_mb=1850,
            reason=(
                f"{prof.total_ram_gb:.1f} GB RAM / {prof.physical_cores} physical cores: "
                "LFM2.5-2.6B hybrid architecture gives strong agent tool use without RAM swap."
            ),
        )

    big_model = "Qwen3.5-9B" if prof.total_ram_gb >= 20.0 and prof.available_ram_gb >= 9.0 else "Qwen3.5-4B"
    ollama_tag = "qwen3.5:9b" if big_model == "Qwen3.5-9B" else "qwen3.5:4b"
    hf_repo = f"Qwen/{big_model}-GGUF"
    est_mb = 5600 if big_model == "Qwen3.5-9B" else 2950

    return ModelRecommendation(
        tier=DeviceTier.WORKSTATION_16GB,
        primary_model=big_model,
        ollama_tag=ollama_tag,
        hf_repo=hf_repo,
        quant="Q4_K_M",
        router_model="Qwen3.5-0.8B",
        draft_model="Qwen3.5-0.8B",
        preferred_runtime=runtime,
        n_ctx=4096,
        n_threads=prof.physical_cores,
        kv_cache="q8_0",
        flash_attn=True,
        use_neural_router=True,
        thinking_default="auto",
        estimated_ram_mb=est_mb,
        reason="16 GB+ workstation: supports 4B-9B Q4_K_M + 0.8B router/draft speculative decoding.",
    )
