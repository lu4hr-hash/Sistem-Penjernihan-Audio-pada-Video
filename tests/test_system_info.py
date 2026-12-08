"""Unit tests for device profiling (OS, RAM, CPU, Storage, GPU) and adaptive execution choices."""

from __future__ import annotations

from voice_clarifier.cli import main as cli_main
from voice_clarifier.system_info import (
    CPUInfo,
    GPUAdapter,
    GPUInfo,
    OSInfo,
    RAMInfo,
    StorageDrive,
    StorageInfo,
    _build_recommendations,
    get_system_profile,
    resolve_execution_choice,
)


def test_get_system_profile_detects_all_five_criteria() -> None:
    prof = get_system_profile()
    assert prof.os.system
    assert prof.os.name
    assert prof.os.architecture

    assert prof.ram.total_gb > 0
    assert 0 <= prof.ram.available_gb <= prof.ram.total_gb
    assert 0.0 <= prof.ram.usage_percent <= 100.0

    assert prof.cpu.model
    assert prof.cpu.logical_cores >= 1

    assert prof.storage.workspace_total_gb > 0
    assert len(prof.storage.drives) >= 1
    assert any(d.is_workspace for d in prof.storage.drives)

    assert "libx264" in prof.gpu.working_video_encoders
    assert prof.recommended_mode in {"eco", "balanced", "turbo"}
    assert len(prof.choices) == 3

    # CLI system command succeeds cleanly
    assert cli_main(["system"]) == 0


def test_adaptive_recommendations_for_low_mid_and_high_specs() -> None:
    os_win = OSInfo(system="Windows", name="Windows 11", release="11", version="10.0.22631", architecture="AMD64", hostname="PC")

    # 1. Low-spec laptop (4 GB RAM, 2 threads, low disk, no GPU) -> eco
    ram_low = RAMInfo(total_gb=4.0, available_gb=1.2, used_gb=2.8, usage_percent=70.0, tier="low")
    cpu_low = CPUInfo(model="Dual Core", logical_cores=2, physical_cores=2, max_freq_mhz=2100, architecture="AMD64", tier="low")
    st_low = StorageInfo(
        workspace_path="C:\\work", workspace_mount="C:\\",
        workspace_total_gb=120.0, workspace_used_gb=118.0, workspace_free_gb=2.0,
        workspace_usage_percent=98.3,
        drives=[StorageDrive("C:\\", 120.0, 118.0, 2.0, 98.3, True)],
        tier="low",
    )
    gpu_none = GPUInfo(False, [], "CPU", None, [], ["libx264"], None, "CPU Only")
    tier, mode, _, warns, choices = _build_recommendations(os_win, ram_low, cpu_low, st_low, gpu_none)
    assert tier == "eco"
    assert mode == "eco"
    assert len(warns) >= 2
    assert any(c.id == "eco" and c.recommended for c in choices)

    # 2. High-spec workstation (32 GB RAM, 16 threads, 150 GB free, NVIDIA NVENC) -> turbo
    ram_high = RAMInfo(total_gb=32.0, available_gb=22.0, used_gb=10.0, usage_percent=31.2, tier="high")
    cpu_high = CPUInfo(model="Ryzen 9", logical_cores=16, physical_cores=8, max_freq_mhz=4200, architecture="AMD64", tier="high")
    st_high = StorageInfo(
        workspace_path="D:\\work", workspace_mount="D:\\",
        workspace_total_gb=500.0, workspace_used_gb=200.0, workspace_free_gb=300.0,
        workspace_usage_percent=40.0,
        drives=[StorageDrive("D:\\", 500.0, 200.0, 300.0, 40.0, True)],
        tier="high",
    )
    gpu_nv = GPUInfo(
        True,
        [GPUAdapter("NVIDIA GeForce RTX 4070", "NVIDIA", 12288, True)],
        "NVIDIA GeForce RTX 4070",
        12288,
        ["cuda", "dxva2"],
        ["h264_nvenc", "libx264"],
        "h264_nvenc",
        "GPU Siap: h264_nvenc",
    )
    tier_h, mode_h, _, warns_h, choices_h = _build_recommendations(os_win, ram_high, cpu_high, st_high, gpu_nv)
    assert tier_h == "high_performance"
    assert mode_h == "turbo"
    assert warns_h == []
    turbo = [c for c in choices_h if c.id == "turbo"][0]
    assert turbo.recommended is True
    assert turbo.video_encoder == "h264_nvenc"
    assert turbo.parallel_workers == 4

    assert resolve_execution_choice("eco").id == "eco"
    assert resolve_execution_choice("balanced").id == "balanced"
