"""Cross-platform device profiler (OS, RAM, CPU, Storage, GPU) and adaptive execution recommendations."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import functools
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class OSInfo:
    system: str
    name: str
    release: str
    version: str
    architecture: str
    hostname: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RAMInfo:
    total_gb: float
    available_gb: float
    used_gb: float
    usage_percent: float
    tier: str  # low | medium | high

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CPUInfo:
    model: str
    logical_cores: int
    physical_cores: int | None
    max_freq_mhz: int | None
    architecture: str
    tier: str  # low | medium | high

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StorageDrive:
    mount: str
    total_gb: float
    used_gb: float
    free_gb: float
    usage_percent: float
    is_workspace: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StorageInfo:
    workspace_path: str
    workspace_mount: str
    workspace_total_gb: float
    workspace_used_gb: float
    workspace_free_gb: float
    workspace_usage_percent: float
    drives: list[StorageDrive]
    tier: str  # low | medium | high

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["drives"] = [dr.to_dict() for dr in self.drives]
        return d


@dataclass(slots=True)
class GPUAdapter:
    name: str
    vendor: str
    vram_mb: int | None = None
    is_discrete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GPUInfo:
    available: bool
    adapters: list[GPUAdapter]
    primary_name: str
    total_vram_mb: int | None
    ffmpeg_hwaccels: list[str]
    working_video_encoders: list[str]
    preferred_gpu_encoder: str | None
    backend_label: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["adapters"] = [a.to_dict() for a in self.adapters]
        return d


@dataclass(slots=True)
class DeviceExecutionChoice:
    id: str
    name: str
    tagline: str
    description: str
    recommended: bool
    parallel_workers: int
    sample_rate: int
    chunk_duration_sec: float
    video_encoder: str
    save_extra_wav: bool
    generate_previews: bool
    audio_bitrate: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SystemProfile:
    os: OSInfo
    ram: RAMInfo
    cpu: CPUInfo
    storage: StorageInfo
    gpu: GPUInfo
    device_tier: str  # eco | balanced | high_performance
    recommended_mode: str  # eco | balanced | turbo
    recommendation_summary: str
    warnings: list[str]
    choices: list[DeviceExecutionChoice]

    def to_dict(self) -> dict[str, Any]:
        return {
            "os": self.os.to_dict(),
            "ram": self.ram.to_dict(),
            "cpu": self.cpu.to_dict(),
            "storage": self.storage.to_dict(),
            "gpu": self.gpu.to_dict(),
            "device_tier": self.device_tier,
            "recommended_mode": self.recommended_mode,
            "recommendation_summary": self.recommendation_summary,
            "warnings": list(self.warnings),
            "choices": [c.to_dict() for c in self.choices],
        }


def _detect_os() -> OSInfo:
    sys_name = platform.system() or "Unknown"
    rel = platform.release() or ""
    ver = platform.version() or ""
    arch = platform.machine() or platform.processor() or "Unknown"
    host = platform.node() or "localhost"

    pretty = f"{sys_name} {rel}".strip()
    if sys_name == "Windows":
        # Windows 11 reports release '10' on older builds or '11' with build >= 22000
        try:
            build = int(ver.split(".")[-1]) if ver else 0
        except ValueError:
            build = 0
        win_ver = "11" if (rel == "11" or build >= 22000) else rel
        pretty = f"Windows {win_ver}".strip()
    elif sys_name == "Darwin":
        mac_ver = platform.mac_ver()[0]
        pretty = f"macOS {mac_ver}".strip()
    elif sys_name == "Linux":
        os_rel = Path("/etc/os-release")
        if os_rel.exists():
            for line in os_rel.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("PRETTY_NAME="):
                    pretty = line.split("=", 1)[1].strip().strip('"')
                    break

    return OSInfo(
        system=sys_name,
        name=pretty,
        release=rel,
        version=ver,
        architecture=arch,
        hostname=host,
    )


def _detect_ram() -> RAMInfo:
    total_bytes = 0
    avail_bytes = 0

    if platform.system() == "Windows":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            total_bytes = int(mem.ullTotalPhys)
            avail_bytes = int(mem.ullAvailPhys)
    elif Path("/proc/meminfo").exists():
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                val_parts = parts[1].strip().split()
                if val_parts and val_parts[0].isdigit():
                    info[parts[0].strip()] = int(val_parts[0]) * 1024
        total_bytes = info.get("MemTotal", 0)
        avail_bytes = info.get("MemAvailable", info.get("MemFree", 0))
    elif platform.system() == "Darwin":
        try:
            tot = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
            total_bytes = int(tot.strip())
            avail_bytes = total_bytes // 2
        except Exception:  # noqa: BLE001
            pass

    if total_bytes <= 0:
        total_bytes = 8 * (1024 ** 3)
        avail_bytes = 4 * (1024 ** 3)

    gb = 1024 ** 3
    total_gb = round(total_bytes / gb, 2)
    avail_gb = round(avail_bytes / gb, 2)
    used_gb = round(max(0.0, total_gb - avail_gb), 2)
    pct = round((used_gb / total_gb) * 100.0, 1) if total_gb > 0 else 0.0

    if total_gb <= 6.5 or avail_gb < 2.0:
        tier = "low"
    elif total_gb < 14.0:
        tier = "medium"
    else:
        tier = "high"

    return RAMInfo(
        total_gb=total_gb,
        available_gb=avail_gb,
        used_gb=used_gb,
        usage_percent=pct,
        tier=tier,
    )


@functools.lru_cache(maxsize=1)
def _detect_cpu_cached() -> tuple[str, int, int | None, int | None, str]:
    logical = os.cpu_count() or 2
    physical: int | None = None
    model = platform.processor() or "Unknown CPU"
    freq_mhz: int | None = None
    arch = platform.machine() or "Unknown"

    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                model = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
                freq_mhz = int(winreg.QueryValueEx(key, "~MHz")[0])
        except OSError:
            pass

        try:
            class _SLPI(ctypes.Structure):
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("Reserved", ctypes.c_ulonglong * 2),
                ]

            sz = wt.DWORD(0)
            ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(sz))
            if sz.value > 0:
                count = sz.value // ctypes.sizeof(_SLPI)
                buf = (_SLPI * count)()
                if ctypes.windll.kernel32.GetLogicalProcessorInformation(ctypes.byref(buf), ctypes.byref(sz)):
                    phys = sum(1 for item in buf if item.Relationship == 0)
                    if phys > 0:
                        physical = phys
        except Exception:  # noqa: BLE001
            pass
    elif Path("/proc/cpuinfo").exists():
        cores_seen: set[tuple[str, str]] = set()
        phys_id = "0"
        core_id = "0"
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
            elif line.startswith("cpu MHz") and freq_mhz is None:
                try:
                    freq_mhz = int(float(line.split(":", 1)[1].strip()))
                except ValueError:
                    pass
            elif line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
                cores_seen.add((phys_id, core_id))
        if cores_seen:
            physical = len(cores_seen)

    return model, logical, physical, freq_mhz, arch


def _detect_cpu() -> CPUInfo:
    model, logical, physical, freq_mhz, arch = _detect_cpu_cached()
    if logical <= 4:
        tier = "low"
    elif logical <= 8:
        tier = "medium"
    else:
        tier = "high"

    return CPUInfo(
        model=model,
        logical_cores=logical,
        physical_cores=physical,
        max_freq_mhz=freq_mhz,
        architecture=arch,
        tier=tier,
    )


def _detect_storage(workspace_path: str | Path | None = None) -> StorageInfo:
    ws = Path(workspace_path or Path.cwd()).resolve()
    ws_usage = shutil.disk_usage(ws)
    gb = 1024 ** 3

    ws_mount = os.path.splitdrive(str(ws))[0] + "\\" if platform.system() == "Windows" else "/"
    ws_total = round(ws_usage.total / gb, 2)
    ws_used = round(ws_usage.used / gb, 2)
    ws_free = round(ws_usage.free / gb, 2)
    ws_pct = round((ws_usage.used / ws_usage.total) * 100.0, 1) if ws_usage.total > 0 else 0.0

    drives: list[StorageDrive] = []
    if platform.system() == "Windows":
        try:
            buf = ctypes.create_unicode_buffer(512)
            n = ctypes.windll.kernel32.GetLogicalDriveStringsW(511, buf)
            raw_drives = [d for d in buf[:n].split("\x00") if d]
            for drv in raw_drives:
                dtype = ctypes.windll.kernel32.GetDriveTypeW(drv)
                # 2=Removable, 3=Fixed, 4=Remote
                if dtype not in (2, 3, 4):
                    continue
                try:
                    u = shutil.disk_usage(drv)
                    drives.append(
                        StorageDrive(
                            mount=drv,
                            total_gb=round(u.total / gb, 2),
                            used_gb=round(u.used / gb, 2),
                            free_gb=round(u.free / gb, 2),
                            usage_percent=round((u.used / u.total) * 100.0, 1) if u.total > 0 else 0.0,
                            is_workspace=drv.upper() == ws_mount.upper(),
                        )
                    )
                except OSError:
                    continue
        except Exception:  # noqa: BLE001
            pass

    if not drives:
        drives.append(
            StorageDrive(
                mount=ws_mount,
                total_gb=ws_total,
                used_gb=ws_used,
                free_gb=ws_free,
                usage_percent=ws_pct,
                is_workspace=True,
            )
        )

    if ws_free < 5.0:
        tier = "low"
    elif ws_free < 25.0:
        tier = "medium"
    else:
        tier = "high"

    return StorageInfo(
        workspace_path=str(ws),
        workspace_mount=ws_mount,
        workspace_total_gb=ws_total,
        workspace_used_gb=ws_used,
        workspace_free_gb=ws_free,
        workspace_usage_percent=ws_pct,
        drives=drives,
        tier=tier,
    )


def _infer_vendor(name: str) -> tuple[str, bool]:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low or "quadro" in low:
        return "NVIDIA", True
    if "amd" in low or "radeon" in low:
        is_disc = any(tag in low for tag in ("rx ", "xt", "pro ", "vega", "radeon(tm) rx"))
        return "AMD", is_disc
    if "intel" in low:
        return "Intel", "arc" in low
    if "apple" in low or "m1" in low or "m2" in low or "m3" in low or "m4" in low:
        return "Apple", False
    return "Other", False


def _probe_working_ffmpeg_encoders(ffmpeg_exe: str | None) -> tuple[list[str], list[str]]:
    if not ffmpeg_exe:
        return [], ["libx264"]

    hwaccels: list[str] = []
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        for line in res.stdout.splitlines():
            clean = line.strip()
            if clean and not clean.lower().startswith("hardware acceleration"):
                hwaccels.append(clean)
    except Exception:  # noqa: BLE001
        pass

    sys_name = platform.system()
    candidates = ["h264_nvenc", "h264_amf", "h264_qsv"]
    if sys_name == "Darwin":
        candidates.append("h264_videotoolbox")
    elif sys_name == "Linux":
        candidates.append("h264_vaapi")

    working: list[str] = []
    for enc in candidates:
        try:
            probe = subprocess.run(
                [
                    ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=0.1:size=320x240:rate=15",
                    "-c:v",
                    enc,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            if probe.returncode == 0:
                working.append(enc)
        except Exception:  # noqa: BLE001
            continue

    working.append("libx264")
    return hwaccels, working


@functools.lru_cache(maxsize=1)
def _detect_gpu_cached() -> GPUInfo:
    adapters: list[GPUAdapter] = []

    # 1. Check NVIDIA GPU via nvidia-smi if present
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if out.returncode == 0:
                for line in out.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if parts and parts[0]:
                        vram = int(float(parts[1])) if len(parts) > 1 and parts[1].isdigit() else None
                        adapters.append(
                            GPUAdapter(name=parts[0], vendor="NVIDIA", vram_mb=vram, is_discrete=True)
                        )
        except Exception:  # noqa: BLE001
            pass

    # 2. Windows Display Registry probe (catches AMD, Intel, NVIDIA even without nvidia-smi)
    if platform.system() == "Windows" and not adapters:
        try:
            import winreg

            class_guid = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_guid) as gk:
                idx = 0
                while True:
                    try:
                        sub = winreg.EnumKey(gk, idx)
                        idx += 1
                    except OSError:
                        break
                    if not sub.isdigit():
                        continue
                    try:
                        with winreg.OpenKey(gk, sub) as sk:
                            desc = str(winreg.QueryValueEx(sk, "DriverDesc")[0]).strip()
                            if not desc or "microsoft basic" in desc.lower():
                                continue
                            vram_mb: int | None = None
                            for vkey in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                                try:
                                    val, _ = winreg.QueryValueEx(sk, vkey)
                                    raw_bytes = int.from_bytes(val, "little") if isinstance(val, bytes) else int(val)
                                    if raw_bytes > 0:
                                        vram_mb = int(round(raw_bytes / (1024 ** 2)))
                                    break
                                except OSError:
                                    pass
                            vendor, is_disc = _infer_vendor(desc)
                            adapters.append(
                                GPUAdapter(name=desc, vendor=vendor, vram_mb=vram_mb, is_discrete=is_disc)
                            )
                    except OSError:
                        continue
        except OSError:
            pass

    # 3. Probe actual working FFmpeg hardware encoders
    ffmpeg_exe = shutil.which("ffmpeg")
    hwaccels, working_encoders = _probe_working_ffmpeg_encoders(ffmpeg_exe)
    gpu_encoders = [e for e in working_encoders if e != "libx264"]
    preferred_enc = gpu_encoders[0] if gpu_encoders else None

    available = len(adapters) > 0 or preferred_enc is not None
    if adapters:
        # Prefer discrete adapter as primary display name if multiple adapters exist
        primary = max(adapters, key=lambda a: (a.is_discrete, a.vram_mb or 0))
        primary_name = primary.name
        total_vram = primary.vram_mb
    elif preferred_enc:
        primary_name = f"Hardware GPU ({preferred_enc})"
        total_vram = None
    else:
        primary_name = "Tidak Terdeteksi (Mode CPU)"
        total_vram = None

    if preferred_enc:
        vram_note = f" ({total_vram} MB VRAM)" if total_vram else ""
        backend_label = f"GPU Siap: {preferred_enc}{vram_note}"
    elif available:
        backend_label = f"GPU Terdeteksi ({primary_name}) • DSP via CPU"
    else:
        backend_label = "CPU Only Mode"

    return GPUInfo(
        available=available,
        adapters=adapters,
        primary_name=primary_name,
        total_vram_mb=total_vram,
        ffmpeg_hwaccels=hwaccels,
        working_video_encoders=working_encoders,
        preferred_gpu_encoder=preferred_enc,
        backend_label=backend_label,
    )


def _build_recommendations(
    os_info: OSInfo,
    ram: RAMInfo,
    cpu: CPUInfo,
    storage: StorageInfo,
    gpu: GPUInfo,
) -> tuple[str, str, str, list[str], list[DeviceExecutionChoice]]:
    warnings: list[str] = []
    if ram.available_gb < 2.0:
        warnings.append(
            f"Sisa RAM saat ini rendah ({ram.available_gb:.1f} GB). Disarankan Mode Hemat RAM (Eco) atau chunking 60s."
        )
    if storage.workspace_free_gb < 3.0:
        warnings.append(
            f"Ruang penyimpanan bebas tersisa {storage.workspace_free_gb:.1f} GB di {storage.workspace_mount}. Nonaktifkan salinan WAV ekstra bila perlu."
        )

    # Determine overall device tier and recommended execution mode
    if ram.tier == "low" or cpu.tier == "low" or storage.tier == "low":
        device_tier = "eco"
        recommended_mode = "eco"
        summary = (
            f"Perangkat ({ram.total_gb:.1f} GB RAM, {cpu.logical_cores} thread, {storage.workspace_free_gb:.1f} GB bebas) "
            "paling cocok dengan Mode Hemat (Eco) agar pemrosesan tetap stabil, ringan, dan hemat memori."
        )
    elif ram.tier == "high" and cpu.tier == "high" and storage.tier == "high" and ram.available_gb >= 4.0:
        device_tier = "high_performance"
        recommended_mode = "turbo"
        gpu_note = f" dengan akselerasi {gpu.preferred_gpu_encoder}" if gpu.preferred_gpu_encoder else ""
        summary = (
            f"Perangkat berperforma tinggi ({cpu.logical_cores} thread, {ram.total_gb:.1f} GB RAM, "
            f"{storage.workspace_free_gb:.1f} GB bebas{gpu_note}). Mode Performa Maksimal siap memproses antrean paralel cepat."
        )
    else:
        device_tier = "balanced"
        recommended_mode = "balanced"
        gpu_note = f" & GPU {gpu.preferred_gpu_encoder}" if gpu.preferred_gpu_encoder else ""
        summary = (
            f"Perangkat optimal untuk Mode Seimbang ({cpu.logical_cores} thread, {ram.available_gb:.1f}/{ram.total_gb:.1f} GB RAM tersedia"
            f"{gpu_note}) — kualitas studio penuh 48 kHz dengan beban sistem terjaga."
        )

    max_turbo_workers = max(2, min(4, (cpu.physical_cores or cpu.logical_cores // 2 or 2)))
    if ram.available_gb < 4.0:
        max_turbo_workers = min(2, max_turbo_workers)

    gpu_or_cpu_enc = gpu.preferred_gpu_encoder or "libx264"

    choices = [
        DeviceExecutionChoice(
            id="eco",
            name="Hemat RAM & Penyimpanan (Eco)",
            tagline="1 worker • 44.1 kHz • Chunk 60s • Tanpa salinan WAV",
            description=(
                "Menjaga penggunaan RAM dan ruang disk tetap minimal. Cocok untuk laptop RAM 4-8 GB, "
                "ruang disk terbatas, atau video berdurasi sangat panjang."
            ),
            recommended=(recommended_mode == "eco"),
            parallel_workers=1,
            sample_rate=44100,
            chunk_duration_sec=60.0,
            video_encoder="libx264",
            save_extra_wav=False,
            generate_previews=True,
            audio_bitrate="160k",
        ),
        DeviceExecutionChoice(
            id="balanced",
            name="Seimbang (Standar Studio)",
            tagline=f"2 worker • 48 kHz • {gpu_or_cpu_enc} preview • WAV 24-bit",
            description=(
                "Keseimbangan terbaik antara kualitas audio studio 48 kHz 32-bit float, "
                "kecepatan pemrosesan, dan efisiensi memori perangkat."
            ),
            recommended=(recommended_mode == "balanced"),
            parallel_workers=min(2, max(1, cpu.logical_cores // 4)),
            sample_rate=48000,
            chunk_duration_sec=180.0 if ram.available_gb < 3.5 else 0.0,
            video_encoder=gpu_or_cpu_enc,
            save_extra_wav=True,
            generate_previews=True,
            audio_bitrate="192k",
        ),
        DeviceExecutionChoice(
            id="turbo",
            name="Performa Maksimal (Turbo Batch)",
            tagline=f"{max_turbo_workers} worker paralel • 48 kHz • {gpu_or_cpu_enc} • 256k",
            description=(
                "Memanfaatkan kapasitas CPU multi-core dan encoder GPU yang tersedia untuk "
                "pemrosesan batch lebih cepat serta bitrate audio output maksimal."
            ),
            recommended=(recommended_mode == "turbo"),
            parallel_workers=max_turbo_workers,
            sample_rate=48000,
            chunk_duration_sec=0.0,
            video_encoder=gpu_or_cpu_enc,
            save_extra_wav=True,
            generate_previews=True,
            audio_bitrate="256k",
        ),
    ]

    return device_tier, recommended_mode, summary, warnings, choices


def get_system_profile(workspace_path: str | Path | None = None) -> SystemProfile:
    """Detect user's OS, RAM, CPU, Storage, and GPU, plus tailored execution options."""
    os_info = _detect_os()
    ram_info = _detect_ram()
    cpu_info = _detect_cpu()
    storage_info = _detect_storage(workspace_path)
    gpu_info = _detect_gpu_cached()

    tier, rec_mode, summary, warnings, choices = _build_recommendations(
        os_info, ram_info, cpu_info, storage_info, gpu_info
    )
    return SystemProfile(
        os=os_info,
        ram=ram_info,
        cpu=cpu_info,
        storage=storage_info,
        gpu=gpu_info,
        device_tier=tier,
        recommended_mode=rec_mode,
        recommendation_summary=summary,
        warnings=warnings,
        choices=choices,
    )


def resolve_execution_choice(
    mode: str = "auto",
    profile: SystemProfile | None = None,
) -> DeviceExecutionChoice:
    """Resolve 'auto', 'eco', 'balanced', or 'turbo' into a concrete DeviceExecutionChoice."""
    prof = profile or get_system_profile()
    norm = (mode or "auto").strip().lower()
    target_id = prof.recommended_mode if norm == "auto" else norm
    for c in prof.choices:
        if c.id == target_id:
            return c
    return prof.choices[1]  # balanced fallback
