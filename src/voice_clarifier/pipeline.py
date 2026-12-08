"""End-to-end video and audio enhancement orchestration pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import soundfile as sf

from .config import AudioMetrics, EnhancementConfig, EnhancementResult, MediaInfo
from .dsp import analyze_audio_metrics, process_dsp_chain
from .ffmpeg_utils import (
    SUPPORTED_EXTENSIONS,
    apply_ffmpeg_studio_chain,
    extract_audio_to_wav,
    generate_browser_previews,
    probe_media,
    remux_media_with_enhanced_audio,
)
from .presets import build_config
from .system_info import resolve_execution_choice

ProgressCallback = Callable[[str, float], None]


def default_output_path(
    input_path: str | Path,
    preset_name: str = "podcast",
    output_dir: str | Path | None = None,
) -> Path:
    """Compute a safe non-overwriting output path preserving original video container."""
    src = Path(input_path)
    safe_preset = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in preset_name)
    out_name = f"{src.stem}_jernih_{safe_preset}{src.suffix}"
    target_dir = Path(output_dir) if output_dir else src.parent
    return target_dir / out_name


def analyze_media_file(input_path: str | Path, sample_rate: int = 48000) -> tuple[MediaInfo, AudioMetrics]:
    """Probe media metadata and compute acoustic quality metrics without modifying the source file."""
    info = probe_media(input_path)
    if not info.has_audio:
        raise ValueError(f"File '{info.filename}' tidak memiliki stream audio untuk dianalisis.")

    with tempfile.TemporaryDirectory(prefix="vc_analyze_") as tmp:
        raw_wav = Path(tmp) / "raw.wav"
        extract_audio_to_wav(input_path, raw_wav, sample_rate=sample_rate, channels=info.audio_channels)
        audio, sr = sf.read(str(raw_wav), dtype="float32", always_2d=True)
        metrics = analyze_audio_metrics(audio, sr)
    return info, metrics


def enhance_media(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config: EnhancementConfig | None = None,
    preset_name: str = "podcast",
    overrides: dict[str, Any] | None = None,
    export_wav_path: str | Path | None = None,
    preview_dir: str | Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> EnhancementResult:
    """Run full audio extraction, DSP clarity/denoising, FFmpeg mastering, and lossless video remuxing."""
    t_start = time.perf_counter()
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {src}")

    cfg = (config or build_config(preset_name=preset_name, overrides=overrides)).clamped()
    out_path = Path(output_path) if output_path else default_output_path(src, cfg.preset_name)
    if out_path.resolve() == src.resolve():
        raise ValueError("Output path tidak boleh sama dengan file input asli.")

    if progress_cb:
        progress_cb("Memeriksa stream video dan audio", 0.05)

    info = probe_media(src)
    if not info.has_audio:
        raise ValueError(f"File '{info.filename}' tidak memiliki track audio untuk dijernihkan.")

    with tempfile.TemporaryDirectory(prefix="vc_work_") as tmp_str:
        tmp = Path(tmp_str)
        raw_wav = tmp / "01_raw.wav"
        dsp_wav = tmp / "02_dsp.wav"
        mastered_wav = tmp / "03_mastered.wav"

        if progress_cb:
            progress_cb("Mengekstrak audio presisi 32-bit float", 0.14)
        extract_audio_to_wav(src, raw_wav, sample_rate=cfg.sample_rate, channels=info.audio_channels)

        raw_audio, sr = sf.read(str(raw_wav), dtype="float32", always_2d=True)
        before_metrics = analyze_audio_metrics(raw_audio, sr)

        dsp_audio, detected_hum = process_dsp_chain(raw_audio, sr, cfg, progress_cb=progress_cb)
        if detected_hum is not None and before_metrics.detected_hum_hz is None:
            before_metrics.detected_hum_hz = detected_hum

        sf.write(str(dsp_wav), dsp_audio, sr, subtype="FLOAT")
        dsp_metrics = analyze_audio_metrics(dsp_audio, sr)

        _, measured_lufs = apply_ffmpeg_studio_chain(
            dsp_wav,
            mastered_wav,
            cfg,
            duration_sec=info.duration_sec,
            progress_cb=progress_cb,
        )

        mastered_audio, mastered_sr = sf.read(str(mastered_wav), dtype="float32", always_2d=True)
        after_metrics = analyze_audio_metrics(mastered_audio, mastered_sr)

        exported_wav: str | None = None
        if export_wav_path:
            wav_dst = Path(export_wav_path)
            wav_dst.parent.mkdir(parents=True, exist_ok=True)
            # Export clean 24-bit PCM WAV for broad compatibility
            sf.write(str(wav_dst), mastered_audio, mastered_sr, subtype="PCM_24")
            exported_wav = str(wav_dst)

        if progress_cb:
            progress_cb("Menggabungkan audio jernih ke video (video copy)", 0.93)
        remux_media_with_enhanced_audio(src, mastered_wav, out_path, info, cfg)

        preview_orig: str | None = None
        preview_enh: str | None = None
        if preview_dir:
            if progress_cb:
                progress_cb("Menyiapkan preview Before/After untuk Web Studio", 0.97)
            previews = generate_browser_previews(
                src,
                raw_wav,
                mastered_wav,
                preview_dir,
                info,
                preview_video_encoder=cfg.preview_video_encoder,
            )
            if previews["before_audio"]:
                preview_orig = str(previews["before_audio"])
            if previews["after_audio"]:
                preview_enh = str(previews["after_audio"])

    elapsed = time.perf_counter() - t_start
    snr_gain = after_metrics.estimated_snr_db - before_metrics.estimated_snr_db
    noise_drop = before_metrics.noise_floor_dbfs - dsp_metrics.noise_floor_dbfs
    # Convert dB clarity index gain into an intuitive positive/negative percentage indicator
    clarity_delta_db = after_metrics.clarity_index - before_metrics.clarity_index
    clarity_pct = (10.0 ** (clarity_delta_db / 20.0) - 1.0) * 100.0

    if progress_cb:
        progress_cb("Selesai", 1.0)

    return EnhancementResult(
        input_path=str(src),
        output_path=str(out_path),
        preset_used=cfg.preset_name,
        duration_sec=info.duration_sec,
        processing_time_sec=elapsed,
        media_info=info,
        before_metrics=before_metrics,
        after_metrics=after_metrics,
        snr_improvement_db=snr_gain,
        noise_reduction_db=noise_drop,
        clarity_gain_pct=clarity_pct,
        measured_lufs=measured_lufs,
        preview_original_path=preview_orig,
        preview_enhanced_path=preview_enh,
        enhanced_audio_path=exported_wav,
    )


def collect_media_files(targets: list[str | Path]) -> list[Path]:
    """Expand file and directory paths into a sorted list of supported media files."""
    files: list[Path] = []
    seen: set[Path] = set()
    for item in targets:
        p = Path(item)
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.resolve() not in seen:
                seen.add(p.resolve())
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    if child.resolve() not in seen:
                        seen.add(child.resolve())
                        files.append(child)
    return files


def enhance_batch(
    targets: list[str | Path],
    output_dir: str | Path,
    preset_name: str = "podcast",
    overrides: dict[str, Any] | None = None,
    device_mode: str = "auto",
    parallel_workers: int | None = None,
    on_file_done: Callable[[Path, EnhancementResult | None, Exception | None], None] | None = None,
) -> tuple[list[EnhancementResult], list[tuple[Path, str]]]:
    """Process multiple video/audio files into output_dir using device-adapted worker concurrency."""
    files = collect_media_files(targets)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    choice = resolve_execution_choice(device_mode)
    merged_overrides = {
        "performance_mode": choice.id,
        "sample_rate": choice.sample_rate,
        "chunk_duration_sec": choice.chunk_duration_sec,
        "preview_video_encoder": choice.video_encoder,
        "audio_bitrate": choice.audio_bitrate,
    }
    if overrides:
        merged_overrides.update({k: v for k, v in overrides.items() if v is not None})

    cfg = build_config(preset_name=preset_name, overrides=merged_overrides)
    workers = max(1, min(8, parallel_workers if parallel_workers is not None else choice.parallel_workers))

    successes: list[EnhancementResult] = []
    failures: list[tuple[Path, str]] = []

    def _process_one(fpath: Path) -> EnhancementResult:
        out_file = default_output_path(fpath, cfg.preset_name, output_dir=out_root)
        return enhance_media(fpath, output_path=out_file, config=cfg)

    if workers == 1 or len(files) <= 1:
        for fpath in files:
            try:
                res = _process_one(fpath)
                successes.append(res)
                if on_file_done:
                    on_file_done(fpath, res, None)
            except Exception as exc:  # noqa: BLE001
                failures.append((fpath, str(exc)))
                if on_file_done:
                    on_file_done(fpath, None, exc)
        return successes, failures

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vc_batch") as pool:
        future_map = {pool.submit(_process_one, fpath): fpath for fpath in files}
        for fut in as_completed(future_map):
            fpath = future_map[fut]
            try:
                res = fut.result()
                successes.append(res)
                if on_file_done:
                    on_file_done(fpath, res, None)
            except Exception as exc:  # noqa: BLE001
                failures.append((fpath, str(exc)))
                if on_file_done:
                    on_file_done(fpath, None, exc)

    return successes, failures
