"""FFmpeg/FFprobe media inspection, studio mastering filter chain, and lossless video remuxing."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from .config import EnhancementConfig, MediaInfo

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".ts"}
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


class FFmpegError(RuntimeError):
    """Raised when FFmpeg or FFprobe fails or is unavailable."""


def ensure_ffmpeg_available() -> tuple[str, str]:
    """Return paths to ffmpeg and ffprobe executables or raise FFmpegError."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise FFmpegError(
            "FFmpeg atau FFprobe tidak ditemukan di PATH sistem. "
            "Pastikan FFmpeg sudah terpasang dengan benar."
        )
    return ffmpeg, ffprobe


def _run_cmd(cmd: list[str], timeout_sec: float = 1800.0) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command cleanly with UTF-8 output capture."""
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err_tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
        raise FFmpegError(f"Perintah gagal (exit {proc.returncode}):\n{err_tail}")
    return proc


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return round(num / den, 3) if den > 0 else None
        except ValueError:
            return None
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return None


def probe_media(input_path: str | Path) -> MediaInfo:
    """Inspect video/audio streams and format metadata using ffprobe."""
    _, ffprobe = ensure_ffmpeg_available()
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = _run_cmd(cmd, timeout_sec=60.0)
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    if fmt.get("duration"):
        try:
            duration = float(fmt["duration"])
        except (TypeError, ValueError):
            duration = 0.0
    elif audio_stream and audio_stream.get("duration"):
        try:
            duration = float(audio_stream["duration"])
        except (TypeError, ValueError):
            duration = 0.0

    sample_rate = None
    channels = None
    if audio_stream:
        if audio_stream.get("sample_rate"):
            sample_rate = int(audio_stream["sample_rate"])
        if audio_stream.get("channels"):
            channels = int(audio_stream["channels"])

    return MediaInfo(
        path=str(path),
        filename=path.name,
        duration_sec=max(0.0, duration),
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
        width=int(video_stream["width"]) if video_stream and video_stream.get("width") else None,
        height=int(video_stream["height"]) if video_stream and video_stream.get("height") else None,
        fps=_parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")) if video_stream else None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        audio_sample_rate=sample_rate,
        audio_channels=channels,
        file_size_bytes=path.stat().st_size,
        container_format=fmt.get("format_name"),
    )


def extract_audio_to_wav(
    input_path: str | Path,
    wav_path: str | Path,
    sample_rate: int = 48000,
    channels: int | None = None,
) -> Path:
    """Extract primary audio stream to 32-bit IEEE float WAV for lossless DSP processing."""
    ffmpeg, _ = ensure_ffmpeg_available()
    out = Path(wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ar",
        str(sample_rate),
    ]
    if channels is not None:
        cmd.extend(["-ac", str(min(2, max(1, channels)))])
    cmd.extend(["-c:a", "pcm_f32le", str(out)])

    _run_cmd(cmd)
    return out


def _build_pre_loudnorm_filters(config: EnhancementConfig) -> list[str]:
    """Build FFmpeg studio mastering filters (post-DSP polish, de-esser, speech dynamics)."""
    cfg = config.clamped()
    filters: list[str] = []

    if cfg.ffmpeg_anlmdn_strength > 0.0:
        # Map 0..1 to safe acoustic NLM strength 0.0001..0.0022
        nlm_s = 0.0001 + 0.0021 * cfg.ffmpeg_anlmdn_strength
        filters.append(f"anlmdn=s={nlm_s:.5f}:p=0.002:r=0.006:m=11")

    if cfg.ffmpeg_afftdn_nr > 0.0:
        # Gentle FFT polish with adaptive tracking after primary SciPy denoiser
        nr = min(20.0, cfg.ffmpeg_afftdn_nr)
        filters.append(f"afftdn=nr={nr:.2f}:nf=-44:rf=-40:tn=1:tr=1:ad=0.6")

    if cfg.deesser_intensity > 0.0:
        # Target true harsh sibilance (>6 kHz) with f=0.72 so 2-4.5 kHz presence stays crisp
        filters.append(f"deesser=i={cfg.deesser_intensity:.2f}:m=0.50:f=0.72:s=o")

    if cfg.speech_leveling > 0.0:
        # Gentle vocal compressor + adaptive speech normalizer for quiet/loud speaker consistency
        comp_ratio = 1.6 + 2.2 * cfg.speech_leveling
        comp_thresh = 0.22 - 0.12 * cfg.speech_leveling  # ~ -13 dB .. -20 dB linear
        filters.append(
            f"acompressor=threshold={comp_thresh:.4f}:ratio={comp_ratio:.2f}:attack=8:release=140:knee=3.0:makeup=1.25:detection=rms"
        )
        max_exp = 1.0 + 2.5 * cfg.speech_leveling
        max_comp = 1.0 + 2.2 * cfg.speech_leveling
        filters.append(
            f"speechnorm=p=0.90:e={max_exp:.2f}:c={max_comp:.2f}:t=0.015:r=0.0015:f=0.003"
        )

    return filters


def _extract_loudnorm_json(stderr: str) -> dict[str, str] | None:
    """Extract the JSON block printed by FFmpeg loudnorm=print_format=json."""
    matches = re.findall(r"\{\s*\"input_i\"\s*:[\s\S]*?\}", stderr)
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except json.JSONDecodeError:
        return None


def apply_ffmpeg_studio_chain(
    input_wav: str | Path,
    output_wav: str | Path,
    config: EnhancementConfig,
    duration_sec: float = 0.0,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[Path, float | None]:
    """Run FFmpeg de-esser, speech dynamics, and two-pass EBU R128 loudnorm mastering."""
    ffmpeg, _ = ensure_ffmpeg_available()
    cfg = config.clamped()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)

    pre_filters = _build_pre_loudnorm_filters(cfg)

    if progress_cb:
        progress_cb("Mastering vokal (De-Esser, Speech Leveler & Analisis LUFS)", 0.78)

    # Pass 1: apply pre-filters + measure loudness accurately
    pass1_chain = pre_filters + [
        f"loudnorm=I={cfg.target_lufs:.1f}:LRA=7:TP={cfg.true_peak_db:.1f}:print_format=json"
    ]
    pass1_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-i",
        str(input_wav),
        "-af",
        ",".join(pass1_chain),
        "-f",
        "null",
        "-",
    ]
    pass1_proc = _run_cmd(pass1_cmd)
    stats = _extract_loudnorm_json(pass1_proc.stderr)

    measured_i: float | None = None
    use_linear_pass2 = False
    if stats:
        try:
            in_i = float(stats["input_i"])
            in_tp = float(stats["input_tp"])
            in_lra = float(stats["input_lra"])
            in_thresh = float(stats["input_thresh"])
            offset = float(stats["target_offset"])
            if all(math.isfinite(v) for v in (in_i, in_tp, in_lra, in_thresh, offset)) and in_i > -65.0:
                measured_i = in_i
                use_linear_pass2 = duration_sec >= 2.0
        except (KeyError, TypeError, ValueError):
            use_linear_pass2 = False

    if progress_cb:
        progress_cb("Finalisasi EBU R128 loudness & true-peak limiter", 0.88)

    tp_lin = 10.0 ** (cfg.true_peak_db / 20.0)
    if use_linear_pass2 and stats is not None:
        loudnorm_pass2 = (
            f"loudnorm=I={cfg.target_lufs:.1f}:LRA=7:TP={cfg.true_peak_db:.1f}"
            f":measured_I={stats['input_i']}:measured_LRA={stats['input_lra']}"
            f":measured_TP={stats['input_tp']}:measured_thresh={stats['input_thresh']}"
            f":offset={stats['target_offset']}:linear=true"
        )
        final_chain = pre_filters + [loudnorm_pass2, f"alimiter=limit={tp_lin:.4f}:level=false"]
    else:
        final_chain = pre_filters + [
            f"loudnorm=I={cfg.target_lufs:.1f}:LRA=7:TP={cfg.true_peak_db:.1f}",
            f"alimiter=limit={tp_lin:.4f}:level=false",
        ]

    pass2_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_wav),
        "-af",
        ",".join(final_chain),
        "-c:a",
        "pcm_f32le",
        str(out),
    ]
    _run_cmd(pass2_cmd)
    return out, cfg.target_lufs if use_linear_pass2 else measured_i


def _audio_codec_args_for_ext(ext: str, bitrate: str) -> list[str]:
    ext = ext.lower()
    if ext in {".mp4", ".m4v", ".mov", ".m4a", ".aac"}:
        return ["-c:a", "aac", "-b:a", bitrate]
    if ext in {".webm", ".ogg", ".opus"}:
        return ["-c:a", "libopus", "-b:a", bitrate]
    if ext in {".mp3", ".avi"}:
        return ["-c:a", "libmp3lame", "-b:a", bitrate]
    if ext == ".flac":
        return ["-c:a", "flac"]
    if ext == ".wav":
        return ["-c:a", "pcm_s24le"]
    return ["-c:a", "aac", "-b:a", bitrate]


def remux_media_with_enhanced_audio(
    input_path: str | Path,
    enhanced_wav: str | Path,
    output_path: str | Path,
    media_info: MediaInfo,
    config: EnhancementConfig,
) -> Path:
    """Combine original video stream (lossless copy) with enhanced audio, or encode audio-only output."""
    ffmpeg, _ = ensure_ffmpeg_available()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()

    if media_info.has_video and config.preserve_video and ext not in AUDIO_EXTENSIONS:
        codec_args = _audio_codec_args_for_ext(ext, config.audio_bitrate)
        # If outputting .webm from an H.264/HEVC video, copy only if already vp8/vp9/av1
        video_args = ["-c:v", "copy"]
        if ext == ".webm" and media_info.video_codec not in {"vp8", "vp9", "av1"}:
            video_args = ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-deadline", "realtime"]

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-i",
            str(enhanced_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "0:s?",
            *video_args,
            *codec_args,
            "-c:s",
            "copy",
        ]
        if ext in {".mp4", ".m4v", ".mov"}:
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(out))
        _run_cmd(cmd)
        return out

    # Audio-only export
    codec_args = _audio_codec_args_for_ext(ext if ext in AUDIO_EXTENSIONS else ".wav", config.audio_bitrate)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(enhanced_wav),
        *codec_args,
        str(out),
    ]
    _run_cmd(cmd)
    return out


def _preview_encoder_args(encoder: str) -> list[str]:
    enc = (encoder or "auto").strip().lower()
    if enc == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "24", "-pix_fmt", "yuv420p"]
    if enc == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "speed", "-pix_fmt", "yuv420p"]
    if enc == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    if enc == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-q:v", "65", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "25", "-pix_fmt", "yuv420p"]


def generate_browser_previews(
    input_path: str | Path,
    raw_wav: str | Path,
    enhanced_wav: str | Path,
    preview_dir: str | Path,
    media_info: MediaInfo,
    preview_video_encoder: str = "auto",
) -> dict[str, Path | None]:
    """Generate browser-friendly muted video + A/B audio streams for instantaneous Web Studio comparison."""
    ffmpeg, _ = ensure_ffmpeg_available()
    pdir = Path(preview_dir)
    pdir.mkdir(parents=True, exist_ok=True)

    before_audio = pdir / "before.m4a"
    after_audio = pdir / "after.m4a"
    for src_wav, dst_m4a in ((raw_wav, before_audio), (enhanced_wav, after_audio)):
        _run_cmd(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_wav),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(dst_m4a),
            ]
        )

    video_preview: Path | None = None
    if media_info.has_video:
        video_preview = pdir / "preview_video.mp4"
        in_ext = Path(input_path).suffix.lower()
        is_browser_h264 = (media_info.video_codec == "h264") and (in_ext in {".mp4", ".mov", ".m4v"})
        if is_browser_h264 and preview_video_encoder in {"auto", "copy", "libx264"}:
            v_args = ["-c:v", "copy"]
        else:
            v_args = [*_preview_encoder_args(preview_video_encoder), "-vf", "scale='min(1280,iw)':-2"]

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-an",
            *v_args,
            "-movflags",
            "+faststart",
            str(video_preview),
        ]
        try:
            _run_cmd(cmd)
        except FFmpegError:
            # Safe fallback to CPU libx264 if hardware GPU encoder rejects odd dimensions or format
            fallback_cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_path),
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "scale='min(1280,iw)':-2",
                "-movflags",
                "+faststart",
                str(video_preview),
            ]
            _run_cmd(fallback_cmd)

    return {
        "video": video_preview,
        "before_audio": before_audio,
        "after_audio": after_audio,
    }
