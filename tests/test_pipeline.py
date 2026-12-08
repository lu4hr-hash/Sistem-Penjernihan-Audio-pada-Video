"""Integration tests for full video enhancement pipeline, presets, batch mode, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_clarifier.cli import main as cli_main
from voice_clarifier.ffmpeg_utils import probe_media
from voice_clarifier.pipeline import enhance_batch, enhance_media


@pytest.mark.parametrize("preset_name", ["podcast", "heavy_noise", "meeting", "dereverb", "voice_boost"])
def test_enhance_video_preserves_video_and_improves_audio(
    noisy_video_mp4: Path, tmp_path: Path, preset_name: str
) -> None:
    out_mp4 = tmp_path / f"out_{preset_name}.mp4"
    wav_copy = tmp_path / f"out_{preset_name}.wav"
    preview_dir = tmp_path / f"previews_{preset_name}"

    res = enhance_media(
        noisy_video_mp4,
        output_path=out_mp4,
        preset_name=preset_name,
        export_wav_path=wav_copy,
        preview_dir=preview_dir,
    )

    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert wav_copy.exists() and wav_copy.stat().st_size > 0
    assert (preview_dir / "before.m4a").exists()
    assert (preview_dir / "after.m4a").exists()
    assert (preview_dir / "preview_video.mp4").exists()

    # Verify lossless video stream preservation
    out_info = probe_media(out_mp4)
    assert out_info.has_video is True
    assert out_info.has_audio is True
    assert out_info.video_codec == "h264"
    assert out_info.width == 640
    assert out_info.height == 360

    # Verify measurable acoustic improvement
    assert res.snr_improvement_db > 3.0
    assert res.noise_reduction_db > 4.0
    assert res.clarity_gain_pct > 20.0
    assert res.before_metrics.detected_hum_hz == 50.0


def test_audio_only_and_batch_processing(tmp_path: Path, noisy_video_mp4: Path) -> None:
    # Create an audio-only noisy file alongside the MP4 in a batch folder
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()

    mp4_copy = in_dir / "clip1.mp4"
    mp4_copy.write_bytes(noisy_video_mp4.read_bytes())

    sr = 48000
    t = np.arange(sr * 2) / sr
    tone = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.random.default_rng(1).standard_normal(len(t))
    wav_in = in_dir / "clip2.wav"
    sf.write(str(wav_in), tone, sr)

    successes, failures = enhance_batch(
        [in_dir], output_dir=out_dir, preset_name="podcast", device_mode="turbo", parallel_workers=2
    )
    assert len(failures) == 0
    assert len(successes) == 2
    assert (out_dir / "clip1_jernih_podcast.mp4").exists()
    assert (out_dir / "clip2_jernih_podcast.wav").exists()


def test_video_without_audio_raises_clear_error(tmp_path: Path) -> None:
    import subprocess

    silent_mp4 = tmp_path / "no_audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=1.0",
            "-c:v",
            "libx264",
            str(silent_mp4),
        ],
        check=True,
    )

    with pytest.raises(ValueError, match="tidak memiliki track audio"):
        enhance_media(silent_mp4, output_path=tmp_path / "fail.mp4")


def test_cli_commands_work(noisy_video_mp4: Path, tmp_path: Path) -> None:
    assert cli_main(["presets"]) == 0
    assert cli_main(["analyze", str(noisy_video_mp4)]) == 0

    cli_out = tmp_path / "cli_out.mp4"
    assert (
        cli_main(
            [
                "process",
                str(noisy_video_mp4),
                "-o",
                str(cli_out),
                "--preset",
                "voice_boost",
                "--lufs",
                "-15",
            ]
        )
        == 0
    )
    assert cli_out.exists()
