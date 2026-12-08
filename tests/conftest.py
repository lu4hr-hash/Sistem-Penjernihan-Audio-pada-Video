"""Shared synthetic speech/noise fixtures and real FFmpeg test video generators."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal


def synthesize_speech_like_signal(duration_sec: float = 4.0, sr: int = 48000, seed: int = 42) -> np.ndarray:
    """Create a speech-like modulated formant signal with natural pauses (no external audio assets needed)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_sec * sr), dtype=np.float64) / sr

    # Pitch contour around 135 Hz + harmonics (simulates human glottal source)
    f0 = 135.0 + 18.0 * np.sin(2.0 * np.pi * 1.4 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    glottal = (
        0.55 * np.sin(phase)
        + 0.35 * np.sin(2.0 * phase)
        + 0.25 * np.sin(3.0 * phase)
        + 0.18 * np.sin(5.0 * phase)
        + 0.12 * np.sin(8.0 * phase)
        + 0.08 * np.sin(14.0 * phase)
        + 0.06 * np.sin(22.0 * phase)
    )

    # Add unvoiced consonant bursts (2-5 kHz) for realistic articulation
    noise_src = rng.standard_normal(len(t))
    sos_cons = signal.butter(3, [1800.0 / (0.5 * sr), 5200.0 / (0.5 * sr)], btype="bandpass", output="sos")
    consonants = signal.sosfilt(sos_cons, noise_src) * 0.16

    # Syllabic amplitude envelope with distinct silent pauses so noise floor is measurable
    envelope = np.zeros_like(t)
    speech_windows = [(0.35, 1.35), (1.75, 2.75), (3.10, max(3.2, duration_sec - 0.25))]
    for start, end in speech_windows:
        if start >= duration_sec:
            continue
        mask = (t >= start) & (t <= end)
        syllable_mod = 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * 4.2 * (t - start)))
        # Smooth edges
        fade = np.minimum(1.0, np.minimum((t - start) / 0.03, (end - t) / 0.03))
        envelope[mask] = syllable_mod[mask] * np.clip(fade[mask], 0.0, 1.0)

    clean = (glottal * 0.45 + consonants) * envelope
    # Normalize peak to ~0.45
    peak = np.max(np.abs(clean))
    if peak > 0:
        clean = clean * (0.45 / peak)
    return clean.astype(np.float64)


def add_noise_hum_and_muffle(
    clean: np.ndarray,
    sr: int = 48000,
    noise_std: float = 0.035,
    hum_hz: float | None = 50.0,
    hum_amp: float = 0.025,
    muffle_cutoff_hz: float | None = 2200.0,
    reverb_rt_mix: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    """Degrade clean speech-like audio with broadband noise, mains hum, muddiness, and reverb."""
    rng = np.random.default_rng(seed)
    x = clean.copy()

    if muffle_cutoff_hz is not None:
        sos_muf = signal.butter(2, muffle_cutoff_hz / (0.5 * sr), btype="lowpass", output="sos")
        x = signal.sosfilt(sos_muf, x)

    if reverb_rt_mix > 0.0:
        ir_len = int(0.30 * sr)
        ir_t = np.arange(ir_len, dtype=np.float64) / sr
        ir = rng.standard_normal(ir_len) * np.exp(-ir_t / 0.08)
        ir[0] = 1.0
        ir /= np.sqrt(np.sum(ir ** 2))
        wet = signal.fftconvolve(x, ir, mode="full")[: len(x)]
        x = (1.0 - reverb_rt_mix) * x + reverb_rt_mix * wet

    # Broadband + low rumble noise
    raw_noise = rng.standard_normal(len(x))
    sos_pinkish = signal.butter(1, 2500.0 / (0.5 * sr), btype="lowpass", output="sos")
    colored_noise = 0.65 * raw_noise + 0.85 * signal.sosfilt(sos_pinkish, raw_noise)
    colored_noise *= noise_std / (np.std(colored_noise) + 1e-12)
    x = x + colored_noise

    if hum_hz is not None:
        t = np.arange(len(x), dtype=np.float64) / sr
        hum = (
            hum_amp * np.sin(2.0 * np.pi * hum_hz * t)
            + 0.6 * hum_amp * np.sin(2.0 * np.pi * 2.0 * hum_hz * t)
            + 0.35 * hum_amp * np.sin(2.0 * np.pi * 3.0 * hum_hz * t)
        )
        x = x + hum

    return np.clip(x, -0.98, 0.98)


@pytest.fixture()
def noisy_video_mp4(tmp_path: Path) -> Path:
    """Create a real 4-second H.264 MP4 video with noisy, hum-polluted, muffled speech audio."""
    sr = 48000
    clean = synthesize_speech_like_signal(duration_sec=4.0, sr=sr)
    degraded = add_noise_hum_and_muffle(
        clean,
        sr=sr,
        noise_std=0.04,
        hum_hz=50.0,
        hum_amp=0.03,
        muffle_cutoff_hz=2000.0,
        reverb_rt_mix=0.35,
    )
    wav_path = tmp_path / "noisy_audio.wav"
    sf.write(str(wav_path), np.stack([degraded, degraded], axis=1), sr, subtype="PCM_16")

    mp4_path = tmp_path / "sample_noisy.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=640x360:rate=24:duration=4.0",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True)
    return mp4_path
