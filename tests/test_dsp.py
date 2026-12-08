"""Unit tests for the pure NumPy/SciPy DSP clarity and denoising engine."""

from __future__ import annotations

import numpy as np
from scipy import signal

from voice_clarifier.config import EnhancementConfig
from voice_clarifier.dsp import (
    analyze_audio_metrics,
    apply_vocal_clarity_eq_and_exciter,
    detect_mains_hum,
    process_dsp_chain,
    remove_dc_and_bandlimit,
    remove_mains_hum,
    spectral_denoise_and_dereverb,
)

from conftest import add_noise_hum_and_muffle, synthesize_speech_like_signal


def test_detect_and_remove_50hz_and_60hz_hum() -> None:
    sr = 48000
    clean = synthesize_speech_like_signal(duration_sec=3.5, sr=sr)

    # Clean speech should not falsely trigger 50/60 Hz mains hum detection
    assert detect_mains_hum(clean, sr) is None

    for target_hum in (50.0, 60.0):
        polluted = add_noise_hum_and_muffle(
            clean, sr=sr, noise_std=0.005, hum_hz=target_hum, hum_amp=0.04, muffle_cutoff_hz=None
        )
        detected = detect_mains_hum(polluted, sr)
        assert detected == target_hum

        cleaned, notched_hz = remove_mains_hum(polluted, sr, hum_freq_hz=0.0, num_harmonics=4)
        assert notched_hz == target_hum

        # Measure narrowband power right at fundamental hum frequency before vs after
        freqs, psd_before = signal.welch(polluted, fs=sr, nperseg=sr * 2)
        _, psd_after = signal.welch(cleaned[:, 0], fs=sr, nperseg=sr * 2)
        band = (freqs >= target_hum - 1.0) & (freqs <= target_hum + 1.0)
        drop_db = 10.0 * np.log10(np.max(psd_before[band]) / (np.max(psd_after[band]) + 1e-18))
        assert drop_db > 15.0


def test_spectral_denoiser_improves_snr_while_preserving_speech() -> None:
    sr = 48000
    clean = synthesize_speech_like_signal(duration_sec=4.0, sr=sr)
    noisy = add_noise_hum_and_muffle(
        clean, sr=sr, noise_std=0.05, hum_hz=None, muffle_cutoff_hz=None
    )

    before = analyze_audio_metrics(noisy, sr)
    denoised = spectral_denoise_and_dereverb(
        noisy, sr=sr, denoise_strength=0.75, noise_floor_db=-28.0, dereverb_strength=0.0
    )
    after = analyze_audio_metrics(denoised, sr)

    assert after.estimated_snr_db > before.estimated_snr_db + 4.0
    assert after.noise_floor_dbfs < before.noise_floor_dbfs - 4.0

    # Ensure speech structure remains strongly correlated with original clean voice
    corr = float(np.corrcoef(clean, denoised[:, 0])[0, 1])
    assert corr > 0.78


def test_stereo_mask_preserves_channel_balance() -> None:
    sr = 48000
    clean = synthesize_speech_like_signal(duration_sec=2.5, sr=sr)
    noisy = add_noise_hum_and_muffle(clean, sr=sr, noise_std=0.03, hum_hz=None, muffle_cutoff_hz=None)
    stereo = np.stack([noisy, noisy], axis=1)

    out = spectral_denoise_and_dereverb(stereo, sr=sr, denoise_strength=0.65, dereverb_strength=0.3)
    assert out.shape == stereo.shape
    max_lr_diff = float(np.max(np.abs(out[:, 0] - out[:, 1])))
    assert max_lr_diff < 1e-10


def test_clarity_eq_and_exciter_lifts_muffled_presence() -> None:
    sr = 48000
    clean = synthesize_speech_like_signal(duration_sec=3.0, sr=sr)
    muffled = add_noise_hum_and_muffle(
        clean, sr=sr, noise_std=0.002, hum_hz=None, muffle_cutoff_hz=1500.0
    )

    cfg = EnhancementConfig(clarity_boost=0.85, mud_cut_db=4.0, presence_db=6.0, air_db=3.0, exciter_amount=0.22)
    before = analyze_audio_metrics(muffled, sr)
    enhanced = apply_vocal_clarity_eq_and_exciter(muffled, sr, cfg)
    after = analyze_audio_metrics(enhanced, sr)

    assert after.clarity_index > before.clarity_index + 3.0


def test_dsp_chain_handles_edge_cases_safely() -> None:
    sr = 48000
    cfg = EnhancementConfig()

    # Pure silence should never produce NaNs or clipping
    silence = np.zeros((sr, 2), dtype=np.float32)
    out_sil, hum_sil = process_dsp_chain(silence, sr, cfg)
    assert hum_sil is None
    assert np.isfinite(out_sil).all()
    assert float(np.max(np.abs(out_sil))) == 0.0

    # Very short clip (0.15s) should process cleanly without filtfilt padlen errors
    short = synthesize_speech_like_signal(duration_sec=0.15, sr=sr)
    out_short, _ = process_dsp_chain(short, sr, cfg)
    assert out_short.shape == (len(short), 1)
    assert np.isfinite(out_short).all()

    # Bandlimit removes DC offset
    with_dc = short + 0.25
    no_dc = remove_dc_and_bandlimit(with_dc, sr, highpass_hz=85.0, lowpass_hz=15000.0)
    assert abs(float(np.mean(no_dc))) < 1e-3


def test_chunked_dsp_mode_for_low_ram_devices() -> None:
    sr = 48000
    long_clean = synthesize_speech_like_signal(duration_sec=7.0, sr=sr)
    long_noisy = add_noise_hum_and_muffle(long_clean, sr=sr, noise_std=0.04, hum_hz=50.0, hum_amp=0.025)
    cfg_chunked = EnhancementConfig(chunk_duration_sec=5.0, denoise_strength=0.65)
    out_chunked, hum = process_dsp_chain(long_noisy, sr, cfg_chunked)

    assert hum == 50.0
    assert out_chunked.shape == (len(long_noisy), 1)
    assert np.isfinite(out_chunked).all()
    assert analyze_audio_metrics(out_chunked, sr).estimated_snr_db > analyze_audio_metrics(long_noisy, sr).estimated_snr_db + 3.0
