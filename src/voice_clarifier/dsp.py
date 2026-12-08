"""Pure NumPy/SciPy DSP engine for speech denoising, de-reverberation, vocal clarity, and acoustic diagnostics."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import signal

from .config import AudioMetrics, EnhancementConfig

EPS = 1e-12


def ensure_2d(audio: np.ndarray) -> np.ndarray:
    """Normalize audio array to shape (num_samples, num_channels) in float64."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, np.newaxis]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix audio of shape (N,) or (N, C) to mono (N,) float64."""
    arr = ensure_2d(audio)
    return np.mean(arr, axis=1)


def _safe_sosfiltfilt(sos: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Apply zero-phase SOS filtering safely even on short audio clips."""
    padlen = min(3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())), data.shape[0] - 1)
    if data.shape[0] <= 12 or padlen <= 0:
        return signal.sosfilt(sos, data, axis=0)
    return signal.sosfiltfilt(sos, data, axis=0, padlen=padlen)


def _safe_ba_filtfilt(b: np.ndarray, a: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Apply zero-phase IIR filtering safely even on short audio clips."""
    padlen = min(3 * max(len(a), len(b)), data.shape[0] - 1)
    if data.shape[0] <= 12 or padlen <= 0:
        return signal.lfilter(b, a, data, axis=0)
    return signal.filtfilt(b, a, data, axis=0, padlen=padlen)


def remove_dc_and_bandlimit(
    audio: np.ndarray,
    sr: int,
    highpass_hz: float,
    lowpass_hz: float,
) -> np.ndarray:
    """Remove DC offset, subsonic rumble/wind (<highpass_hz), and ultrasonic hiss (>lowpass_hz)."""
    x = ensure_2d(audio).copy()
    if x.shape[0] == 0:
        return x

    x -= np.mean(x, axis=0, keepdims=True)
    nyq = 0.5 * sr

    if highpass_hz > 0.0 and highpass_hz < nyq * 0.85:
        sos_hp = signal.butter(4, highpass_hz / nyq, btype="highpass", output="sos")
        x = _safe_sosfiltfilt(sos_hp, x)

    if lowpass_hz > 0.0 and lowpass_hz < nyq * 0.96:
        sos_lp = signal.butter(4, lowpass_hz / nyq, btype="lowpass", output="sos")
        x = _safe_sosfiltfilt(sos_lp, x)

    return x


def detect_mains_hum(audio: np.ndarray, sr: int) -> float | None:
    """Detect prominent 50 Hz or 60 Hz mains power hum using high-resolution Welch PSD."""
    mono = to_mono(audio)
    if len(mono) < max(sr // 2, 4096) or np.max(np.abs(mono)) < 1e-6:
        return None

    nperseg = min(len(mono), max(4096, sr * 2))
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    psd_db = 10.0 * np.log10(psd + 1e-18)

    scores: dict[float, float] = {}
    for base_hz in (50.0, 60.0):
        # Fundamental hum check (strictly below typical speech F0) + 2nd/3rd harmonics
        harmonic_prominences: list[float] = []
        for h in (1, 2, 3):
            center = base_hz * h
            if center + 8.0 >= sr * 0.45:
                continue
            target_mask = (freqs >= center - 1.2) & (freqs <= center + 1.2)
            flank_mask = ((freqs >= center - 7.0) & (freqs <= center - 2.5)) | (
                (freqs >= center + 2.5) & (freqs <= center + 7.0)
            )
            if not np.any(target_mask) or not np.any(flank_mask):
                continue
            peak_val = float(np.max(psd_db[target_mask]))
            flank_med = float(np.median(psd_db[flank_mask]))
            harmonic_prominences.append(peak_val - flank_med)

        if harmonic_prominences:
            fundamental_prom = harmonic_prominences[0]
            avg_prom = float(np.mean(harmonic_prominences))
            # Require a crisp tonal spike at the fundamental so speech is never confused with hum
            if fundamental_prom >= 7.5 and avg_prom >= 5.0:
                scores[base_hz] = fundamental_prom + 0.5 * avg_prom

    if not scores:
        return None
    return max(scores, key=lambda k: scores[k])


def remove_mains_hum(
    audio: np.ndarray,
    sr: int,
    hum_freq_hz: float = 0.0,
    num_harmonics: int = 4,
) -> tuple[np.ndarray, float | None]:
    """Surgically notch out 50/60 Hz mains hum and its harmonics without thinning vocals."""
    x = ensure_2d(audio).copy()
    detected = hum_freq_hz if hum_freq_hz in (50.0, 60.0) else detect_mains_hum(x, sr)
    if detected is None:
        return x, None

    nyq = 0.5 * sr
    for harmonic in range(1, num_harmonics + 1):
        freq = detected * harmonic
        if freq >= nyq * 0.90:
            break
        q_factor = 32.0 if harmonic == 1 else 40.0
        b, a = signal.iirnotch(freq / nyq, Q=q_factor)
        x = _safe_ba_filtfilt(b, a, x)

    return x, detected


def _estimate_block_noise_psd(power_mix: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    """Estimate slowly time-varying background noise PSD via smoothed lower-quantile tracking."""
    n_freqs, n_frames = power_mix.shape
    if n_frames <= 4:
        return np.maximum(np.min(power_mix, axis=1, keepdims=True), EPS)

    # Smooth slightly over 3 frames to reduce exponential variance before quantile tracking
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    padded = np.pad(power_mix, ((0, 0), (1, 1)), mode="edge")
    smoothed = (
        kernel[0] * padded[:, :-2]
        + kernel[1] * padded[:, 1:-1]
        + kernel[2] * padded[:, 2:]
    )

    # Track noise in overlapping ~4 second blocks so changing noise is tracked cleanly
    block_frames = max(24, int(round(4.0 * sr / hop_length)))
    if n_frames <= block_frames:
        noise_vec = np.percentile(smoothed, 15.0, axis=1, keepdims=True) * 1.35
        return np.repeat(np.maximum(noise_vec, EPS), n_frames, axis=1)

    step = max(12, block_frames // 2)
    centers: list[float] = []
    estimates: list[np.ndarray] = []

    for start in range(0, n_frames, step):
        end = min(n_frames, start + block_frames)
        if end - start < 12 and estimates:
            break
        block = smoothed[:, start:end]
        # Weight speech-band energy to pick quieter frames when enough frames exist
        speech_band = block[max(1, n_freqs // 64) : min(n_freqs, n_freqs // 3), :]
        frame_energy = np.mean(speech_band, axis=0)
        quiet_thresh = np.percentile(frame_energy, 35.0)
        quiet_frames = block[:, frame_energy <= quiet_thresh]
        if quiet_frames.shape[1] >= 6:
            est = np.percentile(quiet_frames, 35.0, axis=1) * 1.18
        else:
            est = np.percentile(block, 15.0, axis=1) * 1.35
        centers.append(0.5 * (start + end - 1))
        estimates.append(np.maximum(est, EPS))
        if end == n_frames:
            break

    if len(estimates) == 1:
        return np.repeat(estimates[0][:, np.newaxis], n_frames, axis=1)

    centers_arr = np.asarray(centers, dtype=np.float64)
    est_mat = np.stack(estimates, axis=1)  # (n_freqs, n_blocks)
    frame_idx = np.arange(n_frames, dtype=np.float64)

    noise_psd = np.empty((n_freqs, n_frames), dtype=np.float64)
    for f_idx in range(n_freqs):
        noise_psd[f_idx] = np.interp(frame_idx, centers_arr, est_mat[f_idx])
    return np.maximum(noise_psd, EPS)


def _smooth_gain_2d(gain: np.ndarray) -> np.ndarray:
    """Apply gentle 2D frequency-time smoothing to eliminate musical noise artifacts."""
    # 3-bin frequency smoothing [0.2, 0.6, 0.2]
    f_pad = np.pad(gain, ((1, 1), (0, 0)), mode="edge")
    g_freq = 0.2 * f_pad[:-2, :] + 0.6 * f_pad[1:-1, :] + 0.2 * f_pad[2:, :]

    # 3-frame temporal smoothing [0.22, 0.56, 0.22]
    if g_freq.shape[1] < 3:
        return g_freq
    t_pad = np.pad(g_freq, ((0, 0), (1, 1)), mode="edge")
    return 0.22 * t_pad[:, :-2] + 0.56 * t_pad[:, 1:-1] + 0.22 * t_pad[:, 2:]


def spectral_denoise_and_dereverb(
    audio: np.ndarray,
    sr: int,
    denoise_strength: float = 0.60,
    noise_floor_db: float = -24.0,
    dereverb_strength: float = 0.30,
) -> np.ndarray:
    """Reduce broadband noise (Decision-Directed MMSE/Wiener) and late room reverberation in STFT domain."""
    x = ensure_2d(audio)
    n_samples, n_channels = x.shape
    if n_samples < 512 or (denoise_strength <= 0.0 and dereverb_strength <= 0.0):
        return x.copy()

    if np.max(np.abs(x)) < 1e-7:
        return x.copy()

    # ~42 ms window at 48 kHz with 75% overlap ensures smooth speech harmonics & COLA reconstruction
    nperseg = min(2048 if sr >= 32000 else 1024, max(256, 2 ** int(math.floor(math.log2(n_samples)))))
    noverlap = int(nperseg * 0.75)
    hop_length = nperseg - noverlap

    stft_channels: list[np.ndarray] = []
    for ch in range(n_channels):
        freqs, _, Zxx = signal.stft(
            x[:, ch],
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )
        stft_channels.append(Zxx)

    n_freqs, n_frames = stft_channels[0].shape
    power_mix = np.mean([np.abs(Z) ** 2 for Z in stft_channels], axis=0)

    total_gain = np.ones((n_freqs, n_frames), dtype=np.float64)

    # --- Stage A: Spectral Late-Reverberation Suppression ---
    if dereverb_strength > 0.0 and n_frames > 6:
        # Leave ~30ms early reflections untouched to protect direct speech clarity
        delay_frames = max(2, int(round(0.032 * sr / hop_length)))
        decay = 0.72 + 0.16 * dereverb_strength  # ~0.72..0.88 exponential room decay
        late_reverb = np.zeros_like(power_mix)
        running = np.zeros(n_freqs, dtype=np.float64)
        for t in range(delay_frames, n_frames):
            running = decay * running + (1.0 - decay) * power_mix[:, t - delay_frames]
            late_reverb[:, t] = running

        reverb_scale = 0.25 + 1.15 * dereverb_strength
        g_rev_floor = max(0.18, 1.0 - 0.75 * dereverb_strength)
        g_rev = np.clip((power_mix - reverb_scale * late_reverb) / (power_mix + EPS), g_rev_floor, 1.0)
        g_rev = _smooth_gain_2d(g_rev)
        total_gain *= g_rev
        power_effective = power_mix * (g_rev ** 2)
    else:
        power_effective = power_mix

    # --- Stage B: Decision-Directed Wiener / MMSE Spectral Denoising ---
    if denoise_strength > 0.0:
        noise_psd = _estimate_block_noise_psd(power_effective, sr, hop_length)
        # Mild frequency weighting: protect consonant articulation (1.2-4.5 kHz) while cleaning rumble/hiss firmly
        freq_weight = np.ones(n_freqs, dtype=np.float64)
        freq_weight[freqs < 240.0] = 1.30
        freq_weight[(freqs >= 1200.0) & (freqs <= 4500.0)] = 0.65
        freq_weight[freqs > 5500.0] = 1.30
        suppression = (0.35 + 1.95 * (denoise_strength ** 1.25)) * freq_weight[:, np.newaxis]

        alpha_dd = 0.92
        g_min = 10.0 ** (noise_floor_db / 20.0)
        # Blend floor with strength so mild settings keep natural room ambience
        effective_g_min = 1.0 - denoise_strength * (1.0 - g_min)

        gamma = np.minimum(power_effective / (noise_psd + EPS), 1e4)
        g_denoise = np.ones_like(power_effective)
        g_prev = np.ones(n_freqs, dtype=np.float64)
        gamma_prev = np.ones(n_freqs, dtype=np.float64)

        for t in range(n_frames):
            xi = alpha_dd * (g_prev ** 2) * gamma_prev + (1.0 - alpha_dd) * np.maximum(gamma[:, t] - 1.0, 0.0)
            # Wiener gain with gentle oversubtraction control
            gain_t = xi / (xi + suppression[:, 0] + EPS)
            gain_t = np.clip(gain_t, effective_g_min, 1.0)
            g_denoise[:, t] = gain_t
            g_prev = gain_t
            gamma_prev = gamma[:, t]

        g_denoise = _smooth_gain_2d(g_denoise)
        g_denoise = np.clip(g_denoise, effective_g_min, 1.0)
        total_gain *= g_denoise

    out = np.empty_like(x)
    for ch, Zxx in enumerate(stft_channels):
        _, rec = signal.istft(
            Zxx * total_gain,
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            boundary=True,
        )
        if len(rec) >= n_samples:
            out[:, ch] = rec[:n_samples]
        else:
            out[: len(rec), ch] = rec
            out[len(rec) :, ch] = 0.0

    return out


def _rbj_peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Compute second-order peaking EQ biquad as SOS array (RBJ Audio EQ Cookbook)."""
    if abs(gain_db) < 0.05 or freq_hz <= 0 or freq_hz >= 0.48 * sr:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_high_shelf_sos(freq_hz: float, gain_db: float, slope: float, sr: int) -> np.ndarray:
    """Compute second-order high-shelf EQ biquad as SOS array (RBJ Audio EQ Cookbook)."""
    if abs(gain_db) < 0.05 or freq_hz <= 0 or freq_hz >= 0.48 * sr:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_vocal_clarity_eq_and_exciter(
    audio: np.ndarray,
    sr: int,
    config: EnhancementConfig,
) -> np.ndarray:
    """Apply zero-phase vocal clarity EQ (de-mud, warmth, presence, air) and subtle harmonic exciter."""
    x = ensure_2d(audio).copy()
    if x.shape[0] < 32 or np.max(np.abs(x)) < 1e-7:
        return x

    clarity_scale = 0.35 + 0.80 * config.clarity_boost
    # Because sosfiltfilt applies each biquad twice (forward + backward), pass half the dB gain
    sos_sections = [
        _rbj_peaking_sos(150.0, 0.5 * config.warmth_db, q=0.9, sr=sr),
        _rbj_peaking_sos(285.0, -0.5 * config.mud_cut_db * clarity_scale, q=1.15, sr=sr),
        _rbj_peaking_sos(3100.0, 0.5 * config.presence_db * clarity_scale, q=0.82, sr=sr),
        _rbj_high_shelf_sos(7500.0, 0.5 * config.air_db * clarity_scale, slope=0.75, sr=sr),
    ]
    sos_bank = np.vstack(sos_sections)
    x = _safe_sosfiltfilt(sos_bank, x)

    # Subtle upper-mid harmonic exciter brings muffled/distant speech forward cleanly
    if config.exciter_amount > 0.0 and sr >= 16000:
        nyq = 0.5 * sr
        bp_low = min(1300.0 / nyq, 0.45)
        bp_high = min(4800.0 / nyq, 0.90)
        if bp_high > bp_low + 0.02:
            sos_bp = signal.butter(2, [bp_low, bp_high], btype="bandpass", output="sos")
            band = _safe_sosfiltfilt(sos_bp, x)
            # Normalize local drive safely
            rms_band = float(np.sqrt(np.mean(band ** 2))) + 1e-6
            drive = 2.2
            norm_band = band / (rms_band * 3.0)
            harmonics = (np.tanh(drive * norm_band) / drive - norm_band) * (rms_band * 3.0)
            # Keep only upper harmonic sheen (> 1800 Hz)
            hp_cut = min(1800.0 / nyq, 0.85)
            sos_hp = signal.butter(2, hp_cut, btype="highpass", output="sos")
            harmonics = _safe_sosfiltfilt(sos_hp, harmonics)
            x = x + (config.exciter_amount * 0.28) * harmonics

    # Soft safety ceiling before FFmpeg mastering stage so float WAV never exceeds [-0.98, 0.98]
    peak = float(np.max(np.abs(x)))
    if peak > 0.95:
        x = x * (0.95 / peak)
    return x


def _process_dsp_block(
    audio: np.ndarray,
    sr: int,
    cfg: EnhancementConfig,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[np.ndarray, float | None]:
    """Run single-pass NumPy/SciPy DSP chain on a contiguous audio block."""
    if progress_cb:
        progress_cb("Membersihkan rumble & frekuensi ekstrem", 0.25)
    y = remove_dc_and_bandlimit(audio, sr, cfg.highpass_hz, cfg.lowpass_hz)

    detected_hum: float | None = None
    if cfg.hum_removal:
        if progress_cb:
            progress_cb("Mendeteksi & memotong dengung listrik 50/60 Hz", 0.35)
        y, detected_hum = remove_mains_hum(y, sr, cfg.hum_freq_hz, cfg.hum_harmonics)

    if progress_cb:
        progress_cb("Reduksi noise spektral & gema ruangan (De-Reverb)", 0.52)
    y = spectral_denoise_and_dereverb(
        y,
        sr,
        denoise_strength=cfg.denoise_strength,
        noise_floor_db=cfg.noise_floor_db,
        dereverb_strength=cfg.dereverb_strength,
    )

    if progress_cb:
        progress_cb("Memperjelas artikulasi vokal & kejernihan suara", 0.68)
    y = apply_vocal_clarity_eq_and_exciter(y, sr, cfg)

    return y.astype(np.float32), detected_hum


def process_dsp_chain(
    audio: np.ndarray,
    sr: int,
    config: EnhancementConfig,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[np.ndarray, float | None]:
    """Run the complete NumPy/SciPy DSP pipeline, using chunked overlap-add when chunk_duration_sec > 0."""
    cfg = config.clamped()
    x = ensure_2d(audio)
    n_samples, n_channels = x.shape

    chunk_samples = int(round(cfg.chunk_duration_sec * sr)) if cfg.chunk_duration_sec > 0 else 0
    if chunk_samples <= 0 or n_samples <= chunk_samples + sr:
        return _process_dsp_block(x, sr, cfg, progress_cb=progress_cb)

    # Low-RAM chunked processing with linear crossfade across 0.5s overlap
    overlap = min(int(0.5 * sr), max(512, chunk_samples // 8))
    step = max(chunk_samples - overlap, sr)

    if progress_cb:
        progress_cb(f"Memproses DSP mode hemat RAM ({cfg.chunk_duration_sec:.0f}s/blok)", 0.30)

    out = np.zeros((n_samples, n_channels), dtype=np.float32)
    detected_hum: float | None = None
    pos = 0
    first_chunk = True

    while pos < n_samples:
        end = min(n_samples, pos + chunk_samples)
        block = x[pos:end]
        processed_block, hum = _process_dsp_block(block, sr, cfg, progress_cb=None)
        if first_chunk:
            detected_hum = hum
            out[pos:end] = processed_block
            first_chunk = False
        else:
            ov = min(overlap, end - pos)
            fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)[:, np.newaxis]
            fade_out = 1.0 - fade_in
            out[pos : pos + ov] = out[pos : pos + ov] * fade_out + processed_block[:ov] * fade_in
            if pos + ov < end:
                out[pos + ov : end] = processed_block[ov:]

        if progress_cb:
            frac = min(1.0, end / n_samples)
            progress_cb(f"Memproses DSP blok audio ({int(frac * 100)}%)", 0.25 + 0.45 * frac)

        if end >= n_samples:
            break
        pos += step

    return out, detected_hum


def analyze_audio_metrics(
    audio: np.ndarray,
    sr: int,
    num_waveform_points: int = 220,
    num_spectrum_bins: int = 96,
) -> AudioMetrics:
    """Compute acoustic metrics, waveform envelope, and log-spaced spectrum for diagnostics & UI charts."""
    mono = to_mono(audio)
    n = len(mono)
    if n == 0 or float(np.max(np.abs(mono))) < 1e-8:
        return AudioMetrics(
            rms_dbfs=-90.0,
            peak_dbfs=-90.0,
            crest_factor_db=0.0,
            noise_floor_dbfs=-90.0,
            estimated_snr_db=0.0,
            clarity_index=0.0,
            detected_hum_hz=None,
            waveform_peaks=[0.0] * num_waveform_points,
            spectrum_freqs_hz=np.geomspace(40.0, min(16000.0, sr * 0.48), num_spectrum_bins).round(1).tolist(),
            spectrum_db=[-90.0] * num_spectrum_bins,
        )

    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    crest_db = max(0.0, peak_db - rms_db)

    # Frame-level RMS over 40 ms windows to separate noise floor from active speech
    win = max(64, int(round(0.040 * sr)))
    n_blocks = max(1, n // win)
    trimmed = mono[: n_blocks * win].reshape(n_blocks, win)
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-9))

    non_digital_zero = frame_db[frame_db > -88.0]
    if len(non_digital_zero) >= 4:
        noise_floor_db = float(np.percentile(non_digital_zero, 12.0))
        speech_level_db = float(np.percentile(non_digital_zero, 88.0))
    else:
        noise_floor_db = rms_db - 10.0
        speech_level_db = rms_db

    est_snr = max(0.0, speech_level_db - noise_floor_db)

    # Spectral Clarity Index measured on active speech frames: articulation (1.3-5.5 kHz) vs mud/rumble (40-420 Hz)
    nperseg = min(n, max(1024, min(4096, sr // 4)))
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg)
    if len(non_digital_zero) >= 4 and n_blocks >= 4:
        active_thresh = np.percentile(frame_rms, 55.0)
        active_samples = trimmed[frame_rms >= active_thresh].ravel()
        speech_sig = active_samples if len(active_samples) >= nperseg else mono
    else:
        speech_sig = mono
    s_freqs, s_psd = signal.welch(speech_sig, fs=sr, nperseg=min(len(speech_sig), nperseg))
    speech_mask = (s_freqs >= 1300.0) & (s_freqs <= 5500.0)
    mud_mask = (s_freqs >= 40.0) & (s_freqs <= 420.0)
    speech_e = float(np.mean(s_psd[speech_mask])) if np.any(speech_mask) else 1e-12
    mud_e = float(np.mean(s_psd[mud_mask])) if np.any(mud_mask) else 1e-12
    clarity_index = 10.0 * math.log10((speech_e + 1e-15) / (mud_e + 1e-15))

    detected_hum = detect_mains_hum(mono, sr)

    # Downsampled waveform peak envelope for smooth Canvas2D visualization
    chunk_size = max(1, n // num_waveform_points)
    usable = mono[: chunk_size * num_waveform_points]
    if len(usable) >= num_waveform_points:
        wf = np.max(np.abs(usable.reshape(num_waveform_points, chunk_size)), axis=1)
    else:
        wf = np.interp(
            np.linspace(0, max(0, n - 1), num_waveform_points),
            np.arange(n),
            np.abs(mono),
        )
    waveform_peaks = np.round(np.clip(wf, 0.0, 1.0), 4).tolist()

    # Log-spaced frequency spectrum (40 Hz .. 16 kHz)
    max_freq = min(16000.0, sr * 0.48)
    target_freqs = np.geomspace(40.0, max_freq, num_spectrum_bins)
    psd_db = 10.0 * np.log10(psd + 1e-16)
    interp_db = np.interp(target_freqs, freqs, psd_db)

    return AudioMetrics(
        rms_dbfs=round(rms_db, 2),
        peak_dbfs=round(peak_db, 2),
        crest_factor_db=round(crest_db, 2),
        noise_floor_dbfs=round(noise_floor_db, 2),
        estimated_snr_db=round(est_snr, 2),
        clarity_index=round(clarity_index, 2),
        detected_hum_hz=detected_hum,
        waveform_peaks=waveform_peaks,
        spectrum_freqs_hz=np.round(target_freqs, 1).tolist(),
        spectrum_db=np.round(interp_db, 2).tolist(),
    )
