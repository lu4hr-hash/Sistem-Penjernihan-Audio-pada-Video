"""Data models and configuration structures for Voice Clarifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class EnhancementConfig:
    """Parameters governing the audio denoising, clarity, and mastering pipeline."""

    preset_name: str = "podcast"
    sample_rate: int = 48000

    # Rumble & Mains Hum Removal
    highpass_hz: float = 85.0
    lowpass_hz: float = 16500.0
    hum_removal: bool = True
    hum_freq_hz: float = 0.0  # 0.0 = auto-detect 50 Hz vs 60 Hz
    hum_harmonics: int = 4

    # Noise Reduction (SciPy STFT Wiener/MMSE + FFmpeg afftdn/anlmdn)
    denoise_strength: float = 0.60
    noise_floor_db: float = -24.0
    ffmpeg_afftdn_nr: float = 10.0
    ffmpeg_anlmdn_strength: float = 0.0

    # De-Reverb (Room Echo Suppression)
    dereverb_strength: float = 0.30

    # Vocal Clarity & Anti-Muffled EQ + Exciter
    clarity_boost: float = 0.55
    warmth_db: float = 1.0
    mud_cut_db: float = 2.5
    presence_db: float = 3.5
    air_db: float = 2.0
    exciter_amount: float = 0.10

    # Dynamics, De-Esser & Loudness
    deesser_intensity: float = 0.35
    speech_leveling: float = 0.45
    target_lufs: float = -14.0
    true_peak_db: float = -1.5

    # Video / Audio Output & Device Execution Options
    preserve_video: bool = True
    audio_bitrate: str = "192k"
    performance_mode: str = "balanced"
    chunk_duration_sec: float = 0.0
    preview_video_encoder: str = "auto"

    def clamped(self) -> EnhancementConfig:
        """Return a sanitized copy with all parameters clamped to safe acoustic bounds."""
        return EnhancementConfig(
            preset_name=self.preset_name,
            sample_rate=max(16000, min(96000, int(self.sample_rate))),
            highpass_hz=0.0 if self.highpass_hz <= 0 else max(20.0, min(300.0, float(self.highpass_hz))),
            lowpass_hz=0.0 if self.lowpass_hz <= 0 else max(4000.0, min(22000.0, float(self.lowpass_hz))),
            hum_removal=bool(self.hum_removal),
            hum_freq_hz=float(self.hum_freq_hz) if self.hum_freq_hz in (50.0, 60.0) else 0.0,
            hum_harmonics=max(1, min(6, int(self.hum_harmonics))),
            denoise_strength=max(0.0, min(1.0, float(self.denoise_strength))),
            noise_floor_db=max(-40.0, min(-6.0, float(self.noise_floor_db))),
            ffmpeg_afftdn_nr=0.0 if self.ffmpeg_afftdn_nr <= 0 else max(1.0, min(40.0, float(self.ffmpeg_afftdn_nr))),
            ffmpeg_anlmdn_strength=max(0.0, min(1.0, float(self.ffmpeg_anlmdn_strength))),
            dereverb_strength=max(0.0, min(1.0, float(self.dereverb_strength))),
            clarity_boost=max(0.0, min(1.0, float(self.clarity_boost))),
            warmth_db=max(-6.0, min(6.0, float(self.warmth_db))),
            mud_cut_db=max(0.0, min(8.0, float(self.mud_cut_db))),
            presence_db=max(0.0, min(9.0, float(self.presence_db))),
            air_db=max(0.0, min(6.0, float(self.air_db))),
            exciter_amount=max(0.0, min(0.45, float(self.exciter_amount))),
            deesser_intensity=max(0.0, min(1.0, float(self.deesser_intensity))),
            speech_leveling=max(0.0, min(1.0, float(self.speech_leveling))),
            target_lufs=max(-24.0, min(-9.0, float(self.target_lufs))),
            true_peak_db=max(-3.0, min(-0.3, float(self.true_peak_db))),
            preserve_video=bool(self.preserve_video),
            audio_bitrate=str(self.audio_bitrate or "192k"),
            performance_mode=str(self.performance_mode or "balanced"),
            chunk_duration_sec=0.0 if self.chunk_duration_sec <= 0 else max(5.0, min(600.0, float(self.chunk_duration_sec))),
            preview_video_encoder=str(self.preview_video_encoder or "auto"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PresetProfile:
    """Named enhancement preset with Indonesian/English description and config."""

    id: str
    name: str
    tagline: str
    description: str
    recommended_for: list[str]
    config: EnhancementConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "tagline": self.tagline,
            "description": self.description,
            "recommended_for": list(self.recommended_for),
            "config": self.config.to_dict(),
        }


@dataclass(slots=True)
class MediaInfo:
    """Probed metadata for an input video or audio file."""

    path: str
    filename: str
    duration_sec: float
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    file_size_bytes: int = 0
    container_format: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AudioMetrics:
    """Quantitative acoustic diagnostics computed on an audio stream."""

    rms_dbfs: float
    peak_dbfs: float
    crest_factor_db: float
    noise_floor_dbfs: float
    estimated_snr_db: float
    clarity_index: float  # Ratio of speech intelligibility (1-5kHz) vs mud/rumble (<350Hz)
    detected_hum_hz: float | None = None
    waveform_peaks: list[float] = field(default_factory=list)
    spectrum_freqs_hz: list[float] = field(default_factory=list)
    spectrum_db: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EnhancementResult:
    """Result returned after processing a video or audio file."""

    input_path: str
    output_path: str
    preset_used: str
    duration_sec: float
    processing_time_sec: float
    media_info: MediaInfo
    before_metrics: AudioMetrics
    after_metrics: AudioMetrics
    snr_improvement_db: float
    noise_reduction_db: float
    clarity_gain_pct: float
    measured_lufs: float | None = None
    preview_original_path: str | None = None
    preview_enhanced_path: str | None = None
    enhanced_audio_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "preset_used": self.preset_used,
            "duration_sec": round(self.duration_sec, 3),
            "processing_time_sec": round(self.processing_time_sec, 3),
            "media_info": self.media_info.to_dict(),
            "before_metrics": self.before_metrics.to_dict(),
            "after_metrics": self.after_metrics.to_dict(),
            "snr_improvement_db": round(self.snr_improvement_db, 2),
            "noise_reduction_db": round(self.noise_reduction_db, 2),
            "clarity_gain_pct": round(self.clarity_gain_pct, 1),
            "measured_lufs": round(self.measured_lufs, 2) if self.measured_lufs is not None else None,
            "preview_original_path": self.preview_original_path,
            "preview_enhanced_path": self.preview_enhanced_path,
            "enhanced_audio_path": self.enhanced_audio_path,
        }
