"""Multi-preset enhancement profiles tuned for real-world Indonesian & global video/audio scenarios."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .config import EnhancementConfig, PresetProfile

PRESETS: dict[str, PresetProfile] = {
    "podcast": PresetProfile(
        id="podcast",
        name="Podcast & YouTube Studio",
        tagline="Hangat, jernih, bertenaga (-14 LUFS)",
        description=(
            "Menghilangkan noise latar tipis, dengung listrik, dan suara mendem, "
            "lalu membentuk karakter vokal studio yang hangat, detail, dan siap tayang."
        ),
        recommended_for=["YouTube", "Podcast", "Konten Kreator", "Voice-over"],
        config=EnhancementConfig(
            preset_name="podcast",
            highpass_hz=85.0,
            lowpass_hz=17000.0,
            hum_removal=True,
            denoise_strength=0.56,
            noise_floor_db=-26.0,
            ffmpeg_afftdn_nr=0.0,
            ffmpeg_anlmdn_strength=0.0,
            dereverb_strength=0.25,
            clarity_boost=0.68,
            warmth_db=1.0,
            mud_cut_db=3.2,
            presence_db=4.4,
            air_db=2.6,
            exciter_amount=0.14,
            deesser_intensity=0.28,
            speech_leveling=0.45,
            target_lufs=-14.0,
            true_peak_db=-1.5,
        ),
    ),
    "heavy_noise": PresetProfile(
        id="heavy_noise",
        name="Outdoor & Noise Berat",
        tagline="Pembersihan agresif untuk suara bising",
        description=(
            "Dirancang untuk rekaman luar ruangan, kipas angin kencang, AC, atau lalu lintas. "
            "Menggunakan denoising ganda (Spektral MMSE + FFmpeg NLM/FFT) serta fokus pita suara."
        ),
        recommended_for=["Rekaman Outdoor", "Kipas / AC Keras", "Lalu Lintas", "Vlog Lapangan"],
        config=EnhancementConfig(
            preset_name="heavy_noise",
            highpass_hz=115.0,
            lowpass_hz=14500.0,
            hum_removal=True,
            denoise_strength=0.84,
            noise_floor_db=-30.0,
            ffmpeg_afftdn_nr=0.0,
            ffmpeg_anlmdn_strength=0.0,
            dereverb_strength=0.30,
            clarity_boost=0.78,
            warmth_db=0.0,
            mud_cut_db=3.8,
            presence_db=5.5,
            air_db=2.4,
            exciter_amount=0.18,
            deesser_intensity=0.28,
            speech_leveling=0.60,
            target_lufs=-15.0,
            true_peak_db=-1.5,
        ),
    ),
    "meeting": PresetProfile(
        id="meeting",
        name="Meeting, Kuliah & Wawancara",
        tagline="Ucapan pelan terangkat & konsisten",
        description=(
            "Menyeimbangkan suara pembicara yang jauh atau pelan dengan suara dekat menggunakan "
            "speech normalizer adaptif, sekaligus meredam suara ketikan dan dengung ruangan."
        ),
        recommended_for=["Zoom / Meet", "Rekaman Kuliah", "Wawancara", "Mic Laptop"],
        config=EnhancementConfig(
            preset_name="meeting",
            highpass_hz=100.0,
            lowpass_hz=15000.0,
            hum_removal=True,
            denoise_strength=0.70,
            noise_floor_db=-27.0,
            ffmpeg_afftdn_nr=0.0,
            ffmpeg_anlmdn_strength=0.0,
            dereverb_strength=0.40,
            clarity_boost=0.78,
            warmth_db=0.0,
            mud_cut_db=3.8,
            presence_db=5.4,
            air_db=2.2,
            exciter_amount=0.16,
            deesser_intensity=0.25,
            speech_leveling=0.82,
            target_lufs=-16.0,
            true_peak_db=-1.5,
        ),
    ),
    "dereverb": PresetProfile(
        id="dereverb",
        name="De-Reverb (Ruangan Bergema)",
        tagline="Memangkas pantulan gema ruangan kosong",
        description=(
            "Menekan ekor gema (reverberation) di ruangan berdinding keras atau kelas kosong "
            "sehingga suara langsung terdengar lebih rapat, kering, dan fokus."
        ),
        recommended_for=["Ruangan Kosong", "Aula / Kelas", "Rekaman Jarak Jauh"],
        config=EnhancementConfig(
            preset_name="dereverb",
            highpass_hz=95.0,
            lowpass_hz=15500.0,
            hum_removal=True,
            denoise_strength=0.60,
            noise_floor_db=-26.0,
            ffmpeg_afftdn_nr=0.0,
            ffmpeg_anlmdn_strength=0.0,
            dereverb_strength=0.78,
            clarity_boost=0.72,
            warmth_db=0.0,
            mud_cut_db=4.0,
            presence_db=4.8,
            air_db=2.0,
            exciter_amount=0.14,
            deesser_intensity=0.25,
            speech_leveling=0.55,
            target_lufs=-15.0,
            true_peak_db=-1.5,
        ),
    ),
    "voice_boost": PresetProfile(
        id="voice_boost",
        name="Artikulasi & Anti-Mendem",
        tagline="Memperjelas konsonan & suara terpendam",
        description=(
            "Fokus penuh pada kejelasan ucapan (intelligibility): memotong frekuensi keruh (mud), "
            "mengangkat pita kehadiran konsonan 2.5-5 kHz, dan menambah kilau harmonik halus."
        ),
        recommended_for=["Suara Mendem", "Rekaman HP Saku", "Tutorial", "Narasi Cepat"],
        config=EnhancementConfig(
            preset_name="voice_boost",
            highpass_hz=105.0,
            lowpass_hz=16000.0,
            hum_removal=True,
            denoise_strength=0.72,
            noise_floor_db=-28.0,
            ffmpeg_afftdn_nr=0.0,
            ffmpeg_anlmdn_strength=0.0,
            dereverb_strength=0.35,
            clarity_boost=0.88,
            warmth_db=0.0,
            mud_cut_db=4.5,
            presence_db=6.0,
            air_db=3.2,
            exciter_amount=0.22,
            deesser_intensity=0.48,
            speech_leveling=0.62,
            target_lufs=-14.0,
            true_peak_db=-1.2,
        ),
    ),
}


def get_preset(name: str) -> PresetProfile:
    """Return a PresetProfile by ID (case-insensitive), raising KeyError if unknown."""
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS.keys())
        raise KeyError(f"Unknown preset '{name}'. Available presets: {valid}")
    return PRESETS[key]


def build_config(preset_name: str = "podcast", overrides: dict[str, Any] | None = None) -> EnhancementConfig:
    """Build an EnhancementConfig starting from a named preset and applying optional field overrides."""
    if preset_name.strip().lower() == "custom":
        base = EnhancementConfig(preset_name="custom")
    else:
        base = replace(get_preset(preset_name).config)

    if overrides:
        valid_fields = set(base.__dataclass_fields__.keys())
        clean_overrides = {
            k: v for k, v in overrides.items() if k in valid_fields and v is not None
        }
        if clean_overrides:
            base = replace(base, **clean_overrides)
            if preset_name.strip().lower() != "custom":
                base = replace(base, preset_name=f"{preset_name}+custom")

    return base.clamped()


def list_presets() -> list[dict[str, Any]]:
    """Serialize all presets for CLI and API responses."""
    return [p.to_dict() for p in PRESETS.values()]
