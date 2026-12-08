# Voice Clarifier Studio

Sistem penjernih suara dan peningkat kejernihan audio pada video berbasis **Python 3.12**, **NumPy/SciPy DSP**, **FFmpeg**, dan **FastAPI Web Studio UI**.

---

## Mengapa Stack Ini yang Tepat?

1. **Python 3.12 + NumPy/SciPy (`dsp.py`)**: Standar industri untuk pemrosesan sinyal digital (DSP) audio — menjalankan transformasi STFT/ISTFT, filter Butterworth zero-phase, notch IIR 50/60 Hz adaptif, reduksi noise spektral MMSE/Wiener, de-reverberation, EQ parametrik biquad, dan exciter harmonik dengan presisi **32-bit floating-point**.
2. **FFmpeg 8.x (`ffmpeg_utils.py`)**: Mesin multimedia tercepat berbasis C untuk ekstraksi stream audio presisi, mastering studio (`anlmdn`, `afftdn`, `deesser`, `acompressor`, `speechnorm`, two-pass EBU R128 `loudnorm`, `alimiter`), serta pengemasan ulang video dengan **`-c:v copy` (lossless video copy)** tanpa merusak kualitas maupun resolusi video asli.
3. **FastAPI + Web Studio Lokal + Rich CLI**: Menyediakan antarmuka web modern (drag & drop, pembanding **Before/After A/B** tersinkronisasi, grafik waveform & spektrum frekuensi) sekaligus CLI cepat untuk pemrosesan batch.

---

## Alur Pemrosesan Audio

1. **Probe & Extract**: `ffprobe` memeriksa stream video/audio lalu mengekstrak track audio ke WAV `pcm_f32le` 48 kHz.
2. **Rumble & Hum Removal**: Penghapusan DC offset, zero-phase Butterworth high-pass & low-pass, serta deteksi & notch filter adaptif untuk dengung listrik **50 Hz / 60 Hz** beserta harmoniknya.
3. **Spectral De-Reverb & MMSE/Wiener Denoising**: Estimasi lantai noise adaptif, penekanan ekor gema ruangan (*late reverberation*), dan smoothing gain 2D frekuensi-waktu agar ucapan tetap natural tanpa artefak *musical noise*.
4. **Vocal Clarity EQ & Harmonic Exciter**: Memotong frekuensi keruh (*mud* ~285 Hz), mengangkat pita kejelasan konsonan (~3.2 kHz), menambah *air shelf* (~8 kHz), dan menyuntikkan kilau harmonik halus untuk memulihkan suara mendem.
5. **FFmpeg Studio Mastering & Lossless Video Remux**: De-esser, speech leveler + kompresor vokal, normalisasi loudness dua tahap standar broadcast EBU R128, peak limiter, lalu penggabungan kembali ke container video asli dengan `-c:v copy`.

---

## Preset Tersedia

| ID Preset | Fokus Penggunaan | Target Loudness |
|---|---|---|
| `podcast` | YouTube, Podcast, Voice-over (hangat & jernih) | -14.0 LUFS |
| `heavy_noise` | Outdoor, kipas/AC keras, lalu lintas | -15.0 LUFS |
| `meeting` | Zoom/Meet, kuliah, wawancara (angkat suara pelan) | -16.0 LUFS |
| `dereverb` | Ruangan kosong/kelas bergema | -15.0 LUFS |
| `voice_boost` | Suara mendem, artikulasi & kejernihan maksimal | -14.0 LUFS |
| `custom` | Pengaturan manual penuh | Sesuai konfigurasi |

---

## Identifikasi Perangkat & Mode Adaptif

Sistem otomatis mendeteksi spesifikasi perangkat pengguna (**Sistem Operasi**, **RAM**, **CPU**, **Penyimpanan/Drive**, serta **Ketersediaan GPU & Encoder FFmpeg**) dan menyediakan pilihan mode eksekusi sesuai keinginan pengguna:
- **`eco`**: Hemat RAM & ruang disk (1 worker, 44.1 kHz, blok chunk 60 detik, tanpa salinan WAV ekstra).
- **`balanced`**: Seimbang (48 kHz 32-bit float DSP penuh, encoder GPU bila tersedia, WAV 24-bit).
- **`turbo`**: Performa maksimal batch paralel (multi-worker hingga 4 thread paralel, 256 kbps, akselerasi GPU).
- **Mode Kustom Perangkat**: Bebas mengatur jumlah worker, sample rate, ukuran blok memori chunk, encoder preview (`libx264` / `h264_amf` / `h264_nvenc` / `h264_qsv`), dan opsi penyimpanan.

```powershell
# Periksa spesifikasi perangkat & rekomendasi mode
.venv\Scripts\clarify.exe system

# Proses batch dengan mode perangkat tertentu
.venv\Scripts\clarify.exe batch .\folder_video --out-dir .\hasil_jernih --preset meeting --device-mode turbo
```

## Cara Menjalankan

### 1. Web Studio Lokal (UI Browser)

Jalankan lewat script atau terminal:

```powershell
.venv\Scripts\clarify.exe serve --host 127.0.0.1 --port 8000 --open
```

Atau klik dua kali file `start_web_studio.bat`.

### 2. CLI (Single File, Batch Folder, Analisis)

```powershell
# Jernihkan satu video (output otomatis: video_jernih_podcast.mp4)
.venv\Scripts\clarify.exe process video_kotor.mp4 --preset podcast

# Video outdoor bising berat dengan output kustom
.venv\Scripts\clarify.exe process vlog.mp4 -o vlog_jernih.mp4 --preset heavy_noise --lufs -14

# Proses seluruh video dalam satu folder
.venv\Scripts\clarify.exe batch .\folder_video --out-dir .\hasil_jernih --preset meeting

# Analisis kualitas audio, SNR, dan dengung 50/60 Hz
.venv\Scripts\clarify.exe analyze video_kotor.mp4

# Lihat daftar preset
.venv\Scripts\clarify.exe presets
```

### 3. Menjalankan Pengujian Otomatis

```powershell
.venv\Scripts\python.exe -m pytest -v
```
