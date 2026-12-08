"""Command-line interface for Voice Clarifier Studio."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path
from typing import Any, Sequence

import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__
from .pipeline import analyze_media_file, collect_media_files, enhance_batch, enhance_media
from .presets import PRESETS, build_config
from .system_info import get_system_profile, resolve_execution_choice

console = Console()


def _parse_hum_flag(val: str | None) -> dict[str, Any]:
    if val is None:
        return {}
    norm = val.strip().lower()
    if norm == "off":
        return {"hum_removal": False}
    if norm == "auto":
        return {"hum_removal": True, "hum_freq_hz": 0.0}
    if norm in {"50", "50hz"}:
        return {"hum_removal": True, "hum_freq_hz": 50.0}
    if norm in {"60", "60hz"}:
        return {"hum_removal": True, "hum_freq_hz": 60.0}
    raise ValueError(f"Nilai --hum tidak valid: '{val}'. Gunakan auto, 50, 60, atau off.")


def _extract_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    device_mode = getattr(args, "device_mode", None)
    if device_mode:
        choice = resolve_execution_choice(device_mode)
        overrides["performance_mode"] = choice.id
        overrides["sample_rate"] = choice.sample_rate
        overrides["chunk_duration_sec"] = choice.chunk_duration_sec
        overrides["preview_video_encoder"] = choice.video_encoder
        overrides["audio_bitrate"] = choice.audio_bitrate

    mapping = {
        "denoise": "denoise_strength",
        "dereverb": "dereverb_strength",
        "clarity": "clarity_boost",
        "presence": "presence_db",
        "highpass": "highpass_hz",
        "deesser": "deesser_intensity",
        "leveling": "speech_leveling",
        "lufs": "target_lufs",
        "bitrate": "audio_bitrate",
        "sample_rate": "sample_rate",
        "chunk_sec": "chunk_duration_sec",
        "video_encoder": "preview_video_encoder",
    }
    for cli_attr, cfg_attr in mapping.items():
        val = getattr(args, cli_attr, None)
        if val is not None:
            overrides[cfg_attr] = val
    overrides.update(_parse_hum_flag(getattr(args, "hum", None)))
    return overrides


def _print_result_summary(result: Any) -> None:
    table = Table(title=f"Hasil Penjernihan: {result.media_info.filename}", show_header=True)
    table.add_column("Metrik Akustik", style="cyan")
    table.add_column("Sebelum (Asli)", style="yellow")
    table.add_column("Sesudah (Jernih)", style="green")
    table.add_column("Perubahan", style="bold white")

    b = result.before_metrics
    a = result.after_metrics
    table.add_row(
        "Estimated SNR",
        f"{b.estimated_snr_db:.1f} dB",
        f"{a.estimated_snr_db:.1f} dB",
        f"{result.snr_improvement_db:+.1f} dB",
    )
    table.add_row(
        "Noise Floor",
        f"{b.noise_floor_dbfs:.1f} dBFS",
        f"{a.noise_floor_dbfs:.1f} dBFS",
        f"-{result.noise_reduction_db:.1f} dB (raw)",
    )
    table.add_row(
        "Clarity Index (1.3-5.5 kHz)",
        f"{b.clarity_index:.1f} dB",
        f"{a.clarity_index:.1f} dB",
        f"{result.clarity_gain_pct:+.1f}%",
    )
    table.add_row(
        "RMS / Loudness",
        f"{b.rms_dbfs:.1f} dBFS",
        f"{a.rms_dbfs:.1f} dBFS",
        f"{result.measured_lufs:.1f} LUFS" if result.measured_lufs is not None else "-",
    )
    table.add_row(
        "Dengung Listrik",
        f"{b.detected_hum_hz:.0f} Hz" if b.detected_hum_hz else "Tidak terdeteksi",
        "Dihapus" if b.detected_hum_hz else "Bersih",
        "-",
    )
    console.print(table)
    console.print(f"[bold green]Output tersimpan:[/bold green] {result.output_path} ({result.processing_time_sec:.2f}s)")


def _print_system_report() -> None:
    prof = get_system_profile()

    spec_table = Table(title="Identifikasi Spesifikasi Perangkat Pengguna", show_header=True)
    spec_table.add_column("Komponen", style="cyan bold")
    spec_table.add_column("Detail Terdeteksi", style="white")
    spec_table.add_column("Status / Tier", style="green")

    spec_table.add_row(
        "Sistem Operasi",
        f"{prof.os.name} ({prof.os.architecture}) • Build {prof.os.version}",
        prof.os.hostname,
    )
    spec_table.add_row(
        "RAM",
        f"Total {prof.ram.total_gb:.2f} GB • Tersedia {prof.ram.available_gb:.2f} GB (Terpakai {prof.ram.usage_percent:.1f}%)",
        prof.ram.tier.upper(),
    )
    cores_str = f"{prof.cpu.physical_cores} Core / " if prof.cpu.physical_cores else ""
    freq_str = f" @ {prof.cpu.max_freq_mhz} MHz" if prof.cpu.max_freq_mhz else ""
    spec_table.add_row(
        "CPU",
        f"{prof.cpu.model} ({cores_str}{prof.cpu.logical_cores} Thread{freq_str})",
        prof.cpu.tier.upper(),
    )
    drives_summary = ", ".join(f"{d.mount} ({d.free_gb:.1f}/{d.total_gb:.1f} GB bebas)" for d in prof.storage.drives)
    spec_table.add_row(
        "Penyimpanan",
        f"Workspace {prof.storage.workspace_mount} bebas {prof.storage.workspace_free_gb:.1f}/{prof.storage.workspace_total_gb:.1f} GB ({prof.storage.workspace_usage_percent:.1f}%)\nDrive: {drives_summary}",
        prof.storage.tier.upper(),
    )
    gpu_encoders = ", ".join(prof.gpu.working_video_encoders)
    spec_table.add_row(
        "Ketersediaan GPU",
        f"{prof.gpu.primary_name} • Encoder FFmpeg: [{gpu_encoders}]",
        prof.gpu.backend_label,
    )
    console.print(spec_table)

    console.print(Panel(prof.recommendation_summary, title=f"Rekomendasi Sistem ({prof.recommended_mode.upper()})", border_style="cyan"))
    for w in prof.warnings:
        console.print(f"[yellow]Peringatan:[/yellow] {w}")

    choice_table = Table(title="Pilihan Mode Eksekusi Sesuai Perangkat", show_header=True)
    choice_table.add_column("Mode (--device-mode)", style="cyan bold")
    choice_table.add_column("Nama", style="white bold")
    choice_table.add_column("Worker", style="yellow")
    choice_table.add_column("Sample Rate / Chunk", style="white")
    choice_table.add_column("Encoder Preview / WAV", style="green")
    for ch in prof.choices:
        label = f"{ch.id} *" if ch.recommended else ch.id
        chunk_txt = f"{int(ch.chunk_duration_sec)}s" if ch.chunk_duration_sec > 0 else "Penuh"
        wav_txt = "Ya (24-bit)" if ch.save_extra_wav else "Hemat ruang"
        choice_table.add_row(
            label,
            ch.name,
            str(ch.parallel_workers),
            f"{ch.sample_rate} Hz / {chunk_txt}",
            f"{ch.video_encoder} / {wav_txt}",
        )
    console.print(choice_table)


def _add_tuning_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-p",
        "--preset",
        default="podcast",
        choices=[*PRESETS.keys(), "custom"],
        help="Preset profil penjernihan audio (default: podcast)",
    )
    parser.add_argument(
        "--device-mode",
        default="auto",
        choices=["auto", "eco", "balanced", "turbo"],
        help="Mode kinerja perangkat: auto, eco (hemat RAM), balanced, turbo (default: auto)",
    )
    parser.add_argument("--workers", type=int, help="Jumlah worker paralel untuk batch")
    parser.add_argument("--sample-rate", type=int, help="Sample rate DSP dalam Hz (mis. 44100 atau 48000)")
    parser.add_argument("--chunk-sec", type=float, help="Ukuran blok chunk DSP dalam detik untuk hemat RAM (0 = penuh)")
    parser.add_argument("--video-encoder", type=str, help="Encoder preview video (auto, libx264, h264_amf, h264_nvenc)")
    parser.add_argument("--denoise", type=float, help="Kekuatan reduksi noise spektral (0.0 - 1.0)")
    parser.add_argument("--dereverb", type=float, help="Kekuatan de-reverb gema ruangan (0.0 - 1.0)")
    parser.add_argument("--clarity", type=float, help="Kejernihan & artikulasi vokal (0.0 - 1.0)")
    parser.add_argument("--presence", type=float, help="Boost frekuensi kehadiran 3.1 kHz dalam dB (0 - 9)")
    parser.add_argument("--highpass", type=float, help="Frekuensi filter high-pass rumble/angin dalam Hz")
    parser.add_argument("--deesser", type=float, help="Intensitas de-esser (0.0 - 1.0)")
    parser.add_argument("--leveling", type=float, help="Intensitas speech leveler & kompresor (0.0 - 1.0)")
    parser.add_argument("--lufs", type=float, help="Target loudness EBU R128 dalam LUFS (mis. -14)")
    parser.add_argument("--hum", type=str, help="Penghapus dengung listrik: auto, 50, 60, atau off")
    parser.add_argument("--bitrate", type=str, help="Bitrate audio output (mis. 192k, 256k)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clarify",
        description="Voice Clarifier Studio — Penjernih suara & audio pada video (SciPy DSP + FFmpeg)",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # system
    sub.add_parser("system", help="Identifikasi perangkat (OS, RAM, CPU, Penyimpanan, GPU) dan rekomendasi mode")

    # process
    p_proc = sub.add_parser("process", help="Jernihkan audio pada satu file video atau audio")
    p_proc.add_argument("input", type=Path, help="Path file video/audio input")
    p_proc.add_argument("-o", "--output", type=Path, help="Path file output (opsional)")
    p_proc.add_argument("--export-wav", type=Path, help="Simpan salinan audio bersih 24-bit WAV")
    _add_tuning_flags(p_proc)

    # batch
    p_batch = sub.add_parser("batch", help="Proses banyak file atau folder video sekaligus")
    p_batch.add_argument("targets", nargs="+", type=Path, help="Daftar file atau folder berisi video/audio")
    p_batch.add_argument("-d", "--out-dir", type=Path, required=True, help="Folder tujuan hasil proses")
    _add_tuning_flags(p_batch)

    # analyze
    p_ana = sub.add_parser("analyze", help="Analisis kualitas audio, noise floor, SNR, dan dengung 50/60 Hz")
    p_ana.add_argument("input", type=Path, help="Path file video/audio yang akan dianalisis")

    # presets
    sub.add_parser("presets", help="Tampilkan seluruh daftar preset yang tersedia")

    # serve
    p_srv = sub.add_parser("serve", help="Jalankan Web Studio UI lokal")
    p_srv.add_argument("--host", default="127.0.0.1", help="Host server (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Port server (default: 8000)")
    p_srv.add_argument("--open", action="store_true", help="Buka browser otomatis setelah server siap")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "system":
            _print_system_report()
            return 0

        if args.command == "presets":
            table = Table(title="Daftar Preset Voice Clarifier Studio")
            table.add_column("ID", style="cyan bold")
            table.add_column("Nama", style="white bold")
            table.add_column("Denoise / De-Reverb", style="yellow")
            table.add_column("Target LUFS", style="green")
            table.add_column("Keterangan", style="dim")
            for p in PRESETS.values():
                c = p.config
                table.add_row(
                    p.id,
                    p.name,
                    f"{int(c.denoise_strength*100)}% / {int(c.dereverb_strength*100)}%",
                    f"{c.target_lufs:.1f}",
                    p.tagline,
                )
            console.print(table)
            return 0

        if args.command == "analyze":
            with console.status(f"Menganalisis audio dari {args.input}..."):
                info, m = analyze_media_file(args.input)
            table = Table(title=f"Diagnostik Media: {info.filename}")
            table.add_column("Parameter", style="cyan")
            table.add_column("Nilai", style="white")
            table.add_row("Durasi", f"{info.duration_sec:.2f} detik")
            if info.has_video:
                table.add_row("Video Stream", f"{info.video_codec} ({info.width}x{info.height} @ {info.fps} fps)")
            table.add_row("Audio Stream", f"{info.audio_codec} ({info.audio_sample_rate} Hz, {info.audio_channels} ch)")
            table.add_row("RMS Level", f"{m.rms_dbfs:.2f} dBFS")
            table.add_row("True/Sample Peak", f"{m.peak_dbfs:.2f} dBFS")
            table.add_row("Noise Floor", f"{m.noise_floor_dbfs:.2f} dBFS")
            table.add_row("Estimated SNR", f"{m.estimated_snr_db:.2f} dB")
            table.add_row("Clarity Index (1.3-5.5 kHz)", f"{m.clarity_index:.2f} dB")
            table.add_row(
                "Dengung Listrik",
                f"Terdeteksi {m.detected_hum_hz:.0f} Hz" if m.detected_hum_hz else "Tidak terdeteksi",
            )
            console.print(table)
            return 0

        if args.command == "process":
            overrides = _extract_overrides(args)
            cfg = build_config(preset_name=args.preset, overrides=overrides)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[cyan]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task_id = progress.add_task("Menyiapkan...", total=100)

                def on_prog(stage: str, pct: float) -> None:
                    progress.update(task_id, description=stage, completed=int(pct * 100))

                res = enhance_media(
                    args.input,
                    output_path=args.output,
                    config=cfg,
                    export_wav_path=args.export_wav,
                    progress_cb=on_prog,
                )
            _print_result_summary(res)
            return 0

        if args.command == "batch":
            overrides = _extract_overrides(args)
            files = collect_media_files(args.targets)
            if not files:
                console.print("[yellow]Tidak ada file video/audio yang ditemukan pada target.[/yellow]")
                return 1
            console.print(
                f"Memproses [bold cyan]{len(files)}[/bold cyan] file dengan preset [bold]{args.preset}[/bold] "
                f"(mode perangkat: [bold]{args.device_mode}[/bold])..."
            )

            def on_done(path: Path, res: Any, err: Exception | None) -> None:
                if err:
                    console.print(f"[red]GAGAL[/red] {path.name}: {err}")
                else:
                    console.print(
                        f"[green]OK[/green] {path.name} -> {Path(res.output_path).name} "
                        f"(SNR {res.snr_improvement_db:+.1f} dB, {res.processing_time_sec:.1f}s)"
                    )

            successes, failures = enhance_batch(
                files,
                output_dir=args.out_dir,
                preset_name=args.preset,
                overrides=overrides,
                device_mode=args.device_mode,
                parallel_workers=args.workers,
                on_file_done=on_done,
            )
            console.print(
                f"\nRingkasan Batch: [green]{len(successes)} berhasil[/green], "
                f"[red]{len(failures)} gagal[/red]."
            )
            return 0 if not failures else 2

        if args.command == "serve":
            url = f"http://{args.host}:{args.port}"
            console.print(f"[bold cyan]Voice Clarifier Studio[/bold cyan] berjalan di [link={url}]{url}[/link]")
            if args.open:
                webbrowser.open(url)
            uvicorn.run("voice_clarifier.web.app:app", host=args.host, port=args.port, log_level="info")
            return 0

    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
