"""FastAPI server providing REST endpoints, device profiling, media streaming, and static Web Studio UI."""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..ffmpeg_utils import SUPPORTED_EXTENSIONS, ensure_ffmpeg_available
from ..pipeline import default_output_path, enhance_media
from ..presets import build_config, list_presets
from ..system_info import get_system_profile, resolve_execution_choice

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class JobRecord:
    """In-memory status record for an asynchronous audio/video enhancement job."""

    job_id: str
    filename: str
    preset: str
    device_mode: str = "auto"
    status: str = "queued"  # queued | processing | completed | failed
    stage: str = "Menunggu antrean"
    progress: float = 0.0
    error: str | None = None
    job_dir: Path = field(default_factory=Path)
    input_path: Path = field(default_factory=Path)
    output_path: Path = field(default_factory=Path)
    wav_path: Path | None = None
    preview_dir: Path | None = None
    result_dict: dict[str, Any] | None = None

    def to_api_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "filename": self.filename,
            "preset": self.preset,
            "device_mode": self.device_mode,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "error": self.error,
        }
        if self.status == "completed" and self.result_dict is not None:
            has_video = bool(self.result_dict.get("media_info", {}).get("has_video"))
            has_wav = bool(self.result_dict.get("enhanced_audio_path"))
            has_previews = bool(self.result_dict.get("preview_enhanced_path"))
            payload["result"] = self.result_dict
            payload["urls"] = {
                "output": f"/api/jobs/{self.job_id}/media/output",
                "output_wav": f"/api/jobs/{self.job_id}/media/output_wav" if has_wav else None,
                "before_audio": f"/api/jobs/{self.job_id}/media/before_audio" if has_previews else None,
                "after_audio": f"/api/jobs/{self.job_id}/media/after_audio" if has_previews else None,
                "video_preview": f"/api/jobs/{self.job_id}/media/video_preview" if (has_video and has_previews) else None,
            }
        return payload


def create_app(jobs_dir: str | Path | None = None) -> FastAPI:
    """Create and configure the FastAPI Web Studio application."""
    base_jobs_dir = Path(
        jobs_dir or os.environ.get("VOICE_CLARIFIER_JOBS_DIR") or (Path.cwd() / "runtime_jobs")
    )
    base_jobs_dir.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title="Voice Clarifier Studio",
        version=__version__,
        description="Sistem penjernih suara dan peningkat kejernihan audio pada video",
    )

    jobs_lock = threading.Lock()
    jobs: dict[str, JobRecord] = {}
    max_pool = max(2, min(8, os.cpu_count() or 4))
    executor = ThreadPoolExecutor(max_workers=max_pool, thread_name_prefix="vc_worker")
    slot_cond = threading.Condition()
    active_workers = {"count": 0}

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>Voice Clarifier Studio</h1><p>Static UI not found.</p>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        ffmpeg_ok = True
        try:
            ensure_ffmpeg_available()
        except Exception:  # noqa: BLE001
            ffmpeg_ok = False
        return {"status": "ok", "version": __version__, "ffmpeg_available": ffmpeg_ok}

    @application.get("/api/presets")
    def api_presets() -> dict[str, Any]:
        return {"presets": list_presets()}

    @application.get("/api/system")
    def api_system() -> dict[str, Any]:
        return get_system_profile(base_jobs_dir).to_dict()

    def _run_job(job_id: str, overrides: dict[str, Any], worker_limit: int) -> None:
        # Respect user's chosen concurrency limit (e.g., 1 for Eco, 2 for Balanced, 4 for Turbo)
        with slot_cond:
            while active_workers["count"] >= worker_limit:
                slot_cond.wait(timeout=0.5)
            active_workers["count"] += 1

        try:
            with jobs_lock:
                job = jobs.get(job_id)
                if not job:
                    return
                job.status = "processing"
                job.stage = "Memulai pemrosesan audio"
                job.progress = 0.02

            def on_progress(stage: str, pct: float) -> None:
                with jobs_lock:
                    j = jobs.get(job_id)
                    if j:
                        j.stage = stage
                        j.progress = max(0.0, min(1.0, pct))

            cfg = build_config(preset_name=job.preset, overrides=overrides)
            result = enhance_media(
                input_path=job.input_path,
                output_path=job.output_path,
                config=cfg,
                export_wav_path=job.wav_path,
                preview_dir=job.preview_dir,
                progress_cb=on_progress,
            )
            with jobs_lock:
                job.status = "completed"
                job.stage = "Selesai"
                job.progress = 1.0
                job.result_dict = result.to_dict()
        except Exception as exc:  # noqa: BLE001
            with jobs_lock:
                job = jobs.get(job_id)
                if job:
                    job.status = "failed"
                    job.stage = "Gagal"
                    job.error = str(exc)
        finally:
            with slot_cond:
                active_workers["count"] = max(0, active_workers["count"] - 1)
                slot_cond.notify_all()

    @application.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),
        preset: str = Form("podcast"),
        overrides_json: str = Form("{}"),
        device_mode: str = Form("auto"),
        device_options_json: str = Form("{}"),
    ) -> dict[str, Any]:
        safe_name = Path(file.filename or "upload.mp4").name
        ext = Path(safe_name).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Format file '{ext}' belum didukung. Gunakan MP4, MKV, MOV, AVI, WebM, WAV, MP3, atau M4A.",
            )

        try:
            overrides = json.loads(overrides_json or "{}")
            dev_opts = json.loads(device_options_json or "{}")
            if not isinstance(overrides, dict) or not isinstance(dev_opts, dict):
                raise ValueError("Parameter JSON tidak valid")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Parameter kustom tidak valid: {exc}") from exc

        # Apply device-mode defaults first, then user's explicit device choices, then audio DSP sliders
        choice = resolve_execution_choice(device_mode if device_mode != "custom" else "balanced")
        effective_overrides: dict[str, Any] = {
            "performance_mode": device_mode,
            "sample_rate": dev_opts.get("sample_rate", choice.sample_rate),
            "chunk_duration_sec": dev_opts.get("chunk_duration_sec", choice.chunk_duration_sec),
            "preview_video_encoder": dev_opts.get("video_encoder", choice.video_encoder),
            "audio_bitrate": dev_opts.get("audio_bitrate", choice.audio_bitrate),
        }
        effective_overrides.update(overrides)

        worker_limit = max(1, min(max_pool, int(dev_opts.get("parallel_workers", choice.parallel_workers))))
        save_extra_wav = bool(dev_opts.get("save_extra_wav", choice.save_extra_wav))
        generate_previews = bool(dev_opts.get("generate_previews", choice.generate_previews))

        try:
            build_config(preset_name=preset, overrides=effective_overrides)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job_id = uuid.uuid4().hex[:12]
        job_dir = base_jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        in_path = job_dir / f"input_{safe_name}"

        with in_path.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                handle.write(chunk)

        if in_path.stat().st_size == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="File yang diunggah kosong.")

        clean_out_name = default_output_path(safe_name, preset_name=preset, output_dir=job_dir).name
        out_path = job_dir / clean_out_name
        wav_path = (job_dir / f"{Path(safe_name).stem}_jernih.wav") if save_extra_wav else None
        preview_dir = (job_dir / "previews") if generate_previews else None

        record = JobRecord(
            job_id=job_id,
            filename=safe_name,
            preset=preset,
            device_mode=device_mode,
            job_dir=job_dir,
            input_path=in_path,
            output_path=out_path,
            wav_path=wav_path,
            preview_dir=preview_dir,
        )
        with jobs_lock:
            jobs[job_id] = record

        executor.submit(_run_job, job_id, effective_overrides, worker_limit)
        return record.to_api_dict()

    @application.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job tidak ditemukan")
            return job.to_api_dict()

    @application.get("/api/jobs/{job_id}/media/{kind}")
    def get_job_media(job_id: str, kind: str) -> FileResponse:
        with jobs_lock:
            job = jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job tidak ditemukan")
            if job.status != "completed":
                raise HTTPException(status_code=409, detail="Pemrosesan job belum selesai")

        path_map: dict[str, tuple[Path | None, str | None]] = {
            "output": (job.output_path, job.output_path.name),
            "output_wav": (job.wav_path, job.wav_path.name if job.wav_path else None),
            "before_audio": ((job.preview_dir / "before.m4a") if job.preview_dir else None, None),
            "after_audio": ((job.preview_dir / "after.m4a") if job.preview_dir else None, None),
            "video_preview": ((job.preview_dir / "preview_video.mp4") if job.preview_dir else None, None),
        }
        if kind not in path_map:
            raise HTTPException(status_code=404, detail="Jenis media tidak dikenal")

        target_path, download_name = path_map[kind]
        if target_path is None or not target_path.exists():
            raise HTTPException(status_code=404, detail="File media tidak tersedia")

        if download_name:
            return FileResponse(path=str(target_path), filename=download_name)
        return FileResponse(path=str(target_path))

    @application.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, str]:
        with jobs_lock:
            job = jobs.pop(job_id, None)
        if not job:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan")
        shutil.rmtree(job.job_dir, ignore_errors=True)
        return {"status": "deleted", "job_id": job_id}

    return application


app = create_app()
