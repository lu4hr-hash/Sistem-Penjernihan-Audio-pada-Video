"""API & Web Studio integration tests using FastAPI TestClient."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from voice_clarifier.web.app import create_app


def test_web_studio_end_to_end(noisy_video_mp4: Path, tmp_path: Path) -> None:
    app = create_app(jobs_dir=tmp_path / "jobs")
    client = TestClient(app)

    # Index HTML & health & presets
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Voice Clarifier Studio" in r_idx.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["ffmpeg_available"] is True

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) == 5

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    sys_data = r_sys.json()
    for key in ("os", "ram", "cpu", "storage", "gpu", "recommended_mode", "choices"):
        assert key in sys_data
    assert sys_data["ram"]["total_gb"] > 0
    assert sys_data["cpu"]["logical_cores"] >= 1

    # Invalid extension check
    r_bad = client.post(
        "/api/jobs",
        files={"file": ("malware.exe", b"1234", "application/octet-stream")},
        data={"preset": "podcast"},
    )
    assert r_bad.status_code == 400

    # Valid upload & processing
    with noisy_video_mp4.open("rb") as fh:
        r_post = client.post(
            "/api/jobs",
            files={"file": (noisy_video_mp4.name, fh, "video/mp4")},
            data={
                "preset": "heavy_noise",
                "overrides_json": json.dumps({"denoise_strength": 0.78, "target_lufs": -14.0}),
            },
        )
    assert r_post.status_code == 200
    job_id = r_post.json()["job_id"]

    # Poll until completed
    job_data = None
    for _ in range(90):
        r_poll = client.get(f"/api/jobs/{job_id}")
        assert r_poll.status_code == 200
        job_data = r_poll.json()
        if job_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.2)

    assert job_data is not None
    assert job_data["status"] == "completed", f"Job failed: {job_data.get('error')}"
    assert job_data["result"]["snr_improvement_db"] > 2.0

    # Check all streaming/download endpoints
    for media_kind in ("output", "output_wav", "before_audio", "after_audio", "video_preview"):
        r_media = client.get(job_data["urls"][media_kind])
        assert r_media.status_code == 200
        assert len(r_media.content) > 100

    # Cleanup
    r_del = client.delete(f"/api/jobs/{job_id}")
    assert r_del.status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404

    # Eco device-mode upload (no extra WAV copy to save storage)
    with noisy_video_mp4.open("rb") as fh:
        r_eco = client.post(
            "/api/jobs",
            files={"file": (noisy_video_mp4.name, fh, "video/mp4")},
            data={
                "preset": "podcast",
                "device_mode": "eco",
                "device_options_json": json.dumps({"save_extra_wav": False, "generate_previews": True, "sample_rate": 44100}),
            },
        )
    assert r_eco.status_code == 200
    eco_id = r_eco.json()["job_id"]
    eco_data = None
    for _ in range(90):
        eco_data = client.get(f"/api/jobs/{eco_id}").json()
        if eco_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.2)
    assert eco_data is not None and eco_data["status"] == "completed"
    assert eco_data["urls"]["output_wav"] is None
    assert client.get(eco_data["urls"]["output"]).status_code == 200
