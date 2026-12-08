/* Voice Clarifier Studio Frontend Controller (with Device Profiler & Adaptive Choices) */

const state = {
  presets: [],
  selectedPreset: "podcast",
  customModified: false,
  systemProfile: null,
  selectedDeviceMode: "auto", // auto | eco | balanced | turbo | custom
  deviceCustomModified: false,
  queue: [], // { localId, file, jobId, status, stage, progress, error, data }
  activeLocalId: null,
  abMode: "after", // "before" | "after"
  isPlaying: false,
  isSeeking: false,
  pollTimer: null,
};

const els = {
  ffmpegBadge: document.getElementById("ffmpegStatusBadge"),
  deviceTierBadge: document.getElementById("deviceTierBadge"),
  devOsName: document.getElementById("devOsName"),
  devOsSub: document.getElementById("devOsSub"),
  devRamVal: document.getElementById("devRamVal"),
  devRamBar: document.getElementById("devRamBar"),
  devRamSub: document.getElementById("devRamSub"),
  devCpuVal: document.getElementById("devCpuVal"),
  devCpuSub: document.getElementById("devCpuSub"),
  devStorageVal: document.getElementById("devStorageVal"),
  devStorageBar: document.getElementById("devStorageBar"),
  devStorageSub: document.getElementById("devStorageSub"),
  devGpuVal: document.getElementById("devGpuVal"),
  devGpuSub: document.getElementById("devGpuSub"),
  refreshSystemBtn: document.getElementById("refreshSystemBtn"),
  deviceRecBanner: document.getElementById("deviceRecBanner"),
  deviceRecPill: document.getElementById("deviceRecPill"),
  deviceRecText: document.getElementById("deviceRecText"),
  deviceWarnBanner: document.getElementById("deviceWarnBanner"),

  deviceModeGrid: document.getElementById("deviceModeGrid"),
  deviceCustomBadge: document.getElementById("deviceCustomBadge"),
  devWorkers: document.getElementById("devWorkers"),
  devSampleRate: document.getElementById("devSampleRate"),
  devChunkSec: document.getElementById("devChunkSec"),
  devVideoEncoder: document.getElementById("devVideoEncoder"),
  devBitrate: document.getElementById("devBitrate"),
  devSaveWav: document.getElementById("devSaveWav"),
  devGenPreview: document.getElementById("devGenPreview"),

  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  queueSection: document.getElementById("queueSection"),
  queueCount: document.getElementById("queueCount"),
  queueList: document.getElementById("queueList"),
  clearQueueBtn: document.getElementById("clearQueueBtn"),
  presetGrid: document.getElementById("presetGrid"),
  customBadge: document.getElementById("customBadge"),
  processBtn: document.getElementById("processBtn"),
  processBtnLabel: document.getElementById("processBtnLabel"),

  ctrlDenoise: document.getElementById("ctrlDenoise"),
  ctrlDereverb: document.getElementById("ctrlDereverb"),
  ctrlClarity: document.getElementById("ctrlClarity"),
  ctrlPresence: document.getElementById("ctrlPresence"),
  ctrlHighpass: document.getElementById("ctrlHighpass"),
  ctrlDeesser: document.getElementById("ctrlDeesser"),
  ctrlLeveling: document.getElementById("ctrlLeveling"),
  ctrlLufs: document.getElementById("ctrlLufs"),
  ctrlHum: document.getElementById("ctrlHum"),

  valDenoise: document.getElementById("valDenoise"),
  valDereverb: document.getElementById("valDereverb"),
  valClarity: document.getElementById("valClarity"),
  valPresence: document.getElementById("valPresence"),
  valHighpass: document.getElementById("valHighpass"),
  valDeesser: document.getElementById("valDeesser"),
  valLeveling: document.getElementById("valLeveling"),
  valLufs: document.getElementById("valLufs"),

  emptyStage: document.getElementById("emptyStage"),
  processingStage: document.getElementById("processingStage"),
  errorStage: document.getElementById("errorStage"),
  resultStage: document.getElementById("resultStage"),

  procFilename: document.getElementById("procFilename"),
  procStageText: document.getElementById("procStageText"),
  procProgressFill: document.getElementById("procProgressFill"),
  procPresetLabel: document.getElementById("procPresetLabel"),
  procPercent: document.getElementById("procPercent"),
  errorMessage: document.getElementById("errorMessage"),

  resultFilename: document.getElementById("resultFilename"),
  resultMediaMeta: document.getElementById("resultMediaMeta"),
  downloadVideoBtn: document.getElementById("downloadVideoBtn"),
  downloadWavBtn: document.getElementById("downloadWavBtn"),

  abPlayerCard: document.getElementById("abPlayerCard"),
  previewSkippedNote: document.getElementById("previewSkippedNote"),
  btnModeBefore: document.getElementById("btnModeBefore"),
  btnModeAfter: document.getElementById("btnModeAfter"),
  previewVideo: document.getElementById("previewVideo"),
  audioOnlyBanner: document.getElementById("audioOnlyBanner"),
  abOverlayTag: document.getElementById("abOverlayTag"),
  playPauseBtn: document.getElementById("playPauseBtn"),
  timeDisplay: document.getElementById("timeDisplay"),
  seekBar: document.getElementById("seekBar"),
  volumeBar: document.getElementById("volumeBar"),
  audioBefore: document.getElementById("audioBefore"),
  audioAfter: document.getElementById("audioAfter"),

  metricSnrGain: document.getElementById("metricSnrGain"),
  metricSnrSub: document.getElementById("metricSnrSub"),
  metricNoiseDrop: document.getElementById("metricNoiseDrop"),
  metricNoiseSub: document.getElementById("metricNoiseSub"),
  metricClarity: document.getElementById("metricClarity"),
  metricClaritySub: document.getElementById("metricClaritySub"),
  metricLoudness: document.getElementById("metricLoudness"),
  metricHumSub: document.getElementById("metricHumSub"),

  waveformCanvas: document.getElementById("waveformCanvas"),
  spectrumCanvas: document.getElementById("spectrumCanvas"),
};

function fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00";
  const s = Math.floor(sec);
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function fmtSize(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(1)} ${units[idx]}`;
}

async function loadSystemProfile() {
  try {
    const prof = await fetch("/api/system").then((r) => r.json());
    state.systemProfile = prof;
    renderSystemProfile(prof);
  } catch (err) {
    console.error("Failed loading system profile", err);
    els.deviceTierBadge.textContent = "Profil Perangkat Gagal";
  }
}

function renderSystemProfile(prof) {
  const tierLabels = {
    eco: "Perangkat Hemat / Ringan",
    balanced: "Perangkat Menengah (Seimbang)",
    high_performance: "Perangkat Performa Tinggi",
  };
  els.deviceTierBadge.textContent = tierLabels[prof.device_tier] || "Perangkat Terdeteksi";

  // 1. OS
  els.devOsName.textContent = `${prof.os.name} (${prof.os.architecture})`;
  els.devOsSub.textContent = `${prof.os.hostname} • Build ${prof.os.version}`;

  // 2. RAM
  els.devRamVal.textContent = `${prof.ram.available_gb.toFixed(1)} / ${prof.ram.total_gb.toFixed(1)} GB Bebas`;
  els.devRamBar.style.width = `${Math.min(100, prof.ram.usage_percent)}%`;
  els.devRamBar.className = `mini-bar-fill ${prof.ram.usage_percent > 85 ? "crit" : prof.ram.usage_percent > 72 ? "warn" : ""}`;
  els.devRamSub.textContent = `Terpakai ${prof.ram.used_gb.toFixed(1)} GB (${prof.ram.usage_percent}%)`;

  // 3. CPU
  els.devCpuVal.textContent = prof.cpu.model;
  els.devCpuVal.title = prof.cpu.model;
  const coresStr = prof.cpu.physical_cores ? `${prof.cpu.physical_cores} Core / ` : "";
  const mhzStr = prof.cpu.max_freq_mhz ? ` • ${prof.cpu.max_freq_mhz} MHz` : "";
  els.devCpuSub.textContent = `${coresStr}${prof.cpu.logical_cores} Thread${mhzStr}`;

  // 4. Storage
  const st = prof.storage;
  els.devStorageVal.textContent = `${st.workspace_mount} ${st.workspace_free_gb.toFixed(1)} / ${st.workspace_total_gb.toFixed(1)} GB Bebas`;
  els.devStorageBar.style.width = `${Math.min(100, st.workspace_usage_percent)}%`;
  els.devStorageBar.className = `mini-bar-fill ${st.workspace_usage_percent > 90 ? "crit" : st.workspace_usage_percent > 80 ? "warn" : ""}`;
  const allDrives = (st.drives || []).map((d) => `${d.mount} ${d.free_gb.toFixed(0)}GB`).join(" • ");
  els.devStorageSub.textContent = `Terpakai ${st.workspace_usage_percent}% • Drive: ${allDrives}`;
  els.devStorageSub.title = allDrives;

  // 5. GPU
  els.devGpuVal.textContent = prof.gpu.primary_name;
  els.devGpuVal.title = prof.gpu.primary_name;
  els.devGpuSub.textContent = prof.gpu.backend_label;

  // Recommendation & Warnings
  els.deviceRecBanner.hidden = false;
  els.deviceRecPill.textContent = `Rekomendasi: ${prof.recommended_mode.toUpperCase()}`;
  els.deviceRecText.textContent = prof.recommendation_summary;

  if (prof.warnings && prof.warnings.length > 0) {
    els.deviceWarnBanner.hidden = false;
    els.deviceWarnBanner.textContent = prof.warnings.join(" | ");
  } else {
    els.deviceWarnBanner.hidden = true;
  }

  // Populate Video Encoder options dynamically based on actually working encoders
  const prevEnc = els.devVideoEncoder.value;
  els.devVideoEncoder.innerHTML = `<option value="auto">Otomatis (${prof.gpu.preferred_gpu_encoder || "libx264"})</option>`;
  for (const enc of prof.gpu.working_video_encoders || ["libx264"]) {
    const label = enc === "libx264" ? "CPU Software (libx264)" : `GPU Hardware (${enc})`;
    const opt = document.createElement("option");
    opt.value = enc;
    opt.textContent = label;
    els.devVideoEncoder.appendChild(opt);
  }
  if (Array.from(els.devVideoEncoder.options).some((o) => o.value === prevEnc)) {
    els.devVideoEncoder.value = prevEnc;
  }

  renderDeviceModes();
  if (!state.deviceCustomModified) {
    applyDeviceModeToControls(state.selectedDeviceMode);
  }
}

function renderDeviceModes() {
  const prof = state.systemProfile;
  if (!prof) return;
  els.deviceModeGrid.innerHTML = "";

  const cards = [
    {
      id: "auto",
      name: `Otomatis (${prof.recommended_mode.toUpperCase()})`,
      tagline: "Mengikuti profil terbaik hasil deteksi perangkat Anda",
      recommended: false,
    },
    ...(prof.choices || []),
  ];

  for (const c of cards) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `device-mode-card ${c.id === state.selectedDeviceMode ? "selected" : ""}`;
    btn.innerHTML = `
      <div class="mode-head">
        <strong>${c.name}</strong>
        ${c.recommended ? '<span class="mode-rec-tag">Cocok Untuk Perangkat Ini</span>' : ""}
      </div>
      <div class="preset-tagline">${c.tagline}</div>
    `;
    btn.addEventListener("click", () => {
      state.selectedDeviceMode = c.id;
      state.deviceCustomModified = false;
      els.deviceCustomBadge.hidden = true;
      renderDeviceModes();
      applyDeviceModeToControls(c.id);
    });
    els.deviceModeGrid.appendChild(btn);
  }
}

function applyDeviceModeToControls(modeId) {
  const prof = state.systemProfile;
  if (!prof) return;
  const resolvedId = modeId === "auto" ? prof.recommended_mode : modeId;
  const choice = (prof.choices || []).find((c) => c.id === resolvedId) || prof.choices?.[1];
  if (!choice) return;

  els.devWorkers.value = String(Math.min(4, Math.max(1, choice.parallel_workers)));
  els.devSampleRate.value = String(choice.sample_rate);
  els.devChunkSec.value = String(Math.round(choice.chunk_duration_sec));
  els.devVideoEncoder.value = modeId === "auto" ? "auto" : choice.video_encoder;
  els.devBitrate.value = choice.audio_bitrate;
  els.devSaveWav.checked = Boolean(choice.save_extra_wav);
  els.devGenPreview.checked = Boolean(choice.generate_previews);
}

function collectDeviceOptions() {
  return {
    parallel_workers: Number(els.devWorkers.value),
    sample_rate: Number(els.devSampleRate.value),
    chunk_duration_sec: Number(els.devChunkSec.value),
    video_encoder: els.devVideoEncoder.value,
    audio_bitrate: els.devBitrate.value,
    save_extra_wav: Boolean(els.devSaveWav.checked),
    generate_previews: Boolean(els.devGenPreview.checked),
  };
}

async function init() {
  try {
    const h = await fetch("/api/health").then((r) => r.json());
    if (h.ffmpeg_available) {
      els.ffmpegBadge.textContent = "FFmpeg Siap";
      els.ffmpegBadge.className = "badge badge-ok";
    } else {
      els.ffmpegBadge.textContent = "FFmpeg Tidak Ditemukan";
      els.ffmpegBadge.className = "badge badge-err";
    }
  } catch {
    els.ffmpegBadge.textContent = "Server Offline";
    els.ffmpegBadge.className = "badge badge-err";
  }

  await loadSystemProfile();

  try {
    const data = await fetch("/api/presets").then((r) => r.json());
    state.presets = data.presets || [];
    renderPresets();
    applyPresetToSliders(state.selectedPreset);
  } catch (err) {
    console.error("Failed loading presets", err);
  }

  bindEvents();
}

function renderPresets() {
  els.presetGrid.innerHTML = "";
  for (const p of state.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `preset-card ${p.id === state.selectedPreset ? "selected" : ""}`;
    btn.innerHTML = `
      <div class="preset-card-top">
        <strong>${p.name}</strong>
      </div>
      <div class="preset-tagline">${p.tagline}</div>
      <div class="preset-desc">${p.description}</div>
    `;
    btn.addEventListener("click", () => {
      state.selectedPreset = p.id;
      state.customModified = false;
      els.customBadge.hidden = true;
      renderPresets();
      applyPresetToSliders(p.id);
    });
    els.presetGrid.appendChild(btn);
  }
}

function applyPresetToSliders(presetId) {
  const found = state.presets.find((p) => p.id === presetId);
  if (!found) return;
  const c = found.config;
  els.ctrlDenoise.value = Math.round(c.denoise_strength * 100);
  els.ctrlDereverb.value = Math.round(c.dereverb_strength * 100);
  els.ctrlClarity.value = Math.round(c.clarity_boost * 100);
  els.ctrlPresence.value = c.presence_db;
  els.ctrlHighpass.value = c.highpass_hz;
  els.ctrlDeesser.value = Math.round(c.deesser_intensity * 100);
  els.ctrlLeveling.value = Math.round(c.speech_leveling * 100);
  els.ctrlLufs.value = c.target_lufs;
  els.ctrlHum.value = !c.hum_removal ? "off" : c.hum_freq_hz === 50 ? "50" : c.hum_freq_hz === 60 ? "60" : "auto";
  updateSliderLabels();
}

function updateSliderLabels() {
  els.valDenoise.textContent = `${els.ctrlDenoise.value}%`;
  els.valDereverb.textContent = `${els.ctrlDereverb.value}%`;
  els.valClarity.textContent = `${els.ctrlClarity.value}%`;
  els.valPresence.textContent = `+${Number(els.ctrlPresence.value).toFixed(1)} dB`;
  els.valHighpass.textContent = Number(els.ctrlHighpass.value) === 0 ? "Off" : `${els.ctrlHighpass.value} Hz`;
  els.valDeesser.textContent = `${els.ctrlDeesser.value}%`;
  els.valLeveling.textContent = `${els.ctrlLeveling.value}%`;
  els.valLufs.textContent = `${Number(els.ctrlLufs.value).toFixed(1)} LUFS`;
}

function collectOverrides() {
  const humVal = els.ctrlHum.value;
  return {
    denoise_strength: Number(els.ctrlDenoise.value) / 100,
    dereverb_strength: Number(els.ctrlDereverb.value) / 100,
    clarity_boost: Number(els.ctrlClarity.value) / 100,
    presence_db: Number(els.ctrlPresence.value),
    highpass_hz: Number(els.ctrlHighpass.value),
    deesser_intensity: Number(els.ctrlDeesser.value) / 100,
    speech_leveling: Number(els.ctrlLeveling.value) / 100,
    target_lufs: Number(els.ctrlLufs.value),
    hum_removal: humVal !== "off",
    hum_freq_hz: humVal === "50" ? 50.0 : humVal === "60" ? 60.0 : 0.0,
  };
}

function addFilesToQueue(fileList) {
  const items = Array.from(fileList || []);
  if (!items.length) return;
  for (const file of items) {
    const localId = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    state.queue.push({
      localId,
      file,
      jobId: null,
      status: "ready",
      stage: "Siap diproses",
      progress: 0,
      error: null,
      data: null,
    });
    if (!state.activeLocalId) {
      state.activeLocalId = localId;
    }
  }
  renderQueue();
  updateProcessButton();
}

function renderQueue() {
  els.queueCount.textContent = String(state.queue.length);
  els.queueSection.hidden = state.queue.length === 0;
  els.queueList.innerHTML = "";

  for (const item of state.queue) {
    const li = document.createElement("li");
    li.className = `queue-item ${item.localId === state.activeLocalId ? "active" : ""}`;

    const statusText =
      item.status === "ready"
        ? fmtSize(item.file.size)
        : item.status === "completed"
        ? "Selesai"
        : item.status === "failed"
        ? "Gagal"
        : `${Math.round((item.progress || 0) * 100)}%`;

    li.innerHTML = `
      <span class="queue-name" title="${item.file.name}">${item.file.name}</span>
      <span class="queue-status ${item.status}">${statusText}</span>
      <button type="button" class="queue-remove" title="Hapus">×</button>
    `;

    li.addEventListener("click", (e) => {
      if (e.target.closest(".queue-remove")) {
        removeQueueItem(item.localId);
        return;
      }
      state.activeLocalId = item.localId;
      renderQueue();
      renderActiveStage();
    });

    els.queueList.appendChild(li);
  }
}

function removeQueueItem(localId) {
  const idx = state.queue.findIndex((q) => q.localId === localId);
  if (idx === -1) return;
  const item = state.queue[idx];
  if (item.jobId) {
    fetch(`/api/jobs/${item.jobId}`, { method: "DELETE" }).catch(() => {});
  }
  state.queue.splice(idx, 1);
  if (state.activeLocalId === localId) {
    state.activeLocalId = state.queue[0]?.localId || null;
  }
  renderQueue();
  updateProcessButton();
  renderActiveStage();
}

function updateProcessButton() {
  const pendingCount = state.queue.filter((q) => q.status === "ready" || q.status === "failed").length;
  if (state.queue.length === 0) {
    els.processBtn.disabled = true;
    els.processBtnLabel.textContent = "Pilih File Video / Audio Terlebih Dahulu";
  } else if (pendingCount === 0) {
    const anyWorking = state.queue.some((q) => q.status === "queued" || q.status === "processing");
    els.processBtn.disabled = anyWorking;
    els.processBtnLabel.textContent = anyWorking
      ? "Sedang Memproses..."
      : "Proses Ulang Dengan Pengaturan Saat Ini";
  } else {
    els.processBtn.disabled = false;
    els.processBtnLabel.textContent =
      pendingCount === 1
        ? "Jernihkan Audio Video Sekarang"
        : `Jernihkan ${pendingCount} File Sekarang`;
  }
}

async function startProcessingQueue() {
  const overrides = state.customModified ? collectOverrides() : {};
  const overridesJson = JSON.stringify(overrides);
  const deviceOptsJson = JSON.stringify(collectDeviceOptions());

  let targets = state.queue.filter((q) => q.status === "ready" || q.status === "failed");
  if (targets.length === 0 && state.queue.length > 0) {
    targets = state.queue;
  }

  for (const item of targets) {
    item.status = "queued";
    item.stage = "Mengunggah file ke studio...";
    item.progress = 0.02;
    item.error = null;
    item.data = null;
  }
  renderQueue();
  updateProcessButton();
  renderActiveStage();

  for (const item of targets) {
    const fd = new FormData();
    fd.append("file", item.file);
    fd.append("preset", state.selectedPreset);
    fd.append("overrides_json", overridesJson);
    fd.append("device_mode", state.deviceCustomModified ? "custom" : state.selectedDeviceMode);
    fd.append("device_options_json", deviceOptsJson);

    try {
      const resp = await fetch("/api/jobs", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        item.status = "failed";
        item.error = data.detail || "Gagal mengunggah file";
      } else {
        item.jobId = data.job_id;
        item.status = data.status;
        item.stage = data.stage;
        item.progress = data.progress;
      }
    } catch (err) {
      item.status = "failed";
      item.error = String(err);
    }
    renderQueue();
    renderActiveStage();
  }

  ensurePolling();
}

function ensurePolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    const activeJobs = state.queue.filter(
      (q) => q.jobId && (q.status === "queued" || q.status === "processing")
    );
    if (activeJobs.length === 0) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      updateProcessButton();
      loadSystemProfile();
      return;
    }

    for (const item of activeJobs) {
      try {
        const resp = await fetch(`/api/jobs/${item.jobId}`);
        if (!resp.ok) continue;
        const data = await resp.json();
        item.status = data.status;
        item.stage = data.stage;
        item.progress = data.progress;
        item.error = data.error;
        if (data.status === "completed") {
          item.data = data;
        }
      } catch {
        // Ignore transient poll errors
      }
    }
    renderQueue();
    renderActiveStage();
    updateProcessButton();
  }, 600);
}

function renderActiveStage() {
  const item = state.queue.find((q) => q.localId === state.activeLocalId);
  stopMediaPlayback();

  if (!item || item.status === "ready") {
    els.emptyStage.hidden = false;
    els.processingStage.hidden = true;
    els.errorStage.hidden = true;
    els.resultStage.hidden = true;
    return;
  }

  if (item.status === "queued" || item.status === "processing") {
    els.emptyStage.hidden = true;
    els.processingStage.hidden = false;
    els.errorStage.hidden = true;
    els.resultStage.hidden = true;

    els.procFilename.textContent = item.file.name;
    els.procStageText.textContent = item.stage || "Memproses...";
    const pct = Math.round((item.progress || 0) * 100);
    els.procProgressFill.style.width = `${pct}%`;
    els.procPercent.textContent = `${pct}%`;
    els.procPresetLabel.textContent = `Preset: ${state.selectedPreset} • Mode: ${state.selectedDeviceMode}`;
    return;
  }

  if (item.status === "failed") {
    els.emptyStage.hidden = true;
    els.processingStage.hidden = true;
    els.errorStage.hidden = false;
    els.resultStage.hidden = true;
    els.errorMessage.textContent = item.error || "Terjadi kesalahan tidak diketahui.";
    return;
  }

  if (item.status === "completed" && item.data) {
    els.emptyStage.hidden = true;
    els.processingStage.hidden = true;
    els.errorStage.hidden = true;
    els.resultStage.hidden = false;
    populateResultStage(item.data);
  }
}

function populateResultStage(jobData) {
  const res = jobData.result;
  const info = res.media_info;
  const urls = jobData.urls;

  els.resultFilename.textContent = info.filename;
  const parts = [`Durasi ${fmtTime(res.duration_sec)}`, `Proses ${res.processing_time_sec}s`];
  if (info.has_video && info.width && info.height) {
    parts.push(`${info.width}×${info.height} (${info.video_codec || "video"} lossless copy)`);
  }
  if (info.audio_sample_rate) {
    parts.push(`${Math.round(info.audio_sample_rate / 1000)} kHz`);
  }
  els.resultMediaMeta.textContent = parts.join(" • ");

  els.downloadVideoBtn.href = urls.output;
  els.downloadVideoBtn.textContent = info.has_video ? "Unduh Video Jernih" : "Unduh Audio Hasil";
  if (urls.output_wav) {
    els.downloadWavBtn.hidden = false;
    els.downloadWavBtn.href = urls.output_wav;
  } else {
    els.downloadWavBtn.hidden = true;
  }

  if (urls.before_audio && urls.after_audio) {
    els.abPlayerCard.hidden = false;
    els.previewSkippedNote.hidden = true;

    if (urls.video_preview) {
      els.previewVideo.hidden = false;
      els.audioOnlyBanner.hidden = true;
      els.previewVideo.src = urls.video_preview;
      els.previewVideo.load();
    } else {
      els.previewVideo.hidden = true;
      els.previewVideo.removeAttribute("src");
      els.audioOnlyBanner.hidden = false;
    }

    els.audioBefore.src = urls.before_audio;
    els.audioAfter.src = urls.after_audio;
    els.audioBefore.load();
    els.audioAfter.load();
    els.seekBar.max = Math.max(0.1, res.duration_sec);
    els.seekBar.value = 0;
    els.timeDisplay.textContent = `00:00 / ${fmtTime(res.duration_sec)}`;
    setABMode("after");
  } else {
    els.abPlayerCard.hidden = true;
    els.previewSkippedNote.hidden = false;
  }

  // Metrics Cards
  const snrSign = res.snr_improvement_db >= 0 ? "+" : "";
  els.metricSnrGain.textContent = `${snrSign}${res.snr_improvement_db.toFixed(1)} dB`;
  els.metricSnrSub.textContent = `Asli ${res.before_metrics.estimated_snr_db.toFixed(1)} dB → ${res.after_metrics.estimated_snr_db.toFixed(1)} dB`;

  els.metricNoiseDrop.textContent = `${res.noise_reduction_db >= 0 ? "-" : "+"}${Math.abs(res.noise_reduction_db).toFixed(1)} dB`;
  els.metricNoiseSub.textContent = `Noise floor awal ${res.before_metrics.noise_floor_dbfs.toFixed(1)} dBFS`;

  const clarSign = res.clarity_gain_pct >= 0 ? "+" : "";
  els.metricClarity.textContent = `${clarSign}${res.clarity_gain_pct.toFixed(0)}%`;
  els.metricClaritySub.textContent = `Indeks ${res.before_metrics.clarity_index.toFixed(1)} → ${res.after_metrics.clarity_index.toFixed(1)} dB`;

  els.metricLoudness.textContent =
    res.measured_lufs !== null ? `${res.measured_lufs.toFixed(1)} LUFS` : `${res.after_metrics.rms_dbfs.toFixed(1)} dBFS`;
  els.metricHumSub.textContent = res.before_metrics.detected_hum_hz
    ? `Dengung ${res.before_metrics.detected_hum_hz} Hz terdeteksi & dihapus`
    : "Tidak ada dengung listrik 50/60 Hz";

  drawWaveform(res.before_metrics.waveform_peaks, res.after_metrics.waveform_peaks, 0);
  drawSpectrum(
    res.before_metrics.spectrum_freqs_hz,
    res.before_metrics.spectrum_db,
    res.after_metrics.spectrum_db
  );
}

function setABMode(mode) {
  state.abMode = mode;
  els.btnModeBefore.classList.toggle("active", mode === "before");
  els.btnModeAfter.classList.toggle("active", mode === "after");

  const vol = Number(els.volumeBar.value);
  els.audioBefore.muted = mode !== "before";
  els.audioAfter.muted = mode !== "after";
  els.audioBefore.volume = vol;
  els.audioAfter.volume = vol;

  els.abOverlayTag.textContent = mode === "before" ? "AUDIO: ASLI (BEFORE)" : "AUDIO: JERNIH (AFTER)";
  els.abOverlayTag.classList.toggle("is-before", mode === "before");
}

function stopMediaPlayback() {
  state.isPlaying = false;
  els.playPauseBtn.textContent = "▶";
  els.previewVideo.pause();
  els.audioBefore.pause();
  els.audioAfter.pause();
}

async function togglePlayPause() {
  if (els.resultStage.hidden || els.abPlayerCard.hidden) return;
  if (state.isPlaying) {
    stopMediaPlayback();
    return;
  }

  const t = Number(els.seekBar.value) || 0;
  if (!els.previewVideo.hidden) els.previewVideo.currentTime = t;
  els.audioBefore.currentTime = t;
  els.audioAfter.currentTime = t;
  setABMode(state.abMode);

  try {
    const plays = [els.audioBefore.play(), els.audioAfter.play()];
    if (!els.previewVideo.hidden) plays.push(els.previewVideo.play());
    await Promise.all(plays);
    state.isPlaying = true;
    els.playPauseBtn.textContent = "❚❚";
  } catch (err) {
    console.warn("Playback error", err);
  }
}

function syncSeek(timeSec) {
  const t = Math.max(0, timeSec);
  if (!els.previewVideo.hidden) els.previewVideo.currentTime = t;
  els.audioBefore.currentTime = t;
  els.audioAfter.currentTime = t;
  els.seekBar.value = t;
}

function drawWaveform(beforePeaks, afterPeaks, playRatio) {
  const canvas = els.waveformCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#1c283b";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  const drawEnv = (peaks, color, alpha) => {
    if (!peaks || !peaks.length) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = color;
    const barW = w / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const amp = Math.max(0.02, peaks[i]) * (h * 0.44);
      ctx.fillRect(i * barW, h / 2 - amp, Math.max(1.2, barW * 0.72), amp * 2);
    }
    ctx.restore();
  };

  drawEnv(beforePeaks, "#f59e0b", 0.42);
  drawEnv(afterPeaks, "#22d3ee", 0.78);

  if (playRatio > 0 && playRatio <= 1) {
    const px = playRatio * w;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}

function drawSpectrum(freqs, beforeDb, afterDb) {
  const canvas = els.spectrumCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!freqs || !freqs.length) return;

  const guideFreqs = [100, 300, 1000, 3000, 8000];
  const minLog = Math.log10(40);
  const maxLog = Math.log10(freqs[freqs.length - 1] || 16000);

  ctx.fillStyle = "#6c7f99";
  ctx.font = "10px Segoe UI, sans-serif";
  ctx.strokeStyle = "#1a2638";
  ctx.lineWidth = 1;

  for (const gf of guideFreqs) {
    const x = ((Math.log10(gf) - minLog) / (maxLog - minLog)) * w;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h - 14);
    ctx.stroke();
    ctx.fillText(gf >= 1000 ? `${gf / 1000}k` : `${gf}`, x + 2, h - 4);
  }

  const minDb = -105;
  const maxDb = -10;
  const plotCurve = (vals, strokeColor) => {
    ctx.beginPath();
    for (let i = 0; i < freqs.length; i++) {
      const x = ((Math.log10(Math.max(40, freqs[i])) - minLog) / (maxLog - minLog)) * w;
      const clamped = Math.max(minDb, Math.min(maxDb, vals[i]));
      const y = h - 18 - ((clamped - minDb) / (maxDb - minDb)) * (h - 26);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2;
    ctx.stroke();
  };

  plotCurve(beforeDb, "rgba(245, 158, 11, 0.78)");
  plotCurve(afterDb, "#22d3ee");
}

function bindEvents() {
  els.refreshSystemBtn.addEventListener("click", loadSystemProfile);

  const devCtrlEls = [
    els.devWorkers,
    els.devSampleRate,
    els.devChunkSec,
    els.devVideoEncoder,
    els.devBitrate,
    els.devSaveWav,
    els.devGenPreview,
  ];
  for (const el of devCtrlEls) {
    el.addEventListener("change", () => {
      state.deviceCustomModified = true;
      els.deviceCustomBadge.hidden = false;
    });
  }

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    addFilesToQueue(e.dataTransfer.files);
  });
  els.fileInput.addEventListener("change", (e) => {
    addFilesToQueue(e.target.files);
    els.fileInput.value = "";
  });

  els.clearQueueBtn.addEventListener("click", () => {
    for (const q of state.queue) {
      if (q.jobId) fetch(`/api/jobs/${q.jobId}`, { method: "DELETE" }).catch(() => {});
    }
    state.queue = [];
    state.activeLocalId = null;
    renderQueue();
    updateProcessButton();
    renderActiveStage();
  });

  const sliderEls = [
    els.ctrlDenoise,
    els.ctrlDereverb,
    els.ctrlClarity,
    els.ctrlPresence,
    els.ctrlHighpass,
    els.ctrlDeesser,
    els.ctrlLeveling,
    els.ctrlLufs,
    els.ctrlHum,
  ];
  for (const el of sliderEls) {
    el.addEventListener("input", () => {
      state.customModified = true;
      els.customBadge.hidden = false;
      updateSliderLabels();
    });
    el.addEventListener("change", () => {
      state.customModified = true;
      els.customBadge.hidden = false;
      updateSliderLabels();
    });
  }

  els.processBtn.addEventListener("click", startProcessingQueue);
  els.btnModeBefore.addEventListener("click", () => setABMode("before"));
  els.btnModeAfter.addEventListener("click", () => setABMode("after"));
  els.playPauseBtn.addEventListener("click", togglePlayPause);

  els.seekBar.addEventListener("input", () => {
    state.isSeeking = true;
    const t = Number(els.seekBar.value);
    const dur = Number(els.seekBar.max) || 0;
    els.timeDisplay.textContent = `${fmtTime(t)} / ${fmtTime(dur)}`;
  });
  els.seekBar.addEventListener("change", () => {
    syncSeek(Number(els.seekBar.value));
    state.isSeeking = false;
  });

  els.volumeBar.addEventListener("input", () => {
    const v = Number(els.volumeBar.value);
    els.audioBefore.volume = v;
    els.audioAfter.volume = v;
  });

  const masterMedia = els.audioAfter;
  masterMedia.addEventListener("timeupdate", () => {
    if (state.isSeeking || !state.isPlaying) return;
    const t = masterMedia.currentTime;
    const dur = masterMedia.duration || Number(els.seekBar.max) || 0;
    els.seekBar.value = t;
    els.timeDisplay.textContent = `${fmtTime(t)} / ${fmtTime(dur)}`;

    if (Math.abs(els.audioBefore.currentTime - t) > 0.08) {
      els.audioBefore.currentTime = t;
    }
    if (!els.previewVideo.hidden && Math.abs(els.previewVideo.currentTime - t) > 0.08) {
      els.previewVideo.currentTime = t;
    }

    const active = state.queue.find((q) => q.localId === state.activeLocalId);
    if (active?.data?.result && dur > 0) {
      const r = active.data.result;
      drawWaveform(r.before_metrics.waveform_peaks, r.after_metrics.waveform_peaks, t / dur);
    }
  });

  masterMedia.addEventListener("ended", () => {
    stopMediaPlayback();
    syncSeek(0);
  });

  document.addEventListener("keydown", (e) => {
    if (els.resultStage.hidden || els.abPlayerCard.hidden) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePlayPause();
    } else if (e.key === "b" || e.key === "B") {
      e.preventDefault();
      setABMode(state.abMode === "after" ? "before" : "after");
    }
  });
}

init();
