const riskLevel = document.getElementById("riskLevel");
const riskScore = document.getElementById("riskScore");
const riskRingArc = document.getElementById("riskRingArc");
const primaryHazardLabel = document.getElementById("primaryHazardLabel");
const xaiConfidenceBadge = document.getElementById("xaiConfidenceBadge");
const xaiDriverChip = document.getElementById("xaiDriverChip");
const xaiRoadChip = document.getElementById("xaiRoadChip");
const xaiSynergyChip = document.getElementById("xaiSynergyChip");
const modeValue = document.getElementById("modeValue");
const modeNote = document.getElementById("modeNote");
const driverStatus = document.getElementById("driverStatus");
const driverNote = document.getElementById("driverNote");
const earValue = document.getElementById("earValue");
const phoneUsageValue = document.getElementById("phoneUsageValue");
const phoneUsageNote = document.getElementById("phoneUsageNote");
const seatbeltValue = document.getElementById("seatbeltValue");
const seatbeltNote = document.getElementById("seatbeltNote");
const laneStatusValue = document.getElementById("laneStatusValue");
const laneStatusNote = document.getElementById("laneStatusNote");
const laneMarkerDot = document.getElementById("laneMarkerDot");
const vehicleCount = document.getElementById("vehicleCount");
const trafficLevel = document.getElementById("trafficLevel");
const fpsValue = document.getElementById("fpsValue");
const reasonsList = document.getElementById("reasonsList");
const playbackSection = document.getElementById("playbackSection");
const playbackClockLabel = document.getElementById("playbackClockLabel");
const playbackSeekSlider = document.getElementById("playbackSeekSlider");
const loopToggleBtn = document.getElementById("loopToggleBtn");
const replayBtn = document.getElementById("replayBtn");
const fastScanBtn = document.getElementById("fastScanBtn");
const fastScanResults = document.getElementById("fastScanResults");
const fastScanSummary = document.getElementById("fastScanSummary");
const fastScanChips = document.getElementById("fastScanChips");
const insideFileName = document.getElementById("insideFileName");
const outsideFileName = document.getElementById("outsideFileName");
const insideProgressLabel = document.getElementById("insideProgressLabel");
const outsideProgressLabel = document.getElementById("outsideProgressLabel");
const insideProgressBar = document.getElementById("insideProgressBar");
const outsideProgressBar = document.getElementById("outsideProgressBar");
const insideStreamBadge = document.getElementById("insideStreamBadge");
const outsideStreamBadge = document.getElementById("outsideStreamBadge");
const insideHealth = document.getElementById("insideHealth");
const outsideHealth = document.getElementById("outsideHealth");
const eventsList = document.getElementById("eventsList");
const validationPanel = document.getElementById("validationPanel");
const insideValidationSummary = document.getElementById("insideValidationSummary");
const outsideValidationSummary = document.getElementById("outsideValidationSummary");
const insideValidationMeta = document.getElementById("insideValidationMeta");
const outsideValidationMeta = document.getElementById("outsideValidationMeta");
const validationWarnings = document.getElementById("validationWarnings");

const headPoseValue = document.getElementById("headPoseValue");
const headPoseNote = document.getElementById("headPoseNote");
const perclosValue = document.getElementById("perclosValue");
const perclosBarFill = document.getElementById("perclosBarFill");
const speedEstimateValue = document.getElementById("speedEstimateValue");
const aggressiveRiskValue = document.getElementById("aggressiveRiskValue");
const aggressiveRiskNote = document.getElementById("aggressiveRiskNote");
const ttcValue = document.getElementById("ttcValue");
const ttcNote = document.getElementById("ttcNote");
const envWeatherValue = document.getElementById("envWeatherValue");
const signalHeadValue = document.getElementById("signalHeadValue");
const trafficSignalValue = document.getElementById("trafficSignalValue");

const themeToggleBtn = document.getElementById("themeToggleBtn");
const voiceToggleBtn = document.getElementById("voiceToggleBtn");
const tuningToggleBtn = document.getElementById("tuningToggleBtn");
const tuningDrawer = document.getElementById("tuningDrawer");
const runtimeDeviceBadge = document.getElementById("runtimeDeviceBadge");
const yoloConfSlider = document.getElementById("yoloConfSlider");
const yoloConfVal = document.getElementById("yoloConfVal");
const earThreshSlider = document.getElementById("earThreshSlider");
const earThreshVal = document.getElementById("earThreshVal");
const snapshotsToggle = document.getElementById("snapshotsToggle");
const calibrateGazeBtn = document.getElementById("calibrateGazeBtn");

const liveModeBtn = document.getElementById("liveModeBtn");
const recordedModeBtn = document.getElementById("recordedModeBtn");
const liveCameraTools = document.getElementById("liveCameraTools");
const detectCamerasBtn = document.getElementById("detectCamerasBtn");
const cameraPresetSelect = document.getElementById("cameraPresetSelect");
const recordedLibraryTools = document.getElementById("recordedLibraryTools");
const loadSamplePairBtn = document.getElementById("loadSamplePairBtn");
const insideMediaSelect = document.getElementById("insideMediaSelect");
const outsideMediaSelect = document.getElementById("outsideMediaSelect");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const applyConfigBtn = document.getElementById("applyConfigBtn");
const insideSourceInput = document.getElementById("insideSourceInput");
const outsideSourceInput = document.getElementById("outsideSourceInput");
const insideUploadInput = document.getElementById("insideUploadInput");
const outsideUploadInput = document.getElementById("outsideUploadInput");
const uploadInsideBtn = document.getElementById("uploadInsideBtn");
const uploadOutsideBtn = document.getElementById("uploadOutsideBtn");
const insideDropzone = document.getElementById("insideDropzone");
const outsideDropzone = document.getElementById("outsideDropzone");
const configStatus = document.getElementById("configStatus");
const uploadGrid = document.getElementById("uploadGrid");
const inspectorTabSources = document.getElementById("inspectorTabSources");
const inspectorTabAlerts = document.getElementById("inspectorTabAlerts");
const inspectorSourcesPane = document.getElementById("inspectorSourcesPane");
const inspectorAlertsPane = document.getElementById("inspectorAlertsPane");
const alertsTabCount = document.getElementById("alertsTabCount");

let selectedMode = "live";
let activeMode = "live";
let processingEnabled = false;
let playbackEnded = false;
let hasPendingConfig = false;
let latestValidation = null;
let voiceEnabled = true;
let lastSpokenTime = 0;
let lastSpokenReason = "";
let isSeeking = false;

let monitoringSocket = null;
let lastWsMessageTime = 0;
let lastConfigVersion = -1;
let lastEventsVersion = -1;
let isApplyingConfig = false;
let isFetchingConfig = false;
let mediaLibraryLoaded = false;
let isFetchingMediaLibrary = false;
let lastMediaLibrarySig = "";

// Theme Engine (persisted, Ref A Solstice light default)
function applyTheme(theme) {
  const mode = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", mode);
  localStorage.setItem("dg_theme", mode);
  if (themeToggleBtn) {
    themeToggleBtn.textContent = mode === "dark" ? "Theme: Night" : "Theme: Light";
  }
}

applyTheme(localStorage.getItem("dg_theme") || "light");
if (themeToggleBtn) {
  themeToggleBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  });
}

function speakAlert(text) {
  if (!voiceEnabled || !("speechSynthesis" in window)) return;
  if (navigator.userActivation && !navigator.userActivation.hasBeenActive) return;
  const spokenText = String(text || "").replace(/^\s*\[[^\]]+\]\s*/, "").trim();
  if (!spokenText) return;
  const now = Date.now();
  if (now - lastSpokenTime < 8000 && spokenText === lastSpokenReason) return;
  if (now - lastSpokenTime < 4500) return;

  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(spokenText);
    utterance.rate = 1.05;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;
    window.speechSynthesis.speak(utterance);
    lastSpokenTime = now;
    lastSpokenReason = spokenText;
  } catch (err) {
    console.warn("Voice speech error", err);
  }
}

if (voiceToggleBtn) {
  voiceToggleBtn.addEventListener("click", () => {
    voiceEnabled = !voiceEnabled;
    voiceToggleBtn.textContent = voiceEnabled ? "Voice: On" : "Voice: Off";
    voiceToggleBtn.style.opacity = voiceEnabled ? "1" : "0.65";
  });
}

function setInspectorTab(tab) {
  const isAlerts = tab === "alerts";
  if (inspectorTabSources) {
    inspectorTabSources.classList.toggle("active", !isAlerts);
    inspectorTabSources.setAttribute("aria-selected", String(!isAlerts));
  }
  if (inspectorTabAlerts) {
    inspectorTabAlerts.classList.toggle("active", isAlerts);
    inspectorTabAlerts.setAttribute("aria-selected", String(isAlerts));
  }
  if (inspectorSourcesPane) inspectorSourcesPane.classList.toggle("hidden", isAlerts);
  if (inspectorAlertsPane) inspectorAlertsPane.classList.toggle("hidden", !isAlerts);
}

if (inspectorTabSources) {
  inspectorTabSources.addEventListener("click", () => setInspectorTab("sources"));
}
if (inspectorTabAlerts) {
  inspectorTabAlerts.addEventListener("click", () => setInspectorTab("alerts"));
}

if (tuningToggleBtn && tuningDrawer) {
  tuningToggleBtn.addEventListener("click", () => {
    const isHidden = tuningDrawer.classList.toggle("hidden");
    tuningToggleBtn.classList.toggle("active", !isHidden);
    tuningToggleBtn.setAttribute("aria-expanded", String(!isHidden));
    if (!isHidden) {
      fetchRuntimeSettings().catch(() => {});
    }
  });
}

function safeRiskClass(level) {
  const normalized = String(level || "low").toLowerCase();
  return ["low", "partial", "medium", "high", "critical", "unavailable"].includes(normalized) ? normalized : "low";
}

function setRiskPill(level, scoreValue) {
  const cls = safeRiskClass(level);
  riskLevel.textContent = level;
  riskLevel.className = `pill ${cls}`;
  if (riskRingArc) {
    const numeric = cls === "unavailable" ? 0 : Math.max(0, Math.min(Number(scoreValue || 0), 100));
    const circumference = 163.36;
    riskRingArc.style.strokeDashoffset = String(circumference * (1 - numeric / 100));
    const colorMap = {
      low: "#0D9468",
      partial: "#014BAA",
      medium: "#D97706",
      high: "#DC6803",
      critical: "#DC2626",
      unavailable: "#6C6763",
    };
    riskRingArc.style.stroke = colorMap[cls] || "#014BAA";
  }
  document.querySelectorAll(".video-panel").forEach((panel) => {
    panel.classList.toggle("alert-glow-high", cls === "high");
    panel.classList.toggle("alert-glow-critical", cls === "critical");
  });
}

function setSelectedModeUI(mode) {
  const prevMode = selectedMode;
  selectedMode = mode;
  liveModeBtn.classList.toggle("active", mode === "live");
  recordedModeBtn.classList.toggle("active", mode === "recorded");
  uploadGrid.classList.toggle("hidden", mode !== "recorded");
  if (liveCameraTools) liveCameraTools.classList.toggle("hidden", mode !== "live");
  if (recordedLibraryTools) recordedLibraryTools.classList.toggle("hidden", mode !== "recorded");
  if (mode !== "recorded") {
    validationPanel.classList.add("hidden");
  } else {
    if (latestValidation) renderValidation(latestValidation, mode);
    if (!mediaLibraryLoaded || prevMode !== "recorded") {
      fetchMediaLibrary().catch(() => {});
    }
  }
}

function setActiveModeUI(mode) {
  activeMode = mode;
  if (modeValue) modeValue.textContent = mode === "live" ? "Live" : "Recorded";
  if (modeNote && processingEnabled) {
    modeNote.textContent = mode === "live" ? "Camera sources active" : "Uploaded or local videos active";
  }
  playbackSection.classList.toggle("hidden", mode !== "recorded");
}

function setStreamBadges(mode, enabled) {
  const label = enabled ? (mode === "live" ? "Live" : "Recorded") : "Stopped";
  const className = enabled ? mode : "stopped";

  insideStreamBadge.textContent = label;
  outsideStreamBadge.textContent = label;
  insideStreamBadge.className = `stream-badge ${className}`;
  outsideStreamBadge.className = `stream-badge ${className}`;
}

function setHealthIndicator(element, status) {
  const healthLabel = element.querySelector(".health-label");
  element.className = `stream-health ${status}`;
  if (status === "online") healthLabel.textContent = "Online";
  else if (status === "degraded") healthLabel.textContent = "Degraded";
  else if (status === "paused") healthLabel.textContent = "Paused";
  else if (status === "idle") healthLabel.textContent = "Idle";
  else healthLabel.textContent = "Offline";
}

function setProcessingState(enabled, ended = playbackEnded) {
  processingEnabled = enabled;
  playbackEnded = activeMode === "recorded" ? Boolean(ended) : false;
  const canStart = !enabled || (activeMode === "recorded" && playbackEnded);
  startBtn.disabled = !canStart;
  stopBtn.disabled = !enabled;
  startBtn.style.opacity = canStart ? "1" : "0.55";
  stopBtn.style.opacity = enabled ? "1" : "0.55";
  if (modeNote) {
    modeNote.textContent = enabled
      ? (activeMode === "live"
          ? "Camera sources active"
          : (playbackEnded ? "Playback ended — click Start or Replay" : "Synchronized playback"))
      : "Click Start to begin analysis";
  }
  setStreamBadges(activeMode, enabled);
}

function setStatus(message, isError = false, tone = "info") {
  configStatus.textContent = message;
  configStatus.className = "status-chip";
  if (isError || tone === "error") configStatus.classList.add("error");
  else if (tone === "warn") configStatus.classList.add("warn");
}

function isLiveCameraIndex(value) {
  return /^\d+$/.test(value.trim());
}

function formatClock(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds || 0)));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function renderReasons(reasons) {
  reasonsList.innerHTML = "";
  (reasons || []).forEach((reason) => {
    const item = document.createElement("li");
    const match = typeof reason === "string" ? reason.match(/^\[([^\]]+)\]\s*(.*)$/) : null;
    if (match) {
      const tagText = match[1];
      const bodyText = match[2];
      const tag = document.createElement("span");
      let variant = "xai-tag-neutral";
      if (tagText.includes("Driver")) variant = "xai-tag-driver";
      else if (tagText.includes("Road")) variant = "xai-tag-road";
      else if (tagText.includes("Synergy")) variant = "xai-tag-synergy";
      else if (tagText.includes("Decay")) variant = "xai-tag-decay";
      else if (tagText.includes("Hold")) variant = "xai-tag-hold";
      tag.className = "xai-tag " + variant;
      tag.textContent = "[" + tagText + "]";

      const body = document.createElement("span");
      body.className = "xai-reason-text";
      body.textContent = bodyText;

      item.appendChild(tag);
      item.appendChild(body);
    } else {
      item.textContent = reason;
    }
    reasonsList.appendChild(item);
  });
}

function setXaiChipState(el, value, unavailable) {
  if (!el) return;
  const chip = el.closest(".xai-chip");
  if (unavailable) {
    el.textContent = "—";
    if (chip) chip.classList.remove("is-active", "is-elevated", "is-critical");
    return;
  }
  const num = Number(value || 0);
  el.textContent = "+" + num;
  if (!chip) return;
  chip.classList.remove("is-active", "is-elevated", "is-critical");
  if (num >= 40) chip.classList.add("is-critical");
  else if (num >= 20) chip.classList.add("is-elevated");
  else if (num > 0) chip.classList.add("is-active");
}

function renderXaiAttribution(fused) {
  const unavailable = !fused || fused.level === "Unavailable";
  setXaiChipState(xaiDriverChip, fused?.driver_risk, unavailable);
  setXaiChipState(xaiRoadChip, fused?.road_risk, unavailable);
  setXaiChipState(xaiSynergyChip, fused?.synergy_risk, unavailable);
  if (xaiConfidenceBadge) {
    if (unavailable) {
      xaiConfidenceBadge.textContent = "Confidence —";
    } else {
      const confPct = Math.round(Number(fused.confidence || 0) * 100);
      xaiConfidenceBadge.textContent = "Confidence " + confPct + "%";
    }
  }
}

function renderRecentEvents(events) {
  eventsList.innerHTML = "";
  if (alertsTabCount) {
    alertsTabCount.textContent = String((events && events.length) || 0);
  }

  if (!events || !events.length) {
    const item = document.createElement("li");
    item.className = "event-item";
    const strong = document.createElement("strong");
    strong.textContent = "No saved alerts yet";
    const p = document.createElement("p");
    p.textContent = "High and critical incidents will appear here once the system starts logging them.";
    item.append(strong, p);
    eventsList.appendChild(item);
    return;
  }

  events.forEach((event) => {
    const item = document.createElement("li");
    item.className = "event-item";

    const createdAt = new Date(event.created_at);
    const timeLabel = Number.isNaN(createdAt.getTime())
      ? String(event.created_at || "")
      : createdAt.toLocaleString();

    const head = document.createElement("div");
    head.className = "section-head";
    const strong = document.createElement("strong");
    strong.textContent = timeLabel;
    const pill = document.createElement("span");
    pill.className = `pill ${safeRiskClass(event.risk_level)}`;
    pill.textContent = String(event.risk_level || "Low");
    head.append(strong, pill);

    const summaryEl = document.createElement("p");
    summaryEl.textContent = `${event.inside_status || "Unknown"} | ${event.outside_traffic || "Unknown"} traffic`;

    const reasonEl = document.createElement("small");
    reasonEl.textContent = (event.reasons && event.reasons[0]) || "No explanation saved";

    item.append(head, summaryEl, reasonEl);
    eventsList.appendChild(item);
  });
}

function normalizeValidation(bundle) {
  return bundle || {
    inside: { scene: "unknown", confidence: 0, summary: "No validation yet", warning: "" },
    outside: { scene: "unknown", confidence: 0, summary: "No validation yet", warning: "" },
    warnings: [],
  };
}

function formatValidationMeta(validation, streamName) {
  if (!validation || !validation.sampled_frames) {
    return streamName === "inside"
      ? "Upload a cabin video to inspect its scene type."
      : "Upload a road video to inspect its scene type.";
  }
  return `Scene: ${validation.scene} | Confidence: ${Number(validation.confidence || 0).toFixed(2)} | Sampled frames: ${validation.sampled_frames}`;
}

function renderValidation(bundle, mode = selectedMode) {
  latestValidation = normalizeValidation(bundle);
  const { inside, outside, warnings } = latestValidation;

  const hasContent = Boolean(
    (inside && inside.sampled_frames) ||
    (outside && outside.sampled_frames) ||
    (warnings && warnings.length),
  );

  if (mode !== "recorded" || !hasContent) {
    validationPanel.classList.add("hidden");
    return;
  }

  validationPanel.classList.remove("hidden");
  insideValidationSummary.textContent = inside.summary || "No validation yet";
  outsideValidationSummary.textContent = outside.summary || "No validation yet";
  insideValidationMeta.textContent = formatValidationMeta(inside, "inside");
  outsideValidationMeta.textContent = formatValidationMeta(outside, "outside");

  validationWarnings.innerHTML = "";
  if (warnings && warnings.length) {
    validationWarnings.classList.remove("hidden");
    warnings.forEach((warning) => {
      const item = document.createElement("li");
      item.textContent = warning;
      validationWarnings.appendChild(item);
    });
  } else {
    validationWarnings.classList.add("hidden");
  }
}

function renderPlayback(playback, mode) {
  if (mode !== "recorded" || !playback) {
    insideFileName.textContent = "No inside video";
    outsideFileName.textContent = "No outside video";
    insideProgressLabel.textContent = "0%";
    outsideProgressLabel.textContent = "0%";
    insideProgressBar.style.width = "0%";
    outsideProgressBar.style.width = "0%";
    if (playbackClockLabel) playbackClockLabel.textContent = "00:00 / 00:00";
    if (playbackEnded) setProcessingState(processingEnabled, false);
    return;
  }
  setProcessingState(processingEnabled, Boolean(playback.ended));

  const insidePct = Number(playback.inside_progress || 0).toFixed(1);
  const outsidePct = Number(playback.outside_progress || 0).toFixed(1);
  insideFileName.textContent = playback.inside_name || "No inside video";
  outsideFileName.textContent = playback.outside_name || "No outside video";
  insideProgressLabel.textContent = `${insidePct}%`;
  outsideProgressLabel.textContent = `${outsidePct}%`;
  insideProgressBar.style.width = `${insidePct}%`;
  outsideProgressBar.style.width = `${outsidePct}%`;

  const dur = Number(playback.duration_sec || 0);
  const pos = Number(playback.position_sec || 0);
  if (playbackClockLabel) {
    playbackClockLabel.textContent = `${formatClock(pos)} / ${formatClock(dur)}`;
  }
  if (playbackSeekSlider && !isSeeking) {
    playbackSeekSlider.max = dur > 0 ? String(dur) : "100";
    playbackSeekSlider.value = dur > 0 ? String(Math.min(pos, dur)) : "0";
  }
  if (loopToggleBtn) {
    const isLoop = Boolean(playback.loop);
    loopToggleBtn.classList.toggle("active", isLoop);
    loopToggleBtn.setAttribute("aria-pressed", String(isLoop));
  }
  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.speed) === Number(playback.speed || 1));
  });
}

function renderStreamHealth(input, inside, outside, health = {}) {
  for (const [name, state, element] of [["inside", inside, insideHealth], ["outside", outside, outsideHealth]]) {
    const quality = health[name] || { status: "unavailable", reason: state.confidence_note || "No frame" };
    const status = !input.enabled ? "idle" : (quality.status === "degraded" ? "degraded" : (state.available ? "online" : "offline"));
    setHealthIndicator(element, status);
    element.title = quality.reason;
    const label = document.getElementById(`${name}Quality`);
    if (label) label.textContent = `${name === "inside" ? "Driver" : "Road"} feed: ${quality.reason}`;
  }
}

function applyStateData(data) {
  if (!data || !data.fused || !data.inside || !data.outside) return;
  const storageWarning = document.getElementById("storageWarning");
  if (storageWarning) {
    storageWarning.hidden = !data.storage || data.storage.ok;
    if (!storageWarning.hidden) storageWarning.textContent = `Incident storage error: ${data.storage.last_error}. Check the server log.`;
  }

  // Spoken voice warnings (P2-FR09)
  if (data.input.enabled) {
    if (data.outside.vru_risk) {
      speakAlert("Warning: Vulnerable road user detected in vehicle path");
    } else if (data.outside.ttc_warning && Number(data.outside.ttc_seconds || 0) > 0) {
      speakAlert(`Collision alert: Time to collision is ${Number(data.outside.ttc_seconds).toFixed(1)} seconds`);
    } else if (data.inside.microsleep_detected) {
      speakAlert("Critical Warning: Microsleep episode detected! Wake up!");
    } else if (data.fused.level === "Critical") {
      const topReason = (data.fused.reasons && data.fused.reasons[0]) || "Critical collision or fatigue danger detected";
      speakAlert(`Critical Warning: ${topReason}`);
    } else if (data.fused.level === "High") {
      const topReason = (data.fused.reasons && data.fused.reasons[0]) || "Elevated driving hazard detected";
      speakAlert(`Warning: ${topReason}`);
    }
  }

  setRiskPill(data.fused.level, data.fused.score);
  riskScore.textContent = data.fused.level === "Unavailable" ? "—" : data.fused.score;
  if (primaryHazardLabel) {
    primaryHazardLabel.textContent = data.fused.category || "Monitoring";
  }
  renderXaiAttribution(data.fused);

  setActiveModeUI(data.input.mode);
  if (!hasPendingConfig) {
    setSelectedModeUI(data.input.mode);
  }
  setProcessingState(data.input.enabled, Boolean(data.playback?.ended));
  driverStatus.textContent = data.inside.status;
  const phoneLabel = data.inside.phone_detected
    ? `Phone ${Number(data.inside.phone_confidence || 0).toFixed(2)} (${Number(data.inside.phone_duration_sec || 0).toFixed(1)}s)`
    : "Phone clear";
  driverNote.textContent = `${data.inside.confidence_note} | ${phoneLabel} | MAR ${Number(data.inside.mar || 0).toFixed(2)} | Attn ${Number(data.inside.attention_score || 0).toFixed(2)}`;
  earValue.textContent = Number(data.inside.ear).toFixed(2);
  phoneUsageValue.textContent = data.inside.phone_detected ? "Detected" : "Clear";
  const pDur = Number(data.inside.phone_duration_sec || 0).toFixed(1);
  phoneUsageNote.textContent = data.inside.phone_detected
    ? `Sustained ${pDur}s (conf ${Number(data.inside.phone_confidence || 0).toFixed(2)})`
    : "No handheld phone seen";

  if (headPoseValue) {
    const pose = data.inside.head_pose_direction || "Forward";
    headPoseValue.textContent = pose;
    headPoseValue.style.color = pose === "Forward" ? "var(--good)" : (pose === "Unavailable" ? "var(--muted)" : "var(--warn)");
    if (headPoseNote) headPoseNote.textContent = `Gaze: ${pose}`;
  }

  if (perclosValue) {
    const pVal = Number(data.inside.perclos || 0);
    perclosValue.textContent = `${pVal.toFixed(1)}%`;
    perclosValue.style.color = pVal >= 25 ? "var(--critical)" : "var(--good)";
    if (perclosBarFill) {
      perclosBarFill.style.width = `${Math.min(100, Math.max(0, pVal))}%`;
      perclosBarFill.style.background = pVal >= 25 ? "var(--critical)" : (pVal >= 12 ? "var(--warn)" : "var(--good)");
    }
  }

  const sbStatus = data.inside.seatbelt_status || "Unknown";
  if (seatbeltValue) {
    if (sbStatus === "Fastened") {
      seatbeltValue.textContent = "Fastened (Worn)";
      seatbeltValue.style.color = "var(--good)";
      seatbeltNote.textContent = "Safety restraint fastened";
    } else if (sbStatus === "Unfastened") {
      seatbeltValue.textContent = "No Seatbelt";
      seatbeltValue.style.color = "var(--critical)";
      seatbeltNote.textContent = "Seatbelt NOT fastened";
    } else {
      seatbeltValue.textContent = sbStatus;
      seatbeltValue.style.color = "var(--muted)";
      seatbeltNote.textContent = "Restraint status unconfirmed";
    }
  }

  const laneStatus = data.outside.lane_status || "Unmarked";
  const laneOff = Number(data.outside.lane_offset || 0);
  if (laneStatusValue) {
    laneStatusValue.textContent = laneStatus;
    if (laneStatus === "Centered") {
      laneStatusValue.style.color = "var(--good)";
      laneStatusNote.textContent = `Offset ${laneOff.toFixed(2)}`;
    } else if (laneStatus.includes("Drift") || laneStatus.includes("Weaving") || laneStatus.includes("Sudden")) {
      laneStatusValue.style.color = "var(--warn)";
      laneStatusNote.textContent = `${laneStatus} (${laneOff.toFixed(2)})`;
    } else {
      laneStatusValue.style.color = "var(--muted)";
      laneStatusNote.textContent = "Road markings unconfirmed";
    }
  }
  if (laneMarkerDot) {
    const clamped = Math.max(-0.22, Math.min(0.22, laneOff));
    const pct = 50 + (clamped / 0.22) * 42;
    laneMarkerDot.style.left = `${pct}%`;
    laneMarkerDot.style.background = Math.abs(laneOff) > 0.08 ? "var(--warn)" : "var(--good)";
  }

  if (speedEstimateValue) {
    if (data.outside.overspeed_detected) {
      const span = document.createElement("span");
      span.style.color = "var(--critical)";
      span.style.fontWeight = "800";
      span.textContent = `${Number(data.outside.estimated_speed_kmh || 0).toFixed(0)} km/h (OVERSPEED)`;
      speedEstimateValue.replaceChildren(span);
    } else if (Number(data.outside.estimated_speed_kmh || 0) > 0) {
      speedEstimateValue.textContent = `${Number(data.outside.estimated_speed_kmh).toFixed(0)} km/h • ${data.outside.relative_speed_estimate || "Stable"}`;
    } else {
      speedEstimateValue.textContent = data.outside.relative_speed_estimate || "Unavailable";
    }
  }

  if (aggressiveRiskValue) {
    const aggScore = data.outside.aggressive_driving_score || 0;
    aggressiveRiskValue.textContent = `${aggScore} / 100`;
    aggressiveRiskValue.style.color = aggScore >= 50 ? "var(--critical)" : (aggScore > 0 ? "var(--warn)" : "var(--good)");
    if (aggressiveRiskNote) {
      aggressiveRiskNote.textContent = data.outside.weaving_detected
        ? "Weaving active"
        : (data.outside.sudden_lane_change ? "Sudden shift" : "Maneuvers stable");
    }
  }

  if (ttcValue) {
    if (data.outside.ttc_warning && Number(data.outside.ttc_seconds || 0) > 0) {
      const span = document.createElement("span");
      span.style.color = "var(--critical)";
      span.style.fontWeight = "800";
      span.textContent = `${Number(data.outside.ttc_seconds).toFixed(1)}s (CRITICAL)`;
      ttcValue.replaceChildren(span);
    } else if (Number(data.outside.ttc_seconds || 0) > 0) {
      ttcValue.textContent = `${Number(data.outside.ttc_seconds).toFixed(1)}s`;
    } else {
      ttcValue.textContent = "Unavailable";
    }
  }

  if (ttcNote) {
    const vruLabel = data.outside.vru_risk
      ? `VRU Risk (${data.outside.pedestrian_count || 0} Peds, ${data.outside.cyclist_count || 0} Bikes)`
      : `VRU: ${data.outside.pedestrian_count || 0} Ped, ${data.outside.cyclist_count || 0} Bike`;
    ttcNote.textContent = vruLabel;
    ttcNote.style.color = data.outside.vru_risk ? "var(--critical)" : "var(--muted)";
  }

  if (envWeatherValue) {
    envWeatherValue.textContent = data.outside.weather_condition || "Clear Daylight";
  }

  const sig = data.outside.traffic_signal && data.outside.traffic_signal !== "NONE" ? data.outside.traffic_signal : "None";
  const stress = data.inside.stress_level || "Normal";
  if (signalHeadValue) {
    signalHeadValue.textContent = data.outside.stop_sign_detected ? "STOP Sign" : (sig !== "None" ? sig : "Clear");
    signalHeadValue.style.color = (sig === "RED" || data.outside.stop_sign_detected) ? "var(--critical)" : "var(--text)";
  }
  if (trafficSignalValue) {
    trafficSignalValue.textContent = `Signal: ${sig} • Stress: ${stress}`;
  }

  vehicleCount.textContent = data.outside.vehicle_count;
  trafficLevel.textContent = `${data.outside.traffic_level} traffic | close ${data.outside.close_vehicle_count || 0}`;
  fpsValue.textContent = `${Number(data.inside_fps).toFixed(1)} / ${Number(data.outside_fps).toFixed(1)}`;
  renderReasons(data.fused.reasons);
  renderPlayback(data.playback, data.input.mode);
  renderStreamHealth(data.input, data.inside, data.outside, data.feed_health);
}

async function fetchState() {
  if (Date.now() - lastWsMessageTime < 3000) return;
  const response = await fetch("/api/state");
  const data = await response.json();
  applyStateData(data);
}

function initMonitoringWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/monitoring`;
  try {
    monitoringSocket = new WebSocket(wsUrl);
    monitoringSocket.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload && payload.raw_state) {
          lastWsMessageTime = Date.now();
          applyStateData(payload.raw_state);
          if (payload.meta) {
            if (payload.meta.config_version !== undefined && payload.meta.config_version !== lastConfigVersion) {
              lastConfigVersion = payload.meta.config_version;
              fetchInputConfig().catch(() => {});
            }
            if (payload.meta.events_version !== undefined && payload.meta.events_version !== lastEventsVersion) {
              lastEventsVersion = payload.meta.events_version;
              fetchRecentEvents().catch(() => {});
            }
          }
        }
      } catch (err) {
        console.warn("WebSocket parse error", err);
      }
    };
    monitoringSocket.onclose = () => {
      setTimeout(initMonitoringWebSocket, 3000);
    };
    monitoringSocket.onerror = () => {
      try { monitoringSocket.close(); } catch (e) {}
    };
  } catch (err) {
    console.warn("WebSocket init error", err);
  }
}

async function fetchInputConfig() {
  if (isApplyingConfig || isFetchingConfig) return;
  isFetchingConfig = true;
  try {
    const response = await fetch("/api/input-config");
    if (!response.ok || isApplyingConfig) return;
    const data = await response.json();
    if (isApplyingConfig) return;
    const isEditing = document.activeElement === insideSourceInput || document.activeElement === outsideSourceInput;
    if (!hasPendingConfig && !isEditing) {
      insideSourceInput.value = data.inside_source || "";
      outsideSourceInput.value = data.outside_source || "";
      setSelectedModeUI(data.mode || "live");
    }
    setActiveModeUI(data.mode || "live");
    setProcessingState(data.enabled !== false);
    renderValidation(data.validation, selectedMode);
  } finally {
    isFetchingConfig = false;
  }
}

async function fetchRecentEvents() {
  const response = await fetch("/api/events?limit=4");
  const data = await response.json();
  renderRecentEvents(data.events || []);
}

async function fetchMediaLibrary(force = false) {
  if (isFetchingMediaLibrary) return;
  isFetchingMediaLibrary = true;
  try {
    const response = await fetch("/api/media-library");
    if (!response.ok) return;
    const data = await response.json();
    const all = [
      ...(data.samples || []).map((item) => ({ ...item, group: "Sample" })),
      ...(data.uploads || []).map((item) => ({ ...item, group: "Upload" })),
    ];
    mediaLibraryLoaded = true;
    const sig = JSON.stringify(all.map((i) => `${i.path}|${i.size_mb}|${i.duration_sec}`));
    if (!force && sig === lastMediaLibrarySig) return;
    lastMediaLibrarySig = sig;
    for (const [selectEl, defaultHint] of [
      [insideMediaSelect, "Choose saved inside video..."],
      [outsideMediaSelect, "Choose saved outside video..."],
    ]) {
      if (!selectEl) continue;
      const prev = selectEl.value;
      selectEl.replaceChildren();
      const blank = document.createElement("option");
      blank.value = "";
      blank.textContent = defaultHint;
      selectEl.appendChild(blank);
      all.forEach((item) => {
        const opt = document.createElement("option");
        opt.value = item.path;
        const meta = [item.resolution, item.duration_sec ? `${item.duration_sec}s` : "", `${item.size_mb} MB`].filter(Boolean).join(" • ");
        opt.textContent = `[${item.group}] ${item.name} (${meta})`;
        selectEl.appendChild(opt);
      });
      if (prev) selectEl.value = prev;
    }
  } finally {
    isFetchingMediaLibrary = false;
  }
}

async function fetchRuntimeSettings() {
  const res = await fetch("/api/settings");
  if (!res.ok) return;
  const s = await res.json();
  if (runtimeDeviceBadge) runtimeDeviceBadge.textContent = `Device: ${s.device || "cpu"} (${s.yolo_imgsz}px)`;
  document.querySelectorAll(".profile-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.profile === s.outside_profile);
  });
  if (yoloConfSlider && yoloConfVal) {
    yoloConfSlider.value = String(s.yolo_confidence);
    yoloConfVal.textContent = Number(s.yolo_confidence).toFixed(2);
  }
  if (earThreshSlider && earThreshVal) {
    earThreshSlider.value = String(s.ear_threshold);
    earThreshVal.textContent = Number(s.ear_threshold).toFixed(2);
  }
  if (snapshotsToggle) snapshotsToggle.checked = Boolean(s.event_snapshots_enabled);
}

async function pushRuntimeSettings(payload) {
  const res = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    const data = await res.json();
    if (runtimeDeviceBadge && data.settings) {
      runtimeDeviceBadge.textContent = `Device: ${data.settings.device} (${data.settings.yolo_imgsz}px)`;
    }
    setStatus("AI tuning updated live");
  }
}

async function applyConfig() {
  setStatus("Updating input mode...");
  isApplyingConfig = true;
  try {
    const response = await fetch("/api/input-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: selectedMode,
        inside_source: insideSourceInput.value.trim(),
        outside_source: outsideSourceInput.value.trim(),
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      setStatus(data.error || "Update failed", true);
      return;
    }
    hasPendingConfig = false;
    if (fastScanResults) fastScanResults.classList.add("hidden");
    setSelectedModeUI(data.config.mode);
    setActiveModeUI(data.config.mode);
    setProcessingState(data.config.enabled, false);
    insideSourceInput.value = data.config.inside_source;
    outsideSourceInput.value = data.config.outside_source;
    renderValidation(data.config.validation, data.config.mode);
    if (data.config.validation?.warnings?.length) {
      setStatus(`Mode updated. Note: ${data.config.validation.warnings[0]}`, false, "warn");
      return;
    }
    setStatus("Input mode updated successfully");
  } finally {
    isApplyingConfig = false;
  }
}

async function sendControl(action) {
  const response = await fetch("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
  const data = await response.json();
  if (!response.ok) {
    setStatus(data.error || "Control request failed", true);
    return;
  }
  setActiveModeUI(data.config.mode);
  if (!hasPendingConfig) setSelectedModeUI(data.config.mode);
  setProcessingState(data.config.enabled, false);
  setStatus(data.message || "Updated");
}

async function updatePlaybackControl(payload) {
  const res = await fetch("/api/playback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    const data = await res.json();
    renderPlayback(data.playback, activeMode);
  }
}

async function runFastRecordedScan() {
  const inSrc = insideSourceInput.value.trim();
  const outSrc = outsideSourceInput.value.trim();
  if (!inSrc && !outSrc) {
    setStatus("Select recorded videos before running Fast Scan", true);
    return;
  }
  if (fastScanBtn) fastScanBtn.disabled = true;
  setStatus("Running offline Fast Scan...");
  try {
    const res = await fetch("/api/recorded/fast-scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ inside_source: inSrc, outside_source: outSrc, sample_hz: 2.0 }),
    });
    const data = await res.json();
    if (!res.ok) {
      setStatus(data.error || "Fast scan failed", true);
      return;
    }
    if (fastScanResults && fastScanSummary && fastScanChips) {
      fastScanResults.classList.remove("hidden");
      fastScanSummary.textContent = `Scanned ${data.samples_analyzed} pts in ${data.wall_time_ms} ms • Peak ${data.peak_level} (${data.peak_score})`;
      fastScanChips.replaceChildren();
      if (!data.highlights || !data.highlights.length) {
        const span = document.createElement("span");
        span.className = "field-caption";
        span.textContent = "No elevated hazards found in clip.";
        fastScanChips.appendChild(span);
      } else {
        data.highlights.forEach((h) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `scan-chip ${safeRiskClass(h.level)}`;
          btn.textContent = `${h.sec.toFixed(1)}s · ${h.level} (${h.score})`;
          btn.title = h.reason || h.category;
          btn.addEventListener("click", () => {
            updatePlaybackControl({ seek_sec: h.sec });
            setStatus(`Jumped to ${h.sec.toFixed(1)}s (${h.category})`);
          });
          fastScanChips.appendChild(btn);
        });
      }
    }
    setStatus(`Fast Scan done (${data.wall_time_ms} ms)`);
  } finally {
    if (fastScanBtn) fastScanBtn.disabled = false;
  }
}

async function tryHashPreflight(streamName, file) {
  if (!window.crypto?.subtle || file.size > 256 * 1024 * 1024) return null;
  try {
    const buf = await file.arrayBuffer();
    const digest = await window.crypto.subtle.digest("SHA-256", buf);
    const hex = Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
    const res = await fetch("/api/upload/preflight", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stream_name: streamName, sha256: hex }),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return data && data.found ? data : null;
  } catch {
    return null;
  }
}

function handleUploadSuccess(streamName, fileSizeMB, data) {
  const label = streamName === "inside" ? "Inside" : "Outside";
  if (streamName === "inside") {
    insideSourceInput.value = data.path;
    if (isLiveCameraIndex(outsideSourceInput.value)) outsideSourceInput.value = "";
  } else {
    outsideSourceInput.value = data.path;
    if (isLiveCameraIndex(insideSourceInput.value)) insideSourceInput.value = "";
  }
  hasPendingConfig = true;
  setSelectedModeUI("recorded");
  renderValidation(data.bundle, "recorded");
  fetchMediaLibrary(true).catch(() => {});
  const reuseNote = data.deduplicated || data.found ? " (instant hash reuse)" : "";
  if (data.bundle?.warnings?.length) {
    setStatus(`${label} ready (${fileSizeMB} MB)${reuseNote}. Advisory: ${data.bundle.warnings[0]}`, false, "warn");
  } else {
    setStatus(`${label} video (${fileSizeMB} MB) ready${reuseNote}. Click Apply`);
  }
}

async function uploadRecording(streamName, inputElement, droppedFile = null) {
  const file = droppedFile || inputElement.files[0];
  if (!file) {
    setStatus(`Choose a ${streamName} video first`, true);
    return;
  }

  const fileSizeMB = (file.size / (1024 * 1024)).toFixed(1);
  setStatus(`Checking ${streamName} file (${fileSizeMB} MB)...`);
  const hit = await tryHashPreflight(streamName, file);
  if (hit) {
    handleUploadSuccess(streamName, fileSizeMB, hit);
    return;
  }

  setStatus(`Uploading ${streamName} video (${fileSizeMB} MB)...`);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/upload/${streamName}?filename=${encodeURIComponent(file.name)}`, true);
  xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");

  xhr.upload.onprogress = (event) => {
    if (event.lengthComputable) {
      const percent = Math.round((event.loaded / event.total) * 100);
      setStatus(`Uploading ${streamName} video: ${percent}% (${fileSizeMB} MB)...`);
    }
  };

  xhr.onload = () => {
    let data;
    try {
      data = JSON.parse(xhr.responseText);
    } catch {
      setStatus("Upload failed: invalid server response", true);
      return;
    }
    if (xhr.status < 200 || xhr.status >= 300) {
      setStatus(data.error || "Upload failed", true);
      return;
    }
    handleUploadSuccess(streamName, fileSizeMB, data);
  };

  xhr.onerror = () => setStatus(`Upload connection error for ${streamName} video`, true);
  xhr.send(file);
}

function setupDropzone(zoneEl, inputEl, streamName) {
  if (!zoneEl || !inputEl) return;
  zoneEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    zoneEl.classList.add("dragover");
  });
  zoneEl.addEventListener("dragleave", () => zoneEl.classList.remove("dragover"));
  zoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    zoneEl.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadRecording(streamName, inputEl, file);
  });
}

async function refreshFallback() {
  if (Date.now() - lastWsMessageTime < 3000) return;
  try {
    await Promise.all([fetchState(), fetchInputConfig(), fetchRecentEvents()]);
  } catch (error) {
    console.error("Dashboard refresh failed", error);
  }
}

async function refreshInitial() {
  try {
    await Promise.all([fetchState(), fetchInputConfig(), fetchRecentEvents()]);
  } catch (error) {
    console.error("Dashboard initial load failed", error);
  }
}

liveModeBtn.addEventListener("click", () => {
  hasPendingConfig = true;
  setSelectedModeUI("live");
  if (!insideSourceInput.value || !isLiveCameraIndex(insideSourceInput.value)) insideSourceInput.value = "0";
  if (!outsideSourceInput.value || !isLiveCameraIndex(outsideSourceInput.value)) outsideSourceInput.value = "1";
  setStatus("Live mode selected. Click Apply");
});

recordedModeBtn.addEventListener("click", () => {
  hasPendingConfig = true;
  setSelectedModeUI("recorded");
  if (isLiveCameraIndex(insideSourceInput.value)) insideSourceInput.value = "";
  if (isLiveCameraIndex(outsideSourceInput.value)) outsideSourceInput.value = "";
  setStatus("Recorded mode selected. Pick saved clips or upload and click Apply");
});

if (detectCamerasBtn && cameraPresetSelect) {
  detectCamerasBtn.addEventListener("click", async () => {
    detectCamerasBtn.disabled = true;
    try {
      const res = await fetch("/api/cameras");
      const data = await res.json();
      cameraPresetSelect.replaceChildren();
      const cams = data.cameras || [];
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = cams.length ? `Detected ${cams.length} camera(s) — assign:` : "No local hardware cameras found";
      cameraPresetSelect.appendChild(placeholder);
      cams.forEach((c) => {
        const optIn = document.createElement("option");
        optIn.value = `inside:${c.index}`;
        optIn.textContent = `Set Inside = ${c.label}`;
        const optOut = document.createElement("option");
        optOut.value = `outside:${c.index}`;
        optOut.textContent = `Set Outside = ${c.label}`;
        cameraPresetSelect.append(optIn, optOut);
      });
      cameraPresetSelect.classList.remove("hidden");
    } finally {
      detectCamerasBtn.disabled = false;
    }
  });
  cameraPresetSelect.addEventListener("change", () => {
    const val = cameraPresetSelect.value;
    if (!val) return;
    const [target, idx] = val.split(":");
    hasPendingConfig = true;
    if (target === "inside") insideSourceInput.value = idx;
    else outsideSourceInput.value = idx;
    setStatus(`Assigned ${target} camera index ${idx}. Click Apply.`);
  });
}

if (loadSamplePairBtn) {
  loadSamplePairBtn.addEventListener("click", async () => {
    hasPendingConfig = true;
    setSelectedModeUI("recorded");
    insideSourceInput.value = "data/test_assets/demo_inside.mp4";
    outsideSourceInput.value = "data/test_assets/demo_outside.mp4";
    await applyConfig();
  });
}

for (const [sel, inputEl] of [
  [insideMediaSelect, insideSourceInput],
  [outsideMediaSelect, outsideSourceInput],
]) {
  if (sel) {
    sel.addEventListener("change", () => {
      if (!sel.value) return;
      hasPendingConfig = true;
      inputEl.value = sel.value;
      setStatus("Clip selected. Click Apply to analyze");
    });
  }
}

document.querySelectorAll(".profile-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".profile-btn").forEach((b) => b.classList.toggle("active", b === btn));
    pushRuntimeSettings({ outside_profile: btn.dataset.profile }).then(fetchRuntimeSettings);
  });
});

if (yoloConfSlider && yoloConfVal) {
  yoloConfSlider.addEventListener("input", () => {
    yoloConfVal.textContent = Number(yoloConfSlider.value).toFixed(2);
  });
  yoloConfSlider.addEventListener("change", () => {
    pushRuntimeSettings({ yolo_confidence: Number(yoloConfSlider.value) });
  });
}

if (earThreshSlider && earThreshVal) {
  earThreshSlider.addEventListener("input", () => {
    earThreshVal.textContent = Number(earThreshSlider.value).toFixed(2);
  });
  earThreshSlider.addEventListener("change", () => {
    pushRuntimeSettings({ ear_threshold: Number(earThreshSlider.value) });
  });
}

if (snapshotsToggle) {
  snapshotsToggle.addEventListener("change", () => {
    pushRuntimeSettings({ event_snapshots_enabled: snapshotsToggle.checked });
  });
}

if (calibrateGazeBtn) {
  calibrateGazeBtn.addEventListener("click", async () => {
    const res = await fetch("/api/calibrate-inside", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      setStatus(data.message || "Calibrating forward gaze...");
    }
  });
}

if (playbackSeekSlider) {
  playbackSeekSlider.addEventListener("pointerdown", () => { isSeeking = true; });
  playbackSeekSlider.addEventListener("pointerup", () => { isSeeking = false; });
  playbackSeekSlider.addEventListener("change", async () => {
    isSeeking = false;
    await updatePlaybackControl({ seek_sec: Number(playbackSeekSlider.value) });
  });
}

document.querySelectorAll(".speed-btn").forEach((btn) => {
  btn.addEventListener("click", () => updatePlaybackControl({ speed: Number(btn.dataset.speed) }));
});

if (loopToggleBtn) {
  loopToggleBtn.addEventListener("click", () => {
    const next = loopToggleBtn.getAttribute("aria-pressed") !== "true";
    updatePlaybackControl({ loop: next });
  });
}

if (replayBtn) {
  replayBtn.addEventListener("click", () => updatePlaybackControl({ replay: true }));
}

if (fastScanBtn) {
  fastScanBtn.addEventListener("click", runFastRecordedScan);
}

applyConfigBtn.addEventListener("click", async () => {
  try {
    await applyConfig();
  } catch (error) {
    setStatus("Could not update input mode", true);
    console.error(error);
  }
});

startBtn.addEventListener("click", () => sendControl("start").catch(() => setStatus("Could not start processing", true)));
stopBtn.addEventListener("click", () => sendControl("stop").catch(() => setStatus("Could not stop processing", true)));
uploadInsideBtn.addEventListener("click", () => uploadRecording("inside", insideUploadInput));
uploadOutsideBtn.addEventListener("click", () => uploadRecording("outside", outsideUploadInput));
setupDropzone(insideDropzone, insideUploadInput, "inside");
setupDropzone(outsideDropzone, outsideUploadInput, "outside");

insideSourceInput.addEventListener("input", () => { hasPendingConfig = true; });
outsideSourceInput.addEventListener("input", () => { hasPendingConfig = true; });

// Keyboard Shortcuts for rapid demo control
document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(tag) && e.code !== "Space") return;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (e.code === "Space") {
    e.preventDefault();
    sendControl(processingEnabled ? "stop" : "start").catch(() => {});
  } else if (e.key === "m" || e.key === "M") {
    voiceToggleBtn?.click();
  } else if ((e.key === "r" || e.key === "R") && activeMode === "recorded") {
    updatePlaybackControl({ replay: true });
  } else if (e.key === "c" || e.key === "C") {
    calibrateGazeBtn?.click();
  } else if ((e.key === "f" || e.key === "F") && selectedMode === "recorded") {
    runFastRecordedScan();
  }
});

// Browser Webcam Integration
function setupBrowserWebcam(btnId, streamName, facingMode) {
  const btn = document.getElementById(btnId);
  if (!btn) return;

  let stream = null;
  let interval = null;
  let ingestWs = null;
  let pendingAckResolver = null;
  const hiddenVideo = document.createElement("video");
  hiddenVideo.setAttribute("playsinline", "true");
  hiddenVideo.muted = true;
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 480;
  const ctx = canvas.getContext("2d");

  const closeIngestWs = () => {
    if (pendingAckResolver) {
      pendingAckResolver();
      pendingAckResolver = null;
    }
    if (ingestWs) {
      try {
        ingestWs.close();
      } catch (_err) {
        // Ignore close cleanup error
      }
      ingestWs = null;
    }
  };

  const openIngestWs = () => {
    closeIngestWs();
    try {
      const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${wsProto}//${window.location.host}/ws/ingest/${streamName}`);
      ws.onmessage = () => {
        if (pendingAckResolver) {
          const resolve = pendingAckResolver;
          pendingAckResolver = null;
          resolve();
        }
      };
      ws.onerror = () => {
        if (pendingAckResolver) {
          const resolve = pendingAckResolver;
          pendingAckResolver = null;
          resolve();
        }
      };
      ws.onclose = () => {
        if (pendingAckResolver) {
          const resolve = pendingAckResolver;
          pendingAckResolver = null;
          resolve();
        }
        if (ingestWs === ws) ingestWs = null;
      };
      ingestWs = ws;
    } catch (_err) {
      ingestWs = null;
    }
  };

  const ensureLiveIngestActive = async () => {
    if (activeMode !== "live") {
      const response = await fetch("/api/input-config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "live" }),
      });
      if (response.ok) {
        const data = await response.json();
        setSelectedModeUI(data.config.mode);
        setActiveModeUI(data.config.mode);
        setProcessingState(data.config.enabled);
      }
    }
    if (!processingEnabled) {
      await sendControl("start");
    }
  };

  btn.addEventListener("click", async () => {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
      if (interval) clearInterval(interval);
      interval = null;
      closeIngestWs();
      btn.textContent = streamName === "inside" ? "Browser Webcam" : "Device Camera";
      btn.classList.toggle("primary", streamName === "inside");
      btn.style.background = "";
      return;
    }

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: facingMode },
      });
      btn.textContent = "Stop Camera";
      btn.style.background = "var(--critical)";

      hiddenVideo.srcObject = stream;
      await hiddenVideo.play();
      await ensureLiveIngestActive();
      openIngestWs();

      let isSending = false;
      interval = setInterval(() => {
        if (isSending || !stream || hiddenVideo.readyState < hiddenVideo.HAVE_CURRENT_DATA) return;
        ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
        isSending = true;
        canvas.toBlob(
          async (blob) => {
            try {
              if (blob) {
                if (ingestWs && ingestWs.readyState === WebSocket.OPEN && ingestWs.bufferedAmount < 65536) {
                  await new Promise((resolve) => {
                    const timer = setTimeout(() => {
                      if (pendingAckResolver) {
                        pendingAckResolver = null;
                      }
                      resolve();
                    }, 1200);
                    pendingAckResolver = () => {
                      clearTimeout(timer);
                      resolve();
                    };
                    ingestWs.send(blob);
                  });
                } else {
                  await fetch(`/api/feed-frame/${streamName}`, {
                    method: "POST",
                    body: blob,
                    headers: { "Content-Type": "image/jpeg" },
                  });
                }
              }
            } catch (err) {
              console.warn("Client frame feed error", err);
            } finally {
              isSending = false;
            }
          },
          "image/jpeg",
          0.72,
        );
      }, 100);
    } catch (err) {
      alert(`Camera Access Notice:\n${err.message}\nPlease allow camera permissions in your browser.`);
      btn.textContent = streamName === "inside" ? "Browser Webcam" : "Device Camera";
      btn.style.background = "";
    }
  });
}

function attachStreamReconnect(imgId, streamUrl) {
  const img = document.getElementById(imgId);
  if (!img) return;
  img.addEventListener("error", () => {
    console.warn(`Live stream dropped for ${streamUrl}. Auto-reconnecting in 1s...`);
    setTimeout(() => {
      img.src = `${streamUrl}?t=${Date.now()}`;
    }, 1000);
  });
}

setupBrowserWebcam("insideWebcamBtn", "inside", "user");
setupBrowserWebcam("outsideWebcamBtn", "outside", "environment");
attachStreamReconnect("outsideStreamImg", "/stream/outside");
attachStreamReconnect("insideStreamImg", "/stream/inside");

refreshInitial();
initMonitoringWebSocket();
setInterval(refreshFallback, 3000);
