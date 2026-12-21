/**
 * Dual-Stream Safety Hub - Full-Featured Mobile Controller
 * Complete feature parity with desktop workstation interface
 */

// DOM Elements - Hero & Header
const riskLevel = document.getElementById("riskLevel");
const riskScore = document.getElementById("riskScore");
const voiceToggleBtn = document.getElementById("voiceToggleBtn");
const xaiConfidenceBadge = document.getElementById("xaiConfidenceBadge");
const xaiDriverChip = document.getElementById("xaiDriverChip");
const xaiRoadChip = document.getElementById("xaiRoadChip");
const xaiSynergyChip = document.getElementById("xaiSynergyChip");

// DOM Elements - Streams & Health
const outsideStreamImg = document.getElementById("outsideStreamImg");
const insideStreamImg = document.getElementById("insideStreamImg");
const outsideStreamBadge = document.getElementById("outsideStreamBadge");
const insideStreamBadge = document.getElementById("insideStreamBadge");
const outsideHealth = document.getElementById("outsideHealth");
const insideHealth = document.getElementById("insideHealth");

// DOM Elements - Stream Manager & Controls
const configStatus = document.getElementById("configStatus");
const liveModeBtn = document.getElementById("liveModeBtn");
const recordedModeBtn = document.getElementById("recordedModeBtn");
const insideSourceInput = document.getElementById("insideSourceInput");
const outsideSourceInput = document.getElementById("outsideSourceInput");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const applyConfigBtn = document.getElementById("applyConfigBtn");

// DOM Elements - Uploads & Media Library
const uploadGrid = document.getElementById("uploadGrid");
const loadSamplePairBtn = document.getElementById("loadSamplePairBtn");
const insideMediaSelect = document.getElementById("insideMediaSelect");
const outsideMediaSelect = document.getElementById("outsideMediaSelect");
const insideUploadInput = document.getElementById("insideUploadInput");
const outsideUploadInput = document.getElementById("outsideUploadInput");
const uploadInsideBtn = document.getElementById("uploadInsideBtn");
const uploadOutsideBtn = document.getElementById("uploadOutsideBtn");
const mobileDeviceBadge = document.getElementById("mobileDeviceBadge");
const calibrateGazeBtn = document.getElementById("calibrateGazeBtn");

// DOM Elements - Validation
const validationPanel = document.getElementById("validationPanel");
const insideValidationSummary = document.getElementById("insideValidationSummary");
const outsideValidationSummary = document.getElementById("outsideValidationSummary");
const insideValidationMeta = document.getElementById("insideValidationMeta");
const outsideValidationMeta = document.getElementById("outsideValidationMeta");
const validationWarnings = document.getElementById("validationWarnings");

// DOM Elements - Playback Progress & Scrubber
const playbackSection = document.getElementById("playbackSection");
const playbackSyncBadge = document.getElementById("playbackSyncBadge");
const insideFileName = document.getElementById("insideFileName");
const outsideFileName = document.getElementById("outsideFileName");
const insideProgressLabel = document.getElementById("insideProgressLabel");
const outsideProgressLabel = document.getElementById("outsideProgressLabel");
const insideProgressBar = document.getElementById("insideProgressBar");
const outsideProgressBar = document.getElementById("outsideProgressBar");
const playbackClockLabel = document.getElementById("playbackClockLabel");
const playbackSeekSlider = document.getElementById("playbackSeekSlider");
const loopToggleBtn = document.getElementById("loopToggleBtn");
const replayBtn = document.getElementById("replayBtn");
const fastScanBtn = document.getElementById("fastScanBtn");
const fastScanResults = document.getElementById("fastScanResults");
const fastScanSummary = document.getElementById("fastScanSummary");
const fastScanChips = document.getElementById("fastScanChips");

// DOM Elements - All 12 Metrics
const driverStatus = document.getElementById("driverStatus");
const driverNote = document.getElementById("driverNote");
const modeValue = document.getElementById("modeValue");
const modeNote = document.getElementById("modeNote");
const earValue = document.getElementById("earValue");
const phoneUsageValue = document.getElementById("phoneUsageValue");
const phoneUsageNote = document.getElementById("phoneUsageNote");
const seatbeltValue = document.getElementById("seatbeltValue");
const seatbeltNote = document.getElementById("seatbeltNote");
const vehicleCount = document.getElementById("vehicleCount");
const trafficLevel = document.getElementById("trafficLevel");
const laneStatusValue = document.getElementById("laneStatusValue");
const laneStatusNote = document.getElementById("laneStatusNote");
const headPoseValue = document.getElementById("headPoseValue");
const headPoseNote = document.getElementById("headPoseNote");
const perclosValue = document.getElementById("perclosValue");
const speedEstimateValue = document.getElementById("speedEstimateValue");
const aggressiveRiskValue = document.getElementById("aggressiveRiskValue");
const aggressiveRiskNote = document.getElementById("aggressiveRiskNote");
const ttcValue = document.getElementById("ttcValue");
const ttcNote = document.getElementById("ttcNote");
const envWeatherValue = document.getElementById("envWeatherValue");
const trafficSignalValue = document.getElementById("trafficSignalValue");
const fpsValue = document.getElementById("fpsValue");

// DOM Elements - AI Reasoning & Alerts
const reasonsList = document.getElementById("reasonsList");
const eventsList = document.getElementById("eventsList");

// Internal State
let selectedMode = "live";
let activeMode = "live";
let processingEnabled = false;
let playbackEnded = false;
let hasPendingConfig = false;
let latestValidation = null;
let isSeeking = false;

// Voice Alert System
let voiceEnabled = true;
let lastSpokenTime = 0;
let lastSpokenReason = "";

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
    voiceToggleBtn.style.opacity = voiceEnabled ? "1" : "0.6";
  });
}

// Sync Solstice theme preference with Desktop
function syncMobileTheme() {
  const mode = localStorage.getItem("dg_theme") === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", mode);
}
syncMobileTheme();
window.addEventListener("storage", (e) => {
  if (e.key === "dg_theme") syncMobileTheme();
});

// Mobile Tab / Section Navigation
function setupTabNavigation() {
  const topNavBtns = document.querySelectorAll(".section-nav-btn");
  const bottomNavTabs = document.querySelectorAll(".nav-tab");
  const sections = document.querySelectorAll(".mobile-section");

  function activateSection(targetId) {
    sections.forEach((sec) => {
      sec.classList.toggle("active", sec.id === targetId);
    });
    topNavBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-target") === targetId);
    });
    bottomNavTabs.forEach((tab) => {
      tab.classList.toggle("active", tab.getAttribute("data-target") === targetId);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  topNavBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activateSection(btn.getAttribute("data-target"));
    });
  });

  bottomNavTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      activateSection(tab.getAttribute("data-target"));
    });
  });
}

// UI State Setters
function setRiskPill(level) {
  if (!riskLevel) return;
  riskLevel.textContent = level;
  riskLevel.className = `pill ${String(level).toLowerCase()}`;
}

function setSelectedModeUI(mode) {
  selectedMode = mode;
  if (liveModeBtn) liveModeBtn.classList.toggle("active", mode === "live");
  if (recordedModeBtn) recordedModeBtn.classList.toggle("active", mode === "recorded");
  if (uploadGrid) uploadGrid.classList.toggle("hidden", mode !== "recorded");

  if (mode !== "recorded") {
    if (validationPanel) validationPanel.classList.add("hidden");
  } else if (latestValidation) {
    renderValidation(latestValidation, mode);
  }
}

function setActiveModeUI(mode) {
  activeMode = mode;
  if (modeValue) modeValue.textContent = mode === "live" ? "Live" : "Recorded";
  if (processingEnabled && modeNote) {
    modeNote.textContent = mode === "live" ? "Camera sources active" : "Uploaded or local videos active";
  }
  if (playbackSection) playbackSection.classList.toggle("hidden", mode !== "recorded");
}

function setStreamBadges(mode, enabled) {
  const label = enabled ? (mode === "live" ? "Live" : "Recorded") : "Stopped";
  const className = enabled ? mode : "stopped";

  if (insideStreamBadge) {
    insideStreamBadge.textContent = label;
    insideStreamBadge.className = `stream-badge ${className}`;
  }
  if (outsideStreamBadge) {
    outsideStreamBadge.textContent = label;
    outsideStreamBadge.className = `stream-badge ${className}`;
  }
}

function setHealthIndicator(element, status) {
  if (!element) return;
  const healthLabel = element.querySelector(".health-label");
  element.className = `stream-health ${status}`;
  if (healthLabel) {
    if (status === "online") healthLabel.textContent = "Online";
    else if (status === "degraded") healthLabel.textContent = "Degraded";
    else if (status === "paused") healthLabel.textContent = "Paused";
    else if (status === "idle") healthLabel.textContent = "Idle";
    else healthLabel.textContent = "Offline";
  }
}

function setProcessingState(enabled, ended = playbackEnded) {
  processingEnabled = enabled;
  playbackEnded = activeMode === "recorded" ? Boolean(ended) : false;
  const canStart = !enabled || (activeMode === "recorded" && playbackEnded);
  if (startBtn) {
    startBtn.disabled = !canStart;
    startBtn.style.opacity = canStart ? "1" : "0.5";
  }
  if (stopBtn) {
    stopBtn.disabled = !enabled;
    stopBtn.style.opacity = enabled ? "1" : "0.5";
  }
  if (modeNote) {
    modeNote.textContent = enabled
      ? (activeMode === "live"
          ? "Camera sources active"
          : (playbackEnded ? "Playback ended — tap Start or Replay" : "Uploaded or local videos active"))
      : "Click Start to begin analysis";
  }
  setStreamBadges(activeMode, enabled);
}

function setStatus(message, isError = false, tone = "info") {
  if (!configStatus) return;
  configStatus.textContent = message;
  configStatus.className = "status-chip";
  if (isError || tone === "error") {
    configStatus.classList.add("error");
  } else if (tone === "warn") {
    configStatus.classList.add("warn");
  }
}

function isLiveCameraIndex(value) {
  return /^\d+$/.test(value.trim());
}

function renderReasons(reasons) {
  if (!reasonsList) return;
  reasonsList.innerHTML = "";
  if (!reasons || !reasons.length) {
    const item = document.createElement("li");
    item.textContent = "Awaiting frames...";
    reasonsList.appendChild(item);
    return;
  }
  reasons.forEach((reason) => {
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
  const chip = el.closest(".xai-mobile-chip");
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

function safeRiskClass(level) {
  const normalized = String(level || "low").toLowerCase();
  return ["low", "partial", "medium", "high", "critical", "unavailable"].includes(normalized) ? normalized : "low";
}

function renderRecentEvents(events) {
  if (!eventsList) return;
  eventsList.innerHTML = "";

  if (!events || !events.length) {
    const item = document.createElement("li");
    item.className = "event-mobile-item";
    const strong = document.createElement("strong");
    strong.textContent = "No saved alerts yet";
    const p = document.createElement("p");
    p.style.cssText = "font-size:0.72rem; color:var(--text-muted);";
    p.textContent = "High and critical incidents will appear here once logged.";
    item.append(strong, p);
    eventsList.appendChild(item);
    return;
  }

  events.forEach((event) => {
    const item = document.createElement("li");
    item.className = "event-mobile-item";

    const createdAt = new Date(event.created_at);
    const timeLabel = Number.isNaN(createdAt.getTime())
      ? String(event.created_at || "")
      : createdAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

    const top = document.createElement("div");
    top.className = "event-item-top";
    const timeSpan = document.createElement("span");
    timeSpan.className = "event-time";
    timeSpan.textContent = timeLabel;
    const pill = document.createElement("span");
    pill.className = `pill ${safeRiskClass(event.risk_level)}`;
    pill.textContent = String(event.risk_level || "Low");
    top.append(timeSpan, pill);

    const summaryDiv = document.createElement("div");
    summaryDiv.className = "event-summary";
    summaryDiv.textContent = `${event.inside_status || "Unknown"} | ${event.outside_traffic || "Unknown"} traffic`;

    const reasonDiv = document.createElement("div");
    reasonDiv.className = "event-reason";
    reasonDiv.textContent = (event.reasons && event.reasons[0]) || "No explanation saved";

    item.append(top, summaryDiv, reasonDiv);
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
  return `Scene: ${validation.scene} | Conf: ${Number(validation.confidence || 0).toFixed(2)} | Frames: ${validation.sampled_frames}`;
}

function renderValidation(bundle, mode = selectedMode) {
  if (!validationPanel) return;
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
  if (insideValidationSummary) insideValidationSummary.textContent = inside.summary || "No validation yet";
  if (outsideValidationSummary) outsideValidationSummary.textContent = outside.summary || "No validation yet";
  if (insideValidationMeta) insideValidationMeta.textContent = formatValidationMeta(inside, "inside");
  if (outsideValidationMeta) outsideValidationMeta.textContent = formatValidationMeta(outside, "outside");

  if (validationWarnings) {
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
}

function formatClock(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function renderPlayback(playback, mode) {
  if (!playbackSection) return;
  if (mode !== "recorded" || !playback) {
    playbackSection.classList.add("hidden");
    if (playbackEnded) setProcessingState(processingEnabled, false);
    return;
  }

  setProcessingState(processingEnabled, Boolean(playback.ended));
  playbackSection.classList.remove("hidden");
  const insidePct = Number(playback.inside_progress || 0).toFixed(1);
  const outsidePct = Number(playback.outside_progress || 0).toFixed(1);

  if (insideFileName) insideFileName.textContent = playback.inside_name || "No inside video";
  if (outsideFileName) outsideFileName.textContent = playback.outside_name || "No outside video";
  if (insideProgressLabel) insideProgressLabel.textContent = `${insidePct}%`;
  if (outsideProgressLabel) outsideProgressLabel.textContent = `${outsidePct}%`;
  if (insideProgressBar) insideProgressBar.style.width = `${insidePct}%`;
  if (outsideProgressBar) outsideProgressBar.style.width = `${outsidePct}%`;

  const dur = Number(playback.duration_sec || 0);
  const pos = Number(playback.position_sec || 0);
  if (playbackClockLabel) {
    playbackClockLabel.textContent = `${formatClock(pos)} / ${formatClock(dur)}`;
  }
  if (playbackSeekSlider && !isSeeking) {
    playbackSeekSlider.max = dur > 0 ? String(dur) : "100";
    playbackSeekSlider.value = dur > 0 ? String(Math.min(pos, dur)) : "0";
  }
  const isLoop = Boolean(playback.loop);
  if (loopToggleBtn) {
    loopToggleBtn.classList.toggle("active", isLoop);
    loopToggleBtn.setAttribute("aria-pressed", String(isLoop));
  }
  if (playbackSyncBadge) {
    playbackSyncBadge.textContent = isLoop ? "Synced • Loop" : "Synced • Once";
  }
  document.querySelectorAll(".mobile-speed-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.speed) === Number(playback.speed || 1));
  });
}

function renderStreamHealth(inputConfig, inside, outside, health = {}) {
  for (const [name, state, element] of [["inside", inside, insideHealth], ["outside", outside, outsideHealth]]) {
    if (!element) continue;
    const quality = health[name] || { status: "unavailable", reason: state.confidence_note || "No frame" };
    const status = !inputConfig || !inputConfig.enabled ? "idle" : (quality.status === "degraded" ? "degraded" : (state.available ? "online" : "offline"));
    setHealthIndicator(element, status);
    element.title = quality.reason;
    const label = document.getElementById(`${name}Quality`);
    if (label) label.textContent = `${name === "inside" ? "Driver" : "Road"} feed: ${quality.reason}`;
  }
}

let monitoringSocket = null;
let lastWsMessageTime = 0;
let lastConfigVersion = -1;
let lastEventsVersion = -1;
let isApplyingConfig = false;
let isFetchingConfig = false;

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

  setRiskPill(data.fused.level);
  if (riskScore) riskScore.textContent = data.fused.level === "Unavailable" ? "—" : data.fused.score;
  renderXaiAttribution(data.fused);
  setActiveModeUI(data.input.mode);
  if (!hasPendingConfig) {
    setSelectedModeUI(data.input.mode);
  }
  setProcessingState(data.input.enabled, Boolean(data.playback?.ended));

  // Metric 1: Driver State
  if (driverStatus) driverStatus.textContent = data.inside.status;
  const phoneLabel = data.inside.phone_detected
    ? `Phone (${Number(data.inside.phone_duration_sec || 0).toFixed(1)}s)`
    : "Phone clear";
  if (driverNote) {
    driverNote.textContent = `${data.inside.confidence_note} | ${phoneLabel} | MAR ${Number(data.inside.mar || 0).toFixed(2)} | Attn ${Number(data.inside.attention_score || 0).toFixed(2)}`;
  }

  // Metric 2: EAR
  if (earValue) earValue.textContent = Number(data.inside.ear).toFixed(2);

  // Metric 3: Phone Use
  if (phoneUsageValue) phoneUsageValue.textContent = data.inside.phone_detected ? "Detected" : "Clear";
  const pDur = Number(data.inside.phone_duration_sec || 0).toFixed(1);
  if (phoneUsageNote) {
    phoneUsageNote.textContent = data.inside.phone_detected
      ? `Sustained ${pDur}s (conf ${Number(data.inside.phone_confidence || 0).toFixed(2)})`
      : "No handheld phone seen";
  }

  // Metric 4: Seatbelt
  const sbStatus = data.inside.seatbelt_status || "Unknown";
  if (seatbeltValue) {
    if (sbStatus === "Fastened") {
      seatbeltValue.textContent = "Fastened (Worn)";
      seatbeltValue.style.color = "#10b981";
      if (seatbeltNote) seatbeltNote.textContent = "Safety restraint secured";
    } else if (sbStatus === "Unfastened") {
      seatbeltValue.textContent = "No Seatbelt";
      seatbeltValue.style.color = "#ef4444";
      if (seatbeltNote) seatbeltNote.textContent = "Seatbelt NOT fastened";
    } else {
      seatbeltValue.textContent = sbStatus;
      seatbeltValue.style.color = "#94a3b8";
      if (seatbeltNote) seatbeltNote.textContent = "Restraint status unconfirmed";
    }
  }

  // Metric 5: Lane Position
  const laneStatus = data.outside.lane_status || "Unmarked";
  if (laneStatusValue) {
    laneStatusValue.textContent = laneStatus;
    if (laneStatus === "Centered") {
      laneStatusValue.style.color = "#10b981";
      if (laneStatusNote) laneStatusNote.textContent = `Offset ${Number(data.outside.lane_offset || 0).toFixed(2)}`;
    } else if (laneStatus.includes("Drift") || laneStatus.includes("Weaving") || laneStatus.includes("Sudden")) {
      laneStatusValue.style.color = "#f59e0b";
      if (laneStatusNote) laneStatusNote.textContent = `${laneStatus} (${Number(data.outside.lane_offset || 0).toFixed(2)})`;
    } else {
      laneStatusValue.style.color = "#94a3b8";
      if (laneStatusNote) laneStatusNote.textContent = "Road markings unconfirmed";
    }
  }

  // Metric 6: Vehicles Now
  if (vehicleCount) vehicleCount.textContent = data.outside.vehicle_count;
  if (trafficLevel) trafficLevel.textContent = `${data.outside.traffic_level} traffic | close ${data.outside.close_vehicle_count || 0}`;

  // Metric 7: Head Pose
  if (headPoseValue) {
    const pose = data.inside.head_pose_direction || "Forward";
    headPoseValue.textContent = pose;
    headPoseValue.style.color = pose === "Forward" ? "#10b981" : (pose === "Unavailable" ? "#94a3b8" : "#f59e0b");
    if (headPoseNote) headPoseNote.textContent = `Gaze direction: ${pose}`;
  }

  // Metric 8: PERCLOS
  if (perclosValue) {
    const pVal = Number(data.inside.perclos || 0).toFixed(1);
    perclosValue.textContent = `${pVal}%`;
    perclosValue.style.color = Number(pVal) >= 25 ? "#ef4444" : "#10b981";
  }

  // Metric 9: Relative Speed
  if (speedEstimateValue) {
    if (data.outside.overspeed_detected) {
      const span = document.createElement("span");
      span.style.color = "#ef4444";
      span.style.fontWeight = "700";
      span.textContent = `${Number(data.outside.estimated_speed_kmh || 0).toFixed(0)} km/h (OVERSPEED)`;
      speedEstimateValue.replaceChildren(span);
    } else if (Number(data.outside.estimated_speed_kmh || 0) > 0) {
      speedEstimateValue.textContent = `${Number(data.outside.estimated_speed_kmh).toFixed(0)} km/h • ${data.outside.relative_speed_estimate || "Stable"}`;
    } else {
      speedEstimateValue.textContent = data.outside.relative_speed_estimate || "Unavailable";
    }
  }

  // Metric 10: Aggressive Risk
  if (aggressiveRiskValue) {
    const aggScore = data.outside.aggressive_driving_score || 0;
    aggressiveRiskValue.textContent = `${aggScore} / 100`;
    aggressiveRiskValue.style.color = aggScore >= 50 ? "#ef4444" : (aggScore > 0 ? "#f59e0b" : "#10b981");
    if (aggressiveRiskNote) {
      aggressiveRiskNote.textContent = data.outside.weaving_detected
        ? "Weaving active"
        : (data.outside.sudden_lane_change ? "Sudden shift" : "Maneuvers stable");
    }
  }

  // Metric 11: Collision TTC & VRU
  if (ttcValue) {
    if (data.outside.ttc_warning && Number(data.outside.ttc_seconds || 0) > 0) {
      const span = document.createElement("span");
      span.style.color = "#ef4444";
      span.style.fontWeight = "700";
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
    ttcNote.style.color = data.outside.vru_risk ? "#ef4444" : "#94a3b8";
  }

  // Metric 12: Environment & Stress
  if (envWeatherValue) {
    envWeatherValue.textContent = data.outside.weather_condition || "Clear Daylight";
  }
  if (trafficSignalValue) {
    const sig = data.outside.traffic_signal && data.outside.traffic_signal !== "NONE" ? data.outside.traffic_signal : "None";
    const stress = data.inside.stress_level || "Normal";
    trafficSignalValue.textContent = `Signal: ${sig} • Stress: ${stress}`;
  }

  // Metric 13: FPS
  if (fpsValue) {
    fpsValue.textContent = `${Number(data.inside_fps).toFixed(1)} / ${Number(data.outside_fps).toFixed(1)}`;
  }

  // AI Reasoning
  renderReasons(data.fused.reasons);
  renderPlayback(data.playback, data.input.mode);
  renderStreamHealth(data.input, data.inside, data.outside, data.feed_health);
}

// API Polling Functions (fallback when WebSocket hasn't pushed recently)
async function fetchState() {
  if (Date.now() - lastWsMessageTime < 3000) {
    return;
  }
  try {
    const response = await fetch("/api/state");
    const data = await response.json();
    applyStateData(data);
  } catch (err) {
    console.warn("fetchState error", err);
  }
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
              fetchInputConfig();
            }
            if (payload.meta.events_version !== undefined && payload.meta.events_version !== lastEventsVersion) {
              lastEventsVersion = payload.meta.events_version;
              fetchRecentEvents();
            }
          }
        }
      } catch (err) {
        console.warn("Mobile WebSocket parse error", err);
      }
    };
    monitoringSocket.onclose = () => {
      setTimeout(initMonitoringWebSocket, 3000);
    };
    monitoringSocket.onerror = () => {
      try { monitoringSocket.close(); } catch (e) {}
    };
  } catch (err) {
    console.warn("Mobile WebSocket init error", err);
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
      if (insideSourceInput) insideSourceInput.value = data.inside_source || "";
      if (outsideSourceInput) outsideSourceInput.value = data.outside_source || "";
      setSelectedModeUI(data.mode || "live");
    }
    setActiveModeUI(data.mode || "live");
    setProcessingState(data.enabled !== false);
    renderValidation(data.validation, selectedMode);
  } catch (err) {
    console.warn("fetchInputConfig error", err);
  } finally {
    isFetchingConfig = false;
  }
}

async function fetchRecentEvents() {
  try {
    const response = await fetch("/api/events?limit=4");
    const data = await response.json();
    renderRecentEvents(data.events || []);
  } catch (err) {
    console.warn("fetchRecentEvents error", err);
  }
}

async function fetchMediaLibrary() {
  try {
    const response = await fetch("/api/media-library");
    if (!response.ok) return;
    const data = await response.json();
    const all = [
      ...(data.samples || []).map((item) => ({ ...item, group: "Sample" })),
      ...(data.uploads || []).map((item) => ({ ...item, group: "Upload" })),
    ];
    for (const [selectEl, defaultHint] of [
      [insideMediaSelect, "Pick saved inside clip..."],
      [outsideMediaSelect, "Pick saved outside clip..."],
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
  } catch (err) {
    console.warn("fetchMediaLibrary error", err);
  }
}

async function fetchRuntimeSettings() {
  try {
    const res = await fetch("/api/settings");
    if (!res.ok) return;
    const s = await res.json();
    if (mobileDeviceBadge) mobileDeviceBadge.textContent = `Device: ${s.device || "cpu"} (${s.yolo_imgsz}px)`;
    document.querySelectorAll(".mobile-profile-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.profile === s.outside_profile);
    });
  } catch (err) {
    console.warn("fetchRuntimeSettings error", err);
  }
}

async function pushRuntimeSettings(payload) {
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      if (mobileDeviceBadge && data.settings) {
        mobileDeviceBadge.textContent = `Device: ${data.settings.device} (${data.settings.yolo_imgsz}px)`;
      }
      setStatus("AI profile updated live");
    }
  } catch (err) {
    setStatus("Failed to update AI profile", true);
  }
}

// User Actions: Apply Config, Controls & Upload
async function applyConfig() {
  setStatus("Updating input mode...");
  isApplyingConfig = true;
  try {
    const response = await fetch("/api/input-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: selectedMode,
        inside_source: insideSourceInput ? insideSourceInput.value.trim() : "",
        outside_source: outsideSourceInput ? outsideSourceInput.value.trim() : "",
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
    if (insideSourceInput) insideSourceInput.value = data.config.inside_source;
    if (outsideSourceInput) outsideSourceInput.value = data.config.outside_source;
    renderValidation(data.config.validation, data.config.mode);
    if (data.config.validation?.warnings?.length) {
      setStatus(`Mode updated. Note: ${data.config.validation.warnings[0]}`, false, "warn");
      return;
    }
    setStatus("Input mode updated successfully");
  } catch (err) {
    setStatus("Failed to communicate with server", true);
  } finally {
    isApplyingConfig = false;
  }
}

async function sendControl(action) {
  try {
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
    if (!hasPendingConfig) {
      setSelectedModeUI(data.config.mode);
    }
    setProcessingState(data.config.enabled, false);
    setStatus(data.message || "Updated");
  } catch (err) {
    setStatus("Control request failed", true);
  }
}

async function updatePlaybackControl(payload) {
  try {
    const res = await fetch("/api/playback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = await res.json();
      renderPlayback(data.playback, activeMode);
    }
  } catch (err) {
    setStatus("Playback control failed", true);
  }
}

async function runFastRecordedScan() {
  const inSrc = insideSourceInput ? insideSourceInput.value.trim() : "";
  const outSrc = outsideSourceInput ? outsideSourceInput.value.trim() : "";
  if (!inSrc && !outSrc) {
    setStatus("Select recorded clips before Fast Scan", true);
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
      fastScanSummary.textContent = `Scanned ${data.samples_analyzed} pts (${data.wall_time_ms} ms) • Peak ${data.peak_level} (${data.peak_score})`;
      fastScanChips.replaceChildren();
      if (!data.highlights || !data.highlights.length) {
        const span = document.createElement("span");
        span.className = "fast-scan-summary";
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
  } catch (err) {
    setStatus("Fast scan error", true);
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
  if (streamName === "inside") {
    if (insideSourceInput) insideSourceInput.value = data.path;
    if (outsideSourceInput && isLiveCameraIndex(outsideSourceInput.value)) {
      outsideSourceInput.value = "";
    }
  } else {
    if (outsideSourceInput) outsideSourceInput.value = data.path;
    if (insideSourceInput && isLiveCameraIndex(insideSourceInput.value)) {
      insideSourceInput.value = "";
    }
  }
  hasPendingConfig = true;
  setSelectedModeUI("recorded");
  renderValidation(data.bundle, "recorded");
  fetchMediaLibrary().catch(() => {});

  const reuseNote = data.deduplicated || data.found ? " (instant reuse)" : "";
  const warn = data.validation?.warning || data.bundle?.warnings?.[0];
  if (warn) {
    setStatus(`Ready${reuseNote}. Warning: ${warn}`, false, "warn");
  } else {
    setStatus(`${streamName === "inside" ? "Inside" : "Outside"} (${fileSizeMB} MB) ready${reuseNote}. Click Apply.`);
  }
}

async function uploadRecording(streamName, inputElement) {
  const file = inputElement.files[0];
  if (!file) {
    setStatus(`Choose a ${streamName} video first`, true);
    return;
  }

  const fileSizeMB = (file.size / (1024 * 1024)).toFixed(1);
  setStatus(`Checking ${streamName} clip (${fileSizeMB} MB)...`);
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
    } catch (e) {
      setStatus(`Upload failed: invalid server response`, true);
      return;
    }

    if (xhr.status < 200 || xhr.status >= 300) {
      setStatus(data.error || "Upload failed", true);
      return;
    }

    handleUploadSuccess(streamName, fileSizeMB, data);
  };

  xhr.onerror = () => {
    setStatus(`Upload network error`, true);
  };

  xhr.send(file);
}

// Event Listeners Initialization
function setupEventListeners() {
  if (liveModeBtn) {
    liveModeBtn.addEventListener("click", () => {
      hasPendingConfig = true;
      setSelectedModeUI("live");
      if (insideSourceInput && !insideSourceInput.value.trim()) insideSourceInput.value = "0";
      if (outsideSourceInput && !outsideSourceInput.value.trim()) outsideSourceInput.value = "1";
      setStatus("Selected live mode. Click Apply to activate.");
    });
  }

  if (recordedModeBtn) {
    recordedModeBtn.addEventListener("click", () => {
      hasPendingConfig = true;
      setSelectedModeUI("recorded");
      if (insideSourceInput && isLiveCameraIndex(insideSourceInput.value)) insideSourceInput.value = "";
      if (outsideSourceInput && isLiveCameraIndex(outsideSourceInput.value)) outsideSourceInput.value = "";
      setStatus("Selected recorded mode. Choose video files or enter paths, then click Apply.");
    });
  }

  if (startBtn) startBtn.addEventListener("click", () => sendControl("start"));
  if (stopBtn) stopBtn.addEventListener("click", () => sendControl("stop"));
  if (applyConfigBtn) applyConfigBtn.addEventListener("click", applyConfig);

  if (uploadInsideBtn && insideUploadInput) {
    uploadInsideBtn.addEventListener("click", () => uploadRecording("inside", insideUploadInput));
  }
  if (uploadOutsideBtn && outsideUploadInput) {
    uploadOutsideBtn.addEventListener("click", () => uploadRecording("outside", outsideUploadInput));
  }

  if (insideSourceInput) insideSourceInput.addEventListener("input", () => { hasPendingConfig = true; });
  if (outsideSourceInput) outsideSourceInput.addEventListener("input", () => { hasPendingConfig = true; });

  if (loadSamplePairBtn) {
    loadSamplePairBtn.addEventListener("click", async () => {
      hasPendingConfig = true;
      setSelectedModeUI("recorded");
      if (insideSourceInput) insideSourceInput.value = "data/test_assets/demo_inside.mp4";
      if (outsideSourceInput) outsideSourceInput.value = "data/test_assets/demo_outside.mp4";
      await applyConfig();
    });
  }

  for (const [sel, inputEl] of [
    [insideMediaSelect, insideSourceInput],
    [outsideMediaSelect, outsideSourceInput],
  ]) {
    if (sel && inputEl) {
      sel.addEventListener("change", () => {
        if (!sel.value) return;
        hasPendingConfig = true;
        inputEl.value = sel.value;
        setStatus("Saved clip selected. Tap Apply.");
      });
    }
  }

  document.querySelectorAll(".mobile-profile-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mobile-profile-btn").forEach((b) => b.classList.toggle("active", b === btn));
      pushRuntimeSettings({ outside_profile: btn.dataset.profile }).then(fetchRuntimeSettings);
    });
  });

  if (calibrateGazeBtn) {
    calibrateGazeBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/calibrate-inside", { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          setStatus(data.message || "Calibrating forward gaze...");
        }
      } catch (err) {
        setStatus("Calibration failed", true);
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

  document.querySelectorAll(".mobile-speed-btn").forEach((btn) => {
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

  setupMobileWebcam("mobileInsideWebcamBtn", "inside", "user");
  setupMobileWebcam("mobileOutsideWebcamBtn", "outside", "environment");
}

function setupMobileWebcam(btnId, streamName, facingMode) {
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
        // Ignore cleanup errors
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
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
      if (interval) clearInterval(interval);
      interval = null;
      closeIngestWs();
      btn.textContent = streamName === "inside" ? "Selfie Cam" : "Rear Cam";
      btn.style.background = "";
      btn.style.color = "";
      return;
    }

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: facingMode }
      });
      btn.textContent = "Stop";
      btn.style.background = "#DC2626";
      btn.style.color = "#F8F3F0";

      hiddenVideo.srcObject = stream;
      await hiddenVideo.play();
      await ensureLiveIngestActive();
      openIngestWs();

      let isSending = false;
      interval = setInterval(() => {
        if (isSending || !stream || hiddenVideo.readyState < hiddenVideo.HAVE_CURRENT_DATA) return;
        ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
        isSending = true;
        canvas.toBlob(async (blob) => {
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
                  headers: { "Content-Type": "image/jpeg" }
                });
              }
            }
          } catch (e) {
            console.warn("Mobile frame send error", e);
          } finally {
            isSending = false;
          }
        }, "image/jpeg", 0.7);
      }, 120);
    } catch (err) {
      alert(`Camera Error: ${err.message}`);
      btn.textContent = streamName === "inside" ? "Selfie Cam" : "Rear Cam";
      btn.style.background = "";
      btn.style.color = "";
    }
  });
}

function attachMobileStreamReconnect(imgId, streamUrl) {
  const img = document.getElementById(imgId);
  if (!img) return;
  img.addEventListener("error", () => {
    console.warn(`Mobile stream dropped for ${streamUrl}. Auto-reconnecting in 1s...`);
    setTimeout(() => {
      img.src = `${streamUrl}?t=${Date.now()}`;
    }, 1000);
  });
}

// Lifecycle Init
document.addEventListener("DOMContentLoaded", () => {
  setupTabNavigation();
  setupEventListeners();
  fetchInputConfig();
  fetchState();
  fetchRecentEvents();
  fetchMediaLibrary();
  fetchRuntimeSettings();
  initMonitoringWebSocket();

  attachMobileStreamReconnect("outsideStreamImg", "/stream/outside");
  attachMobileStreamReconnect("insideStreamImg", "/stream/inside");

  setInterval(() => {
    if (Date.now() - lastWsMessageTime >= 3000) {
      fetchState();
      fetchInputConfig();
      fetchRecentEvents();
    }
  }, 3000);

  // Register PWA Service Worker with mobile scope
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/static/mobile/sw.js", { scope: "/mobile" }).catch(() => {});
  }
});
