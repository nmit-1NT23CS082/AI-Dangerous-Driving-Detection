const incidentGrid = document.getElementById("incidentGrid");
const incidentCount = document.getElementById("incidentCount");
const searchInput = document.getElementById("searchInput");
const severityFilter = document.getElementById("severityFilter");
const categoryFilter = document.getElementById("categoryFilter");
const limitFilter = document.getElementById("limitFilter");
const searchBtn = document.getElementById("searchBtn");
const clearBtn = document.getElementById("clearBtn");
const exportCsvBtn = document.getElementById("exportCsvBtn");
const themeToggleBtn = document.getElementById("themeToggleBtn");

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

function severityClass(level) {
  const normalized = String(level || "low").toLowerCase();
  const safe = ["low", "medium", "high", "critical", "unavailable"].includes(normalized) ? normalized : "low";
  return `pill ${safe}`;
}

function safeSnapshotUrl(url) {
  const value = String(url || "");
  if (value.startsWith("/events-media/") || value.startsWith("data:image/svg+xml")) {
    return value;
  }
  return "";
}

function createReasonList(reasons) {
  const list = document.createElement("ul");
  list.className = "reason-list compact";

  if (!reasons.length) {
    const item = document.createElement("li");
    item.textContent = "No explanation saved";
    list.appendChild(item);
    return list;
  }

  reasons.forEach((reason) => {
    const item = document.createElement("li");
    item.textContent = reason;
    list.appendChild(item);
  });

  return list;
}

function createReplay(event) {
  const details = document.createElement("details");
  details.className = "incident-reasons";
  const summary = document.createElement("summary");
  summary.textContent = "Why this alert? Metadata replay";
  details.appendChild(summary);
  const samples = Array.isArray(event.replay) ? event.replay : [];
  const note = document.createElement("p");
  note.textContent = samples.length ? "Timeline of sampled observations before this alert. No video is stored for this replay; observations are not verified facts." : "No timeline saved for this older event.";
  details.appendChild(note);
  if (!samples.length) return details;
  const slider = document.createElement("input");
  slider.type = "range"; slider.min = "0"; slider.max = String(samples.length - 1); slider.value = "0";
  slider.setAttribute("aria-label", "Replay timeline position");
  const button = document.createElement("button");
  button.type = "button"; button.className = "mode-btn"; button.textContent = "Play timeline";
  const view = document.createElement("div");
  const title = document.createElement("p");
  const health = document.createElement("p");
  const reasons = document.createElement("div");
  view.append(title, health, reasons);
  function show() {
    const item = samples[Number(slider.value)];
    const media = item.inside_media_sec == null && item.outside_media_sec == null ? "" : ` | clip seconds: driver ${item.inside_media_sec ?? "—"}, road ${item.outside_media_sec ?? "—"}`;
    title.textContent = `${item.timestamp || "Time unavailable"}${media} | ${item.level || "Unavailable"} (${item.score ?? "—"})`;
    health.textContent = `Driver: ${item.feed_health?.inside?.reason || "unknown"}; road: ${item.feed_health?.outside?.reason || "unknown"}`;
    reasons.replaceChildren(createReasonList(Array.isArray(item.reasons) ? item.reasons : []));
  }
  let timer = null;
  function stop() { if (timer !== null) clearInterval(timer); timer = null; button.textContent = "Play timeline"; }
  slider.addEventListener("input", show);
  button.addEventListener("click", () => {
    if (timer !== null) { stop(); return; }
    if (Number(slider.value) >= samples.length - 1) slider.value = "0";
    show(); button.textContent = "Pause";
    timer = setInterval(() => {
      if (Number(slider.value) >= samples.length - 1) { stop(); return; }
      slider.value = String(Number(slider.value) + 1); show();
    }, 1000);
  });
  details.addEventListener("toggle", () => { if (!details.open) stop(); });
  details.append(slider, button, view); show();
  return details;
}

function renderIncidents(events) {
  incidentGrid.innerHTML = "";
  incidentCount.textContent = `${events.length} incidents`;

  if (!events.length) {
    const empty = document.createElement("article");
    empty.className = "panel empty-state";
    const label = document.createElement("span");
    label.className = "panel-label";
    label.textContent = "No Results";
    const strong = document.createElement("strong");
    strong.textContent = "Nothing matched this filter";
    const p = document.createElement("p");
    p.textContent = "Try a broader severity or clear the search term.";
    empty.append(label, strong, p);
    incidentGrid.appendChild(empty);
    return;
  }

  events.forEach((event) => {
    const card = document.createElement("article");
    card.className = "panel incident-card";

    const createdAt = new Date(event.created_at);
    const timeLabel = Number.isNaN(createdAt.getTime())
      ? String(event.created_at || "")
      : createdAt.toLocaleString();

    const categoryText = String(event.category || "General Safety");
    const confidencePct = Number(event.confidence ?? 0).toFixed(2);
    const eventId = Number(event.id || 0);

    const cardTop = document.createElement("div");
    cardTop.className = "incident-card-top";
    const headLeft = document.createElement("div");
    const headLabel = document.createElement("span");
    headLabel.className = "panel-label";
    headLabel.textContent = `Incident #${eventId} • ${categoryText}`;
    const headTime = document.createElement("h2");
    headTime.textContent = timeLabel;
    headLeft.append(headLabel, headTime);

    const scoreWrap = document.createElement("div");
    scoreWrap.className = "incident-card-score";
    scoreWrap.style.cssText = "display:flex; flex-direction:column; align-items:flex-end;";
    const scoreRow = document.createElement("div");
    scoreRow.style.cssText = "display:flex; align-items:center; gap:6px;";
    const riskPill = document.createElement("span");
    riskPill.className = severityClass(event.risk_level);
    riskPill.textContent = String(event.risk_level || "Low");
    const scoreStrong = document.createElement("strong");
    scoreStrong.textContent = String(event.risk_score ?? 0);
    scoreRow.append(riskPill, scoreStrong);
    scoreWrap.appendChild(scoreRow);

    if (event.acknowledged) {
      const ackSpan = document.createElement("span");
      ackSpan.className = "pill low";
      ackSpan.style.cssText = "margin-top:4px; font-size:11px;";
      ackSpan.textContent = "✓ Acknowledged";
      scoreWrap.appendChild(ackSpan);
    } else {
      const ackBtn = document.createElement("button");
      ackBtn.className = "ack-btn pill";
      ackBtn.dataset.id = String(eventId);
      ackBtn.type = "button";
      ackBtn.style.cssText = "margin-top:4px; font-size:11px; cursor:pointer; background:#2563eb; color:white; border:none; padding:3px 8px;";
      ackBtn.title = "Mark incident as reviewed";
      ackBtn.textContent = "Acknowledge";
      scoreWrap.appendChild(ackBtn);
    }
    cardTop.append(headLeft, scoreWrap);

    const summaryGrid = document.createElement("div");
    summaryGrid.className = "incident-summary-grid";
    for (const [labelText, valText] of [
      ["Inside State", String(event.inside_status || "Unknown")],
      ["Outside Traffic", String(event.outside_traffic || "Unknown")],
      ["Heuristic coverage (not accuracy)", confidencePct],
    ]) {
      const box = document.createElement("div");
      const lbl = document.createElement("span");
      lbl.className = "panel-label";
      lbl.textContent = labelText;
      const p = document.createElement("p");
      p.textContent = valText;
      box.append(lbl, p);
      summaryGrid.appendChild(box);
    }

    const snapGrid = document.createElement("div");
    snapGrid.className = "snapshot-grid";
    for (const [capText, snapUrl] of [
      ["Inside snapshot", safeSnapshotUrl(event.inside_snapshot_url)],
      ["Outside snapshot", safeSnapshotUrl(event.outside_snapshot_url)],
    ]) {
      const fig = document.createElement("figure");
      fig.className = "snapshot-card";
      const img = document.createElement("img");
      if (snapUrl) img.src = snapUrl;
      img.alt = `${capText} for incident ${eventId}`;
      img.loading = "lazy";
      const figcap = document.createElement("figcaption");
      figcap.textContent = capText;
      fig.append(img, figcap);
      snapGrid.appendChild(fig);
    }

    const reasonHead = document.createElement("div");
    reasonHead.className = "incident-reasons";
    const reasonLbl = document.createElement("span");
    reasonLbl.className = "panel-label";
    reasonLbl.textContent = "Reasons";
    reasonHead.appendChild(reasonLbl);

    card.append(cardTop, summaryGrid, snapGrid, reasonHead);
    card.appendChild(createReasonList(event.reasons || []));
    card.appendChild(createReplay(event));
    incidentGrid.appendChild(card);
  });
}

async function fetchIncidents() {
  const params = new URLSearchParams({
    limit: limitFilter.value,
  });

  if (severityFilter.value && severityFilter.value !== "All") {
    params.set("risk_level", severityFilter.value);
  }

  if (categoryFilter && categoryFilter.value) {
    params.set("category", categoryFilter.value);
  }

  const searchValue = searchInput.value.trim();
  if (searchValue) {
    params.set("search", searchValue);
  }

  if (exportCsvBtn) {
    exportCsvBtn.href = `/api/events/export-csv?${params.toString()}`;
  }

  const response = await fetch(`/api/events?${params.toString()}`);
  const data = await response.json();
  renderIncidents(data.events || []);
}

function clearFilters() {
  searchInput.value = "";
  severityFilter.value = "All";
  if (categoryFilter) categoryFilter.value = "";
  limitFilter.value = "24";
  if (window.location.search) {
    window.history.replaceState(null, "", window.location.pathname);
  }
  fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
}

searchBtn.addEventListener("click", () => {
  fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
});

clearBtn.addEventListener("click", clearFilters);

searchInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
  }
});

severityFilter.addEventListener("change", () => {
  fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
});

if (categoryFilter) {
  categoryFilter.addEventListener("change", () => {
    fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
  });
}

limitFilter.addEventListener("change", () => {
  fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
});

if (incidentGrid) {
  incidentGrid.addEventListener("click", async (e) => {
    const btn = e.target.closest(".ack-btn");
    if (!btn) return;
    const eventId = btn.getAttribute("data-id");
    if (!eventId) return;
    btn.disabled = true;
    btn.textContent = "Saving...";
    try {
      const res = await fetch(`/api/events/${eventId}/acknowledge`, { method: "POST" });
      if (res.ok) {
        const badge = document.createElement("span");
        badge.className = "pill low";
        badge.style.cssText = "margin-top:4px; font-size:11px;";
        badge.textContent = "✓ Acknowledged";
        btn.replaceWith(badge);
      } else {
        btn.textContent = "Retry";
        btn.disabled = false;
      }
    } catch (err) {
      console.error("Ack error", err);
      btn.textContent = "Retry";
      btn.disabled = false;
    }
  });
}

const initialQuery = new URLSearchParams(window.location.search).get("search");
if (initialQuery) {
  searchInput.value = initialQuery;
}

fetchIncidents().catch((error) => console.error("Incident refresh failed", error));
