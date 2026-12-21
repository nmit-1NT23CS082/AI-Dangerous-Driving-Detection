document.addEventListener("DOMContentLoaded", () => {
  const kpiTotalEvents = document.getElementById("kpiTotalEvents");
  const kpiCriticalEvents = document.getElementById("kpiCriticalEvents");
  const kpiAvgScore = document.getElementById("kpiAvgScore");
  const kpiAckRate = document.getElementById("kpiAckRate");
  const kpiAckCount = document.getElementById("kpiAckCount");
  const kpiAckTotal = document.getElementById("kpiAckTotal");
  const timelineContainer = document.getElementById("timelineContainer");
  const timelineSvg = document.getElementById("timelineSvg");
  const timelineTooltip = document.getElementById("timelineTooltip");
  const riskLevelBars = document.getElementById("riskLevelBars");
  const categoryBars = document.getElementById("categoryBars");
  const driverStateBars = document.getElementById("driverStateBars");
  const trafficBars = document.getElementById("trafficBars");
  const quickTableBody = document.getElementById("quickTableBody");
  const refreshBtn = document.getElementById("refreshBtn");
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

  let isLoadingAnalytics = false;
  let lastTrendSig = "";
  let lastQuickTableSig = "";
  let isHoveringTimeline = false;

  if (timelineContainer) {
    timelineContainer.addEventListener("mouseenter", () => { isHoveringTimeline = true; });
    timelineContainer.addEventListener("mouseleave", () => {
      isHoveringTimeline = false;
      if (timelineTooltip) timelineTooltip.classList.add("hidden");
    });
  }

  function escapeXml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function safeRiskClass(level) {
    const normalized = String(level || "low").toLowerCase();
    return ["low", "medium", "high", "critical", "unavailable"].includes(normalized) ? normalized : "low";
  }

  async function loadAnalytics() {
    if (isLoadingAnalytics) return;
    isLoadingAnalytics = true;
    try {
      const [analyticsRes, eventsRes] = await Promise.all([
        fetch("/api/analytics"),
        fetch("/api/events?limit=15"),
      ]);

      if (!analyticsRes.ok || !eventsRes.ok) {
        throw new Error("Failed to fetch analytics data");
      }

      const data = await analyticsRes.json();
      const eventsData = await eventsRes.json();

      renderKPIs(data);
      renderTimeline(data.score_trend || []);
      renderBarGroup(riskLevelBars, formatRiskLevelData(data.risk_levels), getRiskColor);
      renderBarGroup(categoryBars, data.categories || [], () => "var(--brand)");
      renderBarGroup(driverStateBars, (data.driver_states || []).map(d => ({ label: d.status, count: d.count })), () => "#014BAA");
      renderBarGroup(trafficBars, (data.traffic_levels || []).map(t => ({ label: t.traffic, count: t.count })), () => "#0369A1");
      renderQuickTable(eventsData.events || []);
    } catch (err) {
      console.error("Analytics load error:", err);
    } finally {
      isLoadingAnalytics = false;
    }
  }

  function renderKPIs(data) {
    kpiTotalEvents.textContent = data.total_events || 0;
    kpiCriticalEvents.textContent = data.critical_count || 0;
    kpiAvgScore.textContent = (data.average_risk_score || 0).toFixed(1);

    const total = data.total_events || 0;
    const ack = data.acknowledged_count || 0;
    const rate = total > 0 ? `${Math.round((ack / total) * 100)}%` : "—";
    kpiAckRate.textContent = rate;
    kpiAckCount.textContent = ack;
    kpiAckTotal.textContent = total;
  }

  function formatRiskLevelData(levelsObj) {
    levelsObj = levelsObj || {};
    return [
      { label: "Critical (85-100 / Escalated)", count: levelsObj["Critical"] || 0, key: "Critical" },
      { label: "High (60-84 / Partial)", count: levelsObj["High"] || 0, key: "High" },
      { label: "Medium (30-59)", count: levelsObj["Medium"] || 0, key: "Medium" },
      { label: "Low (0-29)", count: levelsObj["Low"] || 0, key: "Low" },
    ];
  }

  function getRiskColor(item) {
    const key = item.key || item.label || "";
    if (key.includes("Critical")) return "var(--critical)";
    if (key.includes("High")) return "var(--high)";
    if (key.includes("Medium")) return "var(--warn)";
    return "var(--good)";
  }

  function renderBarGroup(container, items, colorFn) {
    container.innerHTML = "";
    if (!items || items.length === 0) {
      const empty = document.createElement("p");
      empty.style.cssText = "color: var(--muted); font-size: 0.85rem;";
      empty.textContent = "No records logged yet.";
      container.appendChild(empty);
      return;
    }

    const maxCount = Math.max(...items.map(i => i.count || 0), 1);

    items.forEach(item => {
      const label = String(item.label || item.category || "Unknown");
      const count = Number(item.count || 0);
      const pct = Math.round((count / maxCount) * 100);
      const color = colorFn(item);

      const row = document.createElement("div");
      row.className = "bar-row";
      const lbl = document.createElement("span");
      lbl.className = "bar-label";
      lbl.title = label;
      lbl.textContent = label;
      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = `${pct}%`;
      fill.style.background = color;
      track.appendChild(fill);
      const cnt = document.createElement("span");
      cnt.className = "bar-count";
      cnt.textContent = String(count);
      row.append(lbl, track, cnt);
      container.appendChild(row);
    });
  }

  function renderTimeline(trend) {
    if (!trend || trend.length === 0) {
      if (lastTrendSig === "empty") return;
      lastTrendSig = "empty";
      if (timelineTooltip) timelineTooltip.classList.add("hidden");
      timelineSvg.innerHTML = `
        <text x="450" y="120" text-anchor="middle" fill="var(--muted)" font-size="16" font-family="sans-serif">
          No incident history available yet. Events will appear as driving sessions are analyzed.
        </text>
      `;
      return;
    }

    const sig = JSON.stringify(trend);
    if (sig === lastTrendSig || isHoveringTimeline) {
      return;
    }
    lastTrendSig = sig;

    const width = 900;
    const height = 240;
    const padX = 50;
    const padY = 25;
    const plotW = width - 2 * padX;
    const plotH = height - 2 * padY;

    let svgHtml = `
      <defs>
        <linearGradient id="trendGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#014BAA" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#014BAA" stop-opacity="0.02"/>
        </linearGradient>
      </defs>

      <!-- Background Bands -->
      <rect x="${padX}" y="${padY}" width="${plotW}" height="${plotH * 0.15}" fill="rgba(220,38,38,0.06)"/>
      <rect x="${padX}" y="${padY + plotH * 0.15}" width="${plotW}" height="${plotH * 0.25}" fill="rgba(220,104,3,0.05)"/>
      <rect x="${padX}" y="${padY + plotH * 0.40}" width="${plotW}" height="${plotH * 0.30}" fill="rgba(217,119,6,0.04)"/>
      <rect x="${padX}" y="${padY + plotH * 0.70}" width="${plotW}" height="${plotH * 0.30}" fill="rgba(13,148,104,0.04)"/>

      <!-- Grid lines -->
      <line x1="${padX}" y1="${padY}" x2="${width - padX}" y2="${padY}" stroke="var(--border)" stroke-dasharray="3"/>
      <text x="${padX - 8}" y="${padY + 4}" font-size="10" fill="#DC2626" text-anchor="end" font-weight="700">100</text>

      <line x1="${padX}" y1="${padY + plotH * 0.15}" x2="${width - padX}" y2="${padY + plotH * 0.15}" stroke="var(--border)" stroke-dasharray="3"/>
      <text x="${padX - 8}" y="${padY + plotH * 0.15 + 4}" font-size="10" fill="#DC2626" text-anchor="end">85</text>

      <line x1="${padX}" y1="${padY + plotH * 0.40}" x2="${width - padX}" y2="${padY + plotH * 0.40}" stroke="var(--border)" stroke-dasharray="3"/>
      <text x="${padX - 8}" y="${padY + plotH * 0.40 + 4}" font-size="10" fill="#DC6803" text-anchor="end">60</text>

      <line x1="${padX}" y1="${padY + plotH * 0.70}" x2="${width - padX}" y2="${padY + plotH * 0.70}" stroke="var(--border)" stroke-dasharray="3"/>
      <text x="${padX - 8}" y="${padY + plotH * 0.70 + 4}" font-size="10" fill="#D97706" text-anchor="end">30</text>

      <line x1="${padX}" y1="${height - padY}" x2="${width - padX}" y2="${height - padY}" stroke="var(--border)"/>
      <text x="${padX - 8}" y="${height - padY + 4}" font-size="10" fill="#0D9468" text-anchor="end" font-weight="700">0</text>
    `;

    const points = trend.map((d, i) => {
      const x = padX + (trend.length > 1 ? (i / (trend.length - 1)) * plotW : plotW / 2);
      const y = padY + plotH - (Math.min(Math.max(d.score, 0), 100) / 100) * plotH;
      return { x, y, ...d };
    });

    const pathD = points.reduce((acc, pt, i) => `${acc} ${i === 0 ? "M" : "L"} ${pt.x} ${pt.y}`, "");
    const areaD = `${pathD} L ${points[points.length - 1].x} ${height - padY} L ${points[0].x} ${height - padY} Z`;

    svgHtml += `
      <path d="${areaD}" fill="url(#trendGrad)"/>
      <path d="${pathD}" fill="none" stroke="#014BAA" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    `;

    points.forEach((pt) => {
      const nodeColor = pt.score >= 85 ? "#DC2626" : pt.score >= 60 ? "#DC6803" : pt.score >= 30 ? "#D97706" : "#0D9468";
      const titleText = escapeXml(`Event #${pt.id} [${pt.time}]: ${pt.level} (${pt.score}) - ${pt.category}`);
      svgHtml += `
        <circle class="trend-node" cx="${pt.x}" cy="${pt.y}" r="5" fill="${nodeColor}" stroke="#ffffff" stroke-width="2"
          style="cursor: pointer;"
          data-id="${escapeXml(pt.id)}"
          data-time="${escapeXml(pt.time)}"
          data-level="${escapeXml(pt.level)}"
          data-score="${escapeXml(pt.score)}"
          data-category="${escapeXml(pt.category)}">
          <title>${titleText}</title>
        </circle>
      `;
    });

    timelineSvg.innerHTML = svgHtml;

    const showNodeTooltip = (node, clientX, clientY) => {
      if (!timelineTooltip || !timelineContainer) return;
      const evId = node.dataset.id || "";
      const evTime = node.dataset.time || "";
      const evLevel = node.dataset.level || "";
      const evScore = node.dataset.score || "0";
      const evCategory = node.dataset.category || "General";

      timelineTooltip.replaceChildren();
      const head = document.createElement("strong");
      head.style.display = "block";
      head.textContent = `Event #${evId} • ${evLevel} (${evScore})`;
      const meta = document.createElement("span");
      meta.style.cssText = "display:block; color:var(--muted); margin-top:2px;";
      meta.textContent = `${evCategory} • ${evTime}`;
      const hint = document.createElement("span");
      hint.style.cssText = "display:block; color:var(--brand); margin-top:3px; font-weight:600;";
      hint.textContent = "Click to filter incidents";
      timelineTooltip.append(head, meta, hint);
      timelineTooltip.classList.remove("hidden");

      const rect = timelineContainer.getBoundingClientRect();
      const left = Math.min(Math.max(12, clientX - rect.left + 12), Math.max(12, rect.width - 210));
      const top = Math.min(Math.max(8, clientY - rect.top - 58), Math.max(8, rect.height - 70));
      timelineTooltip.style.left = `${left}px`;
      timelineTooltip.style.top = `${top}px`;
    };

    timelineSvg.querySelectorAll(".trend-node").forEach((node) => {
      node.addEventListener("mouseenter", (e) => {
        node.setAttribute("r", "7");
        showNodeTooltip(node, e.clientX, e.clientY);
      });
      node.addEventListener("mousemove", (e) => {
        showNodeTooltip(node, e.clientX, e.clientY);
      });
      node.addEventListener("mouseleave", () => {
        node.setAttribute("r", "5");
        if (timelineTooltip) timelineTooltip.classList.add("hidden");
      });
      node.addEventListener("click", () => {
        const category = node.dataset.category || "";
        const level = node.dataset.level || "";
        const query = category && category !== "General" ? category : level;
        window.location.href = query ? `/incidents?search=${encodeURIComponent(query)}` : "/incidents";
      });
    });
  }

  function renderQuickTable(events) {
    const sig = JSON.stringify(events || []);
    if (sig === lastQuickTableSig) return;
    lastQuickTableSig = sig;
    quickTableBody.innerHTML = "";
    if (!events || events.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 8;
      td.style.cssText = "text-align: center; color: var(--muted); padding: 24px;";
      td.textContent = "No safety events recorded yet.";
      tr.appendChild(td);
      quickTableBody.appendChild(tr);
      return;
    }

    events.forEach(ev => {
      const tr = document.createElement("tr");
      const timeStr = String(ev.created_at || "").replace("T", " ");
      const isAck = Boolean(ev.acknowledged);
      const reasonStr = (ev.reasons && ev.reasons.length > 0) ? String(ev.reasons[0]) : "Normal observation";

      const tdId = document.createElement("td");
      tdId.style.fontWeight = "700";
      tdId.textContent = `#${Number(ev.id || 0)}`;

      const tdTime = document.createElement("td");
      tdTime.style.cssText = "font-size: 0.82rem; color: var(--muted);";
      tdTime.textContent = timeStr;

      const tdSev = document.createElement("td");
      const sevSpan = document.createElement("span");
      sevSpan.className = `pill ${safeRiskClass(ev.risk_level)}`;
      sevSpan.textContent = String(ev.risk_level || "Low");
      tdSev.appendChild(sevSpan);

      const tdScore = document.createElement("td");
      tdScore.style.fontWeight = "700";
      tdScore.textContent = String(ev.risk_score ?? 0);

      const tdCat = document.createElement("td");
      tdCat.textContent = String(ev.category || "General");

      const tdReason = document.createElement("td");
      tdReason.style.cssText = "max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;";
      tdReason.title = reasonStr;
      tdReason.textContent = reasonStr;

      const tdStatus = document.createElement("td");
      const stSpan = document.createElement("span");
      stSpan.className = isAck ? "ack-badge" : "unack-badge";
      stSpan.textContent = isAck ? "✓ Acknowledged" : "● Unreviewed";
      tdStatus.appendChild(stSpan);

      const tdAct = document.createElement("td");
      if (isAck) {
        const doneSpan = document.createElement("span");
        doneSpan.style.cssText = "color:var(--muted); font-size:0.75rem;";
        doneSpan.textContent = "Done";
        tdAct.appendChild(doneSpan);
      } else {
        const btn = document.createElement("button");
        btn.className = "ack-btn";
        btn.type = "button";
        btn.dataset.id = String(ev.id);
        btn.textContent = "Acknowledge";
        btn.addEventListener("click", async (e) => {
          const id = e.currentTarget.getAttribute("data-id");
          if (!id) return;
          try {
            btn.disabled = true;
            btn.textContent = "Updating...";
            const res = await fetch(`/api/events/${id}/acknowledge`, { method: "POST" });
            if (res.ok) {
              loadAnalytics();
            } else {
              btn.textContent = "Failed";
              btn.disabled = false;
            }
          } catch (err) {
            console.error("Ack error:", err);
            btn.textContent = "Error";
            btn.disabled = false;
          }
        });
        tdAct.appendChild(btn);
      }

      tr.append(tdId, tdTime, tdSev, tdScore, tdCat, tdReason, tdStatus, tdAct);
      quickTableBody.appendChild(tr);
    });
  }

  refreshBtn.addEventListener("click", loadAnalytics);
  loadAnalytics();
  setInterval(loadAnalytics, 6000);
});
