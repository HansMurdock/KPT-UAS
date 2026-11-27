/**
 * RENDERFARM HPC — Precision Live Workstation Client
 * - Dual-layer Canvas (Pixel Buffer + 60 FPS Worker Bounding Boxes & Fault Flash)
 * - Hover Pixel & Tile Coordinate Inspector HUD
 * - Chaos Kill Node Control (SVG-only, zero emoji)
 * - Side-by-Side Comparison (1 Node vs N Nodes)
 * - Accessible Real-Time Chart.js Telemetry with Pause/Resume Stream
 */

const state = {
  ws: null,
  scenes: [],
  workers: {},
  primaryJob: null,
  compareSingleJob: null,
  compareParallelJob: null,
  telemetryPaused: false,
  reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  activeBoxes: {
    primary: new Map(),
    compare_1: new Map(),
    compare_n: new Map(),
  },
  failedFlashes: {
    primary: [],
    compare_1: [],
    compare_n: [],
  },
  telemetry: {
    labels: [],
    throughput: [],
    latency: [],
    avgCpu: [],
  },
  charts: {},
  lastFullSha: "",
};

const ICON_KILL_SVG = `<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" aria-hidden="true"><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/><line x1="12" y1="2" x2="12" y2="12"/></svg>`;

const el = {
  wsStatusChip: document.getElementById("wsStatusChip"),
  wsBadgeText: document.getElementById("wsBadgeText"),
  kpiWorkers: document.getElementById("kpiWorkers"),
  kpiAvgCpu: document.getElementById("kpiAvgCpu"),
  kpiProgress: document.getElementById("kpiProgress"),
  kpiTiles: document.getElementById("kpiTiles"),
  kpiElapsed: document.getElementById("kpiElapsed"),
  kpiIntegrity: document.getElementById("kpiIntegrity"),
  kpiThroughput: document.getElementById("kpiThroughput"),
  kpiMpix: document.getElementById("kpiMpix"),
  kpiLatency: document.getElementById("kpiLatency"),
  kpiCompute: document.getElementById("kpiCompute"),
  kpiRequeued: document.getElementById("kpiRequeued"),
  kpiTimeout: document.getElementById("kpiTimeout"),
  faultMetricCell: document.getElementById("faultMetricCell"),
  jobStatusBadge: document.getElementById("jobStatusBadge"),
  engineBadge: document.getElementById("engineBadge"),
  sceneSelect: document.getElementById("sceneSelect"),
  sceneDesc: document.getElementById("sceneDesc"),
  resolutionSelect: document.getElementById("resolutionSelect"),
  tileSizeSelect: document.getElementById("tileSizeSelect"),
  sppSelect: document.getElementById("sppSelect"),
  schedSelect: document.getElementById("schedSelect"),
  specTileSummary: document.getElementById("specTileSummary"),
  specOrder: document.getElementById("specOrder"),
  btnStartRender: document.getElementById("btnStartRender"),
  btnCancelRender: document.getElementById("btnCancelRender"),
  progressBarTrack: document.getElementById("progressBarTrack"),
  mainProgressBar: document.getElementById("mainProgressBar"),
  outputActions: document.getElementById("outputActions"),
  btnDownloadPng: document.getElementById("btnDownloadPng"),
  btnCopySha: document.getElementById("btnCopySha"),
  shaBadge: document.getElementById("shaBadge"),
  workerList: document.getElementById("workerList"),
  workerLegend: document.getElementById("workerLegend"),
  btnSpawnWorker: document.getElementById("btnSpawnWorker"),
  eventLog: document.getElementById("eventLog"),
  btnClearLog: document.getElementById("btnClearLog"),
  canvasTitle: document.getElementById("canvasTitle"),
  canvasMeta: document.getElementById("canvasMeta"),
  canvasEmptyOverlay: document.getElementById("canvasEmptyOverlay"),
  chkShowBoxes: document.getElementById("chkShowBoxes"),
  chkShowGrid: document.getElementById("chkShowGrid"),
  btnFullscreen: document.getElementById("btnFullscreen"),
  primaryStage: document.getElementById("primaryStage"),
  primaryPixels: document.getElementById("primaryPixels"),
  primaryOverlay: document.getElementById("primaryOverlay"),
  cursorHud: document.getElementById("cursorHud"),
  hudCoords: document.getElementById("hudCoords"),
  hudTile: document.getElementById("hudTile"),
  // Compare
  compareResSelect: document.getElementById("compareResSelect"),
  btnStartCompare: document.getElementById("btnStartCompare"),
  compareSpeedup: document.getElementById("compareSpeedup"),
  compareSingleStat: document.getElementById("compareSingleStat"),
  compareParallelStat: document.getElementById("compareParallelStat"),
  cmpLeftMeta: document.getElementById("cmpLeftMeta"),
  cmpRightMeta: document.getElementById("cmpRightMeta"),
  cmpRightBadge: document.getElementById("cmpRightBadge"),
  cmpLeftBar: document.getElementById("cmpLeftBar"),
  cmpRightBar: document.getElementById("cmpRightBar"),
  cmpLeftPixels: document.getElementById("cmpLeftPixels"),
  cmpLeftOverlay: document.getElementById("cmpLeftOverlay"),
  cmpRightPixels: document.getElementById("cmpRightPixels"),
  cmpRightOverlay: document.getElementById("cmpRightOverlay"),
  // Telemetry
  btnPauseTelemetry: document.getElementById("btnPauseTelemetry"),
  telSummaryThroughput: document.getElementById("telSummaryThroughput"),
  telSummaryBalance: document.getElementById("telSummaryBalance"),
};

// ---------------------------------------------------------------------------
// Console Logger (Clean Monospace Rows, Zero Emojis)
// ---------------------------------------------------------------------------
function addLog(text, level = "info") {
  const now = new Date().toLocaleTimeString("en-GB", { hour12: false });
  const row = document.createElement("div");
  row.className = `log-entry ${level === "ok" ? "is-ok" : level === "warn" ? "is-warn" : level === "err" ? "is-err" : ""}`;
  row.innerHTML = `<span class="log-time">${now}</span><span class="log-msg"></span>`;
  row.querySelector(".log-msg").textContent = text;
  el.eventLog.prepend(row);
  while (el.eventLog.children.length > 90) {
    el.eventLog.removeChild(el.eventLog.lastChild);
  }
}

// ---------------------------------------------------------------------------
// Accessible Tab Switching
// ---------------------------------------------------------------------------
document.querySelectorAll(".mode-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-tab").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ---------------------------------------------------------------------------
// Config Spec Live Preview
// ---------------------------------------------------------------------------
function updateConfigPreview() {
  const res = parseInt(el.resolutionSelect.value, 10);
  const tsize = parseInt(el.tileSizeSelect.value, 10);
  const count = Math.ceil(res / tsize) * Math.ceil(res / tsize);
  el.specTileSummary.textContent = `${count.toLocaleString("en-US")} tiles`;
  el.specOrder.textContent =
    el.schedSelect.value === "static" ? "Scanline Block" : "Spiral Center-Out";
  el.btnStartRender.querySelector("span").textContent =
    res === 4096 ? "Start 4K Render" : res === 2048 ? "Start 2K Render" : "Start 1K Render";
}

[el.resolutionSelect, el.tileSizeSelect, el.schedSelect].forEach((sel) => {
  sel.addEventListener("change", updateConfigPreview);
});

// ---------------------------------------------------------------------------
// Canvas Rendering, Interactive Coordinate HUD & Fullscreen
// ---------------------------------------------------------------------------
function getCanvasTarget(tag) {
  if (tag === "compare_1") {
    return { px: el.cmpLeftPixels, ov: el.cmpLeftOverlay, job: state.compareSingleJob };
  }
  if (tag === "compare_n") {
    return { px: el.cmpRightPixels, ov: el.cmpRightOverlay, job: state.compareParallelJob };
  }
  return { px: el.primaryPixels, ov: el.primaryOverlay, job: state.primaryJob };
}

function clearCanvasForJob(tag, job) {
  const target = getCanvasTarget(tag);
  const pCtx = target.px.getContext("2d");
  pCtx.fillStyle = "#060607";
  pCtx.fillRect(0, 0, target.px.width, target.px.height);
  const oCtx = target.ov.getContext("2d");
  oCtx.clearRect(0, 0, target.ov.width, target.ov.height);
  state.activeBoxes[tag].clear();
  state.failedFlashes[tag] = [];

  if (tag === "primary") {
    el.canvasEmptyOverlay.classList.add("hidden");
    el.outputActions.classList.add("hidden");
    el.canvasTitle.textContent = job.scene_name;
    el.canvasMeta.textContent = `${job.width}×${job.height} px · Tile ${job.tile_size}px (${job.total_tiles.toLocaleString("en-US")} tiles) · ${job.scheduling_mode.toUpperCase()}`;
  }
}

function paintTileToCanvas(ev) {
  const tag = ev.tag || "primary";
  const target = getCanvasTarget(tag);
  const job = target.job;
  if (!job) return;

  const scaleX = target.px.width / job.width;
  const scaleY = target.px.height / job.height;
  const img = new Image();
  img.onload = () => {
    const ctx = target.px.getContext("2d");
    ctx.drawImage(
      img,
      ev.x * scaleX,
      ev.y * scaleY,
      Math.ceil(ev.w * scaleX),
      Math.ceil(ev.h * scaleY)
    );
  };
  img.src = `data:image/png;base64,${ev.rgb_png_b64}`;
}

function drawOverlayForTag(tag, nowMs) {
  const target = getCanvasTarget(tag);
  const job = target.job;
  const ctx = target.ov.getContext("2d");
  const W = target.ov.width;
  const H = target.ov.height;
  ctx.clearRect(0, 0, W, H);
  if (!job) return;

  const scaleX = W / job.width;
  const scaleY = H / job.height;

  if (tag === "primary" && el.chkShowGrid.checked) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
    ctx.lineWidth = 1;
    const stepX = job.tile_size * scaleX;
    const stepY = job.tile_size * scaleY;
    for (let x = 0; x <= W; x += stepX) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 0; y <= H; y += stepY) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
  }

  // Signal Crimson Re-Queue Alerts
  const flashes = state.failedFlashes[tag];
  for (let i = flashes.length - 1; i >= 0; i--) {
    const f = flashes[i];
    if (nowMs > f.expiresAt) {
      flashes.splice(i, 1);
      continue;
    }
    const pulse = state.reducedMotion ? 0.65 : 0.45 + 0.4 * Math.sin(nowMs / 85);
    const rx = f.x * scaleX;
    const ry = f.y * scaleY;
    const rw = f.w * scaleX;
    const rh = f.h * scaleY;

    ctx.fillStyle = `rgba(244, 63, 94, ${0.22 + 0.24 * pulse})`;
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(rx + 1, ry + 1, rw - 2, rh - 2);

    ctx.fillStyle = "#f43f5e";
    const ly = ry >= 16 ? ry - 16 : ry + 2;
    ctx.fillRect(rx, ly, Math.max(rw, 66), 15);
    ctx.fillStyle = "#ffffff";
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillText("RE-QUEUE", rx + 4, ly + 11);
  }

  if (tag === "primary" && !el.chkShowBoxes.checked) return;

  // Active Worker Bucket Reticles
  const boxes = state.activeBoxes[tag];
  boxes.forEach((b) => {
    const rx = b.x * scaleX;
    const ry = b.y * scaleY;
    const rw = b.w * scaleX;
    const rh = b.h * scaleY;

    ctx.strokeStyle = b.color;
    ctx.lineWidth = b.retry_count > 0 ? 2.5 : 1.75;
    ctx.strokeRect(rx + 1, ry + 1, rw - 2, rh - 2);

    // Crisp CAD corner brackets
    const corner = Math.min(9, rw * 0.25);
    ctx.fillStyle = b.color;
    ctx.fillRect(rx, ry, corner, 2.5);
    ctx.fillRect(rx, ry, 2.5, corner);
    ctx.fillRect(rx + rw - corner, ry + rh - 2.5, corner, 2.5);
    ctx.fillRect(rx + rw - 2.5, ry + rh - corner, 2.5, corner);

    const label = b.retry_count > 0 ? `${b.worker_id} [R]` : b.worker_id;
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    const textW = ctx.measureText(label).width + 8;
    const ly = ry >= 15 ? ry - 15 : ry + 2;
    ctx.fillStyle = b.color;
    ctx.fillRect(rx, ly, textW, 14);
    ctx.fillStyle = "#0f0f0f";
    ctx.fillText(label, rx + 4, ly + 10);
  });
}

function animationLoop(nowMs) {
  if (!document.hidden) {
    drawOverlayForTag("primary", nowMs);
    drawOverlayForTag("compare_1", nowMs);
    drawOverlayForTag("compare_n", nowMs);
  }
  requestAnimationFrame(animationLoop);
}
requestAnimationFrame(animationLoop);

// Hover Pixel & Tile Coordinate Inspector
el.primaryStage.addEventListener("mousemove", (e) => {
  const job = state.primaryJob;
  if (!job) return;
  const rect = el.primaryStage.getBoundingClientRect();
  const nx = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / rect.height));
  const px = Math.floor(nx * job.width);
  const py = Math.floor(ny * job.height);
  const col = Math.floor(px / job.tile_size);
  const row = Math.floor(py / job.tile_size);
  el.hudCoords.textContent = `XY ${px}, ${py}`;
  el.hudTile.textContent = `Tile [${col}, ${row}]`;
  el.cursorHud.classList.remove("hidden");
});

el.primaryStage.addEventListener("mouseleave", () => {
  el.cursorHud.classList.add("hidden");
});

el.btnFullscreen.addEventListener("click", () => {
  if (!document.fullscreenElement) {
    el.primaryStage.requestFullscreen?.();
  } else {
    document.exitFullscreen?.();
  }
});

// ---------------------------------------------------------------------------
// UI State Renderers
// ---------------------------------------------------------------------------
function renderScenesDropdown(scenes) {
  // Prioritize 3D Ray Tracing Studio first (Blueprint Opsi A recommended)
  const order = { raytrace_studio: 0, mandelbulb_3d: 1, raytrace_orbital: 2, mandelbrot_cosmic: 3 };
  const sorted = [...scenes].sort((a, b) => (order[a.id] ?? 99) - (order[b.id] ?? 99));
  state.scenes = sorted;
  const prev = el.sceneSelect.value;
  el.sceneSelect.innerHTML = "";
  sorted.forEach((sc) => {
    const opt = document.createElement("option");
    opt.value = sc.id;
    opt.textContent = sc.name;
    el.sceneSelect.appendChild(opt);
  });
  if (prev && sorted.some((s) => s.id === prev)) {
    el.sceneSelect.value = prev;
  }
  updateSceneDescription();
}

function updateSceneDescription() {
  const sc = state.scenes.find((s) => s.id === el.sceneSelect.value);
  if (!sc) return;
  el.sceneDesc.textContent = sc.description;
  el.engineBadge.textContent =
    sc.engine === "raytracing_3d"
      ? "RAYTRACE 3D"
      : sc.engine === "mandelbulb_3d"
        ? "MANDELBULB"
        : "MANDELBROT";
}
el.sceneSelect.addEventListener("change", updateSceneDescription);

function renderWorkersUI() {
  const workersArr = Object.values(state.workers).sort((a, b) =>
    a.worker_id.localeCompare(b.worker_id, undefined, { numeric: true })
  );
  const alive = workersArr.filter((w) => w.status === "ALIVE");
  el.kpiWorkers.textContent = `${alive.length} / ${workersArr.length}`;

  if (workersArr.length === 0) {
    el.workerList.innerHTML = '<div class="empty-note">Belum ada worker node terhubung. Jalankan launcher lokal atau Docker Compose.</div>';
    el.workerLegend.innerHTML = '<span class="mono-dim">Menunggu registrasi worker...</span>';
    return;
  }

  el.workerList.innerHTML = "";
  el.workerLegend.innerHTML = "";

  workersArr.forEach((w) => {
    const isAlive = w.status === "ALIVE";
    const cpuPct = Math.min(100, w.cpu_percent || 0);

    const row = document.createElement("div");
    row.className = `worker-row ${isAlive ? "" : "is-dead"}`;
    row.setAttribute("role", "listitem");
    row.style.borderLeftColor = w.color;

    row.innerHTML = `
      <div class="worker-row-top">
        <div class="worker-id-group">
          <span class="color-swatch" style="background:${w.color}"></span>
          <span class="worker-id">${w.worker_id}</span>
          <span class="state-tag ${isAlive ? "state-ok" : "state-dead"}">${w.status}</span>
        </div>
        ${
          isAlive
            ? `<button class="btn-kill" type="button" data-kill="${w.worker_id}" aria-label="Hentikan paksa ${w.worker_id}">${ICON_KILL_SVG}<span>Kill</span></button>`
            : `<span class="mono-dim">OFFLINE</span>`
        }
      </div>
      <div class="worker-metrics">
        <span>CPU <strong>${(w.cpu_percent || 0).toFixed(0)}%</strong></span>
        <span>RAM <strong>${(w.memory_mb || 0).toFixed(0)}M</strong></span>
        <span>TILES <strong>${w.tiles_completed || 0}</strong></span>
      </div>
      <div class="cpu-track">
        <div class="cpu-fill" style="width:${cpuPct}%; background:${isAlive ? w.color : "#f43f5e"}"></div>
      </div>
    `;
    el.workerList.appendChild(row);

    const chip = document.createElement("span");
    chip.className = "legend-chip";
    chip.innerHTML = `<span class="color-swatch" style="background:${isAlive ? w.color : "#f43f5e"}"></span><span>${w.worker_id}</span><span class="mono-dim">(${w.tiles_completed || 0})</span>`;
    el.workerLegend.appendChild(chip);
  });

  el.workerList.querySelectorAll("[data-kill]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const wid = btn.dataset.kill;
      btn.disabled = true;
      btn.querySelector("span").textContent = "Killing";
      try {
        const res = await fetch(`/api/chaos/kill/${encodeURIComponent(wid)}`, { method: "POST" });
        const data = await res.json();
        addLog(`CHAOS KILL ${wid}: ${data.message}`, "err");
      } catch (err) {
        addLog(`Gagal memutus ${wid}: ${err}`, "err");
      }
    });
  });

  updateDistributionChart();
}

function updatePrimaryKPIs(job) {
  if (!job) return;
  const pct = Math.min(100, job.progress_pct || 0);
  el.kpiProgress.textContent = `${pct.toFixed(1)}%`;
  el.kpiTiles.textContent = `${job.completed_tiles || 0} / ${job.total_tiles || 0} tiles`;
  el.kpiElapsed.textContent = `${(job.elapsed_sec || 0).toFixed(2)} s`;
  el.kpiThroughput.textContent = `${(job.throughput_tps || 0).toFixed(1)} t/s`;
  const mpix =
    job.throughput_mpix_s ??
    ((job.completed_tiles * job.tile_size * job.tile_size) /
      1e6 /
      Math.max(job.elapsed_sec || 0.001, 0.001));
  el.kpiMpix.textContent = `${mpix.toFixed(2)} Mpx/s`;

  const reqCnt = job.requeued_tiles || 0;
  el.kpiRequeued.textContent = `${reqCnt} tiles`;
  el.faultMetricCell.classList.toggle("has-fault", reqCnt > 0);

  el.mainProgressBar.style.width = `${pct}%`;
  el.progressBarTrack.setAttribute("aria-valuenow", String(Math.round(pct)));

  if (job.avg_network_latency_ms !== undefined) {
    el.kpiLatency.textContent = `${job.avg_network_latency_ms.toFixed(1)} ms`;
  }
  if (job.avg_compute_ms !== undefined) {
    el.kpiCompute.textContent = `Kernel ${job.avg_compute_ms.toFixed(1)} ms`;
  }

  const st = job.status || "IDLE";
  el.jobStatusBadge.textContent = st;
  el.jobStatusBadge.className =
    "state-tag " +
    (st === "RUNNING" ? "state-run" : st === "COMPLETED" ? "state-ok" : "state-idle");

  el.btnCancelRender.disabled = st !== "RUNNING";

  if (st === "COMPLETED" && job.output_info) {
    el.kpiIntegrity.textContent = `Integrity ${job.output_info.integrity_pct}%`;
    el.outputActions.classList.remove("hidden");
    el.btnDownloadPng.href = job.output_info.output_url;
    state.lastFullSha = job.output_info.sha256;
    el.shaBadge.textContent = job.output_info.sha256;
  } else if (st === "RUNNING") {
    el.kpiIntegrity.textContent = "Rendering...";
  }
}

function updateCompareUI() {
  const s = state.compareSingleJob;
  const p = state.compareParallelJob;
  if (s) {
    el.cmpLeftBar.style.width = `${Math.min(100, s.progress_pct || 0)}%`;
    el.cmpLeftMeta.textContent = `${s.completed_tiles}/${s.total_tiles} tiles · ${s.status}`;
    el.compareSingleStat.textContent = `${(s.progress_pct || 0).toFixed(1)}% · ${(s.elapsed_sec || 0).toFixed(2)} s · ${(s.throughput_tps || 0).toFixed(1)} t/s`;
  }
  if (p) {
    const nW = p.allowed_workers ? p.allowed_workers.length : "N";
    el.cmpRightBadge.textContent = `PARALLEL · ${nW} NODES`;
    el.cmpRightBar.style.width = `${Math.min(100, p.progress_pct || 0)}%`;
    el.cmpRightMeta.textContent = `${p.completed_tiles}/${p.total_tiles} tiles · ${p.status}`;
    el.compareParallelStat.textContent = `${(p.progress_pct || 0).toFixed(1)}% · ${(p.elapsed_sec || 0).toFixed(2)} s · ${(p.throughput_tps || 0).toFixed(1)} t/s`;
  }
  if (s && p) {
    if (s.status === "COMPLETED" && p.status === "COMPLETED" && p.elapsed_sec > 0) {
      el.compareSpeedup.textContent = `${(s.elapsed_sec / p.elapsed_sec).toFixed(2)}× (Final)`;
    } else if ((s.throughput_tps || 0) > 0 && (p.throughput_tps || 0) > 0) {
      el.compareSpeedup.textContent = `${(p.throughput_tps / s.throughput_tps).toFixed(2)}× (Live)`;
    }
  }
}

// ---------------------------------------------------------------------------
// Chart.js Initialization (Soot & Lime Precision Palette — Zero Violet)
// ---------------------------------------------------------------------------
function initCharts() {
  if (typeof Chart === "undefined") return;
  Chart.defaults.color = "#8e8e98";
  Chart.defaults.borderColor = "rgba(39, 39, 44, 0.9)";
  Chart.defaults.font.family = "'JetBrains Mono', monospace";
  Chart.defaults.font.size = 11;

  state.charts.throughput = new Chart(document.getElementById("chartThroughput"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Throughput (tiles/s)",
          data: [],
          borderColor: "#dafa9c",
          backgroundColor: "rgba(218, 250, 156, 0.12)",
          fill: true,
          borderWidth: 2,
          pointRadius: 2,
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "Comm Latency (ms)",
          data: [],
          borderColor: "#38bdf8",
          borderDash: [4, 3],
          borderWidth: 1.8,
          pointRadius: 2,
          tension: 0.25,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        y: { beginAtZero: true, position: "left", title: { display: true, text: "Tiles / s" } },
        y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Latency (ms)" } },
      },
    },
  });

  state.charts.distribution = new Chart(document.getElementById("chartDistribution"), {
    type: "bar",
    data: {
      labels: [],
      datasets: [
        {
          label: "Completed Tiles",
          data: [],
          backgroundColor: [],
          borderRadius: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true } },
    },
  });

  state.charts.cpu = new Chart(document.getElementById("chartCpu"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Cluster Avg CPU (%)",
          data: [],
          borderColor: "#4ade80",
          backgroundColor: "rgba(74, 222, 128, 0.12)",
          fill: true,
          borderWidth: 2,
          pointRadius: 2,
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: { y: { beginAtZero: true } },
    },
  });
}

function pushTelemetryPoint(pt) {
  el.kpiAvgCpu.textContent = `Avg CPU ${(pt.avg_cpu_percent || 0).toFixed(0)}%`;
  el.telSummaryThroughput.textContent = `${(pt.throughput_tps || 0).toFixed(1)} t/s · ${(pt.avg_latency_ms || 0).toFixed(1)} ms`;
  if (state.telemetryPaused) return;

  state.telemetry.labels.push(pt.ts);
  state.telemetry.throughput.push(pt.throughput_tps);
  state.telemetry.latency.push(pt.avg_latency_ms);
  state.telemetry.avgCpu.push(pt.avg_cpu_percent);
  const maxPts = 45;
  if (state.telemetry.labels.length > maxPts) {
    state.telemetry.labels.shift();
    state.telemetry.throughput.shift();
    state.telemetry.latency.shift();
    state.telemetry.avgCpu.shift();
  }

  if (state.charts.throughput) {
    state.charts.throughput.data.labels = state.telemetry.labels;
    state.charts.throughput.data.datasets[0].data = state.telemetry.throughput;
    state.charts.throughput.data.datasets[1].data = state.telemetry.latency;
    state.charts.throughput.update("none");
  }
  if (state.charts.cpu) {
    state.charts.cpu.data.labels = state.telemetry.labels;
    state.charts.cpu.data.datasets[0].data = state.telemetry.avgCpu;
    state.charts.cpu.update("none");
  }
}

function updateDistributionChart() {
  if (!state.charts.distribution) return;
  const workersArr = Object.values(state.workers).sort((a, b) =>
    a.worker_id.localeCompare(b.worker_id, undefined, { numeric: true })
  );
  const jobCounts = state.primaryJob?.worker_tile_counts || {};
  const useJob = Object.keys(jobCounts).length > 0;
  const vals = workersArr.map((w) => (useJob ? jobCounts[w.worker_id] || 0 : w.tiles_completed || 0));
  const total = vals.reduce((acc, v) => acc + v, 0);
  el.telSummaryBalance.textContent = `${total.toLocaleString("en-US")} tiles across ${workersArr.length} nodes`;

  state.charts.distribution.data.labels = workersArr.map((w) => w.worker_id);
  state.charts.distribution.data.datasets[0].data = vals;
  state.charts.distribution.data.datasets[0].backgroundColor = workersArr.map((w) =>
    w.status === "ALIVE" ? w.color : "#f43f5e"
  );
  state.charts.distribution.update("none");
}

// ---------------------------------------------------------------------------
// WebSocket Live Stream
// ---------------------------------------------------------------------------
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  state.ws = ws;

  ws.onopen = () => {
    el.wsStatusChip.className = "status-chip status-ok";
    el.wsBadgeText.textContent = "WS Live";
    addLog("Terhubung ke Master Coordinator WebSocket.", "ok");
  };

  ws.onclose = () => {
    el.wsStatusChip.className = "status-chip status-warn";
    el.wsBadgeText.textContent = "Reconnecting";
    setTimeout(connectWebSocket, 1500);
  };

  ws.onmessage = (msg) => {
    handleServerEvent(JSON.parse(msg.data));
  };
}

function handleServerEvent(ev) {
  switch (ev.type) {
    case "snapshot": {
      const snap = ev.data;
      el.kpiTimeout.textContent = `Timeout ${snap.heartbeat_timeout_sec}s`;
      renderScenesDropdown(snap.scenes || []);
      state.workers = {};
      (snap.workers || []).forEach((w) => {
        state.workers[w.worker_id] = w;
      });
      renderWorkersUI();
      (snap.telemetry_history || []).forEach(pushTelemetryPoint);
      const latestPrimary = (snap.jobs || []).find((j) => j.tag === "primary");
      if (latestPrimary) {
        state.primaryJob = latestPrimary;
        updatePrimaryKPIs(latestPrimary);
        if (latestPrimary.output_info?.preview_url) {
          el.canvasEmptyOverlay.classList.add("hidden");
          el.canvasTitle.textContent = latestPrimary.scene_name;
          el.canvasMeta.textContent = `${latestPrimary.width}×${latestPrimary.height} px · Tile ${latestPrimary.tile_size}px (${latestPrimary.total_tiles.toLocaleString("en-US")} tiles) · ${latestPrimary.scheduling_mode.toUpperCase()}`;
          const img = new Image();
          img.onload = () => {
            const ctx = el.primaryPixels.getContext("2d");
            ctx.drawImage(img, 0, 0, el.primaryPixels.width, el.primaryPixels.height);
          };
          img.src = latestPrimary.output_info.preview_url;
        }
      }
      break;
    }

    case "worker_registered": {
      state.workers[ev.worker.worker_id] = ev.worker;
      renderWorkersUI();
      addLog(`Node ${ev.worker.worker_id} online (${ev.worker.threads} Numba threads).`, "ok");
      break;
    }

    case "job_started": {
      const job = ev.job;
      if (job.tag === "primary") {
        state.primaryJob = job;
        clearCanvasForJob("primary", job);
        updatePrimaryKPIs(job);
        addLog(`JOB START: ${job.scene_name} (${job.width}×${job.height}, ${job.total_tiles} tiles, ${job.scheduling_mode}).`, "info");
      } else if (job.tag === "compare_1") {
        state.compareSingleJob = job;
        clearCanvasForJob("compare_1", job);
        updateCompareUI();
      } else if (job.tag === "compare_n") {
        state.compareParallelJob = job;
        clearCanvasForJob("compare_n", job);
        updateCompareUI();
        addLog(`COMPARE START: 1-Node vs N-Node (${job.width}×${job.height}).`, "info");
      }
      break;
    }

    case "tile_assigned": {
      const tag = ev.tag || "primary";
      state.activeBoxes[tag].set(ev.tile_id, {
        x: ev.x,
        y: ev.y,
        w: ev.w,
        h: ev.h,
        worker_id: ev.worker_id,
        color: ev.color,
        retry_count: ev.retry_count || 0,
      });
      break;
    }

    case "tile_completed": {
      const tag = ev.tag || "primary";
      state.activeBoxes[tag].delete(ev.tile_id);
      paintTileToCanvas(ev);

      if (tag === "primary" && state.primaryJob && state.primaryJob.job_id === ev.job_id) {
        state.primaryJob.completed_tiles = ev.completed_tiles;
        state.primaryJob.total_tiles = ev.total_tiles;
        state.primaryJob.progress_pct = ev.progress_pct;
        state.primaryJob.elapsed_sec = ev.elapsed_sec;
        state.primaryJob.throughput_tps = ev.throughput_tps;
        state.primaryJob.requeued_tiles = ev.requeued_tiles;
        state.primaryJob.worker_tile_counts = state.primaryJob.worker_tile_counts || {};
        state.primaryJob.worker_tile_counts[ev.worker_id] =
          (state.primaryJob.worker_tile_counts[ev.worker_id] || 0) + 1;
        el.kpiLatency.textContent = `${ev.network_latency_ms.toFixed(1)} ms`;
        el.kpiCompute.textContent = `Kernel ${ev.compute_ms.toFixed(1)} ms`;
        updatePrimaryKPIs(state.primaryJob);
        updateDistributionChart();
      } else if (tag === "compare_1" && state.compareSingleJob) {
        state.compareSingleJob.completed_tiles = ev.completed_tiles;
        state.compareSingleJob.progress_pct = ev.progress_pct;
        state.compareSingleJob.elapsed_sec = ev.elapsed_sec;
        state.compareSingleJob.throughput_tps = ev.throughput_tps;
        updateCompareUI();
      } else if (tag === "compare_n" && state.compareParallelJob) {
        state.compareParallelJob.completed_tiles = ev.completed_tiles;
        state.compareParallelJob.progress_pct = ev.progress_pct;
        state.compareParallelJob.elapsed_sec = ev.elapsed_sec;
        state.compareParallelJob.throughput_tps = ev.throughput_tps;
        updateCompareUI();
      }
      break;
    }

    case "worker_dead": {
      if (ev.worker) state.workers[ev.worker_id] = ev.worker;
      renderWorkersUI();
      let totalReq = 0;
      const nowMs = performance.now();
      (ev.requeued_by_job || []).forEach((grp) => {
        const tag = grp.tag || "primary";
        (grp.tiles || []).forEach((t) => {
          totalReq += 1;
          state.activeBoxes[tag].delete(t.tile_id);
          state.failedFlashes[tag].push({
            x: t.x,
            y: t.y,
            w: t.w,
            h: t.h,
            expiresAt: nowMs + 3200,
          });
        });
      });
      addLog(
        `FAULT DETECTED: ${ev.worker_id} DEAD (timeout ${ev.detection_sec}s) -> ${totalReq} tile re-queued.`,
        "err"
      );
      break;
    }

    case "tile_recovered": {
      addLog(
        `RECOVERED: Tile #${ev.tile_id} diambil alih ${ev.worker_id} dalam ${ev.recovery_sec}s.`,
        "warn"
      );
      break;
    }

    case "job_completed": {
      const job = ev.job;
      if (job.tag === "primary") {
        state.primaryJob = job;
        state.activeBoxes.primary.clear();
        updatePrimaryKPIs(job);
        addLog(
          `DONE: ${job.width}×${job.height} selesai ${job.elapsed_sec}s (${job.throughput_tps} t/s, integritas ${job.output_info?.integrity_pct ?? 100}%).`,
          "ok"
        );
      } else if (job.tag === "compare_1") {
        state.compareSingleJob = job;
        state.activeBoxes.compare_1.clear();
        updateCompareUI();
        addLog(`COMPARE 1-NODE selesai dalam ${job.elapsed_sec}s.`, "ok");
      } else if (job.tag === "compare_n") {
        state.compareParallelJob = job;
        state.activeBoxes.compare_n.clear();
        updateCompareUI();
        addLog(`COMPARE N-NODE selesai dalam ${job.elapsed_sec}s.`, "ok");
      }
      break;
    }

    case "telemetry": {
      const pt = ev.data;
      (pt.workers || []).forEach((w) => {
        state.workers[w.worker_id] = w;
      });
      renderWorkersUI();
      pushTelemetryPoint(pt);
      break;
    }
  }
}

// ---------------------------------------------------------------------------
// Button Interactions
// ---------------------------------------------------------------------------
el.btnStartRender.addEventListener("click", async () => {
  const res = parseInt(el.resolutionSelect.value, 10);
  const body = {
    scene_id: el.sceneSelect.value,
    width: res,
    height: res,
    tile_size: parseInt(el.tileSizeSelect.value, 10),
    samples_per_pixel: parseInt(el.sppSelect.value, 10),
    scheduling_mode: el.schedSelect.value,
    tag: "primary",
  };
  try {
    const r = await fetch("/api/jobs/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      const err = await r.json();
      addLog(`Start failed: ${err.detail}`, "err");
    }
  } catch (e) {
    addLog(`Connection error: ${e}`, "err");
  }
});

el.btnCancelRender.addEventListener("click", async () => {
  if (!state.primaryJob) return;
  await fetch(`/api/jobs/${state.primaryJob.job_id}/cancel`, { method: "POST" });
  addLog(`Job ${state.primaryJob.job_id} dibatalkan.`, "warn");
});

el.btnStartCompare.addEventListener("click", async () => {
  const res = parseInt(el.compareResSelect.value, 10);
  const body = {
    scene_id: el.sceneSelect.value,
    width: res,
    height: res,
    tile_size: 128,
    samples_per_pixel: parseInt(el.sppSelect.value, 10),
  };
  const r = await fetch("/api/jobs/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const err = await r.json();
    addLog(`Compare failed: ${err.detail}`, "err");
  }
});

el.btnSpawnWorker.addEventListener("click", async () => {
  try {
    const r = await fetch("/api/chaos/spawn?threads=2", { method: "POST" });
    const data = await r.json();
    addLog(`Spawning ${data.worker_id} (PID ${data.pid})...`, "ok");
  } catch (e) {
    addLog(`Spawn error: ${e}`, "err");
  }
});

el.btnCopySha.addEventListener("click", async () => {
  if (!state.lastFullSha) return;
  try {
    await navigator.clipboard.writeText(state.lastFullSha);
    el.btnCopySha.textContent = "Copied";
    setTimeout(() => {
      el.btnCopySha.textContent = "Copy";
    }, 1500);
  } catch {
    el.btnCopySha.textContent = "Failed";
  }
});

el.btnPauseTelemetry.addEventListener("click", () => {
  state.telemetryPaused = !state.telemetryPaused;
  el.btnPauseTelemetry.setAttribute("aria-pressed", String(state.telemetryPaused));
  el.btnPauseTelemetry.querySelector("span").textContent = state.telemetryPaused
    ? "Resume Stream"
    : "Pause Stream";
});

el.btnClearLog.addEventListener("click", () => {
  el.eventLog.innerHTML = "";
});

// Boot
updateConfigPreview();
initCharts();
connectWebSocket();
