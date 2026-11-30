/* CascadeGNN Lab — Интерактивный 60 FPS Canvas-визуализатор и живое обучение */

const state = {
  graph: null,             // Ответ /api/state или /api/load_graph
  strategy: "GNN-GCN",
  gamma: 1.0,
  beta: 0.20,
  budgetPct: 3,
  viewMode: "risk",        // "risk" | "wave"
  manualBlocked: new Set(),
  autoBlocked: new Set(),
  selectedNode: null,
  hoveredNode: null,

  // Камера Canvas
  camX: 0,
  camY: 0,
  camZoom: 1.0,
  dragging: false,
  dragStartX: 0,
  dragStartY: 0,
  dragMoved: false,

  // Симуляция каскада
  sim: null,
  simStep: 0,
  playing: false,
  playTimer: null,

  // Живое обучение (SSE)
  trainSource: null,
  liveScores: null,        // Временные скоры во время обучения
  trainHistory: { epochs: [], loss: [], valLoss: [], spearman: [] },
};

// DOM элементы
const canvas = document.getElementById("graph-canvas");
const ctx = canvas.getContext("2d");
const waveCanvas = document.getElementById("wave-chart");
const trainCanvas = document.getElementById("train-chart");

const els = {
  statN: document.getElementById("stat-n"),
  statE: document.getElementById("stat-e"),
  statLmax: document.getElementById("stat-lmax"),
  statBc: document.getElementById("stat-bc"),
  statusBadge: document.getElementById("status-badge"),
  graphSelect: document.getElementById("graph-select"),
  modelToggle: document.getElementById("model-toggle"),
  betaSlider: document.getElementById("beta-slider"),
  betaVal: document.getElementById("beta-val"),
  betaCHint: document.getElementById("beta-c-hint"),
  strategySelect: document.getElementById("strategy-select"),
  strategyRuntime: document.getElementById("strategy-runtime"),
  budgetSlider: document.getElementById("budget-slider"),
  budgetVal: document.getElementById("budget-val"),
  btnSimulate: document.getElementById("btn-simulate"),
  btnCompare: document.getElementById("btn-compare"),
  btnClearSim: document.getElementById("btn-clear-sim"),
  btnClearManual: document.getElementById("btn-clear-manual"),
  viewRisk: document.getElementById("view-risk"),
  viewWave: document.getElementById("view-wave"),
  userCard: document.getElementById("user-card"),
  ucId: document.getElementById("uc-id"),
  ucBadge: document.getElementById("uc-badge"),
  ucStratName: document.getElementById("uc-strat-name"),
  ucRiskPct: document.getElementById("uc-risk-pct"),
  ucRiskFill: document.getElementById("uc-risk-fill"),
  ucDeg: document.getElementById("uc-deg"),
  ucClust: document.getElementById("uc-clust"),
  ucEff: document.getElementById("uc-eff"),
  ucCore: document.getElementById("uc-core"),
  ucClose: document.getElementById("uc-close"),
  ucInfect: document.getElementById("uc-infect"),
  ucBlock: document.getElementById("uc-block"),
  pbBar: document.getElementById("playback-bar"),
  pbBtn: document.getElementById("btn-play-pause"),
  pbT: document.getElementById("pb-t"),
  pbTmax: document.getElementById("pb-tmax"),
  pbSlider: document.getElementById("pb-slider"),
  pbLiveInf: document.getElementById("pb-live-inf"),
  kpiProt: document.getElementById("kpi-prot"),
  kpiProtMc: document.getElementById("kpi-prot-mc"),
  kpiUnprot: document.getElementById("kpi-unprot"),
  kpiUnprotMc: document.getElementById("kpi-unprot-mc"),
  kpiReduction: document.getElementById("kpi-reduction"),
  compareBox: document.getElementById("compare-box"),
  trainArch: document.getElementById("train-arch"),
  trainEpochs: document.getElementById("train-epochs"),
  btnTrainLive: document.getElementById("btn-train-live"),
  trainStatus: document.getElementById("train-status"),
  trEpoch: document.getElementById("tr-epoch"),
  trLoss: document.getElementById("tr-loss"),
  trSpearman: document.getElementById("tr-spearman"),
  trTop5: document.getElementById("tr-top5"),
};

function setStatus(text, busy = false) {
  els.statusBadge.textContent = text;
  els.statusBadge.classList.toggle("busy", busy);
}

// Интерполяция цвета риска (0 -> синий, 0.5 -> янтарный, 1 -> ярко-красный)
function riskColor(v) {
  const t = Math.max(0, Math.min(1, v));
  let r, g, b;
  if (t < 0.5) {
    const k = t * 2;
    r = Math.round(59 + (245 - 59) * k);
    g = Math.round(130 + (158 - 130) * k);
    b = Math.round(246 + (11 - 246) * k);
  } else {
    const k = (t - 0.5) * 2;
    r = Math.round(245 + (244 - 245) * k);
    g = Math.round(158 + (63 - 158) * k);
    b = Math.round(11 + (94 - 11) * k);
  }
  return `rgb(${r},${g},${b})`;
}

function getActiveScores() {
  if (state.liveScores) return state.liveScores;
  if (!state.graph) return [];
  if (state.strategy === "None") return new Array(state.graph.num_nodes).fill(0);
  return state.graph.scores[state.strategy] || new Array(state.graph.num_nodes).fill(0);
}

function recomputeAutoBlocked() {
  state.autoBlocked.clear();
  if (!state.graph || state.strategy === "None" || state.budgetPct <= 0) {
    updateBudgetLabel();
    return;
  }
  const scores = getActiveScores();
  const n = scores.length;
  const k = Math.max(1, Math.min(n, Math.round((n * state.budgetPct) / 100)));
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => scores[b] - scores[a]);
  for (let i = 0; i < k; i++) {
    state.autoBlocked.add(idx[i]);
  }
  updateBudgetLabel();
}

function isBlocked(u) {
  return state.autoBlocked.has(u) || state.manualBlocked.has(u);
}

function updateBudgetLabel() {
  const n = state.graph ? state.graph.num_nodes : 0;
  const k = state.strategy === "None" || state.budgetPct <= 0
    ? 0
    : Math.max(1, Math.min(n, Math.round((n * state.budgetPct) / 100)));
  const manual = state.manualBlocked.size;
  const suffix = manual > 0 ? ` + ${manual} ручн.` : "";
  els.budgetVal.textContent = `${state.budgetPct}% (${k} узл.${suffix})`;
}

function populateStrategySelect(preferred = null) {
  if (!state.graph) return;
  const prev = preferred || state.strategy;
  const order = ["GNN-GCN", "GNN-GAT", "GNN-SAGE"];
  const liveStrats = state.graph.strategies.filter((s) => s.startsWith("GNN-Live"));
  const rest = state.graph.strategies.filter(
    (s) => !order.includes(s) && !liveStrats.includes(s)
  );
  const all = [...liveStrats, ...order.filter((s) => state.graph.strategies.includes(s)), ...rest, "None"];

  els.strategySelect.innerHTML = "";
  const labels = {
    "GNN-GCN": "GNN-GCN (zero-shot, 68 КБ)",
    "GNN-GAT": "GNN-GAT (zero-shot, 71 КБ)",
    "GNN-SAGE": "GNN-SAGE (mini-batch, 117 КБ)",
    Degree: "Degree Centrality (степень)",
    Eigenvector: "Eigenvector Centrality (собств. вектор)",
    PageRank: "PageRank (случайное блуждание)",
    Betweenness: "Betweenness (мосты, медленный)",
    Random: "Random (случайный baseline)",
    None: "Без защиты (0%)",
  };

  for (const key of all) {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = labels[key] || key;
    els.strategySelect.appendChild(opt);
  }

  state.strategy = all.includes(prev) ? prev : all[0];
  els.strategySelect.value = state.strategy;
  updateRuntimeLabel();
}

function updateRuntimeLabel() {
  if (!state.graph || state.strategy === "None") {
    els.strategyRuntime.textContent = "—";
    return;
  }
  const ms = state.graph.runtimes_ms[state.strategy];
  els.strategyRuntime.textContent = ms !== undefined ? `${ms.toFixed(2)} мс` : "—";
}

function applyGraphData(payload) {
  state.graph = payload;
  state.liveScores = null;
  state.manualBlocked.clear();
  state.selectedNode = null;
  state.sim = null;
  stopPlayback();
  els.userCard.classList.add("hidden");
  els.pbBar.classList.add("hidden");
  els.compareBox.classList.add("hidden");

  els.statN.textContent = payload.num_nodes;
  els.statE.textContent = payload.num_edges;
  els.statLmax.textContent = payload.lambda_max;
  els.statBc.textContent = payload.beta_c;
  els.betaCHint.textContent = payload.beta_c;

  state.beta = payload.default_beta;
  els.betaSlider.value = state.beta;
  els.betaVal.textContent = state.beta.toFixed(2);

  populateStrategySelect(state.strategy);
  recomputeAutoBlocked();
  resetCamera();
  setViewMode("risk");
  drawWaveChart();
  drawTrainChart();
}

function resetCamera() {
  state.camX = 0;
  state.camY = 0;
  state.camZoom = 1.0;
}

// Координаты мир [-1, 1] <-> экран Canvas
function worldToScreen(wx, wy) {
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(rect.width, rect.height) * 0.45 * state.camZoom;
  return [
    rect.width / 2 + state.camX + wx * scale,
    rect.height / 2 + state.camY + wy * scale,
  ];
}

function screenToWorld(sx, sy) {
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(rect.width, rect.height) * 0.45 * state.camZoom;
  return [
    (sx - rect.width / 2 - state.camX) / scale,
    (sy - rect.height / 2 - state.camY) / scale,
  ];
}

function findNodeAt(sx, sy) {
  if (!state.graph) return null;
  let best = null;
  let bestDist = 14; // пиксельный порог клика
  for (const node of state.graph.nodes) {
    const [nx, ny] = worldToScreen(node.x, node.y);
    const d = Math.hypot(sx - nx, sy - ny);
    if (d < bestDist) {
      bestDist = d;
      best = node.id;
    }
  }
  return best;
}

function openUserCard(nodeId) {
  if (!state.graph || nodeId === null) {
    els.userCard.classList.add("hidden");
    return;
  }
  const node = state.graph.nodes[nodeId];
  const scores = getActiveScores();
  const risk = scores[nodeId] || 0;
  const pct = Math.round(risk * 100);

  els.ucId.textContent = node.id;
  els.ucStratName.textContent = state.liveScores ? "Live GNN" : state.strategy;
  els.ucRiskPct.textContent = `${pct}%`;
  els.ucRiskFill.style.width = `${pct}%`;
  els.ucDeg.textContent = node.degree;
  els.ucClust.textContent = node.clustering.toFixed(2);
  els.ucEff.textContent = node.effective_size.toFixed(1);
  els.ucCore.textContent = node.k_core;

  // Бейдж уровня угрозы
  let badgeText = "НИЗКИЙ РИСК";
  let badgeBg = "rgba(59,130,246,0.18)";
  let badgeCol = "#93c5fd";
  if (isBlocked(nodeId)) {
    badgeText = "🛡 ЗАБЛОКИРОВАН (ЩИТ)";
    badgeBg = "rgba(16,185,129,0.22)";
    badgeCol = "#6ee7b7";
  } else if (risk >= 0.72) {
    badgeText = "🔥 КРИТИЧЕСКИЙ МОСТ";
    badgeBg = "rgba(244,63,94,0.22)";
    badgeCol = "#fda4af";
  } else if (risk >= 0.42) {
    badgeText = "⚠ ПОВЫШЕННЫЙ РИСК";
    badgeBg = "rgba(245,158,11,0.22)";
    badgeCol = "#fcd34d";
  }
  els.ucBadge.textContent = badgeText;
  els.ucBadge.style.background = badgeBg;
  els.ucBadge.style.color = badgeCol;

  els.ucBlock.textContent = state.manualBlocked.has(nodeId)
    ? "🔓 Снять блок"
    : "🛡 Заблокировать";

  els.userCard.classList.remove("hidden");
}

function setViewMode(mode) {
  state.viewMode = mode;
  els.viewRisk.classList.toggle("active", mode === "risk");
  els.viewWave.classList.toggle("active", mode === "wave");
}

// ==========================================================
// ГЛАВНЫЙ ЦИКЛ ОТРИСОВКИ CANVAS (60 FPS)
// ==========================================================
function renderGraph(timestamp) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(rect.width * dpr));
  const h = Math.max(1, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, rect.width, rect.height);

  if (state.graph) {
    const nodes = state.graph.nodes;
    const edges = state.graph.edges;
    const scores = getActiveScores();
    const n = nodes.length;

    // Предвычисляем экранные координаты один раз за кадр
    const sx = new Float32Array(n);
    const sy = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const [px, py] = worldToScreen(nodes[i].x, nodes[i].y);
      sx[i] = px;
      sy[i] = py;
    }

    // Текущий кадр симуляции (если включён режим волны)
    let infSet = null;
    let recSet = null;
    let activeEdges = [];
    if (state.viewMode === "wave" && state.sim) {
      const frame = state.sim.protected.frames[state.simStep] || state.sim.protected.frames[0];
      infSet = new Set(frame.infected);
      recSet = new Set(frame.recovered);
      activeEdges = frame.active_edges || [];
    }

    // 1. Рёбра графа
    const focusNode = state.hoveredNode !== null ? state.hoveredNode : state.selectedNode;
    ctx.lineWidth = 0.85;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.beginPath();
    for (let i = 0; i < edges.length; i++) {
      const u = edges[i][0];
      const v = edges[i][1];
      ctx.moveTo(sx[u], sy[u]);
      ctx.lineTo(sx[v], sy[v]);
    }
    ctx.stroke();

    // Подсветка рёбер выделенного/наведённого пользователя
    if (focusNode !== null) {
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
      ctx.beginPath();
      for (let i = 0; i < edges.length; i++) {
        const u = edges[i][0];
        const v = edges[i][1];
        if (u === focusNode || v === focusNode) {
          ctx.moveTo(sx[u], sy[u]);
          ctx.lineTo(sx[v], sy[v]);
        }
      }
      ctx.stroke();
    }

    // Подсветка рёбер, по которым прямо сейчас прошла волна заражения!
    if (activeEdges.length > 0) {
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = "rgba(244, 63, 94, 0.88)";
      ctx.beginPath();
      for (const [u, v] of activeEdges) {
        ctx.moveTo(sx[u], sy[u]);
        ctx.lineTo(sx[v], sy[v]);
      }
      ctx.stroke();
    }

    // 2. Вершины (пользователи)
    const pulse = 0.5 + 0.5 * Math.sin((timestamp || 0) / 180);

    for (let i = 0; i < n; i++) {
      const x = sx[i];
      const y = sy[i];
      const risk = scores[i] || 0;
      const blocked = isBlocked(i);
      const baseR = (n > 200 ? 3.5 : 6.0) + risk * (n > 200 ? 5.5 : 7.0);

      if (state.viewMode === "wave" && infSet) {
        if (blocked) {
          // Щит-блокировка (яркий изумрудный ромб!)
          drawShieldNode(x, y, baseR + 2.5);
        } else if (infSet.has(i)) {
          // Активный распространитель фейка/вируса с пульсирующим ореолом
          ctx.beginPath();
          ctx.arc(x, y, baseR + 5 + pulse * 4, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(244, 63, 94, ${0.22 + pulse * 0.18})`;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(x, y, baseR + 1.5, 0, Math.PI * 2);
          ctx.fillStyle = "#f43f5e";
          ctx.fill();
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = "#ffe4e6";
          ctx.stroke();
        } else if (recSet.has(i)) {
          ctx.beginPath();
          ctx.arc(x, y, baseR, 0, Math.PI * 2);
          ctx.fillStyle = "#7c3aed";
          ctx.fill();
        } else {
          ctx.beginPath();
          ctx.arc(x, y, Math.max(3.0, baseR * 0.78), 0, Math.PI * 2);
          ctx.fillStyle = "rgba(100, 116, 139, 0.55)";
          ctx.fill();
        }
      } else {
        // Режим тепловой карты рисков GNN
        if (blocked) {
          drawShieldNode(x, y, baseR + 2.2);
        } else {
          if (risk >= 0.72) {
            ctx.beginPath();
            ctx.arc(x, y, baseR + 4.5, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(244, 63, 94, 0.22)";
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(x, y, baseR, 0, Math.PI * 2);
          ctx.fillStyle = riskColor(risk);
          ctx.fill();
        }
      }

      // Кольцо выбора/наведения
      if (i === state.selectedNode || i === state.hoveredNode) {
        ctx.beginPath();
        ctx.arc(x, y, baseR + 5, 0, Math.PI * 2);
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
      }
    }
  }

  ctx.restore();
  requestAnimationFrame(renderGraph);
}

function drawShieldNode(x, y, r) {
  ctx.save();
  ctx.translate(x, y);
  // Изумрудное свечение
  ctx.beginPath();
  ctx.arc(0, 0, r + 4, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(16, 185, 129, 0.25)";
  ctx.fill();

  // Ромб-щит
  ctx.beginPath();
  ctx.moveTo(0, -r);
  ctx.lineTo(r, 0);
  ctx.lineTo(0, r);
  ctx.lineTo(-r, 0);
  ctx.closePath();
  ctx.fillStyle = "#10b981";
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = "#ecfdf5";
  ctx.stroke();
  ctx.restore();
}

// ==========================================================
// МИНИ-ГРАФИКИ (ВОЛНА I(t) И ОБУЧЕНИЕ GNN)
// ==========================================================
function prepMiniCanvas(c) {
  const rect = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.max(1, Math.floor(rect.width * dpr));
  c.height = Math.max(1, Math.floor(rect.height * dpr));
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  return { g, w: rect.width, h: rect.height };
}

function drawWaveChart() {
  const { g, w, h } = prepMiniCanvas(waveCanvas);
  g.clearRect(0, 0, w, h);

  if (!state.sim) {
    g.fillStyle = "#64748b";
    g.font = "11.5px Segoe UI";
    g.textAlign = "center";
    g.fillText("Запустите каскад, чтобы увидеть динамику I(t)", w / 2, h / 2 + 4);
    return;
  }

  const pFrames = state.sim.protected.frames;
  const uFrames = state.sim.unprotected.frames;
  const maxT = Math.max(1, pFrames.length - 1, uFrames.length - 1);
  const maxY = Math.max(
    1,
    ...pFrames.map((f) => f.cum_infected),
    ...uFrames.map((f) => f.cum_infected)
  );

  const pad = { l: 30, r: 10, t: 14, b: 20 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  // Сетка
  g.strokeStyle = "rgba(148,163,184,0.14)";
  g.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const yy = pad.t + (ph * i) / 3;
    g.beginPath();
    g.moveTo(pad.l, yy);
    g.lineTo(w - pad.r, yy);
    g.stroke();
  }

  const plotCurve = (frames, color, dashed = false) => {
    g.save();
    g.strokeStyle = color;
    g.lineWidth = 2;
    if (dashed) g.setLineDash([4, 3]);
    g.beginPath();
    for (let t = 0; t <= maxT; t++) {
      const f = frames[Math.min(t, frames.length - 1)];
      const x = pad.l + (t / maxT) * pw;
      const y = pad.t + ph - (f.cum_infected / maxY) * ph;
      if (t === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.stroke();
    g.restore();
  };

  plotCurve(uFrames, "#f43f5e", true);
  plotCurve(pFrames, "#38bdf8", false);

  // Вертикальный курсор текущего шага
  const curX = pad.l + (Math.min(state.simStep, maxT) / maxT) * pw;
  g.strokeStyle = "rgba(255,255,255,0.45)";
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(curX, pad.t);
  g.lineTo(curX, h - pad.b);
  g.stroke();

  // Подписи
  g.fillStyle = "#94a3b8";
  g.font = "10px Consolas";
  g.fillText(`${maxY}`, 4, pad.t + 6);
  g.fillText("0", 16, h - pad.b + 2);
  g.fillStyle = "#38bdf8";
  g.fillText("— с защитой", pad.l + 4, 10);
  g.fillStyle = "#f43f5e";
  g.fillText("--- без защиты", pad.l + 82, 10);
}

function drawTrainChart() {
  const { g, w, h } = prepMiniCanvas(trainCanvas);
  g.clearRect(0, 0, w, h);

  const hist = state.trainHistory;
  if (hist.epochs.length === 0) {
    g.fillStyle = "#64748b";
    g.font = "11.5px Segoe UI";
    g.textAlign = "center";
    g.fillText("График Loss и Spearman ρ появится при обучении", w / 2, h / 2 + 4);
    return;
  }

  const pad = { l: 28, r: 10, t: 16, b: 18 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const maxEp = Math.max(2, hist.epochs[hist.epochs.length - 1]);
  const maxLoss = Math.max(0.5, ...hist.loss);

  g.strokeStyle = "rgba(148,163,184,0.14)";
  g.lineWidth = 1;
  for (let i = 0; i <= 2; i++) {
    const yy = pad.t + (ph * i) / 2;
    g.beginPath();
    g.moveTo(pad.l, yy);
    g.lineTo(w - pad.r, yy);
    g.stroke();
  }

  // Loss (amber, нормированный к maxLoss)
  g.strokeStyle = "#f59e0b";
  g.lineWidth = 2;
  g.beginPath();
  hist.loss.forEach((v, idx) => {
    const x = pad.l + ((hist.epochs[idx] - 1) / (maxEp - 1 || 1)) * pw;
    const y = pad.t + ph - Math.min(1, v / maxLoss) * ph;
    if (idx === 0) g.moveTo(x, y);
    else g.lineTo(x, y);
  });
  g.stroke();

  // Spearman (emerald, 0..1)
  g.strokeStyle = "#10b981";
  g.lineWidth = 2.2;
  g.beginPath();
  hist.spearman.forEach((v, idx) => {
    const x = pad.l + ((hist.epochs[idx] - 1) / (maxEp - 1 || 1)) * pw;
    const y = pad.t + ph - Math.max(0, Math.min(1, v)) * ph;
    if (idx === 0) g.moveTo(x, y);
    else g.lineTo(x, y);
  });
  g.stroke();

  g.font = "10px Consolas";
  g.fillStyle = "#f59e0b";
  g.fillText("— Loss", pad.l + 4, 11);
  g.fillStyle = "#10b981";
  g.fillText("— Spearman ρ (0..1)", pad.l + 55, 11);
  g.fillStyle = "#94a3b8";
  g.fillText("1.0", 4, pad.t + 5);
  g.fillText("0.0", 4, h - pad.b + 2);
}

// ==========================================================
// СИМУЛЯЦИЯ И ПРОИГРЫВАНИЕ
// ==========================================================
function stopPlayback() {
  state.playing = false;
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  els.pbBtn.textContent = "▶";
}

function startPlayback() {
  if (!state.sim) return;
  stopPlayback();
  state.playing = true;
  els.pbBtn.textContent = "⏸";
  const maxStep = state.sim.protected.frames.length - 1;
  state.playTimer = setInterval(() => {
    if (state.simStep < maxStep) {
      state.simStep++;
      syncPlaybackUI();
    } else {
      stopPlayback();
    }
  }, 520);
}

function syncPlaybackUI() {
  if (!state.sim) return;
  const frames = state.sim.protected.frames;
  const maxStep = frames.length - 1;
  const f = frames[Math.min(state.simStep, maxStep)];
  els.pbT.textContent = f.t;
  els.pbTmax.textContent = maxStep;
  els.pbSlider.max = maxStep;
  els.pbSlider.value = state.simStep;
  const pct = ((f.cum_infected / state.graph.num_nodes) * 100).toFixed(1);
  els.pbLiveInf.textContent = `Заражено: ${f.cum_infected} (${pct}%)`;
  drawWaveChart();
}

async function runSimulation({ seedNodes = null, compareStrategy = null } = {}) {
  if (!state.graph) return;
  setStatus("Симуляция каскада...", true);
  try {
    const resp = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        strategy: state.strategy,
        budget_pct: state.budgetPct,
        beta: state.beta,
        gamma: state.gamma,
        seed_nodes: seedNodes,
        manual_blocked: Array.from(state.manualBlocked),
        compare_strategy: compareStrategy,
      }),
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    state.sim = data;
    state.simStep = 0;
    setViewMode("wave");
    els.pbBar.classList.remove("hidden");

    els.kpiProt.textContent = `${data.protected.infected_pct}%`;
    els.kpiProtMc.textContent = `MC среднее: ${data.mc_protected_pct}%`;
    els.kpiUnprot.textContent = `${data.unprotected.infected_pct}%`;
    els.kpiUnprotMc.textContent = `MC среднее: ${data.mc_unblocked_pct}%`;
    const red = data.mc_reduction_pct;
    els.kpiReduction.textContent = red >= 0 ? `−${red.toFixed(1)}%` : `+${Math.abs(red).toFixed(1)}%`;

    if (data.comparison) {
      const c = data.comparison;
      els.compareBox.innerHTML =
        `<b>Сравнение на одном источнике (${state.budgetPct}% бюджета):</b><br>` +
        `• <b>${data.strategy}</b>: заражено ${data.protected.infected_pct}% (MC подавление: <b>−${data.mc_reduction_pct}%</b>)<br>` +
        `• <b>${c.strategy}</b>: заражено ${c.infected_pct}% (MC подавление: <b>−${c.mc_reduction_pct}%</b>)`;
      els.compareBox.classList.remove("hidden");
    } else {
      els.compareBox.classList.add("hidden");
    }

    syncPlaybackUI();
    startPlayback();
    setStatus("Готов", false);
  } catch (err) {
    console.error(err);
    setStatus("Ошибка симуляции", false);
  }
}

// ==========================================================
// ЖИВОЕ ОБУЧЕНИЕ GNN ЧЕРЕЗ SSE
// ==========================================================
function startLiveTraining() {
  if (state.trainSource) {
    state.trainSource.close();
    state.trainSource = null;
  }

  const arch = els.trainArch.value;
  const epochs = els.trainEpochs.value;
  state.trainHistory = { epochs: [], loss: [], valLoss: [], spearman: [] };
  stopPlayback();
  setViewMode("risk");

  els.btnTrainLive.disabled = true;
  els.trainStatus.textContent = "Подготовка разметки и запуск обучения...";
  setStatus(`Обучение ${arch.toUpperCase()}...`, true);

  const es = new EventSource(`/api/train_stream?arch=${arch}&epochs=${epochs}&lr=0.005`);
  state.trainSource = es;

  es.addEventListener("status", (ev) => {
    const d = JSON.parse(ev.data);
    els.trainStatus.textContent = d.message;
  });

  es.addEventListener("epoch", (ev) => {
    const d = JSON.parse(ev.data);
    state.liveScores = d.scores;
    recomputeAutoBlocked();

    state.trainHistory.epochs.push(d.epoch);
    state.trainHistory.loss.push(d.train_loss);
    state.trainHistory.valLoss.push(d.val_loss);
    state.trainHistory.spearman.push(d.spearman);

    els.trEpoch.textContent = `${d.epoch}/${d.total_epochs}`;
    els.trLoss.textContent = d.train_loss.toFixed(4);
    els.trSpearman.textContent = d.spearman.toFixed(3);
    els.trTop5.textContent = `${Math.round(d.top5_recall * 100)}%`;

    if (state.selectedNode !== null) openUserCard(state.selectedNode);
    drawTrainChart();
  });

  es.addEventListener("done", (ev) => {
    const d = JSON.parse(ev.data);
    es.close();
    state.trainSource = null;
    state.liveScores = null;

    state.graph.scores[d.strategy] = d.scores;
    state.graph.strategies = d.strategies;
    state.graph.runtimes_ms = d.runtimes_ms;

    populateStrategySelect(d.strategy);
    recomputeAutoBlocked();
    if (state.selectedNode !== null) openUserCard(state.selectedNode);

    els.trainStatus.textContent =
      `Готово за ${d.elapsed_sec} с! Стратегия «${d.strategy}» выбрана (инференс ${d.inf_ms} мс).`;
    els.btnTrainLive.disabled = false;
    setStatus("Модель обучена", false);
  });

  es.addEventListener("error", () => {
    es.close();
    state.trainSource = null;
    state.liveScores = null;
    els.btnTrainLive.disabled = false;
    setStatus("Готов", false);
  });
}

// ==========================================================
// ОБРАБОТЧИКИ СОБЫТИЙ
// ==========================================================
els.graphSelect.addEventListener("change", async () => {
  setStatus("Загрузка графа...", true);
  const resp = await fetch("/api/load_graph", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ graph_key: els.graphSelect.value }),
  });
  const payload = await resp.json();
  applyGraphData(payload);
  setStatus("Готов", false);
});

els.modelToggle.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  els.modelToggle.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  state.gamma = parseFloat(btn.dataset.gamma);
});

els.betaSlider.addEventListener("input", () => {
  state.beta = parseFloat(els.betaSlider.value);
  els.betaVal.textContent = state.beta.toFixed(2);
});

els.strategySelect.addEventListener("change", () => {
  state.strategy = els.strategySelect.value;
  state.liveScores = null;
  updateRuntimeLabel();
  recomputeAutoBlocked();
  if (state.selectedNode !== null) openUserCard(state.selectedNode);
});

els.budgetSlider.addEventListener("input", () => {
  state.budgetPct = parseInt(els.budgetSlider.value, 10);
  recomputeAutoBlocked();
  if (state.selectedNode !== null) openUserCard(state.selectedNode);
});

els.btnSimulate.addEventListener("click", () => runSimulation());

els.btnCompare.addEventListener("click", () => {
  const cmp = state.strategy === "Degree" ? "GNN-GCN" : "Degree";
  runSimulation({ compareStrategy: cmp });
});

els.btnClearSim.addEventListener("click", () => {
  stopPlayback();
  state.sim = null;
  els.pbBar.classList.add("hidden");
  els.compareBox.classList.add("hidden");
  setViewMode("risk");
  drawWaveChart();
});

els.btnClearManual.addEventListener("click", () => {
  state.manualBlocked.clear();
  updateBudgetLabel();
  if (state.selectedNode !== null) openUserCard(state.selectedNode);
});

els.viewRisk.addEventListener("click", () => setViewMode("risk"));
els.viewWave.addEventListener("click", () => setViewMode("wave"));

els.ucClose.addEventListener("click", () => {
  state.selectedNode = null;
  els.userCard.classList.add("hidden");
});

els.ucInfect.addEventListener("click", () => {
  if (state.selectedNode !== null) {
    runSimulation({ seedNodes: [state.selectedNode] });
  }
});

els.ucBlock.addEventListener("click", () => {
  if (state.selectedNode === null) return;
  if (state.manualBlocked.has(state.selectedNode)) {
    state.manualBlocked.delete(state.selectedNode);
  } else {
    state.manualBlocked.add(state.selectedNode);
  }
  updateBudgetLabel();
  openUserCard(state.selectedNode);
});

els.pbBtn.addEventListener("click", () => {
  if (state.playing) {
    stopPlayback();
  } else {
    if (state.sim && state.simStep >= state.sim.protected.frames.length - 1) {
      state.simStep = 0;
    }
    startPlayback();
  }
});

els.pbSlider.addEventListener("input", () => {
  stopPlayback();
  state.simStep = parseInt(els.pbSlider.value, 10);
  syncPlaybackUI();
});

els.btnTrainLive.addEventListener("click", startLiveTraining);

// Взаимодействие мышью на Canvas (Zoom / Pan / Hover / Click)
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const [wx, wy] = screenToWorld(mx, my);

  const factor = e.deltaY < 0 ? 1.14 : 0.88;
  state.camZoom = Math.max(0.45, Math.min(6.0, state.camZoom * factor));

  const [nx, ny] = worldToScreen(wx, wy);
  state.camX += mx - nx;
  state.camY += my - ny;
}, { passive: false });

canvas.addEventListener("mousedown", (e) => {
  state.dragging = true;
  state.dragMoved = false;
  state.dragStartX = e.clientX;
  state.dragStartY = e.clientY;
});

window.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  if (state.dragging) {
    const dx = e.clientX - state.dragStartX;
    const dy = e.clientY - state.dragStartY;
    if (Math.hypot(dx, dy) > 3) state.dragMoved = true;
    state.camX += dx;
    state.camY += dy;
    state.dragStartX = e.clientX;
    state.dragStartY = e.clientY;
    return;
  }
  if (
    e.clientX >= rect.left && e.clientX <= rect.right &&
    e.clientY >= rect.top && e.clientY <= rect.bottom
  ) {
    state.hoveredNode = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
    canvas.style.cursor = state.hoveredNode !== null ? "pointer" : "grab";
  }
});

window.addEventListener("mouseup", (e) => {
  if (!state.dragging) return;
  state.dragging = false;
  if (!state.dragMoved) {
    const rect = canvas.getBoundingClientRect();
    if (
      e.clientX >= rect.left && e.clientX <= rect.right &&
      e.clientY >= rect.top && e.clientY <= rect.bottom
    ) {
      const hit = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
      state.selectedNode = hit;
      openUserCard(hit);
    }
  }
});

// Инициализация приложения
async function init() {
  setStatus("Загрузка...", true);
  const resp = await fetch("/api/state");
  const payload = await resp.json();
  applyGraphData(payload);
  setStatus("Готов", false);
  requestAnimationFrame(renderGraph);
}

init();
