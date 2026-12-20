"use strict";

const $ = (key) => document.getElementById(key);
const stages = {
  prepare: "Dataset",
  extract: "RGB + flow",
  encode: "ResNet frames",
  benchmark: "Baselines",
  "benchmark-neural": "Neural heads",
  "encode-dino": "DINOv2 frames",
  "benchmark-dino": "DINOv2 models",
  track: "Vehicle tracks",
  "benchmark-sequence": "Sequence heads",
  "benchmark-growth": "Neural growth",
  "evaluate-alerts": "Alert replay",
  "encode-video": "Video features",
  "fit-fusion": "Fusion calibration",
  "benchmark-video": "Temporal models",
  compare: "Compare",
};
const labels = {
  history_1s: "GRU · 1 second",
  history_2s: "GRU · 2 seconds",
  history_4s: "GRU · 4 seconds",
  anticipation: "GRU · anticipation",
  anticipation_smooth: "GRU · smoothed",
  frame_linear: "ResNet · frame probe",
  frame_flow: "ResNet + flow",
  block_frozen: "ResNet · frozen block",
  block_tuned: "ResNet · tuned block",
  student_hard: "ResNet · hard labels",
  videomae: "VideoMAE",
  videomae_scene: "VideoMAE + DINOv2",
  videomae_student: "VideoMAE student",
  vjepa2: "V-JEPA 2",
  vjepa2_scene: "V-JEPA 2 + DINOv2",
  vjepa2_student: "V-JEPA 2 student",
  rgb: "RGB",
  flow: "Optical flow",
  rgb_flow: "RGB + flow",
  resnet_mean: "ResNet · mean",
  resnet_last: "ResNet · last",
  resnet_gru: "ResNet · GRU",
  dino_spatial: "DINOv2 · spatial",
  dino_motion: "DINOv2 · motion",
  dino_fusion: "DINOv2 · fusion",
  dino_ensemble: "DINOv2 · ensemble",
  dino_diverse: "DINOv2 · diverse",
  dino_hard: "DINOv2 · hard negatives",
  gru_stop: "GRU · early stopping",
  gru_regularized: "GRU · regularized",
  boxes_only: "Vehicle boxes",
  geometry_only: "Vehicle geometry",
  dino_boxes: "DINOv2 + boxes",
  dino_geometry: "DINOv2 + geometry",
  agent_mean: "Vehicles · mean",
  agent_attention: "Vehicles · attention",
  scene_agent_mean: "Scene + vehicle mean",
  scene_agent_attention: "Scene + vehicle attention",
};
for (const [id, title] of Object.entries({
  mlp16: "Fixed 16",
  mlp128: "Fixed 128",
  mlp_grow: "Growing MLP",
})) {
  labels[id] = title + " · selected";
  labels[id + "_10"] = title + " · epoch 10";
  labels[id + "_last"] = title + " · final";
}
for (const [id, title] of Object.entries({
  mlp_grow_prune: "Grow + prune",
  mlp_grow_random: "Grow + random removal",
  mlp128_prune: "128 + prune",
})) {
  labels[id] = title + " · selected after pruning";
  labels[id + "_before"] = title + " · before pruning";
  labels[id + "_last"] = title + " · final";
}
const statusNames = { complete: "Completed", interrupted: "Interrupted", error: "Failed" };
const modelName = (mode) => labels[mode] || mode;
const fmt = (n) => n.toLocaleString("en-US");
const pct = (n) => (100 * n).toFixed(1) + "%";
const timeOf = (stamp) => new Date(stamp).toLocaleTimeString([], { hour12: false });
const duration = (s) => (s < 60 ? s.toFixed(1) + "s" : Math.floor(s / 60) + "m " + Math.floor(s % 60) + "s");
const palette = ["#185eb7", "#ad4726", "#08755f"];
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
function options(el, entries, selected) {
  const key = JSON.stringify(entries);
  if (el.dataset.options !== key) {
    el.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
    el.dataset.options = key;
  }
  el.value = selected;
}
function plotContext(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    scale = devicePixelRatio || 1;
  canvas.width = w * scale;
  canvas.height = h * scale;
  const c = canvas.getContext("2d");
  c.scale(scale, scale);
  c.font = "12px -apple-system, sans-serif";
  return { c, w, h };
}

const runs = new Map();
let cursor = "",
  reviewVersion = "",
  pinned = "",
  replay = null,
  shown = [];
let chartMode = "",
  seriesKey = "",
  graph,
  hover = -1;
function latest() {
  const all = [...runs.values()];
  return (
    all.findLast(
      (r) => !statusNames[r.at(-1).kind] && Date.now() - Date.parse(r.at(-1).timestamp) < 120000,
    ) ||
    all.at(-1) ||
    []
  );
}
function replayTarget() {
  const r = current();
  if (!statusNames[r.at(-1)?.kind]) return null;
  if (r.at(-1).elapsed_s >= 1) return r;
  return [...runs.values()].findLast(
    (run) =>
      ["benchmark-neural", "benchmark-sequence", "benchmark-growth"].includes(run[0].stage) &&
      run.at(-1).kind === "complete" &&
      run.some((e) => e.validation_ap),
  );
}
const current = () => runs.get(pinned) || latest();
const training = (run) => run.findLast((e) => e.kind === "model");
const recent = (run, kind) => run.findLast((e) => e.kind === kind);
function runName(run) {
  const first = run[0];
  return (
    (first.output?.split("/").at(-1) || stages[first.stage] || first.stage) +
    " · " +
    new Date(first.timestamp).toLocaleDateString([], { month: "short", day: "numeric" }) +
    " " +
    timeOf(first.timestamp)
  );
}
function chooseRun(id) {
  pinned = id;
  replay = null;
  chartMode = seriesKey = "";
  hover = -1;
  render();
}
$("run").onchange = (e) => chooseRun(e.target.value);
$("follow").onclick = () => chooseRun("");
$("replay").onclick = () => {
  if (replay) {
    if (replay.paused) replay.started += performance.now() - replay.paused;
    replay.paused = replay.paused ? 0 : performance.now();
  } else {
    const target = replayTarget();
    if (!target) return;
    pinned = target[0].run_id;
    manual = false;
    lastSampleAt = -Infinity;
    const start =
      target.find((e) => e.kind === "batch" || e.kind === "progress" || e.kind === "model")?.elapsed_s || 0;
    const rate = Math.max(1, (target.at(-1).elapsed_s - start) / 35);
    replay = { started: performance.now() - (start * 1000) / rate, paused: 0, rate };
    chartMode = seriesKey = "";
  }
  render();
};
setInterval(() => {
  if (replay && !replay.paused) render();
}, 180);
for (const [stage, name] of Object.entries(stages)) {
  const btn = node("button", name, "stage");
  btn.id = "stage-" + stage;
  $("stages").append(btn);
}
function showProgress(run) {
  const last = run.at(-1),
    status = statusNames[last?.kind];
  const cfg = recent(run, "configure"),
    task = training(run);
  const progress = run.findLast(
    (e) => e.current !== undefined && (!task || (e.model === task.model && e.fold === task.fold)),
  );
  const finished = run.filter((e) => e.kind === "metrics").length;
  const details = [];
  let fraction = 0;
  if (cfg) {
    details.push(finished + " / " + cfg.total_models + " evaluations");
    let within = 0;
    if (
      progress?.kind === "batch" &&
      !run.some((e) => e.kind === "metrics" && e.fold === task.fold && e.model === task.model)
    ) {
      within = (progress.epoch - 1 + progress.current / progress.total) / progress.epochs;
      details.push(
        "Epoch " + progress.epoch + "/" + progress.epochs,
        "Batch " + progress.current + "/" + progress.total,
      );
      if (progress.loss != null) details.push("Batch loss " + progress.loss.toFixed(3));
    }
    if (task?.stage === "benchmark-growth") {
      const sample = run.findLast((e) => e.network && e.model === task.model && e.fold === task.fold);
      if (sample) {
        details.push("Epoch " + sample.epoch + "/" + sample.epochs, sample.width + " neurons");
        if (
          finished % 3 === 0 &&
          !run.some((e) => e.kind === "metrics" && e.fold === task.fold && e.model === task.model)
        )
          within = (1.5 * sample.epoch) / sample.epochs;
      }
    }
    fraction = (finished + within) / cfg.total_models;
  } else if (progress?.total) {
    fraction = progress.current / progress.total;
    details.push(fmt(progress.current) + " / " + fmt(progress.total) + " " + progress.unit);
    if (progress.elapsed_s) details.push((progress.current / progress.elapsed_s).toFixed(1) + " / sec");
  }
  if (last?.kind === "complete") fraction = 1;
  if (task)
    details.push(
      fmt(task.train_windows) + " training windows",
      fmt(task.val_windows) + " validation windows",
    );
  const threshold = recent(run, "threshold");
  if (threshold && !status)
    details.push(
      "Last fold · " +
        pct(threshold.classification.recall) +
        " recall · " +
        threshold.classification.fp +
        " false alarms",
    );
  const device = run.findLast((e) => e.device)?.device;
  if (device) details.push(device.toUpperCase());
  const summary = recent(run, "summary");
  if (summary?.sources)
    details.push(fmt(summary.sources) + " videos", Object.keys(summary.results).length + " models");
  if (last?.kind === "error") details.unshift(last.message);
  const age = (Date.now() - Date.parse(last?.timestamp)) / 1000;
  const stale = age > 120 && !status && !replay;
  $("state").textContent = replay
    ? replay.paused
      ? "Replay paused"
      : "Replay · " + replay.rate.toFixed(1) + "×"
    : status || (!last ? "Idle" : stale ? "No recent events" : "Running");
  $("state").dataset.kind = replay ? "replay" : last?.kind || "";
  $("activity-title").textContent =
    task && !status
      ? modelName(task.model) + " · Fold " + task.fold
      : last
        ? recent(run, "progress")?.message ||
          (last.stage === "compare" ? "Model comparison" : stages[last.stage]) ||
          last.stage
        : "Waiting for a run";
  $("elapsed").textContent = last ? duration(last.elapsed_s) + " elapsed" : "";
  $("activity-detail").textContent =
    details.join("  ·  ") || last?.message || "Start a training command with --events runs/training.jsonl";
  $("progress").value = fraction;
  const left = replay
    ? (current().at(-1).elapsed_s - last.elapsed_s) / replay.rate
    : !status && !stale && fraction >= 0.05 && fraction < 1
      ? (last.elapsed_s * (1 - fraction)) / fraction
      : 0;
  $("eta").textContent = fraction
    ? pct(fraction) + (left > 0 ? " · " + (replay ? "" : "~") + duration(left) + " left" : "")
    : "";
  $("follow").hidden = !pinned;
  const target = replayTarget();
  $("replay").textContent = replay
    ? replay.paused
      ? "Resume"
      : "Pause"
    : target && target !== current()
      ? "Replay training"
      : "Replay run";
  $("replay").disabled = !target;
  const all = [...runs.values()];
  options(
    $("run"),
    [
      ["", "Follow latest run"],
      ...all
        .slice()
        .reverse()
        .map((r) => [r[0].run_id, runName(r)]),
    ],
    pinned,
  );
  for (const stage of Object.keys(stages)) {
    const match = all.findLast((r) => r[0].stage === stage);
    const b = $("stage-" + stage);
    b.disabled = !match;
    b.dataset.kind = match ? (statusNames[match.at(-1).kind] ? match.at(-1).kind : "running") : "";
    b.setAttribute("aria-pressed", String(last?.stage === stage));
    b.title = match ? runName(match) : "No run yet";
    b.onclick = () => chooseRun(match[0].run_id);
  }
}
function showLog() {
  const events = shown.filter((e) => $("batches").checked || e.kind !== "batch");
  $("event-count").textContent = fmt(events.length) + " events";
  $("event-log").replaceChildren(
    ...events
      .slice(-120)
      .reverse()
      .map((e) => {
        const line = node("li"),
          parts = [];
        if (e.model) parts.push(modelName(e.model), "Fold " + e.fold);
        if (e.current != null) parts.push(fmt(e.current) + "/" + fmt(e.total) + " " + e.unit);
        if (e.epoch) parts.push("Epoch " + e.epoch);
        if (e.source) parts.push("#" + e.source);
        if (e.loss != null) parts.push("Loss " + e.loss.toFixed(4));
        if (e.validation_loss != null) parts.push("Validation " + e.validation_loss.toFixed(4));
        if (e.metrics || e.validation_ap)
          parts.push("Mean AP " + (e.metrics || e.validation_ap).mean_ap.toFixed(4));
        if (e.train_windows)
          parts.push(fmt(e.train_windows) + " train · " + fmt(e.val_windows) + " validation");
        if (e.selected) parts.push(fmt(e.selected) + " of " + fmt(e.candidates) + " windows");
        if (e.classification)
          parts.push(pct(e.classification.recall) + " recall", e.classification.fp + " false alarms");
        if (e.device) parts.push(e.device.toUpperCase());
        if (e.output) parts.push(e.output);
        line.append(
          node("time", timeOf(e.timestamp)),
          node("strong", e.message),
          node("span", parts.join(" · ")),
        );
        return line;
      }),
  );
}
$("batches").onchange = showLog;

function chartData(run) {
  const history = [...runs.values()]
    .slice(0, [...runs.keys()].indexOf(run[0]?.run_id))
    .filter((r) => !r.some((e) => e.kind === "configure" && e.reserved_fold === null));
  const previous = [...history, run];
  const losses = previous.findLast((r) =>
    r.some((e) => e.kind === "epoch" || (e.kind === "batch" && e.loss != null)),
  );
  const speed = previous.findLast((r) => r.some((e) => e.kind === "progress" && e.total && e.current));
  const ap = previous.findLast((r) => r.some((e) => e.kind === "metrics" || e.validation_ap));
  const batch = previous.findLast((r) => r.some((e) => e.kind === "batch" && e.loss != null));
  const sources = { loss: losses, ap, speed, batch };
  const mode =
    chartMode ||
    (run === speed
      ? "speed"
      : run === batch &&
          !statusNames[run.at(-1)?.kind] &&
          run.filter(
            (e) => e.kind === "epoch" && e.fold === training(run)?.fold && e.model === training(run)?.model,
          ).length < 2
        ? "batch"
        : run === ap && run !== losses
          ? "ap"
          : losses
            ? "loss"
            : ap
              ? "ap"
              : "speed");
  const source = sources[mode];
  for (const b of $("tabs").children) {
    b.disabled = !sources[b.dataset.chart];
    b.setAttribute("aria-pressed", String(mode === b.dataset.chart));
    b.onclick = () => {
      chartMode = b.dataset.chart;
      seriesKey = "";
      hover = -1;
      chartData(shown);
    };
  }
  $("chart-title").textContent = {
    loss: "Learning curves",
    ap: "Average precision",
    speed: "Throughput",
    batch: "Batch loss",
  }[mode];
  $("chart-context").textContent = !source
    ? ""
    : source === run
      ? "Selected run"
      : "Recorded · " + timeOf(source[0].timestamp);
  const groups = new Map();
  const epochAP = mode === "ap" && source?.some((e) => e.validation_ap);
  for (const e of source || []) {
    if (
      mode === "batch"
        ? e.kind !== "batch" || e.loss == null
        : mode === "loss"
          ? e.kind !== "epoch"
          : mode === "speed"
            ? e.kind !== "progress" || !e.current
            : epochAP
              ? !e.validation_ap
              : e.kind !== "metrics"
    )
      continue;
    const key =
      mode === "speed"
        ? e.message
        : modelName(e.model) + (mode === "loss" || mode === "batch" || epochAP ? " · Fold " + e.fold : "");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(e);
  }
  const selected = groups.has(seriesKey) ? seriesKey : [...groups.keys()].at(-1);
  options(
    $("model"),
    [...groups.keys()].map((k) => [k, k]),
    selected,
  );
  $("model").hidden = !selected;
  const rows = groups.get(selected) || [];
  let lines = [],
    xLabel = "Epoch",
    x = [],
    note = "";
  if (mode === "batch") {
    lines = [["Loss", rows.map((e) => e.loss)]];
    x = rows.map((e) => (e.epoch - 1) * e.total + e.current);
    xLabel = "Batch";
    note = "Sampled training batches · Lower is better";
  } else if (mode === "loss") {
    lines = [["Train", rows.map((e) => e.loss)]];
    if (rows.some((e) => e.validation_loss != null))
      lines.push(["Validation", rows.map((e) => e.validation_loss)]);
    x = rows.map((e) => e.epoch);
    const objective = {
      anticipation: "Time-weighted cross-entropy",
      anticipation_smooth: "Time-weighted cross-entropy + smoothness",
    };
    note = (objective[rows[0]?.model] || "Binary cross-entropy") + " · Lower is better";
    const batch = recent(source || [], "batch");
    if (batch?.learning_rate) note += " · Learning rate " + batch.learning_rate;
    if (rows.length > 1 && rows.at(-1).validation_loss != null) {
      const best = rows.reduce((a, b) => (a.validation_loss < b.validation_loss ? a : b));
      note = "Lowest validation loss " + best.validation_loss.toFixed(3) + " at epoch " + best.epoch + ".";
      if (rows.at(-1).validation_loss > best.validation_loss && rows.at(-1).loss < best.loss)
        note += " Training loss fell further while validation loss rose.";
    }
  } else if (mode === "speed") {
    lines = [
      [
        "Videos / sec",
        rows.map((e, i) => {
          const before = rows[i - 3] || { current: 0, elapsed_s: 0 };
          return (e.current - before.current) / Math.max(0.01, e.elapsed_s - before.elapsed_s);
        }),
      ],
    ];
    x = rows.map((e) => e.current);
    xLabel = "Videos";
    note = "Processing speed over the last three updates";
  } else {
    lines = [500, 1000, 1500].map((h) => [
      (h / 1000).toFixed(1) + " s",
      rows.map((e) => (e.validation_ap || e.metrics)["ap_" + h + "ms"]),
    ]);
    x = rows.map((e) => (epochAP ? e.epoch : e.fold));
    xLabel = epochAP ? "Epoch" : "Fold";
    note = "Validation AP by lead time · Higher is better";
  }
  graph = { lines, x, xLabel, mode };
  $("chart-empty").hidden = !!x.length;
  $("chart-note").textContent = x.length ? note : "A chart appears after the first measurement.";
  draw();
}
$("model").onchange = (e) => {
  seriesKey = e.target.value;
  hover = -1;
  chartData(shown);
};
function draw() {
  if (!graph) return;
  const { lines, x, xLabel, mode } = graph;
  const { c, w, h } = plotContext($("chart"));
  const index = hover < 0 ? x.length - 1 : Math.min(hover, x.length - 1);
  $("legend").replaceChildren();
  if (!x.length || !w) return;
  const values = lines.flatMap((l) => l[1]).filter(Number.isFinite);
  const high = Math.max(...values),
    low = Math.min(...values),
    pad = Math.max(0.01, (high - low) * 0.13);
  const bottom = Math.max(0, low - pad),
    top = high + pad;
  const l = 47,
    r = w - 13,
    t = 14,
    b = h - 30;
  const X = (i) => l + ((r - l) * (x[i] - x[0])) / Math.max(1, x.at(-1) - x[0]);
  const Y = (v) => b - ((b - t) * (v - bottom)) / (top - bottom);
  c.fillStyle = "#526782";
  c.strokeStyle = "#dce7f1";
  c.textAlign = "right";
  for (let i = 0; i < 5; i++) {
    const v = bottom + ((top - bottom) * i) / 4;
    c.beginPath();
    c.moveTo(l, Y(v));
    c.lineTo(r, Y(v));
    c.stroke();
    c.fillText(v.toFixed(mode === "speed" ? 1 : top - bottom < 0.06 ? 3 : 2), l - 9, Y(v) + 4);
  }
  c.textAlign = "center";
  const ticks = Math.min(x.length, Math.floor((r - l) / 40));
  for (let i = 0; i < ticks; i++) {
    const j = Math.round(((x.length - 1) * i) / Math.max(1, ticks - 1));
    c.fillText(x[j], X(j), h - 8);
  }
  c.setLineDash([3, 4]);
  c.strokeStyle = "#879db4";
  c.beginPath();
  c.moveTo(X(index), t);
  c.lineTo(X(index), b);
  c.stroke();
  c.setLineDash([]);
  $("legend").append(node("strong", xLabel + " " + x[index]));
  lines.forEach(([name, ys], j) => {
    c.beginPath();
    ys.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
    c.strokeStyle = palette[j];
    c.lineWidth = 2.5;
    c.lineJoin = "round";
    c.stroke();
    if (j === 0) {
      c.lineTo(X(x.length - 1), b);
      c.lineTo(l, b);
      c.closePath();
      const fill = c.createLinearGradient(0, t, 0, b);
      fill.addColorStop(0, "#185eb723");
      fill.addColorStop(1, "#185eb703");
      c.fillStyle = fill;
      c.fill();
    }
    ys.forEach((v, i) => {
      if (i !== index && ys.length > 22) return;
      c.beginPath();
      c.arc(X(i), Y(v), i === index ? 5 : 3, 0, Math.PI * 2);
      c.fillStyle = palette[j];
      c.fill();
      c.strokeStyle = "white";
      c.lineWidth = 1.25;
      c.stroke();
    });
    $("legend").append(
      node("span", name + " " + ys[index].toFixed(mode === "speed" ? 1 : 3), ["blue", "orange", "green"][j]),
    );
  });
  $("chart").setAttribute(
    "aria-label",
    $("chart-title").textContent +
      " · " +
      $("legend").innerText +
      ". Use left and right arrows to inspect values.",
  );
}
$("chart").onpointermove = (e) => {
  if (!graph?.x.length) return;
  const x = graph.x,
    wanted = x[0] + ((x.at(-1) - x[0]) * (e.offsetX - 47)) / (e.target.clientWidth - 60);
  hover = x.reduce((k, v, i) => (Math.abs(v - wanted) < Math.abs(x[k] - wanted) ? i : k), 0);
  draw();
};
$("chart").onpointerleave = () => {
  hover = -1;
  draw();
};
$("chart").onkeydown = (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key) || !graph?.x.length) return;
  e.preventDefault();
  hover = Math.max(
    0,
    Math.min(
      graph.x.length - 1,
      (hover < 0 ? graph.x.length - 1 : hover) + (e.key === "ArrowRight" ? 1 : -1),
    ),
  );
  draw();
};
new ResizeObserver(draw).observe($("chart"));
function render() {
  const full = current();
  if (replay) {
    const sec = (((replay.paused || performance.now()) - replay.started) * replay.rate) / 1000;
    shown = full.filter((e) => e.elapsed_s <= sec);
    if (sec >= full.at(-1).elapsed_s) replay = null;
  } else shown = full;
  showProgress(shown);
  loadNetwork(shown);
  chartData(shown);
  showLog();
  showTable();
  followSample(shown, replay);
}
async function poll() {
  try {
    const response = await fetch("/api/events?cursor=" + encodeURIComponent(cursor));
    const page = await response.json();
    if (!response.ok) throw new Error(page.error);
    const before = shown[0]?.run_id;
    if (page.reset) {
      runs.clear();
      pinned = "";
      replay = null;
    }
    for (const e of page.events) {
      if (!runs.has(e.run_id)) runs.set(e.run_id, []);
      runs.get(e.run_id).push(e);
    }
    if (!pinned && before !== latest()[0]?.run_id) chartMode = seriesKey = "";
    const refreshed = !cursor || page.review !== reviewVersion;
    if (refreshed) await loadReview(page.review);
    if (
      !cursor ||
      page.events.length ||
      page.reset ||
      refreshed ||
      (!pinned && before !== latest()[0]?.run_id)
    )
      render();
    cursor = page.cursor;
    reviewVersion = page.review;
    $("connection").textContent = "Feed connected";
    $("connection").dataset.online = "true";
  } catch (err) {
    $("connection").textContent = "Retrying feed";
    $("connection").dataset.online = "false";
    $("connection").title = err.message;
    console.error(err);
  } finally {
    setTimeout(poll, 950);
  }
}

// The diagram follows one fixed inner validation clip per fold. Each row stores three
// input dot products, the hidden bias and the output weight, in that order.
const net = { run: null, groups: new Map(), key: "", index: null, unit: null, timer: null };
const signed = (v) => (v > 0 ? "+" : "") + v.toFixed(3);
const activation = ([scene, center, motion, bias]) => Math.max(0, scene + center + motion + bias);
const contribution = (row) => activation(row) * row[4];
function stopNet() {
  clearInterval(net.timer);
  net.timer = null;
  $("net-play").textContent = "Play epochs";
}
function loadNetwork(events) {
  const selected =
    events[0]?.stage === "benchmark-growth"
      ? events
      : [...runs.values()].findLast((r) => r.some((e) => e.network));
  if (!selected?.some((e) => e.network)) {
    stopNet();
    $("network").hidden = $("net-link").hidden = true;
    return;
  }
  $("network").hidden = $("net-link").hidden = false;
  const id = selected[0].run_id;
  if (net.run !== id || selected.length < net.length) {
    stopNet();
    net.run = id;
    net.key = "";
    net.index = net.unit = null;
  }
  net.length = selected.length;
  net.groups.clear();
  for (const e of selected) {
    if (!e.network) continue;
    const key = e.model + "-" + e.fold;
    if (!net.groups.has(key)) net.groups.set(key, []);
    net.groups.get(key).push(e);
  }
  const latestKey = [...net.groups.keys()].at(-1);
  const follow = !net.key && !statusNames[selected.at(-1).kind];
  net.current = net.groups.has(net.key)
    ? net.key
    : follow
      ? latestKey
      : net.groups.has("mlp_grow_prune-0")
        ? "mlp_grow_prune-0"
        : net.groups.has("mlp_grow-0")
          ? "mlp_grow-0"
          : latestKey;
  options(
    $("net-series"),
    [...net.groups].map(([key, rows]) => [
      key,
      labels[rows[0].model].split(" · ")[0] + " · Fold " + rows[0].fold,
    ]),
    net.current,
  );
  $("net-context").textContent =
    (statusNames[selected.at(-1).kind] ? "Recorded" : replay ? "Replay" : "Training") +
    " · Inner validation · One event clip per fold, 1.5 s ahead";
  renderNetwork();
}
function netRows() {
  return net.groups.get(net.current);
}
function seekNet(index) {
  stopNet();
  net.key = net.current;
  net.index = index;
  renderNetwork();
}
$("net-series").onchange = (e) => {
  net.current = e.target.value;
  net.unit = null;
  seekNet(null);
};
$("net-slider").oninput = (e) => seekNet(Number(e.target.value) - 1);
$("net-follow").onclick = () => {
  seekNet(null);
  net.key = "";
};
$("net-best").onclick = () => {
  const rows = netRows();
  const post = rows.filter((row) => row.unit_ids);
  const choices = post.length ? post : rows;
  seekNet(rows.indexOf(choices.reduce((a, b) => (a.validation_loss <= b.validation_loss ? a : b))));
};
$("net-play").onclick = () => {
  if (net.timer) return stopNet();
  net.key = net.current;
  if (net.index === null || net.index >= netRows().length - 1) net.index = 0;
  $("net-play").textContent = "Pause";
  renderNetwork();
  net.timer = setInterval(() => {
    if (++net.index >= netRows().length - 1) {
      net.index = netRows().length - 1;
      stopNet();
    }
    renderNetwork();
  }, 300);
};
function renderNetwork() {
  const rows = netRows();
  if (!rows?.length) return;
  const index = Math.min(net.index ?? rows.length - 1, rows.length - 1);
  const e = rows[index],
    units = e.network.units,
    values = units.map(contribution);
  const largest = Math.max(...values.map(Math.abs));
  // Keep a neuron's original slot and ID when the model compacts its tensors.
  const ids = e.unit_ids || units.map((_, i) => i + 1);
  const slots = e.unit_ids ? Math.max(...rows.slice(0, index + 1).map((row) => row.width)) : e.width;
  const removed = slots - e.width;
  const pinnedIndex = ids.indexOf(net.unit);
  const selected = pinnedIndex >= 0 ? pinnedIndex : values.findIndex((v) => Math.abs(v) === largest);
  $("net-removed").hidden = !removed;
  $("net-removed").textContent = removed + " pruned";
  $("net-best").textContent = rows.some((row) => row.unit_ids) ? "Best after pruning" : "Lowest loss";
  const unit = units[selected];
  $("net-epoch").textContent = "Epoch " + e.epoch + "/" + e.epochs;
  $("net-slider").max = rows.length;
  $("net-slider").value = e.epoch;
  $("net-width").textContent = e.width + " hidden neurons";
  $("net-active").textContent = units.filter((v) => activation(v) > 0).length + " active on this clip";
  $("net-loss").textContent = "Validation loss " + e.validation_loss.toFixed(4);
  $("net-fp").textContent =
    e.classification.fp +
    " / " +
    (e.classification.fp + e.classification.tn) +
    " false alarms at " +
    pct(e.classification.recall) +
    " recall";
  $("net-score").textContent = e.probe_score.toFixed(3);
  $("net-source").textContent = "View #" + e.source;
  $("net-source").disabled = !review?.rows.some((r) => r[0] === e.source);
  $("net-source").onclick = () => {
    stopNet();
    manual = true;
    showSample(e, "Network example");
    $("footage").scrollIntoView({ block: "center" });
  };
  [...$("net-inputs").querySelectorAll("strong")].forEach((label, i) => {
    label.textContent = signed(unit[i]);
    label.style.color = unit[i] >= 0 ? "var(--teal)" : "var(--rust)";
  });
  const grid = $("net-units");
  const cols = slots === 16 ? 4 : slots <= 64 || grid.parentElement.clientWidth < 510 ? 8 : 16;
  grid.style.setProperty("--columns", cols);
  while (grid.children.length > slots) grid.lastChild.remove();
  const byID = new Map(ids.map((id, i) => [id, i]));
  for (let id = 1; id <= slots; id++) {
    const i = byID.get(id);
    let b = grid.children[id - 1];
    if (!b) {
      b = node("button");
      b.onclick = () => {
        net.unit = id;
        renderNetwork();
      };
      grid.append(b);
    }
    b.disabled = i === undefined;
    if (b.disabled) {
      b.title = "Neuron " + id + " · pruned";
      b.setAttribute("aria-label", b.title);
      b.removeAttribute("aria-pressed");
      continue;
    }
    const v = values[i];
    const color = v === 0 ? "#c2d1e2" : v > 0 ? "#08755f" : "#ad4726";
    b.style.setProperty(
      "--fill",
      v === 0
        ? color
        : "color-mix(in srgb, " + color + " " + (38 + 62 * Math.sqrt(Math.abs(v) / largest)) + "%, white)",
    );
    b.title = "Neuron " + id + " · logit " + signed(v);
    b.setAttribute("aria-label", b.title);
    b.setAttribute("aria-pressed", String(selected === i));
  }
  $("net-detail").replaceChildren(
    node("strong", "Neuron " + ids[selected]),
    node("span", "Bias " + signed(unit[3])),
    node("span", "ReLU " + activation(unit).toFixed(3)),
    node("span", "Output weight " + signed(unit[4])),
    node("strong", "Logit contribution " + signed(values[selected])),
  );
  const marks = $("net-marks");
  marks.replaceChildren();
  rows.forEach((row, i) => {
    if (i && row.width === rows[i - 1].width && !(rows[i + 1]?.unit_ids && !row.unit_ids)) return;
    const b = node("button", "Epoch " + row.epoch + " · " + row.width + " neurons");
    b.onclick = () => seekNet(i);
    b.setAttribute("aria-pressed", String(row.epoch === e.epoch));
    marks.append(b);
  });
  drawNetworkLinks(unit, grid.children[ids[selected] - 1]);
}
function drawNetworkLinks(unit, button) {
  const canvas = $("net-wires");
  const { c, w, h } = plotContext(canvas);
  if (!w || !h) return;
  const rect = canvas.getBoundingClientRect();
  function point(el, side) {
    const box = el.getBoundingClientRect();
    return [
      box.left - rect.left + box.width * (side === "left" ? 0 : side === "right" ? 1 : 0.5),
      box.top - rect.top + box.height * (side === "top" ? 0 : side === "bottom" ? 1 : 0.5),
    ];
  }
  const vertical = matchMedia("(max-width:820px)").matches;
  const center = point(button);
  function link([x, y], [x2, y2], value) {
    const mx = (x + x2) / 2,
      my = (y + y2) / 2;
    c.beginPath();
    c.moveTo(x, y);
    if (vertical) c.bezierCurveTo(x, my, x2, my, x2, y2);
    else c.bezierCurveTo(mx, y, mx, y2, x2, y2);
    c.lineWidth = 1.7;
    c.strokeStyle = value === 0 ? "#95a7bd" : value > 0 ? "#08755f" : "#ad4726";
    c.stroke();
  }
  [...$("net-inputs").children].forEach((el, i) =>
    link(point(el, vertical ? "bottom" : "right"), center, unit[i]),
  );
  link(center, point($("net-output"), vertical ? "top" : "left"), contribution(unit));
}
new ResizeObserver(() => {
  if (!$("network").hidden) renderNetwork();
}).observe($("net-flow"));
