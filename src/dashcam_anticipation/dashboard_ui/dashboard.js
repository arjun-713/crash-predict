"use strict";

const stages = [
  ["prepare", "Split dataset"],
  ["extract", "CPU features"],
  ["encode", "GPU embeddings"],
  ["benchmark", "CPU models"],
  ["benchmark-neural", "Neural models"],
  ["encode-dino", "DINOv2 frames"],
  ["benchmark-dino", "DINOv2 models"],
  ["compare", "Compare models"],
];
const methods = {
  rgb: "RGB",
  flow: "Optical flow",
  rgb_flow: "RGB + flow",
  resnet_last: "ResNet · last frame",
  resnet_mean: "ResNet · mean pool",
  resnet_gru: "ResNet · GRU",
  dino_spatial: "DINOv2 · spatial",
  dino_motion: "DINOv2 · motion",
  dino_fusion: "DINOv2 · fusion",
  dino_ensemble: "DINOv2 · ensemble",
};
const metricKeys = ["ap_500ms", "ap_1000ms", "ap_1500ms", "mean_ap"];
const terminalStates = { complete: "Done", error: "Failed", interrupted: "Interrupted" };
const id = (name) => document.getElementById(name);
const formatNumber = new Intl.NumberFormat();
let events = [];
let selectedRun = "";
let activeSeries = [];
let selectedSeries = "";
let selectedFold = "";

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function labelFor(stage) {
  return stages.find(([key]) => key === stage)?.[1] ?? stage;
}

function methodFor(model) {
  return methods[model] ?? model;
}

function timeLabel(timestamp) {
  return new Date(timestamp).toLocaleTimeString([], { hour12: false });
}

function displayDuration(seconds) {
  const whole = Math.floor(seconds);
  return whole < 60 ? `${whole}s` : `${Math.floor(whole / 60)}m ${whole % 60}s`;
}

function option(select, value, label) {
  const item = element("option", label);
  item.value = value;
  select.append(item);
}

const stageButtons = new Map(stages.map(([key, label]) => {
  const button = element("button", undefined, "stage");
  button.type = "button";
  button.disabled = true;
  button.setAttribute("aria-pressed", "false");
  button.append(element("span", label, "stage-title"), element("span", "Waiting", "stage-state"));
  id("stages").append(button);
  return [key, button];
}));

function groupRuns() {
  const runs = new Map();
  for (const event of events) {
    if (!runs.has(event.run_id)) runs.set(event.run_id, []);
    runs.get(event.run_id).push(event);
  }
  return runs;
}

function updateRunControls(runs, viewed) {
  const runSelect = id("run");
  const runIds = [...runs.keys()];
  if (runSelect.options.length !== runIds.length + 1 ||
      runIds.some((key, index) => runSelect.options[index + 1]?.value !== key)) {
    runSelect.replaceChildren();
    option(runSelect, "", "Follow latest");
    for (const [key, history] of runs) {
      option(runSelect, key, `${labelFor(history[0].stage)} · ${timeLabel(history[0].timestamp)}`);
    }
  }
  runSelect.disabled = runs.size === 0;
  runSelect.value = selectedRun;

  for (const [stage, button] of stageButtons) {
    const latest = [...runs.values()].findLast((run) => run[0].stage === stage);
    const last = latest?.at(-1);
    const state = last ? (terminalStates[last.kind] ?? "Running") : "Waiting";
    button.disabled = !last;
    button.dataset.state = state;
    button.setAttribute("aria-pressed", String(viewed[0]?.stage === stage));
    button.lastElementChild.textContent = state;
    button.onclick = () => {
      selectedRun = last.run_id;
      selectedSeries = selectedFold = "";
      render();
    };
  }
}

function showActivity(run) {
  const last = run.at(-1);
  const state = last ? (terminalStates[last.kind] ?? "Running") : "Waiting";
  id("state").textContent = state;
  id("state").dataset.state = state;
  if (!last) {
    id("activity-title").textContent = "Waiting for a run";
    id("elapsed").textContent = "";
    id("activity-detail").replaceChildren("Start a benchmark command with ",
      element("code", "--events runs/training.jsonl"), ".");
    id("progress").hidden = true;
    return;
  }

  const task = run.findLast((event) => event.kind === "model");
  const progress = run.findLast((event) => event.current !== undefined &&
    (!task || event.model === task.model && event.fold === task.fold));
  const availableProgress = progress && (last.kind === "progress" || last.kind === "batch");
  const details = [];
  if (last.model !== undefined || (task && state === "Running")) {
    details.push(methodFor(last.model ?? task.model), `Fold ${last.fold ?? task.fold}`);
  }
  if (last.epoch) details.push(`Epoch ${last.epoch} / ${last.epochs}`);
  if (availableProgress) {
    details.push(`${formatNumber.format(progress.current)} / ${formatNumber.format(progress.total)} ${progress.unit}`);
    if (progress.source) details.push(`Video ${progress.source}`);
  }
  const config = run.find((event) => event.kind === "configure");
  if (config) {
    const complete = run.filter((event) => event.kind === "metrics").length;
    details.push(`${complete} / ${config.total_models} model evaluations`);
  }
  const device = run.findLast((event) => event.device)?.device;
  if (device) details.push(device.toUpperCase());
  if (last.kind === "start" && last.output) details.push(last.output);
  if (last.kind === "error") details.push(last.message);
  if (last.kind === "epoch") details.push(`Loss ${last.loss.toFixed(4)}`);

  id("activity-title").textContent = state === "Running" ? last.message : labelFor(last.stage);
  id("activity-detail").textContent = details.join(" · ") || last.message;
  id("elapsed").textContent = `${displayDuration(last.elapsed_s)} elapsed · ${timeLabel(last.timestamp)}`;
  const bar = id("progress");
  bar.hidden = !availableProgress && (!config || state !== "Running");
  if (availableProgress) {
    bar.max = progress.total;
    bar.value = progress.current;
    bar.setAttribute("aria-label", `Current ${progress.unit} progress`);
  } else if (config) {
    bar.max = config.total_models;
    bar.value = run.filter((event) => event.kind === "metrics").length;
    bar.setAttribute("aria-label", "Model evaluation progress");
  }
}

function showLoss(run) {
  const series = new Map();
  for (const event of run) {
    if (event.kind !== "epoch") continue;
    const key = `${event.model}/${event.fold}`;
    if (!series.has(key)) series.set(key, []);
    series.get(key).push(event);
  }
  const select = id("model");
  const keys = [...series.keys()];
  if (select.options.length !== keys.length ||
      keys.some((key, index) => select.options[index]?.value !== key)) {
    select.replaceChildren();
    for (const key of keys) {
      const [{ model, fold }] = series.get(key);
      option(select, key, `${methodFor(model)} · Fold ${fold}`);
    }
  }
  const key = series.has(selectedSeries) ? selectedSeries : keys.at(-1);
  select.value = key ?? "";
  activeSeries = series.get(key) ?? [];
  for (const name of ["model-field", "loss-chart", "loss-details"]) id(name).hidden = !activeSeries.length;
  id("loss-empty").hidden = Boolean(activeSeries.length);
  id("loss-values").replaceChildren(...activeSeries.map((point) =>
    element("li", point.loss.toFixed(4))));
  drawLoss();
}

function drawLoss() {
  const canvas = id("loss-chart");
  if (!activeSeries.length) return;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  const left = 46, top = 14, right = width - 15, bottom = height - 26;
  const losses = activeSeries.map((point) => point.loss);
  const min = Math.min(...losses), max = Math.max(...losses);
  const padding = Math.max((max - min) * .15, max * .03, .005);
  const low = Math.max(0, min - padding);
  const high = max + padding;
  const epochCount = activeSeries[0].epochs;
  const x = (epoch) => left + (right - left) * (epoch - 1) / Math.max(1, epochCount - 1);
  const y = (loss) => bottom - (bottom - top) * (loss - low) / (high - low);
  context.font = "11px ui-monospace, monospace";
  context.fillStyle = "#526782";
  context.strokeStyle = "#d7e2ed";
  context.textAlign = "right";
  for (let tick = 0; tick <= 4; tick++) {
    const value = low + (high - low) * tick / 4;
    const row = y(value);
    context.beginPath();
    context.moveTo(left, row);
    context.lineTo(right, row);
    context.stroke();
    context.fillText(value.toFixed(3), left - 7, row + 4);
  }
  context.textAlign = "center";
  const ticks = [...new Set([1, Math.ceil(epochCount / 2), epochCount])];
  for (const epoch of ticks) context.fillText(String(epoch), x(epoch), height - 7);
  context.strokeStyle = context.fillStyle = "#185eb7";
  context.lineWidth = 2;
  context.beginPath();
  activeSeries.forEach((point, index) => {
    const px = x(point.epoch), py = y(point.loss);
    if (index === 0) context.moveTo(px, py);
    else context.lineTo(px, py);
  });
  context.stroke();
  for (const point of activeSeries) {
    context.beginPath();
    context.arc(x(point.epoch), y(point.loss), 3, 0, 2 * Math.PI);
    context.fill();
  }
  const first = activeSeries[0], last = activeSeries.at(-1);
  canvas.setAttribute("aria-label",
    `${methodFor(first.model)}, fold ${first.fold}. Training loss ${first.loss.toFixed(4)} at epoch ${first.epoch} and ${last.loss.toFixed(4)} at epoch ${last.epoch}.`);
}

function showScores(run) {
  const scores = new Map();
  const summary = run.findLast((event) => event.kind === "summary");
  if (summary) scores.set("mean", summary.results);
  for (const event of run) {
    if (event.kind !== "metrics") continue;
    const key = String(event.fold);
    if (!scores.has(key)) scores.set(key, {});
    scores.get(key)[event.model] = event.metrics;
  }
  const select = id("fold");
  const keys = [...scores.keys()];
  if (select.options.length !== keys.length ||
      keys.some((key, index) => select.options[index]?.value !== key)) {
    select.replaceChildren();
    for (const key of keys) option(select, key, key === "mean" ? "Fold averages" : `Fold ${key}`);
  }
  const key = scores.has(selectedFold) ? selectedFold : (summary ? "mean" : keys.at(-1));
  select.value = key ?? "";
  const rows = Object.entries(scores.get(key) ?? {});
  rows.sort(([, one], [, two]) => two.mean_ap - one.mean_ap || two.ap_1500ms - one.ap_1500ms);
  id("fold-field").hidden = keys.length < 2;
  id("results-empty").hidden = Boolean(rows.length);
  id("results-wrap").hidden = !rows.length;
  id("results-body").replaceChildren(...rows.map(([model, values]) => {
    const row = element("tr");
    const name = element("th", methodFor(model));
    name.scope = "row";
    row.append(name, ...metricKeys.map((metric) => element("td", values[metric].toFixed(3))));
    return row;
  }));
}

function showLog(run) {
  const milestones = run.filter((event) => event.kind !== "batch");
  id("event-count").textContent = milestones.length ?
    `${formatNumber.format(milestones.length)} events` : "";
  id("log-empty").hidden = Boolean(milestones.length);
  id("event-log").replaceChildren(...milestones.slice(-100).reverse().map((event) => {
    const row = element("li");
    const time = element("time", timeLabel(event.timestamp));
    time.dateTime = event.timestamp;
    const bits = [];
    if (event.model) bits.push(methodFor(event.model), `fold ${event.fold}`);
    if (event.current !== undefined) bits.push(`${event.current} / ${event.total} ${event.unit}`);
    if (event.source) bits.push(`video ${event.source}`);
    if (event.epoch) bits.push(`epoch ${event.epoch} / ${event.epochs}`);
    if (event.loss !== undefined) bits.push(`loss ${event.loss.toFixed(4)}`);
    if (event.metrics) bits.push(`mean AP ${event.metrics.mean_ap.toFixed(3)}`);
    if (event.train_windows !== undefined) bits.push(`${event.train_windows} train · ${event.val_windows} validation windows`);
    if (event.batch_size) bits.push(`${event.epochs} epochs · batch ${event.batch_size}`);
    if (event.seed !== undefined) bits.push(`seed ${event.seed}`);
    if (event.device) bits.push(event.device.toUpperCase());
    if (event.weights) bits.push(`weights ${event.weights}`);
    if (event.output) bits.push(event.output);
    if (event.evaluation_folds) bits.push(`evaluation folds ${event.evaluation_folds.join(", ")}`);
    if (event.reserved_fold !== undefined && event.reserved_fold !== null) {
      bits.push(`reserved fold ${event.reserved_fold}`);
    }
    if (event.positive !== undefined) bits.push(`${event.positive} positives · ${event.folds} folds`);
    row.append(time, element("strong", event.kind === "error" ? "Error" : event.message),
      element("span", event.kind === "error" ? event.message : bits.join(" · ")));
    return row;
  }));
}

function render() {
  const runs = groupRuns();
  if (!runs.has(selectedRun)) selectedRun = "";
  const viewed = runs.get(selectedRun) ?? [...runs.values()].at(-1) ?? [];
  updateRunControls(runs, viewed);
  showActivity(viewed);
  showLoss(viewed);
  showScores(viewed);
  showLog(viewed);
}

id("run").addEventListener("change", (event) => {
  selectedRun = event.target.value;
  selectedSeries = selectedFold = "";
  render();
});
id("model").addEventListener("change", (event) => {
  selectedSeries = event.target.value;
  render();
});
id("fold").addEventListener("change", (event) => {
  selectedFold = event.target.value;
  render();
});
new ResizeObserver(drawLoss).observe(id("loss-chart"));

let previousPayload;
async function poll() {
  const connection = id("connection");
  try {
    const response = await fetch("/api/events", { cache: "no-store" });
    const payload = await response.text();
    if (!response.ok) throw new Error(JSON.parse(payload).error);
    if (payload !== previousPayload) {
      events = JSON.parse(payload).events;
      render();
      previousPayload = payload;
    }
    connection.textContent = "Live feed";
    connection.dataset.online = "true";
    connection.removeAttribute("title");
  } catch (error) {
    connection.textContent = "Feed unavailable · retrying";
    connection.dataset.online = "false";
    connection.title = error.message;
  } finally {
    window.setTimeout(poll, 1500);
  }
}
render();
poll();
