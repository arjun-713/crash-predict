"use strict";

let review,
  method,
  cutoff,
  candidates = [],
  position = 0,
  example = null,
  preview = null,
  manual = false;
let lastSampleAt = 0,
  sampleRun = "",
  chartBins;
const video = $("video");
const outcomes = { tp: "Event caught", fp: "False alarm", fn: "Missed event", tn: "Correctly clear" };
const outcome = (target, score) => (target ? (score >= cutoff ? "tp" : "fn") : score >= cutoff ? "fp" : "tn");
const horizon = () => Number($("horizon").value);
const defaultCut = () => method.development_only.threshold_at_80_recall_1500ms;
async function loadReview(version) {
  review = version ? await (await fetch("/api/review")).json() : null;
  $("review-empty").hidden = !!review;
  $("explorer").hidden = !review;
  for (const key of ["method", "horizon", "filter", "prev", "next"]) $(key).disabled = !review;
  if (!review) {
    video.pause();
    clearWeights();
    preview = null;
    example = null;
    candidates = [];
    video.removeAttribute("src");
    video.load();
    $("transport").hidden = true;
    $("video-empty").hidden = false;
    $("video-empty").textContent = "Load development predictions to review examples.";
    for (const key of ["clip-id", "clip-outcome", "clip-index", "clip-description", "clip-scores"])
      $(key).replaceChildren();
    $("dataset").textContent = "Nexar benchmark";
    $("cohort").textContent = "Out-of-fold predictions";
    return;
  }
  const n = review.rows.length / 3;
  $("dataset").textContent =
    "Nexar · " +
    fmt(n) +
    " development videos · " +
    review.models.length +
    " models · Fold " +
    review.holdout +
    " excluded";
  options(
    $("method"),
    review.models.map((m) => [m.mode, modelName(m.mode)]),
    review.models[0].mode,
  );
  chooseMethod();
}
function chooseMethod() {
  method = review.models.find((m) => m.mode === $("method").value);
  cutoff = defaultCut();
  $("threshold").value = cutoff;
  recalculate(false);
  showTable();
}
$("method").onchange = chooseMethod;
$("horizon").onchange = () => recalculate(false);
$("threshold").oninput = (e) => {
  cutoff = Number(e.target.value);
  recalculate(false);
};
$("reset").onclick = () => {
  cutoff = defaultCut();
  $("threshold").value = cutoff;
  recalculate(false);
};
$("filter").onchange = () => {
  manual = true;
  recalculate(true);
};
function recalculate(reset) {
  const counts = { tp: 0, fn: 0, fp: 0, tn: 0 };
  const filter = $("filter").value;
  const h = horizon(),
    old = example?.id;
  const bins = [Array(32).fill(0), Array(32).fill(0)];
  candidates = [];
  review.rows.forEach(([id, fold, ms, end, target], i) => {
    if (ms !== h) return;
    const score = method.scores[i],
      result = outcome(target, score);
    counts[result]++;
    bins[target][Math.min(31, Math.floor(score * 32))]++;
    if (filter === "all" || result === filter)
      candidates.push({ id, fold, end, target, score, result, index: i });
  });
  if (filter !== "all") candidates.sort((a, b) => Math.abs(b.score - cutoff) - Math.abs(a.score - cutoff));
  chartBins = bins;
  drawDistribution();
  const { tp, fp, fn, tn } = counts;
  const total = tp + fp + fn + tn;
  $("cohort").textContent =
    fmt(total) +
    " clips · " +
    fmt(tp + fn) +
    " events · " +
    fmt(fp + tn) +
    " normal · Out-of-fold predictions";
  const values = [
    ["Average precision", method["ap_" + h + "ms"].toFixed(3)],
    ["Accuracy", pct((tp + tn) / total)],
    ["Precision", tp + fp ? pct(tp / (tp + fp)) : "—"],
    ["Recall", pct(tp / (tp + fn))],
    ["F1 score", ((2 * tp) / (2 * tp + fp + fn)).toFixed(3)],
    ["False positive rate", pct(fp / (fp + tn))],
  ];
  $("measures").replaceChildren(
    ...values.map(([name, value]) => {
      const part = node("div");
      part.append(node("span", name), node("strong", value));
      return part;
    }),
  );
  $("cut-label").textContent = "Cutoff " + cutoff.toFixed(3);
  $("policy").textContent =
    (cutoff === defaultCut()
      ? "Default targets 80% recall at 1.5 s on pooled development scores." +
        (method.development_only.matched_recall["1500"].recall > 0.8
          ? " Ties raise recall to " + pct(method.development_only.matched_recall["1500"].recall) + "."
          : "")
      : "Custom cutoff for exploration only.") + " Saved models stay unchanged.";
  $("matrix").replaceChildren(
    ...["tp", "fn", "fp", "tn"].map((k) => {
      const btn = node(
        "button",
        { tp: "Events caught", fp: "False alarms", fn: "Missed events", tn: "Correctly clear" }[k],
      );
      btn.dataset.bad = String(k === "fp" || k === "fn");
      btn.setAttribute("aria-pressed", String(k === filter));
      btn.disabled = !counts[k];
      btn.append(node("strong", fmt(counts[k])));
      btn.onclick = () => {
        $("filter").value = k === filter ? "all" : k;
        manual = true;
        recalculate(true);
        $("footage").scrollIntoView({ block: "nearest" });
      };
      return btn;
    }),
  );
  position = reset
    ? 0
    : Math.max(
        0,
        candidates.findIndex((c) => c.id === old),
      );
  showExample();
}
function drawDistribution() {
  if (!chartBins) return;
  const { c, w, h } = plotContext($("distribution"));
  const step = w / chartBins[0].length,
    height = h - 16,
    peak = Math.max(...chartBins.flat());
  c.strokeStyle = "#e0e9f3";
  c.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const y = h - (i * height) / 3;
    c.beginPath();
    c.moveTo(0, y);
    c.lineTo(w, y);
    c.stroke();
  }
  chartBins.forEach((bins, j) => {
    c.fillStyle = palette[j];
    bins.forEach((n, i) => {
      const size = (height * n) / peak;
      c.fillRect(i * step + (j * step) / 2 + 1, h - size, Math.max(1, step / 2 - 1.5), size);
    });
  });
  c.strokeStyle = "#152e4a";
  c.setLineDash([4, 3]);
  c.lineWidth = 2;
  c.beginPath();
  c.moveTo(w * cutoff, 0);
  c.lineTo(w * cutoff, h);
  c.stroke();
  c.fillStyle = "#526782";
  c.fillText("Peak " + peak + " clips", 0, 10);
}
new ResizeObserver(drawDistribution).observe($("distribution"));
$("distribution").onclick = (e) => {
  $("threshold").value = e.offsetX / e.target.clientWidth;
  $("threshold").dispatchEvent(new Event("input"));
};
function showExample() {
  example = candidates[position];
  $("prev").disabled = $("next").disabled = candidates.length < 2;
  $("footage").querySelector(".controls").hidden = false;
  $("clip-title").textContent = "Clip review";
  $("clip-scores").replaceChildren();
  if (!example) {
    video.pause();
    clearWeights();
    preview = null;
    video.removeAttribute("src");
    video.load();
    $("video-empty").textContent = "No matching videos. Select a different outcome.";
    $("video-empty").hidden = false;
    $("transport").hidden = true;
    for (const k of ["clip-id", "clip-outcome", "clip-description", "clip-index"]) $(k).textContent = "";
    return;
  }
  const { id, fold, target, result, score, end } = example;
  $("clip-description").textContent = modelName(method.mode) + " · Score " + score.toFixed(3);
  $("clip-index").textContent = fmt(position + 1) + " / " + fmt(candidates.length);
  $("clip-outcome").textContent = outcomes[result];
  $("clip-outcome").dataset.bad = String(result === "fn" || result === "fp");
  $("clip-id").textContent = "#" + id + " · Fold " + fold;
  if (target) {
    for (const h of [1500, 1000, 500]) {
      const index = review.rows.findIndex((r) => r[0] === id && r[2] === h);
      const btn = node("button", (h / 1000).toFixed(1) + " s · " + method.scores[index].toFixed(3));
      btn.setAttribute("aria-pressed", String(h === horizon()));
      btn.onclick = () => {
        $("horizon").value = h;
        manual = true;
        recalculate(false);
      };
      $("clip-scores").append(btn);
    }
  } else
    $("clip-scores").append(node("p", "Normal driving · The same midpoint is used at all three lead times."));
  const samples = review.attention?.windows[example.index];
  const inspect = samples && ["agent_attention", "scene_agent_attention"].includes(method.mode);
  setPreview(id, end, inspect ? samples : null);
  $("inspect").hidden = !samples || !!inspect;
}
function move(step) {
  manual = true;
  if (!candidates.length) return;
  position = (position + step + candidates.length) % candidates.length;
  showExample();
}
$("prev").onclick = () => move(-1);
$("next").onclick = () => move(1);
function followSample(run, replaying) {
  if (!review) return;
  if (sampleRun !== run[0]?.run_id) {
    manual = false;
    sampleRun = run[0]?.run_id;
    lastSampleAt = -Infinity;
  }
  if (manual) return;
  if (!replaying && statusNames[run.at(-1)?.kind]) {
    if ($("clip-title").textContent !== "Clip review") showExample();
    return;
  }
  const sample = run.findLast((e) => e.source && e.endpoint_s != null);
  if (!sample || performance.now() - lastSampleAt < 2000) return;
  if (!review.rows.some((r) => r[0] === sample.source)) return;
  lastSampleAt = performance.now();
  showSample(sample, sample.network ? "Network example" : replaying ? "Recorded sample" : "Training sample");
}
function showSample(sample, title) {
  $("footage").querySelector(".controls").hidden = true;
  $("clip-title").textContent = title;
  $("clip-id").textContent = "#" + sample.source;
  $("clip-description").textContent = sample.message;
  $("clip-outcome").textContent =
    sample.target === 1 ? "Event" : sample.target === 0 ? "Normal" : "Source video";
  delete $("clip-outcome").dataset.bad;
  $("clip-index").textContent = "Ends at " + sample.endpoint_s.toFixed(2) + " s";
  const back = node("button", "Review validation clips");
  back.onclick = () => {
    manual = true;
    showExample();
  };
  $("clip-scores").replaceChildren(back);
  setPreview(sample.source, sample.endpoint_s);
}
$("inspect").onclick = () => {
  manual = true;
  $("filter").value = "all";
  $("method").value = "agent_attention";
  chooseMethod();
};
let lastMoment = -1;
function clearWeights() {
  $("inspect").hidden = $("weights").hidden = $("vehicles").hidden = true;
  lastMoment = -1;
}
function showWeights(samples, end) {
  $("weights").hidden = $("vehicles").hidden = false;
  $("weight-info").textContent = "";
  $("vehicles").getContext("2d").clearRect(0, 0, $("vehicles").width, $("vehicles").height);
  const max = Math.max(0.001, ...samples.map(([weight]) => weight));
  $("moments").replaceChildren(
    ...samples.map(([weight], i) => {
      const time = end - (samples.length - 1 - i) / review.attention.hz;
      const button = node("button", Math.round(weight * 100) + "%");
      const bar = node("i");
      bar.style.height = (27 * weight) / max + "px";
      button.prepend(bar);
      button.title = time.toFixed(2) + " s · " + pct(weight) + " time weight";
      button.setAttribute("aria-label", button.title);
      button.onclick = () => {
        video.pause();
        video.currentTime = time;
      };
      return button;
    }),
  );
}
function drawVehicles() {
  const { samples, end } = preview;
  const i = Math.max(
    0,
    Math.min(
      samples.length - 1,
      Math.round(samples.length - 1 + (video.currentTime - end) * review.attention.hz),
    ),
  );
  if (lastMoment === i) return;
  lastMoment = i;
  const [, boxes] = samples[i];
  $("weight-info").textContent = boxes.length
    ? boxes.length + (boxes.length === 1 ? " vehicle" : " vehicles")
    : "No vehicles detected";
  [...$("moments").children].forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
  const { c, w, h } = plotContext($("vehicles"));
  const scale = Math.min(w / 568, h / 320);
  c.translate((w - 568 * scale) / 2, (h - 320 * scale) / 2);
  const top = Math.max(0, ...boxes.map((b) => b[5]));
  for (const [x1, y1, x2, y2, id, weight] of boxes) {
    const x = x1 * 568 * scale,
      y = y1 * 320 * scale;
    c.strokeStyle = weight === top ? "#66ffca" : "#fff";
    c.lineWidth = weight === top ? 2.5 : 1.5;
    c.strokeRect(x, y, (x2 - x1) * 568 * scale, (y2 - y1) * 320 * scale);
    const label = "#" + id + "  " + Math.round(weight * 100) + "%";
    const width = c.measureText(label).width + 8;
    const left = Math.min(x, 568 * scale - width);
    c.fillStyle = "#0a213bf0";
    c.fillRect(left, Math.max(0, y - 17), width, 17);
    c.fillStyle = c.strokeStyle;
    c.fillText(label, left + 4, Math.max(0, y - 17) + 13);
  }
}
new ResizeObserver(() => {
  lastMoment = -1;
  if (preview?.samples) drawVehicles();
}).observe(video);
video.addEventListener("seeked", () => {
  if (video.paused && preview?.samples) tick();
});
function setPreview(id, end, samples = null) {
  clearWeights();
  if (samples) showWeights(samples, end);
  if (preview?.id === id && preview.end === end && preview.samples === samples && !video.error) {
    if (samples) drawVehicles();
    return;
  }
  const start = Math.max(0, end - (samples ? (samples.length - 1) / review.attention.hz : 3.5));
  preview = { id, start, end, samples };
  $("scrub").min = start;
  $("scrub").max = end;
  $("scrub").value = start;
  $("video-empty").textContent = "Loading recording…";
  $("video-empty").hidden = false;
  $("transport").hidden = true;
  video.pause();
  video.src = "/video/" + encodeURIComponent(id) + ".mp4";
  video.onloadedmetadata = () => {
    video.currentTime = start;
  };
  video.onseeked = video.onloadeddata = () => {
    if (
      !preview ||
      video.seeking ||
      $("transport").hidden === false ||
      Math.abs(video.currentTime - start) > 0.1
    )
      return;
    $("video-empty").hidden = true;
    $("transport").hidden = false;
    tick();
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
  };
}
video.onerror = () => {
  if (!preview || !video.hasAttribute("src")) return;
  $("video-empty").textContent = "Video unavailable. Check the local dataset path.";
  $("video-empty").hidden = false;
  $("transport").hidden = true;
};
function playbackState() {
  $("play").setAttribute("aria-label", video.paused ? "Play clip" : "Pause clip");
  $("play-icon").setAttribute("d", video.paused ? "M6 4 16 10 6 16Z" : "M5 4H8V16H5ZM12 4H15V16H12Z");
}
video.onplay = video.onpause = playbackState;
function tick() {
  if (preview && !video.seeking) {
    if (!video.paused && video.currentTime >= preview.end) video.currentTime = preview.start;
    if (preview.samples) drawVehicles();
    $("scrub").value = video.currentTime;
    $("time").textContent = video.currentTime.toFixed(1) + " / " + preview.end.toFixed(1) + " s";
  }
  if (!video.paused) frameID = requestAnimationFrame(tick);
}
let frameID;
video.onplaying = () => {
  cancelAnimationFrame(frameID);
  tick();
};
video.ontimeupdate = () => {
  if (video.paused) tick();
};
$("play").onclick = () => (video.paused ? video.play().catch(() => {}) : video.pause());
$("scrub").oninput = (e) => {
  video.pause();
  video.currentTime = Number(e.target.value);
};
function spread(values) {
  const ns = "http://www.w3.org/2000/svg",
    svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", 118);
  svg.setAttribute("height", 16);
  svg.setAttribute("aria-label", "Fold mean AP " + values.map((v) => v.toFixed(3)).join(", "));
  const x = (v) => 5 + 108 * v;
  function mark(tag, attrs) {
    const e = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    svg.append(e);
  }
  mark("line", { x1: 5, x2: 113, y1: 8, y2: 8, stroke: "#d7e2ed", "stroke-width": 3 });
  mark("line", {
    x1: x(Math.min(...values)),
    x2: x(Math.max(...values)),
    y1: 8,
    y2: 8,
    stroke: palette[0],
    "stroke-width": 3,
  });
  for (const v of values) mark("circle", { cx: x(v), cy: 8, r: 3, fill: palette[0], stroke: "white" });
  return svg;
}
function showTable() {
  const folds = new Map();
  const summary = recent(shown, "summary");
  const useReview = review && !pinned && (!shown.length || statusNames[shown.at(-1)?.kind]);
  if (useReview) {
    for (const m of review.models)
      for (const [fold, values] of Object.entries(m.folds)) {
        if (!folds.has(fold)) folds.set(fold, {});
        folds.get(fold)[m.mode] = values;
      }
    folds.set("mean", Object.fromEntries(review.models.map((m) => [m.mode, m])));
  } else {
    for (const e of shown.filter((e) => e.kind === "metrics")) {
      const key = String(e.fold);
      if (!folds.has(key)) folds.set(key, {});
      folds.get(key)[e.model] = e.metrics;
    }
    if (summary) folds.set("mean", summary.results);
  }
  const chosen = $("fold").dataset.chosen;
  const key = folds.has(chosen) ? chosen : [...folds.keys()].at(-1);
  options(
    $("fold"),
    [...folds.keys()].reverse().map((k) => [k, k === "mean" ? "All folds" : "Fold " + k]),
    key,
  );
  $("fold").hidden = folds.size < 2;
  $("table-note").textContent = useReview
    ? "Development AP by lead time · Select a model to explore its predictions"
    : folds.size
      ? "Selected run · Average precision by lead time"
      : "Waiting for validation scores in this run.";
  $("results-body").replaceChildren(
    ...Object.entries(folds.get(key) || {})
      .sort((a, b) => b[1].mean_ap - a[1].mean_ap)
      .map(([mode, metrics]) => {
        const row = node("tr"),
          first = node("td"),
          name = modelName(mode);
        if (useReview) {
          const b = node("button", name);
          b.onclick = () => {
            $("method").value = mode;
            manual = true;
            chooseMethod();
            $("validation").scrollIntoView();
          };
          first.append(b);
          if (method?.mode === mode) row.classList.add("selected");
        } else first.append(name);
        row.append(first);
        for (const k of ["ap_500ms", "ap_1000ms", "ap_1500ms", "mean_ap"])
          row.append(node("td", metrics[k].toFixed(4)));
        const td = node("td");
        const values = [...folds].filter(([k, v]) => k !== "mean" && v[mode]).map(([, v]) => v[mode].mean_ap);
        td.append(values.length ? spread(values) : "—");
        td.title = values.map((v) => v.toFixed(4)).join(" · ");
        row.append(td);
        return row;
      }),
  );
}
$("fold").onchange = (e) => {
  e.target.dataset.chosen = e.target.value;
  showTable();
};
poll();
