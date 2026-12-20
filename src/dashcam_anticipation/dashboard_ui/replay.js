"use strict";
const $ = (id) => document.getElementById(id),
  film = $("film"),
  trace = $("trace");
const names = {
  caught: "Event caught",
  miss: "Missed event",
  clear: "Correctly clear",
  false_alarm: "False alarm",
  unlabeled: "Unlabeled",
};
const time = (t) => t.toFixed(2) + " s";
let report,
  uploadResult,
  rows = [],
  record = null,
  local = "",
  version = 0,
  frame,
  hover = null;
function notice(message = "", error = false, amount = null) {
  $("notice").hidden = !message;
  $("notice").classList.toggle("error", error);
  $("message").textContent = message;
  $("job").hidden = amount === null;
  $("job").value = amount ?? 0;
}
async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.headers.get("content-type")?.includes("application/json"))
    throw new Error("Recording unavailable. Refresh the page to reload examples.");
  const body = await response.json();
  if (!response.ok || body.status === "error") throw new Error(body.error || "Analysis failed.");
  return body;
}
function seek(t) {
  if (!record) return;
  film.currentTime = Math.max(0, Math.min(t, record.duration));
  sync();
}
function sync() {
  if (!record) return;
  const t = film.currentTime;
  const p = record.points.findLast((item) => item.timestamp_s <= t);
  const after = record.event != null && t >= record.event;
  const score = after ? null : p?.score;
  $("score").textContent = score == null ? "—" : score.toFixed(3);
  $("clock").textContent = time(t);
  $("level").style.width = (score ?? 0) * 100 + "%";
  const high = score >= record.threshold;
  $("level").style.background = high ? "var(--rust)" : "var(--blue)";
  const alert = record.alerts.some((a) => t >= a && t < a + 0.75);
  $("state-text").textContent = after
    ? "Scoring ended at event"
    : !p
      ? "Gathering context"
      : alert
        ? "Alert confirmed"
        : high
          ? "Above cutoff"
          : "Below cutoff";
  draw();
}
function tick() {
  sync();
  if (!film.paused) frame = requestAnimationFrame(tick);
}
film.onplaying = () => {
  cancelAnimationFrame(frame);
  tick();
};
film.onseeked = film.onpause = sync;
film.onerror = () => {
  if (film.hasAttribute("src")) notice("Video playback failed. Check the local file or use H.264 MP4.", true);
};
function show(data, url, title, keepTime = false) {
  film.pause();
  if (local && local !== url) {
    URL.revokeObjectURL(local);
    local = "";
  }
  record = data;
  const model = data.mode === "vjepa2_scene" ? "V-JEPA 2 + DINOv2" : "DINOv2 ensemble";
  $("active-engine").textContent = model + (data.id ? " · Recorded example" : " · Local MP4");
  $("rule").hidden = data.id ? !report.strict : !uploadResult?.strict;
  hover = null;
  $("blank").hidden = true;
  if (!keepTime) film.src = url;
  $("file").textContent = title;
  $("outcome").textContent = names[data.outcome];
  $("outcome").style.color = ["false_alarm", "miss"].includes(data.outcome) ? "var(--rust)" : "var(--teal)";
  $("cutoff").textContent = "Cutoff " + data.threshold.toFixed(3);
  $("cut").style.left = data.threshold * 100 + "%";
  $("speed").textContent = data.processing_s.toFixed(1) + " s processing · 4 scores/s";
  $("save").disabled = false;
  $("event-key").hidden = data.event == null;
  $("jumps").replaceChildren();
  const firstValid = data.lead_s != null ? data.event - data.lead_s : null;
  for (const t of [...data.alerts, ...(data.event == null ? [] : [data.event])]) {
    const b = document.createElement("button");
    const valid = data.event != null && t >= data.event - 3.5 && t < data.event;
    b.className = t === data.event ? "event" : valid ? "valid" : "";
    b.textContent = (t === data.event ? "Event " : valid ? "Early alert " : "Alert ") + time(t);
    b.onclick = () => {
      film.pause();
      seek(t);
    };
    $("jumps").append(b);
  }
  if (!data.alerts.length)
    $("jumps").prepend(Object.assign(document.createElement("p"), { textContent: "No sustained alerts." }));
  const description = {
    caught: "First qualifying warning " + (data.lead_s ?? 0).toFixed(2) + " s before the event.",
    miss: "No new alert in the final 3.5 s before the event.",
    false_alarm: "Normal footage. Every alert here is a false alarm.",
    clear: "Normal footage with no sustained alerts.",
    unlabeled: "No ground truth for this upload. Alerts are model outputs only.",
  };
  $("interpretation").textContent =
    description[data.outcome] +
    (data.fold != null ? " Held out of fold " + data.fold + " model training." : "");
  const start = firstValid ?? data.event ?? data.alerts[0] ?? data.duration / 2;
  if (!keepTime) film.onloadedmetadata = () => seek(Math.max(1.5, start - 2));
  sync();
}
function draw() {
  const w = trace.clientWidth,
    h = trace.clientHeight,
    dpr = devicePixelRatio || 1;
  if (!w || !h) return;
  if (trace.width !== Math.round(w * dpr) || trace.height !== Math.round(h * dpr)) {
    trace.width = Math.round(w * dpr);
    trace.height = Math.round(h * dpr);
  }
  const c = trace.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  if (!record) return;
  const { duration, points, alerts, event, threshold } = record;
  const x = (t) => 34 + ((w - 52) * t) / duration,
    y = (s) => 12 + (1 - s) * (h - 38);
  const line = (a, b, u, v, color, dash = []) => {
    c.setLineDash(dash);
    c.beginPath();
    c.moveTo(a, b);
    c.lineTo(u, v);
    c.strokeStyle = color;
    c.stroke();
    c.setLineDash([]);
  };
  c.font = "12px -apple-system,sans-serif";
  c.fillStyle = "#526782";
  c.lineWidth = 1;
  c.textAlign = "left";
  for (const n of [0, 0.5, 1]) {
    c.fillText(n.toFixed(1), 3, y(n) + 4);
    line(x(0), y(n), x(duration), y(n), "#d7e2ed");
  }
  c.textAlign = "center";
  const count = w > 650 ? 8 : 4;
  for (let i = 0; i <= count; i++) {
    const t = (duration * i) / count;
    c.fillText(t.toFixed(duration < count ? 1 : 0) + "s", Math.min(w - 21, x(t)), h - 5);
  }
  if (event != null) {
    c.fillStyle = "#f1f4f8";
    c.fillRect(x(event), y(1), x(duration) - x(event), y(0) - y(1));
    line(x(event), y(0), x(event), y(1), "#142740", [4, 3]);
  }
  line(x(0), y(threshold), x(event ?? duration), y(threshold), "#ad4726", [5, 4]);
  c.beginPath();
  for (const p of points) c.lineTo(x(p.timestamp_s), y(p.score));
  c.strokeStyle = "#185eb7";
  c.lineWidth = 2;
  c.stroke();
  c.lineTo(x(points.at(-1).timestamp_s), y(0));
  c.lineTo(x(points[0].timestamp_s), y(0));
  c.fillStyle = "#185eb715";
  c.fill();
  for (const t of alerts) {
    const p = points.find((p) => p.timestamp_s === t);
    c.beginPath();
    c.arc(x(t), y(p.score), 4, 0, 2 * Math.PI);
    c.fillStyle = "#ad4726";
    c.fill();
  }
  line(x(film.currentTime), y(1), x(film.currentTime), y(0), "#08755f");
  if (hover != null) {
    const p = points.findLast((p) => p.timestamp_s <= hover);
    const z = Math.max(82, Math.min(w - 72, x(hover)));
    line(x(hover), y(1), x(hover), y(0), "#526782", [2, 3]);
    c.fillStyle = "#142740";
    c.fillRect(z - 70, 0, 140, 22);
    c.fillStyle = "white";
    c.fillText(time(hover) + " · " + (!p || hover >= (event ?? Infinity) ? "—" : p.score.toFixed(3)), z, 15);
  }
}
new ResizeObserver(draw).observe(trace);
const locate = (e) => Math.min(1, Math.max(0, (e.offsetX - 34) / (trace.clientWidth - 52))) * record.duration;
trace.onpointermove = (e) => {
  if (record) {
    hover = locate(e);
    draw();
  }
};
trace.onpointerleave = () => {
  hover = null;
  draw();
};
trace.onclick = (e) => {
  if (record) seek(locate(e));
};
trace.onkeydown = (e) => {
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    seek(film.currentTime + (e.key === "ArrowLeft" ? -0.25 : 0.25));
  }
};
async function example() {
  const id = $("source").value;
  if (!id) return;
  const seq = ++version;
  try {
    const data = await request("/api/sample/" + id);
    if (seq !== version) return;
    notice();
    uploadResult = null;
    show({ ...data, ...rows.find((row) => row.id === id) }, "/video/" + id + ".mp4", "Clip #" + id);
  } catch (e) {
    notice(e.message, true);
  }
}
function filter(id = null, load = true) {
  const choices = rows.filter((r) => r.outcome === $("category").value);
  $("source").replaceChildren(...choices.map((r) => new Option("#" + r.id, r.id)));
  if (id) $("source").value = id;
  if (load) example();
}
$("category").onchange = () => filter();
$("source").onchange = example;
$("next-clip").onclick = () => {
  const pick = $("source");
  pick.selectedIndex = (pick.selectedIndex + 1) % pick.length;
  example();
};
$("choose").onclick = () => $("upload").click();
function controls(busy) {
  $("engine").disabled = $("choose").disabled = $("policy").disabled = busy;
  for (const id of ["category", "source", "next-clip"]) $(id).disabled = busy || !rows.length;
}
$("upload").onchange = async () => {
  const file = $("upload").files[0];
  $("upload").value = "";
  if (!file) return;
  if (file.size > 512 * 1024 * 1024) return notice("Choose a file up to 512 MB.", true);
  version++;
  controls(true);
  film.pause();
  try {
    notice("Opening video on this Mac…", false, 0);
    const { job } = await request("/api/analyze", {
      method: "POST",
      body: file,
      headers: { "Content-Type": "application/octet-stream", "X-Dashcam-Model": $("engine").value },
    });
    while (true) {
      const result = await request("/api/jobs/" + job);
      if (result.status === "complete") {
        if (local) URL.revokeObjectURL(local);
        local = URL.createObjectURL(file);
        notice();
        uploadResult = result;
        show(withPolicy(result), local, file.name);
        break;
      }
      const ratio = (result.done || 0) / (result.total || 1);
      notice(
        result.status === "loading"
          ? "Loading the local model…"
          : "Analyzing video · " + Math.round(100 * ratio) + "%",
        false,
        ratio,
      );
      await new Promise((resolve) => setTimeout(resolve, 450));
    }
  } catch (e) {
    notice(e.message, true);
  } finally {
    controls(false);
  }
};
$("save").onclick = () => {
  const a = document.createElement("a");
  a.download = "dashcam-" + (record.id || "upload") + ".json";
  a.href = URL.createObjectURL(new Blob([JSON.stringify(record, null, 2)], { type: "application/json" }));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function withPolicy(data) {
  const { strict, ...base } = data;
  return $("policy").value === "strict" && strict ? { ...base, ...strict } : base;
}
function refreshPolicy(keep = false) {
  const info = $("policy").value === "strict" && report.strict ? report.strict : report;
  rows = info.rows;
  if (!rows.length) {
    $("blank").hidden = !!uploadResult;
    if (uploadResult) show(withPolicy(uploadResult), local, $("file").textContent, true);
    return;
  }
  const s = info.summary;
  for (const option of $("category").options) option.disabled = !rows.some((r) => r.outcome === option.value);
  const row = keep && record?.id ? rows.find((r) => r.id === record.id) : null;
  // Open a representative warning rather than picking the largest lead time.
  const caught = rows.filter((r) => r.outcome === "caught").sort((a, b) => a.lead_s - b.lead_s);
  const initial = row || caught[Math.floor(caught.length / 2)] || rows[0];
  $("category").value = initial.outcome;
  $("audit").textContent =
    "DINOv2 replay study · " +
    s.caught +
    " / " +
    s.events +
    " events caught in the last 3.5 s · " +
    s.flagged_normal +
    " / " +
    s.normal +
    " normal videos flagged · Curated sample";
  filter(initial.id, !keep || !record);
  if (keep && record) {
    if (uploadResult) show(withPolicy(uploadResult), local, $("file").textContent, true);
    else if (row) show({ ...record, ...row }, film.src, $("file").textContent, true);
  }
}
$("policy").onchange = () => {
  version++;
  refreshPolicy(true);
};
async function init() {
  controls(true);
  try {
    report = await request("/api/samples");
    $("engine").options[1].disabled = !report.has_fusion;
    $("rule").hidden = !report.strict;
    refreshPolicy();
  } catch (e) {
    notice(e.message, true);
  } finally {
    controls(false);
  }
}
init();
