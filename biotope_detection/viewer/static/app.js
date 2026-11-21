// Biotope model viewer: Leaflet map in canvas pixels (0.4 m), drawn from 256 px tiles of viewer.py.
"use strict";

const $ = (id) => document.getElementById(id);
const saved = JSON.parse(localStorage.getItem("viewer") || "{}");
const state = {
  areas: saved.areas || (saved.area ? [saved.area] : ["heddesbach"]), model: saved.model ?? null,  // "" = no model
  layer: saved.layer || "rgb", cmap: saved.cmap || "gray", opacity: saved.opacity ?? 0.45, bias: saved.bias ?? 0,
  showPred: saved.showPred ?? true, showTruth: saved.showTruth ?? false, showErrors: saved.showErrors ?? false,
  biotopesOnly: saved.biotopesOnly ?? false, colors: saved.colors || {}, hidden: saved.hidden || [],
  showHand: saved.showHand ?? true, showTrees: saved.showTrees ?? false, showParcels: saved.showParcels ?? false, newLabel: saved.newLabel ?? 5,
  pick: saved.pick || "prediction", tta: saved.tta ?? false, post: saved.post || null,  // post: clean-up settings
};
let labelMode = false, handLayer = null, labels = { features: [], locks: {}, version: 0 }, selected = null, draft = null;
let drawn = null, areaPanel = null;  // finished drawn polygon waiting for its label: { layer, idx }
const areaVer = {};  // area -> { layers: Set of loaded layers, stamp }: tile URLs change only where an area changed
let config, view, map, marker, frames, lastClick = null, viewNo = 0;
const layers = {};  // kind -> L.tileLayer
let busyCount = 0;

function save() { localStorage.setItem("viewer", JSON.stringify(state)); }
function busy(on, text) {
  busyCount += on ? 1 : -1;
  if (text) $("busy").textContent = text;
  $("busy").hidden = busyCount <= 0;
  if (busyCount <= 0) $("busy").textContent = "working…";
}
function showError(msg) { const e = $("error"); e.textContent = msg; e.hidden = !msg; if (msg) setTimeout(() => e.hidden = true, 10000); }

async function call(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

function labelById(id) { return config.labels[id]; }
function colorOf(id) { return state.colors[id] || labelById(id).color; }
function hiddenLabels() {
  const h = new Set(state.hidden);
  if (state.biotopesOnly) config.labels.filter((l) => !l.biotope).forEach((l) => h.add(l.id));
  return [...h];
}
// model id as the server knows it: "<run>+tta" for the test-time augmented prediction
function modelId() { return state.model ? state.model + (state.tta ? "+tta" : "") : ""; }
function postDefaults() {
  const d = config.post_defaults;
  return { on: true, smooth: { on: true, m: d.smooth_m }, min: { on: true, m2: { ...d.min_m2 } },
           simplify: { on: true, labels: [...d.simplify], tol: d.tolerance_m } };
}
// clean-up settings sent to the server (JSON, see postprocess.py); "" = raw prediction
function postParam() {
  const p = state.post;
  if (!p || !p.on) return "";
  const o = {};
  if (p.smooth.on) o.smooth_m = p.smooth.m;
  if (p.min.on) o.min_m2 = p.min.m2;
  if (p.simplify.on && p.simplify.labels.length) { o.simplify = p.simplify.labels; o.tolerance_m = p.simplify.tol; }
  return Object.keys(o).length ? JSON.stringify(o) : "";
}
function q(v) { return encodeURIComponent(v); }
function swatch(id) { return `<span class="swatch" style="background:${colorOf(id)}"></span>`; }
function pct(v) { return v == null ? "–" : (100 * v).toFixed(1) + " %"; }
function num(v) { return v == null ? "–" : v.toFixed(3); }

// ------------------------------------------------------------------ setup

async function init() {
  config = await call("/api/config");
  if (state.model === null || (state.model && !config.models.find((m) => m.id === state.model)))
    state.model = config.default_model || config.models[0]?.id || "";
  if (!state.post) state.post = postDefaults();
  const known = new Set(config.areas.map((a) => a.id));
  state.areas = state.areas.filter((a) => known.has(a));
  if (!state.areas.length) state.areas = ["heddesbach"];
  fillAreas("");
  $("model").add(new Option("no model (no predictions)", ""));
  for (const m of config.models) $("model").add(new Option(`${m.id} (${m.encoder}, ${m.channels.length} ch, mIoU ${m.best_miou})`, m.id));
  $("model").value = state.model;
  $("opacity").value = state.opacity; $("opacity-val").textContent = state.opacity;
  $("bias").value = state.bias; showBias();
  $("show-pred").checked = state.showPred; $("show-truth").checked = state.showTruth;
  $("show-errors").checked = state.showErrors; $("biotopes-only").checked = state.biotopesOnly;
  $("cmap").value = state.cmap;
  $("show-hand").checked = state.showHand; $("show-trees").checked = state.showTrees; $("show-parcels").checked = state.showParcels;
  if (!config.trees) $("trees-row").style.display = "none";
  for (const l of config.labels) $("new-label").add(new Option(`${l.id} ${l.id === 0 ? "background / ignore" : l.name}`, l.id));
  $("new-label").value = state.newLabel;
  document.querySelector(`input[name=pick][value=${state.pick}]`).checked = true;
  labels = await call("/api/labels");

  map = L.map("map", { crs: L.CRS.Simple, minZoom: -7, maxZoom: 3, zoomSnap: 0.25, attributionControl: false });
  map.getContainer().classList.add("pixelated");
  map.on("click", onClick);
  map.pm.setGlobalOptions({ snappable: false, allowSelfIntersection: false });
  map.on("pm:create", onDrawn);
  handLayer = L.featureGroup().addTo(map);
  bindControls();
  buildLegend();
  buildPost();
  updateModelUI();
  await loadView();
}

const TITLES = { reference: "reference", examples: "example areas", val: "validation tiles (not trained on)",
                 test: "test tiles (not trained on)", train: "training tiles (seen in training)" };

function shownAreas(filter) {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  return config.areas.filter((a) => words.every((w) => `${a.group} ${a.name} ${a.id}`.toLowerCase().includes(w)));
}

function fillAreas(filter) {
  const box = $("area-list");
  box.innerHTML = "";
  const all = shownAreas(filter);
  for (const g of ["reference", "examples", "val", "test", "train"]) {
    const items = all.filter((a) => a.group === g);
    if (!items.length) continue;
    const head = document.createElement("div");
    head.className = "group"; head.textContent = `${TITLES[g]} (${items.length})`;
    box.appendChild(head);
    for (const a of items.slice(0, 400)) {
      const lab = document.createElement("label");
      const lk = labels.locks[a.tile] ? ' <span class="locked-tag" title="fully labelled">✓ labelled</span>' : "";
      lab.innerHTML = `<input type="checkbox" value="${a.id}" ${state.areas.includes(a.id) ? "checked" : ""}> ` +
        `<span class="area-label">${a.name}${lk}</span><button class="gear" title="area settings">⚙</button>`;
      lab.querySelector("input").addEventListener("change", (e) => toggleArea(a.id, e.target.checked));
      lab.querySelector(".gear").addEventListener("click", (e) => { e.preventDefault(); openArea(a.id); });
      box.appendChild(lab);
    }
  }
  $("area-count").textContent = `${state.areas.length} selected`;
}

let viewTimer;
function setAreas(ids) {
  state.areas = ids; save(); fillAreas($("area-filter").value);
  clearTimeout(viewTimer); viewTimer = setTimeout(loadView, 300);
}

function toggleArea(id, on) {
  state.areas = on ? [...new Set([...state.areas, id])] : state.areas.filter((a) => a !== id);
  if (state.areas.length > config.max_areas) {
    showError(`at most ${config.max_areas} areas at once`);
    state.areas = state.areas.slice(0, config.max_areas);
    fillAreas($("area-filter").value);
  }
  $("area-count").textContent = `${state.areas.length} selected`;
  save();
  clearTimeout(viewTimer); viewTimer = setTimeout(loadView, 600);
}

function bindControls() {
  $("area-filter").addEventListener("input", (e) => fillAreas(e.target.value));
  $("select-shown").addEventListener("click", () => {
    const ids = shownAreas($("area-filter").value).map((a) => a.id);
    const all = [...new Set([...state.areas, ...ids])];
    if (all.length > config.max_areas) showError(`at most ${config.max_areas} areas at once: ${all.length - config.max_areas} not selected`);
    setAreas(all.slice(0, config.max_areas));
  });
  $("clear-areas").addEventListener("click", () => {
    const f = $("area-filter").value.trim();
    const drop = new Set(f ? shownAreas(f).map((a) => a.id) : state.areas);
    setAreas(state.areas.filter((a) => !drop.has(a)));
  });
  $("model").addEventListener("change", (e) => {
    state.model = e.target.value; save(); showModelInfo(); updateModelUI();
    for (const v of Object.values(areaVer)) v.stamp = null;
    updateMasks(); startPredictions();
  });
  $("cmap").addEventListener("change", (e) => { state.cmap = e.target.value; save(); updateBase(); });
  $("opacity").addEventListener("input", (e) => {
    state.opacity = +e.target.value; $("opacity-val").textContent = state.opacity; save();
    ["truth", "prediction", "errors"].forEach((k) => layers[k]?.setOpacity(state.opacity));
  });
  let biasTimer;
  $("bias").addEventListener("input", (e) => {
    state.bias = +e.target.value; showBias(); save();
    clearTimeout(biasTimer); biasTimer = setTimeout(updateMasks, 250);
  });
  for (const [id, key] of [["show-pred", "showPred"], ["show-truth", "showTruth"], ["show-errors", "showErrors"],
                           ["biotopes-only", "biotopesOnly"]]) {
    $(id).addEventListener("change", (e) => { state[key] = e.target.checked; save(); updateMasks(); });
  }
  for (const [id, key] of [["show-hand", "showHand"], ["show-trees", "showTrees"], ["show-parcels", "showParcels"]]) {
    $(id).addEventListener("change", (e) => { state[key] = e.target.checked; save(); updateMasks(); drawHand(); });
  }
  $("tta").addEventListener("change", (e) => {
    state.tta = e.target.checked; save();
    for (const v of Object.values(areaVer)) v.stamp = null;
    updateMasks(); startPredictions();
  });
  $("post-toggle").addEventListener("click", () => setPost(!state.post.on));
  $("pp-reset").addEventListener("click", () => { state.post = postDefaults(); save(); buildPost(); postChanged(); });
  for (const [id, key] of [["pp-smooth", "smooth"], ["pp-min", "min"], ["pp-simplify", "simplify"]]) {
    $(id).addEventListener("change", (e) => { state.post[key].on = e.target.checked; save(); postChanged(); });
  }
  $("pp-smooth-m").addEventListener("input", (e) => {
    state.post.smooth.m = +e.target.value; $("pp-smooth-val").textContent = state.post.smooth.m.toFixed(1); save(); postChanged(400);
  });
  $("pp-tol").addEventListener("input", (e) => {
    state.post.simplify.tol = +e.target.value; $("pp-tol-val").textContent = state.post.simplify.tol.toFixed(1); save(); postChanged(400);
  });
  $("label-mode").addEventListener("click", () => setLabelMode(!labelMode));
  $("new-label").addEventListener("change", (e) => { state.newLabel = +e.target.value; save(); });
  document.querySelectorAll("input[name=pick]").forEach((r) => r.addEventListener("change", (e) => { if (state.model) { state.pick = e.target.value; save(); } }));
  $("draw").addEventListener("click", startDraw);
  document.addEventListener("keydown", onKey, true);
  $("labels-all").addEventListener("click", () => { state.hidden = []; save(); buildLegend(); updateMasks(); });
  $("labels-none").addEventListener("click", () => {
    state.hidden = config.labels.filter((l) => l.id > 0).map((l) => l.id); save(); buildLegend(); updateMasks();
  });
  $("reset-colors").addEventListener("click", () => { state.colors = {}; save(); buildLegend(); updateMasks(); });
  $("info-close").addEventListener("click", () => { $("info").hidden = true; areaPanel = null; if (marker) marker.remove(); });
}

function showBias() {
  $("bias-val").textContent = state.bias.toFixed(1);
  $("bias-factor").textContent = Math.exp(state.bias).toFixed(2);
}

function updateModelUI() {
  // without a model: no prediction layers, no bias, regions only from the real mask
  const none = !state.model;
  for (const id of ["show-pred", "show-errors", "bias", "pick-prediction", "tta"]) $(id).disabled = none;
  document.querySelectorAll(".needs-model").forEach((el) => el.classList.toggle("disabled", none));
  if (none) $("pick-truth").checked = true;
  else document.querySelector(`input[name=pick][value=${state.pick}]`).checked = true;
}
function pickSource() { return state.model ? state.pick : "truth"; }

function showModelInfo() {
  const m = config.models.find((x) => x.id === state.model);
  if (!m) { $("model-info").textContent = state.model === "" ? "no predictions; all other tools work" : ""; return; }
  $("model-info").innerHTML = `channels: ${m.channels.join(", ")} · epoch ${m.epoch}` +
    (m.partial_weight < 1 ? ` · partial-label loss ${m.partial_weight}` : "") +
    (m.init ? `<br>fine-tuned from ${m.init.split("/")[1] || m.init}` : "");
}

// ------------------------------------------------------------------ view and layers

async function loadView() {
  if (!state.areas.length) return;
  const no = ++viewNo;
  let v;
  try { v = await call("/api/view", { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify({ areas: state.areas }) }); }
  catch (e) { showError(e.message); return; }
  if (no !== viewNo) return;
  view = v;
  Object.values(layers).forEach((l) => l.remove());
  for (const k in layers) delete layers[k];
  if (marker) marker.remove();
  $("info").hidden = true;
  showModelInfo();
  const bounds = [[-view.height, 0], [0, view.width]];
  map.setMaxBounds(L.latLngBounds(bounds).pad(0.3));
  map.fitBounds(bounds);
  drawFrames();
  // background layers available in at least one area
  const avail = [...new Set(view.placements.flatMap((p) => p.layers))];
  if (!avail.includes(state.layer)) state.layer = "rgb";
  const box = $("layers");
  box.innerHTML = "";
  for (const l of ["rgb", "nir", "dem", "hand", "twi", "veg"].filter((x) => avail.includes(x))) {
    const lab = document.createElement("label");
    const partly = view.placements.some((p) => !p.layers.includes(l));
    lab.innerHTML = `<input type="radio" name="layer" value="${l}" ${l === state.layer ? "checked" : ""}> ${l}${partly ? "*" : ""}`;
    lab.title = partly ? "not available in every selected area" : "";
    lab.querySelector("input").addEventListener("change", () => { state.layer = l; save(); updateBase(); loadLayer(l); });
    box.appendChild(lab);
  }
  for (const p of view.placements) areaVer[p.area] = { layers: new Set(), stamp: areaVer[p.area]?.stamp ?? null };
  drawHand();
  showTiles();
  updateBase(); updateMasks();
  await loadAreas(no);
}

async function loadAreas(no) {
  // 1. the shown background layer of every area (~1 s per area), 2. the model in the background,
  // 3. the other layers (for switching the background and the channel values at a click)
  const ps = view.placements, errors = [];
  const load = async (p, layers) => {
    const r = await call(`/api/load/${p.area}?layers=${layers}`, { method: "POST" });
    r.layers.forEach((l) => areaVer[p.area].layers.add(l));
  };
  for (const [i, p] of ps.entries()) {
    if (no !== viewNo) return;
    busy(true, ps.length > 1 ? `loading images: area ${i + 1} of ${ps.length}` : "loading images…");
    try { await load(p, state.layer); } catch (e) { errors.push(e.message); }
    finally { busy(false); }
    if (no !== viewNo) return;
    refreshTiles();
  }
  if (errors.length) showError([...new Set(errors)].join(" · "));
  startPredictions();
  loadStats();
  for (const p of ps) {
    if (no !== viewNo) return;
    try { await load(p, ""); } catch (_) { /* reported above */ }
  }
}

async function loadLayer(layer) {
  // a background layer not loaded yet: load it area by area, the map fills in meanwhile
  const no = viewNo;
  for (const p of view.placements.filter((q) => q.layers.includes(layer) && !areaVer[q.area]?.layers.has(layer))) {
    if (no !== viewNo || layer !== state.layer) return;
    busy(true, `loading ${layer}…`);
    try {
      const r = await call(`/api/load/${p.area}?layers=${layer}`, { method: "POST" });
      r.layers.forEach((l) => areaVer[p.area].layers.add(l));
    } catch (e) { showError(e.message); } finally { busy(false); }
    refreshTiles(["base"]);
  }
}

// ------------------------------------------------------------------ background predictions

let pollTimer = null, pollNo = 0;
const reportedErrors = new Set();

async function startPredictions(areas, force = false) {
  clearTimeout(pollTimer);
  if (!view || !state.model) { $("pred-status").hidden = true; return; }
  const ids = areas || view.placements.map((p) => p.area);
  try {
    const s = await call("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ areas: ids, model: modelId(), force, replace: !force }) });
    if (force) ids.forEach((a) => reportedErrors.delete(`${a}|${modelId()}`));
    applyStatus(s, modelId());
  } catch (e) { showError(e.message); }
  pollPredictions();
}

function pollPredictions(delay = 1500) {
  clearTimeout(pollTimer);
  const no = ++pollNo;
  pollTimer = setTimeout(async () => {
    if (!view || !state.model) return;
    const model = modelId();
    let s;
    try { s = await call(`/api/predict/status?model=${encodeURIComponent(model)}&areas=${view.placements.map((p) => p.area).join(",")}`); }
    catch (e) { pollPredictions(5000); return; }
    if (no !== pollNo || model !== modelId()) return;
    const busyHere = applyStatus(s, model);
    if (busyHere) pollPredictions();
  }, delay);
}

function applyStatus(s, model) {
  // new results: swap only the tiles of those areas; returns whether this view still waits for results
  if (model !== modelId() || !view) return false;
  let changed = false, done = 0, waiting = 0, running = null;
  const n = view.placements.length;
  for (const p of view.placements) {
    const st = s.areas[p.area];
    if (!st) continue;
    const v = areaVer[p.area] || (areaVer[p.area] = { layers: new Set(), stamp: null });
    if (v.stamp !== st.stamp) { v.stamp = st.stamp; changed = true; }
    if (st.state === "done") done++;
    if (st.state === "queued") waiting++;
    if (st.state === "running") { waiting++; running = p.name; }
    if (st.state === "error" && !reportedErrors.has(`${p.area}|${model}`)) {
      reportedErrors.add(`${p.area}|${model}`);
      showError(`${p.name}: ${st.error}`);
    }
  }
  if (changed) {
    refreshTiles(["prediction", "errors"]);
    loadStats();
    if (lastClick && !$("info").hidden && !areaPanel) showPixel(lastClick.x, lastClick.y);
  }
  const box = $("pred-status");
  box.hidden = !waiting;
  if (waiting) box.textContent = `model predicting in the background: ${done} of ${n} areas done` +
    (running ? ` · now ${running}` : "") + (s.queue > waiting ? ` (${s.queue} jobs in total)` : "");
  if (areaPanel && s.areas[areaPanel]) showAreaPrediction(s.areas[areaPanel]);
  return waiting > 0;
}

// ------------------------------------------------------------------ tile layers

function placementsIn(coords) {
  const f = 2 ** -coords.z, x0 = coords.x * 256 * f, y0 = coords.y * 256 * f, x1 = x0 + 256 * f, y1 = y0 + 256 * f;
  return view.placements.filter((p) => p.x < x1 && p.x + p.w > x0 && p.y < y1 && p.y + p.h > y0);
}

function tileParams(kind) {
  if (kind === "base") return { layer: state.layer, cmap: state.cmap };
  if (kind === "trees" || kind === "parcels") return {};
  const p = { model: modelId(), bias: state.bias, colors: JSON.stringify(state.colors), hidden: hiddenLabels().join(",") };
  if (kind === "truth" || kind === "errors") p.lv = labels.version;
  if ((kind === "prediction" || kind === "errors") && postParam()) p.post = postParam();
  return p;
}

function tileUrl(kind, coords) {
  // r: what the server has for the areas in this tile, so a tile URL changes only when its own areas change
  const r = placementsIn(coords).map((p) => {
    const v = areaVer[p.area] || { layers: new Set() };
    if (kind === "base") return v.layers.has(state.layer) ? 1 : 0;
    const pred = kind === "prediction" || kind === "errors";
    return `${v.layers.size ? 1 : 0}${pred ? "." + (v.stamp ? Math.round(v.stamp) : 0) : ""}`;
  }).join("_");
  const q = new URLSearchParams({ ...tileParams(kind), r }).toString();
  return `/api/tile/${view.view}/${kind}/${coords.z}/${coords.x}/${coords.y}?${q}`;
}

const ViewTiles = L.TileLayer.extend({
  getTileUrl(coords) { return tileUrl(this.options.kind, coords); },
  // Leaflet handles only the first load of a tile; later loads are in-place swaps (refreshTiles), no fade
  _tileOnLoad(done, tile) { if (tile._seen) return; tile._seen = true; L.TileLayer.prototype._tileOnLoad.call(this, done, tile); },
  _tileOnError(done, tile, e) { if (tile._seen) return; tile._seen = true; L.TileLayer.prototype._tileOnError.call(this, done, tile, e); },
});

function tileLayer(kind, z) {
  if (layers[kind]) return;
  layers[kind] = new ViewTiles("", { kind, tileSize: 256, minZoom: -7, maxZoom: 3, minNativeZoom: -7, maxNativeZoom: 0,
                                     bounds: [[-view.height, 0], [0, view.width]], noWrap: true, zIndex: z,
                                     opacity: kind === "base" ? 1 : state.opacity, keepBuffer: 4 }).addTo(map);
}

function refreshTiles(kinds = Object.keys(layers)) {
  // swap changed tiles in place: the old image stays until the new one has loaded (no blank map)
  for (const kind of kinds) {
    const l = layers[kind];
    if (!l) continue;
    for (const t of Object.values(l._tiles)) {
      const url = new URL(tileUrl(kind, t.coords), location.href).href;
      if (t.el.src === url || t.el.dataset.next === url) continue;
      t.el.dataset.next = url;
      if (!t.el._seen) { t.el.src = url; continue; }  // still loading: just load the new URL instead
      const im = new Image();
      im.onload = () => { if (t.el.dataset.next === url) t.el.src = url; };
      im.src = url;
    }
  }
}

function dropLayer(kind) { if (layers[kind]) { layers[kind].remove(); delete layers[kind]; } }

function updateBase() {
  if (!view) return;
  $("cmap-row").style.display = state.layer === "rgb" ? "none" : "";
  $("layer-info").textContent = config.layer_info[state.layer] || "";
  tileLayer("base", 1);
  refreshTiles(["base"]);
}

function updateMasks() {
  if (!view) return;
  const m = !!state.model;
  state.showTruth ? tileLayer("truth", 2) : dropLayer("truth");
  state.showPred && m ? tileLayer("prediction", 3) : dropLayer("prediction");
  state.showErrors && m ? tileLayer("errors", 4) : dropLayer("errors");
  state.showTrees ? tileLayer("trees", 5) : dropLayer("trees");
  state.showParcels ? tileLayer("parcels", 6) : dropLayer("parcels");
  refreshTiles(["truth", "prediction", "errors", "trees", "parcels"]);
  loadStats();
  if (lastClick && !$("info").hidden && !areaPanel) showPixel(lastClick.x, lastClick.y);
}

let statsNo = 0;
async function loadStats() {
  if (!view) return;
  const no = ++statsNo;
  if (!state.model) { $("stats").textContent = "no model selected"; document.querySelectorAll("#legend .iou").forEach((el) => el.textContent = ""); return; }
  let s;
  try { s = await call(`/api/view/${view.view}/stats?model=${q(modelId())}&bias=${state.bias}&post=${q(postParam())}`); }
  catch (e) { showError(e.message); return; }
  if (no !== statsNo) return;
  if (s.miou === undefined) { $("stats").textContent = s.missing?.length ? "waiting for the model…" : "–"; return; }
  $("stats").innerHTML =
    `mean IoU ${num(s.miou)} (biotopes ${num(s.miou_biotope)}, land use ${num(s.miou_landuse)})<br>` +
    `pixel accuracy ${pct(s.pixel_acc)}<br>biotope area: predicted ${pct(s.biotope_area_pred)}, real mask ${pct(s.biotope_area_truth)}` +
    (s.missing.length ? `<br>(${s.missing.length} area(s) not computed yet)` : "") +
    `<br><span class="hint">all selected areas together; unmapped biotopes count as wrong</span>`;
  document.querySelectorAll("#legend .iou").forEach((el) => {
    const v = s.per_label[el.dataset.id];
    el.textContent = v && v.iou != null ? v.iou.toFixed(2) : "";
    el.title = v ? `IoU in the selected areas; real ${v.pixels} px, predicted ${v.predicted} px` : "";
  });
}

function buildLegend() {
  const box = $("legend");
  box.innerHTML = "";
  for (const [title, bio] of [["land use", false], ["biotopes", true]]) {
    const g = document.createElement("div");
    g.className = "group"; g.textContent = title; box.appendChild(g);
    for (const l of config.labels.filter((x) => x.id > 0 && x.biotope === bio)) {
      const row = document.createElement("div");
      row.className = "row" + (bio ? " biotope" : "");
      row.innerHTML = `<input type="checkbox" ${state.hidden.includes(l.id) ? "" : "checked"}>` +
        `<input type="color" value="${colorOf(l.id)}"><span class="name">${l.id} ${l.name}</span>` +
        `<span class="iou" data-id="${l.id}"></span>`;
      const [cb, col] = row.querySelectorAll("input");
      cb.addEventListener("change", () => {
        state.hidden = cb.checked ? state.hidden.filter((h) => h !== l.id) : [...state.hidden, l.id];
        save(); updateMasks();
      });
      col.addEventListener("change", () => { state.colors[l.id] = col.value; save(); updateMasks(); });
      box.appendChild(row);
    }
  }
}

// ------------------------------------------------------------------ click information

function onClick(e) {
  if (!view) return;
  areaPanel = null;
  const x = Math.floor(e.latlng.lng), y = Math.floor(-e.latlng.lat);
  if (!view.placements.some((p) => p.x <= x && x < p.x + p.w && p.y <= y && y < p.y + p.h)) return;
  if (labelMode) { if (map.pm.globalDrawModeEnabled()) return; pickRegion(x, y); return; }
  lastClick = { x, y };
  if (marker) marker.remove();
  marker = L.circleMarker([-(y + 0.5), x + 0.5], { radius: 6, color: "#fff", weight: 2, fillOpacity: 0 }).addTo(map);
  showPixel(x, y);
}

async function showPixel(x, y) {
  let p;
  try { p = await call(`/api/view/${view.view}/pixel?x=${x}&y=${y}&model=${q(modelId())}&bias=${state.bias}&post=${q(postParam())}`); }
  catch (e) { showError(e.message); return; }
  const rows = (p.top3 || []).map((t, i) =>
    `<tr><td>${i + 1}</td><td>${swatch(t.id)}${t.id} ${t.name}</td><td>${pct(t.prob)}</td>` +
    `<td class="hint">${state.bias ? pct(t.prob_no_bias) : ""}</td></tr>`).join("");
  const vals = Object.entries(p.values).map(([k, v]) =>
    `<tr><td>${k}</td><td>${k === "rgb" ? v.join(", ") : `${v[0]} ${v[1]}`}</td></tr>`).join("");
  const shownId = p.shown ? p.shown.id : p.top3?.[0].id;
  const correct = p.top3 && p.truth.id > 0 ? (shownId === p.truth.id ? " ✔" : " ✘") : "";
  const shown = p.shown ? `<div><b>Shown (cleaned up):</b> ${swatch(p.shown.id)}${p.shown.id} ${p.shown.name}</div>` : "";
  const total = p.biotope_total ? `<div class="hint">all biotopes together: ${pct(p.biotope_total.prob)}` +
    (state.bias ? ` (without bias ${pct(p.biotope_total.prob_no_bias)})` : "") + "</div>" : "";
  $("info-body").innerHTML =
    `<b>${p.area_name}</b>${p.locked ? ' <span class="locked-tag">✓ fully labelled</span>' : ""}<br>` +
    `<b>Real mask:</b> ${p.truth.id ? swatch(p.truth.id) : ""}${p.truth.id} ${p.truth.name}${correct}` +
    (p.hand ? `<br><span class="hint">hand label (original: ${p.original.id} ${p.original.name})</span>` : "") +
    shown + (p.top3 ? `<table><tr><th>#</th><th>predicted label</th><th>probability</th><th>${state.bias ? "without bias" : ""}</th></tr>${rows}</table>${total}`
            : `<div class="hint">${state.model ? "model not computed for this area yet" : "no model selected"}</div>`) +
    `<table>` +
    `<tr><td>area pixel (0.4 m)</td><td>x ${p.x}, y ${p.y}</td></tr>` +
    `<tr><td>sample</td><td>${p.sample}<br>pixel (0.2 m) x ${p.sample_x}, y ${p.sample_y}</td></tr>` +
    `<tr><td>UTM 32N (EPSG:25832)</td><td>E ${p.utm_e}, N ${p.utm_n}</td></tr>` +
    `<tr><td>WGS84</td><td>${p.lat}, ${p.lon} <a href="https://www.google.com/maps/search/?api=1&query=${p.lat},${p.lon}" target="_blank">map</a></td></tr>` +
    `</table><div id="species-box"></div>` +
    `<table><tr><th>channel</th><th>value</th></tr>${vals}</table>` +
    `<div class="panel-row"><button id="px-area">area settings…</button></div>`;
  $("px-area").addEventListener("click", () => openArea(p.area));
  $("info").hidden = false;
  showSpecies(x, y, p.top3 ? speciesSource : "truth");
}

// ------------------------------------------------------------------ expected species at a click

let speciesSource = "auto", speciesRequest = 0;
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const STATUS_TEXT = { "pH mismatch": "soil pH does not fit", "not recorded in region": "no records in the region",
  "unrated": "no indicator values" };

async function showSpecies(x, y, source) {
  const box = $("species-box");
  if (!box) return;
  const req = ++speciesRequest;
  box.innerHTML = `<h3>Expected species</h3><div class="hint">loading… (first time: species tables, ~30 s)</div>`;
  let s;
  try {
    s = await call(`/api/view/${view.view}/species?x=${x}&y=${y}&model=${q(modelId())}&bias=${state.bias}` +
                   `&post=${q(postParam())}&source=${source}`);
  } catch (e) { if (req === speciesRequest) box.innerHTML = `<h3>Expected species</h3><div class="hint">${esc(e.message)}</div>`; return; }
  if (req !== speciesRequest || !$("species-box")) return;
  const toggle = state.model ? `<div class="radio-row hint">for: ` +
    ["auto", "truth"].map((v) => `<label><input type="radio" name="sp-src" value="${v}" ${source === v ? "checked" : ""}>` +
      `${v === "auto" ? "prediction" : "real mask"}</label>`).join(" ") + `</div>` : "";
  let html = `<h3>Expected species</h3>${toggle}`;
  if (s.error) { box.innerHTML = html + `<div class="hint">${esc(s.error)}</div>`; bindSpeciesToggle(x, y); return; }
  if (!s.types) { box.innerHTML = html + `<div class="hint">${esc(s.note || "no label here")}</div>`; bindSpeciesToggle(x, y); return; }
  html += `<div>from ${esc(s.source)}: ${swatch(s.label)}${s.label} ${esc(s.label_name)}</div>`;
  if (s.type) {
    const alt = s.types.slice(1).filter((t) => t.prob >= 0.05)
      .map((t) => `${t.code ? t.code + " " : ""}${esc(t.name)} ${pct(t.prob)}`).join("; ");
    html += `<div><b>Biotope type:</b> ${s.type.code ? s.type.code + " " : ""}${esc(s.type.name)}` +
      ` <span class="hint">${pct(s.type.prob)}</span></div>` + (alt ? `<div class="hint">alternatives: ${alt}</div>` : "");
  }
  const st = s.site;
  html += `<div class="hint">${esc(s.municipality || "outside Baden-Württemberg")}` +
    (st ? ` · pH ${esc(st.ph_open_land || "–")} (forest ${esc(st.ph_forest || "–")}) · ${esc(st.moisture)}` +
          ` · carbonate ${st.carbonate}<br>soil: ${esc(st.soil)}` : " · no soil data") + `</div>`;
  const ok = (s.flora || []).filter((f) => f.status === "fit" || f.status === "unrated");
  const no = (s.flora || []).filter((f) => !(f.status === "fit" || f.status === "unrated"));
  const plant = (f) => `<li><i>${esc(f.name)}</i>${f.de ? " – " + esc(f.de) : ""}` +
    (f.status !== "fit" ? ` <span class="hint">(${STATUS_TEXT[f.status] || f.status})</span>` : "") + `</li>`;
  html += `<details ${ok.length ? "open" : ""}><summary><b>Plants: ${ok.length}</b>` +
    (s.flora_level === "group" ? ` <span class="hint">(whole biotope group)</span>` : "") + `</summary>` +
    (ok.length ? `<ul class="species">${ok.map(plant).join("")}</ul>` : `<div class="hint">no characteristic plant list for this type</div>`) +
    (no.length ? `<details><summary class="hint">unlikely here: ${no.length}</summary><ul class="species">${no.map(plant).join("")}</ul></details>` : "") +
    `</details>`;
  const groups = {};
  (s.fauna || []).forEach((a) => (groups[a.group] = groups[a.group] || []).push(a));
  const animal = (a) => `<li>${esc(a.de)} <span class="hint"><i>${esc(a.name)}</i>` +
    `${a.status === "LA" ? " · state target species, highest priority" : ""}</span></li>`;
  html += `<details open><summary><b>Target animals: ${(s.fauna || []).length}</b></summary>` +
    (Object.keys(groups).length ? Object.entries(groups).sort((a, b) => b[1].length - a[1].length).map(([g, list]) =>
      `<details><summary>${esc(g)} (${list.length})</summary><ul class="species">${list.map(animal).join("")}</ul></details>`).join("")
      : `<div class="hint">none in the habitat types here</div>`) +
    (s.habitat_types?.length ? `<div class="hint">habitat structure types: ${s.habitat_types.map((t) => `<span title="${esc(t.name)}">${t.code}</span>`).join(", ")}</div>` : "") +
    `</details>`;
  box.innerHTML = html;
  bindSpeciesToggle(x, y);
}

function bindSpeciesToggle(x, y) {
  document.querySelectorAll('input[name="sp-src"]').forEach((r) => r.addEventListener("change", () => {
    speciesSource = r.value;
    showSpecies(x, y, speciesSource);
  }));
}

init().catch((e) => showError(e.message));

// ------------------------------------------------------------------ hand labelling

const M = () => config.pixel_m;
function groupOfCanvas(x, y) { return view.outlines.find((o) => o.x <= x && x <= o.x + o.w && o.y <= y && y <= o.y + o.h); }
function toLatLng(E, N, g) { return [-(g.y + (g.n0 - N) / M()), g.x + (E - g.e0) / M()]; }
function toUTM(ll, g) { return [g.e0 + (ll.lng - g.x) * M(), g.n0 - (-ll.lat - g.y) * M()]; }
function placementAt(x, y) { return view.placements.find((p) => p.x <= x && x < p.x + p.w && p.y <= y && y < p.y + p.h); }

function setLabelMode(on) {
  labelMode = on;
  document.body.classList.toggle("labelling", on);
  $("label-mode").textContent = `label mode: ${on ? "on" : "off"}`;
  $("label-mode").classList.toggle("on", on);
  if (!on) { map.pm.disableDraw(); clearSelection(); }
  if (marker) marker.remove();
  $("info").hidden = true;
  drawHand();
}

function ringsToLatLngs(coords, g) { return coords.map((ring) => ring.slice(0, -1).map(([E, N]) => toLatLng(E, N, g))); }
function latLngsToRings(latlngs, g) {
  const rings = (Array.isArray(latlngs[0]) ? latlngs : [latlngs]).map((ring) => {
    const r = ring.map((ll) => toUTM(ll, g));
    r.push(r[0]);
    return r;
  });
  return rings;
}

function handStyle(f, sel) {
  return { color: sel ? "#00e5ff" : "#ffffff", weight: sel ? 3 : 1.5, dashArray: sel ? null : "5 4",
           fillColor: colorOf(f.properties.label), fillOpacity: f.properties.label === 0 ? 0.15 : Math.min(0.85, state.opacity + 0.15),
           interactive: labelMode };
}

function drawHand() {
  if (!handLayer || !view) return;
  const keep = selected ? selected.feature.properties.id : null;
  if (selected) selected.pm.disable();
  handLayer.clearLayers();
  selected = null;
  if (!state.showHand && !labelMode) return;
  for (const f of labels.features) {
    const ring = f.geometry.coordinates[0];
    const es = ring.map((c) => c[0]), ns = ring.map((c) => c[1]);
    for (const g of view.outlines) {
      const e1 = g.e0 + g.w * M(), n1 = g.n0 - g.h * M();
      if (Math.max(...es) < g.e0 || Math.min(...es) > e1 || Math.max(...ns) < n1 || Math.min(...ns) > g.n0) continue;
      const poly = L.polygon(ringsToLatLngs(f.geometry.coordinates, g), handStyle(f, false));
      poly.feature = f; poly.group = g;
      if (labelMode) poly.on("click", (e) => {
        if (map.pm.globalDrawModeEnabled() || drawn) return;  // drawing on top of a polygon: the click is a corner
        L.DomEvent.stopPropagation(e); selectPolygon(poly);
      });
      handLayer.addLayer(poly);
      if (keep && f.properties.id === keep) selectPolygon(poly);
    }
  }
}

function lockedAt(x, y) { const p = placementAt(x, y); return p && labels.locks[p.tile] ? p.tile : null; }

function labelSelect(id, value) {
  return `<select id="${id}">` + config.labels.map((l) =>
    `<option value="${l.id}" ${l.id === value ? "selected" : ""}>${l.id} ${l.id === 0 ? "background / ignore" : l.name}</option>`).join("") + "</select>";
}

function panel(html) { areaPanel = null; $("info-body").innerHTML = html; $("info").hidden = false; }

function clearSelection() {
  if (selected) { selected.pm.disable(); selected.setStyle(handStyle(selected.feature, false)); selected = null; }
  if (draft) { draft.pm.disable(); draft.remove(); draft = null; }
  if (drawn) { drawn.layer.remove(); drawn = null; }
  if (labelMode) $("info").hidden = true;
}

function selectPolygon(poly) {
  clearSelection();
  selected = poly;
  const f = poly.feature, p = f.properties;
  poly.setStyle(handStyle(f, true));
  const ring = f.geometry.coordinates[0];
  const lockedTile = (() => { const ll = poly.getBounds().getCenter(); return lockedAt(Math.floor(ll.lng), Math.floor(-ll.lat)); })();
  if (!lockedTile) {
    poly.pm.enable({ draggable: true, allowSelfIntersection: false, snappable: false });
    poly.on("pm:edit pm:dragend", () => scheduleSave(poly));
  }
  panel(`<b>Hand polygon</b> ${swatch(p.label)}${p.label} ${labelById(p.label).name}<br>` +
        `<span class="hint">from ${p.source} · created ${p.created.replace("T", " ")} · changed ${p.modified.replace("T", " ")}</span>` +
        (lockedTile ? `<div class="locked-tag">tile ${lockedTile} is fully labelled (locked): unlock it to edit</div>` :
          `<div class="hint">drag the corners or the polygon; changes are saved automatically</div>` +
          `<div class="panel-row">${labelSelect("sel-label", p.label)}</div>` +
          `<div class="panel-row"><button id="sel-bg">make background</button><button id="sel-del">remove hand label</button>` +
          `<button id="sel-close">done</button></div>`));
  if (lockedTile) return;
  $("sel-label").addEventListener("change", (e) => saveFeature(poly, +e.target.value));
  $("sel-bg").addEventListener("click", () => saveFeature(poly, 0));
  $("sel-del").addEventListener("click", () => deleteFeature(f.properties.id));
  $("sel-close").addEventListener("click", clearSelection);
}

let saveTimer;
function scheduleSave(poly) { clearTimeout(saveTimer); saveTimer = setTimeout(() => saveFeature(poly, poly.feature.properties.label), 400); }

async function saveFeature(poly, label, source, select = true) {
  const body = { id: poly.feature ? poly.feature.properties.id : null, label, source: source || "drawn",
                 coordinates: latLngsToRings(poly.getLatLngs(), poly.group) };
  try {
    const f = await call("/api/labels/save", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    await reloadLabels(select ? f.properties.id : null);
  } catch (e) { showError(e.message); await reloadLabels(); }
}

async function deleteFeature(id) {
  try { await call("/api/labels/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id }) }); }
  catch (e) { showError(e.message); }
  clearSelection();
  await reloadLabels();
}

async function reloadLabels(selectId) {
  labels = await call("/api/labels");
  if (draft) { draft.pm.disable(); draft.remove(); draft = null; }
  if (selected) { selected.pm.disable(); selected = null; }
  drawHand();
  if (selectId) {
    const poly = handLayer.getLayers().find((l) => l.feature.properties.id === selectId);
    if (poly) selectPolygon(poly);
  }
  updateMasks();
}

async function pickRegion(x, y) {
  if (drawn) return;  // a drawn polygon waits for its label (Enter / D / Esc)
  if (selected || draft) { clearSelection(); return; }  // a click beside the selection only ends it
  const tile = lockedAt(x, y);
  if (tile) { showError(`tile ${tile} is fully labelled (locked): unlock it in the labelling section to add labels`); return; }
  let r;
  try {
    busy(true, "finding region…");
    r = await call(`/api/view/${view.view}/region?x=${x}&y=${y}&source=${pickSource()}&model=${q(modelId())}&bias=${state.bias}&post=${q(postParam())}`);
  } catch (e) { showError(e.message); return; } finally { busy(false); }
  const g = groupOfCanvas(x, y);
  draft = L.polygon(ringsToLatLngs(r.coordinates, g), { color: "#ffd84a", weight: 2.5, dashArray: "6 4", fillColor: colorOf(r.label), fillOpacity: 0.35 }).addTo(map);
  draft.group = g;
  draft.pm.enable({ draggable: true, allowSelfIntersection: false, snappable: false });
  panel(`<b>Region from the ${r.source === "truth" ? "real mask" : "prediction"}</b>: ${swatch(r.label)}${r.label} ${r.name}, ${(r.area_m2 / 1e4).toFixed(2)} ha` +
        `<div class="hint">adjust the corners if needed, choose the label and save; not saved yet</div>` +
        `<div class="panel-row">${labelSelect("draft-label", r.label)}</div>` +
        `<div class="panel-row"><button id="draft-save">save as hand label</button><button id="draft-bg">make background</button>` +
        `<button id="draft-discard">discard</button></div>`);
  $("draft-save").addEventListener("click", () => saveDraft(+$("draft-label").value, r.source));
  $("draft-bg").addEventListener("click", () => saveDraft(0, r.source));
  $("draft-discard").addEventListener("click", clearSelection);
}

async function saveDraft(label, source) {
  const d = draft;
  if (!d) return;
  await saveFeature(d, label, source);
}

// drawing with the keyboard: D starts drawing (again), click the corners, Enter or a click on the first
// corner closes the polygon, ↑ / ↓ choose its label, Enter saves; D saves and starts the next polygon

const DRAW_OPTS = { snappable: false, templineStyle: { color: "#00e5ff" }, hintlineStyle: { color: "#00e5ff", dashArray: "4 4" } };

function startDraw() {
  if (!labelMode) setLabelMode(true);
  map.pm.disableDraw();  // an unfinished polygon is dropped
  clearSelection();
  map.pm.enableDraw("Polygon", DRAW_OPTS);
  showDrawHint();
}

function showDrawHint() {
  panel(`<b>Drawing a polygon</b><div class="hint">click the corners · <kbd>Enter</kbd> or a click on the first corner closes it · ` +
        `<kbd>D</kbd> starts again · <kbd>Esc</kbd> cancels</div>`);
}

function onDrawn(e) {
  // the closed polygon waits for its label
  const layer = e.layer;
  map.pm.disableDraw();
  const ll = layer.getLatLngs()[0][0];
  layer.group = groupOfCanvas(ll.lng, -ll.lat) || view.outlines[0];
  layer.setStyle({ color: "#ffd84a", weight: 2.5, dashArray: "6 4", fillOpacity: 0.35 });
  const idx = Math.max(0, config.labels.findIndex((l) => l.id === state.newLabel));
  drawn = { layer, idx };
  showLabelPicker();
}

function showLabelPicker() {
  const rows = config.labels.map((l, i) =>
    `<div class="pick-row${i === drawn.idx ? " on" : ""}" data-i="${i}">${l.id ? swatch(l.id) : '<span class="swatch"></span>'}` +
    `${l.id} ${l.id === 0 ? "background / ignore" : l.name}${l.biotope ? " ·" : ""}</div>`).join("");
  panel(`<b>Label for the new polygon</b><div class="hint"><kbd>↑</kbd> <kbd>↓</kbd> choose · <kbd>Enter</kbd> save · ` +
        `<kbd>D</kbd> save and draw the next · <kbd>Esc</kbd> discard</div><div id="pick-list">${rows}</div>` +
        `<div class="panel-row"><button id="drawn-save">save (Enter)</button><button id="drawn-discard">discard (Esc)</button></div>`);
  $("pick-list").querySelectorAll(".pick-row").forEach((el) => el.addEventListener("click", () => moveLabel(+el.dataset.i - drawn.idx)));
  $("pick-list").querySelectorAll(".pick-row").forEach((el) => el.addEventListener("dblclick", () => finishDrawn(false)));
  $("drawn-save").addEventListener("click", () => finishDrawn(false));
  $("drawn-discard").addEventListener("click", clearSelection);
  $("pick-list").querySelector(".on")?.scrollIntoView({ block: "nearest" });
}

function moveLabel(step) {
  if (!drawn) return;
  drawn.idx = Math.min(config.labels.length - 1, Math.max(0, drawn.idx + step));
  $("pick-list").querySelectorAll(".pick-row").forEach((el) => el.classList.toggle("on", +el.dataset.i === drawn.idx));
  $("pick-list").querySelector(".on")?.scrollIntoView({ block: "nearest" });
  const l = config.labels[drawn.idx];
  drawn.layer.setStyle({ fillColor: l.id ? colorOf(l.id) : "#000" });
}

function finishDrawn(drawNext) {
  if (!drawn) return;
  const { layer, idx } = drawn;
  drawn = null;
  const label = config.labels[idx].id;
  state.newLabel = label; $("new-label").value = label; save();
  layer.remove();
  saveFeature(layer, label, "drawn", false);  // runs in the background
  if (drawNext) { map.pm.enableDraw("Polygon", DRAW_OPTS); showDrawHint(); } else $("info").hidden = true;
}

function onKey(e) {
  const typing = e.target.matches?.("input[type=search], input[type=text], textarea, select");
  if (e.key === "Escape") {
    if (map.pm.globalDrawModeEnabled()) { map.pm.disableDraw(); $("info").hidden = true; }
    clearSelection();
    return;
  }
  if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey && (e.key === "p" || e.key === "P") && !drawn &&
      !map.pm.globalDrawModeEnabled()) { e.preventDefault(); setPost(!state.post.on); return; }
  if (!labelMode || typing || e.ctrlKey || e.metaKey || e.altKey) return;
  const stop = () => { e.preventDefault(); e.stopPropagation(); };
  if (e.key === "d" || e.key === "D") {
    stop();
    if (drawn) finishDrawn(true); else startDraw();
  } else if (drawn && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
    stop(); moveLabel(e.key === "ArrowDown" ? 1 : -1);
  } else if (drawn && (e.key === "PageDown" || e.key === "PageUp")) {
    stop(); moveLabel(e.key === "PageDown" ? 10 : -10);
  } else if (drawn && e.key === "Enter") {
    stop(); finishDrawn(false);
  } else if (e.key === "Enter" && map.pm.globalDrawModeEnabled()) {
    stop();
    const d = map.pm.Draw.Polygon;
    if (d._layer && d._layer.getLatLngs().length >= 3) d._finishShape();
  }
}

// ------------------------------------------------------------------ settings of one area (2 km tile)

async function openArea(id) {
  let a;
  try { a = await call(`/api/area/${id}`); } catch (e) { showError(e.message); return; }
  if (marker) marker.remove();
  const inView = view && view.placements.find((p) => p.area === id);
  const model = config.models.find((m) => m.id === state.model);
  const missing = model && a.missing_channels[model.id];
  const cached = a.cached.map((c) =>
    `<tr><td>${c.model}${c.model === modelId() ? " ◀" : ""}</td><td>${c.date}</td><td>${c.mb} MB</td>` +
    `<td><button class="small cache-del" data-model="${c.model}">delete</button></td></tr>`).join("");
  panel(`<b>${a.name}</b><br><span class="hint">area ${a.area} · tile ${a.tile} · ${a.group} · samples ${a.samples.join(", ")}</span>` +
    `<div class="panel-row">${inView ? '<button id="ar-zoom">zoom to area</button>' : ""}` +
    `<button id="ar-only">show only this area</button>` +
    (state.areas.includes(id) ? '<button id="ar-remove">remove from view</button>' : '<button id="ar-add">add to view</button>') + `</div>` +
    `<h3>Prediction</h3>` +
    (!model ? `<div class="hint">no model selected</div>` :
      `<div id="ar-pred" class="hint">${model.id}</div>` +
      (missing ? `<div class="hint">this area has no ${missing.join(", ")} channel(s), which the model needs</div>` :
        `<div class="panel-row"><button id="ar-repredict">re-generate prediction with ${modelId()}</button></div>`)) +
    (inView && model ? `<div id="ar-stats" class="hint"></div>` : "") +
    `<h3>Cached predictions</h3>` +
    (cached ? `<table><tr><th>model</th><th>computed</th><th>size</th><th></th></tr>${cached}</table>` : `<div class="hint">none</div>`) +
    `<h3>Hand labels</h3><div class="hint">${a.hand_polygons} polygon(s) touching this area, ${a.hand_area_ha} ha</div>` +
    `<label class="check"><input type="checkbox" id="ar-lock" ${a.locked ? "checked" : ""}> fully labelled (locked against changes)` +
    `${a.locked ? ` <span class="locked-tag">✓ ${a.locked.date.slice(0, 10)}</span>` : ""}</label>`);
  areaPanel = id;
  $("ar-zoom")?.addEventListener("click", () => map.fitBounds([[-inView.y, inView.x], [-(inView.y + inView.h), inView.x + inView.w]]));
  $("ar-only").addEventListener("click", () => { areaPanel = null; $("info").hidden = true; setAreas([id]); });
  $("ar-remove")?.addEventListener("click", () => { areaPanel = null; $("info").hidden = true; setAreas(state.areas.filter((x) => x !== id)); });
  $("ar-add")?.addEventListener("click", () => {
    if (state.areas.length >= config.max_areas) { showError(`at most ${config.max_areas} areas at once`); return; }
    areaPanel = null; $("info").hidden = true; setAreas([...state.areas, id]);
  });
  $("ar-repredict")?.addEventListener("click", async () => {
    await startPredictions([id], true);
    openArea(id);
  });
  $("info-body").querySelectorAll(".cache-del").forEach((b) => b.addEventListener("click", async () => {
    try { await call("/api/cache/delete", { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify({ area: id, model: b.dataset.model }) }); }
    catch (e) { showError(e.message); }
    if (b.dataset.model === modelId() && areaVer[id]) { areaVer[id].stamp = null; refreshTiles(["prediction", "errors"]); loadStats(); }
    openArea(id);
  }));
  $("ar-lock").addEventListener("change", async (e) => { await setLock(a.tile, e.target.checked); openArea(id); });
  if (model) {
    try { const s = await call(`/api/predict/status?model=${q(modelId())}&areas=${id}`); showAreaPrediction(s.areas[id]); }
    catch (_) { /* status is optional here */ }
  }
  if (inView && model) {
    try {
      const s = await call(`/api/view/${view.view}/stats?model=${q(modelId())}&bias=${state.bias}&area=${id}&post=${q(postParam())}`);
      if ($("ar-stats") && s.miou !== undefined) $("ar-stats").innerHTML =
        `this area: mean IoU ${num(s.miou)} (biotopes ${num(s.miou_biotope)}, land use ${num(s.miou_landuse)}) · ` +
        `pixel accuracy ${pct(s.pixel_acc)} · biotope area predicted ${pct(s.biotope_area_pred)}, real ${pct(s.biotope_area_truth)}`;
    } catch (_) { /* no stats yet */ }
  }
}

function showAreaPrediction(st) {
  const el = $("ar-pred");
  if (!el || !st) return;
  const when = st.stamp ? new Date(st.stamp * 1000).toLocaleString() : null;
  el.textContent = `${modelId()}: ` + ({
    done: `computed ${when} (cached)`, running: "computing now…" + (when ? ` (showing the result of ${when} meanwhile)` : ""),
    queued: `waiting, position ${st.position} in the queue`, error: `failed: ${st.error}`, none: "not computed",
  }[st.state] || st.state);
}

async function setLock(tile, locked) {
  try {
    const r = await call("/api/locks", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify({ tile, locked }) });
    labels.locks = r.locks;
  } catch (e) { showError(e.message); }
  clearSelection();
  fillAreas($("area-filter").value);
  loadViewFrames();
}

function showTiles() {
  const tiles = [...new Map(view.placements.map((p) => [p.tile, p])).values()];
  $("tiles-box").innerHTML = `<div class="hint">tiles in view: mark as fully labelled (locks them)</div>` +
    tiles.map((p) => {
      return `<label><input type="checkbox" data-tile="${p.tile}" ${labels.locks[p.tile] ? "checked" : ""}> ${p.tile}` +
             `${labels.locks[p.tile] ? ` <span class="locked-tag">✓ ${labels.locks[p.tile].date.slice(0, 10)}</span>` : ""}</label>`;
    }).join("");
  $("tiles-box").querySelectorAll("input").forEach((cb) => cb.addEventListener("change", () => setLock(cb.dataset.tile, cb.checked)));
}

function drawFrames() {
  // frames around separate groups, green frames around fully labelled tiles, area names
  if (frames) frames.remove();
  frames = L.layerGroup().addTo(map);
  for (const o of view.outlines) {
    L.rectangle([[-o.y, o.x], [-(o.y + o.h), o.x + o.w]], { color: "#ffd84a", weight: 2, fill: false, interactive: false })
      .addTo(frames);
  }
  for (const p of view.placements) {
    if (labels.locks[p.tile]) {
      L.rectangle([[-p.y, p.x], [-(p.y + p.h), p.x + p.w]], { color: "#3ddc84", weight: 3, fill: false, interactive: false }).addTo(frames);
    }
    L.tooltip({ permanent: true, direction: "right", className: "area-name", offset: [0, 0], interactive: false })
      .setLatLng([-p.y - 60, p.x + 40]).setContent(p.name + (labels.locks[p.tile] ? " ✓ fully labelled" : "")).addTo(frames);
    if (view.placements.length > 1) {
      L.rectangle([[-p.y, p.x], [-(p.y + p.h), p.x + p.w]], { color: "#fff", weight: 0.5, opacity: 0.5, fill: false,
                                                             interactive: false }).addTo(frames);
    }
  }
}

function loadViewFrames() { drawFrames(); showTiles(); }

// ------------------------------------------------------------------ prediction clean-up (postprocess.py)

let postTimer;
function postChanged(delay = 0) {
  // the server computes the clean-up per area and setting (~1-3 s per area), then the tiles swap in place
  clearTimeout(postTimer);
  postTimer = setTimeout(() => {
    refreshTiles(["prediction", "errors"]);
    loadStats();
    if (lastClick && !$("info").hidden && !areaPanel) showPixel(lastClick.x, lastClick.y);
  }, delay);
}

function setPost(on) {
  state.post.on = on; save(); showPostState(); postChanged();
}

function showPostState() {
  const on = state.post.on;
  $("post-toggle").textContent = on ? "on" : "off";
  $("post-toggle").classList.toggle("on", on);
  $("post-toggle").classList.toggle("off", !on);
  $("post-section").classList.toggle("post-off", !on);
}

function buildPost() {
  const p = state.post;
  $("tta").checked = state.tta;
  $("pp-smooth").checked = p.smooth.on; $("pp-smooth-m").value = p.smooth.m; $("pp-smooth-val").textContent = p.smooth.m.toFixed(1);
  $("pp-min").checked = p.min.on;
  $("pp-simplify").checked = p.simplify.on; $("pp-tol").value = p.simplify.tol; $("pp-tol-val").textContent = p.simplify.tol.toFixed(1);
  const box = $("pp-table");
  box.innerHTML = `<div class="row head"><span class="name">label</span><span>min m²</span><span title="simplify outline">simplify</span></div>`;
  for (const l of config.labels.filter((x) => x.id > 0)) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `${swatch(l.id)}<span class="name" title="${l.name}">${l.id} ${l.name}</span>` +
      `<input type="number" min="0" step="5" value="${p.min.m2[l.id] ?? 0}" title="minimum patch size in m² (0 = none)">` +
      `<input type="checkbox" ${p.simplify.labels.includes(l.id) ? "checked" : ""} title="simplify the outlines of this label">`;
    const [num, cb] = row.querySelectorAll("input");
    num.addEventListener("change", () => {
      const v = Math.max(0, +num.value || 0);
      if (v) p.min.m2[l.id] = v; else delete p.min.m2[l.id];
      save(); if (p.min.on) postChanged();
    });
    cb.addEventListener("change", () => {
      p.simplify.labels = cb.checked ? [...new Set([...p.simplify.labels, l.id])].sort((a, b) => a - b)
                                     : p.simplify.labels.filter((x) => x !== l.id);
      save(); if (p.simplify.on) postChanged();
    });
    box.appendChild(row);
  }
  showPostState();
}
