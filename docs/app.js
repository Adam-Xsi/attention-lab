import { loadEngine, softmax, sample } from "./engine.js";

const EXAMPLES = [
  ["The rose", "The little prince had a single flower on his planet. He watered her each day and put her under a glass globe at night. "],
  ["The sunset", "One day the little prince watched the sun set forty-four times. When you are very sad, he said, you love the sunset. "],
  ["The fox", "The fox asked the little prince to tame him. Then you will be unique in all the world to me, he said, and I to you. "],
];

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

// Colour ramp. A square root keeps small weights visible.
// Yellow (#FFE17D, weight 0) to Klein Blue (#002FA7, weight 1). A square root keeps small weights visible.
const STOPS = [[255, 225, 125], [216, 206, 142], [163, 172, 159], [107, 134, 176], [53, 91, 176], [0, 47, 167]];
const RAMP = Array.from({ length: 256 }, (_, i) => {
  const x = (i / 255) * (STOPS.length - 1);
  const k = Math.min(Math.floor(x), STOPS.length - 2);
  return STOPS[k].map((c, j) => Math.round(c + (STOPS[k + 1][j] - c) * (x - k)));
});
const level = (w) => Math.round(Math.sqrt(Math.min(1, w)) * 255);

const glyph = (c) => (c === " " ? "\u00b7" : c === "\n" ? "\u21b5" : c);
const shortName = (c) => (c === " " ? "space" : c === "\n" ? "\u21b5" : c);
const spoken = (c) => (c === " " ? "space" : c === "\n" ? "new line" : c);
const pct = (p) => (p * 100).toFixed(1) + "%";
const headName = (l, h) => "L" + (l + 1) + "H" + (h + 1);

const ui = {
  prompt: $("prompt"), map: $("map"), temp: $("temp"), output: $("output"),
  generate: $("generate"), step: $("step"), reset: $("reset"), strip: $("strip"),
};
const state = { layer: 0, head: 0, pinned: null, hover: null, text: "", generated: "", running: false, run: 0 };
let model, highlights = [];
const thumbs = [], predRows = [];
const scratch = document.createElement("canvas");
const sctx = scratch.getContext("2d");

const len = () => model.ids.length;
const ch = (t) => model.vocab[model.ids[t]];
const query = () => (state.pinned !== null && state.pinned < len() ? state.pinned : len() - 1);
const temperature = () => Number(ui.temp.value);
const findHighlight = (l, h) => highlights.find((x) => x.layer === l && x.head === h);

// Keep a stable window once the text exceeds the context, so the cache stays useful.
function windowOf(ids) {
  if (ids.length <= model.T) return ids;
  const stride = 32;
  const start = Math.ceil((ids.length - model.T) / stride) * stride;
  return ids.slice(start);
}

function clean(raw) {
  const mapped = raw.replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"')
    .replace(/[\u2013\u2014]/g, " - ").replace(/\t/g, " ").replace(/\r/g, "")
    .normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  const dropped = new Set();
  let text = "";
  for (const c of mapped) model.index.has(c) ? (text += c) : dropped.add(c);
  return { text, dropped: [...dropped] };
}

function paint(canvas, l, h) {
  const n = len();
  const ctx = canvas.getContext("2d");
  if (!n) { ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
  scratch.width = scratch.height = n;
  const img = sctx.createImageData(n, n);
  for (let t = 0; t < n; t++) {
    const row = model.attention(l, h, t);
    for (let j = 0; j <= t; j++) {
      const c = RAMP[level(row[j])], o = (t * n + j) * 4;
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
  }
  sctx.putImageData(img, 0, 0);
  return scratch;
}

function drawThumbs() {
  for (const { l, h, canvas } of thumbs) {
    const src = paint(canvas, l, h);
    if (!src) continue;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = len() > 64;
    ctx.drawImage(src, 0, 0, canvas.width, canvas.height);
  }
}

function geometry() {
  const size = ui.map.clientWidth;
  const pad = 22;
  return { size, pad, cell: (size - pad) / Math.max(len(), 1) };
}

function drawMap() {
  const { size, pad, cell } = geometry();
  const dpr = window.devicePixelRatio || 1;
  const px = Math.round(size * dpr);
  if (ui.map.width !== px) ui.map.width = ui.map.height = px;
  const ctx = ui.map.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size, size);
  const n = len();
  if (!n) return;
  const src = paint(ui.map, state.layer, state.head);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(src, pad, pad, size - pad, size - pad);

  const every = Math.ceil(11 / cell);
  ctx.fillStyle = "#002FA7";
  ctx.font = Math.min(14, Math.max(10, cell * 0.8)) + "px 'Geist Mono', ui-monospace, Menlo, Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < n; i += every) {
    const c = pad + (i + 0.5) * cell;
    ctx.fillText(glyph(ch(i)), c, pad / 2);
    ctx.fillText(glyph(ch(i)), pad / 2, c);
  }
  const q = query();
  ctx.strokeStyle = "#FFE17D";
  ctx.lineWidth = 3;
  ctx.strokeRect(pad, pad + q * cell, (q + 1) * cell, Math.max(cell, 2));
  ctx.strokeStyle = "#002FA7";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(pad, pad + q * cell, (q + 1) * cell, Math.max(cell, 2));
  if (state.hover) {
    ctx.strokeStyle = "#FFE17D";
    ctx.strokeRect(pad + state.hover.j * cell - 1, pad + state.hover.t * cell - 1, cell + 2, cell + 2);
  }
}

function topAttended(t, k = 3) {
  const row = model.attention(state.layer, state.head, t);
  return [...row].map((w, j) => [w, j]).sort((a, b) => b[0] - a[0]).slice(0, k);
}
const where = (t) => '"' + glyph(ch(t)) + '" #' + (t + 1);

function drawReadout() {
  if (!len()) { $("readout").textContent = "Type something to see attention."; return; }
  const h = state.hover;
  if (h && h.t < len()) {
    $("readout").textContent = where(h.t) + " attends to " + where(h.j) + ": " + pct(model.attention(state.layer, state.head, h.t)[h.j]);
  } else {
    const q = query();
    $("readout").textContent = where(q) + " looks mostly at " + topAttended(q, 1).map(([w, j]) => where(j) + " (" + pct(w) + ")")[0];
  }
}

function drawStrip() {
  const n = len();
  $("unpin").hidden = state.pinned === null;
  if (!n) {
    ui.strip.replaceChildren();
    $("focus-title").textContent = "Focus";
    $("strip-summary").textContent = "";
    return;
  }
  const q = query();
  const row = model.attention(state.layer, state.head, q);
  const frag = document.createDocumentFragment();
  for (let j = 0; j < n; j++) {
    const s = el("span", { textContent: ch(j) === "\n" ? "\u21b5" : ch(j) });
    s.dataset.i = j;
    if (j <= q) {
      const v = level(row[j]);
      s.style.background = "rgb(" + RAMP[v].join(",") + ")";
      s.style.color = v > 150 ? "#FFE17D" : "#002FA7";
      s.title = pct(row[j]);
      if (j === q) s.className = "q";
    } else s.className = "after";
    frag.append(s);
  }
  ui.strip.replaceChildren(frag);
  $("focus-title").textContent = "What character " + (q + 1) + " (" + spoken(ch(q)) + ") attends to";
  $("strip-summary").textContent = "Strongest: " + topAttended(q).map(([w, j]) => spoken(ch(j)) + " at " + (j + 1) + " (" + pct(w) + ")").join(", ") + ".";
}

function drawPreds() {
  const n = len();
  $("preds").style.visibility = n ? "" : "hidden";
  if (!n) { $("pred-hint").textContent = "No input yet."; return; }
  const q = query();
  $("pred-hint").textContent = "After character " + (q + 1) + ", at temperature " + temperature().toFixed(2) + ". Select one to append it.";
  const probs = softmax(model.logits(q), temperature());
  const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
  predRows.forEach((r, i) => {
    const id = order[i], c = model.vocab[id];
    r.c = c;
    r.name.textContent = shortName(c);
    r.bar.style.width = (probs[id] * 100).toFixed(1) + "%";
    r.pct.textContent = pct(probs[id]);
    r.btn.disabled = q !== n - 1;
    r.btn.style.opacity = q !== n - 1 ? "1" : "";
    if (c === " " || c === "\\n") {
      r.btn.setAttribute("aria-label", shortName(c) + " " + spoken(c) + ", " + pct(probs[id]));
    } else {
      r.btn.removeAttribute("aria-label");
    }
  });
}

function drawOutput() {
  ui.output.replaceChildren(state.text, el("span", { className: "gen", textContent: state.generated }));
  ui.output.scrollTop = ui.output.scrollHeight;
  ui.reset.disabled = !state.generated;
  ui.step.disabled = state.running || !state.text;
  ui.generate.disabled = !state.text;
}

function drawHead() {
  const { layer: l, head: h } = state;
  for (const t of thumbs) t.btn.setAttribute("aria-pressed", String(t.l === l && t.h === h));
  const found = findHighlight(l, h);
  $("detail-title").textContent = "Layer " + (l + 1) + ", head " + (h + 1) + (found ? " - " + found.label : "");
  const d = model.manifest.distances?.[l * model.H + h];
  const reach = d === undefined ? "" : "On held-out text this head looks back " + d.toFixed(1) + " characters on average.";
  $("head-note").textContent = [found?.note, reach].filter(Boolean).join(" ");
  ui.map.setAttribute("aria-label", "Attention heatmap for layer " + (l + 1) + ", head " + (h + 1) + ", " + len() + " characters");
}

function drawFocus() { drawMap(); drawReadout(); drawStrip(); drawPreds(); }

function update() {
  const ids = model.encode(state.text + state.generated);
  const t0 = performance.now();
  const steps = model.setContext(windowOf(ids));
  const ms = performance.now() - t0;
  if (state.pinned !== null && state.pinned >= len()) state.pinned = null;
  state.hover = null;
  $("meta").textContent = (ids.length > model.T ? "last " : "") + len() + " / " + model.T + " chars" + (steps ? " - " + ms.toFixed(1) + " ms" : "");
  window.attentionLab.last = { steps, inferenceMs: ms };
  drawThumbs(); drawHead(); drawFocus(); drawOutput();
  window.attentionLab.last.totalMs = performance.now() - t0;
}

function stop() {
  state.running = false;
  state.run++;
  ui.generate.textContent = "Generate 200 characters";
  ui.output.classList.remove("typing");
}

function onInput() {
  stop();
  const { text, dropped } = clean(ui.prompt.value);
  state.text = text;
  state.generated = "";
  state.pinned = null;
  $("notice").textContent = dropped.length ? "Ignored characters the model has not seen: " + dropped.slice(0, 12).join(" ") : "";
  update();
}

function setPrompt(text) { ui.prompt.value = text; onInput(); }

function sampleNext() {
  return model.vocab[sample(softmax(model.logits(len() - 1), temperature()))];
}

function append(c) { state.pinned = null; state.generated += c; update(); }

async function generate() {
  if (state.running) { stop(); drawOutput(); return; }
  state.running = true;
  state.pinned = null;
  const run = ++state.run;
  ui.generate.textContent = "Stop";
  ui.output.classList.add("typing");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const batch = reduce ? 8 : 1; // one character per frame, like typing
  const frame = () => new Promise((r) => requestAnimationFrame(r));
  for (let i = 0; i < 200; i += batch) {
    for (let k = 0; k < batch && i + k < 200; k++) {
      state.generated += sampleNext();
      model.setContext(windowOf(model.encode(state.text + state.generated)));
    }
    update();
    await frame();
    if (run !== state.run) return;
  }
  stop();
  drawOutput();
  $("gen-status").textContent = "Generated 200 characters.";
}

function select(l, h) { state.layer = l; state.head = h; state.hover = null; drawHead(); drawFocus(); }

function cellAt(e) {
  const r = ui.map.getBoundingClientRect();
  const { pad, cell } = geometry();
  const j = Math.floor((e.clientX - r.left - pad) / cell);
  const t = Math.floor((e.clientY - r.top - pad) / cell);
  if (t < 0 || t >= len() || j < 0 || j >= len()) return null;
  return { t, j };
}

function bind() {
  ui.prompt.addEventListener("input", onInput);
  ui.temp.addEventListener("input", () => { $("temp-out").textContent = temperature().toFixed(2); drawPreds(); });
  ui.generate.addEventListener("click", generate);
  ui.step.addEventListener("click", () => append(sampleNext()));
  ui.reset.addEventListener("click", () => { stop(); state.generated = ""; update(); });
  $("unpin").addEventListener("click", () => { state.pinned = null; drawFocus(); });
  ui.strip.addEventListener("click", (e) => {
    if (e.target.dataset.i === undefined) return;
    state.pinned = Number(e.target.dataset.i);
    drawFocus();
  });
  ui.map.addEventListener("pointermove", (e) => {
    const c = cellAt(e);
    state.hover = c && c.j <= c.t ? c : null;
    drawMap(); drawReadout();
  });
  ui.map.addEventListener("pointerleave", () => { state.hover = null; drawMap(); drawReadout(); });
  ui.map.addEventListener("click", (e) => {
    const c = cellAt(e);
    if (c) { state.pinned = c.t; drawFocus(); }
  });
  ui.map.addEventListener("keydown", (e) => {
    if (!len()) return;
    const cur = state.hover ?? { t: query(), j: topAttended(query(), 1)[0][1] };
    let { t, j } = cur;
    const moves = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    if (moves[e.key]) {
      t = Math.max(0, Math.min(len() - 1, t + moves[e.key][0]));
      j = Math.max(0, Math.min(t, j + moves[e.key][1]));
      state.hover = { t, j };
      drawMap(); drawReadout();
    } else if (e.key === "Enter" || e.key === " ") {
      state.pinned = t; drawFocus();
    } else if (e.key === "Escape") {
      state.pinned = null; state.hover = null; drawFocus();
    } else return;
    e.preventDefault();
  });
  new ResizeObserver(drawMap).observe(ui.map);
}

function build() {
  const m = model.manifest;
  const specs = [["Parameters", m.params.toLocaleString("en-US")], ["Layers x heads", model.L + " x " + model.H],
    ["Context", model.T + " chars"], ["Val loss", "1.214"]];
  const specCells = [...$("specs").children];
  specs.forEach(([k, v], i) => {
    if (specCells[i]) specCells[i].replaceChildren(el("dt", { textContent: k }), el("dd", { textContent: v }));
  });
  document.querySelector('[data-spec="context"]').textContent = model.T;
  if (m.method) $("method").textContent = m.method;

  for (const [label, text] of EXAMPLES) {
    $("examples").append(el("button", { type: "button", textContent: label, onclick: () => setPrompt(text) }));
  }
  $("examples").append(el("button", { type: "button", textContent: "Clear", onclick: () => { setPrompt(""); ui.prompt.focus(); } }));

  const grid = $("heads");
  grid.style.gridTemplateColumns = "22px repeat(" + model.H + ", 1fr)";
  grid.append(el("span"));
  for (let h = 0; h < model.H; h++) grid.append(el("span", { className: "axis", textContent: "H" + (h + 1) }));
  for (let l = 0; l < model.L; l++) {
    grid.append(el("span", { className: "axis", textContent: "L" + (l + 1) }));
    for (let h = 0; h < model.H; h++) {
      const canvas = el("canvas", { width: 128, height: 128 });
      const btn = el("button", { type: "button", className: "head", onclick: () => select(l, h) }, canvas);
      const found = findHighlight(l, h);
      const label = "Layer " + (l + 1) + ", head " + (h + 1) + (found ? ", " + found.label : "");
      btn.setAttribute("aria-label", label);
      btn.title = label;
      if (found) btn.append(el("i", { className: "dot " + found.kind }));
      thumbs.push({ l, h, btn, canvas });
      grid.append(btn);
    }
  }
  for (const f of highlights) {
    $("found").append(el("button", { type: "button", onclick: () => select(f.layer, f.head) },
      el("i", { className: "dot " + f.kind }), f.label, el("small", { textContent: headName(f.layer, f.head) })));
  }

  for (let i = 0; i < Math.min(8, model.V); i++) {
    const r = { name: el("span"), bar: el("i"), pct: el("span", { className: "pct" }) };
    r.btn = el("button", { type: "button", onclick: () => { if (!state.running) append(r.c); } }, r.name, el("span", { className: "bar" }, r.bar), r.pct);
    predRows.push(r);
    $("preds").append(el("li", {}, r.btn));
  }
}

async function start() {
  try {
    model = await loadEngine();
  } catch (err) {
    const s = $("status");
    s.classList.add("error");
    s.textContent = location.protocol === "file:"
      ? "Browsers block loading model files from disk. Run \"python -m http.server -d docs\" in the repository and open http://localhost:8000."
      : "The model could not be loaded: " + err.message;
    return;
  }
  highlights = model.manifest.heads ?? [];
  const first = highlights.find((f) => f.kind === "prefix") ?? highlights[0];
  if (first) { state.layer = first.layer; state.head = first.head; }
  window.attentionLab = { model, engine: model.kind, last: null };
  build();
  bind();
  $("status").hidden = true;
  document.fonts?.ready.then(() => { drawThumbs(); drawMap(); });
  ui.prompt.disabled = false;
  setPrompt(EXAMPLES[0][1]);
}

start();
