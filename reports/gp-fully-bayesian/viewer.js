// GeoBench's viewer (src/geobench/figures/interactive.html) as the tutorial pages carry it: it also takes
// pens and colours by name, bands and points of any colour, shaded periods, boxes on a map, and units on an axis.
(() => {

const make = (tag, parent, name = "", text = "") => { const e = document.createElement(tag); e.className = name; e.textContent = text; parent.append(e); return e; };
const NAMES = { page: "paper", soft: "muted", seen: "muted", main: "f4", hidden: "f1", mark: "ink", empty: "panel", coast: "muted" };
const ink = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + (NAMES[name] || name)).trim();
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ---- the data: a JSON head, then the arrays it points to
const MISSING = 65535;
async function load(text) {
  const packed = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  const raw = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const size = new DataView(raw).getUint32(0, true);
  const seen = new Map();
  const unpack = (node) => {
    if (Array.isArray(node)) return node.map(unpack);
    if (!node || typeof node !== "object") return node;
    if (!("$array" in node)) return Object.fromEntries(Object.entries(node).map(([k, v]) => [k, unpack(v)]));
    if (seen.has(node.$array)) return seen.get(node.$array);
    // 16-bit differences between neighbours: all the low bytes, then all the high bytes
    const n = node.shape.reduce((a, b) => a * b, 1), bytes = new Uint8Array(raw, 4 + size + node.$array, 2 * n), v = new Float64Array(n), pairs = node.shape[1] === 2;
    for (let k = 0, q = 0; k < n; k++) { q = (q + bytes[k] + 256 * bytes[n + k]) & 65535; v[pairs ? (k < n / 2 ? 2 * k : 2 * k - n + 1) : k] = q === MISSING ? NaN : node.low + node.step * q; }
    seen.set(node.$array, v);
    v.shape = node.shape;
    return v;
  };
  return unpack(JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, size))));
}

// ---- numbers and ticks
function ticks(low, high, count) {
  const rough = (high - low) / count, ten = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * ten).find((s) => s >= rough * 0.999);
  const out = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++) out.push(k * step);
  return { out, digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (/^2\.5/.test((step / ten).toFixed(1)) ? 1 : 0)) };
}
const minus = (s) => s.replace(/^-(?=[0.]*$)/, "").replace("-", "−");
const show = (v, digits) => minus(v.toFixed(digits));
const digitsFor = (span) => clamp(2 - Math.floor(Math.log10(span || 1)), 0, 4);
const degrees = (v, pair, d) => { const w = pair[0] === "E" ? ((v + 540) % 360) - 180 : v; return `${Math.abs(w).toFixed(d)}°${Math.abs(w) < 1e-9 || Math.abs(w) === 180 ? "" : w > 0 ? pair[0] : pair[1]}`; };

function sheet(canvas) {   // a canvas sized for the screen, cleared, in CSS pixels
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, w, h);
  return { g, w, h, ratio };
}
const waiting = new Set();   // each drawing at most once a frame
const later = (draw) => { if (!waiting.size) requestAnimationFrame(() => { const all = [...waiting]; waiting.clear(); all.forEach((f) => f()); }); waiting.add(draw); };

// Drag moves, arrows walk, pinch and double click zoom. The wheel zooms only a plot that was
// clicked, or with Ctrl held, so that a page that embeds the figure still scrolls.
function listen(top, act) {
  const held = new Map(); let gap = 0;
  const at = (e) => { const b = top.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  top.tabIndex = 0;
  top.addEventListener("wheel", (e) => { if (act.zoom && (e.ctrlKey || e.metaKey || document.activeElement === top)) { e.preventDefault(); act.zoom(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), ...at(e)); } }, { passive: false });
  top.addEventListener("pointerdown", (e) => { held.set(e.pointerId, at(e)); top.setPointerCapture(e.pointerId); act.press?.(...at(e)); act.hover(...at(e)); });
  top.addEventListener("pointermove", (e) => {
    const now = at(e), old = held.get(e.pointerId);
    if (old) {
      held.set(e.pointerId, now);
      const all = [...held.values()];
      if (all.length === 2) { const d = Math.hypot(all[0][0] - all[1][0], all[0][1] - all[1][1]); if (gap) act.zoom?.(d / gap, (all[0][0] + all[1][0]) / 2, (all[0][1] + all[1][1]) / 2); gap = d; }
      else act.drag(now[0] - old[0], now[1] - old[1], now);
    }
    act.hover(...now);
  });
  for (const end of ["pointerup", "pointercancel"]) top.addEventListener(end, (e) => { held.delete(e.pointerId); gap = 0; });
  top.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") act.leave(); });
  top.addEventListener("blur", () => act.leave());
  top.addEventListener("dblclick", (e) => act.zoom?.(2, ...at(e)));
  top.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 40 : 8, move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (move) { e.preventDefault(); act.walk(...move); }
    if (e.key === "+" || e.key === "=") act.zoom?.(1.5); if (e.key === "-") act.zoom?.(1 / 1.5);
  });
}
function say(node, parts) {   // [value, words] pairs
  node.replaceChildren();
  parts.forEach(([value, words], k) => { if (k) node.append(" · "); make("b", node, "", value); if (words) node.append(" " + words); });
}

// ---- maps
function maps(fig, $) {
  const [west, east, south, north] = fig.box, aspect = fig.aspect || 1, degree = fig.axes === "lonlat";
  const edge = degree ? { l: 46, b: 20, t: 1, r: 1 } : { l: 0, b: 0, t: 0, r: 0 };
  const first = () => ({ x: (west + east) / 2, y: (south + north) / 2, zoom: 1 });
  let view = first(), readings = true, spot = null;
  const land = new Path2D();
  const o = fig.outline;
  for (let k = 0, open = false; o && k < o.shape[0]; k++) {
    if (Number.isNaN(o[2 * k])) { open = false; continue; }
    open ? land.lineTo(o[2 * k], o[2 * k + 1]) : land.moveTo(o[2 * k], o[2 * k + 1]); open = true;
  }
  const colour = (s) => { const rgb = s.steps.map((c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16)));
    return (v) => { const at = clamp((v - s.low) / (s.high - s.low), 0, 1) * (rgb.length - 1), k = Math.min(Math.floor(at), rgb.length - 2), p = at - k; return rgb[k].map((c, j) => c + p * (rgb[k + 1][j] - c)); }; };

  function paint(f, scale) {   // the field as an image, cubic between the cells
    const [H, W] = f.values.shape, v = f.values, tint = colour(scale);
    const n = f.cells ? 1 : clamp(Math.ceil(1500 / W), 1, 8), image = new OffscreenCanvas(W * n, H * n), g = image.getContext("2d"), out = g.createImageData(W * n, H * n);
    const table = Array.from({ length: 1024 }, (_, k) => tint(scale.low + (k / 1023) * (scale.high - scale.low)));
    const cubic = Array.from({ length: n }, (_, k) => { const t = (k + 0.5) / n - 0.5, back = t < 0, p = back ? t + 1 : t;
      return { back, w: [(-p + 2 * p * p - p ** 3) / 2, (2 - 5 * p * p + 3 * p ** 3) / 2, (p + 4 * p * p - 3 * p ** 3) / 2, (p ** 3 - p * p) / 2] }; });
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const here = v[r * W + c]; if (Number.isNaN(here)) continue;
      const near = (i, j) => { const q = v[clamp(i, 0, H - 1) * W + clamp(j, 0, W - 1)]; return Number.isNaN(q) ? here : q; };
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
        let value = here;
        if (n > 1) { value = 0; const y = cubic[a], x = cubic[b], r0 = r - (y.back ? 2 : 1), c0 = c - (x.back ? 2 : 1);
          for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) value += y.w[i] * x.w[j] * near(r0 + i, c0 + j); }
        const rgb = table[Math.round(clamp((value - scale.low) / (scale.high - scale.low), 0, 1) * 1023)], at = 4 * ((H * n - 1 - (r * n + a)) * W * n + c * n + b);
        out.data[at] = rgb[0]; out.data[at + 1] = rgb[1]; out.data[at + 2] = rgb[2]; out.data[at + 3] = 255;
      }
    }
    g.putImageData(out, 0, 0);
    return image;
  }

  const panels = fig.panels.map((p) => {
    const box = make("div", $("panels"), "gbp"); make("b", box, "", p.title); if (p.line) make("p", box, "line", p.line);
    const stage = make("div", box, "stage"), under = make("canvas", stage), top = make("canvas", stage);
    top.setAttribute("role", "img"); top.setAttribute("aria-label", `${p.alt || p.title}. Arrow keys move the crosshair, plus and minus zoom.`);
    const value = make("div", box, "value"), s = p.scale, bar = make("div", box, "scale"), strip = make("div", bar, "strip");
    strip.style.background = `linear-gradient(90deg, ${s.steps.join(",")})`;
    const l = s.extend === "both" || s.extend === "min" ? 9 : 0, r = s.extend === "both" || s.extend === "max" ? 9 : 0;
    strip.style.margin = `0 ${-r}px 0 ${-l}px`; strip.style.clipPath = `polygon(0 50%, ${l}px 0, calc(100% - ${r}px) 0, 100% 50%, calc(100% - ${r}px) 100%, ${l}px 100%)`;
    const needle = make("div", bar, "needle"), row = make("div", bar, "ticks"), t = ticks(s.low, s.high, 5);
    for (const v of t.out) make("span", row, "", show(v, t.digits)).style.left = `${(100 * (v - s.low)) / (s.high - s.low)}%`;
    make("div", bar, "unit", s.unit);
    for (const f of p.layers) {
      if (f.kind === "field") f.image = paint(f, s);
      if (f.kind === "dots") { const tint = colour(s); f.fill = Array.from(f.values, (v) => (Number.isNaN(v) ? null : `rgb(${tint(v).map(Math.round).join()})`)); }
    }
    return { ...p, stage, under, top, value, needle, digits: digitsFor(s.high - s.low) };
  });
  const both = panels.some((p) => p.layers.some((l) => l.kind === "field") && p.layers.some((l) => l.kind === "dots"));
  $("dots").hidden = !both;
  $("dots").onclick = () => { readings = !readings; $("dots").textContent = readings ? "Hide readings" : "Show readings"; $("dots").setAttribute("aria-pressed", readings); later(draw); };

  const place = (p) => {   // data to pixels, for this panel's size
    const w = p.under.clientWidth - edge.l - edge.r, h = p.under.clientHeight - edge.t - edge.b, k = (w / (east - west)) * view.zoom;
    return { k, w, h, x: (v) => edge.l + w / 2 + (v - view.x) * k, y: (v) => edge.t + h / 2 - (v - view.y) * k * aspect,
      east: (q) => view.x + (q - edge.l - w / 2) / k, north: (q) => view.y - (q - edge.t - h / 2) / k / aspect };
  };
  const hold = () => { view.zoom = clamp(view.zoom, 1, 40); const a = (east - west) / 2 * (1 - 1 / view.zoom), b = (north - south) / 2 * (1 - 1 / view.zoom);
    view.x = clamp(view.x, (west + east) / 2 - a, (west + east) / 2 + a); view.y = clamp(view.y, (south + north) / 2 - b, (south + north) / 2 + b); };

  function draw() {
    const grow = Math.min(view.zoom ** 0.6, 5);
    for (const p of panels) {
      const { g, ratio } = sheet(p.under), m = place(p);
      const world = () => g.setTransform(ratio * m.k, 0, 0, -ratio * m.k * aspect, ratio * m.x(0), ratio * m.y(0)), screen = () => g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.save(); g.beginPath(); g.rect(edge.l, edge.t, m.w, m.h); g.clip();
      const fields = p.layers.filter((l) => l.kind === "field");
      if (fig.cut && !fields.length) { world(); g.fillStyle = ink("empty"); g.fill(land, "evenodd"); screen(); }
      for (const f of fields) {
        const [H, W] = f.values.shape, dx = (f.x[1] - f.x[0]) / (W - 1), dy = (f.y[1] - f.y[0]) / (H - 1);
        g.save(); if (fig.cut) { world(); g.clip(land, "evenodd"); screen(); }
        g.imageSmoothingEnabled = !f.cells; g.imageSmoothingQuality = "high";
        const x0 = m.x(f.x[0] - dx / 2), y0 = m.y(f.y[1] + dy / 2);
        g.drawImage(f.image, x0, y0, m.x(f.x[1] + dx / 2) - x0, m.y(f.y[0] - dy / 2) - y0); g.restore();
      }
      if (o) { world(); if (!fig.cut) { g.fillStyle = ink("empty"); g.fill(land); } g.lineWidth = 0.7 / m.k; g.strokeStyle = ink("coast"); g.stroke(land); screen(); }
      for (const d of p.layers) {
        if (d.kind === "dots" && (readings || !fields.length)) {
          const size = d.size * grow * clamp(m.w / 560, 0.7, 1.3); g.lineWidth = 0.6; g.strokeStyle = "#333";
          for (let k = 0; k < d.x.length; k++) { if (!d.fill[k]) continue; const x = m.x(d.x[k]), y = m.y(d.y[k]); if (x < -9 || y < -9 || x > m.w + 60 || y > m.h + 30) continue;
            g.beginPath(); g.arc(x, y, size, 0, 7); g.fillStyle = d.fill[k]; g.fill(); if (d.edge) g.stroke(); }
        }
        if (d.kind === "box") { const [a, b, c, e] = d.edges; g.lineWidth = 2; g.strokeStyle = ink("ink"); g.strokeRect(m.x(a), m.y(e), m.x(b) - m.x(a), m.y(c) - m.y(e)); }
        if (d.kind === "rings") { g.lineWidth = d.small ? 0.8 : 1.8; g.strokeStyle = ink("mark"); for (let k = 0; k < d.x.length; k++) { g.beginPath(); g.arc(m.x(d.x[k]), m.y(d.y[k]), d.small ? 2.9 * grow * clamp(m.w / 560, 0.7, 1.3) : 5 + 2 * grow, 0, 7); g.stroke(); } }
      }
      g.restore();
      if (degree) {
        g.strokeStyle = ink("soft"); g.lineWidth = 1; g.strokeRect(edge.l + 0.5, edge.t + 0.5, m.w - 1, m.h - 1);
        g.fillStyle = ink("soft"); g.font = "11px " + ink("display"); g.textAlign = "center"; g.textBaseline = "top";
        const tx = ticks(m.east(edge.l), m.east(edge.l + m.w), clamp(m.w / 90, 3, 8)), ty = ticks(m.north(edge.t + m.h), m.north(edge.t), clamp(m.h / 55, 2, 6));
        for (const v of tx.out) { const x = m.x(v); if (x > edge.l + 12 && x < edge.l + m.w - 14) g.fillText(degrees(v, "EW", tx.digits), x, edge.t + m.h + 6); g.fillRect(x, edge.t + m.h, 1, 4); }
        g.textAlign = "right"; g.textBaseline = "middle";
        for (const v of ty.out) { const y = m.y(v); g.fillText(degrees(v, "NS", ty.digits), edge.l - 6, clamp(y, 7, edge.t + m.h - 4)); g.fillRect(edge.l - 4, y, 4, 1); }
      }
    }
    point();
  }

  const test = document.createElement("canvas").getContext("2d");
  const onLand = (x, y) => test.isPointInPath(land, x, y, "evenodd");
  function point() {   // the crosshair on every panel, and what each one says there
    for (const p of panels) {
      const { g } = sheet(p.top); p.needle.style.display = "none";
      if (!spot) { p.value.textContent = ""; continue; }
      const m = place(p), x = m.x(spot.x), y = m.y(spot.y), said = []; let shown = null;
      const cover = o && (fig.cut ? !onLand(spot.x, spot.y) : onLand(spot.x, spot.y));
      for (const l of p.layers) {
        if (l.kind === "field" && !cover) {
          const [H, W] = l.values.shape, c = ((spot.x - l.x[0]) / (l.x[1] - l.x[0])) * (W - 1), r = ((spot.y - l.y[0]) / (l.y[1] - l.y[0])) * (H - 1);
          const at = (i, j) => l.values[clamp(i, 0, H - 1) * W + clamp(j, 0, W - 1)];
          if (c < -0.5 || r < -0.5 || c > W - 0.5 || r > H - 0.5) continue;
          let v = at(Math.round(r), Math.round(c));
          if (!l.cells) { const i = Math.floor(r), j = Math.floor(c), a = r - i, b = c - j, q = (1 - a) * ((1 - b) * at(i, j) + b * at(i, j + 1)) + a * ((1 - b) * at(i + 1, j) + b * at(i + 1, j + 1)); if (!Number.isNaN(q)) v = q; }
          if (!Number.isNaN(v)) { said.push([show(v, p.digits), l.name]); shown ??= v; }
        }
        const free = l.kind === "dots" && (readings || !p.layers.some((q) => q.kind === "field"));
        if (free || (l.kind === "rings" && l.labels)) {
          let best = 14 ** 2, k = -1;
          for (let q = 0; q < l.x.length; q++) { if (free && !l.fill[q]) continue; const d = (m.x(l.x[q]) - x) ** 2 + (m.y(l.y[q]) - y) ** 2; if (d < best) { best = d; k = q; } }
          if (k < 0) continue;
          if (free) { said.push([show(l.values[k], p.digits), l.name]); shown = l.values[k]; }
          if (l.labels?.[k]) said.push([l.labels[k], ""]);
          g.lineWidth = 2; g.strokeStyle = ink("ink"); g.beginPath(); g.arc(m.x(l.x[k]), m.y(l.y[k]), 7, 0, 7); g.stroke();
        }
      }
      g.lineWidth = 3; g.strokeStyle = ink("page"); g.globalAlpha = 0.6;
      const cross = () => { g.beginPath(); g.moveTo(x, edge.t); g.lineTo(x, y - 8); g.moveTo(x, y + 8); g.lineTo(x, edge.t + m.h); g.moveTo(edge.l, y); g.lineTo(x - 8, y); g.moveTo(x + 8, y); g.lineTo(edge.l + m.w, y); g.stroke(); };
      cross(); g.lineWidth = 1; g.strokeStyle = ink("ink"); cross(); g.globalAlpha = 1;
      say(p.value, said.length ? said : [["", p.layers.some((l) => l.kind === "field") ? "no value here" : "no reading this close"]]);
      if (shown !== null) { const s = p.scale, q = clamp((shown - s.low) / (s.high - s.low), 0, 1); p.needle.style.display = "block"; p.needle.style.left = `calc(13px + ${q} * (100% - 28px))`; }
    }
    if (!spot) { $("where").textContent = HINT(fig); return; }
    if (fig.km) { $("where").textContent = `${show(spot.x * (fig.km.by || 1), 0)} km ${fig.km.x}, ${show(spot.y * (fig.km.by || 1), 0)} km ${fig.km.y}`; return; }
    if (fig.poly) { const u = (spot.x + 200) / 500, v = (spot.y - 4400) / 500, at = (c) => c.reduce((t, b, k) => t + b * u ** fig.poly.powers[k][0] * v ** fig.poly.powers[k][1], 0); $("where").textContent = `${degrees(at(fig.poly.lat), "NS", 2)}, ${degrees(at(fig.poly.lon), "EW", 2)}`; return; }
    let [lon, lat] = fig.lonlat ? [spot.x * fig.lonlat[0] + fig.lonlat[1], spot.y * fig.lonlat[2] + fig.lonlat[3]] : [spot.x, spot.y];
    if (fig.albers) [lon, lat] = unproject(lon, lat);
    $("where").textContent = `${degrees(lat, "NS", 2)}, ${degrees(lon, "EW", 2)}`;
  }
  function unproject(x, y) {   // the inverse of `albers` in gp-precision-toys/build_us_stations.py
    const R = 6371, rad = Math.PI / 180, s = Math.sin(29.5 * rad), n = (s + Math.sin(45.5 * rad)) / 2, c = Math.cos(29.5 * rad) ** 2 + 2 * n * s;
    const r0 = (R * Math.sqrt(c - 2 * n * Math.sin(37.5 * rad))) / n, r = Math.hypot(x, r0 - y);
    return [-96 + Math.atan2(x, r0 - y) / n / rad, Math.asin((c - ((r * n) / R) ** 2) / (2 * n)) / rad];
  }

  const size = () => {
    const wide = $("panels").clientWidth, columns = wide < 560 ? 1 : fig.columns || 2;
    $("panels").style.gridTemplateColumns = `repeat(${columns}, minmax(0, 1fr))`;
    for (const p of panels) p.stage.style.height = `${((p.stage.clientWidth - edge.l - edge.r) * (north - south) * aspect) / (east - west) + edge.t + edge.b}px`;
    draw();
  };
  for (const p of panels) listen(p.top, {
    zoom: (by, x, y) => { const m = place(p); x ??= edge.l + m.w / 2; y ??= edge.t + m.h / 2; const e = m.east(x), n = m.north(y), old = view.zoom; view.zoom = clamp(old * by, 1, 40); by = view.zoom / old;
      view.x = e - (e - view.x) / by; view.y = n - (n - view.y) / by; hold(); later(draw); },
    drag: (dx, dy) => { const m = place(p); view.x -= dx / m.k; view.y += dy / m.k / aspect; hold(); later(draw); },
    hover: (x, y) => { const m = place(p); const inside = x >= edge.l && y >= edge.t && x <= edge.l + m.w && y <= edge.t + m.h; spot = inside ? { x: m.east(x), y: m.north(y) } : null; later(draw_or_point); },
    leave: () => { spot = null; later(draw_or_point); },
    walk: (dx, dy) => { const m = place(p); spot ??= { x: view.x, y: view.y }; spot = { x: spot.x + dx / m.k, y: spot.y - dy / m.k / aspect }; later(draw_or_point); },
  });
  let drawn = "";
  function draw_or_point() { const now = JSON.stringify([view, readings]); if (now !== drawn) { drawn = now; draw(); } else point(); }
  $("reset").onclick = () => { view = first(); draw(); };
  return size;
}

// ---- series
function series(fig, $) {
  const edge = { l: 46, r: 10, t: fig.panels.some((p) => p.unit) ? 22 : 8, b: 24 }, DAY = 86400000, H = fig.height || 250;
  const date = (d) => new Date(d * DAY), iso = (d) => date(d).toISOString().slice(0, 10);
  let spot = null;
  const stroke = { main: ["main", 2, []], rival: ["ink", 1.3, [5, 4]], raw: ["seen", 0.7, []] };
  for (const p of fig.panels) for (const l of p.layers) if (l.pen) { l.style = JSON.stringify(l.pen); stroke[l.style] = l.pen; }
  const panels = fig.panels.map((p, index) => {
    const box = make("div", $("panels"), "gbp"); make("b", box, "", p.title); if (p.line) make("p", box, "line", p.line);
    const stage = make("div", box, "stage"), under = make("canvas", stage), top = make("canvas", stage); stage.style.height = H + "px"; if (p.unit) make("span", stage, "unit", p.unit);
    top.setAttribute("role", "img"); top.setAttribute("aria-label", `${p.alt || p.title}. Arrow keys move the crosshair, plus and minus zoom.`);
    const value = make("div", box, "value"), legend = make("div", box, "legend");
    let low = Infinity, high = -Infinity;
    for (const l of p.layers) for (const x of l.x) if (!Number.isNaN(x)) { low = Math.min(low, x); high = Math.max(high, x); }
    if (!(high > low)) { low = Number.isFinite(low) ? low - 1 : 0; high = low + 2; }   // one position, or none
    const whole = [low - (high - low) * 0.01, high + (high - low) * 0.01];
    for (const l of p.layers) {
      l.on = true; const b = make("button", legend); b.setAttribute("aria-pressed", "true");
      const c = `var(--${((n) => NAMES[n] || n)(l.colour || (l.kind === "line" ? stroke[l.style][0] : l.kind === "band" ? "main" : l.style))})`;
      b.innerHTML = `<svg viewBox="0 0 22 12" aria-hidden="true">${l.kind === "band" ? `<rect width="22" height="12" fill="${c}" opacity=".22"/>` : l.kind === "line" ? `<path d="M0 6H22" stroke="${c}" stroke-width="2" stroke-dasharray="${stroke[l.style][2]}"/>` : l.ticks ? `<path d="M11 0V12" stroke="${c}" stroke-width="2"/>` : `<circle cx="11" cy="6" r="4" fill="${c}"/>`}</svg>`;
      b.append(l.name); b.onclick = () => { l.on = !l.on; b.setAttribute("aria-pressed", l.on); later(draw); };
    }
    return { ...p, index, stage, under, top, value, whole, view: [...(p.start || whole)], first: [...(p.start || whole)] };
  });

  const from = (x, v) => { let a = 0, b = x.length; while (a < b) { const m = (a + b) >> 1; x[m] < v ? (a = m + 1) : (b = m); } return a; };
  function range(p) {
    if (p.limits) return p.limits;
    let low = Infinity, high = -Infinity;
    for (const l of p.layers) if (l.on) for (const v of l.kind === "band" ? [l.low, l.high] : [l.y])
      for (let k = Math.max(0, from(l.x, p.view[0]) - 1), end = Math.min(l.x.length, from(l.x, p.view[1]) + 1); k < end; k++) if (!Number.isNaN(v[k])) { low = Math.min(low, v[k]); high = Math.max(high, v[k]); }
    if (!(high > low)) { low = Number.isFinite(low) ? low - 1 : 0; high = low + 2; }
    const pad = (high - low) * 0.06; return [low - pad, high + pad];
  }
  function dateTicks(a, b, count) {
    const span = (b - a) / count, d = date(a), out = [];
    if (span > 250) { const every = [1, 2, 5, 10, 20].find((n) => n * 366 >= span) || 50; for (let y = Math.ceil(d.getUTCFullYear() / every) * every; ; y += every) { const t = Date.UTC(y, 0, 1) / DAY; if (t > b) break; if (t >= a) out.push([t, `${y}`]); } }
    else if (span > 20) { const every = [1, 2, 3, 6].find((n) => n * 31 >= span * 0.8) || 6; for (let y = d.getUTCFullYear(), m = 0; ; m += every) { const t = Date.UTC(y, m, 1) / DAY; if (t > b) break; if (t >= a) out.push([t, date(t).toLocaleDateString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" })]); } }
    else { const every = [1, 2, 5, 7, 14].find((n) => n >= span) || 14; for (let t = Math.ceil(a / every) * every; t <= b; t += every) out.push([t, date(t).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })]); }
    return out;
  }
  function place(p) {
    const w = p.under.clientWidth - edge.l - edge.r, h = H - edge.t - edge.b, [a, b] = p.view, [low, high] = p.range;
    return { w, h, x: (v) => edge.l + ((v - a) / (b - a)) * w, y: (v) => edge.t + h - ((v - low) / (high - low)) * h, at: (q) => a + ((q - edge.l) / w) * (b - a) };
  }
  function draw() {
    for (const p of panels) p.range = range(p);
    if (fig.linked) { const all = panels.flatMap((p) => p.range), shared = [Math.min(...all), Math.max(...all)]; for (const p of panels) p.range = shared; }
    for (const p of panels) {
      const { g } = sheet(p.under), m = place(p), [a, b] = p.view;
      g.font = "11px " + ink("display"); g.fillStyle = ink("soft"); g.strokeStyle = ink("rule"); g.lineWidth = 1; g.textAlign = "right"; g.textBaseline = "middle";
      const ty = ticks(...p.range, 5);
      for (const [v, text] of p.ticks || ty.out.map((v) => [v, show(v, ty.digits)])) { const y = Math.round(m.y(v)) + 0.5; g.beginPath(); g.moveTo(edge.l, y); g.lineTo(edge.l + m.w, y); g.stroke(); g.fillText(text, edge.l - 7, y); }
      g.textAlign = "center"; g.textBaseline = "top";
      const count = clamp(m.w / 95, 2, 9), tx = fig.dates ? dateTicks(a, b, count) : (() => { const t = ticks(a, b, count); return t.out.map((v) => [v, show(v, t.digits)]); })();
      for (const [v, text] of tx) { const x = m.x(v); g.fillRect(x, edge.t + m.h, 1, 4); if (x > edge.l + 16 && x < edge.l + m.w - 16) g.fillText(text, x, edge.t + m.h + 7); }
      g.save(); g.beginPath(); g.rect(edge.l, 0, m.w, H - edge.b + 8); g.clip();
      if (p.window != null) { const v = panels[p.window].view, x = m.x(v[0]), w = Math.max(3, m.x(v[1]) - x); g.globalAlpha = 0.16; g.fillStyle = ink("ink"); g.fillRect(x, edge.t, w, m.h); g.globalAlpha = 1; }
      for (const [x0, x1, c] of p.shade || []) { g.globalAlpha = 0.16; g.fillStyle = ink(c); g.fillRect(m.x(x0), edge.t, m.x(x1) - m.x(x0), m.h); g.globalAlpha = 1; }
      for (const l of p.layers) {
        if (!l.on) continue;
        const start = Math.max(0, from(l.x, a) - 1), end = Math.min(l.x.length, from(l.x, b) + 1);
        if (l.kind === "band") {
          g.fillStyle = ink(l.colour || "main"); g.globalAlpha = 0.2;
          for (let k = start; k < end; ) { while (k < end && Number.isNaN(l.low[k])) k++; const s = k; while (k < end && !Number.isNaN(l.low[k])) k++; if (k === s) continue;
            g.beginPath(); for (let q = s; q < k; q++) g.lineTo(m.x(l.x[q]), m.y(l.high[q])); for (let q = k - 1; q >= s; q--) g.lineTo(m.x(l.x[q]), m.y(l.low[q])); g.fill(); }
          g.globalAlpha = 1;
        } else if (l.kind === "line") {
          const [c, width, dash] = stroke[l.style]; g.strokeStyle = ink(c); g.lineWidth = width; g.setLineDash(dash); g.lineJoin = "round"; g.beginPath();
          for (let k = start, open = false; k < end; k++) { if (Number.isNaN(l.y[k])) { open = false; continue; } open ? g.lineTo(m.x(l.x[k]), m.y(l.y[k])) : g.moveTo(m.x(l.x[k]), m.y(l.y[k])); open = true; }
          g.stroke(); g.setLineDash([]);
        } else {
          const gap = m.w / Math.max(1, end - start), r = l.style === "hidden" ? clamp(gap * 1.2, 1.6, 4.5) : clamp(gap, 1, 3);
          g.fillStyle = ink(l.colour || l.style); g.strokeStyle = ink("page"); g.lineWidth = 1;
          for (let k = start; k < end; k++) { if (Number.isNaN(l.y[k])) continue; const x = m.x(l.x[k]), y = m.y(l.y[k]);
            if (l.ticks) g.fillRect(x - 0.8, y - 7, 1.6, 14); else { g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); if (l.style === "hidden" && r > 3.5) g.stroke(); } }
        }
      }
      g.restore();
    }
    point();
  }
  function point() {
    for (const p of panels) {
      const { g } = sheet(p.top);
      if (!spot || (!fig.linked && spot.index !== p.index)) { p.value.textContent = ""; continue; }
      const m = place(p), said = []; let snap = null;
      const near = (l) => { let k = from(l.x, spot.x); if (k > 0 && (k === l.x.length || spot.x - l.x[k - 1] < l.x[k] - spot.x)) k--; return k; };
      const reach = Math.max(((p.view[1] - p.view[0]) / m.w) * 12, fig.dates ? 0.5 : 0);
      for (const l of p.layers) {
        if (!l.on || !l.x.length) continue; const k = near(l), x = l.x[k]; if (Math.abs(x - spot.x) > reach) continue;
        const d = p.digits ?? digitsFor(p.range[1] - p.range[0]);
        if (l.kind === "band") { if (!Number.isNaN(l.low[k])) { snap ??= x; said.push([`${show(l.low[k], d)} to ${show(l.high[k], d)}`, l.name]); } }
        else if (!Number.isNaN(l.y[k])) { if (l.kind === "points" || snap === null) snap = x; said.push([show(l.y[k], d), l.name]); g.fillStyle = ink(l.colour || (l.kind === "line" ? stroke[l.style][0] : l.style)); g.strokeStyle = ink("page"); g.lineWidth = 2; g.beginPath(); g.arc(m.x(x), m.y(l.y[k]), 5, 0, 7); g.fill(); g.stroke(); }
      }
      const x = m.x(snap ?? spot.x); g.strokeStyle = ink("ink"); g.globalAlpha = 0.5; g.lineWidth = 1; g.beginPath(); g.moveTo(x, edge.t); g.lineTo(x, edge.t + m.h); g.stroke(); g.globalAlpha = 1;
      const at = snap ?? spot.x; say(p.value, [[fig.dates ? iso(at) : (fig.say ? fig.say.replace("%", at.toFixed(fig.decimals ?? 1)) : at.toFixed(1).replace(/\.0$/, "")), ""], ...said]);
    }
    if (!spot) $("where").textContent = HINT(fig);
    else $("where").textContent = "";
  }
  const size = () => { $("panels").style.gridTemplateColumns = `repeat(${$("panels").clientWidth < 560 ? 1 : fig.columns || 1}, minmax(0, 1fr))`; draw(); };
  const move = (p, view) => {
    const span = Math.min(view[1] - view[0], p.whole[1] - p.whole[0]), a = clamp(view[0], p.whole[0], p.whole[1] - span);
    for (const q of fig.linked ? panels : [p]) q.view = [a, a + span];
    later(draw);
  };
  for (const p of panels) {
    const steer = p.window == null ? null : panels[p.window];
    const go = (x) => { const m = place(p), v = steer.view, half = (v[1] - v[0]) / 2, c = m.at(x); move(steer, [c - half, c + half]); };
    listen(p.top, {
      zoom: steer ? null : (by, x) => { const m = place(p), c = m.at(x ?? edge.l + m.w / 2), [a, b] = p.view, least = (p.whole[1] - p.whole[0]) / 2000; by = Math.min(by, (b - a) / least); move(p, [c - (c - a) / by, c + (b - c) / by]); },
      press: steer ? go : null,
      drag: (dx, dy, now) => { if (steer) return go(now[0]); const m = place(p), d = (dx / m.w) * (p.view[1] - p.view[0]); move(p, [p.view[0] - d, p.view[1] - d]); },
      hover: (x) => { const m = place(p); spot = x >= edge.l && x <= edge.l + m.w ? { x: m.at(x), index: p.index } : null; later(point_or_draw); },
      leave: () => { spot = null; later(point_or_draw); },
      walk: (dx) => { const m = place(p); spot = { x: (spot?.index === p.index ? spot.x : (p.view[0] + p.view[1]) / 2) + (dx / m.w) * (p.view[1] - p.view[0]), index: p.index }; later(point_or_draw); },
    });
  }
  let drawn = "";
  function point_or_draw() { const now = JSON.stringify(panels.map((p) => [p.view, p.layers.map((l) => l.on)])); if (now !== drawn) { drawn = now; draw(); } else point(); }
  $("reset").onclick = () => { for (const p of panels) p.view = [...p.first]; draw(); };
  return size;
}


const finger = matchMedia("(hover: none)").matches;
const HINT = (fig) => finger ? `Tap ${fig.kind === "maps" ? "a map" : "a curve"} to read it. Pinch to zoom, then drag sideways to move.` : `Point at ${fig.kind === "maps" ? "a map" : "a curve"} to read it. Click it, then scroll to zoom and drag to move.`;
function mount(root, fig) {
  const tools = make("div", root, "gb-tools"), parts = { panels: make("div", root, "gb-panels") };
  if (fig.width) root.style.maxWidth = fig.width;
  parts.where = make("span", tools, "gb-where"); parts.dots = make("button", tools, "", "Hide readings"); parts.reset = make("button", tools, "", "Reset view");
  for (const b of [parts.dots, parts.reset]) b.type = "button";
  parts.dots.hidden = true; parts.dots.setAttribute("aria-pressed", "true");
  const size = (fig.kind === "maps" ? maps : series)(fig, (id) => parts[id]);
  size();
  new ResizeObserver(() => later(size)).observe(parts.panels);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", size);
  new MutationObserver(size).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}
load(document.getElementById("data").textContent).then((figure) => mount(document.getElementById("figure"), figure));
})();
