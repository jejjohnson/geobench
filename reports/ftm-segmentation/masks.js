// ---- what the figures of chapter 17 share: maps with outlines on them, and small tools that draw masks while you watch
// a map in the colours of the filter (orange for gas, blue for less than none) with outlines; `look()` gives {value, full, layers: [{on, colour, wide, shade}], tint, marks}
function plate(parent, alt, rows, columns, look, point) {
  const k = Math.max(3, Math.min(8, Math.floor(900 / columns))), canvas = make("canvas", parent); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = columns * k; canvas.height = rows * k;
  Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: `${columns} / ${rows}`, cursor: "crosshair", touchAction: "pan-y" });
  const go = () => {
    const g = canvas.getContext("2d"), o = look(), n = rows * columns, cell = (i) => g.fillRect((i % columns) * k, Math.floor(i / columns) * k, k, k); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, columns * k, rows * k);
    if (o.value) for (const [colour, sign] of [["f1", 1], ["f4", -1]]) { g.fillStyle = ink(colour); for (let i = 0; i < n; i++) { const a = (sign * o.value[i]) / o.full; if (a < 0.03) continue; g.globalAlpha = Math.min(a, 1); cell(i); } }
    if (o.tint) for (let i = 0; i < n; i++) { const t = o.tint(i); if (!t) continue; g.globalAlpha = t[1]; g.fillStyle = ink(t[0]); cell(i); }
    for (const l of o.layers || []) { if (l.shade) { g.globalAlpha = l.shade; g.fillStyle = ink(l.colour); for (let i = 0; i < n; i++) if (l.on[i]) cell(i); } edge(g, l, rows, columns, k); }
    g.globalAlpha = 1; for (const m of o.marks || []) { g.beginPath(); g.arc((m.column + 0.5) * k, (m.row + 0.5) * k, (m.size || 1.2) * k, 0, 7); g.lineWidth = 2; g.strokeStyle = g.fillStyle = ink(m.colour || "ink"); m.full ? g.fill() : g.stroke(); } if (o.more) o.more(g, k); };
  if (point) { const on = (e) => { const b = canvas.getBoundingClientRect(); point(clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1), clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1)); }; canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); }
  new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] }); go(); return go;
}
function edge(g, l, rows, columns, k) { const on = l.on, w = l.wide || 2; g.globalAlpha = 1; g.strokeStyle = ink(l.colour); g.lineWidth = w; g.beginPath(); for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) { const i = r * columns + c, v = on[i]; if (c + 1 < columns && v !== on[i + 1]) { g.moveTo((c + 1) * k, r * k); g.lineTo((c + 1) * k, (r + 1) * k); } if (r + 1 < rows && v !== on[i + columns]) { g.moveTo(c * k, (r + 1) * k); g.lineTo((c + 1) * k, (r + 1) * k); } } g.stroke(); }
const bits = (s) => { const b = unpack(s.bits, Uint8Array), out = new Uint8Array(s.rows * s.columns); for (let i = 0; i < out.length; i++) out[i] = (b[i >> 3] >> (7 - (i & 7))) & 1; return out; };
const unfold = (s) => Int16Array.from(unpack(s.values, Int16Array));
const above = (m, z) => Uint8Array.from(m, (v) => (v > z ? 1 : 0));
const sum = (a) => { let s = 0; for (const v of a) s += v; return s; };
const iou = (a, b) => { let n = 0, u = 0; for (let i = 0; i < a.length; i++) { n += a[i] && b[i] ? 1 : 0; u += a[i] || b[i] ? 1 : 0; } return u ? n / u : 0; };
// a Gaussian blur, edges mirrored
function blur(m, rows, columns, s) { if (!s) return Float32Array.from(m); const R = Math.ceil(4 * s), w = range(-R, R, 1).map((d) => Math.exp(-0.5 * (d / s) ** 2)), T = sum(w), back = (i, n) => { i = ((i % (2 * n)) + 2 * n) % (2 * n); return i < n ? i : 2 * n - 1 - i; }; const a = new Float32Array(m.length), b = new Float32Array(m.length);
  for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) { let t = 0; for (let d = -R; d <= R; d++) t += w[d + R] * m[r * columns + back(c + d, columns)]; a[r * columns + c] = t / T; }
  for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) { let t = 0; for (let d = -R; d <= R; d++) t += w[d + R] * a[back(r + d, rows) * columns + c]; b[r * columns + c] = t / T; } return b; }
// the groups of touching pixels: {names, sizes}, numbers from 1
function groups(on, rows, columns, eight = true) { const names = new Int32Array(on.length), sizes = [0], stack = []; for (let i = 0; i < on.length; i++) { if (!on[i] || names[i]) continue; const n = sizes.length; let size = 0; names[i] = n; stack.push(i); while (stack.length) { const j = stack.pop(), r = Math.floor(j / columns), c = j % columns; size++; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { if ((!a && !b) || (!eight && a && b)) continue; const q = r + a, p = c + b; if (q < 0 || p < 0 || q >= rows || p >= columns) continue; const t = q * columns + p; if (on[t] && !names[t]) { names[t] = n; stack.push(t); } } } sizes.push(size); } return { names, sizes }; }
const large = (on, rows, columns, least, eight = true) => { const g = groups(on, rows, columns, eight); return Uint8Array.from(g.names, (n) => (n && g.sizes[n] >= least ? 1 : 0)); };
function grown(m, rows, columns, low, high) { const g = groups(above(m, low), rows, columns), seed = new Set(); for (let i = 0; i < m.length; i++) if (m[i] > high) seed.add(g.names[i]); return Uint8Array.from(g.names, (n) => (n && seed.has(n) ? 1 : 0)); }
const OUTLINES = [["ink", "the true plume (above 0.2 noises)"], ["f2", "drawn"]];
// two curves of what a way of drawing is worth, against the size of the leak. ways: [{words, colour, all, share, half}]
const SIZES = [100, 176, 311, 548, 965, 1700, 3000];
function bySize(box, alt, ways, first = 0) {
  views(box, ["how well it's drawn", "how often it's found"], first, ["all", "share"].map((n, j) => (h) => { curves(h, `${alt}. Shown: ${j ? "the share found" : "the overlap"}`, { x: SIZES, log: true, first: 3, ticks: [[100], [300], [1000], [3000]], xlab: "size of the leak, kg/h", ylab: j ? "leaks found" : "overlap with the truth", y: [0, 1.06], rows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, j ? pc(v, 0) : String(v)]), lines: () => ways.map((w) => ({ y: w[n], colour: w.colour, dots: true, dash: w.dash })), keys: ways.map((w) => [w.colour, w.words + (w.dash ? " (dashed)" : "")]), tell: (i) => [`Leaks of ${count(SIZES[i])} kg/h: `, ...ways.flatMap((w, k) => [k ? ", " : "", w.words + " ", [j ? pc(w.share[i], 0) : num(w.all[i], 2)]]), "."] }); }));
}
// total variation as scikit-image does it (Chambolle 2004): flat pieces with sharp edges
function flat(m, rows, columns, weight, rounds = 60) { if (!weight) return Float32Array.from(m); const n = m.length, a = new Float32Array(n), b = new Float32Array(n), u = Float32Array.from(m); for (let t = 0; t < rounds; t++) { for (let i = 0; i < n; i++) { const r = Math.floor(i / columns), c = i % columns; u[i] = m[i] - a[i] - b[i] + (r ? a[i - columns] : 0) + (c ? b[i - 1] : 0); } for (let i = 0; i < n; i++) { const r = Math.floor(i / columns), c = i % columns, x = r + 1 < rows ? u[i + columns] - u[i] : 0, y = c + 1 < columns ? u[i + 1] - u[i] : 0, s = 1 + (Math.hypot(x, y) * 0.25) / weight; a[i] = (a[i] - 0.25 * x) / s; b[i] = (b[i] - 0.25 * y) / s; } } return u; }
function median(m, rows, columns, side) { const h = side >> 1, out = new Float32Array(m.length); if (!h) return Float32Array.from(m); for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) { const v = []; for (let a = -h; a <= h; a++) for (let b = -h; b <= h; b++) v.push(m[clamp(r + a, 0, rows - 1) * columns + clamp(c + b, 0, columns - 1)]); v.sort((x, y) => x - y); out[r * columns + c] = v[v.length >> 1]; } return out; }
const leafs = (L) => L.map((l) => ({ ...l, map: opened(l.map), truth: bits(l.truth), rows: l.map.rows, columns: l.map.columns }));
const kgs = (r) => `${about(r)} kg/h`;
const some = (n, one, many = one + "s") => `${count(n)} ${n === 1 ? one : many}`;
