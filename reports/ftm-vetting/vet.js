// ---- what the figures of chapter 18 share: a picture with an outline, points to tap, and bars
// a grid of pixels, the first row on top, painted in layers: `paint(i)` gives [[colour, share], ...], `edge(i)` says if a pixel belongs inside the outline
function tiles(parent, alt, rows, columns, paint, edge, point, more) {
  const canvas = make("canvas", parent), k = 8; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = columns * k; canvas.height = rows * k; Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: `${columns} / ${rows}`, cursor: "crosshair", touchAction: "pan-y" });
  const go = () => { const g = canvas.getContext("2d"); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, columns * k, rows * k); const at = (i) => [(i % columns) * k, Math.floor(i / columns) * k];
    for (let i = 0; i < rows * columns; i++) for (const [c, a] of paint(i)) { if (a < 0.02) continue; g.globalAlpha = clamp(a, 0, 1); g.fillStyle = c.startsWith("rgb") ? c : ink(c); g.fillRect(...at(i), k, k); }
    g.globalAlpha = 1; g.strokeStyle = ink("ink"); g.lineWidth = 2; g.beginPath();
    if (edge) for (let i = 0; i < rows * columns; i++) { if (!edge(i)) continue; const [x, y] = at(i), c = i % columns; if (i < columns || !edge(i - columns)) { g.moveTo(x, y); g.lineTo(x + k, y); } if (i + columns >= rows * columns || !edge(i + columns)) { g.moveTo(x, y + k); g.lineTo(x + k, y + k); } if (!c || !edge(i - 1)) { g.moveTo(x, y); g.lineTo(x, y + k); } if (c === columns - 1 || !edge(i + 1)) { g.moveTo(x + k, y); g.lineTo(x + k, y + k); } }
    g.stroke(); if (more) more(g, k); };
  const on = (e) => { const b = canvas.getBoundingClientRect(); point(clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1) * columns + clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1)); };
  if (point) { canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); } new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] }); return go;
}
const gasOf = (v, top) => [["f1", v / top], ["f4", -v / top]];
// points to tap. o: x: [low, high], y, xticks, rows, xlab, ylab, points: () => [{x, y, colour, r}], tell: (point) => [...], under: (f, W, H) => svg, left
function points(box, alt, o) {
  let f, hit = null; const p = plot(box, alt, (W) => { const H = o.height || 280; f = frame(W, H, o.x, o.y, { yticks: [], left: o.left || 44, xticks: o.xticks, x: o.xlab, y: o.ylab }); return [H, f.s + rules(f, W, o.rows) + (o.under ? o.under(f, W, H) : "") + o.points().map((q) => dot(f.X(clamp(q.x, ...o.x)), f.Y(clamp(q.y, ...o.y)), q.colour, q === hit ? 6.5 : q.r || 3.4)).join("")]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { const all = o.points(); if (!all.includes(hit)) hit = all[o.first || 0]; p.redraw(); say(out, ...o.tell(hit)); };
  const on = (e) => { const [x, y] = at(p.svg, e), all = o.points(); hit = all.reduce((b, q) => (Math.hypot(f.X(q.x) - x, f.Y(q.y) - y) < Math.hypot(f.X(b.x) - x, f.Y(b.y) - y) ? q : b), all[0]); go(); };
  p.svg.style.touchAction = "pan-y"; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { const all = [...o.points()].sort((a, b) => a.x - b.x); hit = all[clamp(all.indexOf(hit) + d, 0, all.length - 1)]; go(); }); go(); return go;
}
// a row for each thing with one or two bars from zero to one. rows: () => [{words, bars: [[share, colour, words]]}]
function bars(box, alt, o) {
  let i = o.first || 0, f; const high = (r) => 20 + 15 * r.bars.length, tops = () => { let y = 6; return o.rows().map((r) => { const t = y; y += high(r); return t; }); };
  const p = plot(box, alt, (W) => { const R = o.rows(), t = tops(), H = t.at(-1) + high(R.at(-1)) + 40; f = frame(W, H, [0, o.top || 1.05], [0, 1], { yticks: [], left: 8, top: 6, xticks: o.ticks || [0, 0.25, 0.5, 0.75, 1].map((v) => [v, v === 0 ? "0" : pc(v, 0)]), x: o.xlab, y: " " }); return [H, f.s + R.map((r, k) => (k === i ? `<rect x="0" width="${W}" y="${t[k] - 2}" height="${high(r) - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, t[k] + 11, r.words, "start", "ink") + r.bars.map(([v, c], j) => `<rect x="${f.L}" width="${Math.max(1.5, f.X(v) - f.L)}" y="${t[k] + 17 + 14 * j}" height="11" fill="var(--${c})"/>`).join("")).join("") + (o.mark != null ? upright(f, H, f.X(o.mark), "muted") : "")]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { i = Math.min(i, o.rows().length - 1); p.redraw(); say(out, ...o.tell(o.rows()[i], i)); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const y = at(p.svg, e)[1], t = tops(); i = Math.max(0, t.findLastIndex((v) => y >= v)); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, o.rows().length - 1); go(); }); go(); return go;
}
const SCENES = [["desert", "desert"], ["city", "city"], ["farmland", "fields"]];
const middleOf = (v) => { const s = [...v].sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
