// ---- what the figures of chapter 3 share: the widths of a plume, and points over two axes
const RURAL = DATA.rural;   // plumax's table of Briggs' curves
const wideOf = (m, x) => { const [a, b, c] = RURAL[m]; return a * x * (1 + b * x) ** c; }, tallOf = (m, x) => { const [, , , a, b, c] = RURAL[m]; return a * x * (1 + b * x) ** c; };
const bellOf = (v, s) => Math.exp(-0.5 * (v / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
const KG = 1 / 3600, PPM = 1e6 / 0.665, PPMM = PPM;   // kg/h in kg/s; kg/m3 of methane in parts per million; kg/m2 in ppm m
// many thin lines or dots over two axes. o: x: [low, high], y, xlog, ylog, xticks, yticks (values, or [value, words]), draw: (X, Y) => svg, height, xlab, ylab, top
function sheet(box, alt, o) {
  const ax = o.xlog ? lg : (v) => v, ay = o.ylog ? lg : (v) => v, id = "s" + Math.random().toString(36).slice(2, 8), held = {};
  const marks = (t, a) => t.map((v) => (Array.isArray(v) ? [a(v[0]), v[1] ?? short(v[0])] : [a(v), short(v)]));
  const p = plot(box, alt, (W) => { const H = o.height || 290, f = frame(W, H, o.x.map(ax), o.y.map(ay), { yticks: [], left: o.left || 44, xticks: marks(o.xticks, ax), x: o.xlab, y: o.ylab }); held.f = f; const X = (v) => f.X(ax(v)), Y = (v) => f.Y(ay(v)); held.X = X; held.Y = Y; return [H, f.s + rules(f, W, marks(o.yticks, ay)) + boxed(id, f, W, H, o.draw(X, Y))]; });
  return { ...p, held };
}
// the point that is closest to the pointer, also by the arrow keys
function pointing(p, points, act) {
  let i = 0; hover(p.svg, (x, y) => { let best = Infinity; points().forEach(([a, b], k) => { const d = Math.hypot(p.held.X(a) - x, p.held.Y(b) - y); if (d < best) { best = d; i = k; } }); act(i); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, points().length - 1); act(i); });
}
