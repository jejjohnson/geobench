// ---- what the figures of chapter 2 share: curves against height, and the law of the wind
const ms = (v, d = 1) => `${num(v, d)} m/s`, LN = Math.log;
const clockOf = (h) => `${String(h).padStart(2, "0")}:00`, hoursOf = range(0, 23, 1), hourTicks = [0, 6, 12, 18].map((h) => [h, clockOf(h)]);
// the integral of the correction for heat, as geophysix has it
const psi = (s) => { if (s >= 0) return -5 * s; const q = (1 - 16 * s) ** 0.25; return 2 * LN((1 + q) / 2) + LN((1 + q * q) / 2) - 2 * Math.atan(q) + Math.PI / 2; };
// curves against height, which goes up. o: z, zrows [[height, words]], x: [low, high], xticks, xlab, ylab, log, lines: () => [{v, colour, dash, lo, hi}], tell: (i) => [...], keys, first, more: (f, W, H) => svg
function tower(box, alt, o) {
  const a = o.log ? lg : (v) => v, Z = o.z.map(a), id = "t" + Math.random().toString(36).slice(2, 8); let i = o.first ?? 0, f;
  const p = plot(box, alt, (W) => { const H = o.height || 300; f = frame(W, H, o.x, o.y ? o.y.map(a) : [Z[0], Z.at(-1)], { yticks: [], left: o.left || 46, top: 26, xticks: o.xticks, x: o.xlab, y: o.ylab || "height, m" }); const py = Z.map(f.Y);
    const one = (l) => { const at = Z.map((_, k) => k).filter((k) => l.v[k] != null), ys = at.map((k) => py[k]), q = (v) => at.map((k) => f.X(v[k])); return (l.lo ? `<path d="${path([...q(l.lo), ...q(l.hi).reverse()], [...ys, ...[...ys].reverse()])}Z" fill="var(--${l.colour})" opacity="0.14"/>` : "") + line(path(q(l.v), ys), l.colour, 2.3, l.dash ? 'stroke-dasharray="5 4"' : "") + (l.v[i] == null ? "" : dot(f.X(l.v[i]), py[i], l.colour, 4)); };
    return [H, f.s + rules(f, W, o.zrows.map(([v, w]) => [a(v), w])) + `<line x1="${f.L}" x2="${W - f.R}" y1="${py[i]}" y2="${py[i]}" stroke="var(--muted)" stroke-dasharray="4 3"/>` + boxed(id, f, W, H, (o.more ? o.more(f, W, H) : "") + o.lines().map(one).join(""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(i)); };
  hover(p.svg, (_, y) => { i = nearest(Z, f.up(y)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Z.length - 1); go(); }); go(); return go;
}
// points over two axes in powers of ten, with a pointer. o: points [[x, y]], range: [low, high], ticks, colour, xlab, ylab, tell
function cloud(box, alt, o) {
  let i = o.first || 0, f; const P = o.points, [a, b] = o.range.map(lg);
  const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [a, b], [a, b], { yticks: [], left: 46, xticks: shown(o.ticks), x: o.xlab, y: o.ylab }); const edge = [1, -1].map((s) => line(path([f.X(a), f.X(b)], [f.Y(a + s * lg(o.times)), f.Y(b + s * lg(o.times))]), "muted", 1, 'stroke-dasharray="3 4"')).join(""), id = "q" + Math.random().toString(36).slice(2, 8), xy = ([x, y]) => [f.X(lg(x)), f.Y(lg(y))];
    return [H, f.s + rules(f, W, shown(o.ticks)) + boxed(id, f, W, H, line(path([f.X(a), f.X(b)], [f.Y(a), f.Y(b)]), "ink", 1.6, 'stroke-dasharray="5 4"') + edge + P.map((q) => { const [x, y] = xy(q); return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.6" fill="var(--${o.colour})" opacity="0.5"/>`; }).join("") + dot(...xy(P[i]), "ink", 4.5))]; });
  key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(P[i])); };
  hover(p.svg, (x, y) => { let best = Infinity; P.forEach((q, k) => { const d = Math.hypot(f.X(lg(q[0])) - x, f.Y(lg(q[1])) - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}
