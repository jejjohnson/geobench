// ---- what the figures of chapter 28 share: the camera's eye, histograms of leaks, and rates on an axis in powers of ten
const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), p = 0.3989422804 * Math.exp(-0.5 * z * z) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
const bell = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / s;
const kgh = (v) => `${v >= 1000 ? count(Number(v.toPrecision(3))) : v >= 100 ? num(Number(v.toPrecision(3)), 0) : short(v)} kg/h`;
const ends = (r, show = short) => `${show(r[0])} to ${show(r[2])}`;
const rateTicks = (a, b) => range(a, b, 1).map((e) => [e, 10 ** e >= 1e4 ? `${short(10 ** (e - 3))} t` : short(10 ** e)]);
// p(z, u): the chance that the camera sees a leak of ln rate z in wind u
const sees = (eye, z, u) => phi((z - eye.half - eye.power * Math.log(u / 3)) / Math.exp(eye.blur)) / (1 + Math.exp(-eye.ceiling));
// ticks of a histogram whose bins are even in the logarithm, at the given edges
const binTicks = (edges, at) => at.map((v) => [((Math.log(v) - Math.log(edges[0])) / (Math.log(edges[1]) - Math.log(edges[0]))) - 0.5, short(v)]);
// a row for each thing: a range with a dot, and marks beside it. rows: [{words, r: [low, middle, high], colour, mark: value}]
function spans(box, alt, rows, o) {
  let i = o.first ?? 0, f; const high = 40, at = o.log ? lg : (v) => v, p = plot(box, alt, (W) => { const H = rows.length * high + 46; f = frame(W, H, o.x, [0, rows.length], { yticks: [], left: 8, top: 6, xticks: o.ticks, x: o.xlab, y: " " });
    return [H, f.s + o.ticks.map(([v]) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`).join("") + (o.truth == null ? "" : `<line x1="${f.X(at(o.truth))}" x2="${f.X(at(o.truth))}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="4 3"/>`) + rows.map((r, k) => { const y = 6 + k * high + 28, c = r.colour || "f4", X = (v) => f.X(clamp(at(v), o.x[0], o.x[1])); return (k === i ? `<rect x="0" width="${W}" y="${y - 25}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y - 11, r.words, "start", "ink") + (r.r ? `<line x1="${X(r.r[0])}" x2="${X(r.r[2])}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="7" opacity="0.3" stroke-linecap="round"/>` + dot(X(r.r[1]), y, c, 5) : "") + (r.mark == null ? "" : `<line x1="${X(r.mark)}" x2="${X(r.mark)}" y1="${y - 7}" y2="${y + 7}" stroke="var(--ink)" stroke-width="2.5"/>`); }).join("")]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(rows[i], i)); }; p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, rows.length - 1); go(); };
  p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}
