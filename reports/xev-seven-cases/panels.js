// ---- what the figures of chapter 24 share
const pc = (v, d = 0) => `${num(100 * v, d)} %`;
const short = (v) => count(+v.toPrecision(2));
const long = (v) => (v == null || v > 1e8 ? "over 100 million" : v > 1e6 ? `${num(v / 1e6, v < 1e7 ? 1 : 0)} million` : v < 20 ? num(v, 1) : short(v));   // a return period
const span = (q, words = long) => `${words(q[1])} to ${words(q[2])}`;
const lg = (v) => Math.log10(Math.max(v ?? 1e9, 1e-12));
const POWER = ["1", "10", "100", "1,000", "10,000", "100,000", "a million", "10 million", "100 million"], powers = (a, b, step = 1) => range(a, b, step).map((k) => [k, POWER[k]]);
const across = (f, W, y, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(y).toFixed(1)}" y2="${f.Y(y).toFixed(1)}" stroke="var(--${colour})" stroke-width="1.4" ${more}/>`;
const bar = (f, x, w, v, colour, o = 1, from = 0) => `<rect x="${x.toFixed(1)}" y="${Math.min(f.Y(v), f.Y(from)).toFixed(1)}" width="${Math.max(w, 0.6).toFixed(1)}" height="${Math.abs(f.Y(from) - f.Y(v)).toFixed(1)}" fill="var(--${colour})" opacity="${o}"/>`;
// rows with a name, a middle and a range on one scale: [name, [middle, low, high], colour]
function rows(parent, alt, entries, o) {   // `o` is read at each drawing: { scale, low, high, ticks, words, mark }
  return plot(parent, alt, (W) => { const { scale = (v) => v, low, high, ticks, words, mark = () => null } = o, E = entries(), h = 38, L = 6, R = 14, T = 4, H = T + E.length * h + 36, X = (v) => L + clamp((scale(v) - scale(low)) / (scale(high) - scale(low)), 0, 1) * (W - L - R); let s = ticks.map(([v, w], n) => `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - 32}" stroke="var(--rule)"/>` + text(X(v), H - 19, w, n ? (n === ticks.length - 1 ? "end" : "middle") : "start")).join("") + text(W / 2, H - 3, words); const m = mark(); if (m != null) s += `<line x1="${X(m)}" x2="${X(m)}" y1="${T}" y2="${H - 32}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    E.forEach(([name, q, colour], n) => { const y = T + n * h; s += text(L, y + 13, name, "start", "ink"); if (q.length > 1) s += `<line x1="${X(q[1]).toFixed(1)}" x2="${X(q[2]).toFixed(1)}" y1="${y + 25}" y2="${y + 25}" stroke="var(--${colour})" stroke-width="5" opacity="0.35" stroke-linecap="round"/>`; s += dot(X(q[0]), y + 25, colour, 5); }); return [H, s]; });
}
