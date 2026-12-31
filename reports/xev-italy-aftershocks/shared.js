// ---- what the figures of both pages share: the window as a map, in km east and north of its centre
const Q = DATA.quakes, NQ = Q.t.length, WX = DATA.window[0], WY = DATA.window[1], dayZero = Date.parse(DATA.start + "T00:00Z");
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], dateOf = (t) => new Date(dayZero + t * 864e5), dayWords = (t) => { const d = dateOf(t); return `${d.getUTCDate()} ${MONTH[d.getUTCMonth()]}`; }, two = (v) => String(v).padStart(2, "0"), hourWords = (t) => { const d = dateOf(t); return `${dayWords(t)}, ${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`; };
const everyMonths = (step) => { const out = [], first = dateOf(0); for (let k = 1; k < 13; k += step) { const d = new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth() + k, 1)); out.push([(d - dayZero) / 864e5, MONTH[d.getUTCMonth()]]); } return out; };
const pct = (v, d = 0) => `${num(100 * v, d)} %`, chance = (v) => (v < 0.001 ? "less than 0.1 %" : v > 0.995 ? "more than 99 %" : pct(v, v < 0.1 ? 1 : 0)), radius = (m) => 1.7 + 0.55 * (m - 3) ** 1.75;
const rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const halo = 'style="paint-order: stroke; stroke: var(--paper); stroke-width: 4px"', label = (x, y, s, anchor = "start") => text(x, y, s, anchor, "ink").replace("<text", `<text ${halo}`);
const circle = (x, y, r, colour, o = 1, edge = "var(--paper)") => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" fill="var(--${colour})" fill-opacity="${o.toFixed(2)}" stroke="${edge}" stroke-width="0.5"/>`;
const uniform = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
// a map of the window: `inside(m)` draws with m.X, m.Y and m.k, the pixels of a km
function country(parent, alt, inside, towns = true) {
  return plot(parent, alt, (W) => {
    const k = Math.min(W, 420) / (WX[1] - WX[0]), H = k * (WY[1] - WY[0]), left = (W - k * (WX[1] - WX[0])) / 2, X = (x) => left + (x - WX[0]) * k, Y = (y) => (WY[1] - y) * k, m = { X, Y, k };
    const names = towns ? Object.entries(DATA.towns).map(([n, [x, y]]) => `<rect x="${(X(x) - 3).toFixed(1)}" y="${(Y(y) - 3).toFixed(1)}" width="6" height="6" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.6"/>` + label(X(x) - 7, Y(y) + 4, n, "end")).join("") : "";
    const scale = `<path d="M${X(WX[1] - 23)} ${H - 12}H${X(WX[1] - 3)}" stroke="var(--ink)" stroke-width="2"/>` + label(X(WX[1] - 13), H - 18, "20 km", "middle") + label(X(WX[0]) + 8, 18, "N ↑");
    return [H, `<defs><clipPath id="w"><rect x="${left}" y="0" width="${k * (WX[1] - WX[0])}" height="${H}"/></clipPath></defs><rect x="${left}" y="0" width="${k * (WX[1] - WX[0])}" height="${H}" fill="var(--panel)" opacity="0.55"/><g clip-path="url(#w)">${inside(m)}</g>` + names + scale];
  });
}
// cells of a map: values [east][north], and the colour and the strength of each
const tiles = (m, V, tint) => { const a = (WX[1] - WX[0]) / V.length, b = (WY[1] - WY[0]) / V[0].length; let s = ""; V.forEach((col, i) => col.forEach((v, j) => { const [c, o] = tint(v); if (o > 0.015) s += `<rect x="${m.X(WX[0] + i * a).toFixed(1)}" y="${m.Y(WY[0] + (j + 1) * b).toFixed(1)}" width="${(a * m.k + 0.3).toFixed(1)}" height="${(b * m.k + 0.3).toFixed(1)}" fill="var(--${c})" fill-opacity="${Math.min(1, o).toFixed(2)}"/>`; })); return s; };
const cellAt = (m, V, px, py) => { const i = Math.floor(((px - m.X(WX[0])) / m.k / (WX[1] - WX[0])) * V.length), j = Math.floor(((m.Y(WY[0]) - py) / m.k / (WY[1] - WY[0])) * V[0].length); return i >= 0 && j >= 0 && i < V.length && j < V[0].length ? [i, j] : null; };
