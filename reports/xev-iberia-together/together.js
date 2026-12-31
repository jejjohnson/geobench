// ---- what the figures of chapter 14 share
const KINDS = [["heat", "Hot days"], ["rain", "Wet days"]], per100 = (v, d = 0) => `${num(100 * v, d)} %`;
const classWords = (bins) => bins.slice(1).map((b, i) => (i ? `${bins[i]} to ${b} km` : `up to ${b} km`));
const HUES = ["f1", "f2", "f3", "f4", "ink", "muted"];
const oddsAxis = (q) => -Math.log10(1 - q);   // a level by how rare it is: 1 day in 10, in 100, in 1000
const LEVELTICKS = [[0.8, "5"], [0.9, "10"], [0.95, "20"], [0.98, "50"], [0.99, "100"], [0.995, "200"], [0.998, "500"], [0.999, "1000"], [0.9999, "10,000"]];
const levelTicks = (lo, hi) => LEVELTICKS.filter(([q]) => q >= lo - 1e-9 && q <= hi + 1e-9).map(([q, s]) => [oddsAxis(q), s]);
const percentTicks = [0, 0.2, 0.4, 0.6, 0.8, 1];
// `frame` with words of our own on the vertical axis
function board(W, H, xr, yr, o) { const f = frame(W, H, xr, yr, { ...o, yticks: [] }); f.s = o.yticks.filter((v) => v >= yr[0] - 1e-9 && v <= yr[1] + 1e-9).map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, o.ytext(v), "end")).join("") + f.s; return f; }
const inPercent = (v) => num(100 * v, 0);
const nearest = (xs, v) => xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0);
const sweep = (p, get, xs, move) => { hover(p.svg, (x) => move(nearest(xs, get().back(x))), () => {}); };
