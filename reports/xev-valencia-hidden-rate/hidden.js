// ---- wet days and their hidden rate: the record in ink, the season f3, a Hawkes process f4, the hidden rate f1
const pct = (v, d = 0) => `${num(100 * v, d)} %`;
// the rain of some weeks as bars on top of a plot: returns the markup and the width of a day
function rainBars(w, f, W, cut) {
  const big = Math.max(40, ...w.rain.map((v) => v ?? 0)), up = (v) => cut - 4 - (v / big) * (cut - 24), wide = Math.max(1, f.X(1) - f.X(0) - 0.6); let s = `<line x1="${f.L}" x2="${W - f.R}" y1="${up(DATA.wet).toFixed(1)}" y2="${up(DATA.wet).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + text(f.L - 6, up(DATA.wet) + 4, String(DATA.wet), "end") + text(f.L - 6, up(big) + 6, num(big, 0), "end");
  w.rain.forEach((v, d) => { if (v) s += `<rect x="${f.X(d).toFixed(1)}" y="${up(v).toFixed(1)}" width="${wide.toFixed(1)}" height="${(cut - 4 - up(v)).toFixed(1)}" fill="var(--ink)" opacity="${v >= DATA.wet ? 1 : 0.35}"/>`; }); return [s, wide];
}
const monthTicks = (w, f, W, H) => w.rain.map((_, d) => { const t = dateOf(w.start, d); return t.getUTCDate() === 1 ? text(Math.min(f.X(d), W - 14), H - 16, MONTH[t.getUTCMonth()]) : ""; }).join("");
