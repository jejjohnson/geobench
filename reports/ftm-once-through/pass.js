// ---- what the figures of chapter 1 share: short numbers, and bars
const round2 = (v) => (v === 0 ? 0 : Number(v.toPrecision(2)));
const said = (v) => (Math.abs(v) >= 1000 ? count(round2(v)) : String(round2(v)).replace("-", "−"));
// bars that grow along an axis in powers of ten, a row each: [words, value, colour, what it says at its end]
function bars(box, alt, o) {
  return plot(box, alt, (W) => { const rows = o.rows(), high = 42, H = rows.length * high + (o.ticks.length ? 48 : 12), f = frame(W, H, o.x, [0, rows.length], { yticks: [], left: 8, top: 6, xticks: o.ticks, x: o.xlab, y: " " });
    return [H, f.s + (o.under ? o.under(f, W, H) : "") + rows.map(([w, v, c, s], k) => { const y = 8 + k * high, x = clamp(f.X(v), f.X(o.x[0]) + 1, W - 8), out = x > W - 110; return text(8, y + 12, w, "start", "ink") + `<rect x="${f.X(o.x[0])}" y="${y + 18}" width="${x - f.X(o.x[0])}" height="14" fill="var(--${c})" opacity="0.85"/>` + (out ? `<text x="${W - 12}" y="${y + 12}" text-anchor="end" class="ink">${s}</text>` : text(x + 6, y + 30, s, "start", "ink")); }).join("")]; });
}
