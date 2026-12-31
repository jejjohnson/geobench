// ---- what the figures of chapter 7 share: the GEV of a year with its covariate, a cloud of days, and a map of the cells of Iberia
const both = (b, d = 1) => `${num(b[1], d)} to ${num(b[2], d)}`;
const rangeOf = (values) => { const s = Float64Array.from(values).sort(); return [0.5, 0.05, 0.95].map((q) => quantile(s, q)); };   // median, and the two ends of 90 %
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const signed = (v, d = 1) => (v > 0 ? "+" : "") + num(v, d);
const mix = (c, t) => `color-mix(in oklab, var(--${c}) ${Math.round(100 * clamp(t, 0, 1))}%, var(--panel))`;
const twoWays = (t) => mix(t < 0 ? "f4" : "f1", Math.abs(t));   // blue below zero, orange above
// a map of the cells, rows from south to north; `shade(c)` is the colour of a cell, `ends` the colours and the words of the scale
function chart(parent, alt, M, ends, shade, over = () => "") {
  const ROW = unpack(M.row, Uint8Array), COL = unpack(M.column, Uint8Array), ROWS = Math.max(...ROW) + 1, COLS = Math.max(...COL) + 1, index = new Int16Array(ROWS * COLS).fill(-1), f = {}; ROW.forEach((r, c) => { index[r * COLS + COL[c]] = c; });
  const p = plot(parent, alt, (W) => {
    const wide = Math.min(W, 520), w = wide / COLS, h = w / Math.cos((40 * Math.PI) / 180), T = 40, H = T + ROWS * h + 4, [from, to, low, high, name] = ends(); Object.assign(f, { w, h, x: (c) => (COL[c] + 0.5) * w, y: (c) => T + (ROWS - ROW[c] - 0.5) * h, T });
    let s = text(0, 11, name, "start"); for (let i = 0; i < 40; i++) s += `<rect x="${(i * wide) / 80}" y="17" width="${wide / 80 + 0.5}" height="7" style="fill:${twoWays(from + ((to - from) * i) / 39)}"/>`; s += text(0, 36, low, "start") + text(wide / 2, 36, high, "end");
    for (let c = 0; c < ROW.length; c++) s += `<rect x="${(COL[c] * w).toFixed(1)}" y="${(f.y(c) - h / 2).toFixed(1)}" width="${(w + 0.4).toFixed(1)}" height="${(h + 0.4).toFixed(1)}" shape-rendering="crispEdges" style="fill:${twoWays(shade(c))}"/>`;
    return [H, s + over(f)];
  });
  p.svg.style.cursor = "crosshair"; p.svg.style.touchAction = "manipulation";
  const lat = (c) => M.corner[0] + ROW[c] / 4, lon = (c) => M.corner[1] + COL[c] / 4;
  const onCell = (act) => p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), col = Math.floor(x / f.w), row = ROWS - 1 - Math.floor((y - f.T) / f.h), c = col >= 0 && col < COLS && row >= 0 && row < ROWS ? index[row * COLS + col] : -1; if (c >= 0) act(c); });
  const near = (la, lo) => ROW.reduce((b, _, c) => (Math.hypot(lat(c) - la, lon(c) - lo) < Math.hypot(lat(b) - la, lon(b) - lo) ? c : b), 0);
  return { ...p, f, onCell, near, count: ROW.length, named: (c) => { const [k, d] = Object.entries(M.places).map(([k, [a, b]]) => [k, Math.hypot(lat(c) - a, lon(c) - b)]).sort((a, b) => a[1] - b[1])[0]; return d < 0.13 ? `the cell of ${k[0].toUpperCase()}${k.slice(1)}` : `${num(lat(c), 1)}° N, ${num(Math.abs(lon(c)), 1)}° ${lon(c) < 0 ? "W" : "E"}`; } };
}
const ringed = (f, c) => ["paper", "ink"].map((k, i) => `<circle cx="${f.x(c).toFixed(1)}" cy="${f.y(c).toFixed(1)}" r="6" fill="none" stroke="var(--${k})" stroke-width="${i ? 2.2 : 4.5}"/>`).join("");
