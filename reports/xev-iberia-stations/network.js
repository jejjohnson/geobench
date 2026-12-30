// ---- what the figures of chapter 12 share: the map of the stations, and the return levels of one of them
const NAMES = DATA.names, S = NAMES.length, FIRST = DATA.first, mm = (v, d = 0) => `${num(v, d)} mm`;
const one = (name) => Math.max(0, NAMES.indexOf(name));
const LAND = { row: unpack(DATA.map.row, Uint8Array), column: unpack(DATA.map.column, Uint8Array) }, COLS = Math.ceil((Math.max(...DATA.lon) - DATA.map.corner[1]) * 4) + 3, ROWS = Math.max(...LAND.row) + 2;
// the land in grey, and a dot for each station: `look(i)` is its colour, its radius and whether it is picked; `bar` the colours and the words of the scale
function stationMap(parent, alt, look, bar, small = false) {
  const spots = [], p = plot(parent, alt, (W) => {
    const wide = Math.min(W, small ? 330 : 520), w = wide / COLS, h = w / Math.cos((40 * Math.PI) / 180), T = bar ? 40 : 4, H = T + ROWS * h + 4, y = (row) => T + (ROWS - 0.5 - row) * h; let s = "";
    if (bar) { const [from, to, low, high, name] = bar(); s += text(0, 11, name, "start"); for (let i = 0; i < 40; i++) s += `<rect x="${(i * wide) / 80}" y="17" width="${wide / 80 + 0.5}" height="7" style="fill:${twoWays(from + ((to - from) * i) / 39)}"/>`; s += text(0, 36, low, "start") + text(wide / 2, 36, high, "end"); }
    LAND.row.forEach((r, c) => { s += `<rect x="${(LAND.column[c] * w).toFixed(1)}" y="${(y(r) - h / 2).toFixed(1)}" width="${(w + 0.4).toFixed(1)}" height="${(h + 0.4).toFixed(1)}" shape-rendering="crispEdges" fill="var(--panel)"/>`; });
    const order = NAMES.map((_, i) => i).sort((a, b) => !!look(a).picked - !!look(b).picked);
    for (const i of order) { const q = look(i), x = ((DATA.lon[i] - DATA.map.corner[1]) * 4 + 0.5) * w, z = y((DATA.lat[i] - DATA.map.corner[0]) * 4); spots[i] = [x, z]; s += `<circle cx="${x.toFixed(1)}" cy="${z.toFixed(1)}" r="${(q.picked ? 1.35 : 1) * (q.r ?? (W < 480 || small ? 4.4 : 6))}" style="fill:${q.colour}" stroke="var(--ink)" stroke-width="${q.picked ? 2.4 : 0.5}"/>`; }
    return [H, s];
  });
  p.svg.style.touchAction = "manipulation";
  p.pick = (act) => { p.svg.style.cursor = "crosshair"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), away = spots.map(([a, b]) => Math.hypot(a - x, b - y)); act(away.indexOf(Math.min(...away))); }); };
  return p;
}
const topsOf = (i) => { const out = []; for (let t = 0; t < DATA.span; t++) { const v = YEARLY[i * DATA.span + t]; if (v >= 0) out.push(v / 10); } return out; };
// return levels: `rows` is a list of [values of a station by period, colour, opacity of the band]
function levels(parent, alt, rows, tops) {
  return plot(parent, alt, (W) => {
    const H = 310, all = rows(), dots = tops(), high = Math.max(...dots, ...all.map(([c]) => c.at(-1)[2])), step = high > 300 ? 100 : high > 120 ? 50 : 20, xs = DATA.periods.map(flat), f = frame(W, H, [flat(1.05), flat(DATA.periods.at(-1)) + 0.1], [0, high * 1.05], { yticks: range(0, Math.floor(high / step) * step, step), xticks: yearTicks(W, DATA.periods.at(-1)), x: "return period, years", y: "wettest day of the year, mm" });
    return [H, f.s + inBox("lv", f, W, H, all.map(([c, colour, o]) => band(f, xs, c, colour, o)).join("") + ranked(dots).map(([x, v]) => dot(f.X(x), f.Y(v), "ink", 2.8)).join("") + all.map(([c, colour]) => middle(f, xs, c, colour)).join(""))];
  });
}
