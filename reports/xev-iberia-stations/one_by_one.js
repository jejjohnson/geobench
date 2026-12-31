// ---- tutorial 12.1: a GEV at every station by itself, and how much of the map is noise
const MONTHLY = unpack(DATA.months, Int16Array), SPAN = DATA.span, YEARLY = Int16Array.from({ length: S * SPAN }, (_, k) => Math.max(...MONTHLY.subarray(12 * k, 12 * k + 12)));
const WORDS = { location: ["Location μ", "mm", 0], relative: ["Spread σ/μ", "", 2], shape: ["Shape ξ", "", 2], level: [`${DATA.period}-year level`, "mm", 0] };
const said = (k, v) => (k === "shape" || k === "relative" ? num(v, 2) : mm(v)), OPTIONS = Object.entries(WORDS).map(([k, v]) => [k, v[0]]);
const scaleOf = (values, middle) => { const far = Math.max(...values.map((v) => Math.abs(v - middle))); return (v) => (v - middle) / far; };
const inLog = (k) => (k === "shape" ? (v) => v : Math.log), outLog = (k) => (k === "shape" ? (v) => v : Math.exp);
const colours = (k, values) => { const g = inLog(k), v = values.map(g), sorted = [...v].sort((a, b) => a - b), mid = quantile(sorted, 0.5), far = Math.max(...v.map((q) => Math.abs(q - mid))); return { of: (q) => twoWays((g(q) - mid) / far), low: outLog(k)(mid - far), high: outLog(k)(mid + far) }; };

// ---- the stations, and the record of one
function record(box, alt) {
  let s = one(DATA.start), year = null, f; const most = SPAN;
  const map = stationMap(box, alt, (i) => ({ colour: "var(--f4)", r: 2.2 + (3.8 * DATA.count[i]) / most, picked: i === s }));
  const best = () => { let b = 0; for (let t = 0; t < SPAN; t++) if (YEARLY[s * SPAN + t] > YEARLY[s * SPAN + b]) b = t; return FIRST + b; };
  const p = plot(box, "The wettest day of each month in grey, and of each year highlighted, at the station that is picked", (W) => {
    const mine = topsOf(s), high = Math.max(...mine) * 1.06, step = high > 220 ? 100 : high > 90 ? 50 : 20, H = 290; f = frame(W, H, [FIRST - 1, FIRST + SPAN + 0.5], [0, high], { yticks: range(0, Math.floor(high / step) * step, step), xticks: yearAxis(FIRST, FIRST + SPAN - 1, W), x: "year", y: "wettest day, mm" }); let d = "", tops = "";
    for (let t = 0; t < SPAN; t++) { if (YEARLY[s * SPAN + t] < 0) continue; const m = MONTHLY.subarray(12 * (s * SPAN + t), 12 * (s * SPAN + t) + 12), top = m.indexOf(YEARLY[s * SPAN + t]); m.forEach((v, k) => { const x = f.X(FIRST + t + (k + 0.5) / 12), y = f.Y(v / 10); if (k === top) tops += dot(x, y, FIRST + t === year ? "f1" : "ink", FIRST + t === year ? 6 : 3.2); else d += `M${x.toFixed(1)} ${y.toFixed(1)}h0`; }); }
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>` + tops];
  });
  const out = quiet(box); key(box, [["muted", "wettest day of a month", "dot"], ["ink", "wettest day of the year", "dot"]]);
  const go = () => { map.redraw(); p.redraw(); const v = YEARLY[s * SPAN + year - FIRST]; say(out, [NAMES[s]], `, ${DATA.count[s]} whole years. `, v < 0 ? `${year} isn't one of them.` : `In ${year}, ${mm(v / 10)} on the wettest day.`); };
  map.pick((i) => { s = i; year = best(); go(); }); const move = (y) => { year = clamp(y, FIRST, FIRST + SPAN - 1); go(); }; hover(p.svg, (x) => move(Math.floor(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); year = best(); go();
}

// ---- the maps, and how unsure each dot is
function maps(box, alt) {
  let k = "shape", s = one(DATA.start), c, order, f; const show = choose(box, OPTIONS, k, (v) => { k = v; go(); });
  const map = stationMap(box, alt, (i) => ({ colour: c.of(DATA.ranges[k][i][0]), picked: i === s }), () => [-1, 1, said(k, c.low), said(k, c.high), WORDS[k][0]]);
  const p = plot(box, "All stations in order, with the 90 percent range of each one", (W) => {
    const H = 260, g = inLog(k), R = DATA.ranges[k], lo = Math.min(...R.map((q) => g(q[1]))), hi = Math.max(...R.map((q) => g(q[2]))), marks = { location: [20, 50, 100], relative: [0.2, 0.3, 0.5, 0.8], shape: [-0.4, -0.2, 0, 0.2, 0.4], level: [50, 100, 200, 500] }[k]; f = frame(W, H, [-1, S], [lo, hi], { yticks: [], xticks: [], x: "stations, from the lowest to the highest", y: `${WORDS[k][0]}${WORDS[k][1] ? ", " + WORDS[k][1] : ""}, with 90 % ranges` }); let d = f.s;
    for (const m of marks) if (g(m) > lo && g(m) < hi) d += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(g(m))}" y2="${f.Y(g(m))}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(g(m)) + 4, k === "shape" ? num(m, 1) : String(m), "end");
    order.forEach((i, j) => { const q = R[i], now = i === s, x = f.X(j).toFixed(1); d += `<line x1="${x}" x2="${x}" y1="${f.Y(g(q[1])).toFixed(1)}" y2="${f.Y(g(q[2])).toFixed(1)}" stroke="var(--${now ? "f1" : "f4"})" stroke-width="${now ? 3 : 1.4}" opacity="${now ? 1 : 0.45}"/>` + dot(f.X(j), f.Y(g(q[0])), now ? "f1" : "ink", now ? 5.5 : 2.4); });
    return [H, d];
  });
  const out = quiet(box); key(box, [["f4", "low", "dot"], ["f1", "high", "dot"], ["ink", "middle of a station's posterior", "dot"]]);
  const go = () => { const R = DATA.ranges[k]; c = colours(k, R.map((q) => q[0])); order = R.map((_, i) => i).sort((a, b) => R[a][0] - R[b][0]); map.redraw(); p.redraw(); const q = R[s], clear = R.filter((r) => r[1] > q[2] || r[2] < q[1]).length; say(out, `${NAMES[s]}: `, [said(k, q[0])], ` (${k === "shape" || k === "relative" ? both(q, 2) : both(q, 0) + " mm"}). Its range overlaps with that of ${S - 1 - clear} of the other ${S - 1} stations.`); };
  map.pick((i) => { s = i; go(); }); hover(p.svg, (x) => { s = order[clamp(Math.round(f.back(x)), 0, S - 1)]; go(); }, () => {}); show();
}

// ---- which map is real?
function which(box, alt) {
  const W4 = DATA.worlds, place = DATA.place, all = [...W4.fake]; all.splice(place, 0, W4.real); const far = Math.max(...all.flat().map((v) => Math.abs(v - W4.same))); let told = null;
  const grid = make("div", box, "row"); grid.style.cssText = "display:grid;grid-template-columns:1fr 1fr;gap:4px 12px"; const cells = all.map((v, j) => { const e = make("div", grid); const b = button(e, `Map ${"ABCD"[j]}`, () => { told = j; go(); }); stationMap(e, j ? `Map ${"ABCD"[j]} of the shape` : alt, (i) => ({ colour: twoWays((v[i] - W4.same) / far), r: 3.4 }), null, true); return b; });
  const out = quiet(box); key(box, [["f4", `lighter tail, down to ${num(W4.same - far, 2)}`, "dot"], ["f1", `heavier tail, up to ${num(W4.same + far, 2)}`, "dot"]]);
  const go = () => { cells.forEach((b, j) => { b.setAttribute("aria-pressed", String(j === told)); b.textContent = `Map ${"ABCD"[j]}` + (told === null ? "" : j === place ? ": Spain" : ": made up"); }); told === null ? say(out, "One of these is Spain. In the other three, every station has the same shape. Tap the one that you think is real.") : say(out, [told === place ? "Yes." : `No, it's map ${"ABCD"[place]}.`], ` In the other three, the shape is ${num(W4.same, 1)} everywhere, and all that you see there is luck.`); };
  go();
}

// ---- the same station, from two halves of its years
function halves(box, alt) {
  let k = "shape", s = -1, f; const show = choose(box, OPTIONS, k, (v) => { k = v; s = -1; go(); });
  const p = plot(box, alt, (W) => {
    const g = inLog(k), Q = DATA.halves[k].map((q) => q.map(g)), all = Q.flat(), lo = Math.min(...all), hi = Math.max(...all), e = 0.04 * (hi - lo), size = Math.min(W, 420), marks = { location: [20, 30, 50, 80], relative: [0.2, 0.3, 0.5, 0.8], shape: [-0.2, 0, 0.2], level: [50, 100, 200, 400] }[k].filter((m) => g(m) > lo && g(m) < hi), words = (m) => (k === "shape" ? num(m, 1) : String(m));
    f = frame(size, size, [lo - e, hi + e], [lo - e, hi + e], { yticks: [], xticks: marks.map((m) => [g(m), words(m)]), x: "from one half of the years", y: "from the other half" }); let d = f.s; for (const m of marks) d += `<line x1="${f.L}" x2="${size - f.R}" y1="${f.Y(g(m))}" y2="${f.Y(g(m))}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(g(m)) + 4, words(m), "end");
    d += `<line x1="${f.X(lo)}" y1="${f.Y(lo)}" x2="${f.X(hi)}" y2="${f.Y(hi)}" stroke="var(--ink)" stroke-dasharray="4 3"/>`; Q.forEach(([a, b], i) => { if (i !== s) d += dot(f.X(a), f.Y(b), "f4", 4.4); }); if (s >= 0) d += dot(f.X(Q[s][0]), f.Y(Q[s][1]), "f1", 7); p.spots = Q.map(([a, b]) => [f.X(a), f.Y(b)]); return [size, d];
  });
  const out = quiet(box), go = () => { p.redraw(); const q = DATA.halves[k][s]; say(out, "Correlation of the two halves: ", [num(DATA.alike.shown[k], 2)], ". ", ...(s < 0 ? ["Point at a station."] : [`${NAMES[s]}: ${said(k, q[0])} from one half, and ${said(k, q[1])} from the other.`])); };
  key(box, [["f4", "a station", "dot"], ["ink", "the same from both halves (dashed)"]]); hover(p.svg, (x, y) => { const a = p.spots.map(([u, v]) => Math.hypot(u - x, v - y)); s = a.indexOf(Math.min(...a)); go(); }, () => {}); show();
}

// ---- two stations
function pair(box, alt) {
  let two = DATA.pair.map(one); const map = stationMap(box, alt, (i) => ({ colour: i === two[0] ? "var(--f1)" : i === two[1] ? "var(--f4)" : "var(--paper)", picked: two.includes(i) }));
  const apart = ([a, b]) => { const r = Math.PI / 180, h = Math.sin(((DATA.lat[a] - DATA.lat[b]) * r) / 2) ** 2 + Math.cos(DATA.lat[a] * r) * Math.cos(DATA.lat[b] * r) * Math.sin(((DATA.lon[a] - DATA.lon[b]) * r) / 2) ** 2; return 2 * 6371 * Math.asin(Math.sqrt(h)); };
  const p = levels(box, "Return levels of the two picked stations, with their 90 percent ranges", () => [[DATA.curves[two[1]], "f4", 0.22], [DATA.curves[two[0]], "f1", 0.22]], () => topsOf(two[0])), out = quiet(box); key(box, [["f1", "the station that you picked last"], ["f4", "the one before"], ["ink", "years of the last one", "dot"]]);
  const go = () => { map.redraw(); p.redraw(); const j = DATA.periods.indexOf(DATA.period), [a, b] = two.map((i) => DATA.curves[i][j]); say(out, `${DATA.period}-year level: `, [`${NAMES[two[0]]} ${mm(a[0])}`], ` (${both(a, 0)}), `, [`${NAMES[two[1]]} ${mm(b[0])}`], ` (${both(b, 0)}). They're ${num(apart(two), 0)} km apart.`); };
  map.pick((i) => { if (i !== two[0]) two = [i, two[0]]; go(); }); go();
}

const FIGURES = { record, maps, which, halves, pair };
