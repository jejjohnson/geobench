// ---- tutorial 23.3: return levels from a reanalysis
const PER = DATA.periods, CURVES = field(DATA.curves, 10, Uint16Array), levelAt = (c, t, q) => CURVES[(c * PER.length + t) * 3 + q], inMm = inLogs(50, 250);

// ---- the map and the curve of a cell
function levels(box, alt) {
  let view = 0, t = PER.indexOf(DATA.show), c, f; const VIEW = [[0, "Middle"], [1, "Low end"], [2, "High end"], [3, "How unsure"]];
  const when = choose(box, PER.map((T, i) => [i, T]).filter(([, T]) => [10, 50, 100, 500].includes(T)).map(([i, T]) => [i, `${T} years`]), t, (k) => { t = +k; go(); }), show = choose(box, VIEW, 0, (k) => { view = +k; go(); }), wide = (i) => levelAt(i, t, 2) / levelAt(i, t, 1);
  const map = chart(box, alt, DATA.map, () => (view < 3 ? [-1, 1, "50 mm", "250 mm", `wettest day in ${PER[t]} years`] : [-1, 1, "× 1", "× 2.5", "high end over low end"]), (i) => clamp(view < 3 ? inMm(levelAt(i, t, view)) : onLine(1, 2.5)(wide(i)), -1, 1), (g) => ringed(g, c));
  const p = plot(box, "Return levels of the picked cell with their 90 % range", (W) => { const X = (T) => Math.log10(T), rows = PER.map((_, k) => [0, 1, 2].map((q) => levelAt(c, k, q))), high = rows.at(-1)[2] * 1.05, step = high > 260 ? 100 : 50, H = 210; f = frame(W, H, [X(2), X(500)], [0, high], { yticks: range(0, Math.floor(high / step) * step, step), xticks: PER.filter((T) => ![20, 200].includes(T)).map((T) => [X(T), T]), x: "return period, years", y: "wettest day, mm" }); return [H, f.s + band(f, PER.map(X), rows, "f1") + line(path(PER.map((T) => f.X(X(T))), rows.map((r) => f.Y(r[0]))), "f1", 2.2) + dot(f.X(X(PER[t])), f.Y(rows[t][0]), "f1", 5)]; });
  const out = quiet(box), go = () => { map.redraw(); p.redraw(); say(out, `In ${map.named(c)} the wettest day in ${PER[t]} years has `, [mm(levelAt(c, t, 0))], ` (${num(levelAt(c, t, 1), 0)} to ${num(levelAt(c, t, 2), 0)}).`); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.5, -0.5); when(); show();
}

// ---- how much a mean over a region is worth
function regions(box, alt) {
  const R = [...DATA.regions.map((r) => ({ ...r, name: `${r.side} × ${r.side}` })), { name: "Iberia", alone: DATA.whole.alone[2] / DATA.whole.alone[1], together: DATA.whole.together[2] / DATA.whole.together[1] }]; let i = R.length - 1, f; const W0 = (v) => 100 * (v - 1);
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-0.4, R.length - 0.6], [0, 26], { yticks: [0, 5, 10, 15, 20, 25], digits: 0, xticks: R.map((r, k) => [k, W < 480 && r.side > 9 ? "15" : r.name]), x: "cells in the region", y: "high end above the low end, %" }); const one = (k, colour) => line(path(R.map((_, n) => f.X(n)), R.map((r) => f.Y(W0(r[k])))), colour, 2) + R.map((r, n) => dot(f.X(n), f.Y(W0(r[k])), colour, n === i ? 6 : 4)).join(""); return [H, f.s + one("alone", "f4") + one("together", "f1")]; });
  key(box, [["f4", "each cell draws for itself", "dot"], ["f1", "all cells draw the same years", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; r.side ? say(out, `Regions of ${r.name} cells: the high end is `, [`${num(W0(r.together), 0)} %`], ` above the low end if the cells move together, and ${num(W0(r.alone), 0)} % if they don't.`) : say(out, `The mean over all of Iberia is ${num(DATA.whole.together[0], 1)} mm: `, [`${num(DATA.whole.together[1], 1)} to ${num(DATA.whole.together[2], 1)}`], ` if the cells move together, and ${num(DATA.whole.alone[1], 1)} to ${num(DATA.whole.alone[2], 1)} if they don't.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, R.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

// ---- the map of the gauges next to it
function beside(box, alt) {
  let k = "ours", c; const A = field(DATA.ours, 10, Uint16Array), B = field(DATA.theirs, 10, Uint16Array);
  const show = choose(box, [["ours", "ERA5"], ["theirs", "Gauges"], ["ratio", "ERA5 / gauges"]], k, (v) => { k = v; go(); });
  const map = chart(box, alt, DATA.other, () => (k === "ratio" ? [-1, 1, "× 0.4", "× 1", "100-year level of ERA5 over that of the gauges"] : [-1, 1, "50 mm", "250 mm", "wettest day in 100 years"]), (i) => clamp(k === "ratio" ? onLine(0.4, 1)(A[i] / B[i]) : inMm((k === "ours" ? A : B)[i]), -1, 1), (g) => ringed(g, c));
  const out = quiet(box), go = () => { map.redraw(); say(out, `In ${map.named(c)} ERA5 says ${mm(A[c])} and the gauges ${mm(B[c])}. That's `, [`${num((100 * A[c]) / B[c], 0)} %`], "."); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.375, -0.375); show();
}

// ---- the share of years above the lines of the map
function passed(box, alt) {
  plot(box, alt, (W) => { const H = 230, P = DATA.passed, f = frame(W, H, [-0.5, 1.5], [0, 42], { yticks: [0, 10, 20, 30, 40], digits: 0, xticks: [[0, "1-in-10 height"], [1, "1-in-100 height"]], x: "the line on the map of ERA5", y: "years above it, %" }), w = f.X(0.26) - f.X(0); return [H, f.s + [0, 1].map((i) => bars(f, f.X(i) - 1.55 * w, w, 100 * P.cells[i], "f4") + bars(f, f.X(i) - 0.5 * w, w, 100 * P.gauges[i], "f1") + bars(f, f.X(i) + 0.55 * w, w, [10, 1][i], "muted", 0.5) + text(f.X(i) - 1.05 * w, f.Y(100 * P.cells[i]) - 5, num(100 * P.cells[i], 1), "middle") + text(f.X(i), f.Y(100 * P.gauges[i]) - 5, num(100 * P.gauges[i], 1), "middle") + text(f.X(i) + 1.05 * w, f.Y([10, 1][i]) - 5, [10, 1][i], "middle")).join("")]; });
  key(box, [["f4", "hidden years of the cells", "band"], ["f1", "years of 706 gauges", "band"], ["muted", "as it should be", "band"]]);
}

// ---- does the cell keep its distance to the station?
function drift(box, alt) {
  let k = "rain", i = 0, f; const show = choose(box, [["rain", "Wettest day"], ["heat", "Hottest day"]], k, (v) => { k = v; i = DATA.drift[k].periods.findIndex((q) => q); go(); }), S = DATA.starts, name = (n) => (n === S.length - 1 ? "2020–2025" : `${S[n]}s`);
  const p = plot(box, alt, (W) => { const P = DATA.drift[k].periods, rain = k === "rain", H = 240; f = frame(W, H, [-0.5, S.length - 0.5], rain ? [0.5, 0.85] : [-3, 0], { yticks: rain ? [0.5, 0.6, 0.7, 0.8] : [-3, -2, -1, 0], digits: rain ? 1 : 0, xticks: S.map((s, n) => [n, W < 480 ? `’${String(s).slice(2)}` : `${s}s`]), x: "decade", y: rain ? "cell / station" : "cell − station, °C" }); return [H, f.s + P.map((q, n) => (q ? `<path d="M${f.X(n).toFixed(1)},${f.Y(q[1]).toFixed(1)}V${f.Y(q[2]).toFixed(1)}" stroke="var(--f4)" stroke-width="6" opacity="0.3" stroke-linecap="round"/>` + dot(f.X(n), f.Y(q[0]), n === i ? "f1" : "f4", n === i ? 6 : 4.5) : "")).join("")]; });
  key(box, [["f4", "mean over the stations, and its 90 % range", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const D = DATA.drift[k], q = D.periods[i]; if (q) say(out, `${name(i)}, ${D.stations} long stations: the ${k === "rain" ? "wettest" : "hottest"} day of the cell `, ...(k === "rain" ? ["has ", [pc(q[0])], ` of the station's (${num(100 * q[1], 0)} to ${num(100 * q[2], 0)} %).`] : ["is ", [`${num(-q[0], 1)} °C cooler`], ` than the station's (${num(-q[2], 1)} to ${num(-q[1], 1)}).`])); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, S.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, S.length - 1); go(); }); show();
}

const FIGURES = { levels, regions, beside, passed, drift };
