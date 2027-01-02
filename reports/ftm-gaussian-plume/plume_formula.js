// ---- tutorial 3.1: from carrying and mixing to the plume
const D = DATA, km3 = [50, 100, 200, 400, 800];

// ---- a cloud that is carried and mixed, with one mixing
function mixing(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), y = range(-150, 150, 2), far = [50, 200, 800], tint = ["f1", "f3", "f4"]; let go;
  const K = slider(tools, "mixing K", 0.5, 20, 0.5, 5, (v) => `${num(v, 1)} m²/s`), U = slider(tools, "wind", 1, 10, 0.5, 4, (v) => `${num(v, 1)} m/s`), s = (x) => Math.sqrt((2 * K.value * x) / U.value);
  go = curves(host, alt, { x: y, first: 75, ticks: [-100, 0, 100].map((v) => [v, num(v, 0)]), xlab: "metres across the wind", ylab: "gas, share of the strongest at 50 m", y: [0, 1.05], rows: [0, 0.5, 1].map((v) => [v, pc(v, 0)]), lines: () => far.map((x, k) => ({ y: y.map((v) => (bellOf(v, s(x)) * s(50)) / bellOf(0, s(50)) / s(x)), colour: tint[k] })), keys: far.map((x, k) => [tint[k], `${x} m downwind`]), tell: () => [`The plume is ${num(s(50), 0)} m wide (σ) at 50 m, `, [`${num(s(200), 0)} m at 200 m`], ` and ${num(s(800), 0)} m at 800 m. Four times as far, twice as wide. In the middle, near the ground, the gas falls to `, [pc(50 / 800, 0)], " of what it was at 50 m."] });
  [K, U].forEach((q) => q.input.addEventListener("input", () => { q.put(); go(); }));
}

// ---- five arcs of samplers
function arcs(box, alt) {
  views(box, D.shown.map((r) => r.words), 0, D.shown.map((r) => (h) => { say(make("div", h, "say"), `Release ${r.run}: ${num(r.rate, 0)} g of gas a second, wind ${num(r.wind, 1)} m/s.`); views(h, km3.map((v) => `${v} m`), 1, r.arcs.map((a, k) => (g) => { const x = a.along.map((v) => v - a.middle), to = Math.max(4.5 * a.wide, 12), law = range(-to, to, to / 60), top = Math.max(...a.gas, a.under * bellOf(0, a.wide)), step = [5, 10, 20, 50, 100, 200, 500].find((s) => to / s < 3), up = top > 20 ? 0 : top > 1 ? 1 : 2;
    const p = sheet(g, alt, { x: [-to, to], y: [0, top * 1.08], xticks: range(-Math.floor(to / step) * step, Math.floor(to / step) * step, step).map((v) => [v, num(v, 0)]), yticks: [0, 0.5, 1].map((s) => [s * top, num(s * top, up)]), xlab: "metres across the wind", ylab: "gas, mg/m³", height: 250, draw: (X, Y) => line(path(law.map(X), law.map((v) => Y(a.under * bellOf(v, a.wide)))), "f4", 2.4) + x.map((v, i) => (Math.abs(v) <= to ? dot(X(v), Y(a.gas[i]), "f1", 3.4) : "")).join("") });
    key(g, [["f1", "a sampler, ten minutes", "dot"], ["f4", "the bell with the same gas and the same width"]]); const out = quiet(g), tell = (i) => say(out, `At ${num(x[i], 0)} m from the middle: `, [`${num(a.gas[i], up + 1)} mg/m³`], `, and the bell says ${num(a.under * bellOf(x[i], a.wide), up + 1)}. The plume is ${num(a.wide, a.wide < 10 ? 1 : 0)} m wide (σ).`); pointing(p, () => x.map((v, i) => [v, a.gas[i]]), tell); tell(nearest(x, 0)); })); }));
}

// ---- all arcs, one on top of the other
function shape(box, alt) {
  const S = D.shape; curves(box, alt, { x: S.x, first: 40, ticks: [-4, -2, 0, 2, 4].map((v) => [v, num(v, 0)]), xlab: "distance from the middle, in widths σ", ylab: "gas", y: [0, 0.56], rows: [[0, "0"], [0.2, "0.2"], [0.4, "0.4"]], lines: () => [{ y: S.mean, lo: S.likely[0], hi: S.likely[1], colour: "f1" }, { y: S.bell, colour: "f4", dash: true }], keys: [["f1", `the mean of ${S.count} arcs, and 8 of 10 of them`], ["f4", "the bell"]], tell: (i) => [`At ${num(S.x[i], 1)} σ the mean arc has `, [num(S.mean[i], 3)], ` and the bell ${num(S.bell[i], 3)}. Single arcs go from ${num(S.likely[0][i], 2)} to ${num(S.likely[1][i], 2)}.`] });
}

// ---- how the plume opens, and how the smell fades
function growth(box, alt) {
  const W = D.widths, one = (what, words, y, yticks, unit, bend, start) => (h) => { let hit = W.findIndex((r) => r.run === "45"); const p = sheet(h, alt, { x: [43, 930], y, xlog: true, ylog: true, xticks: km3, yticks, xlab: "metres downwind", ylab: words, draw: (X, Y) => W.map((r, k) => line(path(D.arcs.map(X), r[what].map(Y)), r.day ? "f1" : "f4", k === hit ? 3.4 : 1, `opacity="${k === hit ? 1 : 0.42}"`)).join("") + line(path([50, 800].map(X), [start, start * 16 ** bend].map(Y)), "ink", 2.4, 'stroke-dasharray="6 4"') });
    key(h, [["f1", "a release by day"], ["f4", "by night"], ["ink", "one mixing everywhere"]]); const out = quiet(h), tell = () => { const r = W[hit]; p.redraw(); say(out, `Release ${r.run}, by ${r.day ? "day" : "night"}: from 50 to 800 m the ${what === "wide" ? "width grows" : "peak falls"} `, [`${num(what === "wide" ? r.wide[4] / r.wide[0] : r.peak[0] / r.peak[4], what === "wide" ? 1 : 0)} times`], what === "wide" ? ". One mixing everywhere would give 4 times." : ". One mixing everywhere would give 16 times."); };
    hover(p.svg, (x, yy) => { let best = Infinity; W.forEach((r, k) => D.arcs.forEach((v, a) => { const d = Math.hypot(p.held.X(v) - x, p.held.Y(r[what][a]) - yy); if (d < best) { best = d; hit = k; } })); tell(); }, () => {}); arrows(p.svg, (d) => { hit = clamp(hit + d, 0, W.length - 1); tell(); }); tell(); };
  views(box, ["the width", "the strongest smell"], 0, [one("wide", "width σ, m", [2, 400], [3, 10, 30, 100, 300], "m", 0.5, 7), one("peak", "strongest gas, mg/m³ for each g/s", [2e-4, 40], [[0.001, "0.001"], [0.01, "0.01"], [0.1, "0.1"], [1, "1"], [10, "10"]], "", -1, 4)]);
}

// ---- does the gas add up?
function wall(box, alt) {
  const R = D.wall.rows, n = R.length; let i = R.findIndex((r) => r.run === "45");
  const p = sheet(box, alt, { x: [-1, n], y: [0, 2.06], xticks: [], yticks: [[0, "0"], [0.5, "50 %"], [1, "100 %"], [1.5, "150 %"], [2, "200 %"]], xlab: "releases, in the order of 1956", ylab: "gas through the wall, share of the gas let out", left: 48, draw: (X, Y) => `<rect x="0" width="2000" y="${Y(1 + D.near)}" height="${Y(1 - D.near) - Y(1 + D.near)}" fill="var(--ink)" opacity="0.08"/>` + R.map((r, k) => { const over = r.top >= D.over; return `<circle cx="${X(k).toFixed(1)}" cy="${Y(r.found).toFixed(1)}" r="${k === i ? 6.5 : 4}" fill="${over ? "var(--paper)" : `var(--${r.day ? "f1" : "f4"})`}" stroke="var(--${k === i ? "ink" : r.day ? "f1" : "f4"})" stroke-width="${k === i ? 2.4 : 1.6}"/>`; }).join("") });
  key(box, [["f1", "by day", "dot"], ["f4", "by night", "dot"], ["muted", "hollow: gas went over the towers", "dot"], ["ink", `within ${pc(D.near, 0)}`, "band"]]);
  const out = quiet(box), go = (k) => { i = k; p.redraw(); const r = R[k]; say(out, `Release ${r.run}: the wall at 100 m finds `, [pc(r.found, 0)], ` of the gas.` + (r.top >= D.over ? ` At the top of the towers there's still ${pc(r.top, 0)} of the strongest gas, so some went over.` : "")); }; pointing(p, () => R.map((r, k) => [k, r.found]), go); go(i);
}

// ---- the same plume for a nose and for a satellite
function above(box, alt) {
  const x = range(1.7, 4, 0.05).map((e) => 10 ** e), Q = 1000 * KG, tools = make("div", box, "tools"), hosts = make("div", box), H = slider(tools, "height of the leak", 0, 60, 5, 20, (v) => `${v} m`), U = slider(tools, "wind", 1, 10, 0.5, 3, (v) => `${num(v, 1)} m/s`), gos = [], ticks = [[50], [200], [1000], [5000]];
  const nose = (v, h) => ((Q / U.value) * bellOf(0, wideOf("D", v)) * (bellOf(1.5 - h, tallOf("D", v)) + bellOf(1.5 + h, tallOf("D", v)))) * PPM, sat = (v) => (Q / U.value) * bellOf(0, wideOf("D", v)) * PPMM, cut = (v, lo) => lg(Math.max(v, lo));
  views(hosts, ["what a nose smells", "what a satellite sees"], 0, [(h) => gos.push(curves(h, alt, { x, log: true, ticks, first: nearest(x, 1000), xlab: "metres downwind", ylab: "methane at 1.5 m, ppm", y: [-2, 3.3], rows: tens(-2, 3), lines: () => [{ y: x.map((v) => cut(nose(v, 0), 1e-3)), colour: "muted", dash: true }, { y: x.map((v) => cut(nose(v, H.value), 1e-3)), colour: "f1" }], keys: [["f1", "a leak at this height"], ["muted", "a leak on the ground"]], tell: (i) => [`${about(x[i])} m downwind a nose smells `, [`${short(nose(x[i], H.value))} ppm`], ` from a leak ${H.value} m up, and ${short(nose(x[i], 0))} ppm from one on the ground.`] })),
    (h) => gos.push(curves(h, "The methane over the ground as a satellite sees it against the distance. It is the same for every height of the leak", { x, log: true, ticks, first: nearest(x, 1000), xlab: "metres downwind", ylab: "methane above the ground, ppm·m", y: [1, 4.4], rows: tens(1, 4), lines: () => [{ y: x.map((v) => cut(sat(v), 1)), colour: "f4" }], keys: [["f4", "a leak at any height"]], tell: (i) => [`${about(x[i])} m downwind a satellite sees `, [`${about(sat(x[i]))} ppm·m`], " in the middle of the plume, whatever the height of the leak."] }))]);
  [H, U].forEach((q) => q.input.addEventListener("input", () => { q.put(); gos.forEach((g) => g()); }));
}

const FIGURES = { mixing, arcs, shape, growth, wall, above };
