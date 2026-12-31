const NAME = { rbf: "RBF", matern32: "Matérn 3/2", matern12: "Matérn 1/2" }, KM = (v) => `${num(1000 * v, 0).replace(/\B(?=(\d{3})+$)/g, ",")} km`, LOG = Math.log10, LENGTH = DATA.lengths, R_ = DATA.runs, BEST = (r) => LENGTH[r.error.indexOf(Math.min(...r.error))], round2 = (v) => +v.toPrecision(2);
const RULE = { median: ["f1", "median distance"], near1: ["f2", "nearest 1 %"], silverman: ["f3", "Silverman"], left_out: ["f4", "leave one out"] }, TICKS = [[LOG(0.2), "200"], [0, "1,000"], [LOG(4), "4,000"], [LOG(16), "16,000"]];

// ---- one map for each length
function map(box, alt) {
  const S = DATA.seen.map(Number), X = S.map((i) => POINT[i]), y = DATA.read, mean = y.reduce((s, v) => s + v, 0) / y.length, size2 = Math.max(0.05, y.reduce((s, v) => s + (v - mean) ** 2, 0) / y.length - DATA.noise ** 2), tools = make("div", box, "tools"), L = slider(tools, "Length", LOG(0.2), LOG(16), 0.02, LOG(8.9), (v) => KM(round2(10 ** v))); let id = "rbf", guess = WARM;
  const m = worldMap(box, alt, (i) => guess[i], { dots: () => S }); heat(box, 3); const out = quiet(box);
  const go = () => { if (id === "truth") { guess = WARM; m.redraw(); return say(out, "December 2015. The dots are the 300 places that we read."); } const ell = 10 ** L.value, k = (p, q) => size2 * BELL[id](chordOf(p, q), ell), alpha = solveWith(cholesky(plusRidge(table(X, X, k), DATA.noise ** 2)), y.map((v) => v - mean)); guess = POINT.map((p) => mean + X.reduce((s, q, j) => s + k(p, q) * alpha[j], 0)); m.redraw(); say(out, `${NAME[id]}, ${KM(round2(ell))}: error `, [`${num(offMap(guess), 2)} °C`], "."); };
  L.input.oninput = () => L.put(); L.input.onchange = () => go(); choose(tools, [...Object.entries(NAME), ["truth", "The true map"]], id, (k) => { id = k; go(); })();
}

// ---- the rules against the error of the map
function rules(box, alt) {
  const tools = make("div", box, "tools"); let id = "rbf", n = "1000"; const p = plot(box, alt, (W) => { const r = R_[n][id], f = frame(W, 300, [LOG(0.2), LOG(16)], [0.2, 0.75], { left: 40, yticks: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], digits: 1, xticks: TICKS, x: "length, km", y: "error of the map, °C" }); return [300, f.s + line(path(LENGTH.map((v) => f.X(LOG(v))), r.error.map(f.Y)), "ink", 2.2) + Object.entries(RULE).map(([k, [c]]) => plumb(f.X(LOG(r.ways[k].ell)), f.T, 300 - f.B, c, 'stroke-width="2"')).join("")]; });
  key(box, [["ink", "each length"], ...Object.values(RULE)]); const out = quiet(box), go = () => { p.redraw(); const r = R_[n][id]; say(out, "Error: ", [Object.entries(RULE).map(([k, [, w]]) => `${w} ${num(r.ways[k].error, 2)}`).join(", ")], `. Best possible: ${num(Math.min(...r.error), 2)} °C at ${KM(round2(BEST(r)))}.`); };
  choose(tools, Object.entries(NAME), id, (k) => { id = k; go(); })(); choose(tools, ["100", "300", "1000"].map((c) => [c, `${c} readings`]), n, (c) => { n = c; go(); })();
}

// ---- scores that look at the readings
function scores(box, alt) {
  const tools = make("div", box, "tools"), [a, b] = halves(box, ["Errors, °C", "Alignment"]); let id = "rbf", n = "1000"; const xs = (f) => LENGTH.map((v) => f.X(LOG(v))), top = (v) => LENGTH[v.indexOf(Math.max(...v))], low = (v) => LENGTH[v.indexOf(Math.min(...v))];
  const one = plot(a, alt, (W) => { const r = R_[n][id], f = frame(W, 250, [LOG(0.2), LOG(16)], [0.2, 0.95], { left: 38, yticks: [0.2, 0.4, 0.6, 0.8], digits: 1, xticks: TICKS, x: "length, km", y: " " }); return [250, f.s + [["error", "ink"], ["left_out", "f4"]].map(([k, c]) => line(path(xs(f), r[k].map(f.Y)), c, 2.2) + dot(f.X(LOG(low(r[k]))), f.Y(Math.min(...r[k])), c, 4.5)).join("")]; });
  const two = plot(b, "The alignment of the kernel with the readings against the length", (W) => { const r = R_[n][id], f = frame(W, 250, [LOG(0.2), LOG(16)], [0, 0.15], { left: 44, yticks: [0, 0.05, 0.1, 0.15], digits: 2, xticks: TICKS, x: "length, km", y: " " }); return [250, f.s + [["align", "f3"], ["centred", "f2"]].map(([k, c]) => line(path(xs(f), r[k].map(f.Y)), c, 2.2) + dot(f.X(LOG(top(r[k]))), f.Y(Math.max(...r[k])), c, 4.5)).join("")]; });
  key(box, [["ink", "at hidden cells"], ["f4", "leave one out"], ["f3", "alignment"], ["f2", "alignment, centred"]]); const go = () => { one.redraw(); two.redraw(); };
  choose(tools, Object.entries(NAME), id, (k) => { id = k; go(); })(); choose(tools, [["1000", "Even places"], ["crowded", "Crowded places"]], n, (c) => { n = c; go(); })();
}

// ---- where the places are
function crowded(box, alt) {
  const tools = make("div", box, "tools"), S = { 1000: DATA.even, crowded: DATA.crowd }; let n = "crowded"; const m = worldMap(box, alt, (i) => WARM[i], { dots: () => S[n] }); heat(box, 3); const out = quiet(box);
  choose(tools, [["crowded", "Crowded places"], ["1000", "Even places"]], n, (c) => { n = c; m.redraw(); const w = R_[n].matern32.ways; say(out, "Lengths, in km: ", [Object.entries(RULE).map(([k, [, t]]) => `${t} ${KM(round2(w[k].ell)).replace(" km", "")}`).join(", ")], "."); })();
}

// ---- a shorter reach along one axis
function stretch(box, alt) {
  const D = DATA.stretched, x = D.map((d) => LOG(d.stretch)); plot(box, alt, (W) => { const f = frame(W, 260, [LOG(0.47), LOG(4.2)], [0.27, 0.33], { left: 44, yticks: [0.28, 0.3, 0.32], digits: 2, xticks: [0.5, 1, 1.5, 2, 3, 4].map((v) => [LOG(v), `${v}`]), x: "stretch along the axis of the Earth", y: "error of the map, °C" }); return [260, f.s + line(path(x.map(f.X), D.map((d) => f.Y(d.error))), "f4", 2.2) + D.map((d, i) => dot(f.X(x[i]), f.Y(d.error), "f4", d.stretch === 1 ? 5 : 3)).join("") + text(f.X(0), f.Y(D.find((d) => d.stretch === 1).error) - 12, "same reach in all directions", "start")]; });
}

const FIGURES = { map, rules, scores, crowded, stretch };
