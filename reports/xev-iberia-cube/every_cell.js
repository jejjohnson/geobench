// ---- tutorial 23.2: a GEV at every cell
const YEARS = 76, Y = field(DATA.years, 10, Uint16Array), BEST = field(DATA.best, 1000), LOOSE = field(DATA.unbraked, 1000), three = (V, i) => [V[i], V[NC + i], V[2 * NC + i]];
const height = ([a, b, xi], T) => levelOf(T, Math.exp(a), Math.exp(a + b), xi);
const recordOf = (i) => range(0, YEARS - 1, 1).map((n) => Y[n * NC + i]);
const lengthName = (k) => (k === "0" ? "Alone" : k === "inf" ? "One for all" : `${k} km`), SHAPE = Object.fromEntries(Object.entries(DATA.shape).map(([k, v]) => [k, field(v, 1000)])), ERROR = Object.fromEntries(Object.entries(DATA.error).map(([k, v]) => [k, field(v, 1000)])), LEVEL = Object.fromEntries(Object.entries(DATA.level).map(([k, v]) => [k, field(v, 10)]));

// ---- the fitted numbers on the map, and the fit of the picked cell under its record
function cells(box, alt) {
  let what = 0, c, f; const WHAT = [["location, mm", "18 mm", "75 mm", inLogs(18, 75), (v) => mm(Math.exp(v[0]), 1)], ["scale over location", "0.2", "0.6", inLogs(0.2, 0.6), (v) => num(Math.exp(v[1]), 2)], ["shape", num(DATA.ends[0], 1), num(DATA.ends[1], 1), onLine(...DATA.ends), (v) => num(v[2], 2)]];
  const show = choose(box, [[0, "Location"], [1, "Scale / location"], [2, "Shape"]], 0, (k) => { what = +k; go(); });
  const map = chart(box, alt, DATA.map, () => [-1, 1, WHAT[what][1], WHAT[what][2], WHAT[what][0]], (i) => clamp(WHAT[what][3](what < 2 ? Math.exp(BEST[what * NC + i]) : BEST[2 * NC + i]), -1, 1), (g) => ringed(g, c));
  const p = plot(box, "The 76 yearly maxima of the picked cell in order, with its fitted curve", (W) => { const v = three(BEST, c), y = recordOf(c).sort((a, b) => a - b), H = 230, T = y.map((_, k) => 1 / (1 - (k + 0.56) / (YEARS + 0.12))), high = Math.max(y[YEARS - 1], height(v, 200)) * 1.04, X = (t) => Math.log10(t), step = high > 160 ? 50 : 20; f = frame(W, H, [X(1.05), X(200)], [0, high], { yticks: range(0, Math.floor(high / step) * step, step), xticks: [2, 5, 10, 20, 50, 100, 200].map((t) => [X(t), t]), x: "return period, years", y: "wettest day of a year, mm" }); const ts = range(0, 60, 1).map((k) => Math.pow(10, X(1.05) + (k / 60) * (X(200) - X(1.05)))); return [H, f.s + line(path(ts.map((t) => f.X(X(t))), ts.map((t) => f.Y(height(v, t)))), "f1", 2.2) + y.map((q, k) => dot(f.X(X(T[k])), f.Y(q), "ink", 2.8)).join("")]; });
  key(box, [["ink", "the 76 maxima of the cell", "dot"], ["f1", "its GEV"]]); const out = quiet(box), go = () => { map.redraw(); p.redraw(); const v = three(BEST, c); say(out, `In ${map.named(c)}: location ${WHAT[0][4](v)}, scale over location ${WHAT[1][4](v)}, shape ${WHAT[2][4](v)}. Its ${DATA.period}-year level is `, [mm(height(v, DATA.period))], "."); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.5, -0.5); show();
}

// ---- the cells where Newton without a brake never arrives
function lost(box, alt) {
  const S = unpack(DATA.state, Uint8Array), bad = range(0, NC - 1, 1).filter((i) => S[i]); let c = bad.find((i) => S[i] === 2);
  const map = chart(box, alt, DATA.map, () => [-1, 1, "arrived", "lost", "Newton without a brake, 12 steps"], (i) => (S[i] ? 1 : -0.35), (g) => ringed(g, c));
  const out = quiet(box), go = () => { map.redraw(); const v = three(BEST, c), w = three(LOOSE, c); say(out, `In ${map.named(c)} `, ...(S[c] === 0 ? [["both ways arrive"], ` at a shape of ${num(v[2], 2)}.`] : S[c] === 1 ? ["Newton ends at ", ["nan"], `. With a brake it finds a shape of ${num(v[2], 2)}.`] : ["Newton ends at a shape of ", [num(w[2], 2)], Math.abs(w[0]) >= 29 ? " and a location that no rain ever had" : ` and a location of ${mm(Math.exp(w[0]), Math.exp(w[0]) < 10 ? 2 : 0)}`, `, and doesn't complain. With a brake it finds ${num(v[2], 2)} and ${mm(Math.exp(v[0]))}.`])); }; map.onCell((i) => { c = i; go(); }); go();
}

// ---- the shape when a cell listens to its neighbours
function shapes(box, alt) {
  let k = "0", c; const show = choose(box, Object.keys(DATA.shape).sort((a, b) => (a === "inf") - (b === "inf") || a - b).map((q) => [q, lengthName(q)]), k, (q) => { k = q; go(); });
  const map = chart(box, alt, DATA.map, () => [-1, 1, `${num(DATA.ends[0], 1)}: a ceiling`, `${num(DATA.ends[1], 1)}: a heavy tail`, "shape of the GEV"], (i) => clamp(onLine(...DATA.ends)(SHAPE[k][i]), -1, 1), (g) => ringed(g, c));
  const out = quiet(box), go = () => { map.redraw(); const l = LEVEL[k]; say(out, `In ${map.named(c)} the shape is `, [`${num(SHAPE[k][c], 2)} ± ${num(ERROR[k][c], 2)}`], `, and the ${DATA.period}-year level ${mm(l[c])} (${num(l[NC + c], 0)} to ${num(l[2 * NC + c], 0)}). Over the map the shape goes from ${num(Math.min(...SHAPE[k]), 2)} to ${num(Math.max(...SHAPE[k]), 2)}.`); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.5, -0.5); show();
}

// ---- one shape for all cells: as sure as 995 strangers, or as 995 neighbours
function belief(box, alt) {
  let f, at = 0.06; const { naive, fair } = DATA.shared, bell = ([m, s], x) => Math.exp(-0.5 * ((x - m) / s) ** 2), xs = range(0, 400, 1).map((k) => -0.02 + (0.12 * k) / 400);
  plot(box, alt, (W) => { const H = 220; f = frame(W, H, [-0.02, 0.1], [0, 1.08], { yticks: [], xticks: [0, 0.02, 0.04, 0.06, 0.08, 0.1].map((v) => [v, v]), x: "shape of all cells", y: "belief" }); const one = (b, colour) => band(f, xs, xs.map((x) => [0, 0, bell(b, x)]), colour) + line(path(xs.map((x) => f.X(x)), xs.map((x) => f.Y(bell(b, x)))), colour, 2.2); return [H, f.s + one(fair, "f1") + one(naive, "f4")]; });
  key(box, [["f4", `as if the ${count(NC)} cells were strangers`], ["f1", "with whole years as the unit"]]); say(quiet(box), "Same middle, but the honest one is ", [`${num(fair[1] / naive[1], 1)} times`], ` as wide: ${num(fair[0], 2)} ± ${num(fair[1], 3)} and not ± ${num(naive[1], 3)}. The ${count(NC)} cells are worth about ${num(DATA.worth, 0)} cells that share no storm.`);
}

// ---- the score of hidden years for each choice
function scores(box, alt) {
  const keys = Object.keys(DATA.scores).sort((a, b) => (a === "inf") - (b === "inf") || a - b); let i = 2, f;
  const p = plot(box, alt, (W) => { const H = 230; f = frame(W, H, [-0.5, keys.length - 0.5], [-0.1, 0.7], { yticks: [0, 0.2, 0.4, 0.6], digits: 1, xticks: keys.map((k, n) => [n, k === "0" ? "alone" : k === "inf" ? "all" : k]), x: "how far a cell listens, km", y: "gain over alone, nats in 100 years" }); return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>` + keys.map((k, n) => { const s = DATA.scores[k], x = f.X(n).toFixed(1); return (s.error ? `<path d="M${x},${f.Y(s.gain - 2 * s.error).toFixed(1)}V${f.Y(s.gain + 2 * s.error).toFixed(1)}" stroke="var(--f4)" stroke-width="6" opacity="0.3" stroke-linecap="round"/>` : "") + dot(f.X(n), f.Y(s.gain), n === i ? "f1" : "f4", n === i ? 6 : 4.5); }).join("")]; });
  key(box, [["f4", "mean over 76 hidden years, ± 2 standard errors", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const s = DATA.scores[keys[i]]; say(out, `${lengthName(keys[i])}: `, [`+${num(s.gain, 2)} nats`], ` in 100 years. ${num(s.passed[0], 1)} % of the hidden years pass their 1-in-10 height and ${num(s.passed[1], 2)} % their 1-in-100 height. The high end of the ${DATA.period}-year level is ${num(s.wide, 2)} times the low one.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, keys.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, keys.length - 1); go(); }); go();
}

const FIGURES = { cells, lost, shapes, belief, scores };
