// ---- tutorial 30.6: a snapshot, a day, a year
const D = DATA, kgs = (v) => `${num(v, 2)} kg/h`, T3 = (r) => `${num(r[0], 2)} to ${num(r[2], 2)}`;

// ---- a week by the minute and the satellite's passes
function week(box, alt) {
  const V = D.week, x = V.map((_, k) => k / 144), top = Math.ceil(Math.max(...V)); let d = 2, f; const at = (k) => V[Math.round((k + D.overpass / 24) * 144)];
  const p = plot(box, alt, (W) => { const H = 220; f = frame(W, H, [0, 7], [0, top], { yticks: range(0, top, 1), left: 30, xticks: range(0, 6, 1).map((k) => [k + 0.5, `day ${k + 1}`]), x: "one week of the site", y: "kg/h" }); return [H, f.s + line(path(x.map(f.X), V.map((v) => f.Y(Math.min(v, top)))), "f4", 1.5) + range(0, 6, 1).map((k) => { const X = f.X(k + D.overpass / 24); return stroke(X, f.T, X, f.Y(0), k === d ? "ink" : "muted", 1, 'stroke-dasharray="3 3"') + dot(X, f.Y(Math.min(at(k), top)), "f1", k === d ? 6 : 4); }).join("")]; });
  key(box, [["f4", "the site, by the minute"], ["f1", "a pass at half past ten by the Sun", "dot"]]); const out = quiet(box), mean = (k) => V.slice(k * 144, (k + 1) * 144).reduce((a, b) => a + b, 0) / 144, go = () => { p.redraw(); say(out, `Day ${d + 1}: the pass sees `, [kgs(at(d))], `. The whole day had ${kgs(mean(d))} on average.`); };
  hover(p.svg, (X) => { d = clamp(Math.floor(f.back(X)), 0, 6); go(); }, () => {}); arrows(p.svg, (s) => { d = clamp(d + s, 0, 6); go(); }); go();
}

// ---- a few leaks hold most of the gas
function few(box, alt) {
  const P = [0, ...D.pareto], n = D.leaks, X = P.map((_, k) => k); curves(box, alt, { x: X, y: [0, 1], ticks: [0, 100, 200, 300].map((v) => [v, String(v)]), rows: shareRows, xlab: "leaks, largest mass first", ylab: "share of the gas", lines: () => [{ y: P, colour: "f1" }, { y: X.map((v) => v / n), colour: "ink", dash: true }], keys: [["f1", "this site"], ["ink", "if all leaks were alike"]], first: D.half, tell: (i) => [`The largest ${i} of ${n} leaks hold `, [off(P[i])], " of the gas."] });
}

// ---- how fast a mean gets calm
function stretches(box, alt) {
  const A = D.averages, X = A.map((a) => a[0]), w = ["a minute", "10 minutes", "an hour", "6 hours", "a day", "3 days", "a week"], L = (v) => clamp(lg(v), -1.6, 0.8);
  curves(box, alt, { x: X, log: true, y: [-1.6, 0.7], ticks: [[X[0], "1 min"], [1, "1 h"], [24, "1 day"], [168, "1 week"]], rows: [0.03, 0.1, 0.3, 1, 3].map((v) => [lg(v), num(v, v < 0.1 ? 2 : v < 1 ? 1 : 0)]), xlab: "length of the stretch", ylab: "spread over the mean", lines: () => [{ y: A.map((a) => L(a[1])), colour: "f1", dots: true }, { y: A.map((a) => L(a[2])), colour: "ink", dash: true }], keys: [["f1", "means over such stretches"], ["ink", "if each minute were on its own"]], first: 4, tell: (i) => [`Means over ${w[i]} differ by `, [`${num(A[i][1], 1)} times the true mean`], `. If each minute were on its own it would be ${num(A[i][2], 2)}.`] });
}

// ---- a number of looks, of sites, and a year of passes
const ends = (r) => ({ half: r[1], likely: [r[0], Math.min(r[2], 6)], r });
const over = (ticks = 6) => ({ x: [0, 6.15], ticks: range(0, ticks, 1).map((v) => [v, v === 1 ? "1 = true" : v === 6 ? "6+" : String(v)]), xlab: "the looks' mean over the true mean" });
function looks(box, alt) {
  swap(box, ["at any minute", "at the pass"], 1, (h, k) => rowsOf(h, alt, D.looks.map((l) => ({ words: l.n > 1 ? `${l.n} looks` : "one look", ...ends(l[["any", "same"][k]]), colour: "f1" })), { ...over(), first: 4, tell: (r) => [big(r.words) + ": ", [`${T3(r.r)} times the truth`], ` in 9 of 10 cases, ${num(r.half, 2)} in the middle.`] }));
}
function sites(box, alt) {
  const K = [["any", "each site on its own"], ["same", "all at the same pass"], ["season", "with good and bad seasons"]]; swap(box, K.map(([, w]) => w), 0, (h, k) => rowsOf(h, alt, D.sites.map((s) => ({ words: s.n > 1 ? `one picture of ${count(s.n)} sites` : "one picture of one site", ...ends(s[K[k][0]]), colour: ["f1", "f3", "f2"][k] })), { ...over(), first: 3, tell: (r) => [big(r.words) + ": ", [`${T3(r.r)} times the truth`], ` in 9 of 10 cases, ${num(r.half, 2)} in the middle.`] }));
}
function year(box, alt) {
  swap(box, ["as it is", "corrected for the hour", "if we knew the hour exactly"], 0, (h, k) => rowsOf(h, alt, D.year.rows.map((y) => ({ words: y.gap > 1 ? `a pass every ${y.gap} days` : "a pass a day", ...ends(y[["raw", "mended", "sure"][k]]), colour: k ? "f1" : "f3", y })), { ...over(), tell: (r) => [`${big(r.words)}, half of them clear: about ${num(r.y.looks, 0)} looks. The year comes out at `, [`${T3(r.r)} times the truth`], "."] }));
}
const FIGURES = { week, few, stretches, looks, sites, year };
