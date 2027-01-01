// ---- tutorial 25.1: a limit that is a slope
const D = DATA, LG = D.grid.map(lg), T = D.tests, NAMES = { insight: "Insight M, 2022", kairos: "Kairos, 2019", ghgsat: "GHGSat, 2021", ghgsat_2022: "GHGSat, 2022", carbon_mapper: "Carbon Mapper, 2022" };
const TICKS = [1, 10, 100, 1000].map((v) => [lg(v), count(v)]);
const score = (t, half, slope) => t.rate.reduce((s, q, k) => { const u = slope * Math.log(q / half); return s - Math.log1p(Math.exp(t.seen[k] ? -u : u)); }, 0);

function by_hand(box, alt) {
  const t = T.insight, tools = make("div", box, "tools"), a = slider(tools, "Half-point", lg(D.ends.half[0]), lg(D.ends.half[1]), 0.01, lg(D.start.half), (v) => `${short(10 ** v)} kg/h`), b = slider(tools, "Slope", D.ends.slope[0], D.ends.slope[1], 0.1, D.start.slope, (v) => num(v, 1));
  const p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [0 - 0.3, 3.1], TALL, { yticks: [], left: 44, xticks: TICKS, x: "gas let go, kg/h", y: "chance to be seen" }), X = LG.filter((x) => x >= -0.3 && x <= 3.1); return [H, f.s + rules(f, W, shareRows) + passes(f, t.rate.map((q) => Math.max(q, 0.5)), t.seen) + line(path(X.map(f.X), X.map((x) => f.Y(seenAt(10 ** x, 10 ** a.value, b.value)))), "f4", 2.6) + dot(f.X(a.value), f.Y(0.5), "f4", 5)]; });
  key(box, [["f3", "seen", "dot"], ["f1", "missed", "dot"], ["f4", "your curve"]]); const out = quiet(box), best = D.fit;
  const go = () => { p.redraw(); const s = score(t, 10 ** a.value, b.value); say(out, "Log-likelihood ", [num(s, 1)], `; the best there is: ${num(best, 1)}. `, s > best - 0.5 ? "That's as good as it gets." : s > best - 3 ? "Close." : "Keep pulling."); }; for (const e of [a, b]) e.input.addEventListener("input", () => { e.put(); go(); }); go();
  button(tools, "show the best", () => { a.value = lg(t.half); b.value = t.slope; go(); });
}

function curve(box, alt) {
  const names = Object.keys(T);
  views(box, names.map((k) => NAMES[k]), 0, names.map((n) => (h) => { const t = T[n]; curves(h, alt, { x: D.grid, log: true, ticks: [1, 10, 100, 1000].map((v) => [v]), xlab: "gas let go, kg/h", ylab: "chance to be seen", y: TALL, rows: shareRows, first: nearest(LG, lg(t.half)),
    lines: () => [{ y: t.band.y, lo: t.band.lo, hi: t.band.hi, colour: "f4" }], keys: [["f3", "a pass that saw it", "dot"], ["f1", "one that didn't", "dot"], ["ink", "share in a bin", "dot"], ["f4", "curve, and where 9 of 10 draws are"]],
    more: (f) => passes(f, t.rate.map((q) => Math.max(q, 0.4)), t.seen, 2.2) + t.bins.map((b) => line(path([0, 1].map(() => f.X(lg(b.at))), [f.Y(b.lo), f.Y(b.hi)]), "ink", 1.3) + dot(f.X(lg(b.at)), f.Y(b.k / b.n), "ink", 4)).join(""),
    tell: (i) => [`${NAMES[n]}: a leak of `, [`${short(D.grid[i])} kg/h`], " is seen with a chance of ", [pc(t.band.y[i], 0)], ` (${pc(t.band.lo[i], 0)} to ${pc(t.band.hi[i], 0)}). ${count(t.rate.length)} passes over open gas, and ${t.blanks} over a closed valve, of which ${t.false || "none"} ${t.false > 1 ? "were" : "was"} called a plume.`] }); }));
}

const SHAPE = { logistic: ["log-logistic", "f4"], probit: ["probit", "f3"], cloglog: ["cloglog", "f2"], plain: ["logistic in the rate", "f1"] };
function shapes(box, alt) {
  const S = D.shapes, K = Object.keys(SHAPE), keep = D.grid.map((g, i) => i).filter((i) => D.grid[i] <= 60), X = keep.map((i) => D.grid[i]); const words = (i) => K.map((k) => `${SHAPE[k][0]} ${S[k].peak[keep[i]] < 0.0005 ? "under 0.1 %" : pc(S[k].peak[keep[i]], 1)}`).join(", ");
  const marks = D.tests.insight.scores, NOTE = { ...Object.fromEntries(K.map((k) => [k, SHAPE[k][0]])), line: "a hard limit that owns up", constant: "always the same chance" };
  views(box, ["as they are", "small leaks", "on unseen rates"], 0, [(h) => curves(h, alt, { x: X, log: true, ticks: [1, 3, 10, 30].map((v) => [v]), xlab: "gas let go, kg/h", ylab: "chance to be seen", y: TALL, rows: shareRows, first: nearest(X, 5), keys: K.map((k) => [SHAPE[k][1], SHAPE[k][0]]), lines: () => K.map((k) => ({ y: keep.map((i) => S[k].peak[i]), colour: SHAPE[k][1] })), more: (f) => passes(f, T.insight.rate.map((q) => clamp(q, 0.4, 60)), T.insight.seen, 2), tell: (i) => [[`${short(X[i])} kg/h`], `: ${words(i)}.`] }), (h) => { const low = -6; curves(h, alt, { x: X, log: true, ticks: [1, 3, 10, 30].map((v) => [v]), xlab: "gas let go, kg/h", ylab: "chance to be seen", y: [low, 0.2], left: 74, rows: [[0, "1"], [-1, "1 in 10"], [-2, "1 in 100"], [-3, "1 in 1,000"], [-5, "1 in 100,000"]], first: nearest(X, D.tiny), keys: K.map((k) => [SHAPE[k][1], SHAPE[k][0]]), lines: () => K.map((k) => ({ y: keep.map((i) => lg(Math.max(S[k].peak[i], 1e-9))), colour: SHAPE[k][1] })), tell: (i) => [`A field with ${count(D.wells)} leaks of `, [`${short(X[i])} kg/h`], " would give this many finds: ", ...K.flatMap((k, j) => [j ? `, ` : "", [about(Math.round(D.wells * S[k].peak[keep[i]]))], ` (${SHAPE[k][0]})`]), "."] }); }, (h) => bars(h, alt, Object.keys(NOTE).sort((a, b) => marks[b] - marks[a]).map((n) => ({ words: NOTE[n], value: -marks[n], colour: SHAPE[n]?.[1] ?? "f5" })), { most: 0.62, first: 0, show: (v) => num(v, 3), tell: (r) => [`${r.words}: `, [num(r.value, 3)], " lost per pass at a rate that the fit hasn't seen (0 is perfect)."] })]);
}

function reaches(box, alt) {
  const names = Object.keys(T), want = D.shares.map((_, j) => j).filter((j) => D.shares[j] >= 0.5), name = (j) => (D.shares[j] === 0.5 ? "half" : pc(D.shares[j], 0)), words = want.map(() => "").concat("").map((_, j) => (D.shares[j] === 0.5 ? "seen half of the time" : `seen ${pc(D.shares[j], 0)} of the time`));
  views(box, want.map(name), 0, want.map((j) => (h) => rowsOf(h, alt, names.map((n) => { const r = T[n].reaches[j]; return { words: NAMES[n], half: lg(r.best), likely: [lg(r.low), lg(r.high)], r, colour: "f4" }; }), { x: [0.2, 2.35], ticks: [3, 10, 30, 100].map((v) => [lg(v), count(v)]), xlab: `kg/h ${words[j]}`, tell: (q) => [`${q.words}: `, [`${short(q.r.best)} kg/h`], ` is ${words[j]}. 9 of 10 draws: ${short(q.r.low)} to ${short(q.r.high)}.`] })));
}

function separated(box, alt) {
  const t = T.carbon_mapper, tools = make("div", box, "tools"), b = slider(tools, "Slope", 1, 60, 0.5, 4, (v) => num(v, 0)), half = Math.sqrt(Math.max(...t.rate.filter((_, k) => !t.seen[k])) * Math.min(...t.rate.filter((_, k) => t.seen[k])));
  const p = plot(box, alt, (W) => { const H = 250, f = frame(W, H, [-0.1, 2], TALL, { yticks: [], left: 44, xticks: [1, 3, 10, 30, 100].map((v) => [lg(v), count(v)]), x: "gas let go, kg/h", y: "chance to be seen" }), X = range(-0.1, 2, 0.01), at = LG.map((x, i) => i).filter((i) => LG[i] >= -0.1 && LG[i] <= 2); return [H, f.s + rules(f, W, shareRows) + fill(area(at.map((i) => f.X(LG[i])), at.map((i) => f.Y(t.band.lo[i])), at.map((i) => f.Y(t.band.hi[i]))), "f2", 0.18) + passes(f, t.rate.filter((q) => q <= 100), t.seen.filter((_, k) => t.rate[k] <= 100)) + line(path(X.map(f.X), X.map((x) => f.Y(seenAt(10 ** x, half, b.value)))), "f4", 2.5)]; });
  key(box, [["f3", "seen", "dot"], ["f1", "missed", "dot"], ["f4", "your curve"], ["f2", "with a prior, 9 of 10 draws", "band"]]); const out = quiet(box), go = () => { p.redraw(); say(out, "Log-likelihood ", [num(score(t, half, b.value), 3)], ". It can't get better than 0, and a steeper curve is always a little better."); }; b.input.addEventListener("input", () => { b.put(); go(); }); go();
}

const FIGURES = { by_hand, curve, shapes, reaches, separated };
