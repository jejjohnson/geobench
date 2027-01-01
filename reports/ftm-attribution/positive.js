// ---- tutorial 24.5: many rates at once, and none below zero
const D = DATA, S = D.shown, n = SITES.length, WAYS5 = [["wide", "bell curve"], ["cut", "negatives set to zero"], ["again", "log-normal, solved in steps"], ["true", "the truth"]];
const rateOf = { wide: S.wide, cut: S.wide.map((v) => Math.max(v, 0)), again: S.again, true: S.true }, sum = (v) => v.reduce((a, b) => a + b, 0);

// ---- map: every site with its rate
function map_(box, alt) {
  const V = opened(S.seen), tools = make("div", box, "tools"); let w = "wide"; const big = 3000, out0 = () => 0;
  const go = square(box, alt, { value: (i) => V[i], full: 1500, over: () => { const q = rateOf[w]; return pads(() => 0.25) + SITES.map((s, i) => { const [x, y] = put(s), r = 2.6 * Math.sqrt(Math.abs(q[i]) / big); return Math.abs(q[i]) < 30 ? "" : `<circle cx="${x}" cy="${y}" r="${r.toFixed(2)}" fill="var(--${q[i] < 0 ? "f4" : "f3"})" opacity="0.7"/>`; }).join("") + breeze(D.toward); } });
  key(box, [["f1", "the gas that we see", "dot"], ["f3", "a rate, by its area", "dot"], ["f4", "a rate below zero", "dot"]]); const out = quiet(box);
  pick(tools, WAYS5.map((v) => v[1]), 0, (k) => { w = WAYS5[k][0]; go(); const q = rateOf[w], low = q.filter((v) => v < 0); say(out, w === "true" ? "Six sites leak, together " : "All sites together: ", [kgh(sum(q))], low.length ? `. ${low.length} of ${n} rates are below zero, and they add up to ${kgh(sum(low))}.` : w === "true" ? "." : `. The truth is ${kgh(sum(S.true))}. Sites that don't leak get ${kgh(sum(q.filter((_, i) => !S.true[i])))} of it.`); });
}

// ---- total: over many pictures
function total(box, alt) { views(box, ["all sites together", "the six leaks"], 0, [(h) => rowsOf(h, alt, D.totals, { x: [0, 3.1], ticks: [0, 1, 2, 3].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "total of all sites over the true one", first: 1, tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`${num(r.half, 2)} times`], ` the true total in the middle, and ${num(r.likely[0], 2)} to ${num(r.likely[1], 2)} in 8 of 10 pictures.`] }), (h) => bars(h, "The error of the rate of a leak", () => D.errors, { tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": off by about ", [kgh(r.value)], " at the sites that leak."] })]); }

// ---- once: one step of the solve
function once(box, alt) {
  const R = D.ratios; curves(box, alt, { x: R.map((r) => r.ratio), log: true, first: 4, ticks: [1, 3, 10, 30, 100].map((v) => [v, String(v)]), xlab: "the leak over what we expected", ylab: "the answer over the leak", y: [-0.5, 4], rows: [[0, "1 = right"], [1, "10"], [2, "100"], [3, "1,000"]], lines: () => [{ y: R.map((r) => lg(r.once)), colour: "f1", dots: true }, { y: R.map((r) => lg(r.again)), colour: "f3", dots: true }], keys: [["f1", "one step"], ["f3", "step after step"]], tell: (i) => [`A leak ${num(R[i].ratio, R[i].ratio < 2 ? 1 : 0)} times what we expected: one step says `, [R[i].once > 1e4 ? "more than 10,000 times too much" : `${R[i].once > 20 ? count(R[i].once) : num(R[i].once, 2)} times the leak`], `, many steps ${num(R[i].again, 2)} times.`] });
}

// ---- steps: the way to the answer
function steps(box, alt) {
  const P = D.path, x = range(1, P.total.length, 1); curves(box, alt, { x, first: 0, ticks: [1, 5, 10, 15, 20, 25, 30].filter((v) => v <= x.length).map((v) => [v, String(v)]), xlab: "steps", ylab: "all sites together, kg/h", y: [0, P.top], rows: P.rows.map((v) => [v, count(v)]), lines: () => [{ y: P.total, colour: "f3", dots: true }, { y: x.map(() => sum(S.true)), colour: "ink", dash: true }], keys: [["f3", "after so many steps"], ["ink", "the truth (dashed)"]], tell: (i) => [`After ${x[i]} step${i ? "s" : ""}: `, [kgh(P.total[i])], ` from all ${n} sites. The truth is ${kgh(sum(S.true))}.`] });
}

// ---- guess: what we think of a quiet site
function guess(box, alt) {
  const G = D.guesses; curves(box, alt, { x: G.map((g) => g.middle), log: true, first: 3, ticks: G.map((g) => [g.middle, String(g.middle)]), xlab: "our guess for any site before we look, kg/h", ylab: "kg/h, all sites together", y: [0, D.guessTop], rows: range(0, 4, 1).map((k) => [k * 5000, count(k * 5000)]), lines: () => [{ y: G.map((g) => g.total), colour: "f3", dots: true }, { y: G.map((g) => g.quiet), colour: "f1", dots: true }, { y: G.map(() => sum(S.true)), colour: "ink", dash: true }], keys: [["f3", "all sites"], ["f1", "the sites that don't leak"], ["ink", "the truth (dashed)"]], tell: (i) => [`A guess of ${G[i].middle} kg/h: the sites that don't leak get `, [kgh(G[i].quiet)], `, and all together ${kgh(G[i].total)}. The truth is ${kgh(sum(S.true))}.`] });
}

const FIGURES = { map: map_, total, once, steps, guess };
