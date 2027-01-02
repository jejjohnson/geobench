// ---- tutorial 27.6: the emission between two passes
const D = DATA, L = D.looks, FIRST = since(L.first.replaceAll("-", "")), when = (d) => { const t = new Date((FIRST + d) * 864e5); return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}`; }, factor = (s) => Math.exp(1.645 * s), daysOf = (d) => (d < 1 ? "half a day" : some(num(d, 0) * 1, "day"));

// the curve through the looks
function curve(box, alt) {
  const C = D.curve, names = ["the range", "three that fit"]; let w = 0, go = () => {}; const tools = make("div", box, "tools"), y = (v) => lg(clamp(v, 5, 120)), cols = ["f1", "f2", "f3"]; pick(tools, names, 0, (k) => { w = k; go(); });
  go = curves(box, alt, { x: C.days, first: 160, ticks: monthTicks(FIRST, FIRST + C.days.at(-1), 1).map(([v, m]) => [v - FIRST, m]).filter((_, k) => k % 4 === 0), xlab: "2021 to 2022", ylab: "t/h from the landfill", y: [lg(6), lg(110)], rows: [10, 20, 50, 100].map((v) => [lg(v), String(v)]), lines: () => (w ? C.some.map((s, k) => ({ y: s.map(y), colour: cols[k], width: 1.5 })) : [{ y: C.middle.map(y), lo: C.low.map(y), hi: C.high.map(y), colour: "f1" }]), more: (f) => L.days.map((d, k) => `<line x1="${f.X(d)}" x2="${f.X(d)}" y1="${f.Y(y(L.rate[k] / factor(L.error[k])))}" y2="${f.Y(y(L.rate[k] * factor(L.error[k])))}" stroke="var(--f4)" opacity="0.35"/>` + dot(f.X(d), f.Y(y(L.rate[k])), "f4", 3)).join(""), keys: [["f4", "each look, with its error", "dot"], ["f1", "the emission between them"]], tell: (i) => [`${when(C.days[i])}: `, [`${num(C.middle[i], 0)} t/h`], ` (${num(C.low[i], 0)} to ${num(C.high[i], 0)}).`] });
}

// how soon a look is old
function ahead(box, alt) {
  const A = D.ahead, up = (s) => factor(s) - 1; curves(box, alt, { x: A.days, log: true, first: 5, ticks: [[1, "1 day"], [7, "a week"], [30, "30"], [90, "90"]], xlab: "days since the last pass", ylab: "how far off the emission may be (90 %)", y: [0, 0.72], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, `± ${pc(v, 0)}`]), lines: () => [{ y: A.left.map(up), colour: "f1", dots: true }, { y: A.days.map(() => up(A.usual)), colour: "muted", dash: true }, { y: A.days.map(() => up(A.error)), colour: "f4", dash: true }], keys: [["f1", "after one look, if we know the mean"], ["muted", "without any look"], ["f4", "the look alone"]], tell: (i) => [`${daysOf(A.days[i])} after a look the emission is within a factor of `, [num(factor(A.left[i]), 2)], ` of the best guess. Without the look it's ${num(factor(A.usual), 2)}.`] });
}

// what the looks say about the memory
function memory(box, alt) {
  const G = D.grid, top = Math.max(...D.fit.by_last, ...D.common.by_last) * 1.15, r = (f) => `${num(f.ends.last[0], 0)} to ${num(f.ends.last[2], 0)}`; curves(box, alt, { x: G, log: true, first: 13, ticks: [[1, "1 day"], [7, "a week"], [30, "30"], [90, "90"], [365, "a year"]], xlab: "days that the emission remembers", ylab: "chance", y: [0, top], rows: [], lines: () => [{ y: D.fit.by_last, colour: "f4" }, { y: D.common.by_last, colour: "f1" }], keys: [["f4", `our landfill, ${L.days.length} looks`], ["f1", `${D.common.sites} others together, ${D.common.looks} looks`]], tell: (i) => [`${daysOf(G[i])}: ${pc(D.fit.by_last[i], 1)} from our landfill, `, [pc(D.common.by_last[i], 1)], ` from the others. Their ranges: ${r(D.fit)} days, and ${r(D.common)}. The grid ends at 512.`] });
}

// the mean of a year from a few passes
function few(box, alt) {
  const F = D.few, of = (plan) => F.filter((r) => r.plan === plan), names = ["spread over the year", "in two months"]; views(box, names, 1, ["spread", "bunch"].map((plan, j) => (host) => { const R = of(plan); barsOf(host, alt, () => [[R.map((r) => r.held.scatter), "f2"], [R.map((r) => r.held.curve), "f1"]], { ticks: R.map((r, k) => [k, String(r.passes)]), xlab: "looks at the landfill", ylab: "the range holds the year's true mean", top: 1.04, rows: shareRows, first: 3, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0.9)}" y2="${f.Y(0.9)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`, keys: [["f2", "from the scatter of the looks", "dot"], ["f1", "from the curve that forgets", "dot"], ["ink", "what it should be"]], tell: (i) => [`${R[i].passes} looks ${names[j]}: the scatter's range holds the truth in `, [pc(R[i].held.scatter, 0)], ` of the made years, and is ${pc(R[i].wide.scatter, 0)} of it wide. The curve's: `, [pc(R[i].held.curve, 0)], `, ${pc(R[i].wide.curve, 0)} wide.`] }); }));
}

const FIGURES = { curve, ahead, memory, few };
