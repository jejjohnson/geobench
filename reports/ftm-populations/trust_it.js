// ---- tutorial 28.5: can you trust the machine? Ask it questions whose answer you know
const D = DATA, R = D.runs, WHO = { right: "Nothing wrong", reads_right: "Forgets misreading", sees_all: "Forgets missed leaks", by_reading: "Sees by the reading", high_line: "Line 25 % too high", too_sure: "Ranges 30 % too narrow", eye_unknown: "Eye not quite known", flights_differ: "Flights differ" }, WHAT = { middle: "middle leak", spread: "spread", pace: "pace", average: "average leak", flow: "gas an hour" };

// forty made campaigns, and what the machine says about each
function asked(box, alt) {
  const tools = make("div", box, "tools"); let k = "right", i = 0, f, p, out, n; pick(tools, ["Nothing wrong", "Forgets misreading", "Forgets missed leaks"], 0, (j) => { k = ["right", "reads_right", "sees_all"][j]; go(); }); const c = () => R[k].first, hit = (j) => { const e = c().ends[j], t = c().true[j]; return t >= e[0] && t <= e[2]; }, y = (v) => f.Y(clamp(lg(v), lg(20), lg(3000)));
  p = plot(box, alt, (W) => { const H = 280, N = c().true.length; f = frame(W, H, [-1, N], [lg(20), lg(3000)], { yticks: [], left: 44, xticks: [[0, "1"], [9, "10"], [19, "20"], [29, "30"], [39, "40"]], x: "made campaigns", y: "the average leak, kg/h" }); return [H, f.s + rules(f, W, [30, 100, 300, 1000].map((v) => [lg(v), short(v)])) + c().true.map((t, j) => `<line x1="${f.X(j)}" x2="${f.X(j)}" y1="${y(c().ends[j][0])}" y2="${y(c().ends[j][2])}" stroke="var(--${hit(j) ? "f4" : "f1"})" stroke-width="${j === i ? 6 : 4}" opacity="${j === i ? 0.8 : 0.45}"/>` + dot(f.X(j), y(t), "ink", 2.8)).join("")]; });
  key(box, [["f4", "the range holds the truth"], ["f1", "it doesn't"], ["ink", "the truth", "dot"]]); out = quiet(box); n = quiet(box);
  function go() { if (!out) return; p.redraw(); const e = c().ends[i]; say(out, `Campaign ${i + 1}, ${c().plumes[i]} plumes: the machine says ${short(e[1])} (${short(e[0])} to ${short(e[2])}) kg/h, and the truth is `, [kgh(c().true[i])], "."); say(n, `The 90 % range holds the truth in `, [`${c().true.filter((_, j) => hit(j)).length} of ${c().true.length}`], ` campaigns here, and in ${pc(R[k].numbers.average.holds[D.levels.indexOf(0.9)], 0)} of all ${count(D.records)}.`); }
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, c().true.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, c().true.length - 1); go(); }); go();
}

// where the truth falls among the draws
function ranks(box, alt) {
  const tools = make("div", box, "tools"); let who = "reads_right", what = "spread", go, note; const B = D.runs.right.numbers.middle.bars.length, flat = D.records / B, half = 1.645 * Math.sqrt(flat * (1 - 1 / B)), q = () => R[who].numbers[what], top = 200;
  const act = () => { if (go) { go(); tellIt(); } }, starts = [choose(tools, Object.entries(WHO), who, (v) => { who = v; act(); }), choose(tools, Object.entries(WHAT), what, (v) => { what = v; act(); })];
  go = barsOf(box, alt, () => [[q().bars.map((v) => Math.min(v, top)), "f4"]], { ticks: [[0, "0"], [(B - 1) / 2, "50"], [B - 1, "99"]], xlab: "draws that lie below the truth, of 99", ylab: "made campaigns", top, rows: [0, 50, 100, 150].map((v) => [v, String(v)]), first: 0, more: (f) => fill(area([f.X(-0.5), f.X(B - 0.5)], [f.Y(flat - half), f.Y(flat - half)], [f.Y(flat + half), f.Y(flat + half)]), "ink", 0.15), keys: [["f4", "made campaigns", "dot"], ["ink", "where 9 of 10 bars end, if all is right", "band"]], tell: (i) => [`Ranks ${Math.round((i * (D.draws + 1)) / B)} to ${Math.round(((i + 1) * (D.draws + 1)) / B) - 1}: `, [`${q().bars[i]} campaigns`], `, ${num(flat, 0)} expected.`] });
  note = quiet(box); const tellIt = () => say(note, `90 % ranges hold the truth in `, [pc(q().holds[D.levels.indexOf(0.9)], 0)], ` of the campaigns. The machine's middle is `, [num(q().off, 2)], " times the truth."); tellIt(); starts.forEach((s) => s());
}

// what the range promises, and what it holds
function holds(box, alt) {
  const tools = make("div", box, "tools"); let who = "too_sure", go; const start = choose(tools, Object.entries(WHO), who, (v) => { who = v; go(); }); const X = [0, ...D.levels, 1], cols = { middle: "f4", spread: "f2", pace: "f3", average: "f1" };
  go = curves(box, alt, { x: X, ticks: shareRows, xlab: "what the range promises", ylab: "what it holds", y: [0, 1.03], rows: shareRows, first: 9, lines: () => [{ y: X, colour: "ink", dash: true, width: 1.4 }, ...Object.entries(cols).map(([w, colour]) => ({ y: [0, ...R[who].numbers[w].holds, 1], colour, width: 2 }))], keys: [["ink", "promise kept"], ...Object.entries(cols).map(([w, c]) => [c, WHAT[w]])], tell: (i) => [`Of ranges that promise ${pc(X[i], 0)}, `, ...Object.keys(cols).flatMap((w, j) => [[pc([0, ...R[who].numbers[w].holds, 1][i], 0)], ` hold the ${WHAT[w]}${j < 3 ? ", " : "."}`])] }); start();
}

// other priors
function swap(box, alt) {
  const S = D.swap, who = { wide: ["knows next to nothing", "f4"], used: ["the prior of this page", "f2"], laser: ["believes the laser's list", "f1"] }, N = S.wide.map((v) => v.plumes); let i = 0, f; const y = (v) => f.Y(clamp(lg(v), lg(5), lg(2000)));
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [-0.5, N.length - 0.5], [lg(5), lg(2000)], { yticks: [], left: 44, xticks: N.map((v, j) => [j, count(v)]), x: "plumes that the machine was shown", y: "the average leak, kg/h" }); return [H, f.s + rules(f, W, [10, 30, 100, 300, 1000].map((v) => [lg(v), short(v)])) + Object.entries(who).map(([k, [, c]], j) => S[k].map((v, n) => `<line x1="${f.X(n) + (j - 1) * 9}" x2="${f.X(n) + (j - 1) * 9}" y1="${y(v.mean[0])}" y2="${y(v.mean[2])}" stroke="var(--${c})" stroke-width="5" opacity="0.3"/>` + dot(f.X(n) + (j - 1) * 9, y(v.mean[1]), c, n === i ? 7 : 5)).join("")).join("")]; });
  key(box, Object.values(who).map(([w, c]) => [c, w, "dot"])); const out = quiet(box), go = () => { p.redraw(); const q = (k) => `${kgh(S[k][i].mean[1]).replace(" kg/h", "")} (${short(S[k][i].mean[0])} to ${short(S[k][i].mean[2])})`; say(out, N[i] ? `After ${count(N[i])} plumes: ` : "Before any plume: ", [q("wide")], " for the one who knows nothing, ", [q("used")], " for ours, ", [q("laser")], " for the one who believes the laser, in kg/h."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, N.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, N.length - 1); go(); }); go();
}

// each real flight, hidden and foretold from the other twelve
function hidden(box, alt) {
  const F = D.flights.flights, tools = make("div", box, "tools"); let k = "one_pace", i = 0, f, p, out, n; pick(tools, ["One pace for all", "A pace for each flight"], 0, (j) => { k = ["one_pace", "own_pace"][j]; go(); }); const hit = (v) => v.came >= v[k][0] && v.came <= v[k][2], top = Math.max(...F.map((v) => Math.max(v.came, v.own_pace[2]))) * 1.05;
  p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [-0.6, F.length - 0.4], [0, top], { yticks: [], left: 40, xticks: F.map((_, j) => [j, String(j + 1)]), x: "flights of spring 2024", y: "plumes" }); return [H, f.s + rules(f, W, [0, 50, 100, 150, 200, 250].filter((v) => v < top).map((v) => [v, String(v)])) + F.map((v, j) => `<line x1="${f.X(j)}" x2="${f.X(j)}" y1="${f.Y(v[k][0])}" y2="${f.Y(v[k][2])}" stroke="var(--${hit(v) ? "f4" : "f1"})" stroke-width="${j === i ? 9 : 6}" opacity="0.45"/>` + dot(f.X(j), f.Y(v.came), "ink", 4)).join("")]; });
  key(box, [["f4", "forecast holds"], ["f1", "forecast fails"], ["ink", "what came", "dot"]]); out = quiet(box); n = quiet(box);
  function go() { if (!out) return; p.redraw(); const v = F[i]; say(out, `Flight ${i + 1}, ${num(v.hours, 1)} hours: forecast ${num(v[k][1], 0)} (${num(v[k][0], 0)} to ${num(v[k][2], 0)}) plumes, `, [`${v.came} came`], "."); say(n, "The 90 % range holds ", [`${D.flights.held[k]} of ${F.length}`], " flights."); }
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, F.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, F.length - 1); go(); }); go();
}

const FIGURES = { asked, ranks, holds, swap, hidden };
