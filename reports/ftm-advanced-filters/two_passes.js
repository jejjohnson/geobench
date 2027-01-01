// ---- tutorial 13.4: two passes
const D = DATA;

// ---- the map of each round
function rounds(box, alt) {
  const tools = make("div", box, "tools"), M = Object.fromEntries(Object.entries(D.shown).map(([s, o]) => [s, { truth: opened(o.truth), rounds: o.rounds.map(opened) }])), { rows, columns } = D.shown.across.truth; let side = "along", k = 0, hit = null;
  const more = make("div", box, "tools"), host = make("div", box); host.style.maxWidth = "300px"; const now = () => (k === 6 ? M[side].truth : M[side].rounds[k]), go = scene(host, alt, rows, columns, (i) => now()[i], () => 2000, () => [], (r, c) => { hit = r * columns + c; tell(); }); key(box, [["f1", "gas, full colour at 2,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { const t = M[side].truth; let a = 0, b = 0; now().forEach((v, i) => { if (t[i] > 0) { a += v; b += t[i]; } }); say(out, k === 6 ? "The gas that was put in. " : k ? `After ${k} more round${k > 1 ? "s" : ""}: ` : "First pass: ", ...(k === 6 ? [] : [[pc(a / b, 0)], " of the gas is read. "]), hit == null ? "" : `This pixel reads ${about(now()[hit])} ppm m, and ${about(t[hit])} was put in.`); };
  const again = () => { go(); tell(); }; pick(tools, ["along a column", "across the columns"], 0, (j) => { side = ["along", "across"][j]; again(); });
  pick(more, ["first", "1", "2", "3", "4", "5", "truth"], 0, (j) => { k = j; again(); });
}

// ---- the share by round
function share(box, alt) {
  const tools = make("div", box, "tools"), rates = [...new Set(D.result.map((r) => r.rate))]; let along = true, rate = 10000; const more = make("div", box, "tools"), host = make("div", box), of = () => D.result.find((r) => r.along === along && r.rate === rate);
  const S = { one: "one average for the scene", zeros: "a zero for each column" }; const go = curves(host, alt, { x: [0, 1, 2, 3, 4, 5], ticks: [[0, "first"], [1, "1"], [2, "2"], [3, "3"], [4, "4"], [5, "5"]], first: 2, xlab: "more rounds", ylab: "share of the gas that is read", y: [0, 1.5], rows: [0, 0.5, 1, 1.5].map((v) => [v, pc(v, 0)]),
    lines: () => { const r = of(); return [{ y: r.zeros.left[0], lo: r.zeros.left[1], hi: r.zeros.left[2], colour: "f1", dots: true }, { y: r.zeros.less[0], colour: "f2", dots: true }, { y: r.one.left[0], colour: "f4", dots: true }]; }, keys: [["f1", `${S.zeros}, plume left out`], ["f2", `${S.zeros}, plume taken away`], ["f4", `${S.one}, plume left out`]],
    tell: (i) => { const r = of(); return [`${i ? `After ${i} more round${i > 1 ? "s" : ""}` : "In the first pass"}, `, [pc(r.zeros.left[0][i], 0)], ` is read with the plume left out, ${pc(r.zeros.less[0][i], 0)} with it taken away, and ${pc(r.one.left[0][i], 0)} without zeros per column. If the plume's place were known: ${pc(r.zeros.known, 0)}.`]; } });
  pick(tools, ["along a column", "across the columns"], 0, (j) => { along = !j; go(); }); pick(more, rates.map((r) => `${count(r)} kg/h`), rates.length - 1, (j) => { rate = rates[j]; go(); });
}

// ---- the published plumes
function real(box, alt) {
  const R = D.real; let i = 7, f; const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [-0.6, R.length - 0.4], [0, 3100], { yticks: [], left: 46, xticks: R.map((r, k) => [k, r.name]), x: "plume", y: "mean gas in the plume, ppm m" }); return [H, f.s + rules(f, W, [0, 1000, 2000, 3000].map((v) => [v, count(v)])) + upright(f, H, f.X(i), "muted") + R.map((r, k) => `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${f.Y(r.first)}" y2="${f.Y(r.second)}" stroke="var(--f1)" stroke-width="2"/>` + dot(f.X(k), f.Y(r.first), "muted", 4) + dot(f.X(k), f.Y(r.second), "f1", 4)).join("")]; });
  key(box, [["muted", "first pass", "dot"], ["f1", "second pass, all plumes left out", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; say(out, `Plume ${r.name}, ${r.pixels} pixels: `, [`${about(r.first)} ppm m`], " in the first pass, ", [about(r.second)], ` in the second. The first pass read ${pc(1 - r.first / r.second, 0)} too little.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, R.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

const FIGURES = { rounds, share, real };
