// ---- tutorial 3.2: the ground, the lid and the widths
const D = DATA, letterTint = { A: "f1", B: "f1", C: "f3", D: "f4", E: "f4", F: "f4" }, letters = ["A", "B", "C", "D", "E", "F"];
const letterWords = { A: "A, hot and still", B: "B", C: "C", D: "D, windy or cloudy", E: "E", F: "F, clear cold night" };

// ---- gas against height, as real gas plus mirrors
function mirror(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), z = range(0, 1000, 10), lid = D.lid.height; let go;
  const S = slider(tools, "height of the plume σ", 20, 800, 20, 300, (v) => `${v} m`), H = slider(tools, "height of the leak", 0, 300, 10, 100, (v) => `${v} m`), low = (v) => bellOf(v - H.value, S.value), up = (v) => low(v) + bellOf(v + H.value, S.value), all = (v) => range(-20, 20, 1).reduce((s, n) => s + up(v + 2 * n * lid), 0);
  const inside = () => range(0, lid - 5, 5).reduce((s, v) => s + 5 * all(v + 2.5), 0), lost = () => range(-4000, -5, 5).reduce((s, v) => s + 5 * low(v + 2.5), 0), over = () => range(lid, 5000, 5).reduce((s, v) => s + 5 * up(v + 2.5), 0);
  go = tower(host, alt, { z, first: 10, zrows: [0, 250, 500, 750, 1000].map((v) => [v, num(v, 0)]), x: [0, 1.25], xticks: [[0, "0"], [0.5, "50 %"], [1, "100 %"]], xlab: "gas, share of the strongest", height: 290, lines: () => { const top = Math.max(...z.filter((v) => v <= lid).map(all)); return [{ v: z.map((v) => low(v) / top), colour: "muted", dash: true }, { v: z.map((v) => up(v) / top), colour: "f4", dash: true }, { v: z.map((v) => (v <= lid ? all(v) / top : null)), colour: "f1" }]; }, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lid)}" y2="${f.Y(lid)}" stroke="var(--ink)" stroke-width="2"/>` + text(W - f.R - 4, f.Y(lid) - 6, "lid", "end", "ink"), keys: [["muted", "the bell alone"], ["f4", "with a mirror in the ground"], ["f1", "with a mirror in the ground and in the lid"]], tell: () => ["The bell alone puts ", [pc(lost(), 0)], " of the gas under the ground. With the ground as a mirror, ", [pc(over(), 0)], ` is over the lid. With both mirrors, ${pc(inside(), 0)} is between the ground and the lid.`] });
  [S, H].forEach((q) => q.input.addEventListener("input", () => { q.put(); go(); }));
}

// ---- the widths, curves and measurements
function widths(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box); let m = "D", w = 0;
  const gos = []; const one = (what, words, y, yticks) => (h) => { const P = () => D.rows.filter((r) => r.letter === m).flatMap((r) => D.arcs.map((x, a) => [x, r[what][a], r.run]).filter((q) => q[1])); let at = 0; const p = sheet(h, alt, { x: [40, 1000], y, xlog: true, ylog: true, xticks: D.arcs, yticks, xlab: "metres downwind", ylab: words, draw: (X, Y) => letters.map((l) => line(path(D.far.map(X), D.curves[l][what].map(Y)), l === m ? "ink" : "muted", l === m ? 2.6 : 1, `opacity="${l === m ? 1 : 0.5}"`) + text(X(D.far[1]) + 9, Y(D.curves[l][what][10]), "", "start")).join("") + P().map(([x, v], k) => dot(X(x), Y(v), "f1", k === at ? 5.5 : 3)).join("") });
    key(h, [["f1", "a release on one arc", "dot"], ["ink", "the curve of this letter"], ["muted", "the curves of the others"]]); const out = quiet(h), tell = (k) => { at = k; p.redraw(); const q = P()[k], a = D.arcs.indexOf(q[0]), law = what === "wide" ? wideOf(m, q[0]) : tallOf(m, q[0]); say(out, `Release ${q[2]}, ${q[0]} m downwind: the plume is `, [`${num(q[1], q[1] < 10 ? 1 : 0)} m`], ` ${what === "wide" ? "wide" : "tall"} (σ). The curve of ${m} says ${num(law, law < 10 ? 1 : 0)} m.`); }; pointing(p, P, tell); const go = () => tell(Math.min(2, P().length - 1)); go(); gos.push(go); };
  pick(tools, letters, 3, (k) => { m = letters[k]; gos.forEach((g) => g()); });
  views(host, ["across", "up"], 0, [one("wide", "width σ, m", [2, 400], [3, 10, 30, 100, 300]), one("tall", "height σ, m", [0.7, 700], [1, 3, 10, 30, 100, 300])]);
}

// ---- is the gas a bell with height?
function floor(box, alt) {
  const V = D.vertical; tower(box, alt, { z: V.z, first: 20, zrows: [0, 1, 2, 3].map((v) => [v, String(v)]), ylab: "height, in heights σ of the plume", x: [0, 1.08], xticks: [[0, "0"], [0.5, "50 %"], [1, "100 %"]], xlab: "gas, share of the gas at the ground", lines: () => [{ v: V.mean, lo: V.likely[0], hi: V.likely[1], colour: "f1" }, { v: V.z.map((v) => Math.exp(-0.5 * v * v)), colour: "f4", dash: true }], keys: [["f1", `the mean of ${V.count} releases, and 8 of 10 of them`], ["f4", "the bell"]], tell: (i) => [`At ${num(V.z[i], 1)} heights the releases have `, [pc(V.mean[i], 0)], ` of the gas at the ground, and the bell ${pc(Math.exp(-0.5 * V.z[i] ** 2), 0)}.`] });
}

// ---- the strongest gas, measured and said
function score(box, alt) {
  const P = D.rows.flatMap((r) => D.arcs.map((x, a) => [r.peak[a], r.says[a], r.run, x, r.letter])), by = [["all", "all"], ...D.arcs.map((v) => [v, `${v} m`])];
  views(box, by.map((b) => b[1]), 0, by.map(([v], n) => (h) => { const Q = P.filter((q) => v === "all" || q[3] === v), S = n ? D.by_arc[n - 1].peak : D.all.peak; say(make("div", h, "say"), [pc(S.twofold, 0)], ` within a factor of two. In the middle the formula says ${num(S.middle, 2)} times the measured gas.`); cloud(h, alt, { points: Q, range: [0.008, 3000], ticks: [0.01, 0.1, 1, 10, 100, 1000].map((t) => [t, short(t)]), times: 2, colour: "f1", first: nearest(Q.map((q) => +(q[2] === "45")), 1), xlab: "measured, mg/m³", ylab: "said by the formula, mg/m³", keys: [["f1", "a release on one arc", "dot"], ["ink", "no error"], ["muted", "twice, or half"]], tell: (q) => [`Release ${q[2]}, letter ${q[4]}, ${q[3]} m: measured ${short(q[0])} mg/m³, said ${short(q[1])}, `, [`${num(q[1] / q[0], 2)} times`], "."] }); }));
}

// ---- letter by letter
function byletter(box, alt) {
  const rows = letters.map((m) => ({ words: `${letterWords[m]}: ${D.letters[m].releases} releases`, half: D.letters[m].peak.middle, likely: D.letters[m].peak.likely, two: D.letters[m].peak.twofold, colour: letterTint[m] })).map((r) => ({ ...r, real: [r.half, ...r.likely], half: lg(r.half), likely: r.likely.map(lg) }));
  rowsOf(box, alt, rows, { first: 5, x: [lg(0.18), lg(6.5)], ticks: [0.25, 0.5, 1, 2, 4].map((v) => [lg(v), `${v}×`]), xlab: "gas said over gas measured", tell: (r) => [`${r.words}. The middle one is `, [`${num(r.real[0], 2)} times`], ` the measured gas, 8 of 10 are between ${num(r.real[1], 2)} and ${num(r.real[2], 1)} times, and ${pc(r.two, 0)} are within a factor of two.`] });
}

// ---- how far until the lid matters
function lid(box, alt) {
  const L = D.lid, tint = { B: "f1", C: "f3", D: "f4" }, ticks = [[100], [1000], [10000]], at = nearest(L.x, 10000);
  views(box, ["gas over the lid", "gas at the ground"], 0, [(h) => curves(h, alt, { x: L.x, log: true, ticks, first: at, xlab: "metres downwind", ylab: "share of the gas that the formula puts over the lid", y: [0, 1.04], rows: shareRows, lines: () => ["B", "C", "D"].map((m) => ({ y: L[m].over, colour: tint[m] })), keys: ["B", "C", "D"].map((m) => [tint[m], `letter ${m}`]), tell: (i) => [`${about(L.x[i])} m downwind, with a lid at ${L.height} m: `, [`${pc(L.B.over[i], 0)} for B, ${pc(L.C.over[i], 0)} for C`], ` and ${pc(L.D.over[i], 0)} for D.`] }),
    (h) => curves(h, "How many times more gas there is at the ground with a lid at 500 m than without one, for the letters B, C and D. It rises from one, first for B and last for D", { x: L.x, log: true, ticks, first: at, xlab: "metres downwind", ylab: "gas at the ground, times the gas without a lid", y: [0.9, 5.15], rows: [1, 2, 3, 4, 5].map((v) => [v, `${v}×`]), lines: () => ["B", "C", "D"].map((m) => ({ y: L[m].more, colour: tint[m] })), keys: ["B", "C", "D"].map((m) => [tint[m], `letter ${m}`]), tell: (i) => [`${about(L.x[i])} m downwind the lid makes the gas at the ground `, [`${num(L.B.more[i], 1)} times for B, ${num(L.C.more[i], 1)} for C`], ` and ${num(L.D.more[i], 1)} for D what it was.`] })]);
}

const FIGURES = { mirror, widths, floor, score, byletter, lid };
