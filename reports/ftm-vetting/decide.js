// ---- tutorial 18.9: a cut, a p-value or a likelihood ratio
const D = DATA, SCORES = [["ratio", "f1", "misfit ratio with the covariance"], ["misfit", "f4", "shape misfit D"], ["more", "f2", "likelihood ratio"], ["top", "f3", "strongest pixel"]];
const kindWords = (k) => { const [a, r] = k.split(" "); return a === "leak" ? `our leaks of ${about(+r)} kg/h` : a === "known" ? "published or known gas" : "false finds"; };
function fixed(box, alt) {
  const R = [["one cut", "misfit under 0.3"], ["p-value", "p of at most 5 %"], ["p-value of the ratio", "the same, with the covariance"]], tools = make("div", box, "tools"), host = make("div", box); let r = R[0][0]; const sum = (s, test) => Object.entries(D.fixed[`${r} ${s}`]).filter(([k]) => test(k)).reduce(([a, b], [, [x, y]]) => [a + x, b + y], [0, 0]);
  const go = bars(host, alt, { rows: () => SCENES.map(([s, w]) => { const l = sum(s, (k) => k.startsWith("leak")), f = sum(s, (k) => k.startsWith("false")); return { words: w, l, f, bars: [[l[0] / l[1], "f1"], [f[0] / f[1], "f2"]] }; }), keys: [["f1", "our leaks that pass", "dot"], ["f2", "false finds that pass", "dot"]], xlab: "share that passes", tell: (q) => [`${q.words[0].toUpperCase() + q.words.slice(1)}: `, [`${q.l[0]} of ${q.l[1]}`], " leaks pass, and ", [`${q.f[0]} of ${q.f[1]}`], " false finds."] }); pick(tools, R.map((x) => x[1]), 0, (k) => { r = R[k][0]; go(); });
}
function alike(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), show = (s) => {
    host.replaceChildren(); const x = D.nm[s]; let row = nearest(x, 2300); const go = curves(host, alt, { x, first: row, ticks: [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), xlab: "wavelength, nm", ylab: "how much a channel errs together with the chosen one", y: [-1.05, 1.05], rows: [-1, -0.5, 0, 0.5, 1].map((v) => [v, num(v, 1)]), lines: () => [{ y: D.alike[s][row], colour: "f1", dots: true }], tell: (i) => { if (row !== i) { row = i; setTimeout(go, 0); } const near = (d) => num(D.alike[s][i][i + d < x.length ? i + d : i - d], 2); return [`The channel at ${count(x[i])} nm, and how much others err with it: the next one `, [near(1)], ", five further ", [near(5)], ". For independent noise they'd all be near zero."]; } });
  };
  pick(tools, SCENES.map((x) => x[1]), 1, (k) => show(SCENES[k][0]));
}
function race(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box); let s = "city"; const X = D.race.city.misfit.curve.map((v) => v[0]);
  const go = curves(host, alt, { x: X, first: 2, ticks: [0, 0.25, 0.5, 0.75].map((v) => [v, v ? pc(v, 0) : "0"]), xlab: "false finds that pass", ylab: "leaks that are kept", y: [0, 1.02], rows: shareRows, lines: () => SCORES.map(([k, c]) => ({ y: D.race[s][k].curve.map((v) => v[1]), colour: c, dots: true })), keys: SCORES.map(([, c, w]) => [c, w]), tell: (i) => [`If ${pc(X[i], 0)} of the false finds may pass, leaks kept: `, ...SCORES.flatMap(([k, , w], n) => [n ? ", " : "", [pc(D.race[s][k].curve[i][1], 0)], ` by the ${w}`]), "."] });
  pick(tools, SCENES.map((x) => x[1]), 1, (k) => { s = SCENES[k][0]; go(); });
}
function moved(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), K = SCORES.slice(0, 3); let k = "misfit"; const names = Object.fromEntries(SCENES), all = SCENES.flatMap(([h]) => SCENES.filter(([a]) => a !== h).map(([a]) => [h, a]));
  const go = bars(host, alt, { rows: () => all.map(([h, a]) => { const r = D.moved[`${k} ${h} ${a}`]; return { words: `learned in the ${names[h]}, used in the ${names[a]}`, r, bars: [[r.leak, "f1"], [r.false, "f2"]] }; }), mark: D.at, keys: [["f1", "leaks kept", "dot"], ["f2", "false finds passed", "dot"]], xlab: "share", tell: (q) => [`A cut ${q.words}: `, [pc(q.r.false, 0)], ` of the false finds pass, where ${pc(D.at, 0)} were promised, and `, [pc(q.r.leak, 0)], " of the leaks are kept."] }); pick(tools, [1, 0, 2].map((i) => SCORES[i][2]), 0, (j) => { k = SCORES[[1, 0, 2][j]][0]; go(); });
}
const FIGURES = { fixed, alike, race, moved };
