// ---- tutorial 14.2: the methane bands from the other ones
const [NX, NY] = D.size, NONE = -32768;

// ---- measured against guessed
function cloud(box, alt) {
  const tools = make("div", box, "tools"), names = Object.keys(D.guess), gas = slider(tools, "Methane over every tenth pixel", 0, 5000, 250, 0, gasWords); let name = names[0];
  const N = D.truth.length, hit = (i) => i % 10 === 0, drop = () => between(D.strengths, D.shadow, gas.value);
  const p = plot(box, alt, (W) => { const H = 320, f = frame(W, H, [-140, 90], [-25, 25], { yticks: [], left: 46, xticks: [[-100, "darker"], [0, "typical"], [70, "brighter"]], x: `guessed light at ${num(D.band, 0)} nm`, y: "measured light, against the guess" }), g = D.guess[name], d = drop(); return [H, f.s + rules(f, W, [[-20, "−20 %"], [-10, "−10 %"], [0, "right"], [10, "+10 %"], [20, "+20 %"]]) + boxed("cl", f, W, H, D.truth.map((y, i) => (hit(i) ? "" : `<circle cx="${f.X(g[i]).toFixed(1)}" cy="${f.Y(y - g[i]).toFixed(1)}" r="1.8" fill="var(--f4)" opacity="0.55"/>`)).join("") + D.truth.map((y, i) => (hit(i) ? dot(f.X(g[i]), f.Y(y + d - g[i]), "f1", 3) : "")).join(""))]; });
  key(box, [["f4", "a pixel of the fields", "dot"], ["f1", "one that gets the gas", "dot"]]); const out = quiet(box);
  const go = () => { gas.put(); p.redraw(); const e = Math.sqrt(D.truth.reduce((t, y, i) => t + (y - D.guess[name][i]) ** 2, 0) / N), d = -100 * Math.expm1(drop() / 100); say(out, "The guess is off by ", [`${num(e, 1)} %`], gas.value ? ". The gas takes " : ".", ...(gas.value ? [[`${num(d, 1)} %`], " of the light in this band: ", d > 2 * e ? "you can see it." : d > e ? "you can nearly see it." : "it drowns in the error of the guess."] : [])); };
  choose(tools, names.map((n) => [n, n === "one band" ? `the band at ${num(D.one, 0)} nm` : n]), names[0], (n) => { name = n; go(); })(); gas.input.oninput = go;
}

// ---- how many patterns
function sweep(box, alt) {
  const X = D.sweep.map((r) => lg(r[0])); let i = D.sweep.findIndex((r) => r[0] === 40), what = 0; const tools = make("div", box, "tools"); let f;
  const p = plot(box, alt, (W) => { const H = 270; f = what ? frame(W, H, [-0.05, X.at(-1) + 0.05], [0, 1100], { yticks: [0, 200, 400, 600, 800, 1000], left: 42, xticks: [1, 3, 10, 30, 100].map((v) => [lg(v), v]), x: "patterns", y: "false gas in a pixel, ppm·m" }) : frame(W, H, [-0.05, X.at(-1) + 0.05], [0, 1.6], { yticks: [], left: 42, xticks: [1, 3, 10, 30, 100].map((v) => [lg(v), v]), x: "patterns", y: "the miss, % of the light" });
    const y = (miss, gas) => f.Y(what ? gas : lg(100 * miss)), W3 = [["pairs", "f3"], ["kernel", "f2"]]; return [H, f.s + (what ? "" : rules(f, W, [0, 0.301, 0.699, 1, 1.301].map((v) => [v, `${Math.round(10 ** v)} %`]))) + W3.map(([n, c]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${y(D.ways[n].miss, D.ways[n].false)}" y2="${y(D.ways[n].miss, D.ways[n].false)}" stroke="var(--${c})" stroke-width="2" stroke-dasharray="6 4"/>`).join("") + (what ? "" : `<line x1="${f.L}" x2="${W - f.R}" y1="${y(D.noise)}" y2="${y(D.noise)}" stroke="var(--ink)" stroke-dasharray="2 3"/>`) + line(path(X.map(f.X), D.sweep.map((r) => y(r[1], r[2]))), "f1", 2.8) + upright(f, H, f.X(X[i]), "ink") + dot(f.X(X[i]), y(D.sweep[i][1], D.sweep[i][2]), "f1", 4.5)]; });
  key(box, [["f1", "patterns and a straight line"], ["f2", "the mean of 30 lookalikes"], ["f3", "the one best lookalike"], ["ink", "the camera's noise, for the miss"]]); const out = quiet(box);
  const go = () => { p.redraw(); const r = D.sweep[i]; say(out, [`${r[0]} ${r[0] === 1 ? "pattern" : "patterns"}`], ": the guess is off by ", [`${num(100 * r[1], 1)} %`], ", and a pixel without gas shows ", [`± ${gasWords(r[2])}`], "."); };
  pick(tools, ["the miss", "the false gas"], 0, (n) => { what = n; go(); });
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); });
}

// ---- the map of the error bar
function sure(box, alt) {
  const tools = make("div", box, "tools"), EYE = photo(D.rgb), G = unpack(D.gas, Int16Array), S = unpack(D.sure, Int16Array); let show = 2;
  const m = scene(box, alt, NX, NY, (i, c) => (show === 0 ? EYE(i) : G[i] === NONE ? c.out : show === 1 ? gasInk(c, G[i] * 10, 2500) : blend(c.none, c.more, (S[i] * 10 - 200) / 1400)), (i) => { m.mark(i); if (G[i] === NONE) return say(out, "A cloud, its edge, or dark water."); say(out, "Here we read ", [`${count(G[i] * 10)} ± ${gasWords(S[i] * 10)}`], ", and there is no leak. That's ", [`${num(Math.abs(G[i] / S[i]), 1)} error bars`], " from zero."); }), hint = quiet(box), out = quiet(box);
  const words = ["The fields of Flevoland.", "The false gas, up to 2,500 ppm·m. Orange: more than there is. Blue: less.", "The error bar of the Gaussian process, from 200 ppm·m (pale) to 1,600 (orange)."];
  pick(tools, ["as the eye sees it", "the false gas", "the error bar"], 2, (n) => { show = n; m.go(); say(hint, words[n]); }); say(out, "Point at a pixel.");
}

// ---- said against true
function honest(box, alt) {
  const B = D.bins, top = 100 * Math.ceil((Math.max(...B.flatMap((b) => [b[0], b[1]]), ...D.flat) * 1.05) / 100), flat = D.ways.line.false; let i = 0, f;
  const p = plot(box, alt, (W) => { const H = 300, t = [0, 500, 1000, 1500, 2000, 2500, 3000].filter((v) => v <= top); f = frame(W, H, [0, top], [0, top], { yticks: t, left: 42, xticks: t.map((v) => [v, count(v)]), x: "the error bar says, ppm·m", y: "the false gas is, ppm·m" }); return [H, f.s + line(path([f.X(0), f.X(top)], [f.Y(0), f.Y(top)]), "ink", 1.2, 'stroke-dasharray="4 3"') + D.flat.map((v) => dot(f.X(flat), f.Y(v), "f4", 4)).join("") + line(path(B.map((b) => f.X(b[0])), B.map((b) => f.Y(b[1]))), "f1", 2) + B.map((b, k) => dot(f.X(b[0]), f.Y(b[1]), "f1", k === i ? 7 : 4)).join("")]; });
  key(box, [["f1", "the Gaussian process", "dot"], ["f4", "one error bar for all pixels", "dot"], ["ink", "honest"]]); const out = quiet(box);
  const go = () => { p.redraw(); const b = B[i]; say(out, `Of ten groups of pixels, from sure to unsure, number ${i + 1}: the process says `, [`± ${gasWords(Number(b[0].toPrecision(2)))}`], ", and the false gas spreads by ", [gasWords(Number(b[1].toPrecision(2)))], `. ${num(100 * b[2], 0)} % of the pixels are inside their 95 % range.`); };
  hover(p.svg, (x) => { i = nearest(B.map((b) => b[0]), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B.length - 1); go(); }); go();
}

// ---- a plume in the learning
function eaten(box, alt) {
  const tools = make("div", box, "tools"), K = D.dirty.patterns, shares = D.dirty.shares, s = slider(tools, "Pixels with gas in the scene", 0, shares.length - 1, 1, 1, (v) => pc(shares[v], 0)); let i = K.indexOf(6), f; const E = () => Object.values(D.eaten)[s.value];
  const p = plot(box, alt, (W) => { const H = 240; f = frame(W, H, [0.5, K.at(-1) + 0.5], [0, 1], { yticks: [], left: 46, top: 28, xticks: K.map((k) => [k, k]), x: "patterns, learned from all bands and all pixels", y: "of the plume's shadow is left" }); return [H, f.s + rules(f, W, [[0, "0 %"], [0.5, "50 %"], [1, "100 %"]]) + line(path(K.map(f.X), E().map(f.Y)), "f1", 2.8) + K.map((k, j) => dot(f.X(k), f.Y(E()[j]), "f1", j === i ? 6 : 3.2)).join("")]; }), out = quiet(box);
  const go = () => { s.put(); p.redraw(); say(out, `With ${K[i]} patterns, `, [pc(E()[i], 0)], " of the plume's shadow is left. Learned from clean pixels only, it would be ", [pc(D.eaten[Object.keys(D.eaten)[0]][i], 0)], "."); };
  s.input.oninput = go; hover(p.svg, (x) => { i = nearest(K, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, K.length - 1); go(); }); go();
}

const FIGURES = { cloud, sweep, sure, honest, eaten };
