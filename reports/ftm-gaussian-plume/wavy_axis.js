// ---- tutorial 3.4: how a plume waves, and a prior on its middle
const D = DATA, size = D.size, rows_ = D.rows, cols_ = D.columns, x0 = D.x;

// ---- pictures of one leak, and their mean
function pictures(box, alt) {
  const names = [...range(1, D.shown, 1).map((k) => ["p" + (k - 1), k === 1 ? "picture 1" : `${k}`]), ...D.counts.map((n) => ["m" + n, `mean of ${n}`])], V = Object.fromEntries(names.map(([n]) => [n, opened(D.maps[n])])), tools = make("div", box, "tools"), host = make("div", box); let w = "p0", hit = null;
  const wide = (v, c) => { let s = 0, m = 0, q = 0; for (let r = 0; r < rows_; r++) { const g = Math.max(v[r * cols_ + c], 0), y = (r - D.zero) * size; s += g; m += g * y; q += g * y * y; } return [m / s, Math.sqrt(Math.max(q / s - (m / s) ** 2, 0)), Math.max(...range(0, rows_ - 1, 1).map((r) => v[r * cols_ + c]))]; };
  const go = scene(host, alt, rows_, cols_, (i) => V[w][i], () => D.full, () => [], (r, c) => { hit = c; tell(); }); key(host, [["f1", `gas, full colour at ${num(D.full, 0)} ppm·m`, "dot"]]); const out = quiet(host);
  const tell = () => { const c = hit ?? nearest(x0, 1000), [m, s, top] = wide(V[w], c); say(out, `${about(x0[c])} m downwind `, [w[0] === "p" ? "this picture's plume is" : "the mean plume is"], ` ${num(s, 0)} m wide (σ), its middle is ${num(Math.abs(m), 0)} m off the wind's line, and the most gas in a pixel is `, [`${about(top)} ppm·m`], "."); };
  pick(tools, names.map(([, t]) => t), 0, (k) => { w = names[k][0]; go(); tell(); }); go(); tell();
}

// ---- two widths add up to the third
function adding(box, alt) {
  const B = D.burst, q = range(0, x0.length - 1, 1); curves(box, alt, { x: x0, first: nearest(x0, 1000), ticks: [0, 2000, 4000].map((v) => [v, num(v, 0)]), xlab: "metres downwind", ylab: "metres (σ)", y: [0, 560], rows: [0, 100, 200, 300, 400, 500].map((v) => [v, num(v, 0)]), lines: () => [{ y: B.mean, colour: "ink" }, { y: B.sway, colour: "f4" }, { y: B.picture, colour: "f1" }], keys: [["ink", `the mean of ${D.count} pictures`], ["f4", "how far the middle goes"], ["f1", "one picture"]], tell: (i) => [`${about(x0[i])} m downwind: `, [`${num(B.picture[i], 0)}² + ${num(B.sway[i], 0)}² = ${num(Math.hypot(B.picture[i], B.sway[i]), 0)}²`], `, and the mean plume is ${num(B.mean[i], 0)} m wide. The most gas in a pixel of the mean is ${pc(B.peak.mean[i] / B.peak.picture[i], 0)} of that in one picture.`] });
}

// ---- draws of the prior
function draws(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), K = 45, step = 100, far = range(1, K, 1).map((k) => k * step); let kind = "matern32";
  const S = slider(tools, "how far it waves σₘ", 50, 600, 10, 200, (v) => `${v} m`), L = slider(tools, "how long it keeps a bend ℓ", 100, 3000, 50, 400, (v) => `${num(v, 0)} m`); let seed = 1, gos;
  const rand = (s) => () => { s |= 0; s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }, corr = (r) => { const q = (Math.sqrt(3) * r) / L.value; return (1 + q) * Math.exp(-q); };
  const cov = (a, b) => S.value ** 2 * (kind === "matern32" ? corr(Math.abs(a - b)) - corr(a) * corr(b) : Math.min(a, b) / L.value);
  const curvesOf = () => { const C = far.map((a) => far.map((b) => cov(a, b))), F = far.map(() => new Float64Array(K)); for (let i = 0; i < K; i++) for (let j = 0; j <= i; j++) { let s = C[i][j] + (i === j ? 1e-6 * S.value ** 2 : 0); for (let k = 0; k < j; k++) s -= F[i][k] * F[j][k]; F[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-9)) : s / F[j][j]; } const r = rand(seed * 7919); return range(1, 6, 1).map(() => { const e = far.map(() => Math.sqrt(-2 * LN(r() + 1e-12)) * Math.cos(2 * Math.PI * r())); return [0, ...far.map((_, i) => F[i].reduce((s, v, k) => s + v * e[k], 0))]; }); };
  let now = curvesOf(); const X = [0, ...far], sd = () => X.map((v) => Math.sqrt(Math.max(cov(v, v), 0))), go = curves(host, alt, { x: X, first: 20, ticks: [0, 1000, 2000, 3000, 4000].map((v) => [v, num(v, 0)]), xlab: "metres downwind", ylab: "metres off the wind's line", y: [-900, 900], rows: [-500, 0, 500].map((v) => [v, num(v, 0)]), lines: () => { const s = sd(); return [{ y: X.map(() => 0), lo: s.map((v) => -1.2816 * v), hi: s.map((v) => 1.2816 * v), colour: "f4", width: 0.01 }, ...now.map((y) => ({ y, colour: "f1", width: 1.6 }))]; }, keys: [["f1", "six middles that the prior finds likely"], ["f4", "where 8 of 10 middles are", "band"]], tell: (i) => [`${num(X[i], 0)} m downwind the prior lets the middle go `, [`±${num(1.2816 * sd()[i], 0)} m`], " in 8 of 10 plumes."] });
  const redo = () => { now = curvesOf(); go(); }; [S, L].forEach((q) => q.input.addEventListener("input", () => { q.put(); redo(); })); pick(tools, ["Matérn", "random walk"], 0, (k) => { kind = ["matern32", "random_walk"][k]; redo(); }); const more = make("button", tools, "choice", "six others"); more.type = "button"; more.addEventListener("click", () => { seed++; redo(); });
}

// ---- cover a part of a real plume
function covered(box, alt) {
  const P = D.told, kinds = ["straight", "matern32"], words = { straight: "a straight line", matern32: "the waving prior" }; views(box, P.map((_, k) => `plume ${k + 1}`), 0, P.map((p) => (h) => views(h, ["a gap", "the far end"], 0, ["gap", "end"].map((w) => (g) => { const G = p[w], at = G.gone.map((v, i) => (v ? i : -1)).filter((i) => i >= 0), put = (v, f = (z) => z) => { const o = p.x.map(() => null); at.forEach((i, k) => (o[i] = f(v[k], k))); return o; }, top = Math.max(...p.y.map((v, i) => Math.abs(v) + 0), ...kinds.flatMap((k) => G[k].says.map((v, i) => Math.abs(v) + (k === "matern32" ? G[k].bar[i] : 0)))) * 1.08, stepY = [50, 100, 200, 500, 1000].find((s) => top / s < 3.2) || 2000;
    curves(g, alt, { x: p.x, first: at[Math.floor(at.length / 2)], ticks: ticksTo(p.x.at(-1)), xlab: "metres downwind", ylab: "middle of the plume, m off its line", y: [-top, top], rows: range(-3, 3, 1).map((k) => k * stepY).filter((v) => Math.abs(v) < top).map((v) => [v, num(v, 0)]), lines: () => [{ y: p.y.map((v, i) => (G.gone[i] ? null : v)), colour: "ink", width: 0.01, dots: true }, { y: put(p.y.filter((_, i) => G.gone[i])), colour: "muted", width: 0.01, dots: true }, { y: put(G.straight.says), colour: "f4", dash: true }, { y: put(G.matern32.says), lo: put(G.matern32.says, (v, k) => v - G.matern32.bar[k]), hi: put(G.matern32.says, (v, k) => v + G.matern32.bar[k]), colour: "f1" }], keys: [["ink", "seen", "dot"], ["muted", "covered", "dot"], ["f4", "a straight line"], ["f1", "the waving prior, and its 80 % bar"]], tell: (i) => { const k = at.indexOf(i); return k < 0 ? [`${num(p.x[i], 0)} m downwind the middle is seen, ${num(p.y[i], 0)} m off the line.`] : [`${num(p.x[i], 0)} m downwind the middle is really at ${num(p.y[i], 0)} m. The straight line says ${num(G.straight.says[k], 0)}, the prior `, [`${num(G.matern32.says[k], 0)} ± ${num(G.matern32.bar[k], 0)} m`], "."]; } }); }))));
}
const ticksTo = (v) => { const s = [500, 1000, 2000].find((q) => v / q < 4.5); return range(0, Math.floor(v / s) * s, s).map((q) => [q, num(q, 0)]); };

// ---- three priors, tried on plumes that they haven't seen
function priors(box, alt) {
  const words = { ruler: "a ruler, or the last middle", straight: "a straight line", random_walk: "a random walk", matern32: "the Matérn prior" }, tint = { ruler: "ink", straight: "f4", random_walk: "f3", matern32: "f1" }, one = (S, where, first) => (h) => rowsOf(h, alt, Object.keys(words).map((k) => ({ words: words[k], half: lg(S[k][where].miss[1]), likely: [lg(S[k][where].miss[0]), lg(S[k][where].miss[2])], real: S[k][where].miss, held: S[k][where].held, colour: tint[k] })), { first, x: [lg(6), lg(1100)], ticks: [10, 30, 100, 300, 1000].map((v) => [lg(v), num(v, 0)]), xlab: "metres off, in the covered part", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + " is off by ", [`${num(r.real[1], 0)} m`], ` in the middle plume, and by ${num(r.real[0], 0)} to ${num(r.real[2], 0)} m in 8 of 10. ${r.held == null ? "It has no error bar" : `Its 80 % bar holds ${pc(r.held, 0)}`}.`] });
  views(box, ["real plumes, a gap", "real plumes, the far end", "simulated, a gap", "simulated, the far end"], 0, [one(D.learned, "gap", 3), one(D.learned, "end", 3), one(D.world, "gap", 3), one(D.world, "end", 3)]);
}

const FIGURES = { pictures, adding, draws, covered, priors };
