// ---- waves of a year as features. `bessel(j, z)`: exp(-z) I_j(z), the weights of the periodic kernel
const bessel = (j, z) => { let s = 0; for (let i = 0; i < 400; i++) { const a = (Math.PI * (i + 0.5)) / 400; s += Math.exp(z * (Math.cos(a) - 1)) * Math.cos(j * a); } return s / 400; };
const waved = (d, q) => { let s = 0; for (let j = 0; j < q.length; j++) s += q[j] * Math.cos(2 * Math.PI * j * d); return s; };
const yearRound = (d, ell) => Math.exp(-2 * (Math.sin(Math.PI * d) / ell) ** 2), bell = (d, ell) => Math.exp(-0.5 * (d / ell) ** 2);
function weights(box, alt) {
  const set = { K: 3, ell: 0.5, ratio: 0.1 }, both = (a, b, s) => waved(a - b, s.q), flat = (K) => range(0, K, 1).map(() => 1 / (K + 1));
  recipe(box, alt, {
    size: 3, keep: true, kernels: { bessel: { word: "The right weights", k: both, set }, equal: { word: "Equal weights", k: both, set: { ...set, equal: true } }, target: { word: "The periodic kernel itself", k: (a, b, s) => yearRound(a - b, s.ell), set } },
    sliders: { K: ["Waves", 1, 12, 1, (v) => `${v}, so ${2 * v + 1} features`, (v) => v, (v) => v], ell: ["Length", -0.7, 0.4, 0.05, (v) => num(v, 2), (v) => 10 ** v, Math.log10], ratio: NOISE },
    settle: (s) => { s.K = Math.round(s.K); s.q = s.equal ? flat(s.K) : range(0, s.K, 1).map((j) => (j ? 2 : 1) * bessel(j, 1 / s.ell ** 2)); },
    more: (f, s, t) => line(path(NEARBY.map(f.X), NEARBY.map((x) => f.Y(yearRound(x - t, s.ell)))), "muted", 1.4, 'stroke-dasharray="4 3"'),
  });
}

// ---- sines on a box from -half to half. The data are between -1 and 1
const spectrumOf = (w, ell) => Math.sqrt(2 * Math.PI) * ell * Math.exp(-0.5 * (w * ell) ** 2);
function edge(box, alt) {
  const ELL = 0.2, tools = make("div", box, "tools"), M = slider(tools, "Sines", 2, 60, 1, 25, (v) => `${v}`), H = slider(tools, "The box ends at", 1, 2, 0.05, 1, (v) => `±${num(v, 2)}`), xs = range(-2, 2, 0.01), [a, b] = halves(box, ["The kernel around one place", "The similarity of each place to itself"]); let t = 0.8;
  const pair = (x, y) => { const h = H.value; let s = 0; for (let j = 1; j <= M.value; j++) { const w = (Math.PI * j) / (2 * h); s += (spectrumOf(w, ELL) / h) * Math.sin(w * (x + h)) * Math.sin(w * (y + h)); } return s; }, within = () => xs.filter((x) => Math.abs(x) <= H.value + 1e-9), wall = (f) => [-H.value, H.value].map((x) => plumb(f.X(x), f.Y(-0.25), f.T, "f1", "")).join("") + `<rect x="${f.X(-1).toFixed(1)}" width="${(f.X(1) - f.X(-1)).toFixed(1)}" y="${f.T}" height="${(f.Y(-0.25) - f.T).toFixed(1)}" fill="var(--muted)" opacity="0.1"/>`;
  const draw = (g, exact, hold) => (W) => { const f = (hold.f = frame(W, 230, [-2, 2], [-0.25, 1.25], { yticks: [0, 0.5, 1], digits: 1, xticks: [-2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]), x: "x", y: "similarity" })), q = within(); return [230, f.s + wall(f) + line(path(xs.map(f.X), xs.map((x) => f.Y(exact(x)))), "muted", 1.4, 'stroke-dasharray="4 3"') + line(path(q.map(f.X), q.map((x) => f.Y(clamp(g(x), -0.25, 1.25)))), "f4", 2.4)]; };
  const one = plot(a, alt, (W) => { const h = draw((x) => pair(t, x), (x) => bell(x - t, ELL), around)(W); return [h[0], h[1] + dot(around.f.X(t), around.f.Y(clamp(pair(t, t), -0.25, 1.25)), "f1", 4)]; }), two = plot(b, "The similarity of each place to itself: one in the middle, and zero at the wall", draw((x) => pair(x, x), () => 1, {}));
  key(box, [["f4", "from the sines"], ["muted", "the RBF that we want"], ["f1", "the ends of the box"], ["muted", "where the data are", "band"]]); const out = quiet(box);
  const go = () => { one.redraw(); two.redraw(); const at_ = range(-1, 1, 0.1), worst = Math.max(...at_.flatMap((x) => at_.map((y) => Math.abs(pair(x, y) - bell(x - y, ELL))))); say(out, "Between −1 and 1 the kernel is wrong by at most ", [worst < 0.0005 ? "less than 0.001" : num(worst, 3)], "."); };
  M.input.oninput = () => { M.put(); go(); }; H.input.oninput = () => { H.put(); go(); }; hover(one.svg, (x) => { t = clamp(around.f.back(x), -1, 1); one.redraw(); }, () => { t = 0.8; one.redraw(); }); go();
}
const around = {};

// ---- Legendre polynomials, and the weights that make them an RBF
function project(box, alt) {
  const tools = make("div", box, "tools"), M = slider(tools, "Polynomials", 1, 30, 1, 12, (v) => `${v}`), L = slider(tools, "Length of the RBF", 0.1, 1, 0.05, 0.2, (v) => num(v, 2)), n = 160, turns = range(0, n - 1, 1).map((i) => (Math.PI * (i + 0.5)) / n), nodes = turns.map(Math.cos), xs = range(-1, 1, 0.01);
  // Fejér's rule: exact for the products of these polynomials
  const share = turns.map((a) => (2 / n) * (1 - 2 * range(1, n / 2, 1).reduce((s, j) => s + Math.cos(2 * j * a) / (4 * j * j - 1), 0)));
  const poly = (x, m) => { const p = [1, x]; for (let k = 1; k < m - 1; k++) p.push(((2 * k + 1) * x * p[k] - k * p[k - 1]) / (k + 1)); return p.slice(0, m).map((v, k) => v * Math.sqrt(k + 0.5)); };
  const [a, b] = halves(box, ["The weights S", "The kernel around x = 0.4"]); let S, only = false; const sheet = make("canvas", a); sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", "The matrix of the weights"); sheet.style.cssText = "display:block;width:100%;max-width:230px;image-rendering:pixelated";
  const solve = () => { const m = M.value, P = nodes.map((x) => poly(x, m)), KP = nodes.map((x) => { const r = new Float64Array(m); nodes.forEach((y, j) => { const k = bell(x - y, L.value) * share[j]; for (let i = 0; i < m; i++) r[i] += k * P[j][i]; }); return r; }); S = range(0, m - 1, 1).map((i) => range(0, m - 1, 1).map((j) => { let s = 0; for (let q = 0; q < n; q++) s += P[q][i] * KP[q][j] * share[q]; return s; })); };
  const matrix = () => { const m = M.value, top = Math.max(...S.flat().map(Math.abs)); sheet.width = sheet.height = m; const g = sheet.getContext("2d"), im = g.createImageData(m, m), zero = rgb("panel"), hi = rgb("f2"), lo = rgb("f1"); S.forEach((r, i) => r.forEach((v, j) => im.data.set([...mix(zero, v < 0 ? lo : hi, only && i !== j ? 0 : Math.abs(v) / top), 255], 4 * (i * m + j)))); g.putImageData(im, 0, 0); };
  scale(a, "negative", "positive", (t) => (t < 0.5 ? mix(rgb("panel"), rgb("f1"), 1 - 2 * t) : mix(rgb("panel"), rgb("f2"), 2 * t - 1)));
  const curve = plot(b, alt, (W) => { const f = frame(W, 250, [-1, 1], [-0.5, 1.5], { yticks: [0, 0.5, 1], digits: 1, xticks: [-1, 0, 1].map((v) => [v, num(v, 0)]), x: "x", y: "similarity" }), at0 = poly(0.4, M.value), u = at0.map((_, j) => at0.reduce((s, v, i) => s + (only && i !== j ? 0 : v * S[i][j]), 0)); return [250, f.s + plumb(f.X(0.4), f.Y(-0.5), f.T, "f1") + line(path(xs.map(f.X), xs.map((x) => f.Y(bell(x - 0.4, L.value)))), "muted", 1.4, 'stroke-dasharray="4 3"') + inside(f, W, 250, line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(dotted(poly(x, M.value), u), -3, 4)))), "f4", 2.4))]; });
  key(box, [["f4", "from the polynomials"], ["muted", "the RBF that we want"]]);
  const go = () => { solve(); matrix(); curve.redraw(); }; choose(tools, [["full", "All weights"], ["diagonal", "Only the diagonal"]], "full", (k) => { only = k === "diagonal"; go(); })(); M.input.oninput = () => { M.put(); go(); }; L.input.oninput = () => { L.put(); go(); }; onTheme(matrix);
}

// ---- patterns learned from the profiles of 42 cruises
const P = DATA.patterns, Z = P.depth, DEPTHS = [10, 20, 50, 100, 200, 400], INKS = ["f2", "f1", "f3"], twice = (z) => Math.log2(z / 10);
const downward = (W, H, [x0, x1], xticks, x) => { const f = frame(W, H, [x0, x1], [0, 1], { left: 40, yticks: [], xticks, x, y: " " }), Y = (z) => f.T + (twice(z) / twice(400)) * (H - f.T - f.B); f.s += DEPTHS.map((z) => `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(z).toFixed(1)}" y2="${Y(z).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, Y(z) + 4, z === 10 ? "10 m" : z, "end")).join(""); return { ...f, Y }; };
const patternKernel = (R) => { const noise = P.variance.slice(R).reduce((a, b) => a + b, 0) / (Z.length - R); return { noise, K: Z.map((_, i) => Z.map((_, j) => { let s = 0; for (let r = 0; r < R; r++) s += (P.variance[r] - noise) * P.shape[r][i] * P.shape[r][j]; return s; })) }; };
function modes(box, alt) {
  const tools = make("div", box, "tools"), R = slider(tools, "Patterns", 1, 5, 1, 3, (v) => `${v}`), [a, b] = halves(box, ["The three largest patterns", "The kernel that they make"]);
  const one = plot(a, alt, (W) => { const f = downward(W, 270, [-2, 5], [-2, 0, 2, 4].map((v) => [v, num(v, 0)]), "°C, for one standard deviation"); return [270, f.s + plumb(f.X(0), f.Y(400), f.T, "muted") + INKS.map((c, r) => { const sign = P.shape[r][0] < 0 ? -1 : 1, v = P.shape[r].map((s) => sign * s * Math.sqrt(P.variance[r])); return line(path(v.map(f.X), Z.map(f.Y)), c, r < R.value ? 2.4 : 1, r < R.value ? "" : 'opacity="0.35"') + v.map((x, i) => dot(f.X(x), f.Y(Z[i]), c, r < R.value ? 3 : 1.5)).join(""); }).join("")]; });
  key(a, INKS.map((c, r) => [c, ["first", "second", "third"][r]])); const sheet = make("canvas", b); sheet.width = sheet.height = Z.length; sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", "Correlation between each two of the ten depths"); sheet.style.cssText = "display:block;width:100%;max-width:230px;image-rendering:pixelated"; make("div", b, "say", "Correlation between each two depths: 10 m at the top left, 400 m at the bottom right."); scale(b, "−1", "1", (t) => (t < 0.5 ? mix(rgb("panel"), rgb("f1"), 1 - 2 * t) : mix(rgb("panel"), rgb("f4"), 2 * t - 1))); const out = quiet(box);
  const matrix = () => { const { K, noise } = patternKernel(R.value), g = sheet.getContext("2d"), n = Z.length, im = g.createImageData(n, n), zero = rgb("panel"); K.forEach((r, i) => r.forEach((v, j) => { const c = (v + (i === j ? noise : 0)) / Math.sqrt((K[i][i] + noise) * (K[j][j] + noise)); im.data.set([...mix(zero, rgb(c < 0 ? "f1" : "f4"), Math.abs(c)), 255], 4 * (i * n + j)); })); g.putImageData(im, 0, 0); };
  const go = () => { one.redraw(); matrix(); const { noise } = patternKernel(R.value); say(out, `${R.value} ${R.value > 1 ? "patterns hold" : "pattern holds"} `, [`${num(100 * P.share[R.value - 1], 1)} %`], " of the variance. What is left is noise of ", [`${num(Math.sqrt(noise), 2)} °C`], " at each depth."); }; R.input.oninput = () => { R.put(); go(); }; onTheme(matrix); go();
}
function fillIn(K, noise, seen, v) { const L = cholesky(seen.map((i) => seen.map((j) => K[i][j] + (i === j ? noise : 0)))), g = solveWith(L, seen.map((i) => v[i] - P.mean[i])); return Z.map((_, i) => P.mean[i] + seen.reduce((s, j, q) => s + K[i][j] * g[q], 0)); }
function profile(box, alt) {
  const SEEN = Z.flatMap((z, i) => (P.seen.includes(z) ? [i] : [])), [size, ell, noise] = P.rbf, wide = Z.map((a) => Z.map((b) => size ** 2 * bell(twice(a) - twice(b), ell))), off = (g, v) => g.flatMap((x, i) => (SEEN.includes(i) ? [] : [x - v[i]]));
  const tools = make("div", box, "tools"), which = slider(tools, "Cruise", 1, P.cruises.length, 1, P.first, (v) => new Date(Date.UTC(2000, 0, 1) + P.cruises[v - 1].year * 365.2422 * 864e5).toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" })), R = slider(tools, "Patterns", 1, 5, 1, 3, (v) => `${v}`);
  const ways = (v) => { const { K, noise: n } = patternKernel(R.value); return { patterns: fillIn(K, n, SEEN, v), rbf: fillIn(wide, noise ** 2, SEEN, v) }; };
  const p = plot(box, alt, (W) => { const v = P.cruises[which.value - 1].v, f = downward(W, 330, [12, 27], [12, 15, 18, 21, 24, 27].map((t) => [t, num(t, 0)]), "temperature, °C"), w = ways(v), curve = (g, c, more) => line(path(g.map((t) => clamp(f.X(t), f.L, W)), Z.map(f.Y)), c, 2.2, more); return [330, f.s + curve(P.mean, "muted", 'stroke-dasharray="4 3"') + curve(w.rbf, "f1") + curve(w.patterns, "f4") + v.map((t, i) => (SEEN.includes(i) ? dot(f.X(t), f.Y(Z[i]), "ink", 5) : `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(Z[i]).toFixed(1)}" r="3.6" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.3"/>`)).join("")]; });
  key(box, [["ink", "the two readings that we see", "dot"], ["muted", "hidden readings (open circles)", "dot"], ["f4", "from the patterns"], ["f1", "RBF over doublings"], ["muted", "the mean profile"]]); const out = quiet(box);
  const go = () => { p.redraw(); const v = P.cruises[which.value - 1].v, w = ways(v), all = (k) => rootMean(P.cruises.flatMap((c) => off(ways(c.v)[k], c.v))); say(out, "Error of this cruise: patterns ", [`${num(rootMean(off(w.patterns, v)), 2)} °C`], ", RBF ", [`${num(rootMean(off(w.rbf, v)), 2)} °C`], `. Of all ${P.cruises.length}: patterns `, [`${num(all("patterns"), 2)} °C`], ", RBF ", [`${num(all("rbf"), 2)} °C`], "."); }; for (const s of [which, R]) s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- the same kernel from other features
function rotate(box, alt) {
  const tools = make("div", box, "tools"), A = slider(tools, "Turn by", 0, 90, 5, 30, (v) => `${v}°`), xs = range(0, 1, 0.01), ticks = [[0, "Jan"], [0.25, "Apr"], [0.5, "Jul"], [0.75, "Oct"]], [a, b] = halves(box, ["Two features", "Their kernel, around the first of July"]), pairOf = (x) => { const c = Math.cos(2 * Math.PI * x), s = 0.5 * Math.sin(4 * Math.PI * x) + 0.3, t = (A.value * Math.PI) / 180; return [Math.cos(t) * c - Math.sin(t) * s, Math.sin(t) * c + Math.cos(t) * s]; };
  const one = plot(a, alt, (W) => { const f = frame(W, 220, [0, 1], [-1.6, 1.6], { yticks: [-1, 0, 1], xticks: ticks, x: " ", y: " " }), v = xs.map(pairOf); return [220, f.s + [0, 1].map((i) => line(path(xs.map(f.X), v.map((q) => f.Y(q[i]))), ["f2", "f1"][i], 2.2)).join("")]; }), two = plot(b, "The kernel doesn't change", (W) => { const f = frame(W, 220, [0, 1], [-1.6, 1.6], { yticks: [-1, 0, 1], xticks: ticks, x: " ", y: "similarity" }), u = pairOf(0.5); return [220, f.s + plumb(f.X(0.5), f.Y(-1.6), f.T, "f1") + line(path(xs.map(f.X), xs.map((x) => f.Y(dotted(u, pairOf(x))))), "f4", 2.4)]; });
  key(box, [["f2", "first feature"], ["f1", "second feature"], ["f4", "the kernel"]]); A.input.oninput = () => { A.put(); one.redraw(); two.redraw(); };
}

const FIGURES = { weights, edge, project, modes, profile, rotate };
