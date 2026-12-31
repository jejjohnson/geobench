// ---- the four pictures that chapter 2 shows for every kernel: its curve, its matrix, three draws, and one ridge fit to the same cruises
const SEA = DATA.sea, XS = SEA.x, YS = SEA.y, FITTED = SEA.fitted, X0 = XS.slice(0, FITTED), Y0 = YS.slice(0, FITTED), XL = XS.slice(FITTED), YL = YS.slice(FITTED);   // years since 2000, °C; the first 43 cruises are fitted
const MIDDLE = Y0.reduce((a, b) => a + b, 0) / FITTED, DEGREE = "temperature at 10 m, °C";
const rootMean = (v) => Math.sqrt(v.reduce((t, e) => t + e * e, 0) / v.length);
const yearly = (a, b, by = 1) => range(a, b, by).map((v) => [v, `${2000 + v}`]);
const span = (years) => (years < 0.95 ? `${count(years * 365.25)} days` : `${num(years, 1)} years`);
// ridge regression around the mean with a kernel of size one; `ratio` is (noise / size)²
function ridge(k, ratio, x = X0, y = Y0) {
  const n = x.length, mean = y.reduce((a, b) => a + b, 0) / n, L = cholesky(plusRidge(table(x, x, k), ratio)), alpha = solveWith(L, y.map((v) => v - mean)), at = (p) => { let t = mean; for (let i = 0; i < n; i++) t += alpha[i] * k(p, x[i]); return t; };
  const errors = () => { const G = x.map((_, i) => solveWith(L, x.map((_, j) => +(i === j)))), sum = y.reduce((a, b) => a + b, 0); return G.map((r, i) => (dotted(r, y) - ((sum - y[i]) / (n - 1)) * r.reduce((a, b) => a + b, 0)) / r[i]); };   // each reading guessed from the others
  return { at, errors, alpha };
}
// three functions drawn from the kernel on the points `xs`
function draws(k, xs, seed) { const biggest = Math.max(...xs.map((v) => k(v, v))), L = cholesky(plusRidge(table(xs, xs, k), 1e-6 * biggest)); return [0, 1, 2].map((q) => { const e = normals(seed * 97 + q), z = xs.map(() => e()); return xs.map((_, i) => { let t = 0; for (let j = 0; j <= i; j++) t += L[i][j] * z[j]; return t; }); }); }
const cruiseDots = (f, later = true) => X0.map((x, n) => dot(f.X(x), f.Y(Y0[n]), "ink", 3)).join("") + (later ? XL.map((x, n) => `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(YL[n]).toFixed(1)}" r="2.8" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.3"/>`).join("") : "");
const DRAWN = range(-2, 3, 0.025), CURVE = range(-2, 8, 0.02), NEARBY = range(-2, 3, 0.01);
/* `kernels`: { id: { word, k: (a, b, set) => value, set: { ell, ratio, … } } }. `sliders`: which settings can be moved, as { name: [words, low, high, step, show, from the slider to the setting, and back] }.
   `keep`: settings stay when another kernel is chosen. `more(f, set, t0)`: extra lines on the curve. `settle(set)`: computes settings from other settings. */
function recipe(box, alt, { kernels, sliders, size = 4, keep = false, more, tell, settle = () => {} }) {
  const ids = Object.keys(kernels), tools = make("div", box, "tools"); let id = ids[0], set = { size, ...kernels[id].set }, day = 0.5, seed = 1;
  const k = (a, b) => kernels[id].k(a, b, set), levers = {};
  const pictures = make("div", box), [a, b] = halves(pictures, ["The kernel: how alike is each day to one day?", `Its matrix: the ${FITTED} cruises`]), [c, d] = halves(pictures, ["Three curves drawn from it", "One ridge fit"]);
  const curve = plot(a, `${alt} The kernel as a curve`, (W) => {
    const v = NEARBY.map((x) => k(day, x)), top = Math.max(1, ...v), low = Math.min(0, ...v), f = (curve.f = frame(W, 220, [-2, 3], [low - 0.04 * (top - low), 1.06 * top], { yticks: top > 2 ? [0, Math.round(top / 2), Math.round(top)] : [0, 0.5, 1], digits: top > 2 ? 0 : 1, xticks: yearly(-2, 3), x: " ", y: "similarity" }));
    return [220, f.s + plumb(f.X(day), f.Y(low), f.T, "f1") + (more ? more(f, set, day) : "") + line(path(NEARBY.map(f.X), v.map(f.Y)), "f4", 2.4) + dot(f.X(day), f.Y(k(day, day)), "f1", 4)];
  });
  const sheet = make("canvas", b); sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", `${alt} The kernel matrix`); sheet.style.cssText = "display:block;width:100%;max-width:220px;image-rendering:pixelated;margin-top:.6rem"; sheet.width = sheet.height = FITTED;
  const matrix = () => { const K = table(X0, X0, k), top = Math.max(...K.map((r) => Math.max(...r.map(Math.abs)))), g = sheet.getContext("2d"), im = g.createImageData(FITTED, FITTED), zero = rgb("panel"), hi = rgb("f4"), lo = rgb("f1"); K.forEach((r, i) => r.forEach((v, j) => im.data.set([...mix(zero, v < 0 ? lo : hi, Math.abs(v) / top), 255], 4 * (i * FITTED + j)))); g.putImageData(im, 0, 0); };
  make("div", b, "say", `First cruise at the top left, last at the bottom right.`);
  const sample = plot(c, `${alt} Three functions drawn from the kernel`, (W) => { const all = draws(k, DRAWN, seed), top = set.size * Math.max(2.6, ...all.flat().map(Math.abs)), f = frame(W, 220, [-2, 3], [-top, top], { yticks: [-1, 0, 1].map((v) => v * Number((0.7 * top).toPrecision(1))), xticks: yearly(-2, 3), x: " ", y: "°C around the mean" }); return [220, f.s + all.map((v, q) => line(path(DRAWN.map(f.X), v.map((u) => f.Y(set.size * u))), ["f4", "f2", "f3"][q], 1.6)).join("")]; });
  const fitted = plot(d, `${alt} The ridge fit to the cruises`, (W) => { const r = ridge(k, set.ratio), f = frame(W, 220, [-2, 8], [8, 30], { yticks: [10, 15, 20, 25], xticks: yearly(-2, 8, 2), x: " ", y: DEGREE }); return [220, f.s + inside(f, W, 220, line(path(CURVE.map(f.X), CURVE.map((x) => clamp(f.Y(r.at(x)), -400, 800))), "f4", 2)) + cruiseDots(f)]; });
  key(box, [["f4", "the kernel, and its fit"], ["ink", "cruises 1998 to 2001, fitted", "dot"], ["muted", "later cruises, hidden", "dot"]]);
  const out = quiet(box);
  const go = () => { settle(set); matrix(); curve.redraw(); sample.redraw(); fitted.redraw(); const r = ridge(k, set.ratio), left = rootMean(r.errors()), off = rootMean(XL.map((x, n) => r.at(x) - YL[n])); say(out, `${kernels[id].word}: `, ...(tell ? tell(id, set) : []), "each fitted cruise from the others ", [`${num(left, 2)} °C`], ", the later cruises ", [`${num(off, 2)} °C`], "."); };
  const pick = (q) => { const old = set; id = q; set = { size, ...kernels[id].set }; if (keep) for (const n of ["ell", "ratio", "size"]) if (n in old) set[n] = old[n]; for (const [n, l] of Object.entries(levers)) l.value = sliders[n][6](set[n], set); go(); };
  const first = ids.length > 1 ? choose(tools, ids.map((q) => [q, kernels[q].word]), id, pick) : go;
  for (const [n, [words, low, high, step, show, there, back]] of Object.entries(sliders)) { levers[n] = slider(tools, words, low, high, step, back(set[n], set), (v) => show(there(v, set), set)); levers[n].input.oninput = () => { set[n] = there(levers[n].value, set); Object.values(levers).forEach((l) => l.put()); go(); }; }
  const again = button(tools, "Draw again", () => { seed++; sample.redraw(); }); again.setAttribute("aria-label", "Draw three other curves");
  hover(curve.svg, (x) => { day = clamp(curve.f.back(x), -2, 3); curve.redraw(); }, () => { day = 0.5; curve.redraw(); });
  first(); onTheme(matrix);
}
// the usual sliders: a length on a log scale, and the noise in °C next to a kernel of `size` °C
const LENGTH = ["Length", -1.7, 0.7, 0.05, span, (v) => 10 ** v, Math.log10], NOISE = ["Noise", 0.05, 3, 0.05, (r, s) => `${num(s.size * Math.sqrt(r), 2)} °C`, (v, s) => (v / s.size) ** 2, (r, s) => s.size * Math.sqrt(r)];
