// ---- tutorial 15.3: methane, water and the ground in one retrieval
const D = DATA, X = D.nm, waves = [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), ends = [X[0] - 4, X.at(-1) + 4], DAYS = ["farmland", "farmland_later"], DATES = ["26 April", "3 May"], C = D.crop;
const signedPc = (v, d = 0) => `${v < 0 ? "−" : v > 0 ? "+" : ""}${pc(Math.abs(v), d)}`;

// ---- three reasons to be dark
function causes(box, alt) {
  const tools = make("div", box, "tools"), S = D.slopes, K = D.shapes, n = K.length; let f; const g = slider(tools, "Methane, ppm m more", 0, 5000, 100, 2000, (v) => count(v)), w = slider(tools, "Water more", 0, 50, 1, 20, (v) => `${v} %`), b = slider(tools, "Bend of the ground", -5, 5, 0.1, 2, (v) => `${num(v, 1)} %`);
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, ends, [-0.17, 0.07], { yticks: [], left: 48, xticks: waves, x: "wavelength, nm", y: "change of the light" }); const px = X.map(f.X), y = (v) => v.map((x) => f.Y(Math.exp(x) - 1)), a = S.gas.map((s) => (s * g.value) / 1e4), h = S.water.map((s) => s * Math.log1p(w.value / 100)), c = K[2].map((s) => (s * b.value) / 100); return [H, f.s + rules(f, W, [-0.15, -0.1, -0.05, 0, 0.05].map((v) => [v, signedPc(v)])) + line(path(px, y(a)), "f1", 2) + line(path(px, y(h)), "f4", 2) + line(path(px, y(c)), "f3", 2) + line(path(px, y(a.map((v, k) => v + h[k] + c[k]))), "ink", 2.6)]; });
  key(box, [["f1", "methane"], ["f4", "water"], ["f3", "the ground"], ["ink", "what arrives: all three at once"]]); const out = quiet(box), go = () => { [g, w, b].forEach((s) => s.put()); p.redraw(); say(out, "The satellite sees only the thick line. At 2,370 nm methane takes ", [pc(1 - Math.exp((S.gas[nearest(X, 2370)] * g.value) / 1e4))], " of the light and the extra water ", [pc(1 - Math.exp(S.water[nearest(X, 2370)] * Math.log1p(w.value / 100)))], "."); };
  [g, w, b].forEach((s) => { s.input.oninput = go; }); go();
}

// ---- the same fields, read in five ways
function ways(box, alt) {
  const names = ["green", "gas", "water", "ground", "all", "filter"], words = ["the fields", "gas only", "+ water", "+ ground", "all three", "matched filter"], tools = make("div", box, "tools"), V = Object.fromEntries(names.map((n) => [n, signed(C.maps[n].values, C.maps[n].scale)])), R = C.rows, N = C.columns; let n = "all", hit = null;
  const go = pixelMap(box, alt, N, R, (i) => { const v = V[n][(R - 1 - Math.floor(i / N)) * N + (i % N)]; return n === "green" ? ["f3", clamp(v, 0, 1)] : [v > 0 ? "f1" : "f4", Math.abs(v) / 5000]; }, (i) => { hit = (R - 1 - Math.floor(i / N)) * N + (i % N); tell(); });
  const keys = make("div", box), out = quiet(box), tell = () => { if (n === "green") return say(out, hit === null ? "Green is crops, white is bare soil or water." : `Greenness of this pixel: ${num(V.green[hit], 2)}.`); const W = D.ways[n]; say(out, "Two thirds of the pixels lie within ", [`± ${about(W.scatter)} ppm m`], ". Crops read ", [`${count(Math.abs(W.kinds[2] - W.kinds[0]))} ${W.kinds[2] > W.kinds[0] ? "more" : "less"}`], " than bare soil.", hit === null ? "" : ` This pixel reads ${count(V[n][hit])}.`); };
  pick(tools, words, 4, (k) => { n = names[k]; keys.replaceChildren(); key(keys, n === "green" ? [["f3", "green plants", "dot"]] : [["f1", "more methane than the middle pixel, full colour at 5,000 ppm m", "dot"], ["f4", "less", "dot"]]); go(); tell(); });
}

// ---- how freely the ground may bend
function bends(box, alt) {
  const tools = make("div", box, "tools"), T = D.sweep[DAYS[0]].map((r) => r.terms); let day = 0, i = 4, f; const S = () => D.sweep[DAYS[day]];
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [0.6, 12.4], [lg(190), lg(11000)], { yticks: [], left: 52, xticks: T.map((v) => [v, v]), x: "shapes that the ground may have", y: "methane, ppm m" }); const px = T.map(f.X), y = (g) => S().map((r) => f.Y(lg(g(r)))), sets = [[(r) => r.said, "f4"], [(r) => r.scatter, "f1"]]; return [H, f.s + rules(f, W, [500, 1000, 3000, 10000].map((v) => [lg(v), count(v)])) + upright(f, H, px[i], "ink") + sets.map(([g, c]) => line(path(px, y(g)), c, 2.2) + y(g).map((v, k) => dot(px[k], v, c, k === i ? 5 : 3)).join("")).join("")]; });
  key(box, [["f1", "how far the pixels scatter"], ["f4", "the error bar that the retrieval gives"]]); const out = quiet(box), go = () => { p.redraw(); const r = S()[i]; say(out, `With ${r.terms} shape${r.terms > 1 ? "s" : ""} the pixels scatter by `, [`${about(r.scatter)} ppm m`], ` and the error bar says ${about(r.said)}. The misfit is ${num(r.misfit, 1)}, and crops read `, [`${about(Math.abs(r.kinds[2] - r.kinds[0]))} ${r.kinds[2] > r.kinds[0] ? "more" : "less"}`], " than bare soil."); };
  hover(p.svg, (x) => { i = nearest(T, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, T.length - 1); go(); }); pick(tools, DATES, 0, (k) => { day = k; go(); });
}

// ---- the same leftover twice
function leftover(box, alt) {
  let i = nearest(X, 2300), f; const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, ends, [-0.019, 0.019], { yticks: [], left: 48, xticks: waves, x: "wavelength, nm", y: "light that arrived, over the best fit" }); const px = X.map(f.X); return [H, f.s + rules(f, W, [-0.01, 0, 0.01].map((v) => [v, signedPc(v)])) + upright(f, H, px[i], "ink") + DAYS.map((d, k) => line(path(px, D.left[d].map(f.Y)), k ? "f4" : "f1", 2)).join("")]; });
  key(box, [["f1", DATES[0]], ["f4", DATES[1]]]); const out = quiet(box), go = () => { p.redraw(); say(out, `At ${count(X[i])} nm the fit is off by `, [signedPc(D.left[DAYS[0]][i], 1)], ` on ${DATES[0]} and by `, [signedPc(D.left[DAYS[1]][i], 1)], ` on ${DATES[1]}. The noise of one pixel is ${pc(D.noise, 1)}.`); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go();
}

const FIGURES = { causes, ways, bends, leftover };
