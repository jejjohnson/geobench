// ---- tutorial 12.2: the target
const D = DATA, X = D.nm, B = X.length, waves = [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), ends = [X[0] - 4, X.at(-1) + 4], signedPc = (v, d = 0) => `${v < 0 ? "−" : ""}${pc(Math.abs(v), d)}`;

// ---- the fingerprint, for any Sun
function print(box, alt) {
  const tools = make("div", box, "tools"), names = Object.keys(D.suns), sun = slider(tools, "Sun, from straight up", 0, 70, 1, Math.round(D.angles[0]), (v) => `${num(v, 0)}°`), path_ = (s) => 1 / Math.cos((s * Math.PI) / 180) + 1 / Math.cos((D.angles[1] * Math.PI) / 180), take = (a) => 1 - Math.exp(1000 * a); let i = nearest(X, 2370), f, now;
  const at = (s) => X.map((_, k) => between(D.path, names.map((n) => D.suns[n][k]), path_(s)));
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, ends, [0, 0.033], { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: "light that 1,000 ppm m more would take" }); const px = X.map(f.X); return [H, f.s + rules(f, W, [0, 0.01, 0.02, 0.03].map((v) => [v, pc(v, 0)])) + upright(f, H, px[i], "ink") + line(path(px, D.suns[0].map((a) => f.Y(take(a)))), "muted", 1.6, 'stroke-dasharray="4 3"') + line(path(px, now.map((a) => f.Y(take(a)))), "f1", 2.2) + px.map((x, k) => dot(x, f.Y(take(now[k])), "f1", 2.6)).join("")]; });
  key(box, [["f1", "this Sun"], ["muted", "Sun straight up"]]); const out = quiet(box), go = () => { sun.put(); now = at(sun.value); p.redraw(); say(out, `The light goes through the plume ${num(path_(sun.value), 2)} times its thickness. At ${count(X[i])} nm 1,000 ppm m take `, [pc(take(now[i]), 2)], " of the light that's left."); };
  sun.input.oninput = go; hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B - 1); go(); }); go();
}

// ---- the fingerprint as the satellite saw it
function seen(box, alt) {
  const tools = make("div", box, "tools"), S = D.seen; let n = 0, i = nearest(X, 2370), f;
  const p = plot(box, alt, (W) => { const H = 270, r = n ? [-0.032, 0.032] : [-0.1, 0.03], [a, b] = n ? [S.rest, S.fitted_rest] : [S.ratio, S.fitted]; f = frame(W, H, ends, r, { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: n ? "ln of the light, smooth part taken out" : "ln of the light, plume against ground" }); const px = X.map(f.X); return [H, f.s + rules(f, W, (n ? [-0.02, 0, 0.02] : [-0.08, -0.04, 0]).map((v) => [v, num(v, 2)])) + upright(f, H, px[i], "ink") + line(path(px, b.map(f.Y)), "f4", 2, 'stroke-dasharray="5 4"') + line(path(px, a.map(f.Y)), "f1", 2.2)]; });
  key(box, [["f1", `seen, average of ${S.pixels} rich pixels`], ["f4", `computed for ${about(S.amount)} ppm m`]]); const out = quiet(box);
  const go = () => { p.redraw(); n ? say(out, "Without the smooth part the two have a correlation of ", [num(S.alike, 2)], `, and methane explains ${pc(1 - (S.left / S.without) ** 2, 0)} of its ups and downs (their variance).`) : say(out, `At ${count(X[i])} nm the plumes are `, [pc(1 - Math.exp(S.ratio[i]))], " darker than ground like it, and methane explains ", [pc(1 - Math.exp(S.fitted[i]))], "."); };
  pick(tools, ["as seen", "smooth part taken out"], 0, (k) => { n = k; go(); }); hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B - 1); go(); });
}

// ---- strong plumes read too small
function strong(box, alt) {
  const A = D.amounts, L = A.map(lg), sets = [["light", "f1", "plain light"], ["log", "f4", "logarithm of the light"], ["10000", "f3", "logarithm, target made for 10,000"]], of = (n) => D.curves[n].map((v, k) => v / A[k]); let i = nearest(L, 4), f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [2, 5.12], [0.3, 1.12], { yticks: [], left: 48, xticks: tens(2, 5), x: "methane that's there, ppm m", y: "share of it that the filter reads" }); const px = L.map(f.X); return [H, f.s + rules(f, W, [0.4, 0.6, 0.8, 1].map((v) => [v, pc(v, 0)])) + upright(f, H, px[i], "ink") + sets.map(([n, c]) => line(path(px, of(n).map(f.Y)), c, 2.2) + dot(px[i], f.Y(of(n)[i]), c, 4.5)).join("")]; });
  key(box, sets.map(([, c, w]) => [c, w])); const out = quiet(box), go = () => { p.redraw(); say(out, `Of ${about(A[i])} ppm m, plain light reads `, [pc(of("light")[i], 0)], ", the logarithm ", [pc(of("log")[i], 0)], ", and a target made for 10,000 ppm m ", [pc(of("10000")[i], 0)], "."); };
  hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, A.length - 1); go(); }); go();
}

// ---- bright and dark ground
function bright(box, alt) {
  const V = D.bright.level, G = D.gas, sets = [["light", "f1", "plain light"], ["log", "f4", "logarithm of the light"]]; let i = 0, f;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [V[0] - 0.02, V.at(-1) + 0.02], [600, 1240], { yticks: [], left: 48, xticks: [0.8, 0.9, 1, 1.1].map((v) => [v, num(v, 1)]), x: "brightness of the ground, average = 1", y: `what the filter reads of ${count(G)} ppm m` }); const px = V.map(f.X); return [H, f.s + rules(f, W, [600, 800, 1000, 1200].map((v) => [v, count(v)])) + upright(f, H, px[i], "ink") + sets.map(([n, c]) => { const y = D.bright[n].gas.map(f.Y); return line(path(px, y), c, 2.2) + px.map((x, k) => dot(x, y[k], c, k === i ? 5 : 3)).join(""); }).join("")]; });
  key(box, sets.map(([, c, w]) => [c, w])); const out = quiet(box), go = () => { p.redraw(); say(out, `On ground of ${num(V[i], 2)} times the average brightness, ${count(G)} ppm m read as `, [count(D.bright.light.gas[i])], " with plain light and as ", [count(D.bright.log.gas[i])], " with its logarithm."); };
  hover(p.svg, (x) => { i = nearest(V, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, V.length - 1); go(); }); go();
}

const FIGURES = { print, seen, strong, bright };
