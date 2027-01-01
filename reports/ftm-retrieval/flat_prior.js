// ---- tutorial 15.2: the matched filter as a retrieval without a guess
const D = DATA, C = D.crop, V = Object.fromEntries(Object.entries(C.maps).map(([n, m]) => [n, signed(m.values, m.scale)]));

// ---- the same map under a guess
function dial(box, alt) {
  const tools = make("div", box, "tools"), g = slider(tools, "The guess: 0 ppm m, give or take", lg(50), 5, 0.01, lg(1.5 * D.sigma), (v) => (v > 4.99 ? "anything" : about(10 ** v))), share = () => (g.value > 4.99 ? 1 : 1 / (1 + (D.sigma / 10 ** g.value) ** 2)), H = D.masses.find((m) => m.name === "H"); let a = 1, hit = null;
  const go = scene(box, alt, C.rows, C.columns, (i) => a * V.filter[i], () => 3000, () => C.marks, (r, c) => { hit = [r, c]; tell(); }); key(box, [["f1", "gas, full colour at 3,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { const v = hit ? a * V.filter[hit[0] * C.columns + hit[1]] : 0, e = Math.sqrt(a) * D.sigma; say(out, "Every pixel keeps ", [pc(a, 0)], ` of its reading, so plume H holds `, [`${count(a * H.filter)} kg`], ` in place of ${count(H.filter)}. The error bar says ± ${count(e)} ppm m.`, ...(hit ? [` This pixel reads ${count(v)}, and stands ${num(v / (a * D.sigma), 1)} times above the map's noise, whatever the guess.`] : [])); };
  g.input.oninput = () => { g.put(); a = share(); go(); tell(); }; g.input.oninput();
}

// ---- patterns of the ground, in the noise or in the state
function twins(box, alt) {
  const T = D.twins.slice(1), P = T.map((t) => lg(t.patterns)); let i = 4, f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-0.05, lg(30) + 0.05], [lg(240), lg(1100)], { yticks: [], left: 48, xticks: [1, 2, 3, 4, 6, 10, 20, 30].map((v) => [lg(v), v]), x: "patterns of the ground", y: "noise of the reading, ppm m" }); const px = P.map(f.X), y = (n) => T.map((t) => f.Y(lg(t[n]))); return [H, f.s + rules(f, W, [300, 500, 1000].map((v) => [lg(v), count(v)])) + line(path([f.X(-0.05), f.X(lg(30) + 0.05)], [f.Y(lg(D.sigma)), f.Y(lg(D.sigma))]), "muted", 1.8, 'stroke-dasharray="4 4"') + upright(f, H, px[i], "ink") + [["flat", "f1"], ["noise", "f4"]].map(([n, c]) => line(path(px, y(n)), c, 2.2) + y(n).map((v, k) => dot(px[k], v, c, k === i ? 5 : 3)).join("")).join("")]; });
  key(box, [["f4", "the spread of each pattern is known"], ["f1", "each pattern may be anything"], ["muted", "the matched filter of 12.2"]]); const out = quiet(box), go = () => { p.redraw(); const t = T[i]; say(out, `With ${t.patterns} pattern${t.patterns > 1 ? "s" : ""} the noise is `, [`${count(t.noise)} ppm m`], ", and it doesn't matter if they're in the noise or in the state. If each of them may be anything it's ", [count(t.flat)], "."); };
  hover(p.svg, (x) => { i = nearest(P, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}

// ---- one step, two steps
function steps(box, alt) {
  const A = D.amounts, L = A.map(lg), sets = [[0, "f1", "one step: the matched filter"], [1, "f4", "two steps"], [2, "f3", "three steps"]]; let i = nearest(L, 4), f;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [2, 4.72], [0.72, 1.03], { yticks: [], left: 48, xticks: tens(2, 4), x: "methane that's there, ppm m", y: "share of it that is read" }); const px = L.map(f.X); return [H, f.s + rules(f, W, [0.8, 0.9, 1].map((v) => [v, pc(v, 0)])) + upright(f, H, px[i], "ink") + sets.map(([n, c]) => { const y = A.map((a, k) => f.Y(D.steps[n][k] / a)); return line(path(px, y), c, 2.2) + dot(px[i], y[i], c, 4.5); }).join("")]; });
  key(box, sets.map(([, c, w]) => [c, w])); const out = quiet(box), go = () => { p.redraw(); const s = (n) => pc(D.steps[n][i] / A[i], 1); say(out, `Of ${about(A[i])} ppm m one step reads `, [s(0)], ", two read ", [s(1)], " and three ", [s(2)], "."); };
  hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, A.length - 1); go(); }); go();
}

// ---- the filter and the full retrieval, on the same piece of desert
function duel(box, alt) {
  const names = ["filter", "full"], tools = make("div", box, "tools"), B = D.both; let n = "filter", hit = null;
  const go = scene(box, alt, C.rows, C.columns, (i) => V[n][i], () => 3000, () => C.marks, (r, c) => { hit = [r, c]; tell(); }); key(box, [["f1", "gas, full colour at 3,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { if (!hit) return say(out, n === "filter" ? `The ground is learned from ${count(D.clean)} clean pixels of the scene. ` : "Each pixel is on its own, with its own water and its own ground. ", "Clean ground scatters by ", [`${count(B[n].scatter)} ppm m`], "."); const i = hit[0] * C.columns + hit[1]; say(out, "This pixel: the filter reads ", [count(V.filter[i])], ", the full retrieval ", [`${count(V.full[i])} ppm m`], "."); };
  pick(tools, ["matched filter", "full retrieval"], 0, (k) => { n = names[k]; hit = null; go(); tell(); });
}

// ---- how many pixels the filter needs
function few(box, alt) {
  const P = D.few.pixels, L = P.map(lg), Q = D.few.noise, own = D.both.full.scatter; let i = 3, f;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [lg(56), lg(3400)], [lg(240), lg(1800)], { yticks: [], left: 48, xticks: [60, 100, 200, 500, 1000, 3000].map((v) => [lg(v), count(v)]), x: "clean pixels that the filter learns from", y: "noise of the reading, ppm m" }); const px = L.map(f.X), y = (k) => Q.map((q) => f.Y(lg(q[k]))); return [H, f.s + rules(f, W, [300, 500, 1000].map((v) => [lg(v), count(v)])) + line(path([f.X(lg(56)), f.X(lg(3400))], [f.Y(lg(own)), f.Y(lg(own))]), "f4", 2.2) + fill(area(px, y(2), y(0)), "f1", 0.2) + line(path(px, y(1)), "f1", 2.2) + upright(f, H, px[i], "ink") + dot(px[i], y(1)[i], "f1", 4.5)]; });
  key(box, [["f1", "the matched filter; the band holds 8 of 10 tries"], ["f4", "the full retrieval, which needs no other pixel"]]); const out = quiet(box), go = () => { p.redraw(); const m = Q[i][1]; say(out, `With ${count(P[i])} clean pixels the filter has a noise of `, [`${count(m)} ppm m`], ". The full retrieval has ", [count(own)], m > own ? ", so it wins." : ", so the filter wins."); };
  hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}

const FIGURES = { dial, twins, steps, duel, few };
