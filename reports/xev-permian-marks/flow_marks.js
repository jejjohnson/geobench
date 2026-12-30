// ---- a flow for the marks: the plumes in ink, the normal law f1, the mixture f3, the flow f4
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const specks = (list, colour, w, o = 1) => `<path d="${list.map(([x, y]) => `M${x.toFixed(1)} ${y.toFixed(1)}h0`).join("")}" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="round" fill="none" opacity="${o}"/>`;
const lg = Math.log10, HUE = { normal: "f1", mixture: "f3", flow: "f4" }, SAY = { normal: "Normal", mixture: "Mixture", flow: "Flow" };
const MASS = [0.1, 1, 10, 100].map((v) => [Math.log(v), v]), LONG = [10, 30, 100, 285].map((v) => [Math.log(v), v]);

// ---- the marks, layer by layer
function layers(box, alt) {
  const P = DATA.path, K = P.length - 1, tools = make("div", box, "tools"), at = slider(tools, "Layers", 0, K, 0.05, 0, (v) => num(v, v % 1 ? 1 : 0));
  const p = plot(box, alt, (W) => {
    const H = Math.min(380, W), t = at.value, a = Math.min(K - 1, Math.floor(t)), u = t - a, f = frame(W, H, [-4, 4], [-4, 4], { yticks: [-3, 0, 3], left: 26, xticks: [-3, 0, 3].map((v) => [v, num(v, 0)]), x: t < 0.5 ? "mass (logarithm, standardised)" : "first number", y: t < 0.5 ? "length (logarithm, standardised)" : "second number" }), now = P[a].map((q, i) => [f.X(q[0] * (1 - u) + P[a + 1][i][0] * u), f.Y(q[1] * (1 - u) + P[a + 1][i][1] * u)]); let s = f.s;
    for (const r of [1, 2, 3]) s += `<ellipse cx="${f.X(0).toFixed(1)}" cy="${f.Y(0).toFixed(1)}" rx="${(f.X(r) - f.X(0)).toFixed(1)}" ry="${(f.Y(0) - f.Y(r)).toFixed(1)}" fill="none" stroke="var(--f1)" stroke-width="1.2" stroke-dasharray="4 4"/>`; const L = DATA.long; return [H, s + specks(now.filter((_, i) => !L[i]), "ink", 3, 0.65) + specks(now.filter((_, i) => L[i]), "f4", 3.4, 0.9)];
  });
  key(box, [["ink", "a plume", "dot"], ["f4", "one with the longest length", "dot"], ["f1", "one, two and three widths of a normal cloud"]]); const out = quiet(box), go = () => { at.put(); p.redraw(); const k = Math.round(at.value), [skew, tied] = DATA.round[k]; say(out, `After ${k} layer${k === 1 ? "" : "s"}: correlation `, [num(tied, 2)], ", largest skewness ", [num(skew, 2)], "."); }; at.input.oninput = go;
  button(tools, "Play", () => { let t0 = null; const move = (now) => { t0 ??= now; const v = still() ? K : Math.min(K, ((now - t0) / 5000) * K); at.input.value = v; go(); if (v < K) requestAnimationFrame(move); }; requestAnimationFrame(move); }); go();
}

// ---- the density of each law, as a map with the plumes on it
function maps(box, alt) {
  let which = "normal", show = false; const G = DATA.maps.normal.length, [ax, ay] = DATA.axes, pick = choose(box, Object.entries(SAY), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = Math.min(400, W), f = frame(W, H, [ax[0], ax[G - 1]], [ay[0], ay[G - 1]], { yticks: [], left: 34, xticks: MASS.map(([v, w]) => [(v - DATA.middle[0]) / DATA.wide[0], w]), x: "methane in the plume, kg", y: "length, m" }), hx = ax[1] - ax[0], hy = ay[1] - ay[0]; let s = "";
    DATA.maps[which].forEach((col, i) => col.forEach((v, j) => { const o = clamp(Math.sqrt(v / 0.6), 0, 1); if (o > 0.05) { const [x0, x1] = [-0.5, 0.5].map((h) => Math.round(clamp(f.X(ax[i] + h * hx), f.L, W - f.R))), [y0, y1] = [0.5, -0.5].map((h) => Math.round(clamp(f.Y(ay[j] + h * hy), f.Y(ay[G - 1]), f.Y(ay[0])))); s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="var(--${HUE[which]})" opacity="${(o * 0.8).toFixed(2)}"/>`; } }));
    return [H, f.s + rows(f, W, LONG.map(([v, w]) => [(v - DATA.middle[1]) / DATA.wide[1], w])) + s + specks(DATA.path[0].map((q) => [f.X(q[0]), f.Y(q[1])]), "ink", 1.8, 0.7)];
  });
  const out = quiet(box), go = () => { p.redraw(); which === "normal" ? say(out, "An ellipse. A good part of it is where there are ", ["no plumes"], ".") : say(out, "On hidden flights: ", [`${num(DATA.gain[which], 2)} nats a plume`], " better than the normal law."); }; show = true; pick();
}

// ---- the tail of the rates
function tail(box, alt) {
  const p = plot(box, alt, (W) => {
    const H = 320, N = DATA.rates.length, f = frame(W, H, [1.3, 4.8], [-1.7, 3.6], { yticks: [], left: 44, xticks: [[2, "100"], [3, "1,000"], [4, "10,000"]], x: "rate, kg/h", y: "plumes that are larger" }); let s = f.s + rows(f, W, [[-1, "0.1"], [0, "1"], [1, "10"], [2, "100"], [3, "1,000"]]) + specks(DATA.rates.map((r, k) => [f.X(lg(r)), f.Y(lg(k + 1))]), "ink", 4.5);
    for (const k of ["normal", "flow"]) { const L = DATA.left[k].filter(([x, y]) => y > 10 ** -1.7 && x > 1.3); s += line(path(L.map(([x]) => f.X(x)), L.map(([, y]) => f.Y(lg(y)))), HUE[k], 2.4); } return [H, s];
  });
  key(box, [["ink", "the plumes of 2019", "dot"], ["f1", "lognormal"], ["f4", "the flow"]]); const out = quiet(box); say(out, "Above 10,000 kg/h the lognormal expects ", [num(DATA.beyond.lognormal, 1)], " plumes, the flow ", [num(DATA.beyond.flow, 1)], `, and ${DATA.beyond.found} came.`); p.redraw();
}

// ---- how much each law loses against the true one, by how many marks it has seen
function study(box, alt) {
  let truth = "mass", show = false; const S = DATA.study, n = S.sizes, pick = choose(box, [["mass", "The masses' own shape"], ["normal", "A normal law"]], truth, (k) => { truth = k; if (show) go(); }), mid = (a) => { const b = [...a].sort((x, y) => x - y), h = b.length >> 1; return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };
  const p = plot(box, alt, (W) => {
    const H = 310, lo = lg(0.0003), hi = lg(1.6), Y = (v) => clamp(lg(Math.max(v, 1e-9)), lo, hi), f = frame(W, H, [lg(22), lg(1400)], [lo, hi], { yticks: [], left: 44, xticks: n.map((v) => [lg(v), count(v)]), x: "marks to learn from", y: "lost against the truth, nats a mark" }); let s = f.s + rows(f, W, [0.001, 0.01, 0.1, 1].map((v) => [lg(v), v]));
    Object.keys(HUE).forEach((k, i) => { const L = S[truth][k]; s += line(path(n.map((v) => f.X(lg(v))), L.map((c) => f.Y(Y(mid(c))))), HUE[k], 2.4) + L.map((c, j) => specks(c.map((v) => [f.X(lg(n[j])) + (i - 1) * 7, f.Y(Y(v))]), HUE[k], 4, 0.55)).join(""); }); return [H, s];
  });
  key(box, Object.keys(HUE).map((k) => [HUE[k], SAY[k].toLowerCase()])); const out = quiet(box), go = () => { p.redraw(); const at = (k, j) => num(mid(S[truth][k][j]), 3); say(out, "With 100 marks the flow loses ", [at("flow", 1)], `, the mixture ${at("mixture", 1)} and the normal law ${at("normal", 1)}. With 1,000 it's ${at("flow", 3)}, ${at("mixture", 3)} and ${at("normal", 3)}.`); }; show = true; pick();
}

const FIGURES = { layers, maps, tail, study };
