// ---- tutorial 15.1: optimal estimation
const D = DATA, X = D.nm, waves = [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), ends = [X[0] - 4, X.at(-1) + 4];
const bell = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2), wide = D.honest[0].wide.sd;

// ---- a guess and a measurement, and the compromise
function opinions(box, alt) {
  const tools = make("div", box, "tools"), g = slider(tools, "The guess: 0 ppm m, give or take", lg(50), lg(20000), 0.01, lg(D.tight), (v) => about(10 ** v)), t = slider(tools, "The light says", 0, 5000, 50, 3000, (v) => `${count(v)} ppm m`); let f, s, a, m, e;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-1200, 6200], [0, 1.12], { yticks: [], left: 12, xticks: [0, 2000, 4000, 6000].map((v) => [v, count(v)]), x: "methane in the plume, ppm m", y: "how well each value fits (top = 1)" }); const xs = range(-1200, 6200, 10), px = xs.map(f.X), hill = (c, sd, ink_, w) => { const y = xs.map((x) => f.Y(bell(x, c, sd))); return fill(area(px, y, px.map(() => f.Y(0))), ink_, 0.16) + line(path(px, y), ink_, w); }; return [H, f.s + hill(0, s, "f4", 1.8) + hill(t.value, wide, "f1", 1.8) + hill(m, e, "ink", 2.4)]; });
  key(box, [["f4", "the guess"], ["f1", "the light"], ["ink", "the answer"]]); const out = quiet(box);
  const go = () => { g.put(); t.put(); s = 10 ** g.value; a = s * s / (s * s + wide * wide); m = a * t.value; e = Math.sqrt(a) * wide; p.redraw(); say(out, "The answer is ", [`${count(m)} ± ${count(e)} ppm m`], ". It takes ", [pc(a, 0)], ` of what the light says, and ${pc(1 - a, 0)} of the guess.`); };
  g.input.oninput = t.input.oninput = go; go();
}

// ---- the walk to a strong plume
function walk(box, alt) {
  const S = D.steps, tools = make("div", box, "tools"), s = slider(tools, "Step", 0, 3, 1, 0, (v) => (v ? count(v) : "the guess")); let f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, ends, [0.52, 1.14], { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: "light, against the same ground without gas" }); const px = X.map(f.X); return [H, f.s + rules(f, W, [0.6, 0.8, 1].map((v) => [v, pc(v, 0)])) + line(path(px, S.share[s.value].map(f.Y)), "f4", 2.4) + S.seen.map((v, k) => dot(px[k], f.Y(v), "f1", 2.8)).join("")]; });
  key(box, [["f1", "the light that arrived", "dot"], ["f4", "the light that the model makes"]]); const out = quiet(box);
  const go = () => { s.put(); p.redraw(); say(out, "The model has ", [`${about(S.gas[s.value])} ppm m`], " of gas in it, and the cost is ", [about(S.cost[s.value])], s.value === 3 ? ". Another step changes nothing." : "."); }; s.input.oninput = go; go();
}

// ---- many pixels with the same plume
function honest(box, alt) {
  const names = ["tight", "wide"], rows = D.honest.find((r) => r.gas === D.plume), tools = make("div", box, "tools"); let n = "tight", f;
  const p = plot(box, alt, (W) => { const H = 270, v = D.shown[n], e = rows[n].sd; f = frame(W, H, [-1, v.length], [0, 3900], { yticks: [], left: 48, xticks: [], x: `${v.length} made-up pixels with the same plume`, y: "methane, ppm m" }); return [H, f.s + rules(f, W, [0, 1000, 2000, 3000].map((k) => [k, count(k)])) + line(path([f.X(-1), f.X(v.length)], [f.Y(D.plume), f.Y(D.plume)]), "ink", 2) + v.map((x, k) => { const ok = Math.abs(x - D.plume) < e, c = ok ? "f4" : "f1"; return line(path([f.X(k), f.X(k)], [f.Y(x - e), f.Y(x + e)]), c, 2) + dot(f.X(k), f.Y(x), c, 3); }).join("")]; });
  key(box, [["ink", "the truth"], ["f4", "its error bar reaches the truth"], ["f1", "it doesn't"]]); const out = quiet(box);
  pick(tools, ["a guess for clean air", "a wide guess"], 0, (k) => { n = names[k]; const r = rows[n]; p.redraw(); say(out, `The ${count(D.pixels)} pixels read ${count(r.mean)} ppm m on average, each `, [`±\u00a0${count(r.sd)}`], ". The error bar holds the truth in ", [pc(r.inside, r.inside < 0.01 ? 0 : 0)], " of them."); });
}

// ---- gas in one layer, and where the answer puts it
function smear(box, alt) {
  const L = D.layers, E = L.edges, n = E.length, TOP = 27, tops = [...E.slice(1), TOP], ADD = 0.3, tools = make("div", box, "tools"), words = ["5.3 nm wide, like Tanager-1", "0.25 nm, like TROPOMI"], keys = ["broad", "fine"]; let w = 0, f; const k = slider(tools, "30 % more methane", 0, n - 1, 1, 0, (i) => (i === n - 1 ? `above ${E[i]} km` : `from ${E[i]} to ${tops[i]} km`));
  const block = (v, colour, o) => v.map((x, i) => { const a = f.X(0), b = f.X(x); return `<rect x="${Math.min(a, b).toFixed(1)}" width="${Math.abs(b - a).toFixed(1)}" y="${f.Y(tops[i]).toFixed(1)}" height="${(f.Y(E[i]) - f.Y(tops[i]) - 1).toFixed(1)}" fill="var(--${colour})" opacity="${o}"/>`; }).join("");
  const p = plot(box, alt, (W) => { const H = 300, A = L[keys[w]].kernel; f = frame(W, H, [-0.06, 0.32], [0, TOP], { yticks: [], left: 44, xticks: [0, 0.1, 0.2, 0.3].map((v) => [v, pc(v, 0)]), x: "methane more than the guess", y: "altitude" }); return [H, f.s + rules(f, W, [0, 5, 10, 15, 20].map((v) => [v, `${v} km`])) + block(E.map((_, i) => (i === k.value ? ADD : 0)), "f1", 0.3) + block(A.map((r) => r[k.value] * ADD), "f4", 0.85)]; });
  key(box, [["f1", "the truth", "band"], ["f4", "the answer"]]); const out = quiet(box), go = () => { k.put(); p.redraw(); const I = L[keys[w]], i = k.value; say(out, "The answer finds ", [pc(I.kernel[i][i], 0)], " of it in the right layer, and ", [pc(I.column[i], 0)], " of it somewhere in the column. This instrument knows ", [num(I.freedom, 1)], " numbers about the methane."); };
  k.input.oninput = go; pick(tools, words, 0, (v) => { w = v; go(); });
}

const FIGURES = { opinions, walk, honest, smear };
