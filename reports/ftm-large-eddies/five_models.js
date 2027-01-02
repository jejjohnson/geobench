// ---- tutorial 6.4: one leak through five models
const D = DATA, WORDS = { plume: "the plume", puffs: "puffs", particles: "particles", grid: "the grid", eddies: "large eddies", mean: "large eddies" }, tint = { plume: "f2", puffs: "f3", particles: "f3", grid: "f4", eddies: "f1", mean: "f1" };
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, count(v)]), west = Math.round(-D.x[0] / (D.x[1] - D.x[0])), middleRow = nearest(D.y, 0), leak = () => [{ row: middleRow, column: west, size: 1.2 }];
const widthAt = (V, columns, m) => { const c = nearest(D.x, m); let a = 0, b = 0, s = 0; D.y.forEach((y, r) => { const v = Math.max(V[r * columns + c], 0); s += v; a += v * y; b += v * y * y; }); return [Math.sqrt(b / s - (a / s) ** 2), a / s]; };

// ---- the mean from above
function means(box, alt) {
  const N = ["mean", "plume", "particles", "grid"];
  views(box, N.map((n) => WORDS[n]), 0, N.map((n) => (h) => { const m = D.means[n], V = opened(m); let hit = null; const go = scene(h, alt, m.rows, m.columns, (i) => V[i], () => 600, leak, (r, c) => { hit = r * m.columns + c; tell(); }); go(); key(h, [["f1", "gas, full colour at 600 ppm m; 4.8 by 2.5 km", "dot"]]); const out = quiet(h); const tell = () => { say(out, `${WORDS[n][0].toUpperCase() + WORDS[n].slice(1)}: 1 km downwind the mean plume is `, [`${num(widthAt(V, m.columns, 1000)[0], 0)} m wide`], "."); if (hit != null) out.append(` Under your finger: ${about(Math.max(V[hit], 0))} ppm m.`); }; tell(); }));
}

// ---- the mean along the wind
function along(box, alt) {
  const N = ["plume", "particles", "grid"], x = D.far, L = D.along, one = (k, y, rows, lab, words) => (h) => curves(h, alt, { x, first: nearest(x, 1000), ticks: metres(0, 3000, 1000), xlab: "metres downwind", ylab: lab, y, rows, lines: () => (k === "wide" ? ["eddies", ...N] : N).map((n) => ({ y: x.map((v, i) => (v < 150 ? null : k === "wide" ? L[n].wide[i] : lg(Math.max(L[n][k][i], 1e-12) / L.eddies[k][i]))), colour: tint[n] })), keys: (k === "wide" ? ["eddies", ...N] : N).map((n) => [tint[n], WORDS[n]]), tell: (i) => { const v = (n) => (k === "wide" ? `${num(L[n].wide[i], 0)} m` : `${num(L[n][k][i] / L.eddies[k][i], 2)} times`); return [`${count(x[i])} m downwind ${words}`, [`the plume ${v("plume")}`], `, particles ${v("particles")} and the grid ${v("grid")}.${k === "wide" ? ` The large eddies say ${v("eddies")}.` : ""}`]; } });
  const fold = [0.33, 0.5, 1, 2, 3].map((v) => [lg(v), v === 0.33 ? "⅓" : v === 0.5 ? "½" : `${v}`]);
  views(box, ["how wide", "gas on the axis", "gas at the ground"], 0, [one("wide", [0, 720], metres(0, 600, 200), "width of the mean plume, m (σ)", "the models say: "), one("axis", [lg(0.3), lg(3.3)], fold, "gas from above on the axis, over the large eddies'", "the axis has, against the large eddies: "), one("ground", [lg(0.3), lg(6)], [...fold, [lg(5), "5"]], "gas in the lowest cubes, over the large eddies'", "the ground has, against the large eddies: ")]);
}

// ---- a picture at a time
function one(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "station", 0, D.eddies.length - 1, 1, 2, (v) => `${v + 1}`), E = D.eddies.map(opened), P = D.puffs.map(opened), still = Object.fromEntries(["plume", "particles", "grid"].map((n) => [n, opened(D.means[n])])), { rows, columns } = D.eddies[0]; let n = "puffs";
  const top = make("div", box), a = scene(top, alt, rows, columns, (i) => E[S.value][i], () => 800, leak, () => {}); key(top, [["f1", "the picture: large eddies, half an hour after the start; full colour at 800 ppm m", "dot"]]);
  const t2 = make("div", box, "tools"), low = make("div", box), now = () => (n === "puffs" ? P[S.value] : still[n]), b = scene(low, alt, rows, columns, (i) => now()[i], () => 800, leak, () => {}); key(low, [["f1", "what the model says about it", "dot"]]); const out = quiet(low);
  const go = () => { a(); b(); const r = widthAt(E[S.value], columns, 1000), m = widthAt(now(), columns, 1000); say(out, `Station ${S.value + 1}. 1 km downwind the gas in the picture is ${num(r[0], 0)} m wide. ${WORDS[n][0].toUpperCase() + WORDS[n].slice(1)} say${n === "puffs" || n === "particles" ? "" : "s"} ${num(m[0], 0)} m, and ${n === "puffs" || n === "particles" ? "put" : "puts"} its middle `, [`${num(Math.abs(r[1] - m[1]), 0)} m`], " beside the real one."); };
  sliding([S], go); pick(t2, ["puffs", "the plume", "particles", "the grid"], 0, (k) => { n = ["puffs", "plume", "particles", "grid"][k]; go(); });
}

// ---- the gas that goes over a line
function stops(box, alt) {
  const L = D.line, N = ["plume", "puffs", "particles", "grid"], mean = (q) => q[0].map((_, i) => q.reduce((a, r) => a + r[i], 0) / q.length), P = { plume: L.plume, particles: L.particles, grid: L.grid, puffs: mean(L.puffs) }, E = mean(L.eddies), low = E.map((_, i) => Math.min(...L.eddies.map((r) => r[i]))), high = E.map((_, i) => Math.max(...L.eddies.map((r) => r[i]))); let n = "grid", i0 = 19;
  const tools = make("div", box, "tools"), host = make("div", box);
  const draw = () => { host.replaceChildren(); curves(host, alt, { x: L.minutes, first: i0, ticks: [0, 15, 30, 45, 60, 75, 90].map((v) => [v, `${v}`]), xlab: "minutes since the leak began", ylab: `gas that goes over a line ${count(D.at / 1000)} km away, share of the leak`, y: [0, 2.6], rows: [0, 0.5, 1, 1.5, 2, 2.5].map((v) => [v, `${v}`]), lines: () => [{ y: E, lo: low, hi: high, colour: "f1" }, { y: P[n], colour: tint[n] === "f1" ? "ink" : tint[n] }], keys: [["f1", "large eddies, the mean of twelve leaks and all of them"], [tint[n], WORDS[n]]], tell: (i) => [`After ${num(L.minutes[i], 0)} minutes the large eddies carry `, [pc(E[i], 0)], ` of the leak over the line (${pc(low[i], 0)} to ${pc(high[i], 0)} at single stations), and ${WORDS[n]} ${pc(P[n][i], 0)}.`] }); };
  pick(tools, N.map((v) => WORDS[v]), 0, (k) => { n = N[k]; draw(); });
}

// ---- the meadow
function meadow(box, alt) {
  const A = [50, 100, 200, 400, 800], N = ["plume", "particles", "grid"];
  views(box, ["by day", "by night"], 0, ["day", "night"].map((w) => (h) => curves(h, alt, { x: A, log: true, first: 4, ticks: A.map((v) => [v]), xlab: "metres downwind", ylab: "said over measured, the middle release", y: [lg(0.3), lg(3.3)], rows: [0.33, 0.5, 1, 2, 3].map((v) => [lg(v), v === 0.33 ? "⅓" : v === 0.5 ? "½" : `${v}`]), lines: () => N.map((n) => ({ y: D.meadow[n][w].map(lg), colour: tint[n], dots: true })), keys: N.map((n) => [tint[n], WORDS[n]]), tell: (i) => [`${A[i]} m downwind, ${w === "day" ? "by day" : "by night"}: the plume says `, [`${num(D.meadow.plume[w][i], 2)} times`], ` what the samplers had, particles ${num(D.meadow.particles[w][i], 2)} times and the grid ${num(D.meadow.grid[w][i], 2)} times.`] })));
}

const FIGURES = { means, along, one, stops, meadow };
