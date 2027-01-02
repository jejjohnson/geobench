// ---- tutorial 4.1: one puff, then many
const D = DATA, Q = D.station.rate, LETTERS = { B: "B, sunny", C: "C, mixed", D: "D, cloudy", F: "F, clear night" }, KEYS = Object.keys(LETTERS);
// gas at the ground on the line of a puff of m kg, in parts per million
const puffGas = (l, m, mid, x) => { const s = wideOf(l, mid), h = tallOf(l, mid); return (PPM * 2 * m * Math.exp(-0.5 * ((x - mid) / s) ** 2)) / ((2 * Math.PI) ** 1.5 * s * s * h); };
const plumeGas = (l, u, x) => (PPM * Q * KG) / (Math.PI * u * wideOf(l, x) * tallOf(l, x));
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, num(v, 0)]);

// ---- one puff from above, and what a nose on the ground reads
function puff(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), R = 41, C = 120, size = 10, t0 = 60; let l = "D";
  const T = slider(tools, "since it was let go", 10, 360, 5, 60, (v) => `${v} s`), U = slider(tools, "wind", 1, 8, 0.5, D.station.wind, (v) => `${num(v, 1)} m/s`), m = Q * KG * 10, mid = () => T.value * U.value;
  const gas = (i) => { const c = (i % C) * size + 5, r = (Math.floor(i / C) - 20) * size; return puffGas(l, m, mid(), c) * Math.exp(-0.5 * (r / wideOf(l, mid())) ** 2); }; let hit = null;
  const go = scene(host, alt, R, C, (i) => Math.sqrt(gas(i)), () => Math.sqrt(puffGas(l, m, t0 * D.station.wind, t0 * D.station.wind)), () => [], (r, c) => { hit = r * C + c; tell(); }); key(host, [["f1", "gas at the ground, seen from above; the leak is at the left edge", "dot"]]); const out = quiet(host);
  const tell = () => { say(out, `After ${T.value} s the puff is ${num(mid(), 0)} m away. It is `, [`${num(wideOf(l, mid()), 0)} m wide and ${num(tallOf(l, mid()), 0)} m tall`], ` (σ), and holds ${num(m, 1)} kg, as it did at the start. In its middle there are ${short(puffGas(l, m, mid(), mid()))} ppm.`); if (hit != null) out.append(` Under your finger: ${short(gas(hit))} ppm.`); };
  sliding([T, U], () => { go(); tell(); }); pick(tools, KEYS.map((k) => LETTERS[k]), 2, (k) => { l = KEYS[k]; go(); tell(); });
}

// ---- a row of puffs against the formula of the plume
function row(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), x = range(20, 1000, 5); let l = "D", go;
  const S = slider(tools, "a puff every", 1, 120, 1, 60, (v) => `${v} s`), P = slider(tools, "seconds later", 0, 1, 0.05, 0.5, (v) => `${num(v * S.value, 0)}`), u = D.station.wind;
  const places = () => range(0, Math.ceil(2200 / (u * S.value)), 1).map((k) => (k + P.value) * u * S.value).filter((v) => v > 1), sum = (v) => places().reduce((a, c) => a + puffGas(l, Q * KG * S.value, c, v), 0);
  const draw = () => { const all = x.map(sum), one = places().filter((c) => c < 1100), full = x.map((v) => plumeGas(l, u, v)); return [...one.slice(0, 60).map((c) => ({ y: x.map((v, i) => puffGas(l, Q * KG * S.value, c, v) / full[i]), colour: "f4", width: 1.1 })), { y: x.map(() => 1), colour: "ink", dash: true }, { y: all.map((v, i) => v / full[i]), colour: "f1" }]; };
  go = curves(host, alt, { x, first: nearest(x, 300), ticks: metres(0, 1000, 250), xlab: "metres downwind", ylab: "gas on the ground, over the plume's formula", y: [0, 3.3], rows: [0, 1, 2, 3].map((v) => [v, num(v, 0)]), lines: draw, keys: [["f4", "each puff"], ["f1", "all puffs together"], ["ink", "the plume's formula"]], tell: (i) => { const g = (u * S.value) / wideOf(l, x[i]); return [`${x[i]} m downwind the puffs are `, [`${num(g, 1)} widths apart`], `. All together they give ${num(sum(x[i]) / plumeGas(l, u, x[i]), 2)} times the plume's formula.`]; } });
  sliding([S, P], () => { P.put(); go(); }); pick(tools, KEYS.map((k) => LETTERS[k]), 2, (k) => { l = KEYS[k]; go(); });
}

// ---- how much a row swings, against the gap in widths
function gap(box, alt) {
  const g = range(0.8, 4, 0.02), wave = (v) => 2 * Math.exp((-2 * Math.PI ** 2) / (v * v)), dots = D.tried.filter(([a, b]) => a > 0.8 && a < 4 && b > 1e-5), tint = { B: "f1", D: "f3", F: "f4" };
  curves(box, alt, { x: g, first: nearest(g, 2), ticks: [1, 1.5, 2, 2.5, 3, 4].map((v) => [v, short(v)]), xlab: "gap between two puffs, in widths σₓ", ylab: "the gas swings by", y: [-4, 0.3], rows: [-4, -3, -2, -1, 0].map((e) => [e, pc(10 ** e, Math.max(0, -e - 2))]), lines: () => [{ y: g.map((v) => lg(wave(v))), colour: "ink" }], more: (f) => dots.map(([a, b, l]) => dot(f.X(a), f.Y(lg(b)), tint[l], 4)).join(""), keys: [["ink", "puffs that stay equally wide"], ["f1", "B, growing puffs", "dot"], ["f3", "D", "dot"], ["f4", "F", "dot"]], tell: (i) => [`Puffs that are ${num(g[i], 1)} widths apart: the gas swings by `, [`± ${pc(wave(g[i]), wave(g[i]) < 0.01 ? 2 : wave(g[i]) < 0.1 ? 1 : 0)}`], " around its mean while the row goes by."] });
}

// ---- seconds between two puffs
function often(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), x = range(0, 60, 1).map((k) => 20 * 250 ** (k / 60)), U = slider(tools, "wind", 1, 10, 0.5, D.station.wind, (v) => `${num(v, 1)} m/s`), tint = { B: "f1", D: "f3", F: "f4" }, every = (l, v) => (D.rule * wideOf(l, v)) / U.value;
  const go = curves(host, alt, { x, log: true, first: nearest(x, 100), ticks: [[20], [100], [500], [2000]], xlab: "metres downwind, from where the row must be smooth", ylab: "seconds between two puffs, at most", y: [-0.7, 3.2], rows: [0, 1, 2, 3].map((e) => [e, short(10 ** e)]), lines: () => Object.keys(tint).map((l) => ({ y: x.map((v) => lg(every(l, v))), colour: tint[l] })), keys: Object.keys(tint).map((l) => [tint[l], LETTERS[l]]), tell: (i) => [`For a smooth row from ${about(x[i])} m on, in ${num(U.value, 1)} m/s, let a puff go every `, [`${short(Number(every("D", x[i]).toPrecision(2)))} s`], ` with the letter D. With B ${short(Number(every("B", x[i]).toPrecision(2)))} s will do, with F it takes ${short(Number(every("F", x[i]).toPrecision(2)))} s.`] });
  sliding([U], go);
}

// ---- the gas arrives
function front(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), t = range(0, 1400, 10), far = [300, 1000, 3000], tint = ["f1", "f3", "f4"], u = D.station.wind; let l = "D", held = {};
  const grow = (v) => { const s = 0.1 * wideOf(l, v), n = Math.ceil((v * 1.9) / s), cum = [0]; for (let k = 1; k <= n; k++) cum.push(cum[k - 1] + puffGas(l, (Q * KG * s) / u, k * s, v)); return t.map((q) => between(range(0, n, 1).map((k) => (k * s) / u), cum, q) / cum[n]); };
  const now = () => (held[l] ??= far.map(grow));
  const go = curves(host, alt, { x: t, first: nearest(t, 330), ticks: [0, 300, 600, 900, 1200].map((v) => [v, num(v / 60, 0)]), xlab: "minutes since the leak began", ylab: "gas, share of the steady plume", y: [0, 1.05], rows: shareRows, lines: () => now().map((y, k) => ({ y, colour: tint[k] })), keys: far.map((v, k) => [tint[k], `${count(v)} m downwind`]), tell: (i) => [`${num(t[i] / 60, 1)} minutes after the start, `, [`${pc(now()[1][i], 0)} of the steady gas`], ` has come to 1 km. At 300 m it is ${pc(now()[0][i], 0)}, at 3 km ${pc(now()[2][i], 0)}.`] });
  pick(tools, KEYS.map((k) => LETTERS[k]), 2, (k) => { l = KEYS[k]; go(); });
}

// ---- the width of a real plume in one picture
function ribbon(box, alt) {
  const x = D.bins, W = D.ribbon;
  views(box, D.clocks, 0, W.map((w, k) => (h) => curves(h, alt, { x, first: 3, ticks: metres(0, 1000, 250).slice(1), xlab: "metres downwind", ylab: "width of the plume, m (σ)", y: [0, 180], rows: metres(0, 150, 50), lines: () => [{ y: x.map((v) => wideOf("B", v)), colour: "f4" }, { y: x.map((v) => wideOf("D", v)), colour: "f3" }, { y: D.masked[k], colour: "f3", dash: true }, { y: w.map((q) => q[1]), lo: w.map((q) => q[0]), hi: w.map((q) => q[2]), colour: "f1", dots: true }], keys: [["f1", "one picture, and 8 of 10 of its rows"], ["f3", "the curve for D; dashed: as the camera would show it"], ["f4", "the curve for B"]], tell: (i) => [`${num(x[i] - 75, 0)} to ${num(x[i] + 75, 0)} m downwind the ribbon is `, [`${num(w[i][1], 0)} m wide`], `. The curves say ${num(wideOf("D", x[i]), 0)} m for D, of which the camera would show ${num(D.masked[k][i], 0)} m, and ${num(wideOf("B", x[i]), 0)} m for B.`] })));
}

const FIGURES = { puff, row, gap, often, front, ribbon };
