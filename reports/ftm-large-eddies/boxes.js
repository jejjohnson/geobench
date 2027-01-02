// ---- tutorial 6.1: the plume on a grid
const D = DATA, U = D.station.wind, SIZES = ["100", "50", "25"];
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, count(v)]);

// ---- a row of boxes: what crosses each wall in a step
function walls(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), N = 30, S = slider(tools, "steps", 0, 24, 1, 8, (v) => `${v}`), C = slider(tools, "of a box, the way of the wind in a step", 0.1, 1.3, 0.1, 0.5, (v) => num(v, 1)); let fine = 0, f;
  const first = range(0, N - 1, 1).map((i) => (i >= 2 && i < 6 ? 1 : 0));
  const step = (c, s) => { const at = (i) => c[clamp(i, 0, N - 1)], face = (i) => { const a = at(i) - at(i - 1), b = at(i + 1) - at(i); return at(i) + (fine && a * b > 0 ? ((1 - s) * a * b) / (a + b) : 0); }; return c.map((v, i) => v - s * (face(i) - (i ? face(i - 1) : 0))); };
  const now = () => { let c = first; for (let k = 0; k < S.value; k++) c = step(c, C.value); return c; };
  const p = plot(host, alt, (W) => { const H = 250; f = frame(W, H, [0, N], [-0.5, 1.5], { yticks: [], left: 30, xticks: [0, 10, 20, 30].map((v) => [v, `${v}`]), x: "boxes", y: "gas in a box" }); const c = now(), move = S.value * C.value, w = f.X(1) - f.X(0), id = "w" + Math.random().toString(36).slice(2, 8);
    return [H, f.s + rules(f, W, [[0, "0"], [1, "1"]]) + boxed(id, f, W, H, c.map((v, i) => `<rect x="${f.X(i) + 0.5}" width="${w - 1}" y="${f.Y(Math.max(v, 0))}" height="${Math.abs(f.Y(0) - f.Y(v))}" fill="var(--${v < 0 ? "f4" : "f1"})" opacity="0.75"/>`).join("") + line(path([0, 2 + move, 2 + move, 6 + move, 6 + move, N].map(f.X), [0, 0, 1, 1, 0, 0].map(f.Y)), "ink", 1.8, 'stroke-dasharray="5 4"'))]; });
  key(host, [["f1", "gas on the grid", "dot"], ["f4", "less than none", "dot"], ["ink", "where the wind has taken it"]]); const out = quiet(host);
  const go = () => { p.redraw(); const c = now(), s = c.reduce((a, b) => a + b, 0), low = Math.min(...c), high = Math.max(...c); say(out, `All boxes together hold ${num(s, 2)}, as at the start (4). The fullest box has `, [Math.abs(high) > 99 ? "more than 99" : num(high, 2)], low < -0.01 ? `, and one has ${Math.abs(low) > 99 ? "less than −99" : num(low, 2)}. The step is too long.` : " of the 1 it began with."); };
  sliding([S, C], go); pick(tools, ["the nearest box tells", "two neighbours tell"], 0, (k) => { fine = k; go(); });
}

// ---- the budget of the whole grid
function budget(box, alt) {
  const B = D.budget, t = B.time.map((v) => v / 60);
  curves(box, alt, { x: t, first: nearest(t, 20), ticks: [0, 5, 10, 15, 20, 25].map((v) => [v, `${v}`]), xlab: "minutes since the leak began", ylab: "kilograms of methane", y: [0, 660], rows: metres(0, 600, 200), lines: () => [{ y: B.let_go, colour: "ink", dash: true }, { y: B.there, colour: "f1" }, { y: B.left, colour: "f4" }], keys: [["ink", "let go"], ["f1", "in the boxes"], ["f4", "gone through the eastern wall"]], tell: (i) => [`After ${num(t[i], 1)} minutes the station has let go ${num(B.let_go[i], 1)} kg. ${num(B.there[i], 1)} kg are in the boxes and ${num(B.left[i], 1)} kg have left. `, [`${num(Math.abs(B.let_go[i] - B.there[i] - B.left[i]), 2)} kg`], " are missing."] });
}

// ---- maps from above
function blob(box, alt) {
  const far = [300, 2000], words = ["100 m, as plumax does it", "100 m, one box", "25 m, as plumax does it", "25 m, one box"], names = ["usual_100", "one_100", "usual_25", "one_25"], full = 1000, { west, side } = D.box;
  views(box, words, 0, names.map((n) => (h) => {
    const r = D.runs[n], m = r.map, V = opened(m), d = r.x[1] - r.x[0]; let hit = null;
    const rows = range(0, m.rows - 1, 1), name = (i) => { const c = i % m.columns, y = (Math.floor(i / m.columns) - Math.floor(m.rows / 2)) * d; return `${count(r.x[c])} m east of the leak and ${count(Math.abs(y))} m beside its line`; };
    const at = nearest(r.x, 500), mid = Math.floor(m.rows / 2);
    scene(h, alt, m.rows, m.columns, (i) => V[i], () => full, () => [], (a, b) => { hit = a * m.columns + b; tell(); })(); key(h, [["f1", `gas, full colour at ${count(full)} ppm m; the leak is ${count(-west)} m from the left edge`, "dot"]]); const out = quiet(h);
    const tell = () => { say(out, "500 m downwind the plume is ", [`${num(r.wide[at], 0)} m wide`], ` (σ). The same mixing without boxes makes it ${num(Math.sqrt((2 * D.k[0] * 500) / U), 0)} m.`); if (hit != null) out.append(` Under your finger, ${name(hit)}: ${about(Math.max(V[hit], 0))} ppm m.`); }; tell();
  }));
}

// ---- the gas on the ground, over the formula with the same mixing
function near(box, alt) {
  const x = range(0, 60, 1).map((k) => 100 * 30 ** (k / 60)), tint = { 100: "f2", 50: "f4", 25: "f1" }, get = (n) => { const r = D.runs[n], a = r.x.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0), xs = a.map((i) => r.x[i]), q = a.map((i) => r.ground[i] / r.says[i]); return x.map((v) => (v < xs[0] ? null : between(xs, q, v))); };
  const L = Object.fromEntries(["usual", "one"].map((b) => [b, Object.fromEntries(SIZES.map((s) => [s, get(`${b}_${s}`)]))])), one = (v) => (v == null ? "no" : `${num(v, 2)} of`);
  curves(box, alt, { x, log: true, first: nearest(x, 200), ticks: [[100], [300], [1000], [3000]], xlab: "metres downwind", ylab: "gas in the lowest box, over the formula", y: [0, 1.15], rows: shareRows, lines: () => SIZES.flatMap((s) => [{ y: L.usual[s], colour: tint[s], dash: true }, { y: L.one[s], colour: tint[s] }]), keys: [...SIZES.map((s) => [tint[s], `boxes of ${s} m`]), ["ink", "line: the leak fills one box; dashed: plumax's own choice"]], tell: (i) => [`${about(x[i])} m downwind, with boxes of 50 m: if the leak fills one box, the grid has `, [`${num(L.one[50][i], 2)} of the gas`], ` that the formula says. With plumax's own choice it has ${num(L.usual[50][i], 2)}. With boxes of 100 m: ${L.one[100][i] == null ? "nothing yet" : `${num(L.one[100][i], 2)} and ${num(L.usual[100][i], 2)}`}.`] });
}

// ---- how wide
function growing(box, alt) {
  const G = D.growing, k = D.k[0], flat = G.x.map((v) => Math.sqrt((2 * k * v) / U));
  curves(box, alt, { x: G.x, first: nearest(G.x, 200), ticks: metres(0, 3000, 1000), xlab: "metres downwind", ylab: "width of the plume, m (σ)", y: [0, 230], rows: metres(0, 200, 50), lines: () => [{ y: G.briggs, colour: "ink", dash: true }, { y: flat, colour: "f4" }, { y: G.wide, colour: "f1" }], keys: [["ink", "Briggs' curve, letter D"], ["f4", "one K everywhere"], ["f1", "the grid, with a K that grows away from the leak"]], tell: (i) => [`${count(G.x[i])} m downwind Briggs says ${num(G.briggs[i], 0)} m. With one K everywhere it's `, [`${num(flat[i], 0)} m`], `, and with a K that grows ${num(G.wide[i], 0)} m.`] });
}

// ---- two winds that meet
function front(box, alt) {
  const F = D.front, tools = make("div", box, "tools"), host = make("div", box), M = F.sides.map(opened), { rows, columns } = F.sides[0], T = slider(tools, "minutes since the leak began", 0, F.time.length - 1, 1, 5, (v) => `${F.time[v] / 60}`), full = 1000; let hit = null;
  const leak = { row: rows - 1, column: nearest(F.x, F.rule.leak), size: 1.2 };
  const go = scene(host, alt, rows, columns, (i) => M[T.value][i], () => full, () => [leak], (r, c) => { hit = r * columns + c; tell(); });
  key(host, [["f1", `gas from the side, full colour at ${count(full)} ppm m; 4 km wide and 1 km high; the ring is the leak`, "dot"]]); const out = quiet(host), g = (x) => { const i = nearest(F.x, x); return [F.ground[T.value][i], F.formula[i]]; };
  const tell = () => { const a = g(-500), b = g(525); say(out, `After ${F.time[T.value] / 60} minutes, 500 m downwind of the leak the ground has ${short(a[0])} ppm, and the formula says ${short(a[1])}. 1.5 km downwind, behind the front, it has `, [b[0] < 0.05 ? "next to nothing" : `${short(b[0])} ppm`], `, and the formula says ${short(b[1])}.`); if (hit != null) out.append(` Under your finger, ${count((rows - Math.floor(hit / columns) - 0.5) * F.rule.upright)} m up: ${about(Math.max(M[T.value][hit], 0))} ppm m.`); };
  sliding([T], () => { go(); tell(); }); go(); tell();
}

const FIGURES = { walls, budget, blob, near, growing, front };
