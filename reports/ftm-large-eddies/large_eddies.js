// ---- tutorial 6.3: a model that makes its own swirls
const D = DATA, SIZES = ["100", "50", "25"], FINEST = "25", tint = { 100: "f2", 50: "f4", 25: "f1" };
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, count(v)]);
// a map of the upward wind: orange goes up, blue goes down
function winds(box, alt, rows, full, where) {
  const R = rows.length, C = rows[0].length; let hit = null; const go = pixelMap(box, alt, C, R, (i) => { const v = rows[R - 1 - Math.floor(i / C)][i % C] / 10; return [v > 0 ? "f1" : "f4", Math.abs(v) / full]; }, (i) => { hit = i; tell(); }); go();
  key(box, [["f1", `air goes up, full colour at ${full} m/s`, "dot"], ["f4", "air goes down", "dot"]]); const out = quiet(box), all = rows.flat(), up = all.filter((v) => v > 0).length / all.length;
  const tell = () => { if (hit == null) { say(out, "Air goes up in ", [pc(up, 0)], ` of this picture, and it goes up by ${num(Math.max(...all) / 10, 1)} m/s at most and down by ${num(-Math.min(...all) / 10, 1)}.`); return; } const v = rows[R - 1 - Math.floor(hit / C)][hit % C] / 10; say(out, `${where(Math.floor(hit / C) / R, (hit % C) / C)} the air goes ${v > 0 ? "up" : "down"} at `, [`${num(Math.abs(v), 1)} m/s`], "."); }; tell();
}

// ---- the sky from the side and from above
function sky(box, alt) {
  const B = D.run.box, side = (n) => (h) => winds(h, alt, D.runs[n].side, 4, (r, c) => `${count(Math.round(r * B.high))} m up and ${num((c * B.wide) / 1000, 1)} km along the wind`), plan = (n, k, z) => (h) => winds(h, alt, D.runs[n].plan[k], 3, (r, c) => `${z} m up, ${num((c * B.wide) / 1000, 1)} km east and ${num((r * B.wide) / 1000, 1)} km north,`);
  views(box, ["from the side", "from above, 100 m up", "600 m up", "600 m up, cubes of 100 m"], 0, [side(FINEST), plan(FINEST, 0, 100), plan(FINEST, 2, 600), plan("100", 2, 600)]);
}

// ---- the plume from above
function pictures(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), M = D.pictures.map(opened), mean = opened(D.mean), { rows, columns } = D.mean, T = slider(tools, "minute", 0, M.length - 1, 1, 4, (v) => `${v + 1}`), d = D.run.box.wide / columns, full = 4000, west = D.run.gas.taken[1]; let all = 0, hit = null;
  const now = () => (all ? mean : M[T.value]), top = D.rows[0];
  const widthOf = (V) => { const c = Math.round((west + 1000) / d); let m = 0, a = 0, b = 0; for (let r = 0; r < rows; r++) { const v = Math.max(V[r * columns + c], 0), y = top + r * d; m += v; a += v * y; b += v * y * y; } return [Math.sqrt(b / m - (a / m) ** 2), a / m]; };
  const go = scene(host, alt, rows, columns, (i) => now()[i], () => full, () => [{ row: Math.round(-top / d), column: Math.round(west / d), size: 1.2 }], (r, c) => { hit = r * columns + c; tell(); });
  key(host, [["f1", `gas, full colour at ${count(full)} ppm m; 4.8 by 2.4 km, the ring is the burst pipe`, "dot"]]); const out = quiet(host);
  const tell = () => { const [w, m] = widthOf(now()); say(out, all ? "The mean of 400 pictures. 1 km downwind it is " : `Minute ${T.value + 1}. 1 km downwind the gas is `, [`${num(w, 0)} m wide`], ` (σ), and its middle is ${num(Math.abs(m), 0)} m off the line of the mean wind.`); if (hit != null) out.append(` Under your finger: ${about(Math.max(now()[hit], 0))} ppm m.`); };
  const act = () => { go(); tell(); }; sliding([T], act); pick(make("div", tools), ["one picture", "the mean of 400"], 0, (k) => { all = k; act(); });
}

// ---- how strong, by height
function heights(box, alt) {
  const R = D.runs[FINEST], z = R.high, on = (n, k) => z.map((v) => { const r = D.runs[n]; return v < r.high[0] ? null : between(r.high, r[k], v); });
  tower(box, alt, { z, y: [0, 1600], first: nearest(z, 500), zrows: metres(0, 1600, 400), x: [0, 2.3], xticks: [0, 0.5, 1, 1.5, 2].map((v) => [v, `${v}`]), xlab: "strength of the upward wind, variance in m²/s²", lines: () => [{ v: R.law, colour: "ink", dash: true }, ...SIZES.map((n) => ({ v: on(n, "ww"), colour: tint[n] }))], keys: [["ink", "the law from the aeroplanes"], ...SIZES.map((n) => [tint[n], `cubes of ${n} m`])], tell: (i) => [`${count(z[i])} m up, the law says ${num(R.law[i], 2)} m²/s². `, [`Cubes of ${FINEST} m give ${num(R.ww[i], 2)}`], `${z[i] >= 50 ? `, of 50 m ${num(on("50", "ww")[i], 2)}` : ""}${z[i] >= 100 ? ` and of 100 m ${num(on("100", "ww")[i], 2)}` : ""}.`] });
}

// ---- how much of it at each size
function sizes(box, alt) {
  const R = D.runs[FINEST], x = [...R.length].reverse(), on = (n) => { const r = D.runs[n], l = [...r.length].reverse(), p = [...r.power].reverse(); return x.map((v) => (v < l[0] * 0.999 ? null : between(l, p, v))); }, L = Object.fromEntries(SIZES.map((n) => [n, on(n)])), a = nearest(x, 300), slope = x.map((v) => (v > 900 ? null : L[FINEST][a] * (v / x[a]) ** (2 / 3))), top = Math.max(...L[FINEST]);
  curves(box, alt, { x, log: true, first: a, ticks: [[50], [100], [300], [1000], [4800]], xlab: "size of a swirl, m (its wavelength)", ylab: "strength at each size, halfway up, m²/s²", y: [-3.2, 0.3], rows: [0.001, 0.01, 0.1, 1].map((v) => [lg(v), short(v)]), lines: () => [{ y: slope.map((v) => v && lg(v)), colour: "ink", dash: true }, ...SIZES.map((n) => ({ y: L[n].map((v) => (v ? lg(v) : null)), colour: tint[n] }))], keys: [["ink", "the law of the energy that is handed down, size^(2/3)"], ...SIZES.map((n) => [tint[n], `cubes of ${n} m`])], tell: (i) => [`Swirls of ${about(x[i])} m: `, [`${short(L[FINEST][i])} m²/s²`], ` with cubes of ${FINEST} m${L[50][i] ? `, ${short(L[50][i])} with 50 m` : ""}${L[100][i] ? ` and ${short(L[100][i])} with 100 m` : ", and too small for cubes of 100 m"}.`] });
}

// ---- how wide
function wide(box, alt) {
  const W = D.runs[FINEST].widths, S = D.stand_in, x = W.x.filter((v) => v <= 3000), i0 = nearest(x, 1000), on = (r, k) => x.map((v) => (v < r.x[0] || v > r.x.at(-1) ? null : between(r.x, r[k], v)));
  const R = D.real, real = { x: R.x, wide: R.wide[1], low: R.wide[0], high: R.wide[2] }, briggs = (m) => x.map((v) => wideOf(m, v));
  views(box, ["one picture", "the mean"], 0, [
    (h) => curves(h, alt, { x, first: i0, ticks: metres(0, 3000, 1000), xlab: "metres downwind", ylab: "width of the gas in one picture, m (σ)", y: [0, 560], rows: metres(0, 500, 100), lines: () => [{ y: on(real, "wide"), lo: on(real, "low"), hi: on(real, "high"), colour: "ink" }, { y: on(W, "one"), colour: "f1" }, { y: on(S, "one"), colour: "f4", dash: true }], keys: [["ink", `${R.count} plumes over landfills, the middle one and 8 of 10`], ["f1", "large eddies"], ["f4", "the waving ribbon of 3.4"]], tell: (i) => [`${count(x[i])} m downwind, one picture of the large-eddy run is `, [`${num(W.one[i], 0)} m wide`], `. The waving ribbon is ${num(on(S, "one")[i] ?? 0, 0)} m${on(real, "wide")[i] ? `, and the middle plume over a landfill ${num(on(real, "wide")[i], 0)} m` : ""}.`] }),
    (h) => curves(h, alt, { x, first: i0, ticks: metres(0, 3000, 1000), xlab: "metres downwind", ylab: "width of the mean plume, m (σ)", y: [0, 620], rows: metres(0, 600, 100), lines: () => [{ y: briggs("A"), colour: "ink", dash: true }, { y: briggs("B"), colour: "muted", dash: true }, { y: on(W, "mean"), colour: "f1" }, { y: on(W, "swing"), colour: "f4" }], keys: [["ink", "Briggs' curve A"], ["muted", "Briggs' curve B"], ["f1", "large eddies, the mean"], ["f4", "how far the middle swings"]], tell: (i) => [`${count(x[i])} m downwind the mean of the large-eddy run is `, [`${num(W.mean[i], 0)} m wide`], `. Briggs says ${num(briggs("A")[i], 0)} m for letter A and ${num(briggs("B")[i], 0)} m for B. The middle of a picture swings by ${num(W.swing[i], 0)} m.`] }),
  ]);
}

// ---- a mean of a few pictures
function few(box, alt) {
  const F = D.runs[FINEST].few, n = Object.keys(F).map(Number), y = n.map((k) => 100 * F[k]);
  curves(box, alt, { x: n, log: true, first: 0, ticks: n.map((k) => [k, `${k}`]), xlab: "pictures, ten minutes or a few km apart", ylab: "off from the mean of all, % (root mean square)", y: [0, 170], rows: [0, 50, 100, 150].map((v) => [v, `${v}`]), lines: () => [{ y, colour: "f1", dots: true }, { y: n.map((k) => y[0] / Math.sqrt(k)), colour: "ink", dash: true }], keys: [["f1", "large eddies"], ["ink", "1 / √n"]], tell: (i) => [`The mean of ${n[i]} picture${n[i] > 1 ? "s" : ""} is off by `, [`${num(y[i], 0)} %`], " of the mean plume, added up over the map."] });
}

const FIGURES = { sky, pictures, heights, sizes, widths: wide, few };
