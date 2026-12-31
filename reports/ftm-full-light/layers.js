// ---- tutorial 9.1: an atmosphere in layers
const Z = DATA.z, foot = Z.map((z, i) => z - DATA.dz[i] / 2), roof = Z.map((z, i) => z + DATA.dz[i] / 2), G = DATA.grams, ALL = G.reduce((a, b) => a + b);
const km = (v) => `${num(v, v < 9.95 ? 1 : 0)} km`, atm = (p) => `${num(p, p < 0.0995 ? 3 : 2)} atm`;
const gasBelow = Z.reduce((s, _, i) => [...s, s[i] + G[i]], [0]), heights = [foot[0], ...roof];   // grams below each level
const weighed = (g) => (g > 1000 ? `${num(g / 1000, 1)} kg` : `${num(g, g < 0.1 ? 3 : g < 1 ? 2 : 1)} g`);

// ---- the pillar of air
function pillar(box, alt) {
  const tools = make("div", box, "tools"), n = slider(tools, "Cut the air into", 1, 10, 1, 5, (v) => `${v} layer${v > 1 ? "s" : ""} of equal weight`); let at = 0, f, H = 340;
  const edge = (k) => between(gasBelow, heights, (k / n.value) * ALL);
  const p = plot(box, alt, (W) => {
    f = frame(W, H, [180, 300], [0, 50], { yticks: [0, 10, 20, 30, 40, 50], left: 30, xticks: [-80, -60, -40, -20, 0, 20].map((v) => [v + 273.15, num(v, 0) + "°"]), x: "temperature of the air, °C", y: "altitude, km" });
    let s = f.s; for (let k = 0; k < n.value; k++) { const a = Math.min(edge(k), 50), b = Math.min(k === n.value - 1 ? 50 : edge(k + 1), 50); s += `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(b).toFixed(1)}" height="${(f.Y(a) - f.Y(b)).toFixed(1)}" fill="var(--f4)" opacity="${k === at ? 0.35 : k % 2 ? 0.14 : 0.07}"/>`; }
    const inside = Z.map((z, i) => [z, DATA.t[i]]).filter(([z]) => z < 50); return [H, s + line(path(inside.map(([, t]) => f.X(t)), inside.map(([z]) => f.Y(z))), "f1", 2.4)];
  });
  key(box, [["f1", "temperature"], ["f4", "one layer: each holds the same weight of air", "band"]]); const out = quiet(box);
  const go = () => { n.put(); at = Math.min(at, n.value - 1); p.redraw(); const a = edge(at), b = edge(at + 1), mid = between(gasBelow, heights, ((at + 0.5) / n.value) * ALL); say(out, `Layer ${at + 1} goes from ${km(a)} to `, [at === n.value - 1 ? "space" : km(b)], ` and holds ${weighed(ALL / n.value)} of methane. In its middle the pressure is `, [atm(between(Z, DATA.p, mid))], "."); };
  n.input.oninput = go; hover(p.svg, (x, y) => { const z = f.up(y); at = 0; while (at < n.value - 1 && edge(at + 1) < z) at++; go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + d, 0, n.value - 1); go(); }); go();
}

// ---- one kilogram of methane at each altitude
function voices(box, alt) {
  const tools = make("div", box, "tools"), NU = DATA.nu, K = DATA.k, a = slider(tools, "One kilogram of methane at", 0, 25, 1, 16, (i) => `${km(foot[i])}, ${atm(DATA.p[i])}`), ticks = [[-1, "0.1"], [0, "1"], [1, "10"], [2, "100"], [3, "1,000"]]; let f;
  const curve = (row) => path(NU.map(f.X), row.map((k) => f.Y(lg(Math.max(k, 0.05)))));
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [NU[0], NU.at(-1)], [-0.7, 3.3], { yticks: [], left: 44, xticks: range(Math.ceil(2 * NU[0]) / 2, NU.at(-1), 0.5).map((v) => [v, num(v, 1)]), x: "wavenumber, cm⁻¹ (the colour of the light)", y: "how strongly it absorbs, m² per kg" }); return [H, f.s + rules(f, W, ticks) + boxed("vo", f, W, H, line(curve(K[0]), "f1", 2) + line(curve(K[a.value]), "f4", 2.4))]; });
  key(box, [["f1", "at the ground"], ["f4", "at the altitude of the slider"]]); const out = quiet(box), mean = (r) => r.reduce((x, y) => x + y) / r.length;
  a.input.oninput = () => { a.put(); p.redraw(); const r = K[a.value]; say(out, "The tallest line is ", [`${num(Math.max(...r) / Math.max(...K[0]), 1)} times`], " as tall as at the ground. The mean over this piece is ", [`${num(mean(r) / mean(K[0]), 2)} times`], " as large."); }; a.input.oninput();
}

// ---- the light on its way down
function wayDown(box, alt) {
  const tools = make("div", box, "tools"), NU = DATA.nu, T = DATA.tau, a = slider(tools, "The light has come down to", 0, 30, 1, 12, (i) => (i === 30 ? "the ground" : km(foot[30 - i]))), sums = []; let run = NU.map(() => 0), f;
  for (let i = T.length - 1; i >= 0; i--) { run = run.map((v, j) => v + T[i][j]); sums[i] = run; }
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [NU[0], NU.at(-1)], [0, 1.04], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, left: 40, xticks: range(Math.ceil(2 * NU[0]) / 2, NU.at(-1), 0.5).map((v) => [v, num(v, 1)]), x: "wavenumber, cm⁻¹ (the colour of the light)", y: "light that is left" }); const px = NU.map(f.X), y = (t) => t.map((v) => f.Y(Math.exp(-v))), i = 30 - a.value; return [H, f.s + line(path(px, y(DATA.slab)), "f1", 1.8, 'stroke-dasharray="5 4"') + fill(area(px, y(sums[i]), px.map(() => f.Y(1))), "f4", 0.18) + line(path(px, y(sums[i])), "f4", 2.4)]; });
  key(box, [["f4", "through the layers above this altitude"], ["f1", "through one slab at the ground, with all of the gas (dashed)"]]); const out = quiet(box);
  a.input.oninput = () => { a.put(); p.redraw(); const i = 30 - a.value, above = G.slice(i).reduce((x, y) => x + y) / ALL, dark = Math.max(...sums[i]); say(out, "The light has met ", [pc(above, 0)], " of the methane. In the darkest colour ", [pc(Math.exp(-dark), dark > 3 ? 1 : 0)], " of it is left, and the whole band has lost ", [pc(DATA.down[i][0])], "."); }; a.input.oninput();
}

// ---- how many layers are enough
function enough(box, alt) {
  const C = DATA.counts, inks = ["f4", "f1", "f2"], words = ["the band, 8.5 nm wide", "a narrow channel on a strong line", "a narrow channel between the lines"]; let i = 3, f; const low = -4.2, y = (v) => f.Y(clamp(lg(Math.abs(v)), low, 0));
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [0.7, 10.3], [low, -1], { yticks: [], left: 52, xticks: [1, 2, 3, 4, 5, 6, 8, 10].map((v) => [v, v]), x: "layers of equal weight", y: "how far off the lost light is" }); return [H, f.s + rules(f, W, [[-4, "0.01 %"], [-3, "0.1 %"], [-2, "1 %"], [-1, "10 %"]]) + inks.map((c, b) => line(path(C.map((r) => f.X(r[0])), C.map((r) => y(r[b + 1]))), c, 2) + C.map((r) => dot(f.X(r[0]), y(r[b + 1]), c, 3.4)).join("")).join("") + upright(f, H, f.X(C[i][0]), "ink")]; });
  key(box, inks.map((c, b) => [c, words[b]])); const out = quiet(box), pct = (v) => pc(Math.abs(v), Math.abs(v) < 0.001 ? 3 : 2);
  const go = () => { p.redraw(); const r = C[i]; say(out, `With ${r[0]} layer${r[0] > 1 ? "s" : ""} the band is `, [pct(r[1])], " off, the channel on a line ", [pct(r[2])], " and the one between the lines ", [pct(r[3])], "."); };
  hover(p.svg, (x) => { const v = f.back(x); i = C.reduce((b, r, j) => (Math.abs(r[0] - v) < Math.abs(C[b][0] - v) ? j : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, C.length - 1); go(); }); go();
}

const FIGURES = { pillar, voices, way_down: wayDown, enough };
