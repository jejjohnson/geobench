// ---- tutorial 8.1: one slab of gas
const HERE = DATA.present, grams = (kg) => (kg < 0.0995 ? `${num(1000 * kg, 1 + (kg < 0.00095))} g` : `${num(1000 * kg, 0)} g`);
const ofBand = (times) => 1 - between(DATA.slant, DATA.curve, times * HERE);

// ---- the slab cut into sheets
function sheets(box, alt) {
  const tools = make("div", box, "tools"), n = slider(tools, "Cut the gas into", 0, 6, 1, 1, (v) => `${2 ** v} sheet${v ? "s" : ""}`), T = slider(tools, "Optical depth of all of it", 0.1, 4, 0.1, 1, (v) => num(v)); let f;
  const p = plot(box, alt, (W) => {
    const H = 270, m = 2 ** n.value, t = T.value; f = frame(W, H, [0, 1], [0, 1.04], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, left: 40, xticks: [[0, "top"], [0.5, "half of the gas"], [1, "ground"]].map(([v, w]) => [v === 0 ? 0.03 : v === 1 ? 0.94 : v, w]), x: "how far into the gas", y: "light that is left" });
    let s = f.s, I = 1, d = `M${f.X(0)},${f.Y(1)}`; for (let i = 0; i < m; i++) { const next = Math.max(I * (1 - t / m), 0); if (m <= 32) s += `<rect x="${f.X(i / m).toFixed(1)}" y="${f.T}" width="${(f.X(1 / m) - f.X(0)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="${i % 2 ? 0.13 : 0.06}"/>`; d += `H${f.X((i + 1) / m).toFixed(1)}V${f.Y(next).toFixed(1)}`; I = next; }
    const xs = range(0, 1, 0.01); return [H, s + line(path(xs.map(f.X), xs.map((x) => f.Y(Math.exp(-t * x)))), "f4", 2.6) + line(d, "f1", 2)];
  });
  key(box, [["f1", "sheet by sheet: each takes its share of what reaches it"], ["f4", "infinitely thin sheets"]]); const out = quiet(box);
  const go = () => { n.put(); T.put(); p.redraw(); const m = 2 ** n.value, left = Math.max(1 - T.value / m, 0) ** m; say(out, m === 1 ? "One sheet leaves " : `${m} sheets leave `, [pc(left)], " of the light. Infinitely many leave ", [pc(Math.exp(-T.value))], "."); };
  n.input.oninput = T.input.oninput = go; go();
}

// ---- ten wavenumbers of spectrum behind the slab
function colours(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Methane above the ground", -1, 2, 0.02, 0, (v) => `${short(Number((10 ** v).toPrecision(2)))} × today's, ${grams(10 ** v * HERE)} per m²`), NU = DATA.nu, K = DATA.k; let i = K.indexOf(Math.max(...K)), f;
  const p = plot(box, alt, (W) => { const H = 290, x = 10 ** a.value * HERE; f = frame(W, H, [NU[0], NU.at(-1)], [0, 1.04], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, left: 40, xticks: range(Math.ceil(NU[0]), Math.floor(NU.at(-1)), W < 480 ? 2 : 1).map((v) => [v, num(v, 0)]), x: "wavenumber, cm⁻¹ (the colour of the light)", y: "light that is left" }); const px = NU.map(f.X), ys = K.map((k) => f.Y(Math.exp(-k * x))); return [H, f.s + fill(area(px, ys, ys.map(() => f.Y(1))), "f1", 0.22) + line(path(px, ys), "f4", 1.8) + upright(f, H, px[i], "ink") + dot(px[i], ys[i], "ink", 4.5)]; });
  key(box, [["f4", "light that is left"], ["f1", "light that the gas took", "band"]]); const out = quiet(box);
  const go = () => { a.put(); p.redraw(); const x = 10 ** a.value * HERE, t = K[i] * x, all = K.reduce((s, k) => s + Math.exp(-k * x), 0) / K.length; say(out, `At ${num(NU[i], 2)} cm⁻¹ the optical depth is `, [num(t, t < 0.1 ? 3 : 2)], " and ", [pc(Math.exp(-t))], " is left. Over the whole piece it's ", [pc(all)], "."); };
  a.input.oninput = go; hover(p.svg, (x) => { i = clamp(Math.round((f.back(x) - NU[0]) / (NU[1] - NU[0])), 0, NU.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 5 * d, 0, NU.length - 1); go(); }); go();
}

// ---- how the darkness of a band grows with the gas
function growth(box, alt) {
  const X = DATA.times, one = (t) => 1 - Math.exp(-DATA.mean_k * t * HERE); let i = nearest(X, 1), f;
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [lg(X[0]), lg(X.at(-1))], [-3.6, 0.1], { yticks: [], left: 48, xticks: [-2, -1, 0, 1, 2].map((e) => [e, short(10 ** e)]), x: "methane, times what is in the air today", y: "light that is lost" }); const xs = X.map(lg), px = xs.map(f.X), first = DATA.mean_k * HERE; return [H, f.s + rules(f, W, [[-3, "0.1 %"], [-2, "1 %"], [-1, "10 %"], [0, "100 %"]]) + boxed("gr", f, W, H, line(path(px, X.map((t) => f.Y(lg(first * t)))), "muted", 1.6, 'stroke-dasharray="5 4"') + line(path(px, X.map((t) => f.Y(lg(one(t))))), "f1", 2) + line(path(px, DATA.dark.map((d) => f.Y(lg(d)))), "f4", 2.8)) + upright(f, H, px[i], "ink") + dot(px[i], f.Y(lg(DATA.dark[i])), "f4", 5)]; });
  key(box, [["f4", "the band, with all its lines"], ["f1", "one colour with the same mean absorption"], ["muted", "a straight line: twice the gas, twice the darkness (dashed)"]]); const out = quiet(box);
  const move = (n) => { i = clamp(n, 0, X.length - 1); p.redraw(); say(out, `With ${short(Number(X[i].toPrecision(2)))} × today's methane the band loses `, [pc(DATA.dark[i], DATA.dark[i] < 0.01 ? 2 : 1)], " of its light. Double the gas here, and the darkness grows by a factor of ", [num(ofBand(2 * X[i]) / ofBand(X[i]), 2)], "."); };
  hover(p.svg, (x) => move(nearest(X, 10 ** f.back(x))), () => {}); arrows(p.svg, (d) => move(i + d)); move(i);
}

// ---- from the darkness back to the gas
function back(box, alt) {
  const tools = make("div", box, "tools"), top = 0.8, S = slider(tools, "The band lost", 0.005, 0.78, 0.001, 0.2, (v) => `${pc(v)} of its light`), xs = range(0.002, top, 0.004), gas = (d) => between(FLIP, DATA.slant, d) / HERE, naive = (d) => -Math.log(1 - d) / DATA.mean_k / HERE, N = DATA.noise; let f;
  const p = plot(box, alt, (W) => { const H = 290, high = 80; f = frame(W, H, [0, top], [0, high], { yticks: [0, 20, 40, 60, 80], left: 34, xticks: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, pc(v, 0)]), x: "light that the band lost", y: "methane, times what is in the air today" }); const px = xs.map(f.X), d = S.value; return [H, f.s + boxed("bk", f, W, H, line(path(px, xs.map((v) => f.Y(naive(v)))), "f1", 2) + line(path(px, xs.map((v) => f.Y(gas(v)))), "f4", 2.8)) + `<rect x="${f.X(Math.max(d - N, 0)).toFixed(1)}" width="${(f.X(2 * N) - f.X(0)).toFixed(1)}" y="${f.T}" height="${H - f.T - f.B}" fill="var(--ink)" opacity="0.13"/>` + dot(f.X(d), f.Y(gas(d)), "f4", 5) + dot(f.X(d), f.Y(naive(d)), "f1", 5)]; });
  key(box, [["f4", "read from the curve of the band"], ["f1", "as if the band had one colour"], ["ink", `an error of ${pc(N)} in the light`, "band"]]); const out = quiet(box);
  const go = () => { S.put(); p.redraw(); const d = S.value; say(out, "The gas is ", [`${short(Number(gas(d).toPrecision(2)))} ×`], " today's, between ", `${short(Number(gas(Math.max(d - N, 0)).toPrecision(2)))} and ${short(Number(gas(d + N).toPrecision(2)))}`, ". With one colour you'd say ", [`${short(Number(naive(d).toPrecision(2)))} ×`], "."); };
  S.input.oninput = go; hover(p.svg, (x) => { S.value = clamp(f.back(x), 0.005, 0.78); go(); }, () => {}); go();
}
const FLIP = DATA.curve.map((v) => 1 - v);

const FIGURES = { sheets, colours, growth, back };
