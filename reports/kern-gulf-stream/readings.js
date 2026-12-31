// ---- the crossing: 19 readings, and the four ways to the same curve
const X = DATA.x, Y = DATA.y, N = X.length, MEAN = Y.reduce((a, b) => a + b, 0) / N, Z = Y.map((v) => v - MEAN), END = X[N - 1];
const { ELL, SIZE, NOISE, RING } = DATA.set, GRID = range(0, 666, 3), KM = "km along the track", DEG = "temperature, °C";
const kernelWith = (ell) => (a, b) => SIZE ** 2 * Math.exp(-0.5 * ((a - b) / ell) ** 2), k0 = kernelWith(ELL);
const weights = (noise = NOISE, k = k0, x = X, z = Z) => solveWith(cholesky(plusRidge(table(x, x, k), noise ** 2)), z);
const curve = (alpha, xs = GRID, k = k0, x = X) => xs.map((p) => x.reduce((t, q, n) => t + alpha[n] * k(p, q), 0));
const ALPHA = weights(), FIRST = curve(ALPHA);
const bumpsAt = (h) => { const u = []; for (let v = -6 * ELL; v < END + 6 * ELL - 1e-9; v += h) u.push(v); const c = SIZE * Math.sqrt(h) * (2 / Math.PI / ELL ** 2) ** 0.25; return { u, row: (x) => u.map((v) => c * Math.exp(-(((x - v) / ELL) ** 2))) }; };
const bumpFit = (h) => { const b = bumpsAt(h), w = least(X.map(b.row), Z, NOISE ** 2); return { ...b, w, f: GRID.map((x) => dotted(b.row(x), w)) }; };
const price = (j, ell = ELL) => RING / (SIZE ** 2 * ell * Math.sqrt(2 * Math.PI) * Math.exp(-0.5 * ((2 * Math.PI * j * ell) / RING) ** 2)) / (j ? 2 : 1);
const wavesOf = (J) => { const js = range(0, J, 1); return { cost: [...js.map((j) => price(j)), ...js.slice(1).map((j) => price(j))], row: (x) => [...js.map((j) => Math.cos((2 * Math.PI * j * x) / RING)), ...js.slice(1).map((j) => Math.sin((2 * Math.PI * j * x) / RING))] }; };
const waveFit = (J, noise = NOISE) => { const w = wavesOf(J), s = w.cost.map((c) => 1 / Math.sqrt(c)), row = (x) => w.row(x).map((v, i) => v * s[i]), c = least(X.map(row), Z, noise ** 2); return GRID.map((x) => dotted(row(x), c)); };
const gapTo = (f) => Math.max(...f.map((v, i) => Math.abs(v - FIRST[i])));
const sea = (W, H = 240, more = {}) => frame(W, H, [-8, 675], [11, 27.5], { yticks: [12, 16, 20, 24], x: KM, y: DEG, ...more });
const dots = (f, r = 3.6, colour = "ink") => X.map((x, n) => dot(f.X(x), f.Y(Y[n]), colour, r)).join("");
const shown = (f, v, xs = GRID) => path(xs.map(f.X), v.map((q) => f.Y(MEAN + q)));

function crossing(box, alt) {
  const [a, b] = halves(box, ["The track of the ship", "The 19 readings that were sent"]), out = quiet(box); let near = null, places;
  const w = plot(a, alt, (W) => {
    const wide = Math.min(W, 420), H = wide * 0.86, x = (v) => ((v + 77) / 13) * wide, y = (v) => ((43 - v) / 9) * H;
    let s = `<rect width="${wide}" height="${H}" fill="var(--panel)"/>`;
    for (const p of DATA.land) { let d = "M"; for (let i = 0; i < p.length; i += 2) d += `${i ? "L" : ""}${x(p[i]).toFixed(1)},${y(p[i + 1]).toFixed(1)}`; s += `<path d="${d}Z" fill="var(--rule)"/>`; }
    s += text(x(-74.7), y(41.4), "New York") + text(x(-75.9), y(35.0), "Cape", "middle") + text(x(-75.7), y(34.55), "Hatteras", "middle") + text(x(-70.1), y(42.35), "Cape Cod", "start");
    s += line(path(DATA.track.map((p) => x(p[1])), DATA.track.map((p) => y(p[0]))), "muted", 1.2);
    places = DATA.places.map(([lat, lon]) => [x(lon), y(lat)]);
    places.forEach(([p, q], n) => { s += dot(p, q, Y[n] > 20 ? "f1" : "f4", n === near ? 7 : 4.2); });
    return [H, s];
  });
  const r = plot(b, "Temperature of the 19 readings against the distance sailed", (W) => { const f = sea(W, 280); r.f = f; let s = f.s; X.forEach((x, n) => { s += dot(f.X(x), f.Y(Y[n]), Y[n] > 20 ? "f1" : "f4", n === near ? 7 : 4.2); }); return [280, s]; });
  const tell = () => { w.redraw(); r.redraw(); near === null ? (out.textContent = "Point at a reading in either picture.") : say(out, `Reading ${near + 1}, ${count(X[near])} km into the crossing: `, [`${num(Y[near], 1)} °C`], ` at ${num(DATA.places[near][0], 1)}° N, ${num(-DATA.places[near][1], 1)}° W.`); };
  const pick = (d, reach) => { let q = reach, n0 = null; d.forEach((v, n) => { if (v < q) { q = v; n0 = n; } }); if (n0 !== near) { near = n0; tell(); } };
  hover(w.svg, (p, q) => pick(places.map(([c, d]) => Math.hypot(c - p, d - q)), 25), () => { near = null; tell(); });
  hover(r.svg, (p) => pick(X.map((x) => Math.abs(r.f.X(x) - p)), 30), () => { near = null; tell(); });
  key(box, [["f1", "warmer than 20 °C", "dot"], ["f4", "colder", "dot"]]); tell();
}

function similar(box, alt) {
  const tools = make("div", box, "tools"), here = slider(tools, "Place", 0, 666, 3, 435, (v) => `${v} km`);
  const p = plot(box, alt, (W) => {
    const f = sea(W, 230), v = here.value, x = f.X(v); let s = f.s + inside(f, W, 230, fill(area(GRID.map(f.X), GRID.map(() => f.Y(11)), GRID.map((q) => f.Y(11 + 6 * Math.exp(-0.5 * ((q - v) / ELL) ** 2)))), "f4", 0.2)) + line(shown(f, FIRST), "f4");
    X.forEach((q, n) => { const c = Math.exp(-0.5 * ((q - v) / ELL) ** 2); s += dot(f.X(q), f.Y(Y[n]), c > 0.01 ? "f4" : "muted", 3 + 5 * c); });
    return [230, s + plumb(x, f.T, 230 - f.B) + dot(x, f.Y(MEAN + curve(ALPHA, [v])[0]), "ink", 5)];
  });
  make("b", box, "title", "What each reading adds at this place: similarity times weight");
  const q = plot(box, "One bar for each reading: its similarity to the place times its weight", (W) => {
    const f = frame(W, 190, [-8, 675], [-25, 25], { yticks: [-20, -10, 0, 10, 20], x: KM, y: "°C, on top of the mean" }), part = X.map((x, n) => ALPHA[n] * k0(here.value, x)), w = Math.max(5, (W - 44) / 34); let s = f.s;
    part.forEach((v, n) => { const a = f.Y(0), b = f.Y(clamp(v, -25, 25)); s += `<rect x="${(f.X(X[n]) - w / 2).toFixed(1)}" y="${Math.min(a, b).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(1, Math.abs(a - b)).toFixed(1)}" fill="var(--${v < 0 ? "f1" : "f4"})"/>`; });
    return [190, s];
  });
  key(box, [["f4", "adds"], ["f1", "takes away"], ["ink", "the prediction here", "dot"]]);
  const out = quiet(box);
  const go = () => { here.put(); p.redraw(); q.redraw(); const v = here.value, part = X.map((x, n) => ALPHA[n] * k0(v, x)), sum = part.reduce((a, b) => a + b, 0), use = X.filter((x) => k0(v, x) > 0.16).length; say(out, `The mean ${num(MEAN, 2)} plus the bars ${num(sum, 2)} gives `, [`${num(MEAN + sum, 2)} °C`], `. ${use} of the 19 readings are more than 1 % similar to this place.`); };
  here.input.oninput = go; go();
}

function bumps(box, alt) {
  const tools = make("div", box, "tools"), wide = slider(tools, "A bump every", 10, 80, 5, 40, (v) => `${v} km`); let fit;
  const p = plot(box, alt, (W) => {
    const f = frame(W, 260, [-8, 675], [8, 31], { yticks: [12, 16, 20, 24, 28], x: KM, y: DEG }), px = GRID.map(f.X); let s = "";
    fit.u.forEach((u, m) => { s += line(path(px, GRID.map((x) => f.Y(MEAN + fit.w[m] * fit.row(x)[m]))), "f2", 1, 'opacity="0.45"'); });
    return [260, f.s + inside(f, W, 260, s + line(shown(f, FIRST), "f4", 5, 'opacity="0.35"') + line(shown(f, fit.f), "f2", 2.2)) + dots(f)];
  });
  make("b", box, "title", "The kernel that these bumps make: products of features, added up");
  const q = plot(box, "The kernel made by the bumps between one place and all others, on top of the exact one", (W) => {
    const f = frame(W, 180, [-8, 675], [0, 21], { yticks: [0, 8, 16], x: KM, y: "similarity to 333 km, °C²" }), a = fit.row(333);
    return [180, f.s + line(path(GRID.map(f.X), GRID.map((x) => f.Y(k0(x, 333)))), "f4", 5, 'opacity="0.35"') + line(path(GRID.map(f.X), GRID.map((x) => f.Y(dotted(a, fit.row(x))))), "f2", 2.2)];
  });
  key(box, [["f2", "the bumps and their sum"], ["f4", "with the kernel itself"], ["ink", "readings", "dot"]]);
  const out = quiet(box), go = () => { wide.put(); fit = bumpFit(wide.value); p.redraw(); q.redraw(); say(out, [`${fit.u.length} bumps`], `, so ${fit.u.length} unknown weights. The curve is at most `, [`${small(gapTo(fit.f))} °C`], " away from the one with 19 similarities."); };
  fit = bumpFit(wide.value); wide.input.oninput = go; go();
}

function oceans(box, alt) {
  const step = range(0, 660, 12), M = step.length, every = [...X, ...step], L = cholesky(plusRidge(table(every, every, k0), 1e-6)), n = N + M;
  let rand = normals(5), A = Array.from({ length: N }, () => new Float64Array(N)), B = Array.from({ length: N }, () => new Float64Array(M)), total = 0, last = [], cloud = [];
  const tools = make("div", box, "tools"), far = slider(tools, "Place", 0, 660, 12, 432, (v) => `${v} km`), g = make("div", tools, "group");
  const nearest = () => X.reduce((b, x, i) => (Math.abs(x - far.value) < Math.abs(X[b] - far.value) ? i : b), 0);
  function more(times) {
    for (let t = 0; t < times; t++) {
      const e = Array.from({ length: n }, rand), v = new Float64Array(n); for (let i = 0; i < n; i++) { let q = 0; const r = L[i]; for (let j = 0; j <= i; j++) q += r[j] * e[j]; v[i] = q; }
      const s = new Float64Array(N); for (let i = 0; i < N; i++) s[i] = v[i] + NOISE * rand();
      for (let i = 0; i < N; i++) { for (let j = 0; j < N; j++) A[i][j] += s[i] * s[j]; for (let j = 0; j < M; j++) B[i][j] += s[i] * v[N + j]; }
      if (last.length < 5 || t >= times - 5) { last.push(v.slice(N)); if (last.length > 5) last.shift(); }
      if (cloud.length < 600) cloud.push([s, v.slice(N)]);
    }
    total += times; go();
  }
  button(g, "Draw 100 more", () => more(100)); button(g, "Draw 2,000 more", () => more(2000)); button(g, "Start again", () => { A.forEach((r) => r.fill(0)); B.forEach((r) => r.fill(0)); total = 0; last = []; cloud = []; more(100); });
  const [a, b] = halves(box, ["Made-up crossings, and the real readings", "Each made-up crossing as one dot"]); let guess = null;
  const p = plot(a, alt, (W) => { const f = frame(W, 270, [-8, 675], [8, 33], { yticks: [12, 16, 20, 24, 28, 32], x: KM, y: DEG }), px = step.map(f.X); let s = ""; for (const v of last) s += line(path(px, [...v].map((q) => f.Y(MEAN + q))), "f3", 1, 'opacity="0.6"'); if (guess) s += line(path(px, guess.map((q) => f.Y(MEAN + q))), "f3", 2.6); return [270, f.s + inside(f, W, 270, s) + plumb(f.X(far.value), f.T, 270 - f.B) + dots(f)]; });
  const q = plot(b, "Scatter of the temperature at the place against the nearest reading, over the made-up crossings", (W) => {
    const f = frame(W, 270, [-13, 13], [-13, 13], { yticks: [-10, 0, 10], xticks: [[-10, "−10"], [0, "0"], [10, "10"]], x: "at the nearest reading, °C from the mean", y: "at the place" }), i = nearest(), j = Math.round(far.value / 12); let s = "";
    for (const [u, v] of cloud) s += `<circle cx="${f.X(u[i]).toFixed(1)}" cy="${f.Y(v[j]).toFixed(1)}" r="1.8" fill="var(--f3)" opacity="0.55"/>`;
    const slope = B[i][j] / A[i][i]; s += line(path([f.X(-13), f.X(13)], [f.Y(-13 * slope), f.Y(13 * slope)]), "ink", 1.6) + dot(f.X(Z[i]), f.Y(slope * Z[i]), "ink", 5);
    return [270, f.s + inside(f, W, 270, s)];
  });
  key(box, [["f3", "made-up crossings (thin), and what they teach (thick)"], ["ink", "real readings", "dot"]]);
  const out = quiet(box);
  const go = () => {
    far.put(); const i = nearest(), j = Math.round(far.value / 12);
    if (total >= 60) { const w = solveWith(cholesky(A.map((r) => [...r])), Z); guess = step.map((_, c) => { let t = 0; for (let r = 0; r < N; r++) t += w[r] * B[r][c]; return t; }); } else guess = null;
    p.redraw(); q.redraw(); const truth = curve(ALPHA, step), off = guess ? Math.max(...guess.map((v, c) => Math.abs(v - truth[c]))) : NaN;
    say(out, [`${count(total)} crossings`], `. Mean product with the nearest reading ${num(B[i][j] / total, 1)} °C² (the kernel says ${num(k0(far.value, X[i]), 1)}). Regressed on all 19 readings, the curve is at most `, [`${small(off)} °C`], " away from the one with similarities.");
  };
  far.input.oninput = go; more(100);
}

function prices(box, alt) {
  const tools = make("div", box, "tools"), lam = slider(tools, "Noise of a reading, σ", -2, 1, 0.02, Math.log10(NOISE), (v) => `${num(10 ** v, 2)} °C`);
  const at19 = (noise) => { const a = weights(noise), Ka = curve(a, X); return { a, bad: Z.reduce((t, z, n) => t + (z - Ka[n]) ** 2, 0) / N, cost: dotted(a, Ka) }; };
  const all = range(-2, 1, 0.05).map((v) => at19(10 ** v)); let now;
  const p = plot(box, alt, (W) => { const f = sea(W, 230); return [230, f.s + inside(f, W, 230, line(shown(f, FIRST), "muted", 1.5, 'stroke-dasharray="5 4"') + line(shown(f, curve(now.a)), "f1", 2.4)) + dots(f)]; });
  const [a, b] = halves(box, ["Misfit against price", "The price of a wave"]);
  const q = plot(a, "The misfit and the price of the best curve for every noise, falling from rough curves to flat ones", (W) => {
    const lg = (v) => Math.log10(Math.max(v, 1e-9)), f = frame(W, 220, [-1.3, 1.4], [-7.2, 1.4], { yticks: [], xticks: [[-1, "0.1"], [0, "1"], [1, "10"]], x: "price of the curve", y: "mean squared misfit, °C²", left: 48 }); let s = f.s;
    for (const [v, w] of [[-6, "10⁻⁶"], [-4, "10⁻⁴"], [-2, "0.01"], [0, "1"]]) s += level(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end");
    return [220, s + inside(f, W, 220, line(path(all.map((v) => f.X(lg(v.cost))), all.map((v) => f.Y(lg(v.bad)))), "f1", 1.6)) + dot(f.X(lg(now.cost)), f.Y(lg(now.bad)), "ink", 5.5)];
  });
  plot(b, "The price of a wave of 1 °C against its length: short waves are astronomically expensive", (W) => {
    const f = frame(W, 220, [Math.log10(1200), Math.log10(50)], [-2, 6], { yticks: [], xticks: [1200, 600, 300, 150, 75].map((v) => [Math.log10(v), count(v)]), x: "length of the wave, km", y: "price of 1 °C²", left: 48 }), js = range(1, 24, 0.25); let s = f.s;
    for (const [v, w] of [[0, "1"], [2, "100"], [4, "10⁴"], [6, "10⁶"]]) s += level(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end");
    return [220, s + inside(f, W, 220, line(path(js.map((j) => f.X(Math.log10(RING / j))), js.map((j) => f.Y(Math.log10(price(j))))), "f1", 2.2))];
  });
  key(box, [["f1", "the best curve at this noise"], ["muted", `at ${NOISE} °C (dashed)`], ["ink", "readings", "dot"]]);
  const out = quiet(box), go = () => { lam.put(); now = at19(10 ** lam.value); p.redraw(); q.redraw(); say(out, "The curve costs ", [num(now.cost, 1)], " and misses a reading by ", [`${small(Math.sqrt(now.bad))} °C`], now.bad < 1e-4 ? " on average. It goes through every dot." : now.cost < 4 ? " on average. It gives up the readings to stay cheap." : " on average."); };
  now = at19(NOISE); lam.input.oninput = go; go();
}

function agree(box, alt) {
  let now; const fits = { features: ["f2", "bumps", (v) => bumpFit([60, 40, 30, 20, 10][v]).f, (v) => `${bumpsAt([60, 40, 30, 20, 10][v]).u.length} bumps`], penalty: ["f1", "waves", (v) => waveFit([10, 15, 20, 30, 40][v]), (v) => `${[10, 15, 20, 30, 40][v]} waves`], covariance: ["f3", "crossings", (v) => DATA.drawn[v], (v) => `${count([100, 1000, 10000, 100000, 400000][v])} made-up crossings`] };
  const tools = make("div", box, "tools"), effort = slider(tools, "Effort", 1, 5, 1, 3, (v) => `${v} of 5`);
  const p = plot(box, alt, (W) => {
    const f = frame(W, 290, [-8, 675], [-16.5, 1.2], { yticks: [], x: KM, y: "difference from the 19 similarities, °C", left: 48 }); let s = f.s;
    for (const [v, w] of [[0, "1"], [-4, "10⁻⁴"], [-8, "10⁻⁸"], [-12, "10⁻¹²"], [-16, "10⁻¹⁶"]]) s += level(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end");
    for (const [name, v] of Object.entries(now)) { const xs = name === "covariance" ? DATA.at : GRID, base = name === "covariance" ? curve(ALPHA, xs) : FIRST; s += line(path(xs.map(f.X), v.map((q, i) => f.Y(Math.log10(Math.max(Math.abs(q - base[i]), 2e-16))))), fits[name][0], 1.8); }
    return [290, s];
  });
  key(box, [["f2", "features"], ["f3", "covariance, by drawing"], ["f1", "penalty"]]);
  const out = quiet(box), go = () => { effort.put(); const e = effort.value - 1; now = Object.fromEntries(Object.entries(fits).map(([n, r]) => [n, r[2](e)])); p.redraw(); const base = curve(ALPHA, DATA.at), worst = (n) => (n === "covariance" ? Math.max(...now[n].map((v, i) => Math.abs(v - base[i]))) : gapTo(now[n])); say(out, "Largest difference: ", ...Object.keys(fits).flatMap((n, i) => [`${i ? ", " : ""}${fits[n][3](e)} `, [`${small(worst(n))} °C`]]), "."); };
  effort.input.oninput = go; go();
}

function test(box, alt) {
  const tools = make("div", box, "tools"), start = slider(tools, "First reading at", 0, 36, 1, 0, (v) => `${v} km`), ell = slider(tools, "Lengthscale", 10, 120, 5, ELL, (v) => `${v} km`); let now;
  const solve = () => {
    const x = DATA.moved[start.value].map((p) => p[0]), y = DATA.moved[start.value].map((p) => p[1]), m = y.reduce((a, b) => a + b, 0) / y.length, k = kernelWith(ell.value), L = cholesky(plusRidge(table(x, x, k), NOISE ** 2)), a = solveWith(L, y.map((v) => v - m));
    const rows = DATA.all.map((p) => p).filter((p) => p[0] >= x[0] && p[0] <= x[x.length - 1]), xs = rows.map((r) => r[0]), f = curve(a, xs, k, x).map((v) => v + m), sd = xs.map((q) => { const c = forward(L, x.map((p) => k(p, q))); return Math.sqrt(Math.max(SIZE ** 2 - dotted(c, c), 0) + NOISE ** 2); });
    const off = f.map((v, i) => v - rows[i][1]); return { x, y, xs, f, sd, bad: Math.sqrt(off.reduce((t, v) => t + v * v, 0) / off.length), held: off.filter((v, i) => Math.abs(v) < 2 * sd[i]).length / off.length };
  };
  const p = plot(box, alt, (W) => { const f = sea(W, 280, { left: 36 }), px = now.xs.map(f.X); return [280, f.s + inside(f, W, 280, fill(area(px, now.f.map((v, i) => f.Y(v - 2 * now.sd[i])), now.f.map((v, i) => f.Y(v + 2 * now.sd[i]))), "f4") + line(path(DATA.all.map((r) => f.X(r[0])), DATA.all.map((r) => f.Y(r[1]))), "f1", 1.4) + line(path(px, now.f.map(f.Y)), "f4", 2.2)) + now.x.map((x, n) => dot(f.X(x), f.Y(now.y[n]))).join("")]; });
  key(box, [["f1", "every minute of the ship"], ["f4", "predicted from the dots"], ["f4", "two standard deviations", "band"], ["ink", "readings", "dot"]]);
  make("b", box, "title", `The same test from 37 starting points, always with ${ELL} km`);
  const kinds = [["rbf", "kernel"], ["lines", "straight lines"], ["nearest", "nearest reading"]];
  const q = plot(box, "The error of the kernel, of straight lines and of the nearest reading, for 37 starting points", (W) => { const f = frame(W, 150, [0.4, 0.92], [0, 3], { yticks: [], xticks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((v) => [v, num(v, 1)]), x: "typical error over every minute, °C", y: " ", left: 108, top: 8 }); let s = f.s; kinds.forEach(([k, w], i) => { const y = f.Y(2.5 - i), m = DATA.test.reduce((t, r) => t + r[k], 0) / 37; s += text(f.L - 8, y + 4, w, "end"); for (const r of DATA.test) s += `<circle cx="${f.X(r[k]).toFixed(1)}" cy="${y.toFixed(1)}" r="${r.start === start.value ? 5.5 : 3}" fill="var(--${r.start === start.value ? "ink" : "muted"})" opacity="${r.start === start.value ? 1 : 0.45}"/>`; s += plumb(f.X(m), y - 12, y + 12, "f1", 'stroke-width="2.5"'); }); return [150, s]; });
  key(box, [["muted", "one starting point", "dot"], ["ink", "the one chosen above", "dot"], ["f1", "mean of the 37"]]);
  const out = quiet(box), go = () => { start.put(); ell.put(); now = solve(); p.redraw(); q.redraw(); say(out, `With ${ell.value} km the curve is off by `, [`${num(now.bad, 2)} °C`], " over the whole record, and ", [`${num(100 * now.held, 0)} %`], " of the record is inside the band."); };
  now = solve(); start.input.oninput = ell.input.oninput = go; go();
}

const FIGURES = { crossing, similar, bumps, oceans, prices, agree, test };
