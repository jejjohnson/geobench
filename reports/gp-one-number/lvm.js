// ---- one hidden number: blue Bayesian, orange point estimates, purple PCA, black what was measured
const COLD = [42, 88, 170], MILD = [226, 222, 205], WARM = [214, 84, 34];
const shade = (t) => { const u = clamp(t, 0, 1); return `rgb(${(u < 0.5 ? mix(MILD, COLD, 1 - 2 * u) : mix(MILD, WARM, 2 * u - 1)).join(",")})`; };
const L = DATA.levels, P = DATA.profiles, C = DATA.curve, deg = (v, d = 1) => `${num(v, d)} °C`, INK = "#0E1E28";
const WAY = { linear: ["PCA, straight", "f2"], point: ["GP-LVM, point estimates", "f1"], bayes: ["GP-LVM, Bayesian", "f4"] };
const deeper = (F, xs) => path(xs.map(F.X), L.map((d) => F.Y(-d)));
const water = (W, H, more = {}) => frame(W, H, [-2, 17], [-1850, 0], { left: 44, yticks: [], xticks: [0, 5, 10, 15].map((v) => [v, `${v}`]), x: "temperature, °C", y: "depth, m", top: 26, ...more });
const floors = (F) => [0, 500, 1000, 1500].map((d) => `<line x1="${F.L}" x2="${F.X(17)}" y1="${F.Y(-d)}" y2="${F.Y(-d)}" stroke="var(--rule)"/>` + text(F.L - 6, F.Y(-d) + 4, count(d), "end")).join("");
const mark = (x, y, c, r = 3.4) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${c}" stroke="${INK}" stroke-width="0.4"/>`;

// ---- where the profiles are, and what they look like (real)
function data(box, alt) {
  const two = halves(box, ["Where they are", "What they measured"]), D = DATA.sea, [W0, S0, E0, N0] = D.frame, tone = (i) => shade((P.celsius[i][DATA.colour] - 1.5) / 9), n = P.lat.length;
  plot(two[0], alt, (W) => { const c = Math.cos((53 * Math.PI) / 180), s = Math.min((W - 40) / ((E0 - W0) * c), 330 / (N0 - S0)), w = (E0 - W0) * c * s, H = (N0 - S0) * s, X = (v) => 34 + (v - W0) * c * s, Y = (v) => (N0 - v) * s + 4; let q = `<clipPath id="lv"><rect x="34" y="4" width="${w}" height="${H}"/></clipPath><rect x="34" y="4" width="${w}" height="${H}" fill="none" stroke="var(--rule)"/><g clip-path="url(#lv)">`; for (const r of D.land) q += `<path d="${path(r.filter((_, i) => i % 2 === 0).map(X), r.filter((_, i) => i % 2).map(Y))}Z" fill="var(--muted)"/>`; q += "</g>"; for (let i = 0; i < n; i++) q += mark(X(P.lon[i]), Y(P.lat[i]), tone(i)); for (const v of [-45, -50, -55, -60]) q += text(30, Y(v) + 4, `${-v}° S`, "end"); for (const v of [130, 140, 150]) q += text(X(v), H + 20, `${v}° E`); return [H + 28, q]; });
  plot(two[1], alt, (W) => { const F = water(W, 354); let s = F.s + floors(F); for (let i = 0; i < n; i++) s += `<path d="${deeper(F, P.celsius[i])}" fill="none" stroke="${tone(i)}" stroke-width="1" opacity="0.75"/>`; return [354, s]; });
  say(make("div", box, "say"), `${n} of the `, [count(DATA.total)], ` profiles, coloured by their temperature at ${L[DATA.colour]} m, from blue (1.5 °C) to orange (10.5 °C).`);
}

// ---- the curve in the space of profiles (computed)
const PAIRS = { "300 and 700 m": [5, 8], "10 and 300 m": [0, 5], "500 and 1,000 m": [7, 9] };
function bend(box, alt) {
  let pair = "300 and 700 m", at = null; const tools = make("div", box, "tools"), move = slider(tools, "Hidden number", C.x[0], C.x.at(-1), 0.05, 0, (v) => num(v, 2));
  const near = () => { let k = 0; C.x.forEach((v, i) => { if (Math.abs(v - move.value) < Math.abs(C.x[k] - move.value)) k = i; }); return k; };
  const two = halves(box, ["Two depths of all profiles", "The profile at this number"]), a = plot(two[0], alt, (W) => { const [i, j] = PAIRS[pair], v = (k) => P.celsius.map((r) => r[k]), lim = (k) => { const u = v(k); return [Math.min(...u) - 0.5, Math.max(...u) + 0.5]; }, F = frame(W, 330, lim(i), lim(j), { left: 30, yticks: [0, 2, 4, 6, 8, 10].filter((t) => t > lim(j)[0] && t < lim(j)[1]), xticks: [0, 3, 6, 9, 12, 15].filter((t) => t > lim(i)[0] && t < lim(i)[1]).map((t) => [t, `${t}`]), x: `at ${count(L[i])} m, °C`, y: `at ${count(L[j])} m, °C` }); let s = F.s; P.celsius.forEach((r) => { s += dot(F.X(r[i]), F.Y(r[j]), "muted", 2.6); }); s += line(path(C.straight.map((r) => F.X(r[i])), C.straight.map((r) => F.Y(r[j]))), "f2", 2.2) + line(path(C.y.map((r) => F.X(r[i])), C.y.map((r) => F.Y(r[j]))), "f4", 3); const r = C.y[near()]; return [330, s + dot(F.X(r[i]), F.Y(r[j]), "ink", 6)]; });
  const b = plot(two[1], alt, (W) => { const F = water(W, 330), k = near(), s = L.map((_, d) => 1.645 * Math.hypot(C.sd[k][d], DATA.noise[d])); return [330, F.s + floors(F) + `<path d="${path([...C.y[k].map((v, d) => F.X(clamp(v - s[d], -2, 17))), ...C.y[k].map((v, d) => F.X(clamp(v + s[d], -2, 17))).reverse()], [...L, ...[...L].reverse()].map((d) => F.Y(-d)))}Z" fill="var(--f4)" opacity="0.2"/>` + line(deeper(F, C.y[k]), "f4", 3)]; });
  key(box, [["muted", "a profile", "dot"], ["f4", "the curve of the GP-LVM"], ["f2", "the line of PCA"]]);
  const go = choose(box, Object.keys(PAIRS).map((k) => [k, k]), pair, (v) => { pair = v; tell(); }), tell = () => { move.put(); a.redraw(); b.redraw(); if (at) say(at, "At this place of the curve the water has ", [deg(C.y[near()][0])], " at the top, ", [deg(C.y[near()][5])], " at 300 m and ", [deg(C.y[near()][9])], " at 1,000 m."); };
  move.input.oninput = tell; at = quiet(box); go();
}

// ---- what the hidden number means (computed against real)
function meaning(box, alt) {
  const M = { height: ["Dynamic height", "dynamic height, m", P.height, [0.5, 1.9], [0.6, 1, 1.4, 1.8], 1], lat: ["Latitude", "latitude, °", P.lat, [-63, -43], [-60, -55, -50, -45], 0], day: ["Day of the year", "day of the year", P.day.map((d) => d % 365.25), [0, 366], [0, 90, 180, 270, 360], 0] }; let k = "height", n = "x1", out = null;
  const p = plot(make("div", box), alt, (W) => { const [, label, y, lim, ticks, digits] = M[k], F = frame(W, 310, [-3.2, 3.6], lim, { left: 36, yticks: ticks, digits, xticks: [-3, -2, -1, 0, 1, 2, 3].map((v) => [v, num(v, 0)]), x: n === "x1" ? "the one hidden number" : "the second of two hidden numbers", y: label }); let s = F.s; P[n].forEach((x, i) => { s += line(`M${F.X(x - 2 * P["s" + n][i]).toFixed(1)},${F.Y(y[i]).toFixed(1)}H${F.X(x + 2 * P["s" + n][i]).toFixed(1)}`, "f4", 1.2, 'opacity="0.5"') + dot(F.X(x), F.Y(y[i]), "f4", 3); }); return [310, s]; });
  const tell = () => { p.redraw(); if (out) say(out, n === "x1" ? { height: "No fit has seen the dynamic height, and still the points lie on one curve.", lat: "The number falls to the south, but the current meanders, so the latitude alone does not say which water it is.", day: "The one number has no season." }[k] : { height: "With a second number for the rest, there is nothing left of the height.", lat: "The second number has little to do with the place.", day: "A weak season: a wave with a period of one year explains 20 % of it." }[k]); };
  const g1 = choose(box, [["x1", "One number"], ["x2", "The second of two"]], n, (v) => { n = v; tell(); }), g2 = choose(box, Object.entries(M).map(([a, b]) => [a, b[0]]), k, (v) => { k = v; tell(); }); out = quiet(box); g1(); g2(); tell();
}

// ---- spare numbers are switched off (computed)
function spare(box, alt) {
  const T = DATA.weights; plot(box, alt, (W) => { const F = frame(W, 260, [0.4, T.length * 6 + 0.2], [0, 1.15], { left: 28, yticks: [0, 0.5, 1], digits: 1, xticks: T.map((t, i) => [i * 6 + 3, `${t.many} profiles`]), x: "five hidden numbers each, sorted", y: "share of the largest" }), w = Math.min(38, (F.X(2) - F.X(1)) * 0.75); let s = F.s; T.forEach((t, i) => t.weight.forEach((v, j) => { const x = F.X(i * 6 + j + 1), u = v / t.weight[0]; s += `<rect x="${x - w / 2}" y="${F.Y(u)}" width="${w}" height="${Math.max(F.Y(0) - F.Y(u), 1)}" fill="var(--f4)" opacity="0.85"/>` + (w < 22 ? "" : text(x, F.Y(u) - 6, u < 0.005 ? "0" : num(u, 2))); })); return [260, s]; });
}

// ---- a new profile, read from the top (computed), and the rest of it (real)
function top(box, alt) {
  const R = DATA.fill, tools = make("div", box, "tools"), many = slider(tools, "Readings from the top", 1, R.steps.length, 1, 1, (v) => `${v}, down to ${count(L[v - 1])} m`), two = halves(box, ["The profile", "Its hidden number"]); let out = null;
  const a = plot(two[0], alt, (W) => { const F = water(W, 350), q = R.steps[many.value - 1], s = q.sd_y.map((v) => 1.645 * v); let g = F.s + floors(F) + `<path d="${path([...q.mean.map((v, d) => F.X(clamp(v - s[d], -2, 17))), ...q.mean.map((v, d) => F.X(clamp(v + s[d], -2, 17))).reverse()], [...L, ...[...L].reverse()].map((d) => F.Y(-d)))}Z" fill="var(--f4)" opacity="0.2"/>` + line(deeper(F, q.mean), "f4", 2.6); R.celsius.forEach((v, d) => { const x = F.X(v), y = F.Y(-L[d]); g += d < many.value ? dot(x, y, "ink", 5) : `<circle cx="${x}" cy="${y}" r="4.5" fill="none" stroke="var(--ink)" stroke-width="1.6"/>`; }); return [350, g]; });
  const b = plot(two[1], alt, (W) => { const q = R.steps[many.value - 1], xs = range(-3, 3, 0.02), F = frame(W, 350, [-3, 3], [0, 1.1], { left: 8, yticks: [], xticks: [-2, 0, 2].map((v) => [v, num(v, 0)]), x: "the hidden number of this profile", y: " " }), X = xs.map(F.X), g = xs.map((x) => Math.exp(-0.5 * ((x - q.x) / q.sd) ** 2)), o = xs.map((x) => q.sd * Math.exp(-0.5 * x * x)); return [350, F.s + line(path(X, o.map(F.Y)), "muted", 1.6, 'stroke-dasharray="5 4"') + fill(area(X, X.map(() => F.Y(0)), g.map(F.Y)), "f4", 0.25) + line(path(X, g.map(F.Y)), "f4", 2.4)]; });
  key(box, [["ink", "readings that were used", "dot"], ["f4", "what the model says, with 90 % ranges", "band"], ["muted", "before any reading"]]); out = quiet(box);
  const go = () => { many.put(); a.redraw(); b.redraw(); const q = R.steps[many.value - 1], k = many.value, off = Math.sqrt(q.mean.slice(k).reduce((s, v, i) => s + (v - R.celsius[k + i]) ** 2, 0) / (L.length - k)); say(out, `The hidden number is `, [`${num(q.x, 2)} ± ${num(q.sd, 2)}`], `, and the readings below (open circles) are missed by `, [deg(off, 2)], "."); }; many.input.oninput = go; go();
}

// ---- against 300 other profiles (computed)
function score(box, alt) {
  const S = DATA.score, M = { error: ["Error", "typical error below 300 m, °C", [0.25, 0.85], [0.3, 0.5, 0.7], 1, ""], inside: ["Ranges that hold", "90 % ranges that hold, %", [0, 100], [0, 30, 60, 90], 0, " %"] }; let k = "error", many = "300", out = null;
  const p = plot(make("div", box), alt, (W) => { const [, label, lim, ticks, digits] = M[k], F = frame(W, 290, [0.6, 6.4], lim, { left: 32, yticks: ticks, digits, xticks: [1, 2, 3, 4, 5, 6].map((v) => [v, `${v}`]), x: "hidden numbers", y: label }); let s = F.s; if (k === "inside") s += `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(90)}" y2="${F.Y(90)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`; for (const [w, [, c]] of Object.entries(WAY)) { const r = S.filter((q) => q.way === w && q.many === +many), f = k === "inside" ? 100 : 1; r.forEach((q) => { s += `<line x1="${F.X(q.numbers)}" x2="${F.X(q.numbers)}" y1="${F.Y(clamp(f * q[k][1], ...lim))}" y2="${F.Y(clamp(f * q[k][2], ...lim))}" stroke="var(--${c})" stroke-width="2" opacity="0.5"/>`; }); s += line(path(r.map((q) => F.X(q.numbers)), r.map((q) => F.Y(clamp(f * q[k][0], ...lim)))), c, 2.4) + r.map((q) => `<circle cx="${F.X(q.numbers)}" cy="${F.Y(clamp(f * q[k][0], ...lim))}" r="4" fill="var(--${c})"/>`).join(""); } return [290, s]; });
  key(box, Object.values(WAY).map(([a, c]) => [c, a]));
  const tell = () => { p.redraw(); if (!out) return; const g = (w, q) => S.find((r) => r.way === w && r.many === +many && r.numbers === q)[k][0], v = (x) => (k === "error" ? deg(x, 2) : `${num(100 * x, 0)} %`); say(out, `One hidden number, ${many} profiles: PCA `, [v(g("linear", 1))], ", point estimates ", [v(g("point", 1))], ", Bayesian ", [v(g("bayes", 1))], +many < 300 ? `. The bars are the range over ${DATA.draws} draws of the profiles.` : "."); };
  const g1 = choose(box, Object.entries(M).map(([a, b]) => [a, b[0]]), k, (v) => { k = v; tell(); }), g2 = choose(box, ["30", "100", "300"].map((v) => [v, `${v} profiles`]), many, (v) => { many = v; tell(); }); out = quiet(box); g1(); g2(); tell();
}

const FIGURES = { data, bend, meaning, spare, top, score };
