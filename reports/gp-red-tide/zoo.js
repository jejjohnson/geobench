// ---- the coast, in km from 83.6° W, 25.75° N; the colours: more orange is more cells
const L10 = Math.log10, KX = 111.2 * Math.cos((27 * Math.PI) / 180), WIDE = 2.45 * KX, HIGH = 2.85 * 111.2, LN = Math.log(10), LIMIT = 1000 / 3;
const INKS = { poisson: "f3", negbin: "f1", censored: "f4", ordered: "f2", plus_one: "muted", fish: "f4" };
const heat = (t) => mix(rgb("panel"), rgb("f1"), t), paint = (q) => `rgb(${q})`, KIND = ["no cell seen", "below 10,000", "10,000 to 100,000", "100,000 to a million", "a million and more"], shade = (k) => heat([0, 0.25, 0.5, 0.75, 1][k]);
const kindOf = (c) => (c === 0 ? 0 : c < 30 ? 1 : c < 300 ? 2 : c < 3000 ? 3 : 4), cells = (v) => (v < 1 ? "less than 1" : count(+v.toPrecision(2))), DAYS = (d) => `${d} August`;
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const TEN = (a, b, step = 1) => range(a, b, step).map((k) => [k, k < 0 ? "" : count(10 ** k)]);
const rules = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
// `draw(g, X, Y, s)` in degrees; the land is drawn on top
function chart(parent, alt, draw) {
  const c = make("canvas", parent); c.style.maxWidth = "25rem"; c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), s = W / WIDE, H = HIGH * s, X = (lon) => (lon + 83.55) * KX * s, Y = (lat) => H - (lat - 25.75) * 111.2 * s; c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); g.fillStyle = ink("panel"); g.fillRect(0, 0, W, H); draw(g, X, Y, s, () => {
    g.strokeStyle = ink("ink"); g.fillStyle = ink("rule"); g.lineWidth = 1; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(X(r[i]), Y(r[i + 1])); const n = r.length; if (Math.hypot(r[0] - r[n - 2], r[1] - r[n - 1]) > 0.5) { g.stroke(); g.lineTo(X(-79), Y(r[n - 1])); g.lineTo(X(-79), Y(r[1])); g.fill(); } else { g.closePath(); g.fill(); g.stroke(); } } });
    g.fillStyle = ink("ink"); g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "center"; for (const k of [83, 82]) g.fillText(k + "° W", X(-k), H - 4); g.textAlign = "left"; for (const k of [26, 27, 28]) g.fillText(k + "° N", 4, Y(k) + 4); g.textAlign = "left"; for (const [w, lat, lon] of [["Tampa", 27.95, -82.42], ["Sarasota", 27.34, -82.5], ["Fort Myers", 26.64, -81.85], ["Naples", 26.14, -81.77]]) g.fillText(w, X(lon), Y(lat)); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw };
}
const B = { lon: Array.from(unpack(DATA.bottles.lon, Int16Array), (v) => v / 1e4 - 84), lat: Array.from(unpack(DATA.bottles.lat, Int16Array), (v) => v / 1e4 + 25), day: unpack(DATA.bottles.day, Uint8Array), n: unpack(DATA.bottles.count, Int32Array), km: unpack(DATA.bottles.km, Int16Array) }, NB = B.n.length;

// ---- the bottles (real)
function data(box, alt) {
  let all = true; const tools = make("div", box, "tools"), w = slider(tools, "Week", 0, 4, 1, 1, (v) => `${1 + 7 * v} to ${Math.min(31, 7 + 7 * v)} August`), on = (i) => all || Math.floor((B.day[i] - 1) / 7) === w.value, [l, r] = halves(box, ["Where", "How many, along the coast"]), order = Array.from({ length: NB }, (_, i) => i).sort((a, b) => B.n[a] - B.n[b]);
  const m = chart(l, alt, (g, X, Y, s, land) => { land(); for (const i of order) if (on(i)) { g.beginPath(); g.arc(X(B.lon[i]), Y(B.lat[i]), 3.6, 0, 7); g.fillStyle = paint(shade(kindOf(B.n[i]))); g.fill(); g.strokeStyle = ink("ink"); g.lineWidth = 0.6; g.stroke(); } });
  const up = (n) => (n ? L10(n / 0.003) : 1.7), p = plot(r, alt, (W) => { const f = frame(W, 330, [-190, 190], [1.4, 8.2], { left: 76, yticks: [], xticks: [[-118, "Naples"], [10, "Venice"], [111, "Clearwater"]], x: "south-east to north-west", y: "cells per litre" }); let s = f.s + rules(f, W, [[1.7, "none"], ...TEN(3, 8)]); for (const i of order) if (on(i) && Math.abs(B.km[i]) < 190) s += dot(f.X(B.km[i]), f.Y(up(B.n[i])), B.n[i] ? "f1" : "muted", 2.6); return [330, s]; });
  const legend = make("div", box, "key"); const swatches = () => { legend.replaceChildren(); KIND.forEach((t, k) => { const q = make("span", legend, "dot", t); q.style.setProperty("--k", paint(shade(k))); }); }; swatches(); onTheme(swatches);
  const go = choose(box, [["all", "All of August"], ["one", "One week"]], "all", (k) => { all = k === "all"; tools.style.display = all ? "none" : ""; draw(); }), out = quiet(box);
  function draw() { m.redraw(); p.redraw(); let n = 0, none = 0, fish = 0; for (let i = 0; i < NB; i++) if (on(i)) { n++; none += B.n[i] === 0; fish += B.n[i] >= 300; } say(out, [`${count(n)} bottles`], ": ", [`${count(none)}`], " without a single cell, and ", [`${count(fish)}`], " with at least 100,000 cells per litre, the level at which fish die."); }
  w.input.oninput = () => { w.put(); draw(); }; go();
}

// ---- one bottle and what five likelihoods make of it: computed here
const gam = (x) => { if (x < 7) return gam(x + 1) - Math.log(x); const z = 1 / (x * x); return (x - 0.5) * Math.log(x) - x + 0.5 * Math.log(2 * Math.PI) + (1 / 12 - z * (1 / 360 - z / 1260)) / x; };
const pdf = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
const cdf = (z) => { if (z > 0) return 1 - cdf(-z); if (z < -7) return pdf(z) / -z; const t = 1 / (1 - 0.2316419 * z); return pdf(z) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); };
const SET = DATA.set, EDGES = [LIMIT, 1e4, 1e5, 1e6].map(Math.log), logadd = (a, b) => Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
const LOOK = {
  poisson: (c, f) => { const r = f + Math.log(0.003); return c * r - Math.exp(r); },
  negbin: (c, f) => { const r = f + Math.log(0.003), a = Math.log(SET.alpha), b = logadd(a, r); return SET.alpha * (a - b) + c * (r - b); },
  ordered: (c, f) => { const k = kindOf(c), s = SET.sigma, lo = k ? (EDGES[k - 1] - f) / s : -40, hi = k < 4 ? (EDGES[k] - f) / s : 40; return Math.log(Math.max(1e-300, lo > 0 ? cdf(-lo) - cdf(-hi) : cdf(hi) - cdf(lo))); },
  fish: (c, f) => Math.log(cdf(((c >= 300 ? 1 : -1) * (f - EDGES[2])) / SET.sigma)),
};
const SAYS = { poisson: "the count, if all bottles were equal", negbin: "the count, with patches", ordered: "the category, with patches", fish: "only: at least 100,000 or not" };
function bottle(box, alt) {
  const CS = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 100000], xs = range(0, 9, 0.02), tools = make("div", box, "tools"), k = slider(tools, "Cells under the microscope", 0, CS.length - 1, 1, 5, (i) => count(CS[i])); let set;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 280, [0, 9], [0, 1.05], { left: 30, yticks: [0, 0.5, 1], digits: 1, xticks: W < 520 ? [[1, "10"], [3, "1,000"], [5, "100,000"], [7, "10 million"]] : TEN(1, 8), x: "cells per litre at the place, f", y: "p(this bottle | f), divided by its highest value" }); let s = f.s; for (const w of ["fish", "ordered", "negbin", "poisson"]) s += line(path(xs.map(f.X), set[w].map(f.Y)), INKS[w], 2.6); return [280, s]; });
  key(box, Object.keys(SAYS).map((w) => [INKS[w], SAYS[w]])); const out = quiet(box);
  function draw() { const c = CS[k.value]; set = {}; for (const w in LOOK) { const v = xs.map((x) => LOOK[w](c, x * LN)), top = Math.max(...v); set[w] = v.map((q) => Math.exp(q - top)); } p.redraw(); const ends = (w) => { const on = xs.filter((_, i) => set[w][i] > Math.exp(-2)), lo = on[0], hi = on[on.length - 1]; return lo < 0.01 && hi > 8.99 ? "anything" : lo < 0.01 ? `at most ${cells(10 ** hi)}` : hi > 8.99 ? `at least ${cells(10 ** lo)}` : `${cells(10 ** lo)} to ${cells(10 ** hi)}`; };
    say(out, c === 0 ? "No cell seen. " : `${count(c)} cells in 3 mL are ${cells(c / 0.003)} per litre. `, "Cells per litre that fit: ", [ends("poisson")], " if all bottles were equal, ", [ends("negbin")], " with patches, ", [ends("ordered")], " from the category, and ", [ends("fish")], " from the yes or no."); }
  k.input.oninput = () => { k.put(); draw(); }; draw();
}

// ---- how much of the reading a coarser one keeps: Fisher information, computed here
function keep(box, alt) {
  const FS = [1.5, 2, 3, 5, 8, 14, 25], xs = range(1, 8, 0.05), tools = make("div", box, "tools"), k = slider(tools, "Two bottles at one place differ by a factor of", 0, 6, 1, 5, (i) => `${FS[i]}`); let set;
  const kept = (edges, f, s) => { let sum = 0; const e = [-Infinity, ...edges, Infinity]; for (let i = 0; i + 1 < e.length; i++) { const a = (e[i] - f) / s, b = (e[i + 1] - f) / s, P = a > 0 ? cdf(-a) - cdf(-b) : cdf(b) - cdf(a), d = (isFinite(a) ? pdf(a) : 0) - (isFinite(b) ? pdf(b) : 0); if (P > 1e-14) sum += (d * d) / P; } return sum; };
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [1, 8.35], [0, 104], { left: 36, yticks: [0, 25, 50, 75, 100], xticks: W < 520 ? [[1, "10"], [3, "1,000"], [5, "100,000"], [7, "10 million"]] : TEN(1, 8), x: "cells per litre at the place", y: "% of the information in the number itself" }); let s = f.s; EDGES.forEach((e) => (s += `<line x1="${f.X(e / LN)}" x2="${f.X(e / LN)}" y1="18" y2="${270 - f.B}" stroke="var(--muted)" stroke-dasharray="2 4"/>`)); s += line(path(xs.map(f.X), set.fish.map(f.Y)), "f4", 2.6) + line(path(xs.map(f.X), set.ordered.map(f.Y)), "f2", 2.6); return [270, s]; });
  key(box, [["f2", "the category (five of them)"], ["f4", "only: at least 100,000 or not"], ["muted", "the edges of the categories"]]); const out = quiet(box);
  function draw() { const s = Math.log(FS[k.value]); set = { ordered: xs.map((x) => 100 * kept(EDGES, x * LN, s)), fish: xs.map((x) => 100 * kept([EDGES[2]], x * LN, s)) }; p.redraw(); const at = (w, v) => set[w][Math.round((v - 1) / 0.05)]; say(out, "At 30,000 cells per litre the category keeps ", [`${num(at("ordered", 4.5), 0)} %`], " of what the number says, and the yes or no ", [`${num(at("fish", 4.5), 0)} %`], ". At a hundred million they keep ", [`${num(at("ordered", 8), 0)} %`], " and ", [`${num(at("fish", 8), 0)} %`], "."); }
  k.input.oninput = () => { k.put(); draw(); }; draw();
}

const PLACES = [[5, "Naples"], [40, "Sanibel"], [120, "Sarasota"], [180, "Clearwater"]];
// ---- the beach, day by day (computed with the best settings of each likelihood)
function coast(box, alt) {
  const T = {}; for (const w in DATA.beach.mean) T[w] = [unpack(DATA.beach.mean[w], Int16Array), unpack(DATA.beach.sd[w], Int16Array)]; const N = 44, xs = range(0, 215, 5), near = DATA.beach.near; let way = "poisson";
  const tools = make("div", box, "tools"), d = slider(tools, "Day", 1, 31, 1, 13, DAYS), p = plot(make("div", box), alt, (W) => { const f = frame(W, 310, [0, 215], [0, 9], { left: 86, yticks: [], xticks: PLACES.filter((_, i) => W > 480 || i !== 1), x: "along the beach", y: "cells per litre" }); const row = (d.value - 1) * N, Y = (v) => f.Y(clamp(v / LN, 0, 9)), m = [], lo = [], hi = []; for (let i = 0; i < N; i++) { const a = T[way][0][row + i] / 100, b = T[way][1][row + i] / 100; m.push(Y(a)); lo.push(Y(a - 2 * b)); hi.push(Y(a + 2 * b)); }
    let s = f.s + rules(f, W, [[0, "1"], [2, "100"], [4, "10,000"], [5, "100,000"], [6, "1,000,000"], [8, "100,000,000"]]) + fill(area(xs.map(f.X), lo, hi), INKS[way], 0.25) + line(path(xs.map(f.X), m), INKS[way], 2.6); for (const [x, day, n] of near) if (Math.abs(day - d.value) <= 2) s += n ? dot(f.X(x), f.Y(L10(n / 0.003)), "ink", 3) : `<path d="M${f.X(x) - 4},${f.Y(L10(LIMIT))}h8l-4,7z" fill="none" stroke="var(--ink)"/>`; return [310, s]; });
  const legend = make("div", box); const go = choose(box, [["poisson", "Poisson"], ["negbin", "Negative binomial"], ["censored", "Censored"]], "poisson", (k) => { way = k; draw(); }), out = quiet(box);
  function draw() { p.redraw(); legend.replaceChildren(); key(legend, [[INKS[way], "the map"], [INKS[way], "two error bars", "band"], ["ink", "bottles near the beach, two days around (▽: no cell seen)", "dot"]]); const a = T[way][0].slice((d.value - 1) * N, d.value * N); let jumps = 0; for (let i = 1; i < N; i++) jumps += Math.abs(a[i] - a[i - 1]) / 100 > Math.log(1000); say(out, "From one place to the next, 5 km away, the map changes by more than a factor of 1,000 in ", [`${jumps} of 43`], " steps. ", way === "poisson" ? "It has to run through every single bottle, and between them it knows nothing." : "The bottles scatter around the curve, as two bottles from one place do."); }
  d.input.oninput = () => { d.put(); draw(); }; go();
}

// ---- storms, counted in bins (computed)
function storms(box, alt) {
  const R = DATA.storms, xs = range(0.5, 364.5, 2), MON = [[0, "Jan"], [90, "Apr"], [181, "Jul"], [273, "Oct"]].map(([d, w]) => [d + 14, w]); let row = R.rows[0];
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 290, [0, 365], [0, 31], { yticks: [0, 10, 20, 30], xticks: MON, x: "day of the year", y: "storms per day in a century" }), c = row.count, w = 365 / c.length; let s = f.s; c.forEach((n, i) => { const h = n / (w * R.seasons) * 100; s += `<rect x="${f.X(i * w)}" width="${Math.max(0.5, f.X(w) - f.X(0) - (c.length > 80 ? 0 : 1))}" y="${f.Y(h)}" height="${f.Y(0) - f.Y(h)}" fill="var(--muted)" opacity="0.35"/>`; }); const between = (v, x) => { const i = clamp((x - 2.5) / 5, 0, 71.999), k = Math.floor(i); return v[k] + (i - k) * (v[k + 1] - v[k]); }, m = xs.map((x) => between(row.mean, x)), sd = xs.map((x) => between(row.sd, x)), X = xs.map(f.X), at = (k) => m.map((v, i) => f.Y(Math.exp(v + k * sd[i]))); s += fill(area(X, at(-2), at(2)), "f1", 0.3) + line(path(X, at(0)), "f1", 2.6); return [290, s]; });
  key(box, [["muted", "storms in a bin, divided by its width and 0.55 centuries", "band"], ["f1", "the rate, with two error bars"]]); const go = choose(box, R.rows.map((r, i) => [`${i}`, ["Bins of a day", "Five days", "Half a month", "A month"][i]]), "0", (k) => { row = R.rows[+k]; p.redraw(); const none = row.count.filter((n) => n === 0).length; say(out, `${count(row.count.length)} bins, ${count(none)} of them empty. At the peak: `, [`${num(row.rate, 1)} storms per day in a century`], ` (${num(row.low, 1)} to ${num(row.high, 1)}), on day ${row.peak + 1} of the year.`); }), out = quiet(box); go();
}

// ---- one odd reading: a GP along the coast, computed here
const LINE = DATA.line, matern = (d, a) => { const r = (Math.sqrt(3) * Math.abs(d)) / a; return (1 + r) * Math.exp(-r); };
function robust(x, y, way, { mean, size, reach, noise }) {   // the mode by reweighting: for Student-t each reading's noise grows with its distance to the map
  const n = x.length, K = x.map((a) => x.map((b) => size ** 2 * matern(a - b, reach))); let w = new Array(n).fill(way === "student" ? 1.25 : 1), a, L, f;
  for (let t = 0; t < (way === "student" ? 60 : 1); t++) { L = cholesky(K.map((r, i) => r.map((v, j) => v + (i === j ? noise ** 2 / w[i] : 0)))); const z = forward(L, y.map((v) => v - mean)); a = new Float64Array(n); for (let i = n - 1; i >= 0; i--) { let s = z[i]; for (let j = i + 1; j < n; j++) s -= L[j][i] * a[j]; a[i] = s / L[i][i]; } f = K.map((r) => r.reduce((s, v, j) => s + v * a[j], mean)); if (way === "student") w = y.map((v, i) => 5 / (4 + ((v - f[i]) / noise) ** 2)); }
  return { L, a, w };
}
function pull(box, alt) {
  const xs = range(LINE.low, LINE.high, 0.5), tools = make("div", box, "tools"), v = slider(tools, "The odd reading", 2, 36, 0.5, LINE.y[LINE.odd], (q) => `${num(q, 1)}`), ways = ["gaussian", "student"], hue = { gaussian: "f4", student: "f1" }; let now;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 290, [LINE.low, LINE.high], [0, 42], { yticks: [0, 10, 20, 30, 40], xticks: range(-20, 80, 20).map((k) => [k, `${k}`.replace("-", "−")]), x: "km along the coast (Venice is 0)", y: "salinity" }), X = xs.map(f.X), at = (w, k) => now[w].mean.map((m, i) => f.Y(m + k * now[w].sd[i])); let s = f.s; for (const w of ways) s += fill(area(X, at(w, -2), at(w, 2)), hue[w], 0.18); for (const w of ways) s += line(path(X, at(w, 0)), hue[w], 2.6); LINE.x.forEach((x, i) => (s += dot(f.X(x), f.Y(i === LINE.odd ? v.value : LINE.y[i]), i === LINE.odd ? "f2" : "ink", i === LINE.odd ? 6 : 3))); return [290, s]; });
  key(box, [["f4", "Gaussian noise"], ["f1", "Student-t noise"], ["ink", "bottles from 21 to 31 August", "dot"], ["f2", "the odd one", "dot"]]); const out = quiet(box);
  function draw() { const y = LINE.y.map((q, i) => (i === LINE.odd ? v.value : q)); now = {}; for (const w of ways) { const S = LINE.set[w], r = robust(LINE.x, y, w, S), mean = [], sd = []; for (const x of xs) { const k = LINE.x.map((b) => S.size ** 2 * matern(x - b, S.reach)), t = forward(r.L, k); mean.push(k.reduce((s, q, j) => s + q * r.a[j], S.mean)); sd.push(Math.sqrt(Math.max(0, S.size ** 2 - t.reduce((s, q) => s + q * q, 0)))); } now[w] = { mean, sd, w: r.w[LINE.odd] }; } p.redraw(); const i = Math.round((LINE.x[LINE.odd] - LINE.low) / 0.5); say(out, "At its place, Gaussian noise gives ", [num(now.gaussian.mean[i], 1)], " and Student-t noise ", [num(now.student.mean[i], 1)], ". In the Student-t map the reading weighs as much as ", [`${num(100 * now.student.w / 1.25, 0)} %`], " of a good one."); }
  v.input.oninput = () => { v.put(); draw(); }; draw();
}

// ---- eleven depths of a cast, with and without the sign built in (computed)
function cast(box, alt) {
  const C = DATA.casts, NZ = C.depth.length, T = {}; for (const k in C.v) T[k] = unpack(C.v[k], Int16Array); let what = "oxygen"; const tools = make("div", box, "tools"), k = slider(tools, "Station", 1, C.n, 1, 1, (i) => `${i} of ${C.n}`), parts = halves(box, ["A plain GP", "With the sign built in"]);
  const side = (parent, tail) => plot(parent, alt, (W) => { const ox = what === "oxygen", f = frame(W, 340, ox ? [-70, 260] : [21.5, 28], [-1010, 30], { left: 44, yticks: [], xticks: ox ? [0, 100, 200].map((v) => [v, `${v}`]) : [22, 24, 26, 28].map((v) => [v, `${v}`]), x: ox ? "oxygen, µmol/kg" : "density − 1000, kg/m³", y: "depth, m" }), row = (n) => Array.from(T[n].slice((k.value - 1) * NZ, k.value * NZ), (v) => v / C.scale[what]), X = (v) => f.X(clamp(v, ox ? -70 : 21.5, ox ? 260 : 28)), Y = C.depth.map((d) => f.Y(-d)), g = row(what + tail + "_guess"), truth = row(what);
    let s = f.s + rules(f, W, [0, 250, 500, 750, 1000].map((d) => [-d, count(d)])); if (ox) s += `<rect x="${f.L}" width="${f.X(0) - f.L}" y="18" height="${f.Y(-1010) - 18}" fill="var(--rule)" opacity="0.6"/>`; s += `<path d="${path([...row(what + tail + "_high").map(X), ...row(what + tail + "_low").map(X).reverse()], [...Y, ...[...Y].reverse()])}Z" fill="var(--f4)" opacity="0.25"/>` + line(path(truth.map(X), Y), "ink", 1.6, 'stroke-dasharray="4 3"') + line(path(g.map(X), Y), "f4", 2.4); for (let i = 1; i < NZ; i++) if (ox ? g[i] < 0 : g[i] < g[i - 1] - 0.002) s += line(path([X(g[i - 1]), X(g[i])], [Y[i - 1], Y[i]]), "f1", 4); C.seen.forEach((i) => (s += dot(X(truth[i]), Y[i], "ink", 3.4))); return [340, s]; });
  const a = side(parts[0], ""), b = side(parts[1], "_sign"); key(box, [["ink", "readings that the GP sees", "dot"], ["ink", "all readings"], ["f4", "the map and its 95 % band"], ["f1", "impossible: negative, or lighter below"]]);
  const go = choose(box, [["oxygen", "Oxygen: never negative"], ["density", "Density: never falls with depth"]], "oxygen", (w) => { what = w; k.value = C.first[w]; draw(); }), out = quiet(box);
  function draw() { a.redraw(); b.redraw(); const off = (tail) => { const g = T[what + tail + "_guess"], t = T[what]; let s = 0, n = 0; for (let i = 0; i < NZ; i++) if (!C.seen.includes(i)) { s += ((g[(k.value - 1) * NZ + i] - t[(k.value - 1) * NZ + i]) / C.scale[what]) ** 2; n++; } return num(Math.sqrt(s / n), what === "oxygen" ? 1 : 3); }; const u = what === "oxygen" ? " µmol/kg" : " kg/m³"; say(out, "Off at the depths in between by ", [off("") + u], " without the sign and ", [off("_sign") + u], " with it."); }
  k.input.oninput = () => { k.put(); draw(); }; go();
}

// ---- pieces of coast that no fit has seen (computed)
function hidden(box, alt) {
  const H = DATA.hidden, ROWS = Object.keys(H.words), [l, r] = halves(box, ["The score of a hidden bottle", "Said, and what came"]); let way = "poisson";
  const a = plot(l, alt, (W) => { const x0 = -2.0, f = frame(W, 60 + ROWS.length * 25, [x0, -1.1], [0, ROWS.length], { left: 150, yticks: [], xticks: [-1.8, -1.5, -1.2].map((v) => [v, num(v, 1)]), x: "nats, higher is better", y: "\u00a0" }); let s = f.s; ROWS.forEach((w, i) => { const v = H.methods[w].nats, y = f.Y(ROWS.length - i - 0.5), c = w.startsWith("near") || w === "all" ? "muted" : INKS[w] || "ink"; s += text(f.L - 8, y + 4, H.words[w], "end", w === way ? "ink" : "") + `<line x1="${f.L}" x2="${W - f.R}" y1="${y}" y2="${y}" stroke="var(--rule)"/>`; if (v < x0) s += `<path d="M${f.L + 12},${y - 5}l-9,5l9,5z" fill="var(--${c})"/>` + text(f.L + 18, y + 4, num(v, 1), "start"); else { const e = H.methods[w].nats_error; s += `<line x1="${f.X(v - e)}" x2="${f.X(v + e)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="2.5"/>` + dot(f.X(v), y, c, 5); } }); return [60 + ROWS.length * 25, s]; });
  const b = plot(r, alt, (W) => { const f = frame(W, 285, [0, 100], [0, 104], { left: 34, yticks: [0, 50, 100], xticks: [0, 50, 100].map((v) => [v, `${v}`]), x: "it said: at least 100,000, in %", y: "it was so, in %" }), q = H.bins[way]; return [285, f.s + `<line x1="${f.X(0)}" y1="${f.Y(0)}" x2="${f.X(100)}" y2="${f.Y(100)}" stroke="var(--muted)" stroke-dasharray="4 4"/>` + line(path(q.map((v) => f.X(100 * v.said)), q.map((v) => f.Y(100 * v.came))), INKS[way] || "ink", 2) + q.map((v) => dot(f.X(100 * v.said), f.Y(100 * v.came), INKS[way] || "ink", 2 + Math.sqrt(v.n) / 2.6)).join("")]; });
  const go = choose(box, ["poisson", "negbin", "censored", "ordered", "softmax", "near_10"].map((w) => [w, H.words[w]]), "poisson", (w) => { way = w; a.redraw(); b.redraw(); const m = H.methods[w]; say(out, `${H.words[w]}: `, [`${num(m.nats, 2)} nats`], " per bottle, and a Brier score of ", [num(m.fish, 3)], " for 100,000 cells per litre. The base rate has ", [num(H.methods.all.fish, 3)], "."); }), out = quiet(box); go();
}

// ---- the maps of the chance (computed)
function maps(box, alt) {
  const G = DATA.maps, lon = unpack(G.lon, Int16Array), lat = unpack(G.lat, Int16Array), T = {}; for (const w in G.v) T[w] = unpack(G.v[w], Uint8Array); const N = lon.length, words = { ordered: "The category", fish: "Only: at least 100,000 or not", seen: "Any cell at all", poisson: "Poisson" }; let way = "ordered";
  const tools = make("div", box, "tools"), d = slider(tools, "Day", 0, 10, 1, 4, (i) => DAYS(1 + 3 * i)), parts = halves(box, ["From the counts (negative binomial)", "\u00a0"]), one = (parent, name) => chart(parent, alt, (g, X, Y, s, land) => { const t = T[name()], r = 4.4 * s; for (let i = 0; i < N; i++) { g.fillStyle = paint(heat(t[d.value * N + i] / 200)); g.fillRect(X(lon[i] / 1e4 - 84) - r / 2, Y(lat[i] / 1e4 + 25) - r / 2, r, r); } land(); }), a = one(parts[0], () => "negbin"), b = one(parts[1], () => way); scale(box, "0 %", "100 %", heat);
  const go = choose(box, Object.entries(words), "ordered", (w) => { way = w; draw(); }), out = quiet(box);
  function draw() { a.redraw(); b.redraw(); parts[1].querySelector("b").textContent = words[way]; const big = (w) => { let n = 0; for (let i = 0; i < N; i++) n += T[w][d.value * N + i] > 100; return count(n * 16); }; say(out, "More likely than not: ", [`${big("negbin")} km²`], " on the left, ", [`${big(way)} km²`], way === "seen" ? " on the right, where the question is another one: at least one cell in 3 mL." : " on the right. The question is the same: at least 100,000 cells per litre in a bottle."); }
  d.input.oninput = () => { d.put(); draw(); }; go();
}

const FIGURES = { data, bottle, keep, coast, storms, pull, cast, hidden, maps };
