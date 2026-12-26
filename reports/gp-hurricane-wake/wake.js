// ---- the map around 24° N, 63° W: 2,320 × 2,000 km in squares of 40 km, areas are true
const WIDE = 58, TALL = 50, WEST = -1080, SOUTH = -960, CELL = 40, L10 = Math.log10, NIGHTS = 25, SUP = (k) => "10" + String(k).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
const SEEN = DATA.seen.map((s) => unpack(s, Uint8Array)), toC = (v) => 24 + v / 30;
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), 0.06 + 0.94 * Math.abs(clamp(t, -1, 1)));   // −1 blue, 0 pale, 1 orange
const warm = (c) => both((c - 28.7) / 2), warmScale = (box) => scale(box, "26.7 °C", "30.7 °C", (t) => warm(26.7 + 4 * t));
const halves = (box, words) => { const two = make("div", box, "row"); return words.map((w) => { const c = make("div", two); if (w) make("b", c, "", w); return c; }); };
const nights = (tools, first) => slider(tools, "Night", 0, NIGHTS - 1, 1, first, (v) => `${v + 1} September`);
const log = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
// `colour(i)` is the colour of a square; the coast, the buoys and the way of the hurricane until `night()` come on top
function sea(parent, alt, colour, night, extra) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%;max-width:560px;margin:0 auto"; let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const s = W / (WIDE * CELL), H = TALL * CELL * s, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); g.fillStyle = ink("panel"); g.fillRect(0, 0, W, H);
    const P = (x, y) => [(x - WEST) * s, H - (y - SOUTH) * s], q = CELL * s;
    for (let i = 0; i < WIDE * TALL; i++) { const v = colour(i); if (v) { g.fillStyle = `rgb(${v})`; g.fillRect((i % WIDE) * q, H - (Math.floor(i / WIDE) + 1) * q, q + 0.6, q + 0.6); } }
    g.lineWidth = 1; g.strokeStyle = ink("ink"); g.globalAlpha = 0.7; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(...P(r[i], r[i + 1])); g.stroke(); } g.globalAlpha = 1;
    if (night) { const now = night() + 0.27, T = DATA.track, been = T.filter((p) => p[0] <= now), all = T.filter((p) => p[0] >= now); g.strokeStyle = ink("ink"); g.lineWidth = 1.8; g.beginPath(); for (const p of been) g.lineTo(...P(p[1], p[2])); g.stroke(); g.setLineDash([3, 4]); g.lineWidth = 1.2; g.beginPath(); for (const p of all) g.lineTo(...P(p[1], p[2])); g.stroke(); g.setLineDash([]); const h = been[been.length - 1]; if (h && all.length) { g.fillStyle = ink("ink"); g.strokeStyle = ink("paper"); g.lineWidth = 2; g.beginPath(); g.arc(...P(h[1], h[2]), 6.5, 0, 7); g.fill(); g.stroke(); } }
    for (const b of DATA.buoys) { const [x, y] = P(b.x, b.y); g.fillStyle = ink("paper"); g.strokeStyle = ink("ink"); g.lineWidth = 1.5; g.fillRect(x - 3.5, y - 3.5, 7, 7); g.strokeRect(x - 3.5, y - 3.5, 7, 7); }
    if (extra) extra(g, P, s); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw);
  return { redraw, c };
}

// ---- what we have (real readings, averaged in squares)
function data(box, alt) {
  const tools = make("div", box, "tools"), n = nights(tools, 17), m = sea(make("div", box), alt, (i) => (SEEN[n.value][i] === 255 ? null : warm(toC(SEEN[n.value][i]))), () => n.value);
  warmScale(box); key(box, [["ink", "the way of the hurricane, and where it is now"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { m.redraw(); const c = DATA.nights[n.value]; say(out, `On the night of ${n.value + 1} September the satellite saw `, [`${num(100 * c.share, 0)} %`], " of the sea in seven looks, with ", [`${num(c.count / 1e6, 1)} million`], " good readings. The small white squares are the buoys."); };
  n.input.oninput = () => { n.put(); draw(); }; draw();
}

// ---- a summary that grows batch by batch, computed here on one line of pixels
const REACH = 250, NOISE = 0.25, near = (d) => (1 + (Math.sqrt(3) * d) / REACH) * Math.exp((-Math.sqrt(3) * d) / REACH);
const forward = (L, b) => { const u = new Float64Array(b.length); for (let i = 0; i < b.length; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * u[k]; u[i] = s / L[i][i]; } return u; };
const back = (L, b) => { const n = b.length, u = new Float64Array(n); for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * u[k]; u[i] = s / L[i][i]; } return u; };
const times = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function batches(box, alt) {
  const X = DATA.scan.east, T = DATA.scan.warm, N = X.length, level = T.reduce((a, b) => a + b, 0) / N, x0 = Math.min(...X), x1 = Math.max(...X), M = 16, Z = Array.from({ length: M }, (_, i) => x0 + ((x1 - x0) * i) / (M - 1));
  const L = cholesky(Z.map((p, i) => Z.map((q, j) => near(Math.abs(p - q)) + (i === j ? 1e-6 : 0)))), row = (x) => forward(L, Z.map((z) => near(Math.abs(z - x)))), U = X.map(row), GRID = range(0, 160, 1).map((k) => x0 + ((x1 - x0) * k) / 160), G = GRID.map(row);
  const sizes = [1, 3, 10, 30, 100]; let scaled = true, state, last = [], taken = 0, step = 0, random = 7;
  const dice = () => { random = (random * 1103515245 + 12345) % 2147483648; return random / 2147483648; };
  const empty = () => ({ b: new Float64Array(M), S: Array.from({ length: M }, () => new Float64Array(M)) });
  const sums = (pick) => { const s = empty(); for (const n of pick) { const u = U[n], y = T[n] - level; for (let i = 0; i < M; i++) { s.b[i] += u[i] * y; for (let j = 0; j < M; j++) s.S[i][j] += u[i] * u[j]; } } return s; };
  const map = (s) => { const w = 1 / NOISE ** 2, B = s.S.map((r, i) => Array.from(r, (v, j) => w * v + (i === j ? 1 : 0))), R = cholesky(B), a = back(R, forward(R, s.b.map((v) => w * v))); return G.map((u) => { const t = forward(R, u); return [level + times(u, a), Math.sqrt(Math.max(0, times(t, t) + 1 - times(u, u)))]; }); };
  const all = map(sums(range(0, N - 1, 1))); let now;
  const tools = make("div", box, "tools"), size = slider(tools, "Batch", 0, 4, 1, 2, (v) => `${sizes[v]} readings`);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 300, [x0, x1], [25.8, 31.2], { left: 30, yticks: [26, 27, 28, 29, 30, 31], x: "km east of 63° W, along 24° N", y: "°C" }), xs = GRID.map(f.X), cut = (v) => clamp(v, 25.8, 31.2); let s = f.s; X.forEach((x, n) => (s += `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(T[n]).toFixed(1)}" r="1.4" fill="var(--muted)" opacity="0.45"/>`)); s += fill(area(xs, now.map(([m, e]) => f.Y(cut(m + 2 * e))), now.map(([m, e]) => f.Y(cut(m - 2 * e)))), "f3", 0.25) + line(path(xs, now.map(([m]) => f.Y(m))), "f3", 2.8) + line(path(xs, all.map(([m]) => f.Y(m))), "ink", 1.8, 'stroke-dasharray="5 4"'); for (const n of last) s += dot(f.X(X[n]), f.Y(T[n]), "f1", 4); return [300, s]; });
  key(box, [["muted", "all readings of the line", "dot"], ["f1", "the last batch", "dot"], ["f3", "the summary so far"], ["ink", "all readings at once"]]); const buttons = spaced(box), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { now = map({ b: state.b.map((v) => v * (scaled ? 1 : taken / step / N || 0)), S: state.S.map((r) => r.map((v) => v * (scaled ? 1 : taken / step / N || 0))) }); p.redraw(); const off = Math.sqrt(now.reduce((s, [m], i) => s + (m - all[i][0]) ** 2, 0) / now.length); say(out, step ? `After ${count(step)} ${step === 1 ? "batch" : "batches"}, or ${count(taken)} readings of ${count(N)}, ` : "Before the first batch, ", "the green line is ", [`${num(off, 2)} °C`], ` away from the dashed one on average.` + (scaled ? "" : " Without N / B, it believes that there are only as many readings as in one batch.")); };
  const take = (k) => { for (let r = 0; r < k; r++) { const B = sizes[size.value]; last = Array.from({ length: B }, () => Math.floor(dice() * N)); const s = sums(last), rho = 1 / ++step; taken += B; for (let i = 0; i < M; i++) { state.b[i] += rho * ((N / B) * s.b[i] - state.b[i]); for (let j = 0; j < M; j++) state.S[i][j] += rho * ((N / B) * s.S[i][j] - state.S[i][j]); } } draw(); };
  const again = () => { state = empty(); last = []; taken = step = 0; random = 7; };
  button(buttons, "Take a batch", () => take(1)); button(buttons, "Take 20", () => take(20)); button(buttons, "Start again", () => { again(); draw(); });
  size.input.oninput = () => { size.put(); again(); take(3); }; again(); take(3);
  choose(box, [["yes", "Scaled by N / B"], ["no", "Not scaled"]], "yes", (k) => { scaled = k === "yes"; draw(); })();
}

// ---- one batch as a guess of the whole bound (computed on 4,000 readings)
function guesses(box, alt) {
  const E = DATA.guesses, tools = make("div", box, "tools"), b = slider(tools, "Batch", 0, E.rows.length - 1, 1, 2, (v) => `${count(E.rows[v].size)} readings`), all = E.rows.flatMap((r) => r.sample), low = Math.max(E.whole - 8000, Math.min(...all)), high = Math.min(E.whole + 5000, Math.max(...all) + 200);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [-0.6, E.rows.length - 0.4], [low, high], { left: 58, yticks: [], xticks: E.rows.map((r, i) => [i, count(r.size)]), x: "readings in a batch", y: "guess of the bound, nats" }); let s = `<rect x="${f.X(b.value - 0.45)}" width="${f.X(0.45) - f.X(-0.45)}" y="18" height="218" fill="var(--muted)" opacity="0.13"/>` + log(f, W, range(Math.ceil(low / 2000) * 2000, high, 2000).filter((v) => v < high - 400).map((v) => [v, count(v)])); s += f.s; E.rows.forEach((r, i) => r.sample.forEach((v, k) => { if (v > low && v < high) s += `<circle cx="${(f.X(i) + (((k * 37) % 60) / 60 - 0.5) * 0.7 * (f.X(1) - f.X(0))).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="2.6" fill="var(--f3)" opacity="0.6"/>`; })); return [270, s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(E.whole)}" y2="${f.Y(E.whole)}" stroke="var(--ink)" stroke-width="1.8" stroke-dasharray="5 4"/>`]; });
  key(box, [["f3", "one batch, scaled by N / B", "dot"], ["ink", "all readings"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const r = E.rows[b.value]; say(out, `With ${count(r.size)} readings per batch a guess is off by `, [`${count(r.sd)} nats`], ". The mean of 400 guesses is ", [count(r.mean)], `, and the bound with all readings is ${count(E.whole)}. Without N / B, the mean would be ${count(r.plain)}.`); };
  b.input.oninput = () => { b.put(); draw(); }; draw();
}

// ---- how fast the summary gets to the top (computed on 4,000 readings)
function ways(box, alt) {
  const W0 = DATA.ways, names = [["mean", "plain average", "f3"], ["running", "running average, ρ = 0.05", "f2"], ["adam_0.01", "Adam, step 0.01", "f1"], ["adam_0.003", "Adam, step 0.003", "f4"], ["adam_0.03", "Adam, step 0.03", "muted"]], lo = -0.5, hi = 4.2;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 280, [0, L10(1200) + 0.02], [lo, hi], { left: 50, yticks: [], xticks: [[0.02, "1"], [1, "10"], [2, "100"], [3, "1,000"]], x: "batches of 100 readings", y: "nats below the best summary" }); let s = log(f, W, range(0, 4, 1).map((k) => [k, count(10 ** k)])) + f.s; for (const [n, , c] of names) { const r = W0.rows[n]; s += line(path(r.map((v) => f.X(L10(v[0]))), r.map((v) => f.Y(clamp(L10(Math.max(v[1], 1e-9)), lo, hi)))), c, n === "mean" ? 3 : 2); } return [280, s]; });
  key(box, names.map(([, w, c]) => [c, w])); p.redraw();
}

// ---- which settings each score likes best (computed on 4,000 readings)
function settings(box, alt) {
  const F = DATA.fitted, words = [["noise", "Noise", "°C", 2, 3], ["reach", "Reach", "km", 0, 1], ["days", "Days", "days", 1, 2]]; let w = words[0]; const show = (v) => (v < 100 ? num(v, w[3]) : count(v)), [l, r] = halves(box, ["Nats below the exact score", "What it chooses"]), ticks = F.rows.map((q) => [L10(q.places), String(q.places)]);
  plot(make("div", l), alt, (W) => { const y = F.rows.map((q) => L10(q.gap)), f = frame(W, 260, [1.65, 2.95], [0, Math.ceil(Math.max(...y)) + 0.25], { left: 46, yticks: [], xticks: ticks, x: "inducing places M", y: "nats, at the best settings of each" }); return [260, log(f, W, range(0, Math.ceil(Math.max(...y)), 1).map((k) => [k, count(10 ** k)])) + f.s + line(path(F.rows.map((q) => f.X(L10(q.places))), y.map(f.Y)), "f3", 2.6) + F.rows.map((q, i) => dot(f.X(L10(q.places)), f.Y(y[i]), "f3", 4)).join("")]; });
  const p = plot(make("div", r), alt, (W) => { const v = F.rows.map((q) => q.settings[w[4]]), e = F.exact[w[4]], top = Math.max(...v, e) * 1.15, f = frame(W, 260, [1.65, 2.95], [0, top], { left: 46, yticks: [], xticks: ticks, x: "inducing places M", y: `${w[1].toLowerCase()}, ${w[2]}` }), step = [0.1, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000].find((k) => top / k <= 6); return [260, log(f, W, range(0, Math.floor(top / step) * step, step).map((k) => [k, step < 1 ? num(k, 1) : count(k)])) + f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(e)}" y2="${f.Y(e)}" stroke="var(--ink)" stroke-width="1.8" stroke-dasharray="5 4"/>` + line(path(F.rows.map((q) => f.X(L10(q.places))), v.map(f.Y)), "f3", 2.6) + F.rows.map((q, i) => dot(f.X(L10(q.places)), f.Y(v[i]), "f3", 4)).join("")]; });
  key(box, [["f3", "the bound with M places"], ["ink", "the exact GP"]]); const go = choose(box, words.map((q) => [q[0], q[1]]), "noise", (k) => { w = words.find((q) => q[0] === k); p.redraw(); const a = F.rows[0].settings[w[4]], z = F.rows[F.rows.length - 1].settings[w[4]]; say(out, "The exact GP says ", [`${show(F.exact[w[4]])} ${w[2]}`], `. With ${F.rows[0].places} places it is `, [`${show(a)} ${w[2]}`], ` and with ${F.rows[F.rows.length - 1].places} it is `, [`${show(z)} ${w[2]}`], "."); }), out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- how far pixels share their error (measured)
function shared(box, alt) {
  const S = DATA.shared, [l, r] = halves(box, ["The same night", "The same place, later"]), one = (parent, pts, x1, ticks, words, mark) => plot(make("div", parent), alt, (W) => { const f = frame(W, 250, [0, x1], [0, 1.05], { left: 34, yticks: [0, 0.5, 1], digits: 1, xticks: ticks, x: words, y: "correlation of what is left over" }); return [250, f.s + (mark ? `<line x1="${f.X(S.reach)}" x2="${f.X(S.reach)}" y1="18" y2="${f.Y(0)}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + text(f.X(S.reach) + 6, 32, `${num(S.reach, 0)} km`, "start", "ink") : "") + pts.map((q) => line(path(q.map((v) => f.X(v[0])), q.map((v) => f.Y(v[1]))), "f1", 2.6) + q.map((v) => dot(f.X(v[0]), f.Y(v[1]), "f1")).join("")).join("")]; });
  one(l, [S.far], 210, [[0, "0"], [50, "50"], [100, "100"], [150, "150"], [200, "200"]], "distance, km", true); one(r, [S.hours, S.nights], 9.3, [[0, "0"], [2, "2"], [4, "4"], [6, "6"], [8, "8"]], "nights", false);
}

// ---- the settings while we train (measured)
function training(box, alt) {
  const R = DATA.training, words = [["1", "Reach", "km", 0, [0, 1200, 300]], ["2", "Days", "days", 0, [0, 20, 5]], ["3", "Noise", "°C", 2, [0, 0.4, 0.1]], ["miss", "Error", "°C", 3, [0.2, 0.5, 0.1]]], runs = [["grouped_250", "250 places", "f4"], ["grouped_500", "500 places", "f2"], ["grouped", "1,000 places", "f3"], ["alone", "1,000 places, each pixel its own error", "f1"]]; let w = words[0];
  const value = (t) => (w[0] === "miss" ? t.miss : t.settings[+w[0]]);
  const p = plot(make("div", box), alt, (W) => { const [a, b, step] = w[4], f = frame(W, 280, [0, 600], [a, b + (b - a) * 0.06], { left: 46, yticks: [], xticks: range(0, 500, 100).map((v) => [v, String(v)]), x: "batches of 1,000 readings", y: w[0] === "miss" ? "typical error of 5,000 other readings, °C" : `${w[1].toLowerCase()}, ${w[2]}` }); let s = log(f, W, range(a, b, step).map((v) => [v, w[2] === "°C" ? num(v, 1) : count(v)])) + f.s; for (const [n, , c] of runs) s += line(path(R[n].trace.map((t) => f.X(t.step)), R[n].trace.map((t) => f.Y(clamp(value(t), a, b)))), c, 2.6); if (w[0] !== "miss") s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.exact[+w[0]])}" y2="${f.Y(DATA.exact[+w[0]])}" stroke="var(--ink)" stroke-width="1.8" stroke-dasharray="5 4"/>`; return [280, s]; });
  key(box, [...runs.map(([, n, c]) => [c, n]), ["ink", "exact GP on 5,000 readings"]]); choose(box, words.map((q) => [q[0], q[1]]), "1", (k) => { w = words.find((q) => q[0] === k); p.redraw(); })();
}

// ---- work (counted, not timed)
function cost(box, alt) {
  const Ms = [100, 300, 1000, 3000], tools = make("div", box, "tools"), m = slider(tools, "Places", 0, 3, 1, 2, (v) => count(Ms[v])), xs = range(3, 9, 0.05), rows = [["f1", (n) => n ** 3 / 3], ["f2", (n, M) => n * M * M * 2 + M ** 3], ["f3", (n, M) => 1000 * M * M * 2 + 3 * M ** 3]];
  const p = plot(make("div", box), alt, (W) => { const M = Ms[m.value], f = frame(W, 280, [3, 9], [7, 24], { left: 48, yticks: [], xticks: [[3.1, "1,000"], [5, "100,000"], [7, "10 million"], [8.7, "1 billion"]], x: "readings", y: "operations for one step of the settings" }); let s = log(f, W, [9, 12, 15, 18, 21].map((k) => [k, SUP(k)])) + `<line x1="${f.X(L10(DATA.N))}" x2="${f.X(L10(DATA.N))}" y1="18" y2="246" stroke="var(--muted)" stroke-dasharray="2 4"/>` + text(f.X(L10(DATA.N)) - 5, 30, "this page", "end") + f.s; for (const [c, h] of rows) { const q = xs.filter((x) => L10(h(10 ** x, M)) <= 24 && 10 ** x >= M); s += line(path(q.map(f.X), q.map((x) => f.Y(L10(h(10 ** x, M))))), c, 2.8); } return [280, s]; });
  key(box, [["f1", "the exact GP"], ["f2", "the bound with all readings"], ["f3", "the bound with 1,000 readings"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const M = Ms[m.value]; say(out, `With ${count(M)} places, all ${num(DATA.N / 1e6, 0)} million readings cost `, [`${count(rows[1][1](DATA.N, M) / rows[2][1](0, M))} times`], " as much as one batch."); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- the wake (the GP)
function result(box, alt) {
  const R = DATA.result, maps = Object.fromEntries(Object.entries(R.maps).map(([k, m]) => [k, { mean: m.mean.map((s) => unpack(s, Uint8Array)), bar: m.bar.map((s) => unpack(s, Uint8Array)) }])), tools = make("div", box, "tools"), n = nights(tools, 17); let kind = "grouped";
  const [l, r] = halves(box, ["The best guess", "The error bar"]), bar = (t) => mix(rgb("paper"), rgb("f2"), 0.06 + 0.9 * clamp(t, 0, 1)), dark = (v) => (v === 255 ? null : v);
  const a = sea(l, alt, (i) => { const v = dark(maps[kind].mean[n.value][i]); return v === null ? null : warm(toC(v)); }, () => n.value), b = sea(r, alt, (i) => { const v = dark(maps[kind].bar[n.value][i]); return v === null ? null : bar(v / 200 / 0.3); }, () => n.value);
  warmScale(l); scale(r, "0 °C", "0.3 °C", bar);
  const p = plot(make("div", box), alt, (W) => { const rows = R.rows[kind], f = frame(W, 210, [5.6, 24.6], [0, R.top * 1.08], { left: 34, yticks: range(0, R.top, 0.25), digits: 2, xticks: range(6, 24, 3).map((v) => [v, `${v + 1} Sep`]), x: " ", y: "more than 1 °C colder than on 7 September, million km²" }), q = rows.filter((v) => v.night >= 6), xs = q.map((v) => f.X(v.night)), pt = rows[n.value]; return [210, f.s + fill(area(xs, q.map((v) => f.Y(v.high)), q.map((v) => f.Y(v.low))), "f3", 0.28) + line(path(xs, q.map((v) => f.Y(v.middle))), "f3", 2.6) + (n.value >= 6 ? dot(f.X(n.value), f.Y(pt.middle), "f3", 5.5) : "")]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { a.redraw(); b.redraw(); p.redraw(); const v = R.rows[kind][n.value]; if (n.value < 6) say(out, `${n.value + 1} September, before the hurricane.`); else if (n.value === 6) say(out, "7 September, the night that we compare with."); else say(out, `On ${n.value + 1} September, `, [`${num(v.middle, 2)} million km²`], ` within 400 km of the track are more than 1 °C colder than on 7 September, with 95 % of the maps between ${num(v.low, 2)} and ${num(v.high, 2)}.`); };
  const go = choose(box, [["grouped", "Squares share their error"], ["alone", "Every pixel its own"]], "grouped", (k) => { kind = k; draw(); }); n.input.oninput = () => { n.put(); draw(); }; go();
}

// ---- against the buoys (real)
function buoys(box, alt) {
  const B = DATA.buoys; let which = 1; const p = plot(make("div", box), alt, (W) => { const b = B[which], all = b.rows.flatMap((r) => [r.water, r.guess - 2 * r.bar, r.guess + 2 * r.bar]), lo = Math.floor(Math.min(...all) * 2) / 2, hi = Math.ceil(Math.max(...all) * 2) / 2, f = frame(W, 270, [-0.4, 25], [lo, hi + 0.08], { left: 30, yticks: range(lo, hi, 0.5).filter((v) => v % 1 === 0), xticks: range(0, 24, 4).map((v) => [v, `${v + 1} Sep`]), x: " ", y: "sea temperature at night, °C" }), xs = b.rows.map((r) => f.X(r.night)); let s = ""; const w = f.X(1) - f.X(0); for (const r of b.rows) if (r.cloudy) s += `<rect x="${(f.X(r.night) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="18" height="218" fill="var(--muted)" opacity="0.16"/>`; s += f.s + fill(area(xs, b.rows.map((r) => f.Y(r.guess + 2 * r.bar)), b.rows.map((r) => f.Y(r.guess - 2 * r.bar))), "f3", 0.25) + line(path(xs, b.rows.map((r) => f.Y(r.guess))), "f3", 2.8); for (const r of b.rows) s += dot(f.X(r.night), f.Y(r.water), "ink", 4); return [270, s]; });
  key(box, [["ink", "the buoy, which the GP never sees", "dot"], ["f3", "the GP, with two error bars"], ["muted", "no clear pixel within 50 km", "band"]]); const go = choose(box, B.map((b, k) => [String(k), b.name]), "1", (k) => { which = +k; p.redraw(); const b = B[which], r = Math.sqrt(b.rows.reduce((s, v) => s + (v.guess - v.water) ** 2, 0) / b.rows.length); say(out, `Buoy ${b.name}, ${num(b.lat, 1)}° N, ${num(-b.lon, 1)}° W: the GP is off by `, [`${num(r, 2)} °C`], ` over ${b.rows.length} nights.`); }), out = make("div", box, "say"); go();
}

// ---- the holes that we cut
function hidden(box, alt) {
  const H = DATA.hidden, list = [["line", "muted"], ["exact", "f1"], ["alone", "f2"], ["grouped", "f3"]], tools = make("div", box, "tools"), h = slider(tools, "Hole", 1, H.holes.length, 1, 1, (v) => `${v} of ${H.holes.length}`), top = Math.ceil(Math.max(...list.flatMap(([k]) => H.by[k])) * 10) / 10;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [0.5, H.holes.length + 0.5], [0, top * 1.05], { left: 34, yticks: range(0, top, 0.1), digits: 1, xticks: H.holes.map((_, i) => [i + 1, String(i + 1)]), x: "hole", y: "typical error, °C" }); let s = `<rect x="${f.X(h.value - 0.5)}" width="${f.X(1) - f.X(0)}" y="18" height="218" fill="var(--muted)" opacity="0.15"/>` + f.s; for (const [k, c] of list) H.by[k].forEach((v, i) => (s += dot(f.X(i + 1), f.Y(v), c, k === "grouped" ? 5.5 : 4))); return [270, s]; });
  key(box, [["muted", "straight line in time", "dot"], ["f1", "exact GP, 5,000 readings", "dot"], ["f2", "batches, each pixel its own error", "dot"], ["f3", "batches, shared errors", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const i = h.value - 1, v = (k) => [`${num(H.by[k][i], 2)} °C`]; say(out, `Hole ${h.value}, ${H.holes[i].night + 1} to ${H.holes[i].night + 3} September: batches with shared errors are off by `, v("grouped"), ", the exact GP on 5,000 readings by ", v("exact"), ", and the straight line by ", v("line"), "."); };
  h.input.oninput = () => { h.put(); draw(); }; draw();
}
const FIGURES = { data, batches, guesses, ways, settings, shared, training, cost, result, buoys, hidden };
