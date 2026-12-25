// The figures of the page on a Markov chain. `DATA` is written by draw.py.
// ---- the chain itself: three diagonals, one sweep forward, one back
const SIZE = 0.3, BUOY = 0.05, NIGHT = 0.45, deg = (v, d = 2) => `${num(v, d)} °C`;
function chain(N, memory, size = SIZE) {   // Λ: the diagonal d and the one number e beside it
  const rho = Math.exp(-1 / memory), kick = size * size * (1 - rho * rho);
  return { d: Array.from({ length: N }, (_, t) => (t === 0 || t === N - 1 ? 1 : 1 + rho * rho) / kick), e: -rho / kick, rho, kick, logdet: -N * Math.log(size * size) - (N - 1) * Math.log(1 - rho * rho) };
}
function sweep(d, e, b) {   // pivots ℓ², then mean and variance backwards
  const N = d.length, pivot = [d[0]], c = [b[0]], mean = Array(N), variance = Array(N);
  for (let t = 1; t < N; t++) { pivot[t] = d[t] - (e * e) / pivot[t - 1]; c[t] = b[t] - (e * c[t - 1]) / pivot[t - 1]; }
  for (let t = N - 1; t >= 0; t--) { const g = -e / pivot[t], last = t === N - 1; mean[t] = c[t] / pivot[t] + (last ? 0 : g * mean[t + 1]); variance[t] = 1 / pivot[t] + (last ? 0 : g * g * variance[t + 1]); }
  return { pivot, mean, variance, logdet: pivot.reduce((s, v) => s + Math.log(v), 0) };
}
const MONTHS = ["Jan", "Apr", "Jul", "Oct"].flatMap((m, i) => [[[0, 91, 182, 274][i], i ? m : "2012"], [366 + [0, 90, 181, 273][i], i ? m : "2013"]]);
const GAP = [358, 529], SAT = new Map(DATA.sat);
const toggles = (box, entries, act) => { const g = spaced(box), on = {}; for (const [k, w, first] of entries) { on[k] = first; const b = button(g, w, () => { on[k] = !on[k]; b.setAttribute("aria-pressed", on[k]); act(on); }); b.setAttribute("aria-pressed", first); } return on; };
const pieces = (xs, ys) => { let s = "", pen = false; for (let i = 0; i < xs.length; i++) { if (ys[i] == null) { pen = false; continue; } s += (pen ? "L" : "M") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); pen = true; } return s; };

// ---- what we have (real readings)
function data(box, alt) {
  let less = false; const T = range(0, 730, 1);
  const shown = (v, t) => (v == null ? null : less ? v - DATA.season[t] : v);
  const p = plot(make("div", box), alt, (W) => {
    const f = frame(W, 270, [0, 730], less ? [-2.6, 1.2] : [23, 29], { yticks: less ? [-2, -1, 0, 1] : [24, 26, 28], xticks: W < 520 ? MONTHS.filter(([t]) => [0, 182, 366, 547].includes(t)) : MONTHS, x: "date", y: less ? "°C from the usual temperature of the day" : "temperature of the sea, °C" }), xs = T.map(f.X);
    return [270, `<rect x="${f.X(GAP[0])}" y="18" width="${f.X(GAP[1]) - f.X(GAP[0])}" height="${270 - 18 - 34}" fill="var(--muted)" opacity="0.13"/>` + f.s + text((f.X(GAP[0]) + f.X(GAP[1])) / 2, 32, "silent") + line(path(xs, T.map((t) => f.Y(shown(DATA.season[t], t)))), "muted", 1.4, 'stroke-dasharray="5 4"') + line(pieces(xs, T.map((t) => { const v = shown(DATA.buoy[t], t); return v == null ? null : f.Y(v); })), "f1", 2) + DATA.sat.map(([t, v]) => dot(f.X(t), f.Y(shown(v, t)), "f4", 3.4)).join("")];
  });
  key(box, [["f1", "buoy, 1 m deep, every day"], ["f4", "satellite, clear nights", "dot"], ["muted", "the usual temperature of the day"]]);
  const go = choose(box, [["raw", "The readings"], ["less", "Without the season"]], "raw", (k) => { less = k === "less"; p.redraw(); say(out, ...(less ? ["This is what the chain describes: the anomaly. The satellite reads ", ["0.55 °C"], " colder on the 52 shared days."] : [["559"], " daily means from the buoy, ", ["72"], " nights from the satellite, 20 of them while the buoy was silent."])); });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- the same chain, as a covariance and as a precision (exact)
function matrices(box, alt) {
  const N = 12, tools = make("div", box, "tools"), memory = slider(tools, "Memory", 1, 60, 1, 10, (v) => `${v} days`); let pick = [6, 3];
  const row = make("div", box, "row keep"), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const value = (which, i, j) => { const c = chain(N, memory.value); return which ? (i === j ? c.d[i] : Math.abs(i - j) === 1 ? c.e : 0) : SIZE * SIZE * c.rho ** Math.abs(i - j); };
  const draw = (which) => { const cell = make("div", row); make("b", cell, "", which ? "Precision, Λ" : "Covariance, K"); return plot(make("div", cell), alt, (W) => {
    const q = W / N, top = which ? value(1, 5, 5) : value(0, 0, 0); let s = "";
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const v = value(which, i, j); s += `<rect x="${(j * q).toFixed(1)}" y="${(i * q).toFixed(1)}" width="${(q - 1).toFixed(1)}" height="${(q - 1).toFixed(1)}" fill="var(--${v === 0 ? "panel" : v > 0 ? "f1" : "f4"})" opacity="${v === 0 ? 0.7 : (0.12 + 0.88 * Math.min(1, Math.abs(v) / top)).toFixed(2)}"/>`; }
    return [W, s + `<rect x="${pick[1] * q}" y="${pick[0] * q}" width="${q - 1}" height="${q - 1}" fill="none" stroke="var(--ink)" stroke-width="2.5"/>`];
  }); };
  const all = [draw(0), draw(1)];
  const tell = () => { all.forEach((p) => p.redraw()); const [i, j] = pick, v = value(1, i, j); say(out, `Days ${i + 1} and ${j + 1}. Covariance: `, [`${num(value(0, i, j), 4)} °C²`], ". Precision: ", [v ? `${num(v, 1)} per °C²` : "exactly zero"], i === j ? ". The diagonal: how firmly the neighbours hold this day." : v ? ". Neighbours: negative, because they pull each other to the same value." : ". They do vary together, but all of it passes through the days in between."); };
  all.forEach((p) => { p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), q = p.svg.clientWidth / N; pick = [clamp(Math.floor(y / q), 0, N - 1), clamp(Math.floor(x / q), 0, N - 1)]; tell(); }); });
  memory.input.oninput = () => { memory.put(); tell(); }; key(box, [["f1", "positive", "dot"], ["f4", "negative", "dot"], ["panel", "zero", "dot"]]); tell();
}

// ---- who has something to say about day 8 (exact)
function solveDense(A, b) { const n = b.length, M = A.map((r, i) => [...r, b[i]]); for (let k = 0; k < n; k++) { for (let i = k + 1; i < n; i++) { const g = M[i][k] / M[k][k]; for (let j = k; j <= n; j++) M[i][j] -= g * M[k][j]; } } const x = Array(n); for (let i = n - 1; i >= 0; i--) { x[i] = M[i][n]; for (let j = i + 1; j < n; j++) x[i] -= M[i][j] * x[j]; x[i] /= M[i][i]; } return x; }
function neighbours(box, alt) {
  const N = 15, C = 7; let known = new Set([C - 1, C + 1]); const tools = make("div", box, "tools"), memory = slider(tools, "Memory", 2, 60, 1, 30, (v) => `${v} days`);
  const g = spaced(box), set = (list) => { known = new Set(list); draw(); }, days = range(0, N - 1, 1).filter((t) => t !== C);
  button(g, "Yesterday and tomorrow", () => set([C - 1, C + 1])); button(g, "All other days", () => set(days)); button(g, "Only the past", () => set(days.filter((t) => t < C))); button(g, "Three silent days around it", () => set(days.filter((t) => Math.abs(t - C) > 3)));
  const weights = () => { const rho = Math.exp(-1 / memory.value), k = (i, j) => rho ** Math.abs(i - j), B = [...known].sort((a, b) => a - b), w = B.length ? solveDense(B.map((i) => B.map((j) => k(i, j))), B.map((i) => k(i, C))) : []; return { B, w, sd: SIZE * Math.sqrt(Math.max(0, 1 - w.reduce((s, v, i) => s + v * k(B[i], C), 0))) }; };
  const p = plot(make("div", box), alt, (W) => {
    const { B, w } = weights(), q = W / N, base = 150; let s = `<line x1="0" x2="${W}" y1="${base}" y2="${base}" stroke="var(--rule)"/>` + text(0, 11, "weight of each known day in the guess of day 8", "start");
    B.forEach((t, i) => { const h = Math.max(0, w[i]) * 125; if (h > 0.5) s += `<rect x="${t * q + q * 0.2}" y="${base - h}" width="${q * 0.6}" height="${h}" rx="2" fill="var(--f4)"/>`; if (W > 420 || w[i] > 0.01) s += text((t + 0.5) * q, base - h - 6, w[i] > 0.005 ? num(w[i], 2) : "0", "middle", "ink"); });
    for (let t = 0; t < N; t++) { const x = (t + 0.5) * q, on = known.has(t); s += `<circle cx="${x}" cy="${base + 24}" r="${Math.min(11, q * 0.38)}" fill="var(--${t === C ? "f1" : on ? "f4" : "paper"})" stroke="var(--${t === C ? "f1" : on ? "f4" : "muted"})" stroke-width="1.5"/>` + text(x, base + 52, t + 1); }
    return [base + 58, s];
  });
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const t = Math.floor(at(p.svg, e)[0] / (p.svg.clientWidth / N)); if (t === C || t < 0 || t >= N) return; known.has(t) ? known.delete(t) : known.add(t); draw(); });
  key(box, [["f1", "the day we ask about", "dot"], ["f4", "a day that we know", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const { B, w, sd } = weights(), n = w.filter((v) => v > 0.005).length; say(out, [`${B.length}`], ` days are known and `, [`${n}`], ` of them count. Error bar of day 8: `, [deg(sd, 3)], `, from ${deg(SIZE)} without any of them.`); };
  memory.input.oninput = () => { memory.put(); draw(); }; draw();
}

// ---- forty days, two instruments (exact, with the first guesses of the settings)
const FORTY = 40, B40 = range(0, 39, 1).filter((t) => t < 8 || t > 31), S40 = [4, 13, 18, 26, 35];
const forty = (buoy, night, noise = NIGHT) => { const c = chain(FORTY, 30); if (buoy) for (const t of B40) c.d[t] += 1 / BUOY ** 2; if (night) for (const t of S40) c.d[t] += 1 / noise ** 2; return { c, ...sweep(c.d, c.e, c.d.map(() => 0)) }; };
const bars40 = (W, H = 190) => frame(W, H, [1, 40], [0, 0.32], { yticks: [0, 0.1, 0.2, 0.3], digits: 1, xticks: [[1, "1"], [10, "10"], [20, "20"], [30, "30"], [39.4, "40"]], x: "day", y: "error bar (one standard deviation), °C" });
function add(box, alt) {
  const on = toggles(box, [["buoy", "+ buoy", true], ["night", "+ satellite", false]], () => draw()), tools = make("div", box, "tools"), noise = slider(tools, "Noise of the satellite", 0.05, 0.9, 0.05, 0.45, (v) => deg(v)), row = make("div", box, "row"), left = make("div", row), right = make("div", row);
  make("b", left, "", "What is added to Λ"); make("b", right, "", "What it does to the error bars");
  const m = plot(make("div", left), alt, (W) => { const S = Math.min(W, 340), q = S / FORTY; let s = `<rect x="0" y="0" width="${S}" height="${S}" fill="var(--panel)" opacity="0.55"/>`; const put = (i, j, col, o = 1, r = 0) => `<rect x="${(j * q - r).toFixed(1)}" y="${(i * q - r).toFixed(1)}" width="${(q + 2 * r - 0.4).toFixed(1)}" height="${(q + 2 * r - 0.4).toFixed(1)}" fill="var(--${col})" opacity="${o}"/>`;
    for (let t = 0; t < FORTY; t++) { s += put(t, t, "muted", 0.8); if (t) s += put(t, t - 1, "muted", 0.4) + put(t - 1, t, "muted", 0.4); } if (on.buoy) for (const t of B40) s += put(t, t, "f1"); if (on.night) for (const t of S40) s += put(t, t, "f4", 1, on.buoy && B40.includes(t) ? -q / 4 : 1.5); return [S, s]; });
  const p = plot(make("div", right), alt, (W) => { const f = bars40(W, 230), r = forty(on.buoy, on.night, noise.value), xs = range(1, 40, 1).map(f.X); return [230, f.s + line(path(xs, xs.map(() => f.Y(SIZE))), "muted", 1.4, 'stroke-dasharray="5 4"') + fill(area(xs, xs.map(() => f.Y(0)), r.variance.map((v) => f.Y(Math.sqrt(v)))), "f3") + line(path(xs, r.variance.map((v) => f.Y(Math.sqrt(v)))), "f3", 2.4) + (on.buoy ? B40.map((t) => dot(f.X(t + 1), f.Y(0), "f1", 3)).join("") : "") + (on.night ? S40.map((t) => dot(f.X(t + 1), f.Y(0) - (on.buoy && B40.includes(t) ? 8 : 0), "f4", 3.6)).join("") : "")]; });
  key(box, [["muted", "the chain", "dot"], ["f1", "a day with the buoy", "dot"], ["f4", "a night with the satellite", "dot"], ["f3", "error bar"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { m.redraw(); p.redraw(); const r = forty(on.buoy, on.night, noise.value); say(out, "Middle of the silent weeks, day 20: ", [deg(Math.sqrt(r.variance[19]), 2)], ". Each satellite night adds ", [num(1 / noise.value ** 2, 1)], " per °C² to one entry of the diagonal, each buoy day adds ", ["400"], "."); };
  noise.input.oninput = () => { noise.put(); draw(); }; draw();
}
function sweepFigure(box, alt) {
  const r = forty(true, true), N = FORTY, tools = make("div", box, "tools"), done = slider(tools, "Days done", 0, 2 * N, 1, 26, (v) => (v <= N ? `${v} forward` : `40 forward, ${v - N} back`)), quick = r.pivot.map((v) => Math.sqrt(1 / v)), full = r.variance.map(Math.sqrt); let timer = 0;
  button(tools, "Play", () => { clearInterval(timer); if (still()) { done.value = 2 * N; return draw(); } done.value = 0; draw(); timer = setInterval(() => { done.value = done.value + 1; draw(); if (done.value >= 2 * N) clearInterval(timer); }, 70); });
  const p = plot(make("div", box), alt, (W) => { const f = bars40(W, 230), k = Math.min(done.value, N), b = Math.max(0, done.value - N), xs = range(1, N, 1).map(f.X); let s = f.s; if (k > 1) s += line(path(xs.slice(0, k), quick.slice(0, k).map(f.Y)), "f1", 2.2); if (b > 0) s += dot(xs[N - b], f.Y(full[N - b]), "f3", 4.5) + (b > 1 ? line(path(xs.slice(N - b), full.slice(N - b).map(f.Y)), "f3", 2.6) : ""); else if (k) s += dot(xs[k - 1], f.Y(quick[k - 1]), "f1", 4.5); return [230, s + B40.map((t) => dot(xs[t], f.Y(0), "f1", 2.6)).join("") + S40.map((t) => dot(xs[t], f.Y(0) - (B40.includes(t) ? 8 : 0), "f4", 3.4)).join("")]; });
  key(box, [["f1", "forward: the error bar if somebody told us tomorrow"], ["f3", "back: the real error bar"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const k = done.value, t = k <= N ? Math.max(0, k - 1) : 2 * N - k; say(out, ...(k <= N ? [`Forward, day ${t + 1}: `, [deg(quick[t], 3)], " if tomorrow were known. This is only half of the answer."] : [`Back, day ${t + 1}: `, [deg(full[t], 3)], ` is the real error bar, after adding what we don't know about day ${Math.min(N, t + 2)}.`])); };
  done.input.oninput = () => { clearInterval(timer); done.put(); draw(); }; draw();
}

// ---- the two years, with the settings that fit best (from fit.py)
const YEARS = { b: "buoy", s: "satellite", bs: "both" };
function result(box, alt) {
  let k = "bs"; const T = range(250, 640, 1), of = (name, what) => [...unpack(DATA.years[name][what], Int16Array)].map((v) => v / 1000), saved = Object.fromEntries(Object.entries(YEARS).map(([key, name]) => [key, { mean: of(name, "mean"), sd: of(name, "sd") }])), night = new Map(DATA.sat.map(([t, v]) => [t, v - DATA.season[t] - DATA.offset]));
  const p = plot(make("div", box), alt, (W) => { const r = saved[k], f = frame(W, 260, [250, 640], [-1.6, 1.6], { yticks: [-1, 0, 1], xticks: MONTHS.filter(([t]) => t > 250 && t < 640), x: "date", y: "°C from the usual temperature of the day" }), xs = T.map(f.X); return [260, `<rect x="${f.X(GAP[0])}" y="18" width="${f.X(GAP[1]) - f.X(GAP[0])}" height="${260 - 52}" fill="var(--muted)" opacity="0.13"/>` + f.s + fill(area(xs, T.map((t) => f.Y(r.mean[t] - 2 * r.sd[t])), T.map((t) => f.Y(r.mean[t] + 2 * r.sd[t]))), "f3", 0.25) + line(path(xs, T.map((t) => f.Y(r.mean[t]))), "f3", 2.2) + (k === "s" ? line(pieces(xs, T.map((t) => (DATA.buoy[t] == null ? null : f.Y(DATA.buoy[t] - DATA.season[t])))), "f1", 1.4) : "") + (k === "b" ? "" : T.filter((t) => night.has(t)).map((t) => dot(f.X(t), f.Y(clamp(night.get(t), -1.6, 1.6)), "f4", 3.4)).join(""))]; });
  const go = choose(box, [["b", "Buoy"], ["s", "Satellite"], ["bs", "Both"]], "bs", (key) => { k = key; p.redraw(); const r = saved[k], gap = range(GAP[0], GAP[1], 1); say(out, "In the middle of the silence the error bar is ", [deg(r.sd[444])], ". Averaged over the silent days it is ", [deg(gap.reduce((s, t) => s + r.sd[t], 0) / gap.length)], k === "s" ? ". The orange line is the buoy, which this one has not seen." : "."); });
  key(box, [["f3", "the best guess"], ["f3", "two error bars", "band"], ["f4", "satellite, clear nights", "dot"], ["f1", "the buoy, where it was not used"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}
const under = (name, m) => { const M = DATA.memory.days, S = DATA.memory[name]; let i = 1; while (i < M.length - 1 && M[i] < m) i++; const w = Math.log(m / M[i - 1]) / Math.log(M[i] / M[i - 1]); return S[i - 1] + w * (S[i] - S[i - 1]); };
function score(box, alt) {
  const LOW = -12, TICKS = [5, 10, 20, 50, 100, 200, 380], tools = make("div", box, "tools"), days = (v) => Math.round(5 * 80 ** (v / 100)), memory = slider(tools, "Memory", 0, 100, 1, 67, (v) => `${days(v)} days`);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 230, [Math.log(5), Math.log(400)], [LOW, 0.5], { yticks: [-10, -5, 0], xticks: TICKS.map((v) => [Math.log(v), v === 380 ? "400" : `${v}`]), x: "memory, days", y: "score, nats below its best" }), m = days(memory.value), M = DATA.memory.days; let s = f.s; for (const [name, col] of [["page", "f1"], ["record", "f3"]]) { const ys = DATA.memory[name]; s += line(pieces(M.map((v) => f.X(Math.log(v))), ys.map((v) => (v < LOW ? null : f.Y(v)))), col, 2.6); if (under(name, m) > LOW) s += dot(f.X(Math.log(m)), f.Y(under(name, m)), col, 5); } return [230, s]; });
  key(box, [["f1", "the two years of this page"], ["f3", "all 26 years of the buoy"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const m = days(memory.value); say(out, "A memory of ", [`${m} days`], " is ", [`${num(-under("page", m), 1)} nats`], " below the best one for the two years, and ", [`${num(-under("record", m), 1)} nats`], " for all 26. The other settings are fitted again for each memory."); };
  memory.input.oninput = () => { memory.put(); draw(); }; draw();
}

// ---- good days of the buoy, hidden and predicted (from hide.py)
const METHODS = [["season", "only the season", "muted"], ["satellite, long record", "the chain, satellite alone", "f4"], ["buoy, long record", "the chain, buoy alone", "f1"], ["both, long record", "the chain, both", "f3"]];
function hidden(box, alt) {
  const D = DATA.hidden.days, E = DATA.hidden.error, tools = make("div", box, "tools"), pick = slider(tools, "Hidden days", 0, D.length - 1, 1, 5, (v) => `${D[v]}`);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 250, [Math.log(4.6), Math.log(195)], [0, 0.62], { yticks: [0, 0.2, 0.4, 0.6], digits: 1, xticks: D.map((v) => [Math.log(v), `${v}`]), x: "length of the silence, days", y: "typical error on the hidden days, °C" }), xs = D.map((v) => f.X(Math.log(v))), k = pick.value; return [250, `<line x1="${xs[k]}" x2="${xs[k]}" y1="18" y2="216" stroke="var(--rule)" stroke-width="2"/>` + f.s + METHODS.map(([m, , col]) => line(path(xs, E[m].map(f.Y)), col, 2.4) + dot(xs[k], f.Y(E[m][k]), col, 4.5)).join("") + line(path(xs, E.line.map(f.Y)), "ink", 1.6, 'stroke-dasharray="3 5"')]; });
  key(box, [...METHODS.map(([, w, col]) => [col, w]), ["ink", "a straight line across the gap (dashed)"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const k = pick.value, e = (m) => [deg(E[m][k])]; say(out, `With ${D[k]} hidden days: `, e("buoy, long record"), " with the buoy alone, ", e("satellite, long record"), " with the satellite alone, ", e("both, long record"), " with both and ", e("line"), " with a straight line."); };
  pick.input.oninput = () => { pick.put(); draw(); }; draw();
}
const FIGURES = { data, matrices, neighbours, add, sweep: sweepFigure, result, score, hidden };
