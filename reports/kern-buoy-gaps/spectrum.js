// ---- weight on frequencies. Time in days, frequency in cycles per day
const M = DATA.models, TAU = 2 * Math.PI, HOURS = 240, T = range(0, HOURS - 1, 1).map((h) => h / 24), rootMean = (v) => Math.sqrt(v.reduce((s, e) => s + e * e, 0) / v.length);
const bell = (d, ell) => Math.exp(-0.5 * (d / ell) ** 2), sharp = (d, ell) => Math.exp(-Math.abs(d) / ell), beat = (d, f = 1) => Math.cos(TAU * f * d), wave = (t, h) => Math.cos(TAU * (t - h / 24));
const KERNEL = {
  rbf: ([s, m]) => (a, b) => s * s * bell(a - b, m),
  matern: ([s, m]) => (a, b) => s * s * sharp(a - b, m),
  day: ([s, m, s1, m1]) => (a, b) => s * s * sharp(a - b, m) + s1 * s1 * sharp(a - b, m1) * beat(a - b),
  bumps: ([s0, m0, s1, m1, s2, m2, f]) => (a, b) => s0 * s0 * bell(a - b, m0) + s1 * s1 * bell(a - b, m1) * beat(a - b) + s2 * s2 * bell(a - b, m2) * beat(a - b, f),
  clock: ([s, m, u, v, m1, h]) => (a, b) => s * s * sharp(a - b, m) + sharp(a - b, m1) * (u * u * wave(a, h) * wave(b, h) + v * v * wave(a, h + 6) * wave(b, h + 6)),
};
const WORD = { rbf: "RBF", matern: "Matérn 1/2", day: "Matérn 1/2 + day", bumps: "Three bumps", clock: "Matérn 1/2 + day with an hour" };

// ---- put weight on frequencies, and look at the kernel and a draw
function place(box, alt) {
  const PARTS = { spike: ["One spike", (f) => [[1, f, 0, "g"]]], spikes: ["Three spikes", (f) => [[0.5, f, 0, "g"], [0.3, 1.4 * f, 0, "g"], [0.2, 2.2 * f, 0, "g"]]], zero: ["A bump at zero", (f, w) => [[1, 0, w, "g"]]], bump: ["A bump somewhere", (f, w) => [[1, f, w, "g"]]], heavy: ["A long tail", (f, w) => [[1, 0, w, "c"]]] };
  const tools = make("div", box, "tools"); let id = "spike", seed = 1; const F = slider(tools, "Centre", 0.2, 2, 0.05, 1, (v) => `${num(v, 2)} a day`), B = slider(tools, "Width", 0.02, 0.6, 0.01, 0.1, (v) => `${num(v, 2)} a day`), parts = () => PARTS[id][1](F.value, B.value);
  const k = (d) => parts().reduce((s, [q, f, w, kind]) => s + q * beat(d, f) * (kind === "g" ? bell(TAU * w * d, 1) : Math.exp(-TAU * w * Math.abs(d))), 0), [a, b] = halves(box, ["The weight on each frequency", "The kernel"]), fs = range(0, 3, 0.01), lags = range(0, 6, 0.02);
  const one = plot(a, alt, (W) => { const f = frame(W, 220, [0, 3], [0, 1.1], { yticks: [], xticks: [0, 1, 2, 3].map((v) => [v, `${v}`]), x: "cycles per day", y: "weight" }), all = parts(), d = (u, [q, c, w, kind]) => q * [c, -c].reduce((s, m) => s + (kind === "g" ? bell(u - m, w) : 1 / (1 + ((u - m) / w) ** 2)) / 2, 0); if (all[0][2] === 0) return [220, f.s + all.map(([q, c]) => plumb(f.X(c), f.Y(0), f.Y((q / all[0][0])), "f2", 'stroke-width="3"')).join("")]; const v = fs.map((u) => all.reduce((s, p) => s + d(u, p), 0)), top = Math.max(...v); return [220, f.s + fill(area(fs.map(f.X), fs.map(() => f.Y(0)), v.map((u) => f.Y(u / top))), "f2", 0.2) + line(path(fs.map(f.X), v.map((u) => f.Y(u / top))), "f2", 2.2)]; });
  const two = plot(b, "The kernel against the time between two readings", (W) => { const f = frame(W, 220, [0, 6], [-1.1, 1.1], { yticks: [-1, 0, 1], xticks: range(0, 6, 1).map((v) => [v, `${v}`]), x: "days between two readings", y: "similarity" }); return [220, f.s + line(path(lags.map(f.X), lags.map((d) => f.Y(k(d)))), "f4", 2.4)]; });
  const low = make("div", box); make("b", low, "", "A curve drawn from it"); let drawn; const three = plot(low, "A curve drawn from the kernel", (W) => { const f = frame(W, 170, [0, 10], [-3.2, 3.2], { yticks: [-2, 0, 2], xticks: range(0, 10, 2).map((v) => [v, `${v}`]), x: "days", y: " " }); return [170, f.s + line(path(T.map(f.X), drawn.map((v) => f.Y(clamp(v, -3.2, 3.2)))), "f3", 1.8)]; });
  // a draw: for each part many waves with frequencies from its weight. A spike needs only one
  const draw = () => { const e = normals(seed * 71), waves = parts().flatMap(([q, c, w, kind]) => { const n = w === 0 ? 1 : 300; return range(1, n, 1).map(() => [Math.sqrt(q / n), c + w * (kind === "g" ? e() : clamp(e() / e(), -400, 400)), e(), e()]); }); drawn = T.map((t) => waves.reduce((s, [q, f, u, v]) => s + q * (u * Math.cos(TAU * f * t) + v * Math.sin(TAU * f * t)), 0)); };
  const go = () => { F.input.closest("label").style.display = id === "zero" || id === "heavy" ? "none" : ""; B.input.closest("label").style.display = id.startsWith("spike") ? "none" : ""; draw(); one.redraw(); two.redraw(); three.redraw(); };
  choose(tools, Object.entries(PARTS).map(([n, [w]]) => [n, w]), id, (n) => { id = n; go(); })(); for (const s of [F, B]) s.input.oninput = () => { s.put(); go(); }; button(tools, "Draw again", () => { seed++; go(); });
}

// ---- the measured spectrum, with the parts of the kernel
function measured(box, alt) {
  const tools = make("div", box, "tools"); let season = "summer";
  const p = plot(box, alt, (W) => { const D = DATA[season], [x0, x1] = [Math.log10(0.05), Math.log10(12)], f = frame(W, 330, [x0, x1], [-4.6, 1], { left: 48, yticks: [], xticks: [[0.05, "20 days"], [0.2, "5 days"], [1, "1 day"], [2, "12 h"], [12, "2 h"]].map(([v, w]) => [Math.log10(v), w]), x: " ", y: "°C² for each cycle per day" }), X = (v) => f.X(Math.log10(v)), Y = (v) => f.Y(Math.log10(v)), G = DATA.expected, rows = [[1, "1"], [0.01, "0.01"], [0.0001, "0.0001"]].map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, Y(v) + 4, w, "end")).join("");
    return [330, f.s + rows + plumb(X(DATA.inertial), f.Y(-4.6), f.T, "f3") + line(path(D.f.map(X), D.p.map(Y)), "ink", 1.5) + (season === "summer" ? inside(f, W, 330, line(path(D.f.map(X), G.tail.map(Y)), "f4", 1.6, 'stroke-dasharray="5 4"') + line(path(D.f.map(X), G.day.map(Y)), "f1", 1.6, 'stroke-dasharray="5 4"') + line(path(D.f.map(X), G.all.map(Y)), "f2", 2.4)) : "")]; });
  key(box, [["ink", "measured by the buoy"], ["f4", "a long tail (Matérn 1/2)"], ["f1", "a peak at one day"], ["f2", "their sum, with noise"], ["f3", "17.4 h, where currents turn"]]); choose(tools, [["summer", "June to September"], ["winter", "January to March"]], season, (q) => { season = q; p.redraw(); })();
}

// ---- 36 hidden hours
const outside = (i) => i < DATA.gap[0] || i >= DATA.gap[1], seenIn = (y) => T.flatMap((_, i) => (outside(i) && y[i] !== null ? [i] : [])), SHOWN = range(84, 156, 1);
function gap(box, alt) {
  const W_ = DATA.windows, tools = make("div", box, "tools"), which = slider(tools, "Window", 1, W_.length, 1, DATA.first, (v) => new Date(W_[v - 1].hour * 36e5 + Date.UTC(1950, 0, 1)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" })), solved = {}, y_ = (seen) => T.flatMap((_, i) => (outside(i) && !seen.includes(i) ? [i] : [])).join(); let id = "day", now;
  const solver = (q, seen) => (solved[q + y_(seen)] ??= (() => { const k = KERNEL[q](M[q].settings), X = seen.map((i) => T[i]), n = M[q].noise ** 2, L = cholesky(plusRidge(table(X, X, k), n)); return { L, rows: SHOWN.map((i) => { const r = X.map((x) => k(T[i], x)), z = forward(L, r); return [r, Math.sqrt(Math.max(1e-9, k(T[i], T[i]) + n - dotted(z, z)))]; }) }; })());
  const fit = (q) => { const v = W_[which.value - 1].y, seen = seenIn(v), { L, rows } = solver(q, seen), y = seen.map((i) => v[i]), mean = y.reduce((a, b) => a + b, 0) / y.length, alpha = solveWith(L, y.map((u) => u - mean)); return rows.map(([r, s]) => [mean + dotted(r, alpha), s]); };
  const p = plot(box, alt, (W) => { const y = W_[which.value - 1].y, there = y.filter((v) => v !== null), lo = Math.floor(Math.min(...there) - 0.5), hi = Math.ceil(Math.max(...there) + 0.5), f = frame(W, 290, [0, 10], [lo, hi], { yticks: range(lo, hi, hi - lo > 6 ? 2 : 1), xticks: range(0, 10, 1).map((d) => [d, `${d}`]), x: "days, each starts at midnight", y: "sea surface, °C" }), xs = SHOWN.map((i) => f.X(T[i])); return [290, f.s + inside(f, W, 290, fill(area(xs, now.map(([m, s]) => f.Y(m - 1.645 * s)), now.map(([m, s]) => f.Y(m + 1.645 * s))), "f4", 0.2) + line(path(xs, now.map(([m]) => f.Y(m))), "f4", 2.2)) + y.map((v, i) => (v === null ? "" : outside(i) ? dot(f.X(T[i]), f.Y(v), "ink", 1.7) : `<circle cx="${f.X(T[i]).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="2.3" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.2"/>`)).join("")]; });
  key(box, [["ink", "what we see", "dot"], ["muted", "36 hidden hours", "dot"], ["f4", "the fit, and its 90 % band", "band"]]); const out = quiet(box);
  const go = () => { now = fit(id); p.redraw(); const y = W_[which.value - 1].y, e = SHOWN.flatMap((i, q) => (!outside(i) && y[i] !== null ? [now[q][0] - y[i]] : [])); say(out, `${WORD[id]}: error in this gap `, [`${num(rootMean(e), 2)} °C`], `, in all ${W_.length} gaps `, [`${num(M[id].error, 2)} °C`], "."); };
  which.input.oninput = () => { which.put(); go(); }; choose(tools, Object.entries(WORD), id, (q) => { id = q; go(); })();
}

// ---- a kernel from random waves
function random(box, alt) {
  const ELL = 4, tools = make("div", box, "tools"), R = slider(tools, "Waves", 0.7, 3.5, 0.1, 2, (v) => count(10 ** v)), lags = T, [a, b] = halves(box, ["The kernel", "Its largest error"]); let seed = 1, k, worst;
  const one = plot(a, alt, (W) => { const f = frame(W, 240, [0, 10], [-0.6, 1.1], { yticks: [-0.5, 0, 0.5, 1], digits: 1, xticks: range(0, 10, 2).map((v) => [v, `${v}`]), x: "days between two readings", y: "similarity" }); return [240, f.s + line(path(lags.map(f.X), lags.map((d) => f.Y(sharp(d, ELL)))), "muted", 1.6, 'stroke-dasharray="4 3"') + line(path(lags.map(f.X), k.map((v) => f.Y(clamp(v, -0.6, 1.1)))), "f2", 2.2)]; });
  const E = Object.entries(DATA.random).map(([n, e]) => [Math.log10(+n), Math.log10(e)]), two = plot(b, "The largest error gets ten times smaller with a hundred times more waves", (W) => { const f = frame(W, 240, [0.6, 4.1], [-2.2, 0.1], { left: 44, yticks: [], xticks: [[1, "10"], [2, "100"], [3, "1,000"], [4, "10,000"]], x: "random waves", y: " " }); return [240, f.s + [[0, "1"], [-1, "0.1"], [-2, "0.01"]].map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("") + line(path(E.map(([x]) => f.X(x)), E.map(([, y]) => f.Y(y))), "muted", 1.6) + E.map(([x, y]) => dot(f.X(x), f.Y(y), "muted", 3.5)).join("") + dot(f.X(R.value), f.Y(Math.log10(worst)), "f2", 5)]; });
  key(box, [["muted", "the Matérn 1/2 that we want; the mean of 200 tries"], ["f2", "from random waves, this try"]]);
  const go = () => { const e = normals(seed * 13), n = Math.round(10 ** R.value), fs = range(1, n, 1).map(() => e() / e() / (TAU * ELL)); k = lags.map((d) => fs.reduce((s, f) => s + Math.cos(TAU * f * d), 0) / n); worst = Math.max(...k.map((v, i) => Math.abs(v - sharp(lags[i], ELL)))); one.redraw(); two.redraw(); };
  R.input.oninput = () => { R.put(); go(); }; button(tools, "Other waves", () => { seed++; go(); }); go();
}

// ---- a daily cycle that knows the hour
function clock(box, alt) {
  const D = DATA.day, hours = range(0, 23, 1), ticks = [0, 6, 12, 18].map((h) => [h, `${h}:00`]), tools = make("div", box, "tools"), [a, b] = halves(box, [`The mean of ${D.days} summer days`, "Eight daily cycles drawn from the kernel"]); let id = "clock", seed = 1;
  plot(a, alt, (W) => { const f = frame(W, 240, [0, 23], [-0.9, 0.9], { yticks: [-0.5, 0, 0.5], digits: 1, xticks: ticks, x: "hour, UTC", y: "°C from the mean of the day" }); return [240, f.s + fill(area(hours.map(f.X), D.low.map(f.Y), D.high.map(f.Y)), "ink", 0.12) + line(path(hours.map(f.X), D.mean.map(f.Y)), "ink", 2.2)]; });
  const two = plot(b, "Eight daily cycles", (W) => { const e = normals(seed * 5), [, , u, v, , h] = M.clock.settings, s1 = M.day.settings[2], [p, q] = id === "clock" ? [u, v] : [s1, s1], f = frame(W, 240, [0, 23], [-0.9, 0.9], { yticks: [-0.5, 0, 0.5], digits: 1, xticks: ticks, x: "hour, UTC", y: "°C" }); return [240, f.s + inside(f, W, 240, range(1, 8, 1).map(() => { const [c, d] = [p * e(), q * e()]; return line(path(hours.map(f.X), hours.map((t) => f.Y(c * wave(t / 24, h) + d * wave(t / 24, h + 6)))), "f4", 1.5); }).join(""))]; });
  key(box, [["ink", "measured, and where 80 % of the days are", "band"], ["f4", "drawn"]]); choose(tools, [["day", "Weight on one frequency"], ["clock", "Weight on a pair"]], id, (q) => { id = q; two.redraw(); })(); button(tools, "Draw again", () => { seed++; two.redraw(); });
}

const FIGURES = { place, measured, gap, random, clock };
