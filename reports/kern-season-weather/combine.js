// ---- kernels in °C², made from a season, a slow kernel and the weather. `a` and `b` are years since 2000
const S = DATA.settings, FORGET = DATA.forget / 365.2422, PEAK = 0.6;
const seasonOf = (a, b, size, ell) => size ** 2 * Math.exp(-2 * (Math.sin(Math.PI * (a - b)) / ell) ** 2);
const weatherOf = (a, b, size, forget = FORGET) => size ** 2 * Math.exp(-Math.abs(a - b) / forget);
const slowOf = (a, b, ell) => Math.exp(-0.5 * ((a - b) / ell) ** 2);
const swing = (t, c) => Math.exp(c * Math.cos(2 * Math.PI * (t - PEAK)));
const [s1, l1, w1] = S.sum.settings, [s2, l2, w2, m2] = S.product.settings, [s3, l3, w3, c3] = S.amplitude.settings;
const squared = (n) => ({ ratio: n * n }), DEGREES = (v) => `${num(v, 1)} °C`, same = (v) => v;
const HUSH = ["Noise", 0.05, 3, 0.05, (r) => `${num(Math.sqrt(r), 2)} °C`, (v) => v * v, Math.sqrt];
const WEATHER = ["Weather", 0, 4, 0.1, DEGREES, same, same], YEARS = ["Slow length", 0, 1.5, 0.02, (v) => `${num(v, 1)} years`, (v) => 10 ** v, Math.log10];

function add(box, alt) {
  const set = { w: 2, forget: 40, ...squared(0.3) }, seasonal = (a, b) => seasonOf(a, b, s1, l1), daily = (a, b, s) => weatherOf(a, b, s.w, s.forget / 365.2422);
  recipe(box, alt, { size: 1, keep: true, kernels: { both: { word: "Season + weather", k: (a, b, s) => seasonal(a, b) + daily(a, b, s), set }, season: { word: "Season", k: seasonal, set }, weather: { word: "Weather", k: daily, set } }, sliders: { w: WEATHER, forget: ["Weather forgets in", 5, 120, 1, (v) => `${v} days`, same, same], ratio: HUSH } });
}
function times(box, alt) {
  const set = { m: m2, ...squared(1) };
  recipe(box, alt, { size: 1, keep: true, kernels: { product: { word: "Season × slow", k: (a, b, s) => seasonOf(a, b, s2, l2) * slowOf(a, b, s.m), set }, season: { word: "Season", k: (a, b) => seasonOf(a, b, s2, l2), set }, slow: { word: "Slow", k: (a, b, s) => s2 ** 2 * slowOf(a, b, s.m), set } }, sliders: { m: YEARS, ratio: HUSH }, more: (f, s, t) => line(path(NEARBY.map(f.X), NEARBY.map((x) => f.Y(s2 ** 2 * slowOf(t, x, s.m)))), "muted", 1.4, 'stroke-dasharray="4 3"') });
}

// the buoy: a forecast from the last 20 days, and the error of 141 such forecasts
function lead(box, alt) {
  const E = DATA.lead, tools = make("div", box, "tools"), which = slider(tools, "Forecast", 1, E.shown.length, 1, 20, (v) => `${v} of ${E.shown.length}`), [a, b] = halves(box, ["One forecast", `The typical error of ${E.starts} forecasts`]);
  const LINES = [["season", "f2"], ["both", "f4"], ["same", "f1"]], one = plot(a, alt, (W) => {
    const e = E.shown[which.value - 1], last = e.past[e.past.length - 1], all = [...e.past, ...e.truth, ...e.season, ...e.both], lo = Math.floor(Math.min(...all) - 0.3), hi = Math.ceil(Math.max(...all) + 0.3), f = frame(W, 280, [-19, 30], [lo, hi], { yticks: range(lo, hi, hi - lo > 9 ? 3 : hi - lo > 5 ? 2 : 1), xticks: [-10, 0, 10, 20, 30].map((v) => [v, `${v}`.replace("-", "−")]), x: "days from the forecast", y: "°C, daily mean of the buoy" }), ahead = range(1, 30, 1);
    return [280, f.s + plumb(f.X(0), f.Y(lo), f.T, "muted") + line(path([0, ...ahead].map(f.X), [last, ...e.both].map(f.Y)), "f4", 2.4) + line(path(ahead.map(f.X), e.season.map(f.Y)), "f2", 2) + line(path([f.X(0), f.X(30)], [f.Y(last), f.Y(last)]), "f1", 1.5) + e.past.map((v, i) => dot(f.X(i - 19), f.Y(v), "ink", 3)).join("") + e.truth.map((v, i) => `<circle cx="${f.X(i + 1).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="2.8" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.3"/>`).join("")];
  });
  plot(b, "The error grows with the days ahead. Season alone is flat at 1.5 degrees, season plus weather starts at 0.4 and reaches it after three weeks, and staying as today goes on to 2.8", (W) => { const f = frame(W, 280, [0, 30], [0, 3], { yticks: [0, 1, 2, 3], xticks: [1, 10, 20, 30].map((v) => [v, `${v}`]), x: "days ahead", y: "°C" }); return [280, f.s + LINES.map(([k, c]) => line(path(range(1, 30, 1).map(f.X), E.rmse[k].map(f.Y)), c, 2.2)).join("")]; });
  key(box, [["f4", "season + weather"], ["f2", "season alone"], ["f1", "as today"], ["ink", "what the forecast sees", "dot"], ["muted", "what came", "dot"]]); const out = quiet(box);
  const go = () => { one.redraw(); const e = E.shown[which.value - 1], off = (v) => rootMean(v.slice(0, 7).map((q, i) => q - e.truth[i])), d = new Date(e.day * 864e5 + Date.UTC(1950, 0, 1)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }); say(out, `${d}. Error of the first week: season alone `, [`${num(off(e.season), 1)} °C`], ", with weather ", [`${num(off(e.both), 1)} °C`], ", as today ", [`${num(off(e.season.map(() => e.past[19])), 1)} °C`], "."); };
  which.input.oninput = () => { which.put(); go(); }; go();
}

function months(box, alt) {
  const M = DATA.months, NAMES = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], ticks = NAMES.map((w, i) => [(i + 0.5) / 12, w]), [a, b] = halves(box, ["Each cruise, without the season", "The spread of each month"]);
  plot(a, alt, (W) => { const f = frame(W, 250, [0, 1], [-5, 5], { yticks: [-4, -2, 0, 2, 4], xticks: ticks, x: " ", y: "°C" }); return [250, f.s + M.phase.map((p, i) => dot(f.X(p), f.Y(M.rest[i]), "ink", 3)).join("")]; });
  plot(b, "Bars of the spread: about 0.25 degrees from January to April, 2.1 in August", (W) => { const f = frame(W, 250, [0, 1], [0, 2.4], { yticks: [0, 1, 2], xticks: ticks, x: " ", y: "°C" }), w = (f.X(1) - f.X(0)) / 12, xs = range(0, 1, 0.01); return [250, f.s + M.spread.map((v, i) => `<rect x="${(f.X(i / 12) + 2).toFixed(1)}" width="${(w - 4).toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--rule)"/>`).join("") + line(path(xs.map(f.X), xs.map((t) => f.Y(w3 * swing(t, c3)))), "f4", 2.4)]; });
  key(box, [["ink", "all 97 cruises", "dot"], ["f4", "the amplitude that the 43 fitted cruises choose"]]);
}

// the fit with its 90 % band. With c = 0 the weather has the same size all year
function amplitude(box, alt) {
  const tools = make("div", box, "tools"), KIND = { flat: [s1, l1, w1, 0, S.sum.noise], swings: [s3, l3, w3, c3, S.amplitude.noise] }; let q = "flat";
  const xs = range(-2, 8, 0.02), level = 1.645, p = plot(box, alt, (W) => { const g = gauss(KIND[q]), f = frame(W, 300, [-2, 8], [9, 28], { yticks: [10, 15, 20, 25], xticks: yearly(-2, 8, W < 460 ? 2 : 1), x: " ", y: DEGREE }), v = xs.map(g); return [300, f.s + inside(f, W, 300, fill(area(xs.map(f.X), v.map(([m, s]) => f.Y(m - level * s)), v.map(([m, s]) => f.Y(m + level * s))), "f4", 0.22) + line(path(xs.map(f.X), v.map(([m]) => f.Y(m))), "f4", 2)) + cruiseDots(f)]; });
  function gauss([s, l, w, c, noise]) { const k = (a, b) => seasonOf(a, b, s, l) + swing(a, c) * swing(b, c) * weatherOf(a, b, w), n = noise ** 2, L = cholesky(plusRidge(table(X0, X0, k), n)), alpha = solveWith(L, Y0.map((v) => v - MIDDLE)); return (t) => { const row = X0.map((x) => k(t, x)), z = forward(L, row); return [MIDDLE + dotted(row, alpha), Math.sqrt(k(t, t) + n - dotted(z, z))]; }; }
  key(box, [["f4", "the fit, and where 90 % of new readings should be", "band"], ["ink", "fitted cruises", "dot"], ["muted", "later cruises, hidden", "dot"]]); const out = quiet(box);
  choose(tools, [["flat", "The same size all year"], ["swings", "An amplitude that follows the season"]], "flat", (k) => { q = k; p.redraw(); const g = gauss(KIND[q]), cold = (t) => { const m = (12 * (t + 2000)) % 12; return m < 4 || m >= 11; }, part = (keep) => { const rows = XL.map((x, i) => [x, YL[i]]).filter(([x]) => keep(x)); const all = rows.map(([x, y]) => { const [m, s] = g(x); return [Math.abs(y - m) < level * s, s]; }); return [all.filter(([h]) => h).length, rows.length, all.reduce((t, [, s]) => t + s, 0) / rows.length]; }, A = part(cold), B = part((t) => !cold(t)); say(out, "December to April: ± ", [`${num(level * A[2], 1)} °C`], `, holds ${A[0]} of ${A[1]} later cruises. The rest of the year: ± `, [`${num(level * B[2], 1)} °C`], `, holds ${B[0]} of ${B[1]}.`); })();
}

const FIGURES = { add, lead, times, months, amplitude };
