// ---- winters read from a mercury thermometer: orange the days dropped, purple the limit written down, blue the limit in the model, green no reason given
const LIMIT = DATA.limit, YEARS = Object.keys(DATA.truth), deg = (v, d = 1) => `${num(v, d)} °C`, MONTHS = [[15, "Nov"], [45, "Dec"], [76, "Jan"], [106, "Feb"], [135, "Mar"]], phi = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
const WAY = { skip: ["Leave them out", "f1"], limit: ["Write down the limit", "f2"], censored: ["Colder than the limit", "f4"], unsaid: ["No reason given", "f3"] };
const cold = (W, H, more = {}) => frame(W, H, [-1, 150], [-62, 0], { left: 32, yticks: [-60, -50, -40, -30, -20, -10, 0], xticks: MONTHS, x: " ", y: "daily mean temperature, °C", ...more });
const level = (F, W, c = "ink") => `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(LIMIT)}" y2="${F.Y(LIMIT)}" stroke="var(--${c})" stroke-width="1.6" stroke-dasharray="2 3"/>`;
const named = (y) => `${y}/${String(+y + 1).slice(2)}`;

// ---- what the observer writes (real temperatures, our thermometer)
function data(box, alt) {
  let y = YEARS[0], out = null; const p = plot(make("div", box), alt, (W) => { const F = cold(W, 330), D = DATA.truth[y]; let s = F.s + level(F, W) + text(W - F.R - 4, F.Y(LIMIT) - 6, "mercury freezes", "end"); D.t.forEach((t, d) => { if (t == null) return; const X = F.X(d); s += D.forgotten[d] ? `<line x1="${X}" x2="${X}" y1="${F.Y(-1)}" y2="${F.Y(-3.5)}" stroke="var(--muted)" stroke-width="2"/>` + dot(X, F.Y(t), "muted", 2) : D.cold[d] ? `<circle cx="${X}" cy="${F.Y(t)}" r="3" fill="none" stroke="var(--f1)" stroke-width="1.6"/>` : dot(X, F.Y(t), "ink", 2.8); }); return [330, s]; });
  key(box, [["ink", "in the journal", "dot"], ["f1", "frozen: we hide it", "dot"], ["muted", "forgotten (also a mark at the top)", "dot"]]);
  const go = choose(box, YEARS.map((v) => [v, named(v)]), y, (v) => { y = v; p.redraw(); if (!out) return; const D = DATA.truth[y], c = D.cold.filter(Boolean).length, f = D.forgotten.filter((v, i) => v && !D.cold[i]).length; say(out, `In the winter ${named(y)} the mercury was frozen on `, [`${c} of 150 days`], `, and ${f} other days were forgotten.`); }); out = quiet(box); go();
}

// ---- one hidden day (live)
function day(box, alt) {
  let why = "frozen", out = null; const tools = make("div", box, "tools"), mid = slider(tools, "The neighbours expect", -55, -25, 1, -38, (v) => `${v} °C`), lost = slider(tools, "Share of forgotten days", 1, 60, 1, 10, (v) => `${v} %`), ts = range(-60, -15, 0.1), sd = 4;
  const law = () => { const m = mid.value, a = ts.map((t) => phi((t - m) / sd)), w = ts.map((t) => why === "random" ? 1 : t < LIMIT ? 1 : why === "frozen" ? 0 : lost.value / 100), b = a.map((v, i) => v * w[i]), A = a.reduce((x, y) => x + y, 0), B = b.reduce((x, y) => x + y, 0); return { a: a.map((v) => v / A), b: b.map((v) => v / B), mean: b.reduce((s, v, i) => s + v * ts[i], 0) / B, cold: b.reduce((s, v, i) => s + (ts[i] < LIMIT ? v : 0), 0) / B, w }; };
  const p = plot(make("div", box), alt, (W) => { const q = law(), top = 1.1 * Math.max(...q.b, ...q.a), F = frame(W, 270, [-60, -15], [0, top], { left: 8, yticks: [], xticks: [-60, -50, -40, -30, -20].map((v) => [v, num(v, 0)]), x: "temperature of the hidden day, °C", y: " " }), X = ts.map(F.X), L = F.X(LIMIT); return [270, F.s + fill(area(X, X.map(() => F.Y(0)), q.b.map(F.Y)), "f4", 0.3) + line(path(X, q.b.map(F.Y)), "f4", 2.4) + line(path(X, q.a.map(F.Y)), "ink", 1.8, 'stroke-dasharray="5 4"') + line(path(X, q.w.map((w) => F.Y(w * top * 0.94))), "f1", 1.8) + `<line x1="${L}" x2="${L}" y1="${F.Y(top)}" y2="${F.Y(0)}" stroke="var(--ink)" stroke-dasharray="2 3"/>`]; });
  key(box, [["ink", "dashed: what the neighbours expect"], ["f1", "chance of a gap at this temperature"], ["f4", "both together", "band"]]);
  const go = choose(box, [["frozen", "It says: frozen"], ["unsaid", "It says nothing"], ["random", "The page is lost"]], why, (v) => { why = v; lost.input.disabled = why !== "unsaid"; show(); }); out = quiet(box);
  function show() { mid.put(); lost.put(); p.redraw(); if (!out) return; const q = law(); say(out, "We expect ", [deg(q.mean)], ", and the chance that it was colder than the limit is ", [`${num(100 * q.cold, 0)} %`], "."); }
  mid.input.oninput = lost.input.oninput = show; go(); show();
}

// ---- the four ways on a winter (computed)
function ways(box, alt) {
  let w = "skip", y = YEARS[0], out = null; const p = plot(make("div", box), alt, (W) => { const F = cold(W, 340), T = DATA.truth[y].t, q = DATA.shown[w][y], c = WAY[w][1]; let s = F.s + level(F, W); q.blank.forEach((b, d) => { if (b) s += `<line x1="${F.X(d)}" x2="${F.X(d)}" y1="${F.Y(q.low[d])}" y2="${F.Y(q.high[d])}" stroke="var(--${c})" stroke-width="3" opacity="0.4"/>`; }); s += line(path(T.map((_, d) => d).filter((d) => T[d] != null).map(F.X), T.filter((t) => t != null).map(F.Y)), "ink", 1.3); q.blank.forEach((b, d) => { if (b) s += dot(F.X(d), F.Y(q.filled[d]), c, 2.8); }); return [340, s]; });
  key(box, [["ink", "the truth"], ["muted", "a filled gap, with its 90 % range", "dot"]]);
  const talk = () => { p.redraw(); if (!out) return; const T = DATA.truth[y], q = DATA.shown[w][y], k = T.cold.map((c, i) => c && !T.forgotten[i] ? i : -1).filter((i) => i >= 0), mean = (f) => k.reduce((s, i) => s + f(i), 0) / k.length; say(out, "Mean of the frozen days: ", [deg(mean((i) => q.filled[i]))], `, in truth ${deg(mean((i) => T.t[i]))}.`); };
  const a = choose(box, Object.entries(WAY).map(([k, v]) => [k, v[0]]), w, (v) => { w = v; talk(); }), b = choose(box, YEARS.map((v) => [v, named(v)]), y, (v) => { y = v; talk(); }); out = quiet(box); a(); b();
}

// ---- mean of each winter and its trend (computed)
function trend(box, alt) {
  let w = "skip", out = null; const Y0 = DATA.year[0], n = DATA.year.length, fit = (v) => { const mx = (n - 1) / 2, my = v.reduce((a, b) => a + b, 0) / n; let a = 0, b = 0; v.forEach((u, i) => { a += (i - mx) * (u - my); b += (i - mx) ** 2; }); return [my - (a / b) * mx, a / b]; };
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 300, [Y0 - 1, Y0 + n], [-40, -22], { left: 32, yticks: [-40, -35, -30, -25], xticks: [1980, 1990, 2000, 2010, 2020].map((v) => [v, `${v}`]), x: "winter that starts in", y: "mean of 150 days, °C" }); let s = F.s; for (const [v, c] of [[DATA.means.truth, "ink"], [DATA.means[w], WAY[w][1]]]) { const [a, b] = fit(v); s += v.map((u, i) => dot(F.X(Y0 + i), F.Y(u), c, 2.8)).join("") + line(path([F.X(Y0), F.X(Y0 + n - 1)], [F.Y(a), F.Y(a + b * (n - 1))]), c, 2.2, c === "ink" ? 'stroke-dasharray="5 4"' : ""); } return [300, s]; });
  key(box, [["ink", "dashed: the truth"], ["muted", "from the journal"]]);
  const go = choose(box, Object.entries(WAY).map(([k, v]) => [k, v[0]]), w, (v) => { w = v; p.redraw(); if (out) say(out, "The winters get warmer by ", [`${num(10 * fit(DATA.means[w])[1], 2)} °C`], ` in ten years. In truth it is ${num(10 * fit(DATA.means.truth)[1], 2)} °C.`); }); out = quiet(box); go();
}

// ---- the matrix of each form, with and without gaps (live, for 16 days)
function forms(box, alt) {
  const n = 16, noise = 0.15, r = (d) => (1 + d * 0.9) * Math.exp(-d * 0.9), grid = (f) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => f(i, j))), GAPS = { none: [], one: [5], many: [3, 8, 9, 13] }; let g = "none", out = null;
  const wave = grid((d, k) => k === 0 ? Math.sqrt(1 / n) : k === n / 2 ? Math.sqrt(1 / n) * (-1) ** d : Math.sqrt(2 / n) * (k < n / 2 ? Math.cos : Math.sin)((2 * Math.PI * Math.min(k, n - k) * d) / n));
  const seen = () => Array.from({ length: n }, (_, i) => (GAPS[g].includes(i) ? 0 : 1)), MATS = {
    moment: (s) => grid((i, j) => (s[i] && s[j] ? r(Math.abs(i - j)) + (i === j ? noise : 0) : null)),
    precision: (s) => grid((i, j) => (i === j ? 0.55 + 0.45 * s[i] : Math.abs(i - j) === 1 ? -0.4 : 0)),
    spectral: (s) => grid((a, b) => { let v = a === b ? 0.35 : 0; for (let d = 0; d < n; d++) v += wave[d][a] * wave[d][b] * s[d] * 0.65; return v; }) };
  const four = halves(box, ["Moment: the covariance", "Precision: links between days"]), four2 = halves(box, ["Spectral: links between waves", "State space: day by day"]);
  const draw = (c, name) => plot(c, alt, (W) => { const H = 200, z = Math.min(11, (Math.min(W, 300) - 10) / n), M = MATS[name](seen()); let s = ""; M.forEach((row, i) => row.forEach((v, j) => { const o = v == null ? 0 : Math.min(1, Math.abs(v)); s += v == null ? `<rect x="${4 + j * z}" y="${6 + i * z}" width="${z - 1}" height="${z - 1}" fill="none" stroke="var(--f1)" stroke-width="0.6" opacity="0.7"/>` : `<rect x="${4 + j * z}" y="${6 + i * z}" width="${z - 1}" height="${z - 1}" fill="var(--f4)" opacity="${o < 1e-9 ? 0.05 : 0.12 + 0.88 * o}"/>`; })); return [H, s]; });
  const P = [draw(four[0], "moment"), draw(four[1], "precision"), draw(four2[0], "spectral"), plot(four2[1], alt, (W) => { const s = seen(), z = (W - 20) / n; let o = ""; s.forEach((v, i) => { const X = 10 + (i + 0.5) * z; if (i) o += `<line x1="${X - z + 6}" x2="${X - 6}" y1="60" y2="60" stroke="var(--ink)" stroke-width="1.6"/>`; o += `<circle cx="${X}" cy="60" r="5.5" fill="var(--f4)"/>` + (v ? `<line x1="${X}" x2="${X}" y1="118" y2="68" stroke="var(--ink)" stroke-width="1.4"/>` + dot(X, 124, "ink", 4) : `<circle cx="${X}" cy="124" r="4" fill="none" stroke="var(--f1)" stroke-width="1.6"/>`); }); return [200, o + text(10, 30, "states, one a day", "start") + text(10, 152, "readings that update them", "start")]; })];
  key(box, [["f4", "a number that isn't zero", "band"], ["f1", "gone with the gap", "dot"]]);
  const go = choose(box, [["none", "No gap"], ["one", "One gap"], ["many", "Four gaps"]], g, (v) => { g = v; P.forEach((p) => p.redraw()); if (!out) return; const k = MATS.spectral(seen()).flat().filter((v) => Math.abs(v) > 1e-9).length; say(out, "Numbers that aren't zero between the waves: ", [`${k} of ${n * n}`], g === "none" ? ": each wave can be solved alone." : ": every wave now talks to the others."); }); out = quiet(box); go();
}

const FIGURES = { data, day, forms, ways, trend };
