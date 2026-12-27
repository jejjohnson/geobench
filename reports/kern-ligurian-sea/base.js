// ---- the base kernels, each with size one. `a` and `b` are years since 2000
const root = (nu, a, b, ell) => (Math.sqrt(2 * nu) * Math.abs(a - b)) / ell;
const BASE = {
  rbf: { word: "RBF", k: (a, b, s) => Math.exp(-0.5 * ((a - b) / s.ell) ** 2) },
  matern52: { word: "Matérn 5/2", k: (a, b, s) => { const u = root(2.5, a, b, s.ell); return (1 + u + (u * u) / 3) * Math.exp(-u); } },
  matern32: { word: "Matérn 3/2", k: (a, b, s) => { const u = root(1.5, a, b, s.ell); return (1 + u) * Math.exp(-u); } },
  matern12: { word: "Matérn 1/2", k: (a, b, s) => Math.exp(-root(0.5, a, b, s.ell)) },
  rq: { word: "Rational quadratic", k: (a, b, s) => (1 + ((a - b) / s.ell) ** 2 / (2 * s.alpha)) ** -s.alpha },
  periodic: { word: "Periodic", k: (a, b, s) => Math.exp(-2 * (Math.sin(Math.PI * (a - b)) / s.ell) ** 2) },
  linear: { word: "Linear", k: (a, b, s) => 1 + (a * b) / s.ell ** 2 },
  cubic: { word: "Polynomial, degree 3", k: (a, b, s) => (1 + (a * b) / s.ell ** 2) ** 3 },
};
const BEST = Object.fromEntries(Object.entries(DATA.best).map(([id, b]) => [id, { ell: b.ell, ratio: b.ratio, ...(b.alpha ? { alpha: b.alpha } : {}) }]));
const some = (ids, set) => Object.fromEntries(ids.map((id) => [id, { ...BASE[id], set: { ...BEST[id], ...set } }]));
const START = { ell: DATA.set.ell, ratio: DATA.set.ratio };

function station(box, alt) {
  const [a, b] = halves(box, ["Where the station is", "Its temperature near the surface"]); let near = null;
  plot(a, alt, (W) => {
    const wide = Math.min(W, 420), k = wide / 6, H = (3.4 * k) / Math.cos((43 * Math.PI) / 180), x = (v) => (v - 5) * k, y = (v) => ((44.8 - v) / 3.4) * H;
    let s = `<rect width="${wide}" height="${H.toFixed(1)}" fill="var(--panel)"/>`;
    for (const p of DATA.land) { let d = "M"; for (let i = 0; i < p.length; i += 2) d += `${i ? "L" : ""}${x(p[i]).toFixed(1)},${y(p[i + 1]).toFixed(1)}`; s += `<path d="${d}Z" fill="var(--rule)"/>`; }
    return [H, s + text(x(7.2), y(43.95), "Nice") + text(x(9.1), y(42.15), "Corsica") + text(x(9.0), y(44.55), "Genoa") + dot(x(7.87), y(43.42), "f1", 6) + text(x(7.87), y(43.42) + 20, "the station")];
  });
  const p = plot(b, alt, (W) => { const f = (p.f = frame(W, 260, [-2, 17], [9, 31], { yticks: [10, 15, 20, 25, 30], xticks: yearly(-2, 17, W < 420 ? 6 : 4), x: " ", y: "°C" })), v = unpack(DATA.daily.value, Int16Array), first = DATA.daily.first; let d = "", on = false; v.forEach((q, i) => { if (q < 0) return void (on = false); d += `${on ? "L" : "M"}${f.X(first + i / 365.2422).toFixed(1)},${f.Y(q / 100).toFixed(1)}`; on = true; }); return [260, f.s + line(d, "f3", 1) + cruiseDots(f) + (near === null ? "" : dot(f.X(XS[near]), f.Y(YS[near]), "f1", 6))]; });
  key(box, [["ink", `${FITTED} cruises that we fit, at 10 m`, "dot"], ["muted", `${XL.length} later cruises, hidden`, "dot"], ["f3", "a buoy, daily means at the surface"]]); const out = quiet(box);
  const go = () => { p.redraw(); near === null ? say(out, "Point at a cruise.") : say(out, `${new Date(Date.UTC(2000, 0, 1) + XS[near] * 365.2422 * 864e5).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" })}: `, [`${num(YS[near], 1)} °C`], near < FITTED ? ", fitted." : ", hidden."); };
  hover(p.svg, (x, y) => { let q = 16, m = null; XS.forEach((v, n) => { const e = Math.hypot(p.f.X(v) - x, p.f.Y(YS[n]) - y); if (e < q) { q = e; m = n; } }); if (m !== near) { near = m; go(); } }, () => { near = null; go(); }); go();
}

const SIZE = ["Size", 0.5, 12, 0.5, (v) => `${num(v, 1)} °C`, (v) => v, (v) => v];
function length(box, alt) {
  recipe(box, alt, { kernels: some(["rbf"], { ...START, noise: 4 * Math.sqrt(START.ratio) }), settle: (s) => { s.ratio = (s.noise / s.size) ** 2; }, sliders: { ell: LENGTH, size: SIZE, noise: ["Noise", 0.1, 4, 0.05, (v) => `${num(v, 2)} °C`, (v) => v, (v) => v] }, tell: (id, s) => [`size over noise is ${num(s.size / s.noise, 1)}, and `] });
}
const smooth = (box, alt) => recipe(box, alt, { kernels: some(["matern12", "matern32", "matern52", "rbf"], START), sliders: { ell: LENGTH, ratio: NOISE }, keep: true });
const MANY = [0.1, 0.3, 1, 3, 10, 30];
const lengths = (box, alt) => recipe(box, alt, { kernels: some(["rq"]), sliders: { alpha: ["α", 0, MANY.length - 1, 1, (v) => `${v}`, (v) => MANY[v], (v) => MANY.indexOf(v)], ell: LENGTH, ratio: NOISE }, more: (f, s, t) => line(path(NEARBY.map(f.X), NEARBY.map((x) => f.Y(BASE.rbf.k(t, x, s)))), "muted", 1.4, 'stroke-dasharray="4 3"') + text(f.X(2.95), f.Y(0.86), "dashed: RBF", "end") });
const again = (box, alt) => recipe(box, alt, { kernels: some(["periodic"]), sliders: { ell: ["Length", -0.7, 0.6, 0.02, (v) => `${num(v, 2)} (about ${count((v * 365.25) / 2 / Math.PI)} days)`, (v) => 10 ** v, Math.log10], ratio: NOISE } });
const grow = (box, alt) => recipe(box, alt, { kernels: some(["linear", "cubic"], { ell: 2, ratio: 0.1 }), sliders: { ell: LENGTH, ratio: NOISE }, keep: true });

function rough(box, alt) {
  const tools = make("div", box, "tools"); let days = 365; const v = unpack(DATA.hours.value, Int16Array), [a, b] = halves(box, ["The buoy, every hour", "How much the temperature changes over a lag"]);
  const p = plot(a, alt, (W) => { const n = days * 24, from = Math.round((v.length - n) * (days === 365 ? 0 : 0.42)), part = Array.from(v.slice(from, from + n), (q) => q / 100), good = part.filter((q) => q > 0), lo = Math.min(...good), hi = Math.max(...good), room = 0.06 * (hi - lo), f = frame(W, 290, [0, days], [lo - room, hi + room], { yticks: range(Math.ceil(lo), Math.floor(hi), hi - lo > 8 ? 4 : hi - lo > 4 ? 2 : 1), xticks: range(0, days, { 365: 90, 60: 15, 10: 2 }[days]).map((q) => [q, `${q}`]), x: "days", y: "°C" }); let d = "", on = false; part.forEach((q, i) => { if (q <= 0) return void (on = false); d += `${on ? "L" : "M"}${f.X(i / 24).toFixed(1)},${f.Y(q).toFixed(1)}`; on = true; }); return [290, f.s + line(d, "f3", 1.2)]; });
  const lags = Object.entries(DATA.rough.half).map(([h, q]) => [Math.log10(h / 24), Math.log10(q)]), M = DATA.rough.matern, through = lags.find(([h]) => Math.abs(h) < 1e-9)[1];
  const r = plot(b, alt, (W) => { const f = frame(W, 290, [-1.5, 1.6], [-2.2, 0.5], { yticks: [], xticks: [[Math.log10(1 / 24), "1 hour"], [0, "1 day"], [Math.log10(7), "week"], [Math.log10(30), "month"]], x: "lag", y: "half the mean squared change, °C²" }), xs = range(-1.45, 1.55, 0.05); let s = f.s; for (const q of [0.01, 0.1, 1]) s += level(f, W, Math.log10(q), "rule", "") + text(f.L - 5, f.Y(Math.log10(q)) + 4, `${q}`, "end"); s += inside(f, W, 290, line(path(xs.map(f.X), xs.map((h) => f.Y(through + 2 * h))), "f1", 1.8) + line(path(xs.map(f.X), xs.map((h) => f.Y(Math.log10(M.variance * (1 - Math.exp(-(10 ** h) / M.days)))))), "f4", 2.2)); return [290, s + lags.map(([h, q]) => dot(f.X(h), f.Y(q), "ink", 4)).join("")]; });
  key(box, [["ink", "the buoy, season taken out", "dot"], ["f4", `Matérn 1/2, length ${num(M.days, 0)} days`], ["f1", "every smooth kernel: ten times the lag, a hundred times the square"]]);
  choose(tools, [["365", "A year"], ["60", "60 days"], ["10", "10 days"]], "365", (q) => { days = +q; p.redraw(); })();
}

function forecast(box, alt) {
  const tools = make("div", box, "tools"), ids = Object.keys(BASE); let id = "rbf";
  const p = plot(box, alt, (W) => { const r = ridge((a, b) => BASE[id].k(a, b, BEST[id]), BEST[id].ratio), f = frame(W, 270, [-2, 8], [6, 32], { yticks: [10, 15, 20, 25, 30], xticks: yearly(-2, 8, W < 460 ? 2 : 1), x: " ", y: DEGREE }); return [270, f.s + `<rect x="${f.X(2).toFixed(1)}" y="${f.T}" width="${(f.X(8) - f.X(2)).toFixed(1)}" height="${270 - f.T - f.B}" fill="var(--panel)" opacity="0.5"/>` + text(f.X(2) + 6, f.T + 12, "hidden from the fit", "start") + inside(f, W, 270, line(path(CURVE.map(f.X), CURVE.map((x) => clamp(f.Y(r.at(x)), -400, 800))), "f4", 2)) + cruiseDots(f)]; });
  const bars = plot(box, "Bars of the two errors of each kernel", (W) => { const L = W < 460 ? 118 : 160, rows = [...ids.map((q) => [q, BASE[q].word, DATA.best[q].left_out, DATA.best[q].later]), ["", "Two waves a year", DATA.best_waves.left_out, DATA.best_waves.later], ["", "The mean", DATA.best_mean.left_out, DATA.best_mean.later]], h = 27, wide = W - L - 52, X = (v) => (Math.min(v, 5) / 5) * wide; let s = ""; rows.forEach(([q, w, a, b], i) => { const y = 4 + i * h; s += text(L - 8, y + 15, w, "end", q === id ? "strong" : "") + (q === id ? `<rect x="0" y="${y - 2}" width="3" height="${h - 4}" fill="var(--f4)"/>` : ""); [[a, "ink"], [b, "f1"]].forEach(([v, c], j) => { s += `<rect x="${L}" y="${y + j * 11}" width="${X(v).toFixed(1)}" height="9" fill="var(--${c})" opacity="${j ? 1 : 0.65}"/>` + `<text x="${(L + X(v) + 4).toFixed(1)}" y="${y + j * 11 + 8.5}" style="font-size:10.5px">${v > 5 ? "→ " : ""}${num(v, 2)}</text>`; }); }); return [rows.length * h + 6, s]; });
  bars.svg.style.marginTop = "0.6rem"; key(box, [["ink", "each fitted cruise from the others, °C"], ["f1", "the later cruises, °C"]]);
  const out = quiet(box), go = () => { p.redraw(); bars.redraw(); const b = DATA.best[id]; say(out, `${BASE[id].word}, with the settings that guess each cruise best from the others: length ${id === "periodic" ? num(b.ell, 1) : span(b.ell)}, size ${num(b.size, b.size > 20 ? 0 : 1)} °C, noise ${num(b.noise, 1)} °C.`); };
  choose(tools, ids.map((q) => [q, BASE[q].word]), id, (q) => { id = q; go(); })();
}

const FIGURES = { station, length, smooth, rough, lengths, again, grow, forecast };
