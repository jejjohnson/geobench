// ---- heavy rain in València through the year: storms are always f4, the constant rate f1
const F = DATA.fit, YEARS = F.years, TURN = 2 * Math.PI, CUMUL = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365], DRAWS = DATA.draws, BEST = F.most_likely[DATA.waves];
const rateAt = (b, t) => { let s = b[0]; for (let k = 1; 2 * k < b.length; k++) s += b[2 * k - 1] * Math.cos(TURN * k * t) + b[2 * k] * Math.sin(TURN * k * t); return Math.exp(s); };
const dayName = (d) => { const n = ((Math.floor(d) % 365) + 365) % 365, m = CUMUL.findIndex((v) => v > n) - 1; return `${n - CUMUL[m] + 1} ${MONTHS[m]}`; };
const monthTicks = (W) => MONTHS.map((m, i) => [(CUMUL[i] + CUMUL[i + 1]) / 730, W < 480 ? m[0] : m.slice(0, 3)]);
const DAYS = range(0, 1, 1 / 73), BAND = DAYS.map((t) => ends(DRAWS.map((b) => rateAt(b, t))));
const stripes = (f, H) => MONTHS.map((_, i) => (i % 2 ? "" : `<rect x="${f.X(CUMUL[i] / 365).toFixed(1)}" y="${f.T}" width="${(f.X(CUMUL[i + 1] / 365) - f.X(CUMUL[i] / 365)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>`)).join("");

// ---- 88 years, a row each
function calendar(box, alt) {
  const S = DATA.storms; let i = S.reduce((b, s, n) => (s[2] > S[b][2] ? n : b), 0), f; const at = (s) => [f.X(s[1]), f.Y(s[0])], size = (mm) => 1.6 + Math.sqrt(mm - 25) / 3.2;
  const p = plot(box, alt, (W) => {
    const H = 430; f = frame(W, H, [0, 1], [DATA.years[1] + 1.5, DATA.years[0] - 1.5], { yticks: [], left: 34, xticks: monthTicks(W), x: "first day of the storm", y: "year" }); let s = stripes(f, H) + f.s; for (const y of range(1940, 2020, 20)) s += text(f.L - 6, f.Y(y) + 4, String(y), "end");
    s += S.map((q) => `<circle cx="${at(q)[0].toFixed(1)}" cy="${at(q)[1].toFixed(1)}" r="${size(q[2]).toFixed(1)}" fill="var(--f4)" opacity="0.7"/>`).join(""); const [x, y] = at(S[i]); return [H, s + `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(size(S[i][2]) + 3).toFixed(1)}" fill="none" stroke="var(--ink)" stroke-width="1.8"/>`];
  });
  const out = quiet(box); key(box, [["f4", `a storm with ${num(DATA.heavy, 0)} mm or more in a day; larger with more rain`, "dot"]]);
  const go = () => { p.redraw(); const s = S[i], n = S.filter((q) => q[0] === s[0]).length; say(out, `${dayName(s[1] * 365)} ${s[0]}: `, [`${num(s[2])} mm`], ` in a day. ${s[0]} had ${n === 1 ? "one storm" : `${n} storms`} in all.`); };
  hover(p.svg, (x, y) => { const d = S.map((s) => { const [a, b] = at(s); return (a - x) ** 2 + (b - y) ** 2; }); i = d.indexOf(Math.min(...d)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, S.length - 1); go(); }); go();
}

// ---- the rate through the year
function rate(box, alt) {
  const NAMES = { constant: "Constant", months: "One a month", waves: "Waves" }; let law = "constant", show = null; const pick = choose(box, Object.entries(NAMES), law, (k) => { law = k; if (show) go(); }), many = slider(make("div", box, "tools"), "Waves around the year", 1, F.most_likely.length - 1, 1, DATA.waves, (v) => String(v));
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [0, 1], [0, 9], { yticks: [0, 2, 4, 6, 8], left: 22, xticks: monthTicks(W), x: "time of the year", y: "rate, storms a year" }); let s = f.s; const M = F.months;
    M.counts.forEach((n, i) => { const a = f.X(CUMUL[i] / 365) + 1, b = f.X(CUMUL[i + 1] / 365) - 1, v = (n / YEARS) * (365 / (CUMUL[i + 1] - CUMUL[i])); s += `<rect x="${a.toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${(b - a).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--muted)" opacity="0.28"/>`; });
    if (law === "constant") s += line(`M${f.X(0)} ${f.Y(F.storms / YEARS)}H${f.X(1)}`, "f1", 2.6);
    else if (law === "months") M.rate[0].forEach((v, i) => { const a = f.X(CUMUL[i] / 365), b = f.X(CUMUL[i + 1] / 365); s += `<rect x="${a.toFixed(1)}" y="${f.Y(M.rate[2][i]).toFixed(1)}" width="${(b - a).toFixed(1)}" height="${(f.Y(M.rate[1][i]) - f.Y(M.rate[2][i])).toFixed(1)}" fill="var(--f3)" opacity="0.2"/>` + line(`M${a} ${f.Y(v)}H${b}`, "f3", 2.6); });
    else { const px = DAYS.map(f.X); if (many.value === DATA.waves) s += fill(area(px, BAND.map((b) => f.Y(b[0])), BAND.map((b) => f.Y(b[2]))), "f4"); s += line(path(px, DAYS.map((t) => f.Y(rateAt(F.most_likely[many.value], t)))), "f4", 2.6); } return [H, s];
  });
  const out = quiet(box); key(box, [["muted", "storms counted in each month", "band"], ["f1", "constant"], ["f3", "one rate a month"], ["f4", "waves"]]);
  const go = () => { many.input.disabled = law !== "waves"; many.put(); p.redraw(); if (law === "constant") say(out, `One rate all year: ${num(F.storms / YEARS, 2)} storms a year. In July that's too many, and in October far too few.`); else { const g = F.scores[law === "months" ? "months" : `waves ${many.value}`].gain; say(out, law === "months" ? "Twelve numbers. " : `${1 + 2 * many.value} numbers. `, "On years that it hasn't seen it's better than the constant rate by ", [`${num(g, 0)} nats`], "."); } };
  many.input.oninput = go; show = true; pick();
}

// ---- the chance of at least one storm in a window
function window_(box, alt) {
  const tools = make("div", box, "tools"), start = slider(tools, "From", 0, 364, 1, DATA.start[0], dayName), long = slider(tools, "Days", 1, 90, 1, DATA.start[1], (v) => String(v));
  const p = plot(box, alt, (W) => {
    const H = 250, f = frame(W, H, [0, 1], [0, 9], { yticks: [0, 2, 4, 6, 8], left: 22, xticks: monthTicks(W), x: "time of the year", y: "rate, storms a year" }), a = start.value / 365, b = a + long.value / 365; let s = f.s;
    for (const [u, v] of b > 1 ? [[a, 1], [0, b - 1]] : [[a, b]]) { const xs = range(0, 30, 1).map((k) => u + ((v - u) * k) / 30); s += fill(area(xs.map(f.X), xs.map(() => f.Y(0)), xs.map((t) => f.Y(rateAt(BEST, t)))), "f4", 0.45); }
    return [H, s + line(path(DAYS.map(f.X), DAYS.map((t) => f.Y(rateAt(BEST, t)))), "f4", 2.4) + line(`M${f.X(0)} ${f.Y(F.storms / YEARS)}H${f.X(1)}`, "f1", 1.8, 'stroke-dasharray="5 3"')];
  });
  const out = quiet(box); key(box, [["f4", "the seasonal rate"], ["f4", "expected storms: the area", "band"], ["f1", "the constant rate"]]);
  const go = () => { start.put(); long.put(); p.redraw(); const ts = range(0, long.value - 1, 1).map((k) => (start.value + k + 0.5) / 365), c = DRAWS.map((b) => 100 * (1 - Math.exp(-ts.reduce((q, t) => q + rateAt(b, t), 0) / 365))), [low, mid, high] = ends(c); say(out, `At least one storm from ${dayName(start.value)} to ${dayName(start.value + long.value - 1)}: `, [`${num(mid, 0)} %`], ` (${num(low, 0)} to ${num(high, 0)} %). The constant rate says ${num(100 * (1 - Math.exp((-F.storms / YEARS) * (long.value / 365))), 0)} %.`); };
  start.input.oninput = long.input.oninput = go; go();
}

// ---- the clock of the season: the cumulative rate
function clock(box, alt) {
  const N = 365, sum = [0]; for (let i = 0; i < N; i++) sum.push(sum[i] + rateAt(BEST, (i + 0.5) / N) / N); const total = sum[N], until = (t) => { const x = clamp(t, 0, 1) * N, i = Math.min(N - 1, Math.floor(x)); return sum[i] + (x - i) * (sum[i + 1] - sum[i]); }; let at = 273 / 365, f;
  const p = plot(box, alt, (W) => {
    const H = 350; f = frame(W, H, [0, 1], [0, total], { yticks: [], left: 40, bottom: 52, xticks: [], x: " ", y: "storms expected since 1 January" }); let s = stripes(f, H) + f.s; const x0 = H - f.B, y0 = f.L; for (const v of [0, 1, 2]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 20, f.Y(v) + 4, String(v), "end");
    for (const [v, w] of monthTicks(W)) s += text(f.X(v), x0 + 28, w); s += text((f.L + W) / 2, H - 4, "time of the year");
    DATA.storms.forEach(([, t]) => { s += `<path d="M${f.X(t).toFixed(1)} ${x0 + 3}v9M${y0 - 14} ${f.Y(until(t)).toFixed(1)}h9" stroke="var(--f4)" stroke-width="1" opacity="0.55"/>`; });
    const X = f.X(at), Y = f.Y(until(at)); return [H, s + line(path(DAYS.map(f.X), DAYS.map((t) => f.Y(until(t)))), "f4", 2.6) + line(`M${f.X(0)} ${f.Y(0)}L${f.X(1)} ${f.Y(total)}`, "f1", 1.6, 'stroke-dasharray="5 3"') + line(`M${X} ${x0}V${Y}H${y0}`, "ink", 1.4, 'stroke-dasharray="3 3"') + dot(X, Y, "ink", 4.5)];
  });
  const out = quiet(box); key(box, [["f4", "the seasonal rate, added up"], ["f1", "a constant rate"], ["f4", `ticks: the ${F.storms} storms, on both axes`, "band"]]);
  const go = () => { p.redraw(); say(out, `On ${dayName(at * 365)} the clock shows ${num(until(at), 2)} storms, which is `, [`${num((100 * until(at)) / total, 0)} % of a year`], `. It runs ${num(rateAt(BEST, at) / total)} times as fast as on average.`); };
  hover(p.svg, (x) => { at = clamp(f.back(x), 0, 0.999); go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + d / 73, 0, 0.999); go(); }); go();
}

const FIGURES = { calendar, rate, window: window_, clock };
