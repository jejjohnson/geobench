// ---- made storms for València: storms and the seasonal rate are always f4, the constant rate f1
const BETA = DATA.beta, TURN = 2 * Math.PI, CUMUL = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
const DAYS = range(0, 1, 1 / 73), SUM = [0]; for (let i = 0; i < 365; i++) SUM.push(SUM[i] + rateAt(BETA, (i + 0.5) / 365) / 365);
const TOTAL = SUM[365], until = (t) => { const x = clamp(t, 0, 1) * 365, i = Math.min(364, Math.floor(x)); return SUM[i] + (x - i) * (SUM[i + 1] - SUM[i]); };
const back = (y) => { const i = clamp(SUM.findIndex((v) => v > y) - 1, 0, 364); return (i + (y - SUM[i]) / (SUM[i + 1] - SUM[i])) / 365; };
const poisson = (u, mean) => { let n = 0, p = Math.exp(-mean), c = p, v = u(); while (v > c && n < 400) { n += 1; p *= mean / n; c += p; } return n; };
const plural = (n, one) => `${n === 0 ? "no" : n} ${one}${n === 1 ? "" : "s"}`;

// ---- inversion: points on the clock, read back on the calendar
function inversion(box, alt) {
  const u = dice(11); let points = [], years = 1; const tools = spaced(box);
  const p = plot(box, alt, (W) => {
    const H = 350, f = frame(W, H, [0, 1], [0, TOTAL], { yticks: [], left: 40, bottom: 52, xticks: [], x: " ", y: "the clock: storms expected since 1 January" }), x0 = H - f.B, few = points.length < 40; let s = f.s;
    for (const v of [0, 1, 2]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 20, f.Y(v) + 4, String(v), "end");
    for (const [v, w] of monthTicks(W)) s += text(f.X(v), x0 + 28, w); s += text((f.L + W) / 2, H - 4, "time of the year"); s += line(path(DAYS.map(f.X), DAYS.map((t) => f.Y(until(t)))), "ink", 2);
    for (const y of points) { const X = f.X(back(y)), Y = f.Y(y); if (few) s += line(`M${f.L} ${Y.toFixed(1)}H${X.toFixed(1)}V${x0}`, "f4", 1.2, 'stroke-dasharray="3 3" opacity="0.8"') + dot(X, Y, "f4", 3); s += `<path d="M${f.L - 14} ${Y.toFixed(1)}h9M${X.toFixed(1)} ${x0 + 3}v9" stroke="var(--f4)" stroke-width="${few ? 2.4 : 1}" opacity="${few ? 1 : 0.55}"/>`; } return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "the clock of the season"], ["f4", "ticks: made storms, on the clock and on the calendar", "band"]]);
  const go = (n) => { years = n; points = []; for (let i = 0; i < n; i++) for (let k = poisson(u, TOTAL); k > 0; k--) points.push(u() * TOTAL); points.sort((a, b) => a - b); p.redraw(); const days = points.map((y) => dayName(back(y) * 365)); if (n > 1) say(out, `${n} years: `, [plural(points.length, "storm")], ". They're spread evenly up the side, and crowded in autumn along the bottom."); else say(out, "One year: ", [plural(points.length, "storm")], days.length ? `, on ${days.length > 1 ? days.slice(0, -1).join(", ") + " and " + days[days.length - 1] : days[0]}.` : `. That happens in one year out of ${Math.round(Math.exp(TOTAL))}.`); };
  button(tools, "Another year", () => go(1)); button(tools, `${DATA.years} years`, () => go(DATA.years)); do go(1); while (points.length !== 3);
}

// ---- thinning: darts under a ceiling
function darts(box, alt) {
  const TOP = 12, u = dice(3), all = Array.from({ length: Math.round(TOP * DATA.years) }, () => [u(), u() * TOP]), top = slider(make("div", box, "tools"), "Ceiling", 3, TOP, 0.1, Math.round(DATA.peak * DATA.spare * 10) / 10, (v) => `${num(v)} storms a year`);
  const p = plot(box, alt, (W) => {
    const H = 330, c = top.value, f = frame(W, H, [0, 1], [0, TOP + 0.4], { yticks: [0, 3, 6, 9, 12], left: 24, xticks: monthTicks(W), x: "time of the year", y: "rate, storms a year" }); let s = f.s;
    s += fill(area(DAYS.map(f.X), DAYS.map(() => f.Y(0)), DAYS.map((t) => f.Y(Math.min(c, rateAt(BETA, t))))), "f4", 0.14); for (const [t, y] of all) if (y < c) s += y < rateAt(BETA, t) ? `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(y).toFixed(1)}" r="2.6" fill="var(--f4)"/>` : `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(y).toFixed(1)}" r="2" fill="none" stroke="var(--muted)" stroke-width="1"/>`;
    if (c < DATA.peak) s += fill(area(DAYS.map(f.X), DAYS.map((t) => f.Y(Math.min(c, rateAt(BETA, t)))), DAYS.map((t) => f.Y(rateAt(BETA, t)))), "f1", 0.35); return [H, s + line(path(DAYS.map(f.X), DAYS.map((t) => f.Y(rateAt(BETA, t)))), "ink", 2) + line(`M${f.X(0)} ${f.Y(c)}H${f.X(1)}`, "f1", 2.4)];
  });
  const out = quiet(box); key(box, [["f1", "the ceiling"], ["ink", "the seasonal rate"], ["f4", "kept", "dot"], ["muted", "thrown away", "dot"]]);
  const go = () => { top.put(); p.redraw(); const c = top.value, shot = all.filter((d) => d[1] < c), kept = shot.filter((d) => d[1] < rateAt(BETA, d[0])).length, under = DAYS.slice(0, -1).reduce((q, t) => q + Math.min(c, rateAt(BETA, t)), 0) / 73; if (c < DATA.peak) say(out, "The ceiling is too low. ", [`${num(100 * (1 - under / TOTAL), 0)} % of the storms`], " are missing, all of them in autumn, where the rate is higher than the ceiling."); else say(out, `${shot.length} darts for ${DATA.years} years, and ${kept} are kept. On average it's `, [`${num((100 * TOTAL) / c, 0)} %`], "."); };
  top.input.oninput = go; go();
}

// ---- the months, made in four ways
function months(box, alt) {
  const NAMES = { inversion: "Inversion", thinning: "Thinning", low: "Low ceiling", coarse: "Coarse clock" }; let which = "inversion", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 290, f = frame(W, H, [0, 1], [0, 0.6], { yticks: [0, 0.2, 0.4, 0.6], digits: 1, left: 30, xticks: monthTicks(W), x: "month", y: "storms a year in this month" }); let s = f.s;
    MONTHS.forEach((_, i) => { const a = f.X(i / 12 + 0.008), b = f.X((i + 1) / 12 - 0.008), v = DATA.months[which][i], e = f.Y(DATA.exact[i]); s += `<rect x="${a.toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${(b - a).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)" opacity="0.45"/>` + line(`M${a.toFixed(1)} ${e.toFixed(1)}H${b.toFixed(1)}`, "ink", 2.4); }); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "made storms", "band"], ["ink", "what the rate expects"]]);
  const go = () => { p.redraw(); const off = DATA.exact.map((e, i) => 100 * (DATA.months[which][i] / e - 1)), i = off.reduce((b, v, k) => (Math.abs(v) > Math.abs(off[b]) ? k : b), 0), v = off[i], sum = (a) => a.reduce((x, y) => x + y, 0), whole = 100 * (sum(DATA.months[which]) / sum(DATA.exact) - 1); const size = `${num(Math.abs(v), Math.abs(v) < 10 ? 1 : 0)} %`; say(out, { inversion: "Right in every month. The largest difference is ", thinning: "Right in every month. The largest difference is ", low: `A ceiling at ${num(DATA.low, 0)}, below the peak of ${num(DATA.peak)}. ${MONTHS[i]} has `, coarse: `A clock with ${DATA.coarse} steps. ${MONTHS[i]} has ` }[which], [size], which === "inversion" || which === "thinning" ? `, in ${MONTHS[i]}.` : ` too ${v < 0 ? "few" : "many"}, and the whole year ${Math.abs(whole) < 1 ? "is right" : `${num(Math.abs(whole), 0)} % too ${whole < 0 ? "few" : "many"}`}.`); };
  show = true; pick();
}

// ---- which one is real?
function lineup(box, alt) {
  let chosen = null, spots = [];
  const p = plot(box, alt, (W) => {
    const w = (W - 14) / 2, h = 190, H = 2 * h + 34; let s = ""; spots = [];
    DATA.records.forEach((r, n) => { const x = (n % 2) * (w + 14), y = Math.floor(n / 2) * (h + 24) + 16, real = n === DATA.place, edge = chosen === null ? "var(--rule)" : real ? "var(--f4)" : n === chosen ? "var(--f1)" : "var(--rule)"; spots.push([x, y, w, h]);
      s += text(x + 2, y - 5, "ABCD"[n] + (chosen !== null && real ? ": the real one" : ""), "start") + `<rect x="${x + 1}" y="${y}" width="${(w - 2).toFixed(1)}" height="${h - 8}" fill="var(--panel)" stroke="${edge}" stroke-width="${edge === "var(--rule)" ? 1 : 2.6}"/>`;
      for (const [q, d] of r) s += `<circle cx="${(x + 6 + ((w - 12) * (d + 0.5)) / 365).toFixed(1)}" cy="${(y + 5 + ((h - 18) * (q + 0.5)) / DATA.years).toFixed(1)}" r="1.7" fill="var(--f4)" opacity="0.85"/>`; }); return [H, s];
  });
  const tools = spaced(box), out = quiet(box); say(out, `Each box has ${DATA.years} years from top to bottom, and January to December from left to right. ${DATA.records.length - 1} are made. Which one is València?`);
  const go = (n) => { chosen = n; p.redraw(); const c = DATA.records.map((r) => r.length); say(out, n === DATA.place ? "Yes, " : "No, ", [`${"ABCD"[DATA.place]} is the real one`], `, with ${c[DATA.place]} storms. The others have ${c.filter((_, i) => i !== DATA.place).join(", ").replace(/, (\d+)$/, " and $1")}.`); };
  DATA.records.forEach((_, n) => button(tools, "ABCD"[n], () => go(n))); p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), n = spots.findIndex(([a, b, w, h]) => x >= a && x <= a + w && y >= b && y <= b + h); if (n >= 0) go(n); });
}

// ---- two storms close together
function close(box, alt) {
  const C = DATA.curves, N = C.seasonal.length, ds = range(1, N, 1); let d = 7, f;
  const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [0, N], [0, 0.66], { yticks: [], left: 40, xticks: range(0, N, 10).map((v) => [v, v]), x: "days between the two storms, at most", y: "share of the years" }); let s = f.s; for (const v of [0, 0.2, 0.4, 0.6]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, `${num(100 * v, 0)} %`, "end");
    s += fill(area(ds.map(f.X), DATA.usual.map((v) => f.Y(v[0])), DATA.usual.map((v) => f.Y(v[1]))), "f4") + line(path(ds.map(f.X), C.constant.map(f.Y)), "f1", 2.2) + line(path(ds.map(f.X), C.seasonal.map(f.Y)), "f4", 2.6); ds.forEach((k, i) => { s += `<circle cx="${f.X(k).toFixed(1)}" cy="${f.Y(C.record[i]).toFixed(1)}" r="2.2" fill="var(--ink)"/>`; });
    return [H, s + line(`M${f.X(d)} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"') + dot(f.X(d), f.Y(C.seasonal[d - 1]), "f4", 5)];
  });
  const out = quiet(box); key(box, [["f4", "the seasonal rate"], ["f4", `usual for ${DATA.years} years`, "band"], ["f1", "the constant rate"], ["ink", "the record", "dot"]]);
  const go = () => { p.redraw(); const v = (c) => `${num(100 * c[d - 1], 0)} %`; say(out, `Two storms within ${plural(d, "day")}: `, [`${v(C.seasonal)} of the years`], `. In the record it's ${v(C.record)}, and the constant rate says ${v(C.constant)}.`); };
  hover(p.svg, (x) => { d = clamp(Math.round(f.back(x)), 1, N); go(); }, () => {}); arrows(p.svg, (k) => { d = clamp(d + k, 1, N); go(); }); go();
}

const FIGURES = { inversion, darts, months, lineup, close };
