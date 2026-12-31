// ---- tutorial 10.2: every month, with a slow state and a fast one
const ALL = DATA.months, BEST = DATA.best, M12 = (i) => i % 12, whenOf = (i) => `${MONTHS[M12(i)]} ${FIRST + Math.floor(i / 12)}`, atMonth = (i) => FIRST + (i + 0.5) / 12, twoSided = ([m, s]) => m.map((v, i) => [v, v - 1.645 * s[i], v + 1.645 * s[i]]);
const usual = (i) => BEST.place[M12(i)] + levelOf(2, 0, BEST.scale[M12(i)], DATA.model.bend), N_IN = 12 * TOP.length;

// ---- all months in one year's calendar
function months(box, alt) {
  const tools = make("div", box, "tools"), l = slider(tools, "Year", 0, TOP.length - 1, 1, 2003 - FIRST, (v) => String(FIRST + v)), calm = range(0, 11, 1);
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [-0.6, 11.6], [12, 49], { yticks: [15, 20, 25, 30, 35, 40, 45], xticks: calm.filter((k) => W > 480 || k % 2 === 0).map((k) => [k, MONTHS[k].slice(0, 3)]), x: "month", y: "hottest day of the month, °C" }), n = l.value;
    const mine = ALL.slice(12 * n, 12 * n + 12);
    return [H, f.s + ALL.slice(0, N_IN).map((v, i) => `<circle cx="${(f.X(M12(i)) + ((Math.floor(i / 12) * 37) % 72 - 36) * (W < 480 ? 0.17 : 0.4)).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="1.7" fill="var(--muted)" opacity="0.45"/>`).join("") + line(path(calm.map(f.X), calm.map((k) => f.Y(usual(k)))), "f4", 2.2) + line(path(calm.map(f.X), mine.map(f.Y)), "f1", 1.6) + mine.map((v, k) => dot(f.X(k), f.Y(v), "f1", 4.5)).join("")];
  });
  const out = quiet(box); key(box, [["muted", `all months, ${FIRST} to ${LAST}`, "dot"], ["f4", "the middle of the law without the states"], ["f1", "the year that you picked", "dot"]]);
  const go = () => { l.put(); p.redraw(); const up = calm.filter((k) => ALL[12 * l.value + k] > usual(k)).length; say(out, `In ${FIRST + l.value}, `, [`${up} of 12 months`], " were above their usual middle. If the months didn't know of each other and nothing moved, it would be 6, give or take 2."); };
  l.input.oninput = go; go();
}

// ---- how much two months have in common
const SPANS = [["near", "Two years"], ["far", "Fifty years"]];
function memory(box, alt) {
  let who = "near", at = 1, f; const S = DATA.model, slow = (m) => { const a = (Math.sqrt(3) * m) / 12 / S.length; return S.slow ** 2 * (1 + a) * Math.exp(-a); }, fast = (m) => S.fast ** 2 * Math.exp(-m / S.memory), show = choose(box, SPANS, who, (v) => { who = v; at = v === "near" ? 1 : 120; go(); });
  const p = plot(box, alt, (W) => {
    const H = 280, end = who === "near" ? 24 : 600, xs = range(0, end, end / 240); f = frame(W, H, [0, end], [0, 1.1 * (slow(0) + fast(0))], { yticks: [0, 0.5, 1, 1.5], digits: 1, xticks: who === "near" ? [0, 6, 12, 18, 24].map((v) => [v, String(v)]) : [0, 120, 240, 360, 480, 600].map((v) => [v, String(v / 12)]), x: who === "near" ? "months between them" : "years between them", y: "covariance, °C²" });
    const zero = xs.map(() => f.Y(0)), a = xs.map((m) => f.Y(slow(m))), b = xs.map((m) => f.Y(slow(m) + fast(m)));
    return [H, f.s + fill(area(xs.map(f.X), zero, a), "f4", 0.35) + fill(area(xs.map(f.X), a, b), "f1", 0.35) + line(path(xs.map(f.X), b), "ink", 2) + upright(f, H, f.X(at), "muted") + dot(f.X(at), f.Y(slow(at) + fast(at)), "ink", 5)];
  });
  const out = quiet(box); key(box, [["f4", "the slow state", "band"], ["f1", "the fast state", "band"], ["ink", "both"]]);
  const go = () => { p.redraw(); const v = slow(at) + fast(at), gap = who === "near" ? `${num(at, 0)} month${Math.round(at) === 1 ? "" : "s"}` : `${num(at / 12, 0)} years`; say(out, `${gap} apart, the states of two months have a correlation of `, [num(v / (slow(0) + fast(0)), 2)], `. The slow state brings ${num((100 * slow(at)) / v, 0)} % of what they share.`); };
  const move = (v) => { at = clamp(Math.round(v), 0, who === "near" ? 24 : 600); go(); }; hover(p.svg, (x) => move(f.back(x)), () => {}); arrows(p.svg, (d) => move(at + d * (who === "near" ? 1 : 12))); show();
}

// ---- a month's likelihood, and the Gaussian that stands in for it
function swap(box, alt) {
  const R = DATA.readings, odd = ALL.slice(0, N_IN).map((v, i) => (v - usual(i)) / BEST.scale[M12(i)]), hot = odd.indexOf(Math.max(...odd)), cold = odd.indexOf(Math.min(...odd)), tools = make("div", box, "tools"), l = slider(tools, "Month", 0, N_IN - 1, 1, hot, whenOf), g = make("div", tools, "group"), put = (i) => () => { l.value = i; go(); };
  button(g, "The hottest for its season", put(hot)); button(g, "The coldest", put(cold)); button(g, "A usual one", put(odd.map(Math.abs).indexOf(Math.min(...odd.map(Math.abs))))); const wallOf = (i) => ALL[i] - BEST.place[M12(i)] + BEST.scale[M12(i)] / DATA.model.bend;
  const p = plot(box, alt, (W) => {
    const H = 280, i = l.value, xs = range(-9, 9, 0.05), f = frame(W, H, [-9, 9], [0, 1.12], { yticks: [], left: 6, xticks: [-8, -4, 0, 4, 8].map((v) => [v, num(v, 0)]), x: "sum of the two states in this month, °C", y: "how well it explains the month" }), g1 = xs.map((x) => logDensity(ALL[i], BEST.place[M12(i)] + x, BEST.scale[M12(i)], DATA.model.bend)), top = Math.max(...g1), wall = wallOf(i), g2 = xs.map((x) => Math.exp(-0.5 * ((x - R.value[i]) / R.error[i]) ** 2));
    return [H, `<rect x="${f.L}" y="${f.T}" width="${clamp(f.X(wall) - f.L, 0, W - f.L - f.R).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)"/>` + f.s + inBox("sw", f, W, H, line(path(xs.map(f.X), g1.map((v) => f.Y(Math.exp(v - top)))), "ink", 2.2) + line(path(xs.map(f.X), g2.map(f.Y)), "f1", 2.2, 'stroke-dasharray="6 4"')) + (wall > -6 ? text(f.X(wall) - 6, f.T + 16, "ruled out", "end") : "")];
  });
  const out = quiet(box); key(box, [["ink", "what the GEV says"], ["f1", "the Gaussian in its place (dashed)"]]);
  const go = () => { l.put(); p.redraw(); const i = l.value; say(out, `${whenOf(i)}: ${degrees(ALL[i])}. For the filter this month is a reading of `, [`${num(R.value[i], 1)} ± ${num(R.error[i], 1)} °C`], `. States below ${degrees(wallOf(i))} are ruled out: the month would be above the highest temperature that the law allows.`); };
  l.input.oninput = go; go();
}

// ---- the two states over the years
const PARTS = [["slow", "Slow"], ["fast", "Fast"], ["both", "Both"]], WINDOWS = [["all", "All years"], ["last", "Last ten"]];
function parts(box, alt) {
  let who = "slow", span = "all", at = N_IN - 7, f; const a = choose(box, PARTS, who, (v) => { who = v; go(); }), b = choose(box, WINDOWS, span, (v) => { span = v; go(); }), xs = range(0, N_IN - 1, 1), rows = Object.fromEntries(PARTS.map(([k]) => [k, twoSided(DATA.parts[k])])), colour = { slow: "f4", fast: "f1", both: "ink" };
  const p = plot(box, alt, (W) => {
    const H = 310, from = span === "all" ? 0 : N_IN - 120, some = xs.filter((i) => i >= from), [t0, t1] = [atMonth(from) - 0.3, atMonth(N_IN - 1) + 0.3]; f = frame(W, H, [t0, t1], [-5, 5], { yticks: [-4, -2, 0, 2, 4], xticks: span === "all" ? yearAxis(t0, t1, W) : range(2014, 2022, 2).map((v) => [v, String(v)]), x: "year", y: "state, °C" });
    const r = some.map((i) => rows[who][i]), ts = some.map(atMonth);
    return [H, f.s + inBox("pa", f, W, H, some.map((i) => `<circle cx="${f.X(atMonth(i)).toFixed(1)}" cy="${f.Y(DATA.readings.value[i]).toFixed(1)}" r="${span === "all" ? 1.4 : 3}" fill="var(--muted)" opacity="0.5"/>`).join("") + rule(f, f.L, W - f.R, 0, "ink", "") + band(f, ts, r, colour[who], 0.25) + middle(f, ts, r, colour[who], who === "slow" || span === "last" ? 2.4 : 1.1)) + marked(f, atMonth(at), rows[who][at])];
  });
  const out = quiet(box); key(box, [["muted", "what each month says, the Gaussians of step 3", "dot"], ["f4", "the slow state, 90 %", "band"], ["f1", "the fast one", "band"]]);
  const go = () => { if (span === "last") at = Math.max(at, N_IN - 120); p.redraw(); const q = rows[who][at]; say(out, `${whenOf(at)}: the ${who === "both" ? "two states together are" : `${who} state is`} `, [`${signed(q[0])} °C`], ` (${both(q)}).`); };
  const move = (i) => { at = clamp(i, span === "all" ? 0 : N_IN - 120, N_IN - 1); go(); }; hover(p.svg, (x) => move(Math.round((f.back(x) - FIRST) * 12 - 0.5)), () => {}); arrows(p.svg, (d) => move(at + d)); a(); b();
}

// ---- the climate of a year from its hottest day, and from its twelve months
const FROM = [["months", "Every month"], ["years", "One value a year"]], WHAT = [["location", "Location"], ["level", `${DATA.period}-year level`]];
function sharper(box, alt) {
  let who = "months", what = "location", year = LAST, f; const a = choose(box, FROM, who, (v) => { who = v; go(); }), b = choose(box, WHAT, what, (v) => { what = v; go(); });
  const p = plot(box, alt, (W) => { const H = 330, xs = DATA.years, rows = DATA.climate[who][what]; f = axisOf(W, H, [xs[0] - 1, xs.at(-1) + 1], [37, 52]); return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("sh", f, W, H, band(f, xs, rows, "f4") + dots(f) + middle(f, xs, rows, "f4") + rings(f, DATA.later)) + marked(f, year, rows[year - xs[0]])]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of each year", "dot"], ["f4", "median and 90 %", "band"], ["ink", "2023 to 2026, not in the fit (rings)"]]);
  const go = () => { p.redraw(); const q = DATA.climate[who][what][year - FIRST]; say(out, `${year}, from ${who === "months" ? "all months" : "the hottest days alone"}: `, [degrees(q[0])], ` (${both(q)}), a range of ${degrees(q[2] - q[1])}.`); };
  const move = (v) => { year = clamp(v, FIRST, DATA.years.at(-1)); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); a(); b();
}

// ---- turn June, read July
function july(box, alt) {
  const J = DATA.july, tools = make("div", box, "tools"), l = slider(tools, `Hottest day of June ${J.year}`, 0, J.june.length - 1, 1, J.june.findIndex((v) => v >= J.true[0]), (v) => degrees(J.june[v]));
  const p = plot(box, alt, (W) => {
    const H = 300, xs = J.june, lim = [xs[0] - 0.3, xs.at(-1) + 0.3], f = frame(W, H, lim, [35, 48], { yticks: range(36, 48, 2), xticks: range(34, 44, W < 480 ? 5 : 2).map((v) => [v, num(v, 0)]), x: "hottest day of June, °C", y: "hottest day of July, °C" }), q = J.july[l.value];
    return [H, f.s + inBox("ju", f, W, H, band(f, xs, J.july, "f4") + middle(f, xs, J.july, "f4") + rule(f, f.L, W - f.R, J.line, "muted")) + marked(f, xs[l.value], q)];
  });
  const out = quiet(box); key(box, [["f4", "the July that the model expects, 90 %", "band"], ["muted", `${J.line} °C (dashed)`]]);
  const go = () => { l.put(); p.redraw(); say(out, `After a June of ${degrees(J.june[l.value])}, July passes ${J.line} °C with a chance of `, [`${num(100 * J.chance[l.value], 0)} %`], `. Without the June it would be ${num(100 * J.blind[1], 0)} %.`); };
  l.input.oninput = go; go();
}

const FIGURES = { months, memory, swap, parts, sharper, july };
