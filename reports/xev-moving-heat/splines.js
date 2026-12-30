// ---- tutorial 8.2: a smooth curve for the location
const SPAN = [FIRST - 1, LAST + 1], YEARS = range(FIRST, LAST, 1), axisOf = (W, H, [a, b] = SPAN, [lo, hi] = [37, 48]) => frame(W, H, [a, b], [lo, hi], { yticks: range(38, hi - 2, 2), xticks: yearAxis(a, b, W), x: "year", y: "hottest day of the year, °C" });

// ---- bumps, and their weighted sum
function bumps(box, alt) {
  const B = DATA.basis, w = DATA.weights, base = 36, lift = 3; let n = 6, f;
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, SPAN, [35.5, 47.5], { yticks: range(38, 46, 2), xticks: yearAxis(...SPAN, W), x: "year", y: "hottest day of the year, °C" }); const xs = B.years.map(f.X), sum = B.years.map((_, i) => B.bumps.reduce((s, b, k) => s + b[i] * w[k], 0));
    return [H, f.s + inBox("bu", f, W, H, B.bumps.map((b, k) => (k === n ? fill(area(xs, xs.map(() => f.Y(base)), b.map((v) => f.Y(base + lift * v))), "f1", 0.35) : "") + line(path(xs, b.map((v) => f.Y(base + lift * v))), k === n ? "f1" : "f3", k === n ? 2.4 : 1.4)).join("") + dots(f) + line(path(xs, sum.map(f.Y)), "f4", 2.4) + (B.centres[n] >= FIRST && B.centres[n] <= LAST ? dot(f.X(B.centres[n]), f.Y(w[n]), "f1", 6) : ""))];
  });
  const out = quiet(box); key(box, [["f3", "the bumps"], ["f1", "one of them, and its weight"], ["f4", "the weighted sum: the location"]]);
  const go = () => { p.redraw(); say(out, `Bump ${n + 1} of ${w.length} has its top in ${count(B.centres[n]).replace(",", "")}, and its weight is `, [degrees(w[n])], ". It has no say more than two knots away."); };
  const move = (v) => { n = clamp(v, 0, w.length - 1); go(); }; hover(p.svg, (x) => { const t = f.back(x); move(B.centres.reduce((b, c, k) => (Math.abs(c - t) < Math.abs(B.centres[b] - t) ? k : b), 0)); }, () => {}); arrows(p.svg, (d) => move(n + d)); go();
}

// ---- one roughness at a time
function rough(box, alt) {
  const D = DATA.dial, tools = make("div", box, "tools"), r = slider(tools, "Roughness τ", 0, D.length - 1, 1, 6, (v) => `${D[v].tau} °C in ten years`);
  const p = plot(box, alt, (W) => { const H = 310, f = axisOf(W, H), q = D[r.value].location; return [H, f.s + inBox("ro", f, W, H, band(f, YEARS, q, "f4") + dots(f) + middle(f, YEARS, q, "f4", 2.6))]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of each year", "dot"], ["f4", "the location, and 90 %", "band"]]);
  const go = () => { r.put(); p.redraw(); const q = D[r.value]; say(out, "The curve uses ", [`${num(q.free)} free numbers`], ` out of ${DATA.weights.length}. The ${DATA.period}-year level of ${LAST} is ${degrees(q.last[0])} (${both(q.last)}).`); };
  r.input.oninput = go; go();
}

// ---- every roughness, weighed: the curve and its future
const KIND = { 2: "Slopes like the last ones", 1: "Levels like the last ones", line: "A straight line" };
function future(box, alt) {
  let who = "2", what = "location", year = 2050, f; const a = choose(box, Object.entries(KIND).sort((p, q) => (p[0] === "2" ? -1 : q[0] === "2" ? 1 : 0)), who, (v) => { who = v; go(); }), b = choose(box, [["location", "Location"], ["level", `${DATA.period}-year level`]], what, (v) => { what = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, xs = DATA.years, rows = DATA.curves[who][what]; f = axisOf(W, H, [xs[0] - 1, xs.at(-1) + 1], [37, 54]); const q = rows[year - xs[0]];
    return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("fu", f, W, H, band(f, xs, rows, "f4") + dots(f) + middle(f, xs, rows, "f4") + rings(f, DATA.later)) + `<line x1="${f.X(year)}" x2="${f.X(year)}" y1="${f.Y(q[1])}" y2="${f.Y(q[2])}" stroke="var(--f1)" stroke-width="3.5"/>` + dot(f.X(year), f.Y(q[0]), "f1", 5.5)];
  });
  const out = quiet(box); key(box, [["ink", "years that the fit has seen", "dot"], ["f4", "median and 90 %", "band"], ["ink", "2023 to 2026, not in the fit (rings)"]]);
  const go = () => { p.redraw(); const q = DATA.curves[who][what][year - DATA.years[0]]; say(out, `${year}: `, [degrees(q[0])], ` (${both(q)}).`, year > LAST ? " No year after 2022 had a word in this." : ""); };
  const move = (v) => { year = clamp(v, DATA.years[0], DATA.years.at(-1)); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); a(); b();
}

// ---- made-up records whose location moves in a known way
const WAYS = [["bend", "Rest, then rise"], ["step", "A jump"], ["line", "A line"], ["rest", "Nothing"]], MODELS = [["still", "Stands still", "f3"], ["line", "Line", "f2"], ["spline", "P-spline", "f4"]];
function judge(box, alt) {
  let way = "bend", who = "spline"; const a = choose(box, WAYS, way, (v) => { way = v; go(); }), b = choose(box, MODELS.map(([k, w]) => [k, w]), who, (v) => { who = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, f = axisOf(W, H), J = DATA.judge[way], q = J[who].one;
    return [H, f.s + inBox("ju", f, W, H, band(f, YEARS, q, "f4") + J.seen.map((v, i) => dot(f.X(FIRST + i), f.Y(v), "muted", 2.8)).join("") + line(path(YEARS.map(f.X), J.true.map(f.Y)), "ink", 2, 'stroke-dasharray="6 4"') + middle(f, YEARS, q, "f4", 2.6))];
  });
  const out = quiet(box); key(box, [["muted", "one made-up record", "dot"], ["ink", "its true location (dashed)"], ["f4", "what the model says, and 90 %", "band"]]);
  const go = () => { p.redraw(); const r = DATA.judge[way]; say(out, `Over ${DATA.records} records like this one, the location is off by `, ...MODELS.flatMap(([k, w], i) => [k === who ? [`${num(r[k].off, 2)} °C`] : `${num(r[k].off, 2)} °C`, ` (${k === "spline" ? w : w.toLowerCase()})${i < 2 ? ", " : "."}`])); };
  a(); b();
}

const FIGURES = { bumps, rough, future, judge };
