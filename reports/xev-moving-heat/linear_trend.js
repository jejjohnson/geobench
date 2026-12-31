// ---- tutorial 8.1: a line for the location
const ORIGIN = DATA.origin, PAGE = DATA.priors.page, [MID] = PAGE.middle, [SLOPE] = PAGE.slope, [WIDTH] = PAGE.scale, [BEND] = PAGE.shape, on = (t, b = SLOPE, m = MID) => m + (b * (t - ORIGIN)) / 10;

function record(box, alt) {
  yearly(box, alt, (i) => [`${FIRST + i}: `, [degrees(TOP[i])], `. The line says ${degrees(on(FIRST + i))} for the location of that year, so this is `, [`${num(Math.abs(TOP[i] - on(FIRST + i)), 1)} °C ${TOP[i] < on(FIRST + i) ? "below" : "above"} it`], "."]);
}

// ---- two dials
function dial(box, alt) {
  const nats = (m, b) => TOP.reduce((t, v, i) => t + logDensity(v, on(FIRST + i, b, m), WIDTH, BEND), 0), grid = range(-0.2, 0.6, 0.01), top = Math.max(...range(41, 42.6, 0.02).flatMap((m) => grid.map((b) => nats(m, b)))), high = levelOf(DATA.period, 0, WIDTH, BEND);
  const tools = make("div", box, "tools"), a = slider(tools, "Slope β", -0.6, 1, 0.01, 0, (v) => `${signed(v, 2)} °C in ten years`), c = slider(tools, "Location in the middle, μ₀", 40, 43.5, 0.05, 41.2, (v) => degrees(v, 2));
  const g = make("div", tools, "group"), put = (b, m) => () => { a.value = b; c.value = m; go(); }; button(g, "Show the fit", put(SLOPE, MID)); button(g, "Stand still", put(0, DATA.priors.still.middle[0]));
  const p = plot(box, alt, (W) => {
    const H = 320, f = frame(W, H, [FIRST - 1, LAST + 1], [37, 50], { yticks: [38, 40, 42, 44, 46, 48], xticks: yearAxis(FIRST, LAST, W), x: "year", y: "hottest day of the year, °C" }), ends = [FIRST, LAST], run = (up) => path(ends.map(f.X), ends.map((t) => f.Y(on(t, a.value, c.value) + up)));
    return [H, f.s + inBox("di", f, W, H, line(run(0), "f4", 2.4) + line(run(high), "f1", 2, 'stroke-dasharray="6 4"') + dots(f))];
  });
  const out = quiet(box); key(box, [["ink", "the hottest day of each year", "dot"], ["f4", "the location"], ["f1", `the ${DATA.period}-year level (dashed)`]]);
  const go = () => { a.put(); c.put(); p.redraw(); const lost = top - nats(c.value, a.value); say(out, `From ${FIRST} to ${LAST} the law moves by `, [`${signed((a.value * (LAST - FIRST)) / 10)} °C`], ". ", Number.isFinite(lost) ? (lost < 0.05 ? "No line explains the years better." : `The best line explains the years better by ${num(lost)} nats.`) : "It rules out a year that happened."); };
  a.input.oninput = c.input.oninput = go; go();
}

// ---- the prior on the slope, the record, and both
const WIDE = [["stubborn", 0.05], ["tight", 0.2], ["page", 0.5], ["wide", 2]].map(([k]) => [k, `± ${DATA.priors[k].sd}`]);
function belief(box, alt) {
  let who = "page"; const xs = DATA.said.slopes, h = xs[1] - xs[0], tidy = (w) => { const all = w.reduce((x, y) => x + y, 0) * h; return w.map((v) => v / all); }, show = choose(box, WIDE, who, (v) => { who = v; go(); });
  const p = plot(box, alt, (W) => {
    const sd = DATA.priors[who].sd, prior = xs.map((x) => Math.exp(-0.5 * (x / sd) ** 2) / sd / 2.5066), said = tidy(DATA.said.dense), after = tidy(said.map((v, i) => v * prior[i])), H = 290, f = frame(W, H, [xs[0], xs.at(-1)], [0, 1.1 * Math.max(...after, ...prior)], { yticks: [], left: 6, xticks: [-0.2, 0, 0.2, 0.4, 0.6].map((v) => [v, num(v, v ? 1 : 0)]), x: "slope β, °C in ten years", y: "how much belief" }), d = (w) => path(xs.map(f.X), w.map(f.Y));
    return [H, f.s + upright(f, H, f.X(0), "muted", "") + inBox("be", f, W, H, fill(area(xs.map(f.X), xs.map(() => f.Y(0)), after.map(f.Y)), "f4", 0.3) + line(d(after), "f4", 2.4) + line(d(prior), "f2", 2) + line(d(said), "ink", 2, 'stroke-dasharray="5 4"'))];
  });
  const out = quiet(box); key(box, [["f2", "the prior"], ["ink", "the record alone (dashed)"], ["f4", "both: the posterior", "band"]]);
  const go = () => { p.redraw(); const q = DATA.priors[who], z = q.level["2072"]; say(out, "The slope is ", [`${num(q.slope[0], 2)} °C in ten years`], ` (${both(q.slope, 2)}), and it's above zero with a chance of ${num(100 * q.up, 0)} %. The ${DATA.period}-year level of 2072 would be `, [degrees(z[0])], ` (${both(z)}).`); };
  show();
}

// ---- the level of each year, with a law that moves and one that doesn't
function levels(box, alt) {
  let T = String(DATA.period), who = "moves", year = LAST, f; const a = choose(box, [["moves", "The law moves"], ["stands", "It stands still"]], who, (v) => { who = v; go(); }), b = choose(box, Object.keys(DATA.moves.periods).reverse().map((k) => [k, k === "2" ? "Typical year" : `${k}-year level`]), T, (v) => { T = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, xs = DATA.moves.years, rows = DATA[who].periods[T]; f = frame(W, H, [xs[0] - 1, xs.at(-1) + 1], [38, 51], { yticks: [38, 40, 42, 44, 46, 48, 50], xticks: yearAxis(xs[0], xs.at(-1), W), x: "year", y: "hottest day of the year, °C" }); const q = rows[year - xs[0]];
    return [H, beyond(f, W, H, LAST + 0.5, "the line goes on") + f.s + inBox("le", f, W, H, band(f, xs, rows, "f4") + middle(f, xs, rows, "f4") + dots(f) + rings(f, DATA.later)) + `<line x1="${f.X(year)}" x2="${f.X(year)}" y1="${f.Y(q[1])}" y2="${f.Y(q[2])}" stroke="var(--f1)" stroke-width="3.5"/>` + dot(f.X(year), f.Y(q[0]), "f1", 5.5)];
  });
  const out = quiet(box); key(box, [["ink", "years that the fit has seen", "dot"], ["f4", "the level of that year's climate, and 90 %", "band"], ["ink", "2023 to 2026, not in the fit (rings)"]]);
  const go = () => { p.redraw(); const q = DATA[who].periods[T][year - DATA.moves.years[0]]; say(out, `In the climate of ${year}, one year in ${T} is hotter than `, [degrees(q[0])], ` (${both(q)}).`); };
  const move = (v) => { year = clamp(v, DATA.moves.years[0], DATA.moves.years.at(-1)); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); a(); b();
}

// ---- made-up records: when does a slope show?
const STEEP = [[0, "muted"], [0.1, "f3"], [0.2, "f4"], [0.4, "f1"]];
function judge(box, alt) {
  const rows = (b) => DATA.judge.filter((r) => r.slope === b), long = rows(0).map((r) => r.years), tools = make("div", box, "tools"), n = slider(tools, "Length of the record", 0, long.length - 1, 1, 1, (v) => `${long[v]} years`);
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [18, 102], [0, 104], { yticks: [0, 25, 50, 75, 100], xticks: long.map((v) => [v, String(v)]), x: "length of the record, years", y: "share of the records that show the slope, %" });
    return [H, f.s + upright(f, H, f.X(long[n.value]), "muted") + STEEP.map(([b, c]) => { const q = rows(b).map((r) => 100 * r.shows); return line(path(long.map(f.X), q.map(f.Y)), c, 2.2) + long.map((v, i) => dot(f.X(v), f.Y(q[i]), c, i === n.value ? 5.5 : 3)).join(""); }).join("")];
  });
  const out = quiet(box); key(box, STEEP.map(([b, c]) => [c, b ? `${b} °C in ten years` : "no slope at all"]));
  const go = () => { n.put(); p.redraw(); const q = rows(0.2)[n.value]; say(out, `With ${q.years} years, a slope of 0.2 °C in ten years shows in `, [`${num(100 * q.shows, 0)} %`], ` of the records. The 90 % range of the slope is ${num(q.width, 2)} °C wide.`); };
  n.input.oninput = go; go();
}

// ---- standing in each year and scoring the next
function ahead(box, alt) {
  const A = DATA.ahead, each = A.moves.map((v, i) => v - A.stands[i]), sum = each.reduce((s, v) => [...s, (s.at(-1) ?? 0) + v], []); let n = each.length - 1, f;
  const p = plot(box, alt, (W) => {
    const H = 260, lim = Math.ceil(Math.max(...sum.map(Math.abs), 2)); f = frame(W, H, [A.years[0] - 1, A.years.at(-1) + 1], [-lim, lim], { yticks: range(-lim, lim, lim > 3 ? 2 : 1), xticks: range(1980, 2020, 10).map((v) => [v, String(v)]), x: "year that was predicted", y: "lead of the moving law, nats" });
    return [H, f.s + rule(f, f.L, W - f.R, 0, "ink", "") + each.map((v, i) => `<line x1="${f.X(A.years[i])}" x2="${f.X(A.years[i])}" y1="${f.Y(0)}" y2="${f.Y(v)}" stroke="var(--${v < 0 ? "f1" : "f4"})" stroke-width="${W < 480 ? 4 : 7}" opacity="0.45"/>`).join("") + line(path(A.years.map(f.X), sum.map(f.Y)), "ink", 2.2) + dot(f.X(A.years[n]), f.Y(sum[n]), "f1", 5.5)];
  });
  const out = quiet(box); key(box, [["ink", "everything so far"], ["f4", "this year went to the moving law", "band"], ["f1", "this year went to the one that stands still", "band"]]);
  const go = () => { p.redraw(); say(out, `${A.years[n]}: the moving law did `, [`${num(Math.abs(each[n]), 2)} nats ${each[n] < 0 ? "worse" : "better"}`], `. Since ${A.years[0]} it's ${sum[n] < 0 ? "behind" : "ahead"} by ${num(Math.abs(sum[n]), 1)}.`); };
  const move = (v) => { n = clamp(v, 0, each.length - 1); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x)) - A.years[0]), () => {}); arrows(p.svg, (d) => move(n + d)); go();
}

const FIGURES = { record, dial, belief, levels, judge, ahead };
