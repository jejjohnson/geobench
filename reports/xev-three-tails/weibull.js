// ---- tutorial 4.4: a tail that ends, and how little a record knows about the end
const TOP = DATA.maxima, FIRST = DATA.first, HOT = Math.max(...TOP), END = DATA.law[0] - DATA.law[1] / DATA.law[2], pts = ranked(TOP), open = (v) => (v === null ? "none" : degrees(v)), span = (b) => (b[2] === null ? `from ${degrees(b[1])} to no ceiling` : `${both(b)}`);
const longYears = (T) => (T < 10 ? num(T, 1) : T < 1e6 ? count(+T.toPrecision(2)) : "a million");

// ---- the curve and its ceiling, up to a million years
function approach(box, alt) {
  const { paper, levels } = DATA.curve; let i = flat(100), f;
  const at = (j) => { const k = clamp((i - paper[0]) / (paper[1] - paper[0]), 0, paper.length - 1.001), a = Math.floor(k); return levels[a][j] + (k - a) * (levels[a + 1][j] - levels[a][j]); };
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [-1.6, paper.at(-1)], [38, 56], { yticks: [40, 44, 48, 52, 56], xticks: [2, 100, 10000].map((T) => [flat(T), count(T)]).concat(W > 480 ? [[flat(1e6), "1 million"]] : []), x: "return period, years", y: "hottest day of the year, °C" }); const px = paper.map(f.X), Y = (v) => f.Y(clamp(v, 30, 70)), seen = f.X(flat(TOP.length));
    return [H, `<rect x="${seen}" y="${f.T}" width="${W - f.R - seen}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + inBox("ap", f, W, H, fill(area(px, levels.map((b) => Y(b[1])), levels.map((b) => Y(b[2]))), "f4", 0.2) + line(path(px, levels.map((b) => Y(b[0]))), "f4", 2.6)) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(END)}" y2="${f.Y(END)}" stroke="var(--f2)" stroke-width="1.8" stroke-dasharray="5 4"/>` + text(f.L + 4, f.Y(END) - 6, `ceiling, ${degrees(END)}`, "start", "ink") + pts.filter(([x]) => x > -1.6).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 2.6)).join("") + `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["ink", `the ${TOP.length} years`, "dot"], ["f4", "level, with 90 %"], ["f2", "ceiling of the middle law (dashed)"]]);
  const go = () => { p.redraw(); const T = 1 / -Math.expm1(-Math.exp(-i)); say(out, `Once in ${longYears(T)} years: `, [degrees(at(0))], ` (${num(at(1), 1)} to ${num(at(2), 1)}). That's `, [degrees(END - at(0))], " below the ceiling."); };
  hover(p.svg, (x) => { i = clamp(f.back(x), 0, paper.at(-1)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 0.2 * d, 0, paper.at(-1)); go(); }); go();
}

// ---- the ceiling after each year
function growing(box, alt) {
  const G = DATA.growing, from = FIRST + DATA.from - 1, years = G.map((_, j) => from + j), LAST = years.at(-1), HIGH = 57; let i = 1994 - from, f;
  const p = plot(box, alt, (W) => {
    const H = 340, start = FIRST + 24; f = frame(W, H, [start, LAST + 0.5], [42, HIGH], { yticks: [42, 44, 46, 48, 50, 52, 54, 56], xticks: decades(start, LAST, W), x: "last year of the record", y: "°C" }); const js = years.map((_, j) => j).filter((j) => years[j] >= start), px = js.map((j) => f.X(years[j])), Y = (v) => f.Y(v === null ? HIGH + 2 : Math.min(v, HIGH + 2)), low = [];
    TOP.forEach((v, j) => { if (FIRST + j >= start && v > 42) low.push(dot(f.X(FIRST + j), f.Y(v), FIRST + j === years[i] + 1 ? "f1" : "ink", FIRST + j === years[i] + 1 ? 5 : 2.6)); });
    return [H, f.s + inBox("gc", f, W, H, fill(area(px, js.map((j) => Y(G[j].ceiling[1])), js.map((j) => Y(G[j].ceiling[2]))), "f4", 0.2) + line(path(px, js.map((j) => Y(G[j].ceiling[0]))), "f4", 2.2) + line(path(px, js.map((j) => Y(G[j].best))), "f2", 2.2)) + low.join("") + `<line x1="${f.X(years[i])}" x2="${f.X(years[i])}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["f2", "ceiling of the most likely law"], ["f4", "posterior of the ceiling, with 90 %"], ["ink", "years above 42 °C", "dot"], ["f1", "the next year", "dot"]]);
  const go = () => { p.redraw(); const y = years[i], next = TOP[y + 1 - FIRST]; say(out, `With the years up to ${y} the most likely ceiling is `, [open(G[i].best)], `, and the posterior goes ${span(G[i].ceiling)}. `, next === undefined ? "" : `The next year has ${degrees(next)}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - from, 24 - DATA.from + 1, years.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 24 - DATA.from + 1, years.length - 1); go(); }); go();
}

// ---- pretend that the ceiling is known
function cap(box, alt) {
  const K = DATA.known, tools = make("div", box, "tools"), pick = slider(tools, "Suppose the ceiling is", 0, K.length - 1, 1, Math.max(K.findIndex((k) => k.cap >= 49.4), 0), (j) => degrees(K[j].cap)), xs = range(-1.6, flat(10000), 0.05), top = Math.max(...K.map((k) => k.evidence));
  const p = plot(box, alt, (W) => {
    const H = 320, k = K[pick.value], f = frame(W, H, [-1.6, flat(10000) + 0.5], [38, 60.5], { yticks: [40, 45, 50, 55, 60], xticks: yearTicks(W, 10000), x: "return period, years", y: "hottest day of the year, °C" }), px = xs.map(f.X), a = f.X(flat(DATA.period));
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k.cap)}" y2="${f.Y(k.cap)}" stroke="var(--f2)" stroke-width="2" stroke-dasharray="5 4"/>` + line(path(px, xs.map((x) => f.Y(bent(x, ...k.best)))), "f4", 2.6) + pts.filter(([x]) => x > -1.6).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 2.6)).join("") + `<line x1="${a}" x2="${a}" y1="${f.Y(k.level[1])}" y2="${f.Y(k.level[2])}" stroke="var(--f1)" stroke-width="4" stroke-linecap="round"/>` + dot(a, f.Y(k.level[0]), "f1", 5)];
  });
  const out = quiet(box); key(box, [["ink", `the ${TOP.length} years`, "dot"], ["f2", "the ceiling (dashed)"], ["f4", "best law below it"], ["f1", `${DATA.period}-year level, with 90 %`, "dot"]]);
  const go = () => { pick.put(); p.redraw(); const k = K[pick.value], r = Math.exp(top - k.evidence); say(out, `${DATA.period}-year level: `, [degrees(k.level[0])], ` (${both(k.level)}). `, r < 1.15 ? "No other ceiling explains the record better." : `The best ceiling explains the record ${num(r, r < 10 ? 1 : 0)} times better.`); };
  pick.input.oninput = go; go();
}

// ---- made-up records with a known ceiling
function made(box, alt) {
  const M = DATA.made, R = M.rows; let n = String(TOP.length); const show = choose(box, R.map((r) => [String(r.years), `${count(r.years)} years`]), n, (v) => { n = v; go(); }), HIGH = 58;
  const p = plot(box, alt, (W) => {
    const H = 340, r = R.find((q) => String(q.years) === n), f = frame(W, H, [-1, r.records.length], [43, HIGH], { yticks: [44, 48, 52, 56], xticks: [], x: "made-up records, sorted", y: "ceiling, °C" }), top = (v) => f.Y(v === null ? HIGH : Math.min(v, HIGH));
    return [H, f.s + r.records.map((q, i) => `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${top(q.said[1])}" y2="${top(q.said[2])}" stroke="var(--f4)" stroke-width="${W < 480 ? 2 : 4}" opacity="0.45"/>` + (q.best !== null && q.best < HIGH ? dot(f.X(i), f.Y(q.best), "f2", 2.6) : "")).join("") + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(M.truth)}" y2="${f.Y(M.truth)}" stroke="var(--ink)" stroke-width="1.8" stroke-dasharray="5 4"/>`];
  });
  const out = quiet(box); key(box, [["ink", `true ceiling, ${degrees(M.truth)} (dashed)`], ["f2", "ceiling of the most likely law", "dot"], ["f4", "posterior range, 90 %"]]);
  const go = () => { p.redraw(); const r = R.find((q) => String(q.years) === n); say(out, `With ${count(r.years)} years the most likely ceiling is too low in `, [`${num(100 * r.low, 0)} %`], " of the records, and the next ", `${DATA.after} years pass it in `, [`${num(100 * r.passed, 0)} %`], ". The range holds the truth in ", [`${num(100 * r.inside, 0)} %`], "."); }; show();
}

const FIGURES = { approach, growing, cap, made };
