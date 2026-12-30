// ---- tutorial 4.2: a law with two numbers, what each ten times costs, and when the line is good enough
const TOP = DATA.maxima, FIRST = DATA.first, KINDS = { gumbel: "Gumbel", gev: "GEV" }, HUE = { gumbel: "f3", gev: "f4" }, middle = (k) => ["location", "scale", "shape"].map((n) => DATA[k][n][0]);
const yearsAt = (x) => 1 / -Math.expm1(-Math.exp(-x)), sayYears = (T) => (T < 10 ? num(T, 1) : count(+T.toPrecision(2)));

// ---- the staircase: what each ten times rarer costs
function steps(box, alt) {
  let kind = "gumbel"; const show = choose(box, Object.entries(KINDS), kind, (k) => { kind = k; go(); }), xs = range(-1.6, 7, 0.05), pts = ranked(TOP);
  const p = plot(box, alt, (W) => {
    const H = 340, law = middle(kind), f = frame(W, H, [-1.6, 7], [38, 54], { yticks: [38, 42, 46, 50, 54], xticks: yearTicks(W), x: "return period, years", y: "hottest day of the year, °C" });
    let s = f.s + inBox("sp", f, W, H, line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(bent(x, ...law), 20, 90)))), HUE[kind], 2.6)) + pts.filter(([x]) => x > -1.6).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 2.6)).join("");
    [10, 100].forEach((T) => { const [a, b] = [flat(T), flat(10 * T)], [u, v] = [bent(a, ...law), bent(b, ...law)]; s += `<path d="M${f.X(a)} ${f.Y(u)}H${f.X(b)}V${f.Y(v)}" fill="none" stroke="var(--f2)" stroke-width="2"/>` + text(f.X(b) - 6, f.Y(u) + 15, `+${degrees(v - u)}`, "end", "ink"); });
    return [H, s];
  });
  const out = quiet(box); key(box, [["ink", `the ${TOP.length} years`, "dot"], ["f3", "Gumbel"], ["f4", "GEV"], ["f2", "ten times rarer"]]);
  const go = () => { p.redraw(); const [a, b, c] = [10, 100, 1000].map((T) => bent(flat(T), ...middle(kind))); say(out, `${KINDS[kind]}: from 10 to 100 years `, [`+${degrees(b - a)}`], ", from 100 to 1,000 years ", [`+${degrees(c - b)}`], "."); }; show();
}

// ---- a warmer climate: how many times more often is each level passed?
function warmer(box, alt) {
  const tools = make("div", box, "tools"), by = slider(tools, "Every summer is hotter by", 0, 2, 0.05, 1, (v) => degrees(v, 2)); let at = DATA.at, f; const xs = range(42, 50, 0.05), rate = (v, [m, s, xi]) => { const z = (v - m) / s; return Math.abs(xi) < 1e-9 ? Math.exp(-z) : Math.max(1 + xi * z, 0) ** (-1 / xi); }, chance = (v, law) => -Math.expm1(-rate(v, law)), more = (v, k) => { const [m, s, xi] = middle(k); return chance(v, [m + by.value, s, xi]) / chance(v, [m, s, xi]); };
  const end = () => { const [m, s, xi] = middle("gev"); return m - s / xi; };
  const p = plot(box, alt, (W) => {
    const H = 310, L = (v) => Math.log10(clamp(v, 0.5, 1e6)); f = frame(W, H, [42, 50], [-0.04, 2], { yticks: [], left: 40, xticks: range(42, 50, 2).map((v) => [v, num(v, 0)]), x: "level, °C", y: "how many times more often it's passed" }); const px = xs.map(f.X);
    const now = end(), then = now + by.value;
    return [H, f.s + [0, 1, 2].map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, `×${10 ** v}`, "end")).join("") + inBox("wa", f, W, H, `<rect x="${f.X(now)}" y="${f.T}" width="${f.X(then) - f.X(now)}" height="${H - f.T - f.B}" fill="var(--f4)" opacity="0.18"/>` + line(path(px, xs.map((v) => f.Y(L(more(v, "gumbel"))))), "f3", 2.6) + line(path(px.filter((_, i) => xs[i] < now), xs.filter((v) => v < now).map((v) => f.Y(L(more(v, "gev"))))), "f4", 2.6) + `<line x1="${f.X(at)}" x2="${f.X(at)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`)];
  });
  const out = quiet(box); key(box, [["f3", "Gumbel"], ["f4", "GEV"], ["f4", "impossible before, possible now (GEV)", "band"]]);
  const go = () => { by.put(); p.redraw(); const now = end(), g = at < now ? [`${num(more(at, "gev"), 1)} times`] : at < now + by.value ? ["no longer impossible"] : ["still impossible"]; say(out, `${degrees(at)} is passed `, [`${num(more(at, "gumbel"), 1)} times`], " as often if you ask the Gumbel. If you ask the GEV: ", g, "."); };
  by.input.oninput = go; hover(p.svg, (x) => { at = clamp(f.back(x), 42, 50); go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + 0.1 * d, 42, 50); go(); }); go();
}

// ---- the level after each year of the record
function growing(box, alt) {
  const G = DATA.growing, from = FIRST + DATA.from - 1, years = G.gev.map((_, i) => from + i); let i = years.length - 1, f;
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [from, FIRST + TOP.length - 1], [43, 55], { yticks: [44, 46, 48, 50, 52, 54], xticks: decades(from, FIRST + TOP.length - 1, W), x: "last year of the record", y: `${DATA.period}-year level, °C` }); const px = years.map(f.X); let s = f.s;
    for (const k of ["gev", "gumbel"]) { const at = (j) => G[k].map((b) => f.Y(clamp(b[j], 30, 70))); s += inBox("gr" + k, f, W, H, fill(area(px, at(1), at(2)), HUE[k], 0.22) + line(path(px, at(0)), HUE[k], 2.4)); }
    return [H, s + TOP.map((v, j) => (FIRST + j >= from && v > 43 ? dot(f.X(FIRST + j), f.Y(v), "ink", 2.4) : "")).join("") + `<line x1="${f.X(years[i])}" x2="${f.X(years[i])}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["f3", "Gumbel, with 90 %"], ["f4", "GEV, with 90 %"], ["ink", "years above 43 °C", "dot"]]);
  const go = () => { p.redraw(); say(out, `With the years up to ${years[i]}: Gumbel `, [degrees(G.gumbel[i][0])], ` (${both(G.gumbel[i])}), GEV `, [degrees(G.gev[i][0])], ` (${both(G.gev[i])}).`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - from, 0, years.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, years.length - 1); go(); }); go();
}

// ---- the twelve months: is there one with a straight line?
function months(box, alt) {
  let m = 11, f; const M = DATA.months, xs = range(-1.6, flat(200), 0.05);
  const p = plot(box, alt, (W) => {
    const H = 230; f = frame(W, H, [-0.5, 11.5], [-0.55, 0.15], { yticks: [-0.4, -0.2, 0], digits: 1, xticks: MONTHS.map((n, j) => [j, W < 480 ? n[0] : n]), x: "month", y: "shape ξ" });
    return [H, `<rect x="${f.X(m - 0.5)}" y="${f.T}" width="${f.X(1) - f.X(0)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.18"/>` + f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--f3)" stroke-width="2"/>` + M.map(({ shape: b }, j) => `<line x1="${f.X(j)}" x2="${f.X(j)}" y1="${f.Y(b[1])}" y2="${f.Y(b[2])}" stroke="var(--f4)" stroke-width="3" stroke-linecap="round"/>` + dot(f.X(j), f.Y(b[0]), "f4", 4.5)).join("")];
  });
  const q = plot(box, alt, (W) => {
    const H = 280, one = M[m], ends = [Math.floor(one.maxima[0] - 1), Math.ceil(bent(flat(200), ...one.gumbel))], g = frame(W, H, [-1.6, flat(200)], ends, { yticks: range(Math.ceil(ends[0] / 5) * 5, ends[1], 5), xticks: yearTicks(W, 100), x: "return period, years", y: `hottest day of ${MONTHS[m]}, °C` }), px = xs.map(g.X);
    return [H, g.s + inBox("mo", g, W, H, ["gumbel", "gev"].map((k) => line(path(px, xs.map((x) => g.Y(bent(x, ...one[k])))), HUE[k], 2.4)).join("")) + ranked(one.maxima).filter(([x, y]) => x > -1.6 && y > ends[0]).map(([x, y]) => dot(g.X(x), g.Y(y), "ink", 2.6)).join("")];
  });
  const out = quiet(box); key(box, [["f3", "Gumbel"], ["f4", "GEV, with 90 %"], ["ink", "the years", "dot"]]);
  const go = () => { p.redraw(); q.redraw(); const o = M[m]; say(out, `${MONTHS[m]}: ξ = `, [num(o.shape[0], 2)], ` (${both(o.shape, 2)}). Once in ${DATA.period} years: Gumbel ${degrees(o.levels.gumbel)}, GEV ${degrees(o.levels.gev)}. The hottest so far: ${degrees(o.maxima.at(-1))}.`); };
  hover(p.svg, (x) => { m = clamp(Math.round(f.back(x)), 0, 11); go(); }, () => {}); arrows(p.svg, (d) => { m = clamp(m + d, 0, 11); go(); }); go();
}

// ---- the largest of n normal values: the exact law, the closest line and the closest GEV
function normal(box, alt) {
  let n = "365"; const N = DATA.normals, show = choose(box, N.map((r) => [String(r.n), count(r.n)]), n, (v) => { n = v; go(); }), xs = DATA.paper;
  const p = plot(box, alt, (W) => {
    const H = 310, r = N.find((q) => String(q.n) === n), f = frame(W, H, [-1.6, 5], [-2, 5.2], { yticks: range(-2, 5, 1), xticks: yearTicks(W, 100), x: "return period, blocks", y: "largest value, in units of σ" }), px = xs.map(f.X);
    return [H, f.s + inBox("no", f, W, H, line(path(px, xs.map((x) => f.Y(x))), "f3", 2.4) + line(path(px, xs.map((x) => f.Y(bent(x, ...r.gev)))), "f4", 5, 'opacity="0.45"') + line(path(px, r.exact.map(f.Y)), "ink", 1.6))];
  });
  const out = quiet(box); key(box, [["ink", "largest of n normal values, exact"], ["f3", "closest Gumbel"], ["f4", "closest GEV"]]);
  const go = () => { p.redraw(); const r = N.find((q) => String(q.n) === n), l = r.levels[DATA.period]; say(out, `The largest of ${count(r.n)} normal values: the closest GEV has `, [`ξ = ${num(r.shape, 2)}`], `. At ${DATA.period} blocks the closest Gumbel is `, [`${num(l.gumbel - l.exact, 2)} σ`], " too high, and the closest GEV is ", [`${num(Math.abs(l.gev - l.exact), 2)} σ`], " off."); }; show();
}

// ---- which law gets closer to the true level?
function trade(box, alt) {
  let j = 2; const R = DATA.trade, show = choose(box, R.map((r, i) => [String(i), `ξ = ${num(r.shape, r.shape ? 2 : 0)}`]), String(j), (v) => { j = +v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, rows = R[j].rows, X = (n) => Math.log(n), f = frame(W, H, [Math.log(9), Math.log(165)], [0, 4.6], { yticks: [0, 1, 2, 3, 4], xticks: rows.map((r) => [X(r.years), String(r.years)]), x: "length of the record, years", y: `typical error of the ${DATA.period}-year level, °C` }), px = rows.map((r) => f.X(X(r.years)));
    return [H, f.s + ["gumbel", "gev"].map((k) => line(path(px, rows.map((r) => f.Y(Math.abs(r[k].bias)))), HUE[k], 1.6, 'stroke-dasharray="4 4"') + line(path(px, rows.map((r) => f.Y(r[k].rmse))), HUE[k], 2.6) + rows.map((r, i) => dot(px[i], f.Y(r[k].rmse), HUE[k], 3.6)).join("")).join("")];
  });
  const out = quiet(box); key(box, [["f3", "Gumbel"], ["f4", "GEV"], ["muted", "dashed: the part that is always wrong in the same direction"]]);
  const go = () => { p.redraw(); const r = R[j], better = r.rows.filter((q) => q.gumbel.rmse < q.gev.rmse).map((q) => q.years); say(out, `True shape ${num(r.shape, r.shape ? 2 : 0)}: `, better.length === r.rows.length ? ["the Gumbel is closer"] : better.length ? ["the Gumbel is closer"] : ["the GEV is closer"], better.length && better.length < r.rows.length ? ` up to ${better.at(-1)} years, and the GEV after that.` : " for every length.", ` With ${r.rows[4].years} years the Gumbel is ${degrees(Math.abs(r.rows[4].gumbel.bias))} too ${r.rows[4].gumbel.bias > 0 ? "high" : "low"} on average.`); }; show();
}

const FIGURES = { steps, warmer, growing, months, normal, trade };
