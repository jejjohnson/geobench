// ---- tutorial 6.3: four pictures of the same comparison, a line-up, a gallery of bad fits, and what tests can find
const VIEW = { density: "Density", pp: "PP", qq: "QQ", level: "Return level", time: "Year by year" };
const inside = (C, i) => C.y[i] >= C.low[i] - 1e-9 && C.y[i] <= C.high[i] + 1e-9;
const band = (xs, lo, hi) => fill(area(xs, lo, hi), "f4", 0.18);

// ---- one record against its law, in the view that's asked for: the drawing, and where each dot is
function compare(id, C, view, W, H, now) {
  const n = C.y.length, all = [...C.y, C.model[0], C.model[n - 1]], lo = Math.floor(Math.min(...all) - 0.5), hi = Math.ceil(Math.max(...all) + 0.5), ticks = (a, b) => { const d = b - a > 40 ? 10 : b - a > 14 ? 5 : 2; return range(Math.ceil(a / d) * d, b, d); };
  let f, s = "", at;
  if (view === "pp") { f = frame(W, H, [0, 1], [0, 1], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, String(v)]), x: "share of the years below", y: "chance under the law" }); const xs = C.p.map(f.X); s = band(xs, C.ulow.map(f.Y), C.uhigh.map(f.Y)) + line(path([f.X(0), f.X(1)], [f.Y(0), f.Y(1)]), "f4", 1.6); at = C.u.map((v, i) => [xs[i], f.Y(v)]); }
  else if (view === "qq") { f = frame(W, H, [lo, hi], [lo, hi], { yticks: ticks(lo, hi), xticks: ticks(lo, hi - 0.03 * (hi - lo)).map((v) => [v, String(v)]), x: "what the law expects, °C", y: "what came, °C" }); const xs = C.model.map(f.X); s = band(xs, C.low.map(f.Y), C.high.map(f.Y)) + line(path([f.X(lo), f.X(hi)], [f.Y(lo), f.Y(hi)]), "f4", 1.6); at = C.y.map((v, i) => [xs[i], f.Y(v)]); }
  else if (view === "level") { const x = (p) => -Math.log(-Math.log(p)), xs = C.p.map(x), end = flat(DATA.years.at(-1)), top = Math.max(hi, Math.min(...[C.curve.at(-1) + 1, hi + 8])); f = frame(W, H, [xs[0] - 0.2, end], [lo, top], { yticks: ticks(lo, top), xticks: yearTicks(W, 500), x: "return period, years", y: "level, °C" }); s = band(xs.map(f.X), C.low.map(f.Y), C.high.map(f.Y)) + line(path(DATA.years.map((T) => f.X(flat(T))), C.curve.map(f.Y)), "f4", 2); at = C.y.map((v, i) => [f.X(xs[i]), f.Y(v)]); }
  else if (view === "time") { const a = Math.min(...C.when), b = Math.max(...C.when), mid = C.half, m = C.when.reduce((q, v) => q + v, 0) / n, k = C.when.reduce((q, v, i) => q + (v - m) * C.y[i], 0) / C.when.reduce((q, v) => q + (v - m) ** 2, 0), mean = C.y.reduce((q, v) => q + v, 0) / n; f = frame(W, H, [a - 1, b + 1], [lo, hi], { yticks: ticks(lo, hi), xticks: range(1960, 2020, 20).map((v) => [v, String(v)]), x: "year", y: "level, °C" }); s = rule(f, f.L, W - f.R, mid, "f4", 'stroke-width="1.8"') + line(path([a, b].map(f.X), [a, b].map((v) => f.Y(mean + k * (v - m)))), "f2", 1.8, 'stroke-dasharray="5 4"'); at = C.y.map((v, i) => [f.X(C.when[i]), f.Y(v)]); }
  else { const wide = hi - lo > 14 ? 2 : 1, bins = range(lo, hi - wide, wide).map((v) => [v, C.y.filter((q) => q >= v && q < v + wide).length / n / wide]), top = 1.15 * Math.max(...bins.map((b) => b[1]), ...C.dense.map((q) => Math.min(q[1], 0.45))); f = frame(W, H, [lo, hi], [0, top], { yticks: [], left: 6, xticks: ticks(lo, hi).map((v) => [v, String(v)]), x: "hottest day, °C", y: "density" }); s = bins.map(([v, h]) => `<rect x="${f.X(v) + 0.5}" y="${f.Y(h).toFixed(1)}" width="${(f.X(v + wide) - f.X(v) - 1).toFixed(1)}" height="${(f.Y(0) - f.Y(h)).toFixed(1)}" fill="var(--muted)" opacity="0.4"/>`).join("") + line(path(C.dense.map((q) => f.X(q[0])), C.dense.map((q) => f.Y(q[1]))), "f4", 2.2); at = C.y.map((v) => [f.X(v), f.Y(0) - 5]); }
  const dots = at.map(([x, y], i) => (view === "density" ? `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.Y(0) - 8}" y2="${f.Y(0)}" stroke="var(--ink)" stroke-width="1"/>` : dot(x, y, view !== "time" && !inside(C, i) ? "f1" : "ink", 3))).join("");
  return { s: f.s + inBox(id, f, W, H, s) + dots + (now >= 0 ? dot(...at[now], "f1", 6) : ""), at };
}
const nearest = (at, x, y) => at.reduce((b, q, i) => { const d = (q[0] - x) ** 2 + 0.3 * (q[1] - y) ** 2; return d < b[0] ? [d, i] : b; }, [Infinity, 0])[1];

// ---- Seville and its GEV, four ways
function views(box, alt) {
  const C = DATA.cases.nothing, n = C.y.length; let view = "qq", now = n - 1, at; const show = choose(box, Object.entries(VIEW), view, (v) => { view = v; go(); });
  const p = plot(box, alt, (W) => { const H = 330, c = compare("vi", C, view, W, H, now); at = c.at; return [H, c.s]; });
  const out = quiet(box); key(box, [["ink", "the 72 years", "dot"], ["f4", "the fitted law"], ["f4", "90 % of right laws stay in here with all their years", "band"]]);
  const go = () => { p.redraw(); say(out, `${Math.floor(C.when[now])}: `, [degrees(C.y[now])], `, rank ${count(now + 1)} of ${n}. For this rank the law expects ${degrees(C.model[now])}, and it gives a hotter year a chance of `, [`${num(100 * (1 - C.u[now]), 1)} %`], "."); };
  hover(p.svg, (x, y) => { now = nearest(at, x, y ?? 0); go(); }, () => {}); arrows(p.svg, (d) => { now = clamp(now + d, 0, n - 1); go(); }); show();
}

// ---- which one is Seville?
function lineup(box, alt) {
  const real = DATA.spot, all = [...DATA.lineup]; all.splice(real, 0, DATA.cases.nothing); let guess = -1, cells = [];
  const p = plot(box, alt, (W) => {
    const across = 3, side = (W - 16) / across, H = side * 3 + 16; cells = [];
    return [H, all.map((C, k) => { const x0 = (k % across) * (side + 8), y0 = Math.floor(k / across) * (side + 8), lo = Math.min(C.y[0], C.model[0]) - 0.4, hi = Math.max(C.y.at(-1), C.model.at(-1)) + 0.4, X = (v) => x0 + ((v - lo) / (hi - lo)) * side, Y = (v) => y0 + side - ((v - lo) / (hi - lo)) * side; cells.push([x0, y0, side]); const edge = guess < 0 ? "rule" : k === real ? "f1" : k === guess ? "f4" : "rule"; return `<rect x="${x0 + 0.5}" y="${y0 + 0.5}" width="${side - 1}" height="${side - 1}" fill="none" stroke="var(--${edge})" stroke-width="${edge === "rule" ? 1 : 2.5}"/>` + line(path([X(lo), X(hi)], [Y(lo), Y(hi)]), "f4", 1.2) + C.y.map((v, i) => dot(X(C.model[i]), Y(v), "ink", 2)).join(""); }).join("")];
  });
  const out = quiet(box), go = () => { p.redraw(); if (guess < 0) say(out, "One of these QQ plots is Seville. The other eight are made-up records from its fitted law. Tap the one that looks real."); else say(out, guess === real ? "Yes, that's Seville. " : "No, that one is made up. Seville has the red frame. ", ["If you had to guess, the fit passes."]); };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e); guess = cells.findIndex(([a, b, s]) => x >= a && x <= a + s && y >= b && y <= b + s); go(); }); go();
}

// ---- what a bad fit looks like
const CASE = { nothing: "The GEV", gumbel: "A Gumbel", normal: "A normal law", halves: "Two seasons", typo: "A typo", stuck: "A stuck needle", trend: "A trend" };
function gallery(box, alt) {
  let who = "halves", view = "qq"; const a = choose(box, Object.entries(CASE), who, (v) => { who = v; go(); }), b = choose(box, Object.entries(VIEW), view, (v) => { view = v; go(); });
  const p = plot(box, alt, (W) => [320, compare("ga", DATA.cases[who], view, W, 320, -1).s]);
  const out = quiet(box); key(box, [["ink", "years inside the band", "dot"], ["f1", "years outside", "dot"], ["f4", "the fitted law, and its 90 % band", "band"], ...[["f2", "straight line through the years (dashed)"]]]);
  const go = () => { p.redraw(); const C = DATA.cases[who], k = C.y.filter((_, i) => !inside(C, i)).length, o = DATA.odd[who]; say(out, `${CASE[who]}: `, [k ? `${count(k)} of ${C.y.length} dots outside` : "every dot inside the band"], `. 100-year level ${degrees(C.level)}. `, o.lean < 0.05 ? "The dots lean over time." : "No lean over time."); };
  a(); b();
}

// ---- how often each test finds each problem
function alarms(box, alt) {
  const TEST = [["gap", "Largest gap (KS)"], ["ends", "Ends count more (AD)"], ["top", "Hottest year"], ["lean", "Lean over time"]], ROWS = [["nothing", "nothing is wrong"], ["gumbel", "a Gumbel for heat"], ["normal", "a normal law for heat"], ["other", "15 % other hot days"], ["typo", "a typo of 10 °C"], ["stuck", "a needle stuck at 44"], ["trend", "a trend of 3 °C"]]; let test = "ends", n = "72"; const a = choose(box, TEST, test, (v) => { test = v; go(); }), b = choose(box, [["30", "30 years"], ["72", "72 years"]], n, (v) => { n = v; go(); });
  const p = plot(box, alt, (W) => { const H = 40 * ROWS.length + 44, f = frame(W, H, [0, 1.05], [0, ROWS.length], { yticks: [], left: 6, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, `${100 * v} %`]), x: "records in which it raises the alarm", y: "problem" }); return [H, f.s + upright(f, H, f.X(DATA.alarm), "ink") + ROWS.map(([k, w], i) => { const v = DATA.power[n][k][test], y = f.Y(ROWS.length - i); return `<rect x="${f.X(0)}" y="${(y + 19).toFixed(1)}" width="${(f.X(v) - f.X(0)).toFixed(1)}" height="13" fill="var(--${i ? "f4" : "muted"})" opacity="0.6"/>` + text(f.X(DATA.alarm) + 5, y + 14, `${w}: ${num(100 * v, 0)} %`, "start"); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const r = DATA.power[n], seen = ROWS.slice(1).filter(([k]) => r[k][test] > 0.5).map((q) => q[1]); say(out, `With ${n} years this test finds in at least half of the records: `, [seen.length ? seen.join(", ") : "none of the problems"], "."); }; key(box, [["ink", "5 %: false alarms that we allow (dashed)"]]); a(); b();
}

const FIGURES = { views, lineup, gallery, alarms };
