// ---- how many children: an exponential kernel f3, a power law f4, the prior f1; the record in ink
const lg = Math.log10, HUE = { exponential: "f3", power: "f4" }, KERNEL = { exponential: "Exponential", power: "Power law" }, KNOWN = Object.fromEntries(Object.keys(DATA.priors.flat).map((d) => [d, +d === DATA.days ? "The year" : d % 31 ? `${d} days` : { 1: "A month", 2: "Two months", 3: "Three months" }[d / 31] ?? `${d / 31} months`])), FIRST = +Object.keys(KNOWN)[0];
const MOST = DATA.most, LG = (n) => { let s = 0; for (let k = 2; k < n; k++) s += Math.log(k); return s; }, beta = ([a, b]) => (n) => (n < 1 ? Math.exp(LG(a + b) - LG(a) - LG(b)) * n ** (a - 1) * (1 - n) ** (b - 1) : 0);   // whole a and b
const rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const edge = (f, H) => line(`M${f.X(1).toFixed(1)} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"'), span = ([m, a, b], d = 2) => `${num(m, d)} (${num(a, d)} to ${num(b, d)})`;

// ---- a prior, and what the record makes of it
function prior(box, alt) {
  const LAWS = { flat: beta(DATA.laws.flat), few: beta(DATA.laws.few), open: (n) => (Math.sqrt(2 / Math.PI) / DATA.laws.open) * Math.exp(-0.5 * (n / DATA.laws.open) ** 2) }; let law = "flat", end = FIRST, show = false;
  const one = choose(box, [["flat", "Flat"], ["few", "Few children"], ["open", "Above 1 too"]], law, (k) => { law = k; if (show) go(); }), other = choose(box, [[0, "Nothing yet"], ...Object.entries(KNOWN).map(([k, w]) => [+k, w])], FIRST, (k) => { end = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 280, bars = end ? DATA.priors[law][end].bars : [], top = end ? Math.max(3, 1.1 * Math.max(...bars)) : 3, f = frame(W, H, [0, MOST], [0, top], { yticks: [], left: 12, xticks: [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5].filter((v) => v <= MOST).map((v) => [v, v]), x: "children of a quake", y: "how plausible" }), ns = range(0, MOST, 0.005), step = MOST / Math.max(bars.length, 1); let s = f.s + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "rule", 1);
    bars.forEach((v, i) => { if (v) s += `<rect x="${f.X(i * step).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${(f.X(step) - f.X(0) - 0.6).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f3)" opacity="0.7"/>`; }); return [H, s + edge(f, H) + line(path(ns.map(f.X), ns.map((n) => f.Y(LAWS[law](n)))), "f1", 2.2)];
  });
  const out = quiet(box); key(box, [["f1", "before the record"], ["f3", "after it", "band"], ["ink", "1: a family never ends"]]); const go = () => { p.redraw(); if (!end) return say(out, { flat: "Any number between 0 and 1, all equally plausible.", few: "Somebody who doesn't believe much in triggering: a quarter of a child.", open: "No limit at 1: a third of it is above." }[law]); const q = DATA.priors[law][end]; say(out, `${q.quakes} quakes: `, [span(q.children)], " children", law === "open" ? `. The chance that it's above 1 is ${q.above < 0.005 ? "nearly zero" : num(100 * q.above, 0) + " %"}.` : "."); }; one(); show = true; other();
}

// ---- from children to the size of a family
function family(box, alt) {
  let end = FIRST, show = false; const pick = choose(box, Object.entries(KNOWN).map(([k, w]) => [+k, w]), FIRST, (k) => { end = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [0.5, 1], [0, 3], { yticks: [], top: 28, left: 40, xticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, v]), x: "children of a quake", y: "quakes in a family, on average" }), size = (n) => f.Y(Math.min(3, -lg(1 - n))), ns = range(0.5, 0.999, 0.001), [m, a, b] = DATA.priors.flat[end].children, foot = f.Y(0);
    let s = f.s + rows(f, W, [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"]]); s += `<rect x="${f.X(a).toFixed(1)}" y="${size(b).toFixed(1)}" width="${(f.X(b) - f.X(a)).toFixed(1)}" height="${(foot - size(b)).toFixed(1)}" fill="var(--f3)" opacity="0.14"/><rect x="${f.L}" y="${size(b).toFixed(1)}" width="${(f.X(b) - f.L).toFixed(1)}" height="${(size(a) - size(b)).toFixed(1)}" fill="var(--f3)" opacity="0.22"/>`;
    return [H, s + line(path(ns.map(f.X), ns.map(size)), "ink", 2) + line(`M${f.X(m).toFixed(1)} ${foot}V${size(m).toFixed(1)}H${f.L}`, "f3", 1.6, 'stroke-dasharray="4 3"') + dot(f.X(m), size(m), "f3", 5)];
  });
  const out = quiet(box), whole = (v) => count(v); const go = () => { p.redraw(); const q = DATA.priors.flat[end], [m, a, b] = q.family; say(out, `${span(q.children)} children, so a family has `, [`${whole(m)} quakes (${whole(a)} to ${whole(b)})`], "."); }; show = true; pick();
}

// ---- day after day
function growing(box, alt) {
  const D = DATA.daily, day = (i) => D.first + i, N = D.exponential.middle.length; let spot = null, f;
  const p = plot(box, alt, (W) => {
    const H = 310, B = 50; f = frame(W, H, [day(0), day(N - 1)], [0.6, 1], { yticks: [0.6, 0.7, 0.8, 0.9, 1], digits: 1, top: 28, left: 30, bottom: B, xticks: [], x: " ", y: "children of a quake within a year" }); const xs = range(0, N - 1, 1).map((i) => f.X(day(i))); let s = f.s + sticks(TIMES.filter((t) => t >= day(0) && t < day(N - 1)).map(f.X), H - B + 6, H - B + 20, "ink", 1, 0.5); for (const [t, w] of everyMonths(W > 560 ? 1 : 2)) if (t > day(0)) s += text(f.X(t), H - 8, w);
    for (const k of ["power", "exponential"]) s += fill(area(xs, D[k].low.map(f.Y), D[k].high.map(f.Y)), HUE[k], 0.2) + line(path(xs, D[k].middle.map(f.Y)), HUE[k], 2.2); if (spot !== null) s += line(`M${xs[spot].toFixed(1)} ${H - B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "power law"], ["f3", "exponential"], ["ink", "a quake"]]); const at3 = (k, i) => span([D[k].middle[i], D[k].low[i], D[k].high[i]]), go = () => { p.redraw(); const i = spot ?? N - 1; say(out, `${dayWords(day(i))}: exponential `, [at3("exponential", i)], ", power law ", [at3("power", i)], "."); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)) - D.first, 0, N - 1); go(); }, () => { spot = null; go(); }); go();
}

// ---- the next seven days, fitted again each morning
function week(box, alt) {
  let which = "power", how = "draws", show = false, spot = null, f; const D = DATA.daily, one = choose(box, Object.entries(KERNEL), which, (k) => { which = k; if (show) go(); }), other = choose(box, [["draws", "All the draws"], ["best", "Only the peak"]], how, (k) => { how = k; if (show) go(); }), up = (v) => lg(v + 1), day = (i) => D.first + i, N = D.came.length;
  const p = plot(box, alt, (W) => {
    const M = D[which][how], H = 300; f = frame(W, H, [day(0), day(N - 1)], [0, 3], { yticks: [], left: 38, xticks: [], x: " ", y: "quakes in the next 7 days" }); const xs = D.came.map((_, i) => f.X(day(i))), Y = (v) => f.Y(up(v)); let s = f.s + rows(f, W, [[0, "0"], [up(10), "10"], [up(100), "100"]]); for (const [t, w] of everyMonths(W > 560 ? 1 : 2)) if (t > day(0)) s += text(f.X(t), H - 16, w);
    s += fill(area(xs, M.low.map(Y), M.high.map(Y)), HUE[which], 0.22) + line(path(xs, M.middle.map(Y)), HUE[which], 2) + D.came.map((v, i) => `<circle cx="${xs[i].toFixed(1)}" cy="${Y(v).toFixed(1)}" r="1.7" fill="var(--ink)"/>`).join(""); if (spot !== null) s += line(`M${xs[spot].toFixed(1)} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "what came", "dot"], ["f4", "power law"], ["f3", "exponential"]]); const go = () => { p.redraw(); const M = D[which][how]; if (spot === null) { const inside = D.came.filter((v, i) => v >= M.low[i] && v <= M.high[i]).length; say(out, "The count is inside the 90 % range on ", [`${num((100 * inside) / N, 0)} % of the days`], ". Touch the plot to read a day."); } else say(out, `Week after ${dayWords(day(spot))}: ${num(M.middle[spot], 0)} (${num(M.low[spot], 0)} to ${num(M.high[spot], 0)}), and `, [`${D.came[spot]} came`], "."); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)) - D.first, 0, N - 1); go(); }, () => { spot = null; go(); }); one(); show = true; other();
}

// ---- the smallest quake that counts
function smallest(box, alt) {
  const M = DATA.magnitudes, p = plot(box, alt, (W) => {
    const H = 270, n = M.length, f = frame(W, H, [-0.5, n - 0.5], [0.5, 1], { yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], digits: 1, top: 28, left: 30, bottom: 48, xticks: [], x: "smallest magnitude, and how many quakes", y: "children of a quake within a year" }); let s = f.s;
    M.forEach((m, i) => { s += text(f.X(i), H - 32, num(m.magnitude, 1)) + text(f.X(i), H - 18, count(m.quakes)); [["exponential", -0.1], ["power", 0.1]].forEach(([k, d]) => { const [v, a, b] = m[k]; s += line(`M${f.X(i + d).toFixed(1)} ${f.Y(a).toFixed(1)}V${f.Y(b).toFixed(1)}`, HUE[k], 5, 'opacity="0.35"') + dot(f.X(i + d), f.Y(v), HUE[k], 5); }); }); return [H, s];
  });
  key(box, [["f3", "exponential", "dot"], ["f4", "power law", "dot"]]); p.redraw();
}

const FIGURES = { prior, family, growing, week, smallest };
