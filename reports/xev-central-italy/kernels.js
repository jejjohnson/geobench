// ---- kernels: an exponential f3, two of them f2, a power law f4, a constant rate f1; the record in ink
const lg = Math.log10, SPANS = [[1 / 1440, "1 min"], [1 / 24, "1 hour"], [1, "1 day"], [10, "10 days"], [100, "100"]], spansIn = (a, b) => SPANS.filter(([t]) => t >= a * 0.7 && t <= b).map(([t, w]) => [lg(t), w]);
const powers = (f, x1, low, high, step = 1) => { let s = ""; for (let k = low; k <= high; k += step) s += `<line x1="${f.L}" x2="${f.X(x1).toFixed(1)}" y1="${f.Y(k).toFixed(1)}" y2="${f.Y(k).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, k < 0 ? String(10 ** k).slice(0, 6) : count(10 ** k), "end"); return s; };
const curve = (f, a, b, of, [low, high]) => { const xs = range(a, b, (b - a) / 160), keep = xs.filter((x) => { const v = lg(of(10 ** x)); return v >= low && v <= high; }); return keep.length > 1 ? path(keep.map(f.X), keep.map((x) => f.Y(lg(of(10 ** x))))) : ""; };
const kernelOf = { exponential: ([, n, w]) => (s) => (n / w) * Math.exp(-s / w), two: ([, n, w, v, r]) => (s) => (n * ((r / w) * Math.exp(-s / w) + Math.exp(-s / v) / v)) / (1 + r), power: ([, n, c, q]) => (s) => ((n * q) / c) * (1 + s / c) ** (-1 - q) };

// ---- after a large quake
function decay(box, alt) {
  let k = 1, show = false; const S = DATA.shocks, pick = choose(box, S.map((s, i) => [i, s.name]), 1, (i) => { k = i; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const s = S[k], a = lg(0.003), b = lg(400), box2 = [-1.5, 4.3], f = frame(W, 320, [a, b], box2, { yticks: [], left: 44, xticks: spansIn(0.005, 400), x: "time since the large quake", y: "quakes a day" }); let out = f.s + powers(f, b, -1, 4);
    s.counts.forEach((n, i) => { const x0 = Math.max(a, lg(Math.max(s.edges[i], 1e-9))), x1 = lg(s.edges[i + 1]), y = lg(n / (s.edges[i + 1] - s.edges[i])); out += line(`M${f.X(x0).toFixed(1)} ${f.Y(y).toFixed(1)}H${f.X(x1).toFixed(1)}`, "ink", 1.6) + dot(f.X((x0 + x1) / 2), f.Y(y), "ink", 3.6); });
    const [A, w, base] = s.exponential, [K, c, q] = s.omori; return [320, out + line(curve(f, a, lg(s.edges.at(-1)), (t) => A * Math.exp(-t / w) + base, box2), "f3", 2.2) + line(curve(f, a, lg(s.edges.at(-1)), (t) => K / (c + t) ** q, box2), "f4", 2.4)];
  });
  const out = quiet(box); key(box, [["ink", "the record", "dot"], ["f3", "exponential, plus a constant"], ["f4", "power law"]]); const go = () => { p.redraw(); const s = S[k]; say(out, `${s.quakes} quakes after ${s.name}. The power law falls like one over the time to the power of `, [num(s.omori[2], 2)], "."); }; show = true; pick();
}

// ---- when the children come
function spread(box, alt) {
  let kind = "power", show = false; const pick = choose(box, [["exponential", "Exponential"], ["power", "Power law"]], "power", (k) => { kind = k; if (show) go(); }), T = DATA.toy, tools = make("div", box, "tools");
  const span = (d) => (d < 1 / 24 ? `${num(d * 1440, 0)} minutes` : d < 1 ? `${num(d * 24, 0)} hours` : `${num(d, 0)} day${Math.round(d) === 1 ? "" : "s"}`), q = slider(tools, "Exponent p", 1.02, 2, 0.01, T.exponent, (v) => num(v, 2)), c = slider(tools, "Delay c", -3, 0, 0.1, lg(T.first), (v) => span(10 ** v)), w = slider(tools, "Mean delay w", -2, 2, 0.1, lg(T.delay), (v) => span(10 ** v));
  const share = (s) => (kind === "power" ? 1 - (1 + s / 10 ** c.value) ** (1 - q.value) : 1 - Math.exp(-s / 10 ** w.value)), CUTS = [0, ...range(-4, 4, 1).map((v) => 10 ** v)], NAMES = ["", "9 s", "", "14 min", "", "1 day", "", "100 d", "", "27 y"];
  const p = plot(box, alt, (W) => {
    const H = 270, n = CUTS.length, f = frame(W, H, [0, n], [0, 1], { yticks: [], left: 34, xticks: NAMES.map((v, i) => [i, v]).filter(([i]) => i), x: "time since the parent", y: "% of the children, for each factor of ten" }); let s = f.s; for (const v of [0, 0.25, 0.5, 0.75]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, num(100 * v, 0), "end");
    for (let i = 0; i < n; i++) { const v = (i + 1 < n ? share(CUTS[i + 1]) : 1) - share(CUTS[i]); s += `<rect x="${(f.X(i) + 1.5).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${(f.X(1) - f.X(0) - 3).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${kind === "power" ? "f4" : "f3"})" opacity="0.75"/>`; } return [H, s];
  });
  const out = quiet(box), go = () => { for (const [s, on] of [[q, "power"], [c, "power"], [w, "exponential"]]) { s.put(); s.input.parentNode.style.display = on === kind ? "" : "none"; } p.redraw(); const late = 1 - share(100); say(out, [`${num(100 * share(1), 0)} % of the children`], ` come in the first day, and ${late < 0.005 ? "none" : num(100 * late, 0) + " %"} after more than 100 days.`); }; q.input.oninput = c.input.oninput = w.input.oninput = go; show = true; pick();
}

// ---- the fitted kernels
function kernels(box, alt) {
  const NAMES = { exponential: "Exponential", two: "Two exponentials", power: "Power law" }, HUE = { exponential: "f3", two: "f2", power: "f4" }; let which = "power", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const a = lg(1e-4), b = lg(DATA.days), y = [-5, 2.6], f = frame(W, 330, [a, b], y, { yticks: [], left: 50, xticks: spansIn(1e-4, 400), x: "time since the parent", y: "children a day" }), F = DATA.free; let s = f.s + powers(f, b, -4, 2, 2);
    F.children.forEach((v, i) => { const x0 = Math.max(a, lg(Math.max(F.edges[i], 1e-9))), x1 = lg(F.edges[i + 1]), h = lg(v / (F.edges[i + 1] - F.edges[i])); s += line(`M${f.X(x0).toFixed(1)} ${f.Y(h).toFixed(1)}H${f.X(x1).toFixed(1)}`, "ink", F.came[i] < 5 ? 1.4 : 3, F.came[i] < 5 ? 'stroke-dasharray="3 3"' : ""); });
    return [330, s + line(curve(f, a, b, kernelOf[which](DATA.whole[which]), y), HUE[which], 2.4)];
  });
  const out = quiet(box); key(box, [["ink", "no formula, a height for each piece"], ["f3", "exponential"], ["f2", "two exponentials"], ["f4", "power law"]]); const go = () => { p.redraw(); say(out, { exponential: "The exponential is right between a minute and a few hours. ", two: "Two exponentials reach a few days. ", power: "The power law follows the pieces " }[which], [{ exponential: "Then it forgets", two: "Then they forget", power: "over more than five factors of ten" }[which]], "."); }; show = true; pick();
}

// ---- the lead, day by day
function growing(box, alt) {
  const G = DATA.growing, N = G.power.length, days = range(0, N - 1, 1).map((d) => DATA.seen + d); let spot = null, f;
  const p = plot(box, alt, (W) => {
    const H = 290, B = 50, top = 180; f = frame(W, H, [days[0], days[N - 1]], [-20, top], { yticks: [0, 50, 100, 150], left: 34, bottom: B, xticks: [], x: " ", y: "nats ahead of the exponential" }); let s = f.s + sticks(TIMES.filter((t) => t >= DATA.seen).map(f.X), H - B + 6, H - B + 20, "ink", 1, 0.5); for (const [t, w] of everyMonths(W > 560 ? 1 : 2)) if (t > days[0]) s += text(f.X(t), H - 8, w);
    for (const [k, hue] of [["two", "f2"], ["power", "f4"]]) s += line(path(days.map(f.X), G[k].map(f.Y)), hue, 2.4); if (spot !== null) s += line(`M${f.X(days[spot])} ${H - B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "power law"], ["f2", "two exponentials"], ["ink", "a quake"]]); const go = () => { p.redraw(); const i = spot ?? N - 1; say(out, `${dayWords(days[i])}: the power law is `, [`${num(G.power[i], 0)} nats ahead`], `, two exponentials ${num(G.two[i], 0)}.`); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x) - days[0]), 0, N - 1); go(); }, () => { spot = null; go(); }); go();
}

// ---- the next seven days
function week(box, alt) {
  const NAMES = { constant: "Constant", exponential: "Exponential", power: "Power law" }, HUE = { constant: "f1", exponential: "f3", power: "f4" }; let which = "power", show = false, spot = null, f; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); }), up = (v) => lg(v + 1);
  const p = plot(box, alt, (W) => {
    const M = DATA.week[which], n = M.came.length, H = 300, day = (i) => DATA.seen + i; f = frame(W, H, [day(0), day(n - 1)], [0, 3], { yticks: [], left: 38, xticks: [], x: " ", y: "quakes in the next 7 days" }); const at = M.came.map((_, i) => f.X(day(i))); let s = f.s; for (const v of [0, 10, 100]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(up(v))}" y2="${f.Y(up(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(up(v)) + 4, String(v), "end"); for (const [t, w] of everyMonths(W > 560 ? 1 : 2)) if (t > day(0)) s += text(f.X(t), H - 16, w);
    s += fill(area(at, M.low.map((v) => f.Y(up(v))), M.high.map((v) => f.Y(up(v)))), HUE[which], 0.22) + line(path(at, M.middle.map((v) => f.Y(up(v)))), HUE[which], 2) + M.came.map((v, i) => `<circle cx="${at[i].toFixed(1)}" cy="${f.Y(up(v)).toFixed(1)}" r="1.7" fill="var(--ink)"/>`).join(""); if (spot !== null) s += line(`M${at[spot]} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "what came", "dot"], ["f4", "power law"], ["f3", "exponential"], ["f1", "constant"]]); const go = () => { p.redraw(); const M = DATA.week[which], n = M.came.length; if (spot === null) { const inside = M.came.filter((v, i) => v >= M.low[i] && v <= M.high[i]).length; say(out, "The count is inside the 90 % range on ", [`${num((100 * inside) / n, 0)} % of the days`], ". Touch the plot to read a day."); } else say(out, `Week after ${dayWords(DATA.seen + spot)}: it expects ${num(M.middle[spot], 0)} (${num(M.low[spot], 0)} to ${num(M.high[spot], 0)}), and `, [`${M.came[spot]} came`], "."); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x) - DATA.seen), 0, DATA.week.power.came.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

const FIGURES = { decay, spread, kernels, growing, week };
