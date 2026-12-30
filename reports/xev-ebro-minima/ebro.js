// ---- the coldest nights and the lowest flows of Zaragoza: °C are always f4, m³/s f1
const DAY = 86400000, NONE = -999, KIND = {
  nights: { colour: "f4", button: "Nights", unit: "°C", block: "winter", word: "coldest night", digits: 1, series: unpack(DATA.nights.series, Int16Array), scale: 10, axis: "lowest temperature of the night, °C" },
  river: { colour: "f1", button: "The river", unit: "m³/s", block: "year", word: "lowest flow", digits: 0, series: unpack(DATA.river.series, Int16Array), scale: 1, axis: "flow of the day, m³/s, in steps that multiply" },
};
const valued = (kind, v, d = KIND[kind].digits) => `${num(v, d)} ${KIND[kind].unit}`, both = (kind, b) => `${num(b[1], KIND[kind].digits)} to ${num(b[2], KIND[kind].digits)}`;
const when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - Date.UTC(y, 0, 1)) / (Date.UTC(y + 1, 0, 1) - Date.UTC(y, 0, 1)); };
const LOGS = DATA.periods.map(Math.log10), LAST_T = 2.75;
const floorOf = ([m, s, xi]) => (xi < 0 ? -(m - s / xi) : -Infinity);   // of x, when m, s and ξ are those of −x

// ---- every day, and the smallest of each block: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`), upside down
function record(box, alt) {
  let kind = "nights", i = DATA.nights.values.indexOf(Math.min(...DATA.nights.values)), f; const show = choose(box, ["nights", "river"].map((k) => [k, KIND[k].button]), kind, (k) => { kind = k; const v = DATA[k].values; i = v.indexOf(Math.min(...v)); p.redraw(); go(); });
  const Y = (v) => f.Y(kind === "river" ? Math.log10(v) : v), marked = () => { const at = when(Date.parse(DATA[kind].days[i])), v = DATA[kind].values[i]; return dot(f.X(at), Y(v), "ink", 6.5) + dot(f.X(at), Y(v), KIND[kind].colour, 5); };
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 330 : 400, D = DATA[kind], { series, scale, axis, colour } = KIND[kind], zero = Date.parse(D.first), a = when(zero) - 0.5, b = when(zero + series.length * DAY) + 0.5, river = kind === "river";
    f = frame(W, H, [a, b], river ? [1, 3.5] : [-13, 29], { yticks: [], xticks: river ? range(1995, 2015, 5).map((v) => [v, String(v)]) : decades(a, b, W), x: "year", y: axis }); let s = f.s, d = "";
    for (const v of river ? [10, 30, 100, 300, 1000, 3000] : [-10, 0, 10, 20]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, Y(v) + 4, num(v, 0), "end");
    series.forEach((v, n) => { if (v !== NONE) d += `M${f.X(when(zero + n * DAY)).toFixed(1)} ${Y(v / scale).toFixed(1)}h0`; });
    s += `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>`;
    D.values.forEach((v, n) => { s += dot(f.X(when(Date.parse(D.days[n]))), Y(v), colour, 3.2); }); return [H, s + `<g class="now">${marked()}</g>`];
  });
  const out = quiet(box); key(box, [["muted", "every day", "dot"], ["f4", "coldest night of the winter", "dot"], ["f1", `lowest ${DATA.span}-day flow of the year`, "dot"]]);
  const go = () => { const g = p.svg.querySelector(".now"), D = DATA[kind]; if (g) g.innerHTML = marked(); say(out, kind === "nights" ? `The coldest night of the winter of ${D.years[i]} had ` : `The lowest flow of ${D.years[i]} was `, [valued(kind, D.values[i], kind === "nights" ? 1 : 0)], kind === "nights" ? `, on ${date(D.days[i])}.` : `, over the ${DATA.span} days up to ${date(D.days[i])}.`); };
  const nearest = (x) => { const xs = DATA[kind].days.map((s) => when(Date.parse(s))); return xs.reduce((q, v, n) => (Math.abs(v - x) < Math.abs(xs[q] - x) ? n : q), 0); };
  hover(p.svg, (x) => { i = nearest(f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, DATA[kind].values.length - 1); go(); }); show();
}

// ---- the mirror
function mirror(box, alt) {
  const x = DATA.nights.values, best = DATA.nights.best, wrong = DATA.nights.forgot, N = x.length, HOW = { back: "The coldest nights", flipped: "With the sign flipped", forgot: "If you forget to flip" }; let how = "back";
  const show = choose(box, Object.entries(HOW), how, (k) => { how = k; go(); });
  const p = plot(box, alt, (W) => {
    const H = 290, over = how === "flipped", [A, B] = over ? [-4, 16] : [-16, 4], ys = over ? x.map((v) => -v) : x, bins = range(A, B - 1, 1), bars = bins.map((b) => ys.filter((v) => (over ? v > b && v <= b + 1 : v >= b && v < b + 1)).length / N), xs = range(A, B, 0.05);
    const f = frame(W, H, [A, B], [0, 0.29], { yticks: [], left: 6, xticks: range(A, B, 4).map((v) => [v, num(v, 0)]), x: over ? "minus the coldest night, °C" : "coldest night of the winter, °C", y: "share of the winters" }); let s = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>`;
    bins.forEach((b, i) => { s += `<rect x="${(f.X(b) + 1).toFixed(1)}" y="${f.Y(bars[i]).toFixed(1)}" width="${(f.X(1) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(0) - f.Y(bars[i])).toFixed(1)}" fill="var(--muted)" opacity="0.35"/>`; });
    const c = how === "forgot" ? "f1" : "f4", v = xs.map((q) => f.Y(how === "forgot" ? density(q, ...wrong.best) : density(over ? q : -q, ...best))); s += fill(area(xs.map(f.X), xs.map(() => f.Y(0)), v), c) + line(path(xs.map(f.X), v), c, 2.4);
    const L = how === "forgot" ? wrong.levels["100"] : wrong.flipped["100"], at = f.X(over ? -L : L); return [H, s + upright(f, H, at) + text(at + (over ? -6 : 6), f.T + 12, "once in 100 winters", over ? "end" : "start", "ink")];
  });
  const out = quiet(box); key(box, [["muted", `the ${N} winters`, "band"], ["f4", "the law of the flipped numbers"], ["f1", "the law of maxima, not flipped"]]);
  const go = () => { p.redraw(); const e = wrong.best, top = e[0] - e[1] / e[2]; if (how === "back") say(out, "Flipped back, the law has its long side to the left. Once in 100 winters: ", [valued("nights", wrong.flipped["100"])], "."); else if (how === "flipped") say(out, "Now the coldest nights are the largest numbers, and it's a problem of maxima. Once in 100 winters: ", [num(-wrong.flipped["100"])], "."); else say(out, "The curve looks fine. But it says that no winter can stay above ", [valued("nights", top)], ", and once in 100 winters is ", [valued("nights", wrong.levels["100"])], ", not cold enough."); };
  show();
}

// ---- where to cut the year
function cut(box, alt) {
  let kind = "nights", f; const show = choose(box, ["nights", "river"].map((k) => [k, KIND[k].button]), kind, (k) => { kind = k; go(); }), start = slider(make("div", box, "tools"), "The year starts in", 1, 12, 1, 1, (v) => MONTHS[v - 1]);
  const p = plot(box, alt, (W) => {
    const H = 260, { months, blocks } = DATA.cuts[kind][start.value - 1], top = 1.15 * Math.max(...months); f = frame(W, H, [0.4, 12.6], [0, top], { yticks: range(0, top, 5), xticks: MONTHS.map((m, i) => [i + 1, W < 480 ? m[0] : m.slice(0, 3)]), x: "month", y: `minima that come in this month, of ${blocks}` }); let s = f.s; const w = f.X(1) - f.X(0.25);
    months.forEach((v, i) => { s += `<rect x="${(f.X(i + 1) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="3" fill="var(--${KIND[kind].colour})" opacity="0.7"/>`; });
    return [H, s + upright(f, H, f.X(start.value - 0.5), "ink", 'stroke-dasharray="5 3"') + text(f.X(start.value - 0.5) + (start.value > 9 ? -6 : 6), f.T + 10, "cut", start.value > 9 ? "end" : "start", "ink")];
  });
  const out = quiet(box), go = () => { start.put(); p.redraw(); const { pairs } = DATA.cuts[kind][start.value - 1]; say(out, `If the year starts in ${MONTHS[start.value - 1]}, it `, ...(pairs ? ["happens ", [pairs === 1 ? "once" : `${pairs} times`]] : [["never"], " happens"]), ` that two years in a row have their ${KIND[kind].word} within ${DATA.near} days of each other.`); };
  start.input.oninput = go; hover(p.svg, (x) => { start.value = clamp(Math.round(f.back(x)), 1, 12); go(); }, () => {}); show();
}

// ---- return levels, which now go down
const periodTicks = (W) => [2, 5, 10, 20, 50, 100, 200, 500].filter((v) => W > 480 || [2, 10, 100, 500].includes(v)).map((v) => [Math.log10(v), count(v)]);
const nearestTo = (list, v) => list.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(list[b] - v) ? i : b), 0);
const banded = (f, rows, colour, more = "") => { const px = LOGS.map(f.X); return fill(area(px, rows.map((b) => f.Y(b[1])), rows.map((b) => f.Y(b[2]))), colour) + line(path(px, rows.map((b) => f.Y(b[0]))), colour, 2.4, more); };
const ranked = (f, values, colour, r = 2.8) => [...values].sort((a, b) => a - b).map((v, j) => [(values.length + 1) / (j + 1), v]).filter(([T]) => T > 1.5).map(([T, v]) => dot(f.X(Math.log10(T)), f.Y(v), colour, r)).join("");
function levels(box, alt) {
  const D = DATA.nights, split = D.years.indexOf(DATA.halves), PARTS = [D.values.slice(0, split), D.values.slice(split)], NAMES = [`${D.years[0]} to ${DATA.halves - 1}`, `${DATA.halves} to ${D.years.at(-1)}`]; let what = "all", i = nearestTo(DATA.periods, 100), f;
  const show = choose(box, [["all", "All winters"], ["halves", "Two halves"]], what, (k) => { what = k; go(); });
  const p = plot(box, alt, (W) => {
    const H = 340; f = frame(W, H, [LOGS[0], LAST_T], [-18, 0], { yticks: [-15, -10, -5, 0], xticks: periodTicks(W), x: "return period, years", y: "coldest night of the winter, °C" });
    const s = what === "all" ? banded(f, D.curve, "f4") + ranked(f, D.values, "ink") : D.halves.map((h, j) => banded(f, h.curve, ["f4", "f2"][j]) + ranked(f, PARTS[j], ["f4", "f2"][j])).join(""); return [H, f.s + inBox("lv", f, W, H, s) + upright(f, H, f.X(LOGS[i]))];
  });
  const out = quiet(box); key(box, [["f4", "all winters, or the first half"], ["f2", "the second half"], ["ink", "the winters", "dot"]]);
  const go = () => { p.redraw(); const T = `Once in ${count(DATA.periods[i])} years: `; if (what === "all") { const b = D.curve[i]; say(out, T, [valued("nights", b[0])], ` (${both("nights", b)}).`); } else say(out, T, ...D.halves.flatMap((h, j) => { const b = h.curve[i]; return [j ? ", and from " : "from ", `${NAMES[j]} `, [valued("nights", b[0])], ` (${both("nights", b)})`]; }), "."); };
  hover(p.svg, (x) => { i = nearestTo(LOGS, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, LOGS.length - 1); go(); }); show();
}

// ---- a river has a floor
function floor(box, alt) {
  const LAWS = { plain: "The plain law", floored: "With a floor at zero", log: "On the logarithm" }; let law = "plain", days = "1", i = nearestTo(DATA.periods, 100), f;
  const show = choose(box, Object.entries(LAWS), law, (k) => { law = k; go(); }), pick = choose(box, Object.keys(DATA.river.means).map((k) => [k, k === "1" ? "Single days" : `Means over ${k} days`]), days, (k) => { days = k; go(); });
  const p = plot(box, alt, (W) => {
    const H = 340, M = DATA.river.means[days]; f = frame(W, H, [LOGS[0], LAST_T], [-25, 55], { yticks: [-20, 0, 20, 40], xticks: periodTicks(W), x: "return period, years", y: "lowest flow of the year, m³/s" }); let s = `<rect x="${f.L}" y="${f.Y(0).toFixed(1)}" width="${W - f.L - f.R}" height="${(f.Y(-25) - f.Y(0)).toFixed(1)}" fill="var(--panel)"/>` + f.s;
    s += inBox("fl", f, W, H, banded(f, M.laws[law], "f1") + ranked(f, M.values, "ink")) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)" stroke-width="1.6"/>` + text(f.L + 8, f.Y(-20), "here the river would run backwards", "start", "ink"); return [H, s + upright(f, H, f.X(LOGS[i]))];
  });
  const out = quiet(box); key(box, [["ink", `the ${DATA.river.values.length} years`, "dot"], ["f1", "median of the law"], ["f1", "90 % of the posterior", "band"]]);
  const go = () => { if (!f && !p) return; p.redraw(); const M = DATA.river.means[days], b = M.laws[law][i]; say(out, `Once in ${count(DATA.periods[i])} years: `, [valued("river", b[0])], ` (${both("river", b)}). `, law === "plain" ? `${num(100 * M.below, 0)} % of the posterior lets the flow fall below zero.` : "Nothing falls below zero."); };
  hover(p.svg, (x) => { i = nearestTo(LOGS, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, LOGS.length - 1); go(); }); show(); pick();
}

const FIGURES = { record, mirror, cut, levels, floor };
