// ---- tutorial 9.1: how much more likely the warming made the hottest day of Madrid's record
const [FIRST, LAST] = DATA.years, YEARS = range(FIRST, LAST, 1), EVENT = DATA.event, KEPT = DATA.kept, CAP = -Math.log10(DATA.never);
const where = (v, x) => v[0] + v[1] * x, widthOf = (v) => Math.exp(v[2]), chanceOf = (z, v, x) => above(z, where(v, x), widthOf(v), v[3]), middle = KEPT[0].map((_, k) => rangeOf(KEPT.map((v) => v[k]))[0]);
const infinite = (r) => (r === null ? Infinity : r), logs = (r) => Math.min(Math.log10(Math.max(infinite(r), 1e-2)), CAP);
const TIMES = [[-1, "0.1"], [0, "1"], [1, "10"], [2, "100"], [3, "1,000"], [4, "10⁴"], [5, "10⁵"], [6, "∞"]];
const timesAxis = (f, W) => TIMES.map(([v, s]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, s, "end")).join("");

// ---- the event among all days since 1950
function event(box, alt) {
  let year = EVENT.year, p; const over = (f, W) => line(`M${f.L} ${f.Y(EVENT.height)}H${W - f.R}`, "f1", 1.4, 'stroke-dasharray="5 4"') + (p ? dot(...p.at(year), "f1", 6.5) : "");
  p = yearly(box, alt, unpack(DATA.highs, Int16Array), FIRST, LAST, { range: [-5, 45], yticks: [0, 10, 20, 30, 40], colour: () => "ink", over }); const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"], ["f1", "the event (dashed: its height)"]]);
  const go = () => { p.mark(); say(out, `${dated(p.day(year))}: `, [degrees(p.top(year))], `, in a globe that was ${num(DATA.x[year - FIRST], 2)} °C warmer than in 1850 to 1900.`); }, move = (y) => { year = clamp(y, FIRST, LAST); go(); };
  hover(p.svg, (x) => move(Math.floor(p.f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- the same threshold in two climates
function worlds(box, alt) {
  const tools = make("div", box, "tools"), z = slider(tools, "A day of at least", 36, 44, 0.1, Math.round(10 * EVENT.height) / 10, (v) => degrees(v)), w = slider(tools, "The other climate: a globe warmer by", 0, 2, 0.05, 0, (v) => `${num(v, 2)} °C`), xs = range(31, 47, 0.05);
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [31, 47], [0, 0.4], { yticks: [], left: 6, xticks: range(32, 46, 2).map((v) => [v, String(v)]), x: "hottest day of the year in Madrid, °C", y: "share of the years" }), px = xs.map(f.X), up = xs.map((x) => x >= z.value - 1e-9);
    const law = (x, k) => { const py = xs.map((t) => f.Y(density(t, where(middle, x), widthOf(middle), middle[3]))); return fill(area(px.filter((_, i) => up[i]), px.filter((_, i) => up[i]).map(() => f.Y(0)), py.filter((_, i) => up[i])), k, 0.45) + line(path(px, py), k, 2.5); };
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>` + law(w.value, "f4") + law(EVENT.warming, "f1") + upright(f, H, f.X(z.value))];
  });
  const out = quiet(box); key(box, [["f1", `the climate of ${EVENT.year}`], ["f4", "the other climate"], ["ink", "the event"]]);
  const go = () => { z.put(); w.put(); p.redraw(); const a = chanceOf(z.value, middle, EVENT.warming), b = chanceOf(z.value, middle, w.value); say(out, `In the climate of ${EVENT.year} it comes `, [inYears(a)], ", in the other one ", [inYears(b)], ". ", ...(a <= DATA.never ? [] : b <= DATA.never ? ["The ratio has ", ["no limit"], "."] : [a >= b ? "That's " : "The other climate brings it ", [times(Math.max(a / b, b / a))], a >= b ? " as likely." : " as often."])); }; z.input.oninput = w.input.oninput = go; go();
}

// ---- the ratio against how extreme the event is
function height(box, alt) {
  let who = "page", z = EVENT.height, f; const show = choose(box, [["page", "Only the location moves"], ["both", "The scale moves too"]], who, (k) => { who = k; go(); }), xs = DATA.heights;
  const p = plot(box, alt, (W) => {
    const H = 310; f = frame(W, H, [xs[0], xs.at(-1)], [-1, 6.2], { yticks: [], left: 48, xticks: range(38, 43, 1).map((v) => [v, String(v)]), x: "how hot the event is, °C", y: "times as likely as without the warming" }); const c = DATA.curves[who], px = xs.map(f.X), q = c.map((r) => r.map((v) => f.Y(logs(v))));
    return [H, timesAxis(f, W) + f.s + inBox("he", f, W, H, fill(area(px, q.map((r) => r[1]), q.map((r) => r[2])), "f1", 0.2) + line(path(px, q.map((r) => r[0])), "f1", 2) + line(path(px, q.map((r) => r[1])), "f2", 3)) + upright(f, H, f.X(z))];
  });
  const out = quiet(box); key(box, [["f1", "median, and 90 %", "band"], ["f2", "at least so many times (95 % sure)"]]);
  const go = () => { p.redraw(); const i = xs.reduce((b, x, j) => (Math.abs(x - z) < Math.abs(xs[b] - z) ? j : b), 0), r = DATA.curves[who][i]; say(out, `${degrees(xs[i])} or more: at least `, [times(r[1])], ` as likely. The median is ${times(r[0]) === "no limit" ? "without limit" : times(r[0])}.`); }, move = (v) => { z = clamp(v, xs[0], xs.at(-1)); go(); };
  hover(p.svg, (x) => move(f.back(x)), () => {}); arrows(p.svg, (d) => move(z + d * (xs[1] - xs[0]))); show();
}

// ---- the ratio of each draw
function draws(box, alt) {
  const B = DATA.bins, endless = 100 * DATA.endless; const p = plot(box, alt, (W) => {
    const H = 270, f = frame(W, H, [0, 7.4], [0, 100], { yticks: [0, 25, 50, 75, 100], xticks: [[0, "1"], [2, "100"], [4, "10⁴"], [6, "10⁶"]], x: "times as likely as without the warming", y: "% of the draws" }), w = 6 / B.length;
    const bar = (a, b, v, k) => `<rect x="${f.X(a).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${Math.max(f.X(b) - f.X(a) - 1, 1).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${k})"/>`;
    return [H, f.s + B.map((n, i) => bar(i * w, (i + 1) * w, (100 * n) / DATA.draws, "f4")).join("") + bar(6.35, 7.15, endless, "f1") + text(f.X(6.75), H - f.B + 16, "∞")];
  });
  const out = quiet(box); key(box, [["f4", "draws with a ratio", "band"], ["f1", "draws in which it practically never came", "band"]]); say(out, "In ", [`${num(endless, 0)} % of the draws`], " the climate without the warming practically never brings such a day.");
}

// ---- said in 2000, and what came
function ahead(box, alt) {
  const T = DATA.test; let year = LAST, f; const p = plot(box, alt, (W) => {
    const H = 290; f = frame(W, H, [FIRST - 1, LAST + 1], [0, 100], { yticks: [0, 25, 50, 75, 100], xticks: decades(FIRST, LAST, W), x: "year", y: "% of the cells that pass their level" }); const x = f.X(DATA.split - 0.5);
    return [H, `<rect x="${x}" y="${f.T}" width="${W - f.R - x}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + YEARS.map((y, i) => `<rect x="${(f.X(y) - (f.X(1) - f.X(0)) * 0.38).toFixed(1)}" y="${f.Y(100 * T.by_year[i]).toFixed(1)}" width="${((f.X(1) - f.X(0)) * 0.76).toFixed(1)}" height="${(f.Y(0) - f.Y(100 * T.by_year[i])).toFixed(1)}" fill="var(--${y === year ? "f1" : "muted"})"/>`).join("") + line(path(YEARS.map(f.X), T.foreseen_by_year.map((v) => f.Y(100 * v))), "f4", 2.6) + text(x + 5, f.T + 12, "not seen", "start")];
  });
  const out = quiet(box); key(box, [["muted", "cells that passed it", "band"], ["f4", "foreseen by the fits until 2000"]]);
  const go = () => { p.redraw(); const i = year - FIRST; say(out, `${year}: `, [`${num(100 * T.by_year[i], 0)} %`], ` of the cells passed the level, and ${num(100 * T.foreseen_by_year[i], 0)} % were foreseen.`); }, move = (y) => { year = clamp(y, FIRST, LAST); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- the map
function map(box, alt) {
  const M = DATA.map, low = unpack(M.low, Int16Array), level = unpack(M.level, Int16Array), before = unpack(M.before, Int16Array), l = (c) => low[c] / 1000; let pick = -1;
  const p = chart(box, alt, M, () => [-1 / 3, 1, "0.1", "1,000 or more", "at least so many times as likely"], (c) => clamp(l(c) / 3, -1 / 3, 1), (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...M.places[DATA.place]);
  const go = () => { p.redraw(); const b = 10 ** (before[c0()] / 1000); say(out, `In ${p.named(pick)} a day of ${degrees(level[pick] / 10)} comes once in 100 years in the climate of ${LAST}. The warming made it `, [`at least ${times(l(pick) >= CAP ? null : 10 ** l(pick))}`], ` as likely. Without it, it would come ${inYears(b)}.`); }, c0 = () => pick; p.onCell((c) => { pick = c; go(); }); go();
}

const FIGURES = { event, worlds, height, draws, ahead, map };
