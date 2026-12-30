// ---- tutorial 8.4: location, log scale and shape on a line each, for the hottest day of the year in the cells of Iberia
const [FIRST, LAST] = DATA.years, TOP = DATA.maxima, MIDDLE = (FIRST + LAST) / 2, FAR = DATA.asked.at(-1), T100 = DATA.period;
const lawAt = (v, t) => { const x = (t - MIDDLE) / 10; return [v[0] + v[1] * x, Math.exp(v[2] + v[3] * x), v[4] + v[5] * x]; };
const levelIn = (T, v, t) => levelOf(T, ...lawAt(v, t));

// ---- three sliders, two climates
function dials(box, alt) {
  const m = DATA.middle, tools = make("div", box, "tools"), a = slider(tools, "Location", -0.2, 1, 0.05, 0.5, (v) => `${signed(v, 2)} °C in ten years`), b = slider(tools, "Scale", -10, 10, 1, 0, (v) => `${signed(v, 0)} % in ten years`), c = slider(tools, "Shape", -0.05, 0.05, 0.01, 0, (v) => `${signed(v, 2)} in ten years`), xs = range(32, 50, 0.05);
  const p = plot(box, alt, (W) => {
    const H = 290, f = frame(W, H, [32, 50], [0, 0.42], { yticks: [], left: 6, xticks: range(34, 48, 4).map((v) => [v, String(v)]), x: "hottest day of the year, °C", y: "share of the years" }), v = [m[0], a.value, m[2], Math.log1p(b.value / 100), m[4], c.value];
    const curve = (t, k) => { const l = lawAt(v, t), top = levelOf(T100, ...l); return fill(area(xs.map(f.X), xs.map(() => f.Y(0)), xs.map((x) => f.Y(density(x, ...l)))), k, 0.18) + line(path(xs.map(f.X), xs.map((x) => f.Y(density(x, ...l)))), k, 2.4) + upright(f, H, f.X(Math.min(top, 50)), k); };
    return [H, f.s + inBox("di", f, W, H, curve(FIRST, "f4") + curve(LAST, "f1"))];
  });
  const out = quiet(box); key(box, [["f4", `the climate of ${FIRST}`, "band"], ["f1", `the climate of ${LAST}`, "band"], ["ink", `their ${T100}-year levels (upright)`]]);
  const go = () => { [a, b, c].forEach((s) => s.put()); p.redraw(); const v = [m[0], a.value, m[2], Math.log1p(b.value / 100), m[4], c.value], up = (T) => signed(levelIn(T, v, LAST) - levelIn(T, v, FIRST)); say(out, `From ${FIRST} to ${LAST} the typical year moves by ${up(2)} °C, and the ${T100}-year level by `, [`${up(T100)} °C`], "."); };
  a.input.oninput = b.input.oninput = c.input.oninput = go; go();
}

// ---- one cell with one, two or three lines
const LINES = [["place", "Location"], ["width", "+ scale"], ["all", "+ shape"]];
function cell(box, alt) {
  let who = "place", year = LAST, f; const xs = range(FIRST, FAR, 1), of = (k, T) => DATA.cell[k][T], show = choose(box, LINES, who, (k) => { who = k; go(); });
  const p = plot(box, alt, (W) => {
    const H = 340; f = frame(W, H, [FIRST - 1, FAR + 1], [33, 52], { yticks: [34, 38, 42, 46, 50], xticks: [1960, 1980, 2000, 2020, 2040, 2060].filter((_, i) => W > 480 || i % 2 === 0).map((v) => [v, String(v)]), x: "year", y: "hottest day of the year, °C" }); const px = xs.map(f.X), stripe = (T, k) => { const r = of(who, T); return fill(area(px, r.map((q) => f.Y(q[1])), r.map((q) => f.Y(q[2]))), k, 0.2) + line(path(px, r.map((q) => f.Y(q[0]))), k, 2.4); };
    return [H, `<rect x="${f.X(LAST + 0.5).toFixed(1)}" y="${f.T}" width="${(W - f.R - f.X(LAST + 0.5)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + text(f.X(LAST) + 7, H - f.B - 8, "the lines go on", "start") + inBox("ce", f, W, H, stripe(T100, "f1") + stripe(2, "f4") + TOP.map((v, i) => dot(f.X(FIRST + i), f.Y(v))).join("") + line(`M${f.X(year)} ${f.T}V${H - f.B}`, "ink", 1.2))];
  });
  const out = quiet(box); key(box, [["ink", "the hottest day of a year", "dot"], ["f4", "the typical year, and 90 %", "band"], ["f1", `${T100}-year level, and 90 %`, "band"]]);
  const go = () => { p.redraw(); const a = of(who, T100)[year - FIRST]; say(out, `In the climate of ${year}, one year in a hundred passes `, [degrees(a[0])], ` (${both(a)}).`); }, move = (t) => { year = clamp(t, FIRST, FAR); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

// ---- how many cells show a trend, in the real order of the years and in shuffled ones
function luck(box, alt) {
  let who = "width"; const show = choose(box, [["width", "Trend in the scale"], ["bend", "Trend in the shape"]], who, (k) => { who = k; go(); }), shares = () => DATA.luck[who][0].map((v, i) => 100 * (v + DATA.luck[who][1][i])), all = () => shares().slice(1), real = () => shares()[0]; // the first one has the years in their real order
  const p = plot(box, alt, (W) => {
    const H = 250, top = 40, step = 2, bins = Array(top / step).fill(0); all().forEach((v) => bins[Math.min(bins.length - 1, Math.floor(v / step))]++); const f = frame(W, H, [0, top], [0, 1.15 * Math.max(...bins)], { yticks: [], left: 6, xticks: [0, 10, 20, 30, 40].map((v) => [v, String(v)]), x: "cells that show a trend, %", y: "how many of the shuffled records" });
    return [H, f.s + bins.map((n, i) => `<rect x="${f.X(i * step).toFixed(1)}" y="${f.Y(n).toFixed(1)}" width="${(f.X(step) - f.X(0) - 1).toFixed(1)}" height="${(f.Y(0) - f.Y(n)).toFixed(1)}" fill="var(--f3)" opacity="0.6"/>`).join("") + upright(f, H, f.X(real()), "f1")];
  });
  const out = quiet(box); key(box, [["f3", `${DATA.luck.width[0].length - 1} records with shuffled years`, "band"], ["f1", "the real one"]]);
  const go = () => { p.redraw(); const n = all().filter((v) => v >= real()).length; say(out, `In the real record `, [`${num(real(), 0)} %`], ` of the cells show it. ${n} of the ${all().length} shuffled records have as many or more.`); }; show();
}

// ---- the map of each trend
function map(box, alt) {
  const M = DATA.map, V = Object.fromEntries(["place", "width", "bend"].map((k) => [k, unpack(M[k], Int16Array)])), of = (k, c, i) => V[k][3 * c + i] / 1000; let what = "place", pick = -1;
  const show = choose(box, [["place", "Location"], ["width", "Scale"], ["bend", "Shape"]], what, (k) => { what = k; go(); }), most = { place: 1, width: 0.12, bend: 0.08 };
  const ends = () => ({ place: [-1, 1, "−1 °C", "+1 °C", "location, °C in ten years"], width: [-1, 1, "−11 %", "+13 %", "scale, in ten years"], bend: [-1, 1, "−0.08", "+0.08", "shape, in ten years"] })[what];
  const p = chart(box, alt, M, ends, (c) => of(what, c, 0) / most[what], (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...DATA.place);
  const words = { place: (v) => `${signed(v, 2)} °C`, width: (v) => `${signed(100 * Math.expm1(v), 0)} %`, bend: (v) => signed(v, 2) };
  const go = () => { p.redraw(); const q = [0, 1, 2].map((i) => of(what, pick, i)), sure = q[1] > 0 || q[2] < 0; say(out, `In ${p.named(pick)}, the ${{ place: "location", width: "scale", bend: "shape" }[what]} changes by `, [words[what](q[0])], ` in ten years (${words[what](q[1])} to ${words[what](q[2])}). `, sure ? "The range is on one side of zero." : "The range has zero in it."); }; p.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { dials, cell, luck, map };
