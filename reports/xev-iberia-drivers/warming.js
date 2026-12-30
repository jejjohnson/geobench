// ---- tutorial 7.1: the hottest day of the year in the cell of Madrid, °C, and the warming of the globe
const [FIRST, LAST] = DATA.years, YEARS = range(FIRST, LAST, 1), COUNT = YEARS.length, TOP = DATA.maxima, WARM = DATA.warming, T100 = DATA.period, FITS = DATA.fits, NOW = WARM.smooth.at(-1);
const covariate = { still: () => 0, warming: (i) => WARM.smooth[i], single: (i) => WARM.single[i], calendar: (i) => (YEARS[i] - DATA.calendar[0]) / DATA.calendar[1] };
const where = (v, x) => (v.length === 3 ? v[0] : v[0] + v[1] * x), widthOf = (v) => Math.exp(v.at(-2)), levelAt = (T, v, x) => levelOf(T, where(v, x), widthOf(v), v.at(-1));
const spanOf = (draws, T, x) => rangeOf(draws.map((v) => levelAt(T, v, x)));
const middleOf = (draws) => draws[0].map((_, k) => rangeOf(draws.map((v) => v[k]))[0]);

// ---- every day and the hottest of each year: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`), and the warming below it
function record(box, alt) {
  const highs = unpack(DATA.highs, Int16Array), DAY = 86400000, begins = (y) => Date.UTC(y, 0, 1), when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); }, xs = Array.from(highs, (_, i) => when(begins(FIRST) + i * DAY)), best = Array(COUNT).fill(-1); let year = LAST, f, g;
  highs.forEach((v, i) => { const n = Math.floor(xs[i]) - FIRST; if (best[n] < 0 || v > highs[best[n]]) best[n] = i; });
  const marked = () => `<rect x="${f.X(year).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(-5) - f.T}" fill="var(--f1)" opacity="0.18"/>` + dot(f.X(xs[best[year - FIRST]]), f.Y(TOP[year - FIRST]), "f1", 5.5);
  const p = plot(box, alt, (W) => { const H = W < 480 ? 300 : 340; f = frame(W, H, [FIRST - 0.5, LAST + 1.5], [-5, 45], { yticks: [0, 10, 20, 30, 40], xticks: decades(FIRST, LAST, W), x: "year", y: "highest temperature of the day, °C" }); let d = ""; highs.forEach((v, i) => { d += `M${f.X(xs[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; }); return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + best.map((i, n) => dot(f.X(xs[i]), f.Y(TOP[n]))).join("") + `<g class="now">${marked()}</g>`]; });
  key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"]]);
  const q = plot(box, "The warming of the globe since 1850 to 1900, year by year and as a mean over four years", (W) => { const H = 150; g = frame(W, H, [FIRST - 0.5, LAST + 1.5], [0, 1.5], { yticks: [0, 0.5, 1, 1.5], digits: 1, xticks: decades(FIRST, LAST, W), x: "year", y: "the globe, °C above 1850 to 1900" }); const x = YEARS.map((y) => g.X(y + 0.5)); return [H, g.s + WARM.single.map((v, i) => dot(x[i], g.Y(v), "muted", 2.2)).join("") + line(path(x, WARM.smooth.map(g.Y)), "f2", 2.4) + dot(g.X(year + 0.5), g.Y(WARM.smooth[year - FIRST]), "f1", 5)]; });
  key(box, [["muted", "one year", "dot"], ["f2", "mean of four years"]]); const out = quiet(box);
  const go = () => { const now = p.svg.querySelector(".now"), i = year - FIRST, d = new Date(begins(FIRST) + best[i] * DAY); if (now) now.innerHTML = marked(); q.redraw(); say(out, `${year}: `, [degrees(TOP[i])], ` on ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}, and a globe that was ${num(WARM.smooth[i], 2)} °C warmer than in 1850 to 1900.`); };
  const move = (y) => { year = clamp(y, FIRST, LAST); go(); }; for (const r of [p, q]) { hover(r.svg, (x) => move(Math.floor((r === p ? f : g).back(x))), () => {}); arrows(r.svg, (d) => move(year + d)); } go();
}

// ---- the maxima against the warming, with the typical year and the 100-year level of any climate
function against(box, alt) {
  const D = FITS.warming.kept, S = FITS.still.level[0], xs = DATA.grid, w = slider(make("div", box, "tools"), "The globe is warmer by", 0, 2.5, 0.05, Math.round(NOW * 20) / 20, (v) => `${num(v, 2)} °C`); let f;
  const p = plot(box, alt, (W) => {
    const H = 340; f = frame(W, H, [0, 2.55], [32, 51], { yticks: [32, 36, 40, 44, 48], xticks: [0, 0.5, 1, 1.5, 2, 2.5].map((v) => [v, num(v, 1)]), x: "warming of the globe, °C", y: "hottest day of the year, °C" }); const px = xs.map(f.X), a = DATA.curve[2], b = DATA.curve[T100];
    const band = (c, k) => fill(area(px, c.map((r) => f.Y(r[1])), c.map((r) => f.Y(r[2]))), k, 0.2) + line(path(px, c.map((r) => f.Y(r[0]))), k, 2.4);
    return [H, `<rect x="${f.X(NOW)}" y="${f.T}" width="${W - f.R - f.X(NOW)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + text(f.X(NOW) + 5, H - f.B - 8, "not seen yet", "start") + inBox("ag", f, W, H, line(`M${f.L} ${f.Y(S)}H${W}`, "muted", 1.6, 'stroke-dasharray="5 4"') + band(b, "f1") + band(a, "f4") + TOP.map((v, i) => dot(f.X(WARM.smooth[i]), f.Y(v))).join("") + line(`M${f.X(w.value)} ${f.T}V${H - f.B}`, "ink", 1.2))];
  });
  const out = quiet(box); key(box, [["ink", "a year", "dot"], ["f4", "the typical year, with 90 %"], ["f1", "100-year level, with 90 %"], ["muted", "100-year level of the law that stands still (dashed)"]]);
  const go = () => { w.put(); p.redraw(); const a = spanOf(D, 2, w.value), b = spanOf(D, T100, w.value); say(out, "Every second year passes ", [degrees(a[0])], `, and one in a hundred `, [degrees(b[0])], ` (${both(b)}).`); }; w.input.oninput = go; hover(p.svg, (x) => { w.value = clamp(f.back(x), 0, 2.5); go(); }, () => {}); go();
}

// ---- the law of one climate beside the law that stands still
function climates(box, alt) {
  const m = middleOf(FITS.warming.kept), s = middleOf(FITS.still.kept), tools = make("div", box, "tools"), y = slider(tools, "The climate of", FIRST, LAST, 1, LAST, (v) => String(v)), z = slider(tools, "A day of more than", 34, 45, 0.5, 40, (v) => degrees(v)), xs = range(31, 47, 0.05);
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [31, 47], [0, 0.4], { yticks: [], left: 6, xticks: range(32, 46, 2).map((v) => [v, String(v)]), x: "hottest day of the year, °C", y: "share of the years" }), px = xs.map(f.X), curve = (loc, v) => xs.map((x) => f.Y(density(x, loc, widthOf(v), v.at(-1)))), now = curve(where(m, WARM.smooth[y.value - FIRST]), m), up = xs.map((x) => x >= z.value);
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>` + fill(area(px.filter((_, i) => up[i]), px.filter((_, i) => up[i]).map(() => f.Y(0)), now.filter((_, i) => up[i])), "f1", 0.4) + line(path(px, curve(s[0], s)), "muted", 1.8, 'stroke-dasharray="5 4"') + line(path(px, now), "f1", 2.6) + upright(f, H, f.X(z.value)) + TOP.map((v, i) => (Math.abs(YEARS[i] - y.value) <= 5 ? dot(f.X(v), f.Y(0) - 5, "ink", 3) : "")).join("")];
  });
  const out = quiet(box); key(box, [["f1", "the law of this year"], ["muted", "the law that stands still (dashed)"], ["ink", "the years around it", "dot"]]);
  const often = (c) => (c < 0.001 ? "less than once in 1,000 years" : c > 0.5 ? `in ${num(100 * c, 0)} % of the years` : `once in ${num(1 / c, 1 / c < 10 ? 1 : 0)} years`);
  const go = () => { y.put(); z.put(); p.redraw(); say(out, `In the climate of ${y.value}, a day above ${degrees(z.value)} comes `, [often(above(z.value, where(m, WARM.smooth[y.value - FIRST]), widthOf(m), m.at(-1)))], `. The law that stands still says ${often(above(z.value, s[0], widthOf(s), s.at(-1)))}, in any climate.`); }; y.input.oninput = z.input.oninput = go; go();
}

// ---- three covariates for the same maxima
function follow(box, alt) {
  const NAMES = { still: "nothing", warming: "the globe, four years", single: "the globe, that year", calendar: "the calendar" }; let who = "warming", i = COUNT - 1, f; const show = choose(box, Object.entries(NAMES), who, (k) => { who = k; go(); }), bands = {};
  const of = (k) => (bands[k] ??= YEARS.map((_, j) => spanOf(FITS[k].kept, 2, covariate[k](j))));
  const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [FIRST - 1, LAST + 1], [32, 43], { yticks: [32, 34, 36, 38, 40, 42], xticks: decades(FIRST, LAST, W), x: "year", y: "hottest day of the year, °C" }); const b = of(who), px = YEARS.map(f.X); return [H, f.s + fill(area(px, b.map((r) => f.Y(r[1])), b.map((r) => f.Y(r[2]))), "f4", 0.22) + line(path(px, b.map((r) => f.Y(r[0]))), "f4", 2.4) + TOP.map((v, j) => dot(f.X(YEARS[j]), f.Y(v), j === i ? "f1" : "ink", j === i ? 5 : 3)).join("")]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of a year", "dot"], ["f4", "the typical year, with 90 %"]]);
  const go = () => { p.redraw(); const d = FITS[who].hidden - FITS.still.hidden, b = of(who)[i]; say(out, `The location follows ${NAMES[who]}. ${YEARS[i]}: ${degrees(b[0])} in the typical year, ${degrees(TOP[i])} came. `, who === "still" ? "" : "Hidden years: ", who === "still" ? "" : [`${signed(d)} nats`], who === "still" ? "" : " against nothing."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - FIRST, 0, COUNT - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, COUNT - 1); go(); }); show();
}

// ---- fitted on the years before the split, asked about the ones after it
function ahead(box, alt) {
  let who = "still"; const show = choose(box, [["still", "The law stands still"], ["warming", "It follows the globe"]], who, (k) => { who = k; go(); }), cut = DATA.split - FIRST, bands = {};
  const of = (k) => (bands[k] ??= [2, T100].map((T) => YEARS.map((_, j) => spanOf(FITS[k].ahead, T, covariate[k](j)))));
  const p = plot(box, alt, (W) => { const H = 330, f = frame(W, H, [FIRST - 1, LAST + 1], [32, 49], { yticks: [32, 36, 40, 44, 48], xticks: decades(FIRST, LAST, W), x: "year", y: "hottest day of the year, °C" }), px = YEARS.map(f.X), [a, b] = of(who), band = (c, k) => fill(area(px, c.map((r) => f.Y(r[1])), c.map((r) => f.Y(r[2]))), k, 0.2) + line(path(px, c.map((r) => f.Y(r[0]))), k, 2.2), x = f.X(DATA.split - 0.5);
    return [H, `<rect x="${x}" y="${f.T}" width="${W - f.R - x}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + inBox("ah", f, W, H, band(b, "f1") + band(a, "f4") + TOP.map((v, j) => dot(px[j], f.Y(v), j >= cut && v > b[j][0] ? "f1" : j >= cut ? "f4" : "ink", j >= cut ? 4 : 3)).join("")) + text(x + 5, f.T + 12, "not seen", "start")]; });
  const out = quiet(box); key(box, [["ink", "a year of the fit", "dot"], ["f4", "a later year", "dot"], ["f1", "one above the 100-year level", "dot"], ["f4", "the typical year"], ["f1", "100-year level"]]);
  const go = () => { p.redraw(); const [a, b] = of(who), late = TOP.slice(cut), n = late.filter((v, j) => v > a[j + cut][0]).length, m = late.filter((v, j) => v > b[j + cut][0]).length; say(out, `Of the ${late.length} years after ${DATA.split - 1}, `, [`${n}`], ` were hotter than the typical year, and half was the promise. `, [`${m}`], ` ${m === 1 ? "was" : "were"} hotter than the 100-year level.`); }; show();
}

// ---- the map
function map(box, alt) {
  const M = DATA.map, effect = unpack(M.effect, Int16Array), more = unpack(M.higher, Int16Array), e = (c, k) => effect[3 * c + k] / 100; let what = "effect", pick = -1;
  const show = choose(box, [["effect", "Per degree of the globe"], ["higher", "What the still law misses"]], what, (k) => { what = k; go(); });
  const ends = () => (what === "effect" ? [-0.29, 1, "−2 °C", "7 °C", "°C for each 1 °C of the globe"] : [-0.33, 1, "−1 °C", "3 °C", "100-year level of 2025, minus that of the still law"]), shade = (c) => (what === "effect" ? e(c, 0) / 7 : more[c] / 300);
  const p = chart(box, alt, M, ends, shade, (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...M.places[DATA.place]);
  const go = () => { p.redraw(); say(out, `In ${p.named(pick)}, the hottest day warms by `, [`${num(e(pick, 0))} °C`], ` (${num(e(pick, 1))} to ${num(e(pick, 2))}) for each degree of the globe, and today's 100-year level is ${num(Math.abs(more[pick] / 100))} °C ${more[pick] < 0 ? "below" : "above"} that of the still law. Tap another cell.`); }; p.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { record, against, climates, follow, ahead, map };
