// ---- tutorial 7.3: the wettest five days of the autumn in Seville, mm, the hottest day of the year in Madrid, °C, the Pacific and the slow Atlantic
const [FIRST, LAST] = DATA.years, YEARS = range(FIRST, LAST, 1), COUNT = YEARS.length, RAIN = DATA.rain, HEAT = DATA.heat, PACIFIC = DATA.index, UNIT = DATA.unit, A = DATA.atlantic, S = DATA.search, SEASONS = { autumn: "Autumn rain", winter: "Winter rain", spring: "Spring rain", heat: "Heat" };
const mm = (v) => `${num(v, 0)} mm`, bars = (g, W, values, i) => { const w = 0.7 * (g.X(1) - g.X(0)); return values.map((v, n) => `<rect x="${(g.X(FIRST + n) - w / 2).toFixed(1)}" y="${g.Y(Math.max(v, 0)).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.abs(g.Y(0) - g.Y(v)).toFixed(1)}" fill="var(--${v < 0 ? "f4" : "f1"})" opacity="${n === i ? 1 : 0.6}"/>`).join(""); };

// ---- every five days of the autumns and the wettest ones (docs/apps/plots, `block-maxima`), and the Pacific in the summer before
function record(box, alt) {
  const sums = unpack(DATA.sums, Int16Array), wide = sums.length / COUNT, best = YEARS.map((_, i) => { let b = 0; for (let j = 0; j < wide; j++) if (sums[i * wide + j] > sums[i * wide + b]) b = j; return b; }); let i = YEARS.indexOf(1997), f, g;
  const xAt = (n, j) => FIRST + n - 0.4 + (0.8 * j) / wide, colour = () => (PACIFIC[i] < 0 ? "f4" : "f1"), marked = () => `<rect x="${f.X(FIRST + i - 0.5).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--${colour()})" opacity="0.2"/>` + dot(f.X(xAt(i, best[i])), f.Y(RAIN[i]), colour(), 5.5);
  const p = plot(box, alt, (W) => { const H = W < 480 ? 290 : 330; f = frame(W, H, [FIRST - 1, LAST + 1], [0, 212], { yticks: [0, 50, 100, 150, 200], xticks: decades(FIRST, LAST, W), x: "autumn", y: "rain in five days, mm" }); let d = ""; sums.forEach((v, k) => { if (v > 0) d += `M${f.X(xAt(Math.floor(k / wide), k % wide)).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; }); return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + best.map((j, n) => dot(f.X(xAt(n, j)), f.Y(RAIN[n]))).join("") + `<g class="now">${marked()}</g>`]; });
  key(box, [["muted", "every five days in a row", "dot"], ["ink", "wettest five days of the autumn", "dot"]]);
  const q = plot(box, "The Pacific in June to August of each year, as bars above and below what is usual", (W) => { const H = 150; g = frame(W, H, [FIRST - 1, LAST + 1], [-2.2, 2.2], { yticks: [-2, 0, 2], xticks: decades(FIRST, LAST, W), x: "summer", y: "Niño 3.4, June to August, °C from the usual" }); return [H, g.s + bars(g, W, PACIFIC, i)]; });
  key(box, [["f1", "a warm Pacific: El Niño"], ["f4", "a cold one: La Niña"]]); const out = quiet(box);
  const move = (n) => { i = clamp(n, 0, COUNT - 1); const now = p.svg.querySelector(".now"); if (now) now.innerHTML = marked(); q.redraw(); say(out, `${YEARS[i]}: a Pacific of `, [`${signed(PACIFIC[i])} °C`], " in summer, and ", [mm(RAIN[i])], " in the wettest five days of the autumn."); };
  for (const r of [p, q]) { hover(r.svg, (x) => move(Math.round((r === p ? f : g).back(x)) - FIRST), () => {}); arrows(r.svg, (d) => move(i + d)); } move(i);
}

// ---- the search: every season and every lag, against years in random order
function search(box, alt) {
  let k = "autumn", l = 2, f; const show = choose(box, Object.entries(SEASONS), k, (n) => { k = n; l = S.seasons[n].best; go(); }), n = S.seasons.autumn.found.length;
  const p = plot(box, alt, (W) => {
    const H = 290, s = S.seasons[k]; f = frame(W, H, [-0.5, n - 0.5], [0, 6.2], { yticks: [0, 2, 4, 6], xticks: range(0, n - 1, 2).map((v) => [v, String(v)]), x: "lag, months before the end of the season", y: "variance of the ranks that it explains, % (mean of 997 cells)" }); const flat = (v, c, more) => line(`M${f.L} ${f.Y(100 * v)}H${W - f.R}`, c, 1.8, more);
    return [H, f.s + line(path(range(0, n - 1, 1).map(f.X), s.line.map((v) => f.Y(100 * v))), "muted", 1.8) + flat(s.lag_line, "f2", 'stroke-dasharray="6 4"') + flat(S.all_line, "ink", 'stroke-dasharray="2 4"') + s.found.map((v, i) => { const w = 0.62 * (f.X(1) - f.X(0)); return `<rect x="${(f.X(i) - w / 2).toFixed(1)}" y="${f.Y(100 * v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(100 * v)).toFixed(1)}" fill="var(--f3)" opacity="${i === l ? 1 : 0.55}"/>`; }).join("")];
  });
  const out = quiet(box); key(box, [["f3", "the Pacific of that lag", "band"], ["muted", "chance passes this in 5 %, if you try this lag only"], ["f2", "…if you try 13 lags (dashed)"], ["ink", "…if you try 13 lags in 4 seasons (dotted)"]]);
  const go = () => { p.redraw(); const s = S.seasons[k], v = s.found[l], passed = [v > s.line[l], v > s.lag_line, v > S.all_line]; say(out, `${SEASONS[k]}, lag of ${l} months: `, [`${num(100 * v)} %`], passed[2] ? ". It passes all three lines." : passed[1] ? ". It passes the line for 13 lags, but not the one for the whole search." : passed[0] ? ". It passes the line for one lag only." : ". Random years do as well."); };
  const move = (i) => { l = clamp(i, 0, n - 1); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(l + d)); show();
}

// ---- Seville: the effect of the Pacific at each lag
function lags(box, alt) {
  const E = DATA.effect, G = DATA.gain, n = E.length; let l = DATA.lag, f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-0.5, n - 0.5], [-5, 28], { yticks: [0, 10, 20], xticks: range(0, n - 1, 2).map((v) => [v, String(v)]), x: "lag, months before the end of the autumn", y: "effect of 1 °C in the Pacific, mm" }); return [H, f.s + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "muted", 1.2) + E.map((e, i) => { const c = i === l ? "f1" : "f4"; return `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${f.Y(UNIT * e[1])}" y2="${f.Y(UNIT * e[2])}" stroke="var(--${c})" stroke-width="3" opacity="0.6"/>` + dot(f.X(i), f.Y(UNIT * e[0]), c, 5); }).join("")]; });
  const out = quiet(box); key(box, [["f4", "median, and the range of 90 %", "dot"]]); const MONTH = (m) => MONTHS[(m + 24) % 12].slice(0, 3);
  const move = (i) => { l = clamp(i, 0, n - 1); p.redraw(); const e = E[l].map((v) => UNIT * v); say(out, `The Pacific of ${MONTH(8 - l)} to ${MONTH(10 - l)}: `, [`${signed(e[0], 0)} mm`], ` for 1 °C (${both(e, 0)}). Hidden autumns: `, [`${signed(G[l])} nats`], "."); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(l + d)); move(l);
}

// ---- the hottest day with the slow Atlantic, with the globe, or with both
function atlantic(box, alt) {
  const SETS = { atlantic: ["Atlantic"], globe: ["globe"], both: ["Atlantic", "globe"] }, X = { Atlantic: A.water, globe: A.globe }, FULL = { Atlantic: 0.6, globe: 0.7 }; let who = "atlantic"; const show = choose(box, [["atlantic", "The Atlantic"], ["globe", "The globe"], ["both", "Both columns"]], who, (k) => { who = k; go(); });
  const p = plot(box, alt, (W) => {
    const R = 38, set = SETS[who], top = 2 * R + 24, H = top + 210, f = frame(W, H, [FIRST - 1, LAST + 1], [33, 43], { yticks: [34, 36, 38, 40, 42], xticks: decades(FIRST, LAST, W), x: "year", y: " ", top }), w = f.X(1) - f.X(0), fit = A.fits[who]; let s = f.s + text(0, top - 8, "hottest day of the year, °C", "start");
    set.forEach((c, k) => { const y = k * R + 16, e = fit.effects[k]; s += text(f.L, y - 4, `the ${c} × ${signed(e[0])} °C per °C (${both(e)})`, "start"); YEARS.forEach((t, i) => { s += `<rect x="${(f.X(t) - w / 2).toFixed(1)}" y="${y}" width="${(w + 0.4).toFixed(1)}" height="14" shape-rendering="crispEdges" style="fill:${twoWays(X[c][i] / FULL[c])}"/>`; }); });
    const loc = YEARS.map((_, i) => fit.middle[0] + set.reduce((a, c, j) => a + fit.middle[1 + j] * X[c][i], 0)); return [H, s + line(path(YEARS.map(f.X), loc.map(f.Y)), "f2", 2.2) + HEAT.map((v, i) => dot(f.X(YEARS[i]), f.Y(v), "ink", 2.8)).join("")];
  });
  const out = quiet(box); key(box, [["f4", "colder than its mean"], ["f1", "warmer"], ["f2", "the location"], ["ink", "hottest day of a year", "dot"]]);
  const go = () => { p.redraw(); say(out, "Hidden years, against no driver: ", [`${signed(A.fits[who].hidden - A.fits.still.hidden)} nats`], "."); }; show();
}

// ---- made-up series that are as slow as the Atlantic
function wiggles(box, alt) {
  const series = unpack(A.series, Int16Array), n = series.length / COUNT, one = (j) => Array.from(series.subarray(j * COUNT, (j + 1) * COUNT), (v) => v / 1000), order = A.gains.slow.map((g, j) => [g, j]).sort((a, b) => a[0] - b[0]).map((v) => v[1]); let j = order[Math.floor(n * 0.75)], what = "slow", f;
  const p = plot(box, alt, (W) => { const H = 200, g = frame(W, H, [FIRST - 1, LAST + 1], [33, 43], { yticks: [34, 38, 42], xticks: decades(FIRST, LAST, W), x: "year", y: "hottest day of the year, °C" }), s = one(j), m = HEAT.reduce((a, b) => a + b, 0) / COUNT; return [H, g.s + inBox("wg", g, W, H, line(path(YEARS.map(g.X), s.map((v) => g.Y(m + A.slopes[j] * v))), "f2", 2.6)) + HEAT.map((v, i) => dot(g.X(YEARS[i]), g.Y(v), "ink", 2.6)).join("")]; });
  const tools = make("div", box, "tools"); button(tools, "Another made-up series", () => { j = (j + 37) % n; go(); }); const show = choose(box, [["slow", "Slow series"], ["fast", "Noise"], ["beside", "Slow, next to the globe"]], what, (k) => { what = k; go(); });
  const q = plot(box, "How many made-up series gain so much on hidden years", (W) => { const H = 190, step = 2, edges = range(-8, 22, step), g = A.gains[what], bins = edges.map((e) => g.filter((v) => v >= e && v < e + step).length / n); f = frame(W, H, [-8, 24], [0, 100], { yticks: [0, 50, 100], xticks: range(-5, 20, 5).map((v) => [v, num(v, 0)]), x: "gain on hidden years, nats", y: "% of the made-up series" }); return [H, f.s + bins.map((b, i) => `<rect x="${(f.X(edges[i]) + 1).toFixed(1)}" y="${f.Y(100 * b).toFixed(1)}" width="${(f.X(step) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(0) - f.Y(100 * b)).toFixed(1)}" fill="var(--${edges[i] >= A.clear ? "f1" : "muted"})" opacity="0.8"/>`).join("") + (what === "slow" ? upright(f, H, f.X(clamp(g[j], -8, 24)), "f2") : "")]; });
  const out = quiet(box); key(box, [["ink", "a year in Madrid", "dot"], ["f2", "a made-up series, scaled to fit"], ["f1", `gains more than ${num(A.clear, 0)} nats`, "band"]]);
  const go = () => { p.redraw(); q.redraw(); say(out, what === "slow" ? "The purple series means nothing, and it gains " : what === "fast" ? "With noise, " : "With the globe in the model, ", what === "slow" ? [`${signed(A.gains.slow[j])} nats`] : [`${num(100 * A.convincing[what], 0)} %`], what === "slow" ? ` on hidden years. ${num(100 * A.convincing.slow, 0)} % of them gain more than ${num(A.clear, 0)}.` : ` of the series gain more than ${num(A.clear, 0)} nats.`); }; show();
}

// ---- the map, from the whole record and from its halves
function map(box, alt) {
  const M = DATA.map, E = Object.fromEntries(["whole", "first", "second"].map((k) => [k, unpack(M[k], Int16Array)])), e = (c, k) => E[what][3 * c + k] / 10; let what = "first", pick = -1;
  const show = choose(box, [["whole", "All years"], ["first", `Until ${DATA.halves - 1}`], ["second", `Since ${DATA.halves}`]], what, (k) => { what = k; go(); });
  const p = chart(box, alt, M, () => [1, -1, "−40 %", "+40 %", "change for 1 °C in the Pacific"], (c) => -e(c, 0) / 40, (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...M.places[DATA.place]);
  const go = () => { p.redraw(); say(out, `In ${p.named(pick)}, 1 °C more in the Pacific of the summer changes the wettest five days of the autumn by `, [`${signed(e(pick, 0), 0)} %`], ` (${num(e(pick, 1), 0)} to ${num(e(pick, 2), 0)}). Tap another cell.`); }; p.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { record, search, lags, map, atlantic, wiggles };
