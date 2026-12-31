// ---- tutorial 14.4: summers that are hot and dry at once
const M = DATA.station, YEARS = DATA.years, seasons = YEARS.map((y, t) => ({ y, heat: M.heat[t], rain: M.rain[t] })).filter((s) => s.heat > 0), deg = (v, d = 1) => `${num(v, d)} °C`, mm0 = (v) => `${num(v, 0)} mm`;
const yearsOf = (v) => (v < 10 ? num(v, 1) : v < 1e5 ? count(+v.toPrecision(2)) : "more than 100,000"), old = (y) => y < 1988;

// ---- the summers of one station, and two lines
function summers(box, alt) {
  const tools = make("div", box, "tools"), hs = seasons.map((s) => s.heat).sort((a, b) => a - b), rs = seasons.map((s) => s.rain).sort((a, b) => a - b); let g, near = null;
  const h = slider(tools, "Hot: warmer than", 27.5, 34, 0.1, +num(quantile(hs, 0.8)), (v) => deg(v)), r = slider(tools, "Dry: less rain than", 10, 200, 5, Math.round(quantile(rs, 0.2) / 5) * 5, (v) => mm0(v));
  const p = plot(box, alt, (W) => { const H = Math.min(W, 420); g = frame(W, H, [26, 35], [0, 260], { yticks: range(0, 250, 50), xticks: range(26, 34, 2).map((v) => [v, String(v)]), x: "mean of the daily maxima, June to August, °C", y: "rain from May to August, mm" }); const [a, b] = [h.value, r.value]; return [H, g.s + `<rect x="${g.X(a)}" y="${g.Y(b)}" width="${g.X(35) - g.X(a)}" height="${g.Y(0) - g.Y(b)}" fill="var(--f1)" opacity="0.16"/><path d="M${g.X(a)} ${g.Y(0)}V${g.Y(260)}M${g.X(26)} ${g.Y(b)}H${g.X(35)}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + seasons.map((s) => dot(g.X(s.heat), g.Y(s.rain), old(s.y) ? "f4" : "f1", s === near ? 7 : 4)).join("") + (near ? text(g.X(near.heat) + (near.heat > 34 ? -9 : 9), g.Y(near.rain) - 6, String(near.y), near.heat > 34 ? "end" : "start") : "")]; });
  const out = quiet(box); key(box, [["f4", "summers until 1987", "dot"], ["f1", "summers since 1988", "dot"]]);
  const go = () => { h.put(); r.put(); p.redraw(); const n = seasons.length, A = seasons.filter((s) => s.heat > h.value), B = seasons.filter((s) => s.rain < r.value), C = A.filter((s) => s.rain < r.value); say(out, `Of ${n} summers, ${A.length} are hot, ${B.length} are dry, and `, [`${C.length} are both`], `. If the two had nothing to do with each other, it would be ${num((A.length * B.length) / n, 1)}. `, near ? `${near.y}: ${deg(near.heat)} and ${mm0(near.rain)}.` : ""); };
  h.input.oninput = go; r.input.oninput = go; hover(p.svg, (x, y) => { const d = seasons.map((s) => Math.hypot(g.X(s.heat) - x, g.Y(s.rain) - y)); near = seasons[d.indexOf(Math.min(...d))]; go(); }, () => {}); go();
}

// ---- both, or at least one: joint return periods against the correlation
function periods(box, alt) {
  const B = DATA.joint, tools = make("div", box, "tools"), l = slider(tools, "Correlation of heat and drought", 0, B.rho.length - 1, 1, nearest(B.rho, -M.law.rho[0][0]), (v) => num(B.rho[v], 2)); let k = B.periods.indexOf(10); const show = choose(box, B.periods.map((v, i) => [i, `Each 1 in ${v}`]), k, (v) => { k = +v; go(); });
  const p = plot(box, alt, (W) => { const H = 290, T = B.periods[k], lo = Math.log10(T / 2), hi = Math.log10(T * T), f = board(W, H, [0, 1], [lo - 0.05, hi + 0.08], { left: 44, yticks: [1, 2, 5, 10, 20, 50, 100, 200, 400].map(Math.log10), ytext: (v) => count(10 ** v), xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(v, 2)]), x: "correlation of heat and drought", y: "return period, years" }), at = (c) => B.both[k].map((q) => f.Y(Math.log10(c(q)))); return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(Math.log10(T))}" y2="${f.Y(Math.log10(T))}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + line(path(B.rho.map(f.X), at((q) => 1 / q)), "f1", 2.8) + line(path(B.rho.map(f.X), at((q) => 1 / (2 / T - q))), "f4", 2.8) + upright(f, H, f.X(B.rho[l.value]), "muted")]; });
  const out = quiet(box); key(box, [["f1", "hot and dry"], ["f4", "hot or dry"], ["ink", "each by itself (dashed)"]]);
  const go = () => { l.put(); p.redraw(); const T = B.periods[k], q = B.both[k][l.value]; say(out, `Hot and dry in the same summer: once in `, [`${num(1 / q, 0)} years`], `. Hot or dry: once in `, [`${num(1 / (2 / T - q), 1)} years`], "."); }; l.input.oninput = go; show(); go();
}

// ---- the correlation at each station
function map(box, alt) {
  let s = one(M.name); const far = 0.7, m = stationMap(box, alt, (i) => ({ colour: DATA.rho[i] < -1 ? "var(--rule)" : twoWays(-DATA.rho[i] / far), picked: i === s })), out = quiet(box); key(box, [["f1", "dry summers are hot", "dot"], ["panel", "no link", "dot"], ["f4", "dry summers are cool", "dot"]]);
  const go = () => { m.redraw(); DATA.rho[s] < -1 ? say(out, `${NAMES[s]} has only ${DATA.count[s]} summers with both, too few.`) : say(out, `${NAMES[s]}, ${DATA.count[s]} summers: the correlation of heat and rain is `, [num(DATA.rho[s], 2)], "."); }; m.pick((i) => { s = i; go(); }); go();
}

// ---- the same lines in a warmer climate
function warming(box, alt) {
  const R = M.moving, xs = R.map((r) => r.year), WAYS = [["hot", "hot", "f1"], ["dry", "dry", "f4"], ["both", "both", "ink"]]; let k = xs.length - 1, f;
  const p = plot(box, alt, (W) => { const H = 300; f = board(W, H, [xs[0], xs.at(-1)], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: yearAxis(xs[0], xs.at(-1), W), x: "year", y: "chance in a year, %" }); return [H, f.s + WAYS.map(([w, , h]) => band(f, xs, R.map((r) => r[w]), h, 0.15) + middle(f, xs, R.map((r) => r[w]), h, 2.6)).join("") + upright(f, H, f.X(xs[k]), "muted")]; });
  const out = quiet(box); key(box, WAYS.map(([, w, h]) => [h, w])); const go = () => { p.redraw(); const r = R[k]; say(out, `${r.year}: hotter than ${deg(M.lines[0])} in `, [per100(r.hot[0])], ` of the summers, drier than ${mm0(M.lines[1])} in ${per100(r.dry[0])}, and both in `, [per100(r.both[0], r.both[0] < 0.02 ? 1 : 0)], "."); }, move = (i) => { k = clamp(i, 0, xs.length - 1); go(); }; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(k + d)); go();
}

// ---- how many stations have such a summer in each year
function shares(box, alt) {
  let k = YEARS.indexOf(2022), f; const D = DATA.share, H1 = 240;
  const p = plot(box, alt, (W) => { f = board(W, H1, [YEARS[0] - 0.6, YEARS.at(-1) + 0.6], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: yearAxis(YEARS[0], YEARS.at(-1), W), x: "summer", y: `share of ${DATA.stations} stations, %` }); const w = Math.max(1.5, (f.X(1) - f.X(0)) * 0.8); return [H1, f.s + YEARS.map((y, i) => { const x = f.X(y) - w / 2, bar = (v, c, o) => `<rect x="${x.toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${c})" opacity="${o}"/>`; return bar(D.hot[i], "f1", i === k ? 0.6 : 0.3) + bar(D.both[i], "ink", i === k ? 1 : 0.75); }).join("")]; });
  const out = quiet(box); key(box, [["f1", "hot", "band"], ["ink", "hot and dry", "band"]]); const go = () => { p.redraw(); say(out, `${YEARS[k]}: hot at ${per100(D.hot[k])} of the stations, dry at ${per100(D.dry[k])}, and both at `, [per100(D.both[k])], "."); }, move = (i) => { k = clamp(i, 0, YEARS.length - 1); go(); }; sweep(p, () => f, YEARS, move); arrows(p.svg, (d) => move(k + d)); go();
}

const FIGURES = { summers, periods, map, warming, shares };
