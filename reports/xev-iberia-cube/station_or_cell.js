// ---- tutorial 23.4: a gauge, and the cell above it
const G = DATA.gauges, inMm = inLogs(50, 250), PLACES = { all: "All pairs", sea: "Near the Mediterranean", inland: "Elsewhere" };

// ---- the wettest day of each year, twice
function city(box, alt) {
  let k = "years", i = DATA.city.years.indexOf(1956), f; const C = DATA.city, Y = C.years, high = 280, show = choose(box, [["years", "Year by year"], ["pairs", "One against the other"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const H = 290; if (k === "years") { f = frame(W, H, [1949, 2025], [0, high], { yticks: [0, 50, 100, 150, 200, 250], xticks: yearAxis(1950, 2025, W), x: "year", y: "wettest day of the year, mm" }); return [H, f.s + Y.map((y, n) => `<path d="M${f.X(y).toFixed(1)},${f.Y(C.gauge[n]).toFixed(1)}V${f.Y(C.cell[n]).toFixed(1)}" stroke="var(--${n === i ? "ink" : "rule"})" stroke-width="1.3"/>` + dot(f.X(y), f.Y(C.gauge[n]), "f4", n === i ? 5.5 : 3.2) + dot(f.X(y), f.Y(C.cell[n]), "f1", n === i ? 5.5 : 3.2)).join("")]; }
    f = frame(W, H, [0, high], [0, high], { yticks: [0, 50, 100, 150, 200, 250], xticks: [0, 50, 100, 150, 200, 250].map((v) => [v, v]), x: "gauge, mm", y: "cell, mm" }); return [H, f.s + `<path d="M${f.X(0)},${f.Y(0)}L${f.X(high)},${f.Y(high)}" stroke="var(--muted)" stroke-dasharray="4 3"/>` + Y.map((_, n) => dot(f.X(C.gauge[n]), f.Y(C.cell[n]), n === i ? "f1" : "ink", n === i ? 6 : 3)).join("")]; });
  const before = box.children.length; key(box, [["f4", "gauge of València", "dot"], ["f1", "its cell in ERA5", "dot"]]); const legend = box.children[before], out = quiet(box), go = () => { legend.style.display = k === "pairs" ? "none" : ""; p.redraw(); say(out, `${Y[i]}: the gauge has `, [mm(C.gauge[i])], `, and the cell `, [mm(C.cell[i])], `. On the gauge's day the cell had ${mm(C.cell_on_day[i])}.`); };
  hover(p.svg, (x, y) => { const v = f.back(x); if (k === "years") i = Y.reduce((b, q, n) => (Math.abs(q - v) < Math.abs(Y[b] - v) ? n : b), 0); else i = Y.reduce((b, _, n) => (Math.hypot(f.X(C.gauge[n]) - x, f.Y(C.cell[n]) - y) < Math.hypot(f.X(C.gauge[b]) - x, f.Y(C.cell[b]) - y) ? n : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Y.length - 1); go(); }); show();
}

// ---- two laws for one place
function curves(box, alt) {
  let t = DATA.periods.indexOf(100), f; const P = DATA.periods, X = (T) => Math.log10(T), [A, B] = DATA.curves;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [X(2), X(200)], [0, 480], { yticks: [0, 100, 200, 300, 400], xticks: P.map((T) => [X(T), T]), x: "return period, years", y: "wettest day, mm" }); return [H, f.s + [[A, "f4"], [B, "f1"]].map(([Q, colour]) => band(f, P.map(X), Q, colour) + line(path(P.map((T) => f.X(X(T))), Q.map((q) => f.Y(q[0]))), colour, 2.2) + dot(f.X(X(P[t])), f.Y(Q[t][0]), colour, 5)).join("")]; });
  key(box, [["f4", "the gauge"], ["f1", "the cell"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `Once in ${P[t]} years: gauge ${mm(A[t][0])} (${num(A[t][1], 0)} to ${num(A[t][2], 0)}), cell ${mm(B[t][0])} (${num(B[t][1], 0)} to ${num(B[t][2], 0)}). The cell has `, [pc(B[t][0] / A[t][0])], " of the gauge."); };
  hover(p.svg, (x) => { const v = f.back(x); t = P.reduce((b, T, n) => (Math.abs(X(T) - v) < Math.abs(X(P[b]) - v) ? n : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { t = clamp(t + d, 0, P.length - 1); go(); }); go();
}

// ---- the mean over a square, from pairs of gauges
function square(box, alt) {
  let k = "all", f; const show = choose(box, Object.entries(PLACES), k, (v) => { k = v; go(); }), tools = make("div", box, "tools"), l = slider(tools, "The square is wide", 5, 100, 5, 25, (v) => `${v} km`), S = DATA.sides;
  const p = plot(box, alt, (W) => { const H = 260, pairs = DATA.pairs.filter((q) => k === "all" || q.sea === (k === "sea")), v = DATA.square[k].square; f = frame(W, H, [0, 100], [0.5, 1.03], { yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], digits: 1, xticks: [0, 20, 40, 60, 80, 100].map((q) => [q, q]), x: "distance of a pair, or side of a square, km", y: "wettest day of the mean / of a gauge" }); return [H, f.s + pairs.map((q) => `<circle cx="${f.X(q.away).toFixed(1)}" cy="${f.Y(q.ratio).toFixed(1)}" r="${(1.5 + Math.sqrt(q.years) / 2).toFixed(1)}" fill="var(--f4)" opacity="0.4"/>`).join("") + line(path([0, ...S].map((s) => f.X(s)), [1, ...v].map((q) => f.Y(q))), "f1", 2.4) + dot(f.X(l.value), f.Y(v[S.indexOf(+l.value)]), "f1", 6)]; });
  key(box, [["f4", "a pair of gauges: the wettest day of their mean", "dot"], ["f1", "a whole square, from the fitted curve"]]); const out = quiet(box), go = () => { l.put(); p.redraw(); const v = DATA.square[k]; say(out, `The wettest day of a square of ${l.value} km has `, [pc(v.square[S.indexOf(+l.value)])], ` of the rain of the wettest day at a gauge in it. For a cell of ERA5 it's ${pc(v.cell[0])} (${num(100 * v.cell[1], 0)} to ${num(100 * v.cell[2], 0)} %).`); }; l.input.oninput = go; show();
}

// ---- what is left of each gauge in its cell
function kept(box, alt) {
  let i = 0, spots = []; const shade = onLine(0.4, 1), M = DATA.map;
  const map = chart(box, alt, M, () => [-1, 1, "× 0.4", "× 1", "wettest day of the cell over that of the gauge"], () => 0, (f) => { spots = G.lat.map((la, n) => spot(f, M, la, G.lon[n])); const one = (n, r) => `<circle cx="${spots[n][0].toFixed(1)}" cy="${spots[n][1].toFixed(1)}" r="${r}" style="fill:${twoWays(clamp(shade(G.kept[n]), -1, 1))}" stroke="var(--ink)" stroke-width="${r > 5 ? 2 : 0.6}"/>`; return spots.map((_, n) => one(n, 4)).join("") + one(i, 7); });
  const out = quiet(box), go = () => { map.redraw(); say(out, `A gauge ${G.sea[i] ? "near the Mediterranean" : "away from the Mediterranean"} with ${G.years[i]} years: its wettest days have ${mm(G.top[i])} on average, and its cell `, [pc(G.kept[i])], " of that. ", `Near the Mediterranean the cells keep ${pc(DATA.means.sea[0])}, elsewhere ${pc(DATA.means.inland[0])}.`); };
  map.svg.addEventListener("click", (e) => { const [x, y] = at(map.svg, e); i = spots.reduce((b, q, n) => (Math.hypot(q[0] - x, q[1] - y) < Math.hypot(spots[b][0] - x, spots[b][1] - y) ? n : b), 0); go(); }); i = G.lat.reduce((b, la, n) => (Math.hypot(la - 39.48, G.lon[n] + 0.37) < Math.hypot(G.lat[b] - 39.48, G.lon[b] + 0.37) ? n : b), 0); go();
}

// ---- the unseen gauges against four guesses
function ways(box, alt) {
  let k = "all", f; const N = Object.entries(DATA.ways), show = choose(box, [["all", "All 596 gauges"], ["sea", "Near the Mediterranean"], ["inland", "Elsewhere"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const row = 46, L = 6, H = N.length * row + 34, X = (v) => L + (v / 45) * (W - L - 40); let s = text(X(10), H - 16, "10 % is right", "middle"); N.forEach(([m, name], n) => { const v = DATA.models[m][k][0], y = n * row; s += text(L, y + 13, name, "start", "ink") + `<rect x="${L}" y="${y + 19}" width="${(X(v) - L).toFixed(1)}" height="15" fill="var(--${m === "both" ? "f1" : "f4"})" opacity="0.85"/>` + `<line x1="${X(10)}" x2="${X(10)}" y1="${y + 16}" y2="${y + 37}" stroke="var(--ink)" stroke-width="1.6"/>` + text(X(v) + 6, y + 31, num(v, 1), "start", "ink"); }); return [H, s]; });
  const out = quiet(box), go = () => { p.redraw(); const b = DATA.models.both, g = b.gain; say(out, "Years above the 1-in-10 height, in %. With ERA5 next to the gauges and the land, the guess is better than 13.4's map by ", [`${num(g[0], 1)} nats`], ` in 100 years (${num(g[1], 1)} to ${num(g[2], 1)}).`); }; show();
}

// ---- the map of the cells, and what a gauge would say
function converted(box, alt) {
  let k = "gauge", c; const g = field(DATA.gauge_map, 10, Uint16Array), a = field(DATA.cell_map, 10, Uint16Array), n = a.length, show = choose(box, [["cell", "The cells"], ["gauge", "A gauge in the cell"], ["factor", "Gauge / cell"], ["wide", "How unsure"]], k, (v) => { k = v; go(); });
  const map = chart(box, alt, DATA.other, () => (k === "factor" ? [-1, 1, "× 1", "× 2.5", "100-year level of a gauge over that of the cell"] : k === "wide" ? [-1, 1, "× 1", "× 2.5", "high end over low end"] : [-1, 1, "50 mm", "250 mm", "wettest day in 100 years"]), (i) => clamp(k === "factor" ? onLine(1, 2.5)(g[i] / a[i]) : k === "wide" ? onLine(1, 2.5)(g[2 * n + i] / g[n + i]) : inMm(k === "cell" ? a[i] : g[i]), -1, 1), (f) => ringed(f, c));
  const out = quiet(box), go = () => { map.redraw(); say(out, `In ${map.named(c)} the cell has ${mm(a[c])}, and a gauge somewhere in it `, [mm(g[c])], ` (${num(g[n + c], 0)} to ${num(g[2 * n + c], 0)}).`); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.375, -0.375); show();
}

const FIGURES = { city, curves, square, kept, ways, converted };
