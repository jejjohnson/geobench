// ---- tutorial 11.3: one hidden curve for the hottest day of the year at 41 stations of AEMET
const YRS = range(FIRST, LAST, 1), S = DATA.stations, MANY = S.name.length, longDelay = (v) => (v < 10 ? num(v, 1) : num(v, 0)) + " years";
const rangeWords = ([, a, b]) => (b > 85 ? `${num(a, 0)} years or more` : `${num(a, 0)} to ${num(b, 0)} years`);
const metres = (i) => `${count(S.altitude[i])} m`;

// the stations on the map, and the record of one of them
function gauges(box, alt) {
  let pick = Math.max(0, S.name.findIndex((n) => n.startsWith("Zaragoza"))), what = "curve"; const M = DATA.map, rise = DATA.moved.box.map((r) => r[0]);
  const m = chart(box, "The stations on a map of Iberia, coloured by how much their location rose from 1950 to 2025", M, () => [0, 1, "0 °C", "6 °C", "how much the location rose from 1950 to 2025"], () => 0, (f) => S.cell.map((c, i) => `<circle cx="${f.x(c).toFixed(1)}" cy="${f.y(c).toFixed(1)}" r="${i === pick ? 8 : 5.5}" style="fill:${twoWays(rise[i] / 6)}" stroke="var(--ink)" stroke-width="${i === pick ? 2.4 : 1}"/>`).join(""));
  const show = choose(box, [["curve", "The curve"], ["push", "The curve and the push of the year"]], what, (k) => { what = k; go(); });
  const p = plot(box, alt, (W) => {
    const Y = DATA.records[pick], there = Y.filter((v) => v !== null), lo = Math.floor(Math.min(...there)) - 1, hi = Math.ceil(Math.max(...there)) + 1, H = 260, f = frame(W, H, [FIRST - 1, LAST + 1], [lo, hi], { yticks: range(Math.ceil(lo / 4) * 4, hi, 4).filter((v) => v <= hi), xticks: yearAxis(FIRST, LAST, W), x: "year", y: "hottest day of the year, °C" }), F = DATA.fits.box, base = DATA.curves.box.map((r) => F.level[pick] + F.loading[pick] * r[0]), px = YRS.map(f.X);
    return [H, f.s + (what === "push" ? line(path(px, base.map((v, t) => f.Y(v + DATA.push[t][0]))), "f1", 1.6) : "") + line(path(px, base.map(f.Y)), "f4", 2.8) + Y.map((v, t) => (v === null ? "" : dot(px[t], f.Y(v), "ink", 3))).join("")];
  });
  const out = quiet(box); key(box, [["ink", "hottest day of a year", "dot"], ["f4", "location: level and curve"], ["f1", "with the push of the year"]]);
  const go = () => { m.redraw(); p.redraw(); say(out, [S.name[pick]], ` (${metres(pick)}): the location rose by `, [`${num(rise[pick], 1)} °C`], ` (${both(DATA.moved.box[pick])}).`); };
  m.onCell((c) => { const near = S.cell.map((d, i) => [i, Math.hypot(m.f.x(c) - m.f.x(d), m.f.y(c) - m.f.y(d))]).sort((a, b) => a[1] - b[1]); pick = near[0][1] < 1 && near[1][1] < 1 && near[0][0] === pick ? near[1][0] : near[0][0]; go(); }); show();
}

function push(box, alt) {
  let year = 2003, f; const P = DATA.push;
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [FIRST - 1, LAST + 1], [-4, 4], { yticks: [-4, -2, 0, 2, 4], xticks: yearAxis(FIRST, LAST, W), x: "year", y: "push on all stations, °C" }); const w = (f.X(1) - f.X(0)) * 0.72; return [H, f.s + P.map(([m], t) => `<rect x="${(f.X(FIRST + t) - w / 2).toFixed(1)}" y="${f.Y(Math.max(m, 0)).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.abs(f.Y(m) - f.Y(0)).toFixed(1)}" fill="var(--${m > 0 ? "f1" : "f4"})" opacity="${FIRST + t === year ? 1 : 0.6}"/>`).join("") + line(`M${f.X(year)} ${f.Y(P[year - FIRST][1])}V${f.Y(P[year - FIRST][2])}`, "ink", 2)]; });
  const out = quiet(box), go = () => { p.redraw(); const r = P[year - FIRST]; say(out, `${year}: the hottest day of all stations moved by `, [`${signed(r[0], 1)} °C`], ` (${signed(r[1], 1)} to ${signed(r[2], 1)}), away from the curve.`); }, move = (t) => { year = clamp(t, FIRST, LAST); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

const WITH = [["bare", "Without the push"], ["box", "With the push"]];
function delay(box, alt) {
  let who = "bare"; const show = choose(box, WITH, who, (k) => { who = k; go(); });
  const p = plot(box, alt, (W) => { const bars = DATA.bars[who], H = 270, u = (v) => Math.log10(v), w = 2 / bars.length, f = frame(W, H, [0, 2], [0, 40], { yticks: [0, 10, 20, 30, 40], xticks: [1, 2, 5, 10, 20, 50, 100].map((v) => [u(v), String(v)]), x: "delay τ, years", y: "chance, %" }); return [H, f.s + bars.map((b, i) => `<rect x="${(f.X(i * w) + 1).toFixed(1)}" y="${f.Y(100 * b).toFixed(1)}" width="${(f.X(w) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(0) - f.Y(100 * b)).toFixed(1)}" fill="var(--f4)" opacity="0.85"/>`).join("") + line(`M${f.X(0)} ${f.Y(100 / bars.length)}H${f.X(2)}`, "ink", 1.6, 'stroke-dasharray="5 4"')]; });
  const out = quiet(box); key(box, [["f4", "after the data", "band"], ["ink", "before: every delay as likely"]]);
  const go = () => { p.redraw(); const r = DATA.delays[who]; say(out, "The delay, with 90 %: ", [rangeWords(r)], "."); }; show();
}

const CURVES = [["box", "Box"], ["network", "Network"], ["line", "Line"], ["bare", "Box, without the push"]];
function curve(box, alt) {
  let who = "box"; const show = choose(box, CURVES, who, (k) => { who = k; go(); });
  const p = plot(box, alt, (W) => { const H = 310, f = frame(W, H, [FIRST - 1, LAST + 1], [-2.6, 3.4], { yticks: [-2, -1, 0, 1, 2, 3], xticks: yearAxis(FIRST, LAST, W), x: "year", y: "hidden curve, °C" }); return [H, f.s + CURVES.slice(0, 3).filter(([k]) => k !== who).map(([k]) => line(path(YRS.map(f.X), DATA.curves[k].map((r) => f.Y(r[0]))), "muted", 1.3, 'stroke-dasharray="4 4"')).join("") + within(f, YRS, DATA.curves[who], "f4")]; });
  const out = quiet(box); key(box, [["f4", "the hidden curve, and 90 %", "band"], ["muted", "the other ones"]]);
  const go = () => { p.redraw(); const r = DATA.rises[who]; say(out, `From ${FIRST} to ${LAST} it rises by `, [`${num(r[0], 1)} °C`], ` (${both(r)}).`); }; show();
}

function moved(box, alt) {
  const O = DATA.moved.own, B = DATA.moved.box, order = range(0, MANY - 1, 1).slice(0, MANY).sort((i, j) => B[j][0] - B[i][0]), mean = DATA.rises.box[0]; let pick = 0, f;
  const p = plot(box, alt, (W) => {
    const row = 13, H = 52 + MANY * row; f = frame(W, H, [-1, 8], [0, MANY], { yticks: [], left: 6, xticks: range(0, 8, 2).filter((v) => v <= 8).map((v) => [v, String(v)]), x: "how much the location rose from 1950 to 2025, °C", y: "a station in each row" });
    return [H, f.s + line(`M${f.X(mean)} ${f.T}V${H - f.B}`, "f4", 1.2, 'stroke-dasharray="4 4"') + order.map((i, n) => { const y = f.T + (n + 0.5) * ((H - f.T - f.B) / MANY), bar = ([m, a, b], k, dy, w) => line(`M${f.X(Math.max(a, -1)).toFixed(1)} ${(y + dy).toFixed(1)}H${f.X(Math.min(b, 8)).toFixed(1)}`, k, w) + dot(f.X(m), y + dy, k, n === pick ? 4 : 2.8); return (n === pick ? `<rect x="${f.L}" y="${(y - row / 2).toFixed(1)}" width="${W - f.L - f.R}" height="${row}" fill="var(--panel)"/>` : "") + bar(O[i], "f1", -2.4, 1.4) + bar(B[i], "f4", 2.4, 2.4); }).join("")];
  });
  const out = quiet(box); key(box, [["f1", "each station on its own"], ["f4", "all together"]]);
  const go = () => { p.redraw(); const i = order[pick]; say(out, [S.name[i]], ` (${metres(i)}): on its own ${num(O[i][0], 1)} °C (${both(O[i])}), together `, [`${num(B[i][0], 1)} °C`], ` (${both(B[i])}).`); };
  p.svg.addEventListener("click", (e) => { const [, y] = at(p.svg, e), H = 52 + MANY * 13; pick = clamp(Math.floor(((y - f.T) / (H - f.T - f.B)) * MANY), 0, MANY - 1); go(); }); arrows(p.svg, (d) => { pick = clamp(pick + d, 0, MANY - 1); go(); }); go();
}

function left(box, alt) {
  let who = "bare"; const show = choose(box, WITH, who, (k) => { who = k; go(); }), A = DATA.apart, bins = [[0, 100], [100, 200], [200, 300], [300, 450], [450, 600], [600, 900]], mean = (v) => v.reduce((a, b) => a + b, 0) / v.length, of = ([a, b]) => mean(DATA.left[who].filter((_, i) => A[i] >= a && A[i] < b));
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, 1050], [-0.65, 1], { yticks: [-0.5, 0, 0.5, 1], digits: 1, xticks: [0, 200, 400, 600, 800, 1000].map((v) => [v, count(v)]), x: "distance of the two stations, km", y: "correlation of what is left" }); return [H, f.s + DATA.left[who].map((v, i) => `<circle cx="${f.X(A[i]).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="2" fill="var(--muted)" opacity="0.5"/>`).join("") + line(path(bins.map(([a, b]) => f.X((a + b) / 2)), bins.map((b) => f.Y(of(b)))), "f1", 3)]; });
  const out = quiet(box); key(box, [["muted", "two stations", "dot"], ["f1", "mean at that distance"]]);
  const go = () => { p.redraw(); say(out, "Closer than 200 km the mean correlation is ", [num(of([0, 200]), 2)], `, and beyond 600 km ${num(of([600, 2000]), 2)}.`); }; show();
}

const FIGURES = { gauges, push, delay, curve, moved, left };
