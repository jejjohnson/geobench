// ---- tutorial 32.3: where, when and how fast methane burns
const S = D.speed, E = D.eaten, M = D.months, L = D.lasts, W = [["all", "f1", "the full model"], ["steady_loss", "f4", "a fire that burns the same all year"], ["steady_taps", "f2", "sources that are the same all year"]];
const DAY15 = range(0, 12, 1);

// the speed of the reaction
function speed(box, alt) {
  const at = (t) => S.speed[S.warm.indexOf(t)]; curves(box, alt, { x: S.warm, first: 4, ticks: every(200, 300, 25), xlab: "warmth of the air, K", ylab: "speed of the reaction, 10⁻¹⁵ cm³/s", y: [0, 8], rows: every(0, 8, 2), lines: () => [{ y: S.speed, colour: "f1" }], tell: (i) => [`At ${S.warm[i]} K (${num(S.warm[i] - 273.15, 0)} °C) the speed is `, [num(S.speed[i], 2)], `. At 290 K it's ${num(at(290) / S.speed[i], 1)} times that.`] });
}

// OH through the year
function sunlight(box, alt) {
  const names = [["oh", "OH", 20, (v) => `${num(v, 1)} × 10⁵ in a cm³`, "20 × 10⁵ of them in a cm³"], ["rate", "how fast methane goes", 30, (v) => `${num(v, 0)} % a year`, "30 % a year"]]; let w = 0, out, go, hit = null; const tools = make("div", box, "tools");
  const map = section(box, alt, { x: DAY15, y: WALL, xticks: MONTH.map((m, k) => [k + 0.5, m[0]]), yticks: latTicks, left: 50, xlab: "month", ylab: "latitude", shade: (r, c) => M[names[w][0]][c][r] / names[w][2], point: (r, c) => { hit = [r, c]; go(); } }); const legend = make("div", box); out = quiet(box);
  go = () => { map(); legend.replaceChildren(); key(legend, [["f1", `${names[w][1]}, full colour at ${names[w][4]}`, "dot"]]); hit ? say(out, `${MONTH[hit[1]]}, ${side(rowAt(hit[0]), "S", "N")}: `, [names[w][3](M[names[w][0]][hit[1]][hit[0]])], ".") : say(out, "Point at a month and a latitude. All means are over the air below the lid of the weather."); };
  pick(tools, ["OH itself", "what it does to methane"], 0, (k) => { w = k; if (go) go(); }); go();
}

// the picture of the fire
function where(box, alt) {
  const tools = make("div", box, "tools"), month = slider(tools, "month", 0, 11, 1, 6, (k) => MONTH[k]), v = maps2(E); let hit = null, go; player(tools, month, 12, () => go(), 500);
  const map = section(box, alt, { x: WALL, y: range(D.rungs[0], D.rungs[1] - 1, D.rungs[2]), xticks: latTicks, yticks: every(0, 15, 5), xlab: "latitude", ylab: "height, km", shade: (r, c) => v(month.value, r, c) / E.top / SIZE[c] * 0.07, point: (r, c) => { hit = [r, c]; go(); } }); key(box, [["f1", "methane that burns, for the same area and height everywhere", "dot"]]); const out = quiet(box);
  go = () => { map(); say(out, `In ${MONTH[month.value]} methane burns at `, [`${num(D.by_month[month.value], 0)} Tg a year`], "."); if (hit) out.append(` ${num(100 * v(month.value, ...hit) / (D.by_month[month.value] * 30 / 365), 2)} % of it goes at ${side(rowAt(hit[1]), "S", "N")}, between ${hit[0]} and ${hit[0] + 1} km.`); }; moved([month], go);
}
const maps2 = (e) => { const v = opened(e); return (m, r, c) => v[(+m * e.rows + r) * ROWS + c]; };

// a season at a station
function seasons(box, alt) {
  const list = D.sites.map((s, k) => [s, k]).filter(([s]) => D.words[s.site]).sort((a, b) => b[0].lat - a[0].lat), x = range(0, 11, 1);
  views(box, list.map(([s]) => D.words[s.site]), 0, list.map(([s, k]) => (h) => { const top = Math.ceil(Math.max(...[D.seen[k][0].map((v, i) => Math.abs(v) + D.seen[k][1][i]), ...W.map(([n]) => D.says[n][k].map(Math.abs))].flat()) / 10) * 10; curves(h, k === list[0][1] ? alt : `The season of methane at ${D.words[s.site]}`, { x, first: 7, ticks: monthTicks, xlab: "month", ylab: "ppb from the mean of the year", y: [-top, top], rows: [-top, -top / 2, 0, top / 2, top].map((v) => [v, more(v)]), lines: () => [{ y: D.says.steady_taps[k], colour: "f2" }, { y: D.says.steady_loss[k], colour: "f4" }, { y: D.says.all[k], colour: "f1", width: 2.8 }, { y: D.seen[k][0], lo: D.seen[k][0].map((v, i) => v - D.seen[k][1][i]), hi: D.seen[k][0].map((v, i) => v + D.seen[k][1][i]), colour: "ink", dots: true, width: 1.3 }], keys: [["ink", "flasks, and how much years differ"], ...W.map(([, c, w]) => [c, w])], tell: (i) => [`${D.words[s.site]} (${side(s.lat, "S", "N")}) in ${MONTH[i]}: flasks `, [`${more(D.seen[k][0][i])} ppb`], `, full model ${more(D.says.all[k][i])}, steady fire ${more(D.says.steady_loss[k][i])}, steady sources ${more(D.says.steady_taps[k][i])}.`] }); }));
}

// how well each model has the season, station by station
function misses(box, alt) {
  const x = D.sites.map((s) => s.lat), order = [...x.keys()].sort((a, b) => x[a] - x[b]), q = (v) => order.map((k) => v[k]), lat = q(x);
  curves(box, alt, { x: lat, first: 3, ticks: latTicks, xlab: "latitude of the station", ylab: "typical miss in the season, ppb", y: [0, 36], rows: every(0, 30, 10), lines: () => [], more: (f) => [["size", "muted"], ["steady_taps", "f2"], ["steady_loss", "f4"], ["all", "f1"]].map(([n, c]) => dotsOf(f, lat, q(n === "size" ? D.size : D.miss[n]), c, 3.4)).join(""), keys: [["f1", "the full model", "dot"], ["f4", "a fire that burns the same all year", "dot"], ["f2", "sources that are the same all year", "dot"], ["muted", "no season at all", "dot"]], tell: (i) => { const k = order[i], s = D.sites[k]; return [`${s.site.toUpperCase()}, ${side(s.lat, "S", "N")}: the full model misses by `, [ppb(D.miss.all[k], 1)], `, a steady fire by ${ppb(D.miss.steady_loss[k], 1)}, steady sources by ${ppb(D.miss.steady_taps[k], 1)}, and no season at all by ${ppb(D.size[k], 1)}.`]; } });
}

const FIGURES = { speed, sunlight, where, seasons, misses };
