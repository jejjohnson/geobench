// ---- tutorial 13.5: a level and a trend that are maps, and summers that are maps too
const S5 = DATA.stations, N5 = S5.names.length, [Y0, Y1] = DATA.years, YEARS = Y1 - Y0 + 1, WARM = DATA.warming, C1 = (v, d = 1) => `${num(v, d)} °C`, IBERIA = DATA.map, NC5 = unpack(IBERIA.row, Uint8Array).length;
const PUSH = unpack(DATA.pushes, Int8Array), MONTHS = unpack(DATA.months, Int16Array), warms = (v) => (v - DATA.pace) / 2.5, ENDS5 = [-1, 1, `${num(DATA.pace - 2.5, 1)}`, `${num(DATA.pace + 2.5, 1)}`, "°C for each degree of the globe"];
const dots5 = (f, colour, picked = -1, r = 4.4) => S5.lat.map((la, i) => bead(...spot(f, IBERIA, la, S5.lon[i]), i === picked ? 7.5 : r, `style="fill:${twoWays(clamp(colour(i), -1, 1))}" stroke="var(--ink)" stroke-width="${i === picked ? 2.4 : 0.7}"`)).join("");
const nearest5 = (la, lo) => S5.lat.reduce((b, v, i) => (Math.hypot(v - la, S5.lon[i] - lo) < Math.hypot(S5.lat[b] - la, S5.lon[b] - lo) ? i : b), 0), ROW5 = unpack(IBERIA.row, Uint8Array), COL5 = unpack(IBERIA.column, Uint8Array), place5 = (c) => [IBERIA.corner[0] + ROW5[c] / 4, IBERIA.corner[1] + COL5[c] / 4];

// ---- a station's summers, and the line through them
function record(box, alt) {
  let s = S5.names.findIndex((n) => n.toUpperCase().includes(DATA.start)); const map = chart(box, "Map of the stations, coloured by the trend of each one's own record", IBERIA, () => ENDS5, () => 0, (f) => dots5(f, (i) => warms(S5.alone[i][0]), s));
  const p = plot(box, alt, (W) => {
    const H = 270, T = range(0, YEARS - 1, 1).map((t) => [0, 1, 2, 3].map((m) => MONTHS[(s * YEARS + t) * 4 + m]).map((v) => (v > -999 ? v / 10 : null))), tops = T.map((r) => (r.some((v) => v === null) ? null : Math.max(...r))), all = T.flat().filter((v) => v !== null), lo = Math.floor(Math.min(...all) / 5) * 5, hi = Math.ceil(Math.max(...all) / 5) * 5, f = frame(W, H, [Y0 - 1, Y1 + 1], [lo, hi], { yticks: range(lo, hi, 5), xticks: yearAxis(Y0, Y1, W), x: "year", y: "hottest day of each month, °C" });
    let d = ""; T.forEach((r, t) => r.forEach((v) => { if (v !== null) d += dot(f.X(Y0 + t), f.Y(v), "muted", 1.7); })); const own = S5.alone[s], see = WARM.map((w, t) => [Y0 + t, S5.mean[s] + own[0] * (w - S5.at[s])]);
    return [H, f.s + `<g opacity="0.55">${d}</g>` + tops.map((v, t) => (v === null ? "" : dot(f.X(Y0 + t), f.Y(v), "ink", 3))).join("") + line(path(see.map((q) => f.X(q[0])), see.map((q) => f.Y(q[1]))), "f1", 2.4)];
  });
  const out = quiet(box); key(box, [["ink", "the hottest day of the summer", "dot"], ["muted", "of each month", "dot"], ["f1", "a line that follows the globe"]]);
  const go = () => { map.redraw(); p.redraw(); const [b, e] = S5.alone[s]; say(out, `${S5.names[s]}, ${S5.count[s]} summers: `, [`${num(b, 1)} °C`], ` for each degree of the globe (${both([b, b - 1.645 * e, b + 1.645 * e], 1)}).`); }; map.onCell((c) => { s = nearest5(...place5(c)); go(); }); go();
}

// ---- the push of a summer
function summers(box, alt) {
  const tools = make("div", box, "tools"), l = slider(tools, "Summer", Y0, Y1, 1, DATA.summer, (v) => String(v)), at = (c, y) => PUSH[(y - Y0) * NC5 + c] / 25;
  const map = chart(box, alt, IBERIA, () => [-1, 1, "−4 °C", "+4 °C", "how much hotter this summer was than its climate"], (c) => at(c, +l.value) / 4);
  const p = plot(box, "The push of each summer, as a mean over the stations", (W) => { const H = 170, f = frame(W, H, [Y0 - 1, Y1 + 1], [-4, 4], { yticks: [-4, -2, 0, 2, 4], xticks: yearAxis(Y0, Y1, W), x: "year", y: "mean over the stations, °C" }); return [H, f.s + DATA.summers.map((r, t) => { const on = Y0 + t === +l.value; return `<line x1="${f.X(Y0 + t).toFixed(1)}" x2="${f.X(Y0 + t).toFixed(1)}" y1="${f.Y(0)}" y2="${f.Y(r[0]).toFixed(1)}" stroke="var(--${on ? "f1" : "f4"})" stroke-width="${on ? 5 : 3}"/>`; }).join("")]; });
  const out = quiet(box), go = () => { l.put(); map.redraw(); p.redraw(); const y = +l.value, v = range(0, NC5 - 1, 1).map((c) => at(c, y)), r = DATA.summers[y - Y0]; say(out, `${y}: `, [`${signed(r[0])} °C`], ` over all stations (${both(r, 1)}). On the map from ${signed(Math.min(...v))} to ${signed(Math.max(...v))} °C.`); }; l.input.oninput = go; go();
}

// ---- how fast each place warms
function trends(box, alt) {
  let view = "alone", c; const VIEWS = { alone: "Stations alone", map: "The map", sure: "How unsure" }, T = DATA.slope, wide = T.map((r) => r[2] - r[1]), a = Math.min(...wide), b = Math.max(...wide), show = choose(box, Object.entries(VIEWS), view, (v) => { view = v; go(); });
  const map = chart(box, alt, IBERIA, () => (view === "sure" ? [-1, 1, num(a, 1), num(b, 1), "width of the 90 % range, °C for each degree"] : ENDS5), (i) => (view === "alone" ? 0 : view === "map" ? warms(T[i][0]) : (2 * (wide[i] - a)) / (b - a) - 1), (f) => (view === "alone" ? dots5(f, (i) => warms(S5.alone[i][0])) : ringed(f, c)));
  const out = quiet(box), go = () => { map.redraw(); if (view === "alone") { const v = S5.alone.map((r) => r[0]).sort((x, y) => x - y); say(out, "Each station by itself: from ", [`${num(v[0], 1)} to ${num(v.at(-1), 1)} °C`], " for each degree of the globe."); } else say(out, `At ${map.named(c)}: `, [`${num(T[c][0], 1)} °C`], ` for each degree of the globe (${both(T[c], 1)}).`); }; map.onCell((i) => { c = i; if (view !== "alone") go(); }); c = map.near(...DATA.ask); show();
}

// ---- the map at a warming that you choose
function warmer(box, alt) {
  let c; const tools = make("div", box, "tools"), now = WARM.at(-1), l = slider(tools, "The globe is warmer by", 0.2, 2, 0.05, 0.3, (v) => C1(+v, 2)), hot = (i) => DATA.level[i] + DATA.slope[i][0] * (+l.value - DATA.middle);
  const map = chart(box, alt, IBERIA, () => [-1, 1, "30 °C", "46 °C", "location of the hottest day"], (i) => (hot(i) - 38) / 8, (f) => ringed(f, c));
  const out = quiet(box), go = () => { l.put(); map.redraw(); const v = range(0, NC5 - 1, 1).map(hot), x = +l.value; say(out, `At ${map.named(c)}: `, [C1(hot(c))], `. On ${num((100 * v.filter((q) => q > DATA.over).length) / NC5, 0)} % of the land it's above ${DATA.over} °C.${x > now + 0.03 ? " The globe hasn't been there yet: a straight line speaks." : ""}`); }; l.input.oninput = go; map.onCell((i) => { c = i; go(); }); c = map.near(...DATA.ask); go();
}

// ---- summers that the fit hasn't seen
function ahead(box, alt) {
  let k = "apart", f; const A = DATA.ahead, VIEWS = { apart: "No push", map: "Summers that are maps" }, show = choose(box, Object.entries(VIEWS), k, (v) => { k = v; go(); }), inside = (t) => { const r = A.models[k][t]; return A.truth[t] > r[1] && A.truth[t] < r[2]; };
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [A.cut - 1, Y1 + 1], A.range, { yticks: range(...A.range, 2), xticks: range(A.cut + 4, Y1, 5).map((v) => [v, String(v)]), x: "summer", y: "mean over the stations, °C" }); const xs = A.truth.map((_, t) => A.cut + t); return [H, f.s + band(f, xs, A.models[k], "f4", 0.25) + middle(f, xs, A.models[k], "f4") + A.truth.map((v, t) => dot(f.X(xs[t]), f.Y(v), inside(t) ? "ink" : "f1", inside(t) ? 3.6 : 5)).join("")]; });
  const out = quiet(box); key(box, [["f4", "told before the summer, 90 %", "band"], ["ink", "inside", "dot"], ["f1", "outside", "dot"]]); const go = () => { p.redraw(); const n = A.truth.filter((_, t) => inside(t)).length; say(out, [`${n} of ${A.truth.length} summers`], ` are inside their 90 % range, and ${num(0.9 * A.truth.length, 0)} should be.`); }; show();
}

const FIGURES = { record, summers, trends, warmer, ahead };
