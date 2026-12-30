// ---- tutorial 9.2: how much hotter, and how much wetter, the warming made the same rare day
const [FIRST, LAST] = DATA.years, YEARS = range(FIRST, LAST, 1), EVENT = DATA.event;
const LAWS = { page: (v, x) => [v[0] + v[1] * x, Math.exp(v[2]), v[3]], both: (v, x) => [v[0] + v[1] * x, Math.exp(v[2] + v[3] * x), v[4]] };
const often = (T) => (T < 1.6 ? `in ${num(100 / T, 0)} % of the years` : `once in ${twoDigits(T)} years`), UNIT = { heat: "°C", rain: "%" }, amount = (k, v) => `${signed(v, k === "heat" ? 1 : 0)} ${UNIT[k]}`;
const OFTEN = [1, 2, 5, 10, 100, 1000].map((T) => [Math.log10(T), T === 1000 ? "1,000" : String(T)]);
const kinds = (box, start, go) => choose(box, [["heat", "The hottest day"], ["rain", "The wettest day"]], start, go);
const title = (s) => s.toLowerCase().replace(/(^|[\s/,'(])(\p{L})/gu, (_, a, b) => a + b.toUpperCase());

// ---- the two gaps between two climates
function gap(box, alt) {
  let who = "page"; const show = choose(box, [["page", "Only the location moves"], ["both", "The scale moves too"]], who, (k) => { who = k; go(); });
  const tools = make("div", box, "tools"), z = slider(tools, "A day of at least", 37, 43.5, 0.1, Math.round(10 * EVENT.height) / 10, (v) => degrees(v)), w = slider(tools, "The other climate: a globe warmer by", 0, 2, 0.05, 0, (v) => `${num(v, 2)} °C`), ts = range(0.02, 3, 0.02);
  const now = () => LAWS[who](DATA.laws[who].middle, EVENT.warming), other = () => LAWS[who](DATA.laws[who].middle, w.value), same = () => { const a = now(), b = other(); return b[0] + (b[1] / a[1]) * (z.value - a[0]); };
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [0, 3], [32, 47], { yticks: [32, 35, 38, 41, 44, 47], xticks: OFTEN, x: "comes once in … years", y: "hottest day of the year, °C" }), curve = (l, k) => line(path(ts.map(f.X), ts.map((t) => f.Y(levelOf(10 ** t, ...l)))), k, 2.8);
    const a = now(), b = other(), p1 = above(z.value, ...a), p0 = above(z.value, ...b), t1 = -Math.log10(p1), t0 = -Math.log10(Math.max(p0, 1e-9)), z0 = same(), seen = p1 > 1e-3, right = Math.min(t0, 3), far = t0 > 3;
    const y = f.Y(z.value), x = f.X(t1); return [H, f.s + inBox("gp", f, W, H, curve(b, "f4") + curve(a, "f1")) + (seen ? line(`M${x} ${y}V${f.Y(Math.max(z0, 32))}`, "f2", 3.5) + line(`M${x} ${y}H${f.X(right)}`, "f3", 3.5) + (far ? `<path d="M${f.X(3) + 2} ${y}l-9 -5v10z" fill="var(--f3)"/>` : dot(f.X(right), y, "f3", 4.5)) + (z0 > 32 ? dot(x, f.Y(z0), "f2", 4.5) : "") + dot(x, y, "f1", 6.5) : "")];
  });
  const out = quiet(box); key(box, [["f1", `climate of ${EVENT.year}`], ["f4", "the other climate"], ["f2", "how much hotter"], ["f3", "how much more often"]]);
  const go = () => { z.put(); w.put(); p.redraw(); const a = above(z.value, ...now()), b = above(z.value, ...other()), d = z.value - same(); if (a <= 1e-3) return say(out, `In the climate of ${EVENT.year} this comes less than once in 1,000 years. Try a milder day.`); say(out, `A day of ${degrees(z.value)} comes ${inYears(a)} in ${EVENT.year}. An equally rare day in the other climate has `, [degrees(same())], ", so the difference is ", [`${num(d)} °C`], ". The other climate reaches ", `${degrees(z.value)} `, [inYears(b)], "."); }; z.input.oninput = w.input.oninput = go; show();
}

// ---- the change against how rare the event is
function rarity(box, alt) {
  const T = DATA.often, ts = T.map(Math.log10); let i = T.findIndex((t) => t >= 100), f; const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [0, 3], [-2, 6], { yticks: [-2, 0, 2, 4, 6], xticks: OFTEN, x: "comes once in … years", y: "hotter because of the warming, °C" }); const band = (k, c) => { const q = DATA.laws[k].curve, px = ts.map(f.X), py = q.map((r) => r.map(f.Y)); return fill(area(px, py.map((r) => r[1]), py.map((r) => r[2])), c, 0.2) + line(path(px, py.map((r) => r[0])), c, 2.8); };
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)" stroke-width="1"/>` + inBox("ra", f, W, H, band("page", "f1") + band("both", "f4")) + upright(f, H, f.X(ts[i]))];
  });
  const out = quiet(box); key(box, [["f1", "only the location moves", "band"], ["f4", "the scale moves too", "band"]]);
  const go = () => { p.redraw(); const [a, b] = ["page", "both"].map((k) => DATA.laws[k].curve[i]); say(out, `A day that comes ${often(T[i])}: `, [`${num(a[0])} °C`], ` hotter (${both(a)}), or `, [`${num(b[0])} °C`], ` (${both(b)}) if the scale moves too.`); }, move = (n) => { i = clamp(n, 0, T.length - 1); go(); };
  hover(p.svg, (x) => { const t = f.back(x); move(ts.reduce((b, v, j) => (Math.abs(v - t) < Math.abs(ts[b] - t) ? j : b), 0)); }, () => {}); arrows(p.svg, (d) => move(i + d)); go();
}

// ---- foreseen in 2000, and what came
function ahead(box, alt) {
  let k = "heat", i = 0, f; const RANGE = { heat: [-1.5, 4], rain: [-50, 50] }, TICKS = { heat: [-1, 0, 1, 2, 3, 4], rain: [-50, -25, 0, 25, 50] };
  const show = kinds(box, k, (n) => { k = n; i = 0; go(); }), at2 = (r) => [f.X(r[0]), f.Y(r[1])], p = plot(box, alt, (W) => {
    const H = 330, R = RANGE[k], cut = (r) => r.map((v) => clamp(v, ...R)); f = frame(W, H, R, R, { yticks: TICKS[k], xticks: TICKS[k].map((v) => [v, num(v, 0)]), x: `change foreseen in 2000, ${UNIT[k]}`, y: `change that came, ${UNIT[k]}` });
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--muted)"/>` + upright(f, H, f.X(0), "muted", "") + line(`M${f.X(R[0])} ${f.Y(R[0])}L${f.X(R[1])} ${f.Y(R[1])}`, "ink", 1.4, 'stroke-dasharray="5 4"') + DATA.test[k].map((r, j) => (j === i ? "" : dot(...at2(cut(r)), k === "heat" ? "f1" : "f4", 4.2))).join("") + dot(...at2(cut(DATA.test[k][i])), "ink", 6.5)];
  });
  const out = quiet(box); key(box, [["ink", "dashed: just as foreseen"], ["f1", "a station, heat", "dot"], ["f4", "a station, rain", "dot"]]);
  const go = () => { p.redraw(); const r = DATA.test[k][i]; say(out, `${title(DATA.names[k][i])}: foreseen `, [amount(k, r[0])], ", came ", [amount(k, r[1])], "."); }, near = (x, y) => { i = DATA.test[k].reduce((b, r, j) => { const d = (q) => Math.hypot(at2(q)[0] - x, at2(q)[1] - y); return d(r) < d(DATA.test[k][b]) ? j : b; }, 0); go(); };
  hover(p.svg, near, () => {}); arrows(p.svg, (d) => { i = (i + d + DATA.test[k].length) % DATA.test[k].length; go(); }); show();
}

// ---- the same places by stations and by the maps
function network(box, alt) {
  let k = "rain", year = LAST, f; const show = kinds(box, k, (n) => { k = n; go(); }), RANGE = { heat: [-4, 4], rain: [-30, 40] }, TICKS = { heat: [-4, -2, 0, 2, 4], rain: [-30, -15, 0, 15, 30] }, p = plot(box, alt, (W) => {
    const H = 300, N = DATA.network[k]; f = frame(W, H, [FIRST - 1, LAST + 1], RANGE[k], { yticks: TICKS[k], xticks: decades(FIRST, LAST, W), x: "year", y: `against the mean of 1950 to 2025, ${UNIT[k]}` }); const px = YEARS.map(f.X), one = (who, c) => { const s = N[who], on = YEARS.map((_, i) => i).filter((i) => s.smooth[i] !== null); return s.years.map((v, i) => `<g opacity="${YEARS[i] === year ? 1 : 0.4}">${dot(px[i], f.Y(clamp(v, ...RANGE[k])), c, YEARS[i] === year ? 5.5 : 2.6)}</g>`).join("") + line(path(on.map((i) => px[i]), on.map((i) => f.Y(s.smooth[i]))), c, 3.2); };
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--muted)"/>` + one("same", "f4") + one("stations", "f1")];
  });
  const out = quiet(box); key(box, [["f1", "at the stations"], ["f4", "the nearest cells of the map"]]);
  const go = () => { p.redraw(); const N = DATA.network[k], i = year - FIRST; say(out, `${year}: `, [amount(k, N.stations.years[i])], " at the stations, and ", [amount(k, N.same.years[i])], " in the nearest cells."); }, move = (y) => { year = clamp(y, FIRST, LAST); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

// ---- the map, with the stations on top
function map(box, alt) {
  const M = DATA.map, V = { heat: unpack(M.heat, Int16Array), rain: unpack(M.rain, Int16Array) }, SCALE = { heat: 100, rain: 10 }, FULL = { heat: 7, rain: 60 }, WORDS = { heat: "hotter because of the warming until 2025", rain: "wetter because of the warming, says the fit" }; let k = "heat", pick = -1;
  const value = (c) => [0, 1, 2].map((j) => V[k][3 * c + j] / SCALE[k]), show = kinds(box, k, (n) => { k = n; go(); });
  const p = chart(box, alt, M, () => [-1, 1, `−${FULL[k]} ${UNIT[k]}`, `+${FULL[k]} ${UNIT[k]}`, WORDS[k]], (c) => clamp(value(c)[0] / FULL[k], -1, 1), (f) => M.stations[k].cell.map((c, j) => `<circle cx="${f.x(c).toFixed(1)}" cy="${f.y(c).toFixed(1)}" r="5.5" style="fill:${twoWays(clamp(M.stations[k].change[j][0] / FULL[k], -1, 1))}" stroke="var(--ink)" stroke-width="1.2"/>`).join("") + (pick < 0 ? "" : ringed(f, pick)));
  const out = quiet(box); key(box, [["ink", "circles: a station, in the same colours", "dot"]]); pick = M.stations.heat.cell[DATA.names.heat.findIndex((n) => n.startsWith("BILBAO"))];
  const span = (q) => ` (${[q[1], q[2]].map((v) => signed(v, k === "heat" ? 1 : 0)).join(" to ")})`;
  const go = () => { p.redraw(); const v = value(pick), j = M.stations[k].cell.indexOf(pick); say(out, `In ${p.named(pick)} the map says `, [amount(k, v[0])], span(v), ".", ...(j < 0 ? [] : [` The station ${title(DATA.names[k][j])} says `, [amount(k, M.stations[k].change[j][0])], span(M.stations[k].change[j]), "."])); }; p.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { gap, rarity, ahead, network, map };
