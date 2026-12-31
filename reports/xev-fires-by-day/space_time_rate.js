// ---- tutorial 22.1: the fires ink, the rate f4, a map times a clock f3, a map of past fires f1
const NAMES = { north: "North", centre: "Centre", south: "South" }, ALL = { days: unpack(DATA.fires.month, Uint8Array), at: places(DATA.fires.at) }, HIDDEN = DATA.daily;

// ---- the fires of one month on the map, and the year of each region
function months(box, alt) {
  let m = 2; const top = make("div", box, "group"), s = slider(top, "Month:", 0, 11, 1, m, (v) => MONTHS[v]);
  const map = country(box, "Map of Portugal with the fires of the chosen month", () => [{ title: "", over: (g) => specks(ALL.at.filter((_, i) => ALL.days[i] === m).map((p) => [g.X(p[0]), g.Y(p[1])]), "ink", 1.8, 0.45) + DATA.cuts.map((v) => line(`M${(g.X(COUNTRY.low[0]) - 4).toFixed(1)} ${g.Y(v).toFixed(1)}H${(g.X(COUNTRY.low[0]) + COUNTRY.wide * g.h + 4).toFixed(1)}`, "muted", 1, dashed)).join("") }], 400);
  const p = plot(box, alt, (W) => { const H = 150, each = W / 3; let out = ""; Object.entries(NAMES).forEach(([k, name], n) => { const v = DATA.regions[k].came, sum = v.reduce((a, b) => a + b, 0), L = n * each + 6, w = (each - 12) / 12; out += text(n * each + each / 2, 12, name, "middle", "ink"); v.forEach((c, i) => { const h = (c / sum / 0.27) * 100; out += `<rect x="${(L + i * w).toFixed(1)}" width="${(w * 0.8).toFixed(1)}" y="${(124 - h).toFixed(1)}" height="${h.toFixed(1)}" fill="var(--${i === m ? "f1" : "muted"})" opacity="${i === m ? 1 : 0.5}"/>`; }); out += text(L + w * 0.4, 140, "J") + text(L + 2.4 * w, 140, "M") + text(L + 7.4 * w, 140, "A") + text(L + 11.4 * w, 140, "D"); }); return [H, out]; });
  const out = quiet(box), go = () => { map.redraw(); p.redraw(); const part = (k) => pct(DATA.regions[k].came[m] / DATA.regions[k].came.reduce((a, b) => a + b, 0)); say(out, `${MONTHS[m]} has `, [`${part("north")} of the year's fires in the north`], `, ${part("centre")} in the centre and ${part("south")} in the south. The map shows a third of all fires.`); };
  s.input.oninput = () => { m = s.value; s.put(); go(); }; go();
}

// ---- one clock for all, or one for each place
function clocks(box, alt) {
  let k = "north", show = false; const pick = choose(box, Object.entries(NAMES), k, (v) => { k = v; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 260, R = DATA.regions[k], a = R.fitted.season, b = R.fitted.place, top = Math.max(...R.known, ...a, ...b) * 1.08, f = frame(W, H, [-0.6, 11.6], [0, top], { yticks: [], left: 46, xticks: [0, 2, 4, 6, 8, 10].map((i) => [i, MONTHS[i]]), x: "month", y: "fires, 2001 to 2010" }), w = ((W - 52) / 12) * 0.7, step = top > 5000 ? 2500 : top > 2000 ? 1000 : 200; return [H, f.s + rows(f, W, range(0, Math.floor(top / step) * step, step).map((v) => [v, count(v)])) + R.known.map((v, i) => `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--muted)" opacity="0.4"/>`).join("") + [[a, "f3"], [b, "f4"]].map(([v, c]) => line(path(v.map((_, i) => f.X(i)), v.map(f.Y)), c, 2.4) + v.map((q, i) => dot(f.X(i), f.Y(q), c, 3)).join("")).join("")]; });
  key(box, [["muted", "came", "band"], ["f3", "one clock for the whole country"], ["f4", "a clock for each place"]]); const out = quiet(box), go = () => { p.redraw(); const R = DATA.regions[k], i = k === "south" ? 2 : k === "north" ? 2 : 2; say(out, `${NAMES[k]}, March: ${count(R.known[i])} fires came. One clock for all expects ${count(R.fitted.season[i])}, `, [`a clock for each place ${count(R.fitted.place[i])}`], "."); }; show = true; pick();
}

// ---- chance or not: the distance from a map times a clock
function apart(box, alt) {
  const A = DATA.apart, all = [...A.fires, ...A.days], low = Math.min(...all) * 0.9, high = A.found * 1.15, p = plot(box, alt, (W) => { const H = 170, X = (v) => 10 + (Math.log(v / low) / Math.log(high / low)) * (W - 20), pile = (list, y, c) => { const n = {}; return list.map((v) => { const b = Math.round(X(v) / 5), k = (n[b] = (n[b] ?? 0) + 1); return `<circle cx="${(b * 5).toFixed(1)}" cy="${(y - k * 0.75).toFixed(1)}" r="1.8" fill="var(--${c})" opacity="0.6"/>`; }).join(""); }; return [H, text(10, 14, "distance from a map times a clock (χ²)", "start") + `<line x1="10" x2="${W - 10}" y1="140" y2="140" stroke="var(--rule)"/>` + [500, 1000, 2000, 5000, 10000].filter((v) => v > low && v < high).map((v) => text(X(v), 158, count(v))).join("") + pile(A.fires, 138, "f3") + pile(A.days, 138, "f1") + line(`M${X(A.found).toFixed(1)} 50V140`, "ink", 2.6) + text(X(A.found) - 6, 62, "Portugal", "end", "ink")]; });
  key(box, [["f3", "fires swap their months", "dot"], ["f1", "whole days swap their months", "dot"], ["ink", "the record"]]); p.redraw(); const most = Math.max(...A.days); say(quiet(box), "The record is at ", [count(A.found)], `. The largest of ${A.days.length} shuffles with whole days is at ${count(most)}.`);
}

// ---- what the weather of the day does
function weather(box, alt) {
  const SAY = { thirst: ["Thirst of the air", "hPa", 0], wind: ["Wind", "m/s", 1], rain: ["Rain", "mm on the day", 0] }; let k = "thirst", show = false; const pick = choose(box, Object.entries(SAY).map(([a, b]) => [a, b[0]]), k, (v) => { k = v; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 270, C = DATA.curves[k], f = frame(W, H, [C.at[0], C.at.at(-1)], [Math.log(0.05), Math.log(4.6)], { yticks: [], left: 44, top: 22, xticks: (k === "thirst" ? [10, 20, 30, 40, 50] : k === "wind" ? [2, 4, 6, 8] : [0, 5, 10, 15]).map((v) => [v, v]), x: SAY[k][1], y: "times the fires of a middling summer day" }), kept = C.at.map((v, i) => [v, Math.log(C.factor[i])]).filter((v) => v[1] >= Math.log(0.05)); return [H, f.s + rows(f, W, [0.1, 0.25, 0.5, 1, 2, 4].map((v) => [Math.log(v), `× ${v}`])) + line(path(kept.map((v) => f.X(v[0])), kept.map((v) => f.Y(v[1]))), "f4", 2.8) + dot(f.X(C.middle), f.Y(0), "ink", 4)]; });
  const out = quiet(box), go = () => { p.redraw(); const C = DATA.curves[k], up = C.times > 1; say(out, `From ${C.ends[0]} to ${C.ends[1]} ${SAY[k][1]}: `, [up ? `${num(C.times, 1)} times as many fires` : `${num(C.times, 2)} times the fires`], ", with the rest as on a middling summer day (the dot)."); }; show = true; pick();
}

// ---- the rate on a day, with and without its weather
function days(box, alt) {
  const D = DATA.shown, V = D.map((d) => ({ ...d, place: floats(d.place), weather: floats(d.weather), at: places(d.at) })); let n = V.findIndex((d) => d.day === "2012-02-25"); if (n < 0) n = 0; const top = make("div", box, "group"), s = slider(top, "Day:", 0, V.length - 1, 1, n, (v) => inWords(V[v].day)), shade = (v) => (c) => logs(v[BOX[c]], 0.05, 5);
  const map = country(box, alt, () => { const d = V[n], over = (g) => specks(d.at.map((q) => [g.X(q[0]), g.Y(q[1])]), "ink", 3.4, 0.8); return [{ title: "map and season", ends: ["0.05", "5"], shade: shade(d.place), over }, { title: "and the weather", ends: ["0.05", "5"], shade: shade(d.weather), over }]; }, 430);
  const out = quiet(box), go = () => { map.redraw(); const d = V[n]; say(out, `${inWords(d.day)}: ${d.at.length} fires came. Map and season expect ${num(d.sums[0], 0)}, `, [`with the weather ${num(d.sums[1], 0)}`], `. The colour is fires in 1,000 km² and day.`); }; s.input.oninput = () => { n = s.value; s.put(); go(); }; go();
}

// ---- the hidden days, one after the other
function daily(box, alt) {
  const Y = [2011, 2012, 2013, 2014, 2015]; let y = 2012, show = false; const pick = choose(box, Y.map((v) => [v, `${v}`]), y, (v) => { y = v; if (show) go(); }), a = () => Math.round((y - 2011) * 365.25 - (y > 2012 ? 0.3 : 0.5));
  const p = plot(box, alt, (W) => { const H = 270, i = Math.max(0, a()), c = HIDDEN.came.slice(i, i + 365), e = HIDDEN.weather.slice(i, i + 365), s = HIDDEN.season.slice(i, i + 365), f = frame(W, H, [0, 364], [0, 125], { yticks: [], left: 34, xticks: [15, 74, 135, 196, 258, 319].map((d, k) => [d, MONTHS[2 * k]]), x: `${y}`, y: "fires a day" }), px = c.map((_, d) => f.X(d)); return [H, f.s + rows(f, W, [0, 50, 100].map((v) => [v, v])) + c.map((v, d) => (v ? line(`M${px[d].toFixed(1)} ${f.Y(0)}V${f.Y(v).toFixed(1)}`, "muted", 1.2, 'opacity="0.7"') : "")).join("") + line(path(px, e.map(f.Y)), "f4", 1.5) + line(path(px, s.map(f.Y)), "f3", 2)]; });
  key(box, [["muted", "came"], ["f3", "map and season"], ["f4", "with the weather of the day"]]); const out = quiet(box), go = () => { p.redraw(); const v = DATA.years[y]; say(out, `${y}: ${count(v.came)} fires came, `, [`${count(v.expected)} were expected`], " from what the weather did in 2001 to 2010."); }; show = true; pick();
}

// ---- the steps, scored on the hidden years
function ladder(box, alt) {
  let which = "total", show = false; const pick = choose(box, [["total", "Both"], ["when", "When"], ["where", "Where"]], which, (v) => { which = v; if (show) go(); }), R = [["map", "a map", "f1"], ["season", "× one clock", "f3"], ["place", "a clock each place", "f4"], ["heat", "+ heat, wind, rain", "f4"], ["weather", "+ thirst, wind, rain", "f4"], ["perfect", "map × perfect clock", "muted"]];
  const p = gains(box, alt, () => R.map(([k, w, c]) => [w, DATA.scores[k][which], c]), [-0.05, 2.5], [0, 0.5, 1, 1.5, 2, 2.5], "gain over one even rate, nats a fire", 136), out = quiet(box), go = () => { p.redraw(); const L = DATA.lead.weather[which]; say(out, "The weather of the day adds ", [`${num(L[0], 2)} nats a fire`], ` (${both([L[1], L[2]])}) to a clock for each place. `, which === "when" ? "The perfect clock knows how many fires each day will have." : ""); }; show = true; pick();
}

const FIGURES = { months, clocks, apart, weather, days, daily, ladder };
