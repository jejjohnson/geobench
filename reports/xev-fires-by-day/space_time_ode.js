// ---- tutorial 22.5: the fires ink, rain f4, the quick store f3, the slow one f2, the factor on the rate f1
const PAIR = DATA.stores.two, SPOT = DATA.spots, KIND = [["quick", "f3"], ["slow", "f2"]];
// one day of dW/dt = rain − k thirst W, in closed form
const oneDay = (w, rain, thirst, k) => { const out = k * thirst + 1e-6; return w * Math.exp(-out) - (rain * Math.expm1(-out)) / out; };

// ---- a store that you can turn into another one
function store(box, alt) {
  let where = Object.keys(SPOT)[0], show = false; const pick = choose(box, Object.keys(SPOT).map((k) => [k, k]), where, (v) => { where = v; if (show) go(); }), g = make("div", box, "group"), s = slider(g, "Water lost on a day of 20 hPa:", 5, 95, 5, 30, (v) => `${v} %`); let k = 0;
  const run = () => { k = -Math.log(1 - s.value / 100) / 20; let w = 0; return SPOT[where].rain.map((r, d) => (w = oneDay(w, r, SPOT[where].thirst[d], k))); };
  const p = plot(box, alt, (W) => { const H = 340, R = SPOT[where].rain, V = run(), T = SPOT[where].thirst, X = (d) => 34 + (d / 365) * (W - 40), top = Math.max(10, ...V) * 1.05, tick = top > 160 ? 100 : top > 80 ? 50 : top > 30 ? 20 : top > 14 ? 10 : 5; let out = text(0, 11, "rain, mm a day", "start") + text(0, 116, "thirst of the air, hPa", "start") + text(0, 211, "water in the store, mm", "start"); const A = (v) => 95 - (v / 60) * 75, B = (v) => 190 - (v / 60) * 65, C = (v) => 318 - (v / top) * 98; for (const [F, ticks] of [[A, [0, 50]], [B, [0, 50]], [C, [0, tick, 2 * tick].filter((v) => v < top)]]) for (const v of ticks) out += `<line x1="34" x2="${W - 6}" y1="${F(v).toFixed(1)}" y2="${F(v).toFixed(1)}" stroke="var(--rule)"/>` + text(28, F(v) + 4, v, "end"); R.forEach((v, d) => { if (v > 0.2) out += line(`M${X(d).toFixed(1)} ${A(0)}V${A(Math.min(v, 60)).toFixed(1)}`, "f4", 1.4); }); out += line(path(T.map((_, d) => X(d)), T.map((v) => B(Math.min(v, 62)))), "f1", 1.4) + fill(area([X(0), ...V.map((_, d) => X(d + 1))], Array(V.length + 1).fill(C(0)), [C(0), ...V.map(C)]), "f3", 0.35) + line(path(V.map((_, d) => X(d + 1)), V.map(C)), "f3", 1.6); [0, 2, 4, 6, 8, 10].forEach((m) => { out += text(X(m * 30.4 + 15), 334, MONTHS[m]); }); return [H, out]; });
  const out = quiet(box), go = () => { p.redraw(); const V = run(), dry = V.filter((v) => v < 1).length; say(out, `${where} in ${DATA.year}: the store has less than 1 mm on `, [`${dry} days`], ` of the year.`); }; s.input.oninput = () => { s.put(); go(); }; show = true; pick();
}

// ---- the two stores of the fit over a year, and what they do to the rate
function two(box, alt) {
  let where = Object.keys(SPOT)[0], show = false; const pick = choose(box, Object.keys(SPOT).map((k) => [k, k]), where, (v) => { where = v; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 320, S = SPOT[where], X = (d) => 40 + (d / 365) * (W - 46), A = (v) => 150 - (Math.log10(Math.max(v, 0.1) / 0.1) / 3) * 130, B = (v) => 298 - (1 + Math.log10(Math.max(v, 0.01)) / 2) * 112; let out = text(0, 11, "water, mm (log axis)", "start") + text(0, 176, "times the rate of a dry ground", "start"); for (const v of [0.1, 1, 10, 100]) out += `<line x1="40" x2="${W - 6}" y1="${A(v)}" y2="${A(v)}" stroke="var(--rule)"/>` + text(34, A(v) + 4, v, "end"); for (const [v, w] of [[0.01, "0.01"], [0.1, "0.1"], [1, "1"]]) out += `<line x1="40" x2="${W - 6}" y1="${B(v)}" y2="${B(v)}" stroke="var(--rule)"/>` + text(34, B(v) + 4, w, "end"); S.water.forEach((w, i) => { out += line(path(w.map((_, d) => X(d)), w.map((v) => A(Math.min(v, 130)))), KIND[i][1], 1.5); }); out += line(path(S.factor.map((_, d) => X(d)), S.factor.map(B)), "f1", 1.7); [0, 2, 4, 6, 8, 10].forEach((m) => { out += text(X(m * 30.4 + 15), 314, MONTHS[m]); }); return [H, out]; });
  key(box, [["f3", "the quick store"], ["f2", "the slow store"], ["f1", "what both do to the rate"]]); const out = quiet(box), go = () => { p.redraw(); const F = SPOT[where].factor, wet = F.filter((v) => v < 0.2).length; say(out, `${where} in ${DATA.year}: on `, [`${wet} days`], " the water in the ground cuts the rate to less than a fifth."); }; show = true; pick();
}

// ---- after a day of rain
function back(box, alt) {
  const A = Object.keys(DATA.back), C = { [A[0]]: "f4", [A[1]]: "f3", [A[2]]: "f1" }, p = plot(box, alt, (W) => { const H = 270, f = frame(W, H, [0, 20], [0, 1.05], { yticks: [], left: 40, xticks: [0, 5, 10, 15, 20].map((v) => [v, v]), x: `days after ${DATA.rain} mm of rain`, y: "times the rate of a dry ground" }); return [H, f.s + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(v, 2)])) + A.map((k) => line(path(DATA.back[k].slice(0, 21).map((_, d) => f.X(d)), DATA.back[k].slice(0, 21).map(f.Y)), C[k], 2.4)).join("")]; });
  key(box, A.map((k) => [C[k], `${k} hPa`])); p.redraw(); const days = (k) => DATA.back[k].findIndex((v) => v >= 0.5); say(quiet(box), "Half of the rate is back after ", [`${days(A[2])} days at ${A[2]} hPa`], `, ${days(A[1])} days at ${A[1]} hPa and ${days(A[0])} days at ${A[0]} hPa.`);
}

// ---- hidden boxes and days, sorted by what the stores say
function sorted(box, alt) {
  const G = DATA.groups, n = G.at.length, p = plot(box, alt, (W) => { const H = 270, r = (v) => v.map((q, i) => q / G.came[i]), all = [r(G.today), r(G.two)], f = frame(W, H, [-0.4, n - 0.6], [Math.log(0.4), Math.log(12)], { yticks: [], left: 40, xticks: [[0, "wettest"], [n - 1.5, "driest"]], x: "hidden boxes and days, sorted by the water", y: "expected, over what came" }); return [H, f.s + rows(f, W, [0.5, 1, 2, 5, 10].map((v) => [Math.log(v), `× ${v}`])) + all.map((v, k) => line(path(v.map((_, i) => f.X(i)), v.map((q) => f.Y(Math.log(q)))), k ? "f1" : "f4", 2.2) + v.map((q, i) => dot(f.X(i), f.Y(Math.log(q)), k ? "f1" : "f4", 3.6)).join("")).join("")]; });
  key(box, [["f4", "weather of the day"], ["f1", "and two stores"]]); p.redraw(); say(quiet(box), `In the wettest tenth ${count(G.came[0])} fires came. The weather of the day alone expects ${count(G.today[0])}, `, [`with the stores ${count(G.two[0])}`], ". Both are scaled to the same sum.");
}

// ---- February and March of the hidden years
function springs(box, alt) {
  const S = DATA.springs, Y = Object.keys(S), K = [["came", "ink", "came"], ["today", "f4", "weather of the day"], ["two", "f1", "and two stores"]], top = 100 * Math.ceil(Math.max(...Y.flatMap((y) => K.map(([k]) => S[y][k]))) / 100);
  const p = plot(box, alt, (W) => { const H = 30 + Y.length * 46, X = (v) => 40 + (v / top) * (W - 90); return [H, text(0, 11, "fires in February and March", "start") + Y.map((y, i) => text(34, 47 + i * 46, y, "end") + K.map(([k, c], j) => { const T = 24 + i * 46 + j * 12; return `<rect x="40" y="${T}" width="${(X(S[y][k]) - 40).toFixed(1)}" height="10" fill="var(--${c})"/>` + text(X(S[y][k]) + 5, T + 9, count(S[y][k]), "start"); }).join("")).join("")]; });
  key(box, K.map(([, c, w]) => [c, w])); p.redraw(); const o = DATA.one; say(quiet(box), "On 25 February 2012 alone ", [`${o.came} fires came`], `. The weather of the day expects ${o.today}, and with the stores it's ${o.two}.`);
}

// ---- the models, scored on the hidden years
function ladder(box, alt) {
  const M = DATA.more, less = (k) => Object.fromEntries(Object.entries(M[k]).map(([w, v]) => [w, [-v[0], -v[2], -v[1]]])), R = [["weather of the day", less("two over today"), "f4"], ["one store", less("two over one"), "f1"], ["six memories", less("two over hands"), "f3"], ["neural ODEs", M["nets over two"], "f2"]];
  let which = "total", show = false; const pick = choose(box, [["total", "Both"], ["when", "When"], ["where", "Where"]], which, (v) => { which = v; if (show) go(); });
  const p = gains(box, alt, () => R.map(([w, v, c]) => [w, v[which], c]), [-0.22, 0.12], [-0.2, -0.1, 0, 0.1], "ahead of the two stores, nats a fire", 128), out = quiet(box), go = () => { p.redraw(); const [m, a, b] = M["two over today"][which]; say(out, "The two stores add ", [`${num(m, 2)} nats a fire`], ` (${both([a, b])}) to the weather of the day. Left of zero is behind them.`); }; show = true; pick();
}

const FIGURES = { store, two, back, sorted, springs, ladder };
