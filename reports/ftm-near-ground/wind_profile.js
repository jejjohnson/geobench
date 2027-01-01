// ---- tutorial 2.1: the wind with height
const D = DATA;

// ---- a day
function day(box, alt) {
  const d = D.day, w = (v) => [v, String(v)], sign = (v) => `${v < 0 ? "−" : ""}${num(Math.abs(v), 0)}`;
  views(box, ["wind", "heat from the ground"], 0, [
    (h) => curves(h, alt, { x: hoursOf, first: 2, ticks: hourTicks, xlab: "hour by the Sun", ylab: "mean wind, m/s", y: [0, 8.7], rows: [0, 2, 4, 6, 8].map(w), lines: () => [{ y: d.high, colour: "f2" }, { y: d.ten, colour: "f4" }, { y: d.low, colour: "f1" }], keys: [["f2", "100 m (ERA5)"], ["f4", "10 m (the airport)"], ["f1", "1.5 m (a mast, 5 km away)"]], tell: (i) => [`At ${clockOf(i)} the mean wind is ${num(d.low[i])} m/s at 1.5 m, `, [ms(d.ten[i])], ` at 10 m and ${num(d.high[i])} at 100 m. So 10 m has ${num(d.ten[i] / d.low[i])} times the wind of 1.5 m.`] }),
    (h) => curves(h, "The heat that the ground gives to the air by the hour: minus 30 watts per square metre at night and 160 at noon", { x: hoursOf, first: 12, ticks: hourTicks, xlab: "hour by the Sun", ylab: "heat from the ground, W/m² (ERA5)", y: [-60, 215], rows: [-50, 0, 50, 100, 150, 200].map((v) => [v, sign(v)]), lines: () => [{ y: d.flux, colour: "f1" }], tell: (i) => [`At ${clockOf(i)} the ground ${d.flux[i] > 0 ? "warms" : "cools"} the air with `, [`${num(Math.abs(d.flux[i]), 0)} W/m²`], ", the mean of the year."] }),
  ]);
}

// ---- the law, with sliders
function law(box, alt) {
  const S = D.solved, K = 0.4, z = range(0, 60, 1).map((k) => 1 * 100 ** (k / 60)), tools = make("div", box, "tools"); let g = 1, go = () => {};
  const wind = slider(tools, "Wind at 10 m", 0, S.winds.length - 1, 1, 4, (k) => ms(S.winds[k])), heat = slider(tools, "Heat from the ground", 0, S.fluxes.length - 1, 1, 11, (k) => `${S.fluxes[k] < 0 ? "−" : ""}${Math.abs(S.fluxes[k])} W/m²`);
  const now = () => { const G = S.grounds[g], u = S.winds[wind.value], star = G.star[heat.value][wind.value], inv = G.inverse[heat.value][wind.value], at = (h) => LN(h / G.z0) - psi(h * inv) + psi(G.z0 * inv); return { G, u, star, inv, v: z.map((h) => (inv > 0 && h * inv > 1 ? null : (star / K) * at(h))), plain: z.map((h) => (u * LN(h / G.z0)) / LN(10 / G.z0)) }; };
  const draw = tower(box, alt, { z, log: true, first: 50, zrows: [1, 2, 5, 10, 20, 50, 100].map((v) => [v, String(v)]), get x() { return [0, now().u > 4.5 ? 20 : 10]; }, get xticks() { return range(0, 10, 2).map((v) => (now().u > 4.5 ? 2 * v : v)).map((v) => [v, String(v)]); }, xlab: "wind, m/s", more: (f) => dot(f.X(now().u), f.Y(1), "ink", 5), lines: () => { const n = now(); return [{ v: n.plain, colour: "muted", dash: true }, { v: n.v, colour: "f1" }]; }, keys: [["f1", "the wind with this heat"], ["muted", "without heat: a straight line"], ["ink", "the wind at 10 m", "dot"]], tell: (i) => { const n = now(), L = 1 / n.inv; return [`Friction velocity ${num(n.star, 2)} m/s. `, Math.abs(n.inv) < 1e-4 ? "No heat, so no Obukhov length. " : `Obukhov length ${L < 0 ? "−" : ""}${about(Math.abs(L))} m. `, `At ${num(z[i], 0)} m the wind is `, [n.v[i] == null ? "beyond the law" : ms(n.v[i])], ` (${num(n.plain[i])} without heat).`]; } });
  go = () => { wind.put(); heat.put(); draw(); }; wind.input.oninput = heat.input.oninput = go;
  pick(tools, S.grounds.map((q) => q.name), 1, (k) => { g = k; go(); });
}

// ---- the check against two masts
function check(box, alt) {
  const G = D.groups, x = G.map((_, i) => i), L = (v) => `${v < 0 ? "−" : ""}${about(Math.abs(1 / v))} m`, kind = (v) => (v < -D.hardly ? "warm ground" : v > D.hardly ? "cold ground" : "hardly any heat");
  const one = (seen, says, top, words, step, other) => (h) => curves(h, other || alt, { x, first: 11, ticks: [[1, "warm ground"], [6, "no heat"], [10.2, "cold ground"]], xlab: "hours of the year, sorted by 1/L", ylab: words, y: [1, top], rows: range(1, Math.floor(top), step).map((v) => [v, num(v, step < 1 ? 1 : 0)]), lines: () => [{ y: G.map(says), colour: "ink", dash: true }, { y: G.map((g) => g[seen].half ?? g[seen]), colour: "f1", dots: true, ...(G[0][seen].likely ? { lo: G.map((g) => g[seen].likely[0]), hi: G.map((g) => g[seen].likely[1]) } : {}) }], keys: [["f1", seen === "high" ? "ERA5" : "measured"], ["ink", "the law"]], tell: (i) => [`${kind(G[i].inverse)[0].toUpperCase() + kind(G[i].inverse).slice(1)}, L near ${L(G[i].inverse)}, ${count(G[i].count)} hours: `, [`${num(G[i][seen].half ?? G[i][seen], 2)} times`], `, and the law says ${num(says(G[i]), 2)}.`] });
  views(box, ["mast 1", "mast 2", "up to 100 m"], 0, [
    one("seen", (g) => g.says, 3.25, "wind at 10 m over wind at 1.5 m", 0.5),
    one("other", (g) => g.other_says, 7.5, "wind at 10 m over wind at 1.5 m", 1, "The same for the second mast: measured ratios rise from 1.7 to 6.7, and the law from 2.3 to 3.8"),
    one("high", (g) => g.high_says, 4.8, "wind at 100 m over wind at 10 m", 1, "The wind at 100 metres over the one at 10 metres in ERA5 and by the law. They agree when the ground is warm, and with cold ground the law says 4.4 and ERA5 2.2"),
  ]);
}

// ---- balloons
function balloons(box, alt) {
  const B = D.balloons, z = B.heights, row = (v) => [v, count(v)], tens10 = [10, 30, 100, 300, 1000].map(row);
  const two = (m, e, more) => () => [...more, { v: m, colour: "f4" }, { v: e, colour: "f1" }], say2 = (m, e) => (i) => [`At ${count(z[i])} m: `, [ms(m[i])], ` at sunrise and ${num(e[i])} before sunset.`];
  views(box, ["the year", ...B.shown.map((s) => new Date(s.day + "T12:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }))], 0, [
    (h) => tower(h, alt, { z, log: true, first: 7, zrows: tens10, x: [0, 20], xticks: [0, 5, 10, 15, 20].map(row), xlab: "wind, m/s", lines: two(B.morning.half, B.evening.half, [{ v: B.morning.law.map((v, i) => (z[i] > 100 ? null : v)), colour: "f4", dash: true }]), keys: [["f4", "at sunrise, the middle one of " + B.morning.count], ["f1", "before sunset, of " + B.evening.count], ["f4", "dashed: the law at sunrise, up to 100 m"]], tell: say2(B.morning.half, B.evening.half) }),
    ...B.shown.map((s) => (h) => tower(h, `The wind of two balloons on ${s.day}`, { z, log: true, first: 7, zrows: tens10, x: [0, 30], xticks: [0, 10, 20, 30].map(row), xlab: "wind, m/s", lines: two(s.morning, s.evening, []), keys: [["f4", "at sunrise"], ["f1", "before sunset"]], tell: say2(s.morning, s.evening) })),
  ]);
}

// ---- what a plume feels
function plume(box, alt) {
  const P = D.plume, x = P.spreads, A = [["sunny", `sunny: ${P.airs.sunny} W/m²`, "f1"], ["cloudy", "cloudy: no heat", "f3"], ["night", `clear night: −${-P.airs.night} W/m²`, "f4"]];
  curves(box, alt, { x, log: true, first: 3, ticks: [2, 5, 10, 20, 50, 100].map((v) => [v]), xlab: "height of the plume, m", ylab: "wind it feels, over the wind at 10 m", y: [0.3, 1.6], rows: [0.5, 1, 1.5].map((v) => [v, num(v)]), lines: () => A.map(([k, , c]) => ({ y: P[k].over, colour: c, dots: true })), keys: A.map(([, w, c]) => [c, w]), tell: (i) => [`A plume that's ${x[i]} m tall feels `, ...A.flatMap(([k, , ], j) => [[P[k].over[i] == null ? "?" : num(P[k].over[i], 2)], j === 0 ? " times the wind at 10 m in the sun, " : j === 1 ? " under clouds and " : P[k].over[i] == null ? " at night, where the law has ended." : " at night."])] });
}

const FIGURES = { day, law, check, balloons, plume };
