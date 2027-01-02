// ---- tutorial 3.3: how high hot gas rises
const D = DATA, burns = ["100", "1000", "10000"], burntWords = (b) => `${short(+b)} kg/h`;
const climb = (F, x, u) => (1.6 * F ** (1 / 3) * x ** (2 / 3)) / u, riseNeutral = (F, x, u) => climb(F, Math.min(x, F >= 55 ? 119 * F ** 0.4 : 49 * F ** 0.625), u), riseStable = (F, x, u, s) => Math.min(climb(F, x, u), D.rule * (F / (u * s)) ** (1 / 3));

// ---- the push of three gases
function push(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), still = make("div", box); let high = "D"; const names = [["leak", "cold methane, 1,000 kg/h", "f4"], ["exhaust", `engine exhaust, ${D.megawatts} MW of heat`, "f3"], ["flare", `a flare that burns ${short(D.burnt)} kg/h`, "f1"]];
  const go = curves(host, alt, { x: D.curve, log: true, ticks: [[10], [100], [1000], [10000]], first: nearest(D.curve, 1000), xlab: "metres downwind", ylab: "rise of the middle of the plume, m", y: [0, 3], rows: tens(0, 3), lines: () => names.map(([n, , c]) => ({ y: D.curve.map((x) => lg(Math.max(rise(n, x), 1))), colour: c })), keys: names.map(([, w, c]) => [c, w]), tell: (i) => [`${about(D.curve[i])} m downwind, wind ${D.wind} m/s: cold methane is `, [`${num(rise("leak", D.curve[i]), 0)} m`], " up, exhaust ", [`${num(rise("exhaust", D.curve[i]), 0)} m`], " and the flare's gas ", [`${num(rise("flare", D.curve[i]), 0)} m`], "."] });
  function rise(n, x) { const F = D.gases[n].push; return high === "D" ? riseNeutral(F, x, D.wind) : riseStable(F, x, D.wind, D.stability); }
  pick(tools, ["windy or cloudy day (D)", "clear cold night (F)"], 0, (k) => { high = "DF"[k]; go(); });
}

// ---- the slice and the rule
function slice(box, alt) {
  const one = (kind, words, first) => (h) => { let b = "1000"; const tools = make("div", h, "tools"), host = make("div", h), C = D.curves[kind], x = D.curves.x, go = curves(host, words, { x, log: true, ticks: [[10], [100], [1000], [10000]], first, xlab: "metres downwind", ylab: "rise, m", y: [0, 3.4], rows: tens(0, 3), lines: () => [{ y: C[b].slice.map((v) => lg(Math.max(v, 1))), colour: "f4", dash: true }, { y: C[b].law.map((v) => lg(Math.max(v, 1))), colour: "f1" }], keys: [["f4", "the slice"], ["f1", "Briggs' rule"]], tell: (i) => [`${about(x[i])} m downwind the slice is `, [`${num(C[b].slice[i], 0)} m`], ` up, and Briggs' rule says `, [`${num(C[b].law[i], 0)} m`], "."] }); pick(tools, burns.map(burntWords), 1, (k) => { b = burns[k]; go(); }); };
  const swing = (h) => { let b = "1000"; const tools = make("div", h, "tools"), host = make("div", h), x = range(0, 1000, 10), top = () => D.highest * (D.burns[b] / (D.wind * D.stability)) ** (1 / 3), late = (v) => (Math.sqrt(D.stability) * v) / D.wind, z = (v) => late(v) > 3.2 ? null : top() * ((1 - Math.cos(late(v))) / 2) ** (1 / 3), law = (v) => (v ? riseStable(D.burns[b], v, D.wind, D.stability) : 0);
    const go = curves(host, "The rise of the slice and of Briggs' rule against the distance on a cold night. The slice climbs to its highest point after 270 metres, where its line ends. The rule goes flat at the same height", { x, first: 27, ticks: [0, 250, 500, 750, 1000].map((v) => [v, num(v, 0)]), xlab: "metres downwind", ylab: "rise, m", y: [0, 160], rows: [0, 50, 100, 150].map((v) => [v, num(v, 0)]), lines: () => [{ y: x.map(z), colour: "f4", dash: true }, { y: x.map(law), colour: "f1" }], keys: [["f4", "the slice, without any drag"], ["f1", "Briggs' rule"]], tell: (i) => [`${num(x[i], 0)} m downwind `, ...(z(x[i]) == null ? ["the slice has passed its highest point"] : ["the slice is ", [`${num(z(x[i]), 0)} m`], " up"]), ", and Briggs' rule says ", [`${num(law(x[i]), 0)} m`], "."] }); pick(tools, burns.map(burntWords), 1, (k) => { b = burns[k]; go(); }); };
  views(box, ["air that lets it rise", "cold night air"], 0, [one("neutral", alt, 40), swing]);
}

// ---- a year of flares
function year(box, alt) {
  let b = "1000", at = 0; const tools = make("div", box, "tools"), host = make("div", box), P = () => D.year[b].points, p = sheet(host, alt, { x: [100, 6000], y: [10, 6000], xlog: true, ylog: true, xticks: [[100], [300], [1000], [3000]].map(([v]) => v), yticks: [10, 100, 1000], xlab: "the lid: height of the mixed air, m", ylab: "where the flare's gas ends, m above the ground", draw: (X, Y) => line(path([X(100), X(6000)], [Y(100), Y(6000)]), "ink", 1.6, 'stroke-dasharray="5 4"') + P().map(([l, h], k) => dot(X(l), Y(h), "f1", k === at ? 6 : 2.8)).join("") });
  key(host, [["f1", "an hour around noon", "dot"], ["ink", "the lid: dots above it have left the mixed air"]]); const out = quiet(host), tell = (k) => { at = k; p.redraw(); const [l, h] = P()[k], N = D.year[b].noon; say(out, "In half of the hours around noon the gas ends higher than ", [`${num(N.high[1], 0)} m`], `, and it is over the lid in ${pc(N.over, N.over && N.over < 0.1 ? 1 : 0)} of them. This hour: lid ${about(l)} m, gas ${about(h)} m.`); };
  pointing(p, P, tell); pick(tools, burns.map(burntWords), 1, (k) => { b = burns[k]; tell(at); }); tell(at);
}

// ---- lit and unlit, for a nose
function nose(box, alt) {
  const S = D.smells, words = { B: "sunny, light wind (B)", D: "windy or cloudy (D)", E: "cool night (E)" }, cut = (v) => lg(Math.max(v, 1e-4));
  views(box, Object.values(words), 1, Object.keys(words).map((m) => (h) => curves(h, alt, { x: S.x, log: true, ticks: [[10], [100], [1000], [10000]], first: nearest(S.x, 1000), xlab: "metres downwind", ylab: "methane at 1.5 m, ppm", y: [-3, 2.6], rows: [[-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]], lines: () => [{ y: S[m].unlit.map(cut), colour: "f4" }, { y: S[m].lit.map(cut), colour: "f1" }], keys: [["f4", "the flame is out: the same methane, cold"], ["f1", "the flame burns"]], tell: (i) => [`${about(S.x[i])} m downwind a nose smells `, [`${short(S[m].unlit[i])} ppm`], " of an unlit flare, and ", [S[m].lit[i] < 0.01 ? "less than 0.01 ppm" : `${short(S[m].lit[i])} ppm`], ` of a burning one that lets the same ${short(D.rate)} kg/h through.`] })));
}

// ---- the wind up there
function wind(box, alt) {
  const rows = burns.flatMap((b) => [["noon", "around noon"], ["all", "all hours"]].map(([k, w]) => ({ words: `${burntWords(b)}, ${w}`, half: D.year[b][k].faster[1], likely: [D.year[b][k].faster[0], D.year[b][k].faster[2]], high: D.year[b][k].high[1], colour: k === "noon" ? "f1" : "f4" })));
  rowsOf(box, alt, rows, { first: 2, x: [0.95, 2.8], ticks: [1, 1.5, 2, 2.5].map((v) => [v, `${v}×`]), xlab: "wind at the gas over wind at 10 m", tell: (r) => [`${r.words}: the gas ends ${num(r.high, 0)} m up (the middle hour), and the wind there is `, [`${num(r.half, 2)} times`], ` the wind at 10 m. 8 of 10 hours are between ${num(r.likely[0], 2)} and ${num(r.likely[1], 2)}.`] });
}

const FIGURES = { push, slice, year, nose, wind };
