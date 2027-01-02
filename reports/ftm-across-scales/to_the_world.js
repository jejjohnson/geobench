// ---- tutorial 30.7: from surveyed basins to the world
const D = DATA, W = D.world, Mt = (v) => `${v < 9950 ? num(v / 1e3, 1) : num(v / 1e3, 0)} Mt`, kt = (v) => (v < 1000 ? `${count(round2(v))} kt` : Mt(v));
const SITE = { small: "a well with little output", wells: "another well", compressors: "a compressor station", plants: "a gas plant" }, tons = (v) => (v * 1e6) / 8760;

// ---- what one of each kind gives off
function kinds(box, alt) {
  const B = D.basins; rowsOf(box, alt, B.kinds.map((k, i) => { const r = B.each[i].map(tons); return { words: SITE[k], half: lg(r[1]), likely: [lg(r[0]), lg(r[2])], r, n: i }; }), { first: 2, x: [-1.2, 3.4], ticks: tens(-1, 3), xlab: "kg/h from one of them, on average", tell: (r) => [big(r.words) + ": ", [`${said(r.r[1])} kg/h`], `, and ${said(r.r[0])} to ${said(r.r[2])}. This kind holds ${off(B.share[r.n])} of a basin's gas in the middle.`] });
}

// ---- each region told from the others
function against(box, alt) {
  const K = [["basins", "US basins", "sites"], ["countries", "countries", "all"]]; swap(box, K.map(([, w]) => w), 0, (h, k) => { const S = D[K[k][0]], t = S.tests[K[k][2]]; dots(h, alt, { logx: true, logy: true, x: [25, 7000], y: [25, 7000], xticks: [[100, "0.1"], [1000, "1"], [5000, "5"]], yticks: [[100, "0.1"], [1000, "1"], [5000, "5"]], xlab: "told from the others, million tonnes a year", ylab: "seen by TROPOMI", r: 5, first: k ? 14 : 4, points: () => S.names.map((n, i) => ({ x: t.ranges[i][1], y: S.gas[i], colour: "f1", i })), lines: () => [[[25, 7000], [25, 7000], "ink", true]], keys: [["f1", k ? "a country" : "a basin", "dot"], ["ink", "told right"]], tell: (q) => { const r = t.ranges[q.i]; return [`${S.names[q.i]}: told `, [kt(r[1])], ` (${kt(r[0])} to ${kt(r[2])}). TROPOMI sees ${kt(q.y)}.`]; } }); });
}

// ---- which count carries best
function rule(box, alt) {
  const K = [["basins", "US basins", { sites: "wells, stations and plants", wells: "wells only", output: "gas and oil output", gas: "gas output only" }, "sites"], ["countries", "countries", { all: "gas, oil and flares", output: "gas and oil output", gas: "gas output only", flares: "flares only" }, "all"]];
  swap(box, K.map(([, w]) => w), 0, (h, k) => { const S = D[K[k][0]]; told(h, alt, { x: [1, 10.5], ticks: [[1, "1"], [2, "2"], [4, "4"], [6, "6"], [8, "8"]], xlab: "typical factor that it misses by", rows: Object.entries(K[k][2]).map(([n, w]) => ({ words: big(w), value: S.tests[n].factor, colour: n === K[k][3] ? "f1" : "f4", said: fold(S.tests[n].factor), n })), tell: (r) => { const t = S.tests[r.n]; return [`${r.words}: off by a factor of `, [num(t.factor, 1)], `, ${num(t.typical, 1)} for the middling region. The 90 % range holds ${t.held} of ${t.regions}.`]; } }); });
}

// ---- the world
function world(box, alt) {
  const K = [["observed", `${W.surveyed} countries and ten US basins, as seen`, "f1"], ["others", `${W.countries - 1} other countries, told from them`, "f2"], ["pooled", "those, with one rate: all gas over all output", "f4"], ["with_usa", "the world", "f1"], ["total", "the world, with the United States told too", "f4"]];
  W.pooled = [W.pooled, W.pooled, W.pooled].flat().slice(0, 3); rowsOf(box, alt, K.map(([n, w, c]) => ({ words: w, half: W[n][1] / 1e3, likely: [W[n][0] / 1e3, W[n][2] / 1e3], r: W[n], colour: c })), { first: 3, x: [0, 158], ticks: step(0, 150, 50), xlab: "million tonnes of methane a year", tell: (r) => [big(r.words) + ": ", [Mt(r.r[1])], r.r[0] === r.r[2] ? "." : `, and ${Mt(r.r[0])} to ${Mt(r.r[2])}.`] });
}
function top(box, alt) {
  rowsOf(box, alt, W.top.map(([n, ...r]) => ({ words: n, half: lg(r[1]), likely: [lg(r[0]), lg(r[2])], r, colour: "f2" })), { x: [1.7, 4.9], ticks: [[2, "0.1"], [3, "1"], [4, "10"]], xlab: "million tonnes a year", tell: (r) => [`${r.words}: `, [Mt(r.r[1])], `, and ${Mt(r.r[0])} to ${Mt(r.r[2])}. The survey has no number for it.`] });
}
const FIGURES = { kinds, against, rule, world, top };
