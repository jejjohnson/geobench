// ---- tutorial 6.2: what goes on inside a box
const D = DATA, KIND = { day: "sunny", windy: "windy", night: "clear night" };
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const LETTER = (m) => `letter ${m}`, kz = (v) => (v == null ? "nothing" : `${short(v)} m²/s`);

// ---- K against height, by three recipes
function recipes(box, alt) {
  const tools = make("div", box, "tools"), B = slider(tools, "side of a box for Smagorinsky", 2, 100, 1, 20, (v) => `${v} m`), host = make("div", box); let k = 0, go;
  const row = (s) => { const c = (B.value / 20) ** 2; return [{ v: s.constant.map(lg), colour: "f2" }, { v: s.similar.map(lg), colour: "f1" }, { v: s.smag.map((v) => lg(Math.max(v * c, 1e-9))), colour: "f4" }]; };
  const draw = () => { const S = D.shown[k]; go = tower(host, alt, { z: D.heights, log: true, y: [0.5, 200], first: nearest(D.heights, 10), x: [-3, 3], xticks: [-2, 0, 2].map((e) => [e, short(10 ** e)]), xlab: "mixing K, m²/s", zrows: [[1, "1"], [10, "10"], [100, "100"]], lines: () => row(S), keys: [["f2", "one K for the letter"], ["f1", "Monin and Obukhov"], ["f4", "Smagorinsky"]], tell: (i) => [`${KIND[S.kind]}, ${LETTER(S.letter)}, ${short(D.heights[i])} m up: one K for the letter says ${kz(S.constant[i])}, Monin and Obukhov say `, [kz(S.similar[i])], `, and Smagorinsky says ${kz(S.smag[i] * (B.value / 20) ** 2)} for boxes of ${B.value} m.`] }); };
  const t2 = make("div", tools); pick(t2, D.shown.map((s) => KIND[s.kind]), 0, (i) => { k = i; host.replaceChildren(); draw(); }); sliding([B], () => go());
}

// ---- a release, its samplers, and what the recipes say
function releases(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), S = slider(tools, "release, from the sunniest to the coldest", 0, D.runs.length - 1, 1, 10, (v) => `${D.runs[v]}`), kg = 1e6 / 3600, x = [40, 1000], all = { similar: "f1", constant: "f2", briggs: "f3" };
  const p = sheet(host, alt, { x, y: [0.1, 200], xlog: true, ylog: true, xticks: [50, 100, 200, 400, 800], yticks: [0.1, 1, 10, 100], xlab: "metres downwind", ylab: "gas across the plume, mg/m², for 1 kg/h", draw: (X, Y) => Object.entries(all).map(([n, c]) => line(path(D.arcs.map(X), D.says[n][S.value].map((v) => Y(v * kg))), c, 2.3)).join("") + D.arcs.map((a, i) => dot(X(a), Y(D.measured[S.value][i] * kg), "ink", 4.5)).join("") });
  key(host, [["ink", "the samplers", "dot"], ["f1", "Monin and Obukhov"], ["f2", "one K for the letter"], ["f3", "the plume's formula with the letter"]]); const out = quiet(host);
  const go = () => { p.redraw(); const s = S.value, r = (n) => num(D.says[n][s][4] / D.measured[s][4], 2), L = 1 / D.inverse[s]; say(out, `Release ${D.runs[s]}, ${D.day[s] ? "by day" : "by night"}, ${LETTER(D.letters[s])}. At 800 m Monin and Obukhov's recipe says `, [`${r("similar")} times`], ` what the samplers had. One K says ${r("constant")} and the letter's plume ${r("briggs")} times.`); }; sliding([S], go); go();
}

// ---- the middle release, by arc
function ratio(box, alt) {
  const part = { day: 0, night: 1 }, names = { similar: "Monin and Obukhov", both: "the same with two learned numbers", constant: "one K for the letter", briggs: "the letter's plume" }, tint = { similar: "f1", both: "ink", constant: "f2", briggs: "f3" };
  views(box, ["by day", "by night"], 0, ["day", "night"].map((w) => (h) => { const V = (n) => D.scores[n][w]; curves(h, alt, { x: D.arcs, log: true, first: 4, ticks: [[50], [100], [200], [400], [800]], xlab: "metres downwind", ylab: "said over measured, the middle release", y: [lg(0.3), lg(3.3)], rows: [0.33, 0.5, 1, 2, 3].map((v) => [lg(v), v === 0.33 ? "⅓" : v === 0.5 ? "½" : `${v}`]), lines: () => Object.keys(names).map((n) => ({ y: V(n).middle.map(lg), colour: tint[n], dots: true, dash: n === "both", ...(n === "similar" ? { lo: V(n).likely[0].map(lg), hi: V(n).likely[1].map(lg) } : {}) })), keys: Object.keys(names).map((n) => [tint[n], names[n]]), tell: (i) => [`${D.arcs[i]} m downwind, ${w === "day" ? "by day" : "by night"}: Monin and Obukhov's recipe says `, [`${num(V("similar").middle[i], 2)} times`], ` what was there, with two learned numbers ${num(V("both").middle[i], 2)}. One K for the letter says ${num(V("constant").middle[i], 2)}, the letter's plume ${num(V("briggs").middle[i], 2)}.`] }); }));
}

// ---- how wrong each pair of numbers is
function valley(box, alt) {
  const { factors: F, losses: L, miss: M } = D.valley, flat = F.flatMap((_, i) => L.map((_, j) => M[i][j])), low = Math.min(...flat), nf = F.length, nl = L.length, each = 3; let hit = F.reduce((b, v, i) => (Math.abs(v - 1) < Math.abs(F[b] - 1) ? i : b), 0);
  const miss = (k) => M[k % nf][Math.floor(Math.floor(k / nf) / each)]; const go = pixelMap(box, alt, nf, nl * each, (k) => ["f1", clamp((miss(k) - low) / 0.6, 0, 1)], (k) => { hit = k; tell(); }); go();
  key(box, [["panel", "pale: close to the samplers", "dot"], ["f1", "orange: far off", "dot"]]); const out = quiet(box);
  const tell = () => { const l = L[Math.floor(Math.floor(hit / nf) / each)]; say(out, `From left to right the recipe's K is multiplied by ${num(F[0], 1)} to ${num(F.at(-1), 1)}, and from the bottom up the ground takes 0 to ${num(100 * L.at(-1), 0)} cm of gas a second. With ${num(F[hit % nf], 2)} times K and ${num(100 * l, 2)} cm/s the recipe is off by a factor of `, [num(miss(hit), 2)], ". Point at other places."); }; tell();
}

// ---- K that boxes need, and Smagorinsky's
function inside(box, alt) {
  const I = D.inside;
  curves(box, alt, { x: I.boxes, log: true, first: 1, ticks: [[50], [100], [200], [400], [800]], xlab: "side of a box, m", ylab: "mixing across the walls, m²/s", y: [-50, 200], rows: [-50, 0, 50, 100, 150].map((v) => [v, `${v}`.replace("-", "−")]), lines: () => [{ y: I.need, lo: I.low, hi: I.high, colour: "f1", dots: true }, { y: I.says, colour: "f4", dots: true }], keys: [["f1", "what the boxes need; the band is 8 of 10 moments and plumes"], ["f4", "what Smagorinsky says"]], tell: (i) => [`Boxes of ${I.boxes[i]} m need a K of `, [`${num(I.need[i], 0)} m²/s`], `, and single moments need ${num(I.low[i], 0).replace("-", "−")} to ${num(I.high[i], 0)}. Smagorinsky says ${num(I.says[i], 0)}. Wall by wall the two go together with a correlation of ${num(I.alike[i], 2)}.`] });
}

// ---- heat goes up though it's warmer above
function uphill(box, alt) {
  const H = D.uphill, low = Math.min(...H.warm), here = H.middle.map((z, i) => [z, H.warm[i] - low]).filter(([z]) => z < H.below), up = H.top.map((z, i) => [z, H.heat[i]]).filter(([z]) => z < H.below), at = up.map(([z]) => z);
  const rows = [0, 400, 800, 1200].map((v) => [v, count(v)]), coldest = here.reduce((a, b) => (b[1] < a[1] ? b : a))[0];
  views(box, ["how warm it is", "the heat that goes up"], 0, [
    (h) => tower(h, alt, { z: here.map(([z]) => z), y: [0, H.below], first: 8, zrows: rows, x: [0, 0.4], xticks: [0, 0.1, 0.2, 0.3, 0.4].map((v) => [v, `${v}`]), xlab: "K warmer than the coolest height", lines: () => [{ v: here.map(([, v]) => v), colour: "f1" }], tell: (i) => [`${count(here[i][0])} m up the air is `, [`${num(here[i][1], 2)} K`], ` warmer than at ${count(coldest)} m, where it's coolest (counted as if it were brought down to the ground).`] }),
    (h) => tower(h, alt, { z: at, y: [0, H.below], first: 8, zrows: rows, x: [-0.05, 0.2], xticks: [0, 0.1, 0.2].map((v) => [v, `${v}`]), xlab: "heat that goes up, K m/s", lines: () => [{ v: up.map(([, v]) => v), colour: "f4" }], tell: (i) => [`${count(at[i])} m up, `, [`${num(up[i][1], 3)} K m/s`], ` of heat go up. ${at[i] > coldest ? "It's warmer above than below here, and the heat goes up all the same." : "It's warmer below than above here, as it should be."}`] }),
  ]);
}

const FIGURES = { recipes, releases, ratio, valley, inside, uphill };
