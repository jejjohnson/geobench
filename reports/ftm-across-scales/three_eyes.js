// ---- tutorial 30.1: one field, three kinds of satellite
const D = DATA, M = D.made, R = D.real, S = D.box.size;
const gone = (l) => l.at.map((p, k) => [p, l.rate[k], l.found[k] ? "f1" : "muted"]);

// ---- a made field and what each satellite gets of it
function field(box, alt) {
  const A = M.pictures.area, G = M.pictures.globe, L = M.leaks, found = L.found.filter(Boolean).length, ppb = (v) => ["This pixel: ", [`${num(v, 1)} ppb`], " over the background."];
  const leaks = [["ink", "a leak, as wide as its rate says", "dot"]];
  views(box, ["the field", "point imager", "area mapper", "global mapper"], 0, [
    (h) => squares(h, alt, { rows: 15, columns: 20, grid: 5, size: S, values: M.truth, full: 1, leaks: gone(L).map(([p, q]) => [p, q, "ink"]), keys: leaks, start: ["All there is: ", [`${L.rate.length} leaks`], ` with ${th(L.rate.reduce((a, b) => a + b, 0) / 1e3)}, and ${th(M.small)} from small sites.`], tell: (v) => ["This square lets go ", [th(v)], "."] }),
    (h) => squares(h, alt, { rows: 15, columns: 20, size: S, values: M.truth.map(() => 0), full: 1, leaks: gone(L), keys: [["f1", "found", "dot"], ["muted", "not found", "dot"]], start: ["In one look it finds ", [`${found} of ${L.rate.length} leaks`], ", and knows where each one is. No haze."], tell: () => ["In one look it finds ", [`${found} of ${L.rate.length} leaks`], ", and knows where each one is. No haze."] }),
    (h) => squares(h, alt, { rows: A.rows, columns: A.columns, size: S, values: A.seen, full: 30, start: ["Pixels of 2 km. ", ["Haze and a few streaks"], `, in a wind of ${num(A.wind, 1)} m/s. Full colour is 30 ppb.`], tell: ppb }),
    (h) => squares(h, alt, { rows: G.rows, columns: G.columns, size: S, values: G.seen, full: 30, start: ["Pixels of 6.5 km. ", ["One broad haze"], `, in a wind of ${num(G.wind, 1)} m/s. Full colour is 30 ppb.`], tell: ppb }),
  ]);
}

// ---- the real box
function real(box, alt) {
  const own = (o) => o.at.map((p, k) => [p, o.rate[k], "f1"]), none = R.methanesat.map.map(() => 0), T = R.tanager;
  views(box, ["a plane", "Tanager-1", "MethaneSAT", "TROPOMI"], 0, [
    (h) => { const s = ["Spring 2024: ", [`${count(R.plane.rate.length)} plumes`], `, ${th(R.plane.seen)} on average.`]; squares(h, alt, { rows: 15, columns: 20, size: S, values: none, full: 1, leaks: own(R.plane), start: s, tell: () => s }); },
    (h) => { const s = [`October 2024 to November 2026: `, [`${T.plumes} plumes`], ` in about ${num(T.looks, 0)} looks at each place. That's ${th(T.gas)} a look.`]; squares(h, alt, { rows: 15, columns: 20, size: S, values: none, full: 1, leaks: own(T), start: s, tell: () => s }); },
    (h) => squares(h, alt, { rows: 15, columns: 20, size: S, values: R.methanesat.extra, full: 30, start: [`The air on ${R.methanesat.day}, in squares of 5 km. `, ["Full colour is 30 ppb"], " over the background."], tell: (v) => ["This square: ", [`${num(v, 1)} ppb`], " over the background."] }),
    (h) => squares(h, alt, { rows: 3, columns: 4, size: S, values: R.globe.map, full: 10, start: ["What chapter 29 made of a year of looks: ", [th(R.globe.total)], ". Full colour is 10 t/h in a square."], tell: (v) => ["This wide square: ", [`${num(v, 1)} t/h`], "."] }),
  ]);
}

// ---- who holds the gas, by size
function sizes(box, alt) {
  const Z = D.sizes, e = Z.edges, names = ["small sites", ...e.map((v, k) => (k + 1 < e.length ? `${count(v)} to ${count(e[k + 1])} kg/h` : `above ${count(v)} kg/h`))], gas = [Z.small, ...Z.gas], got = [0, ...Z.found];
  swap(box, ["all the gas", "found in one look"], 0, (h, k) => told(h, alt, { first: 4, x: [0, 46], ticks: step(0, 40, 10), xlab: "t/h in the box, mean of the made fields", rows: names.map((w, i) => { const v = [gas, got][k][i]; return { words: big(w), value: v, colour: k ? "f1" : "f4", said: th(v), i }; }), tell: (r) => [`${r.words}: `, [th(gas[r.i])], ` in all. A point imager finds ${th(got[r.i])} of it in one look.`] }));
}

// ---- how good each is, by the size of a square
function blocks(box, alt) {
  const V = D.views, B = D.blocks, K = [["point", "point imager", "f1"], ["area", "area mapper", "f3"], ["globe", "global mapper", "f2"]];
  swap(box, ["one look", "many looks"], 0, (h, k) => { const s = k ? "_many" : "_look"; curves(h, alt, { x: B, y: [0, 2], ticks: B.map((v) => [v, num(v, 0)]), rows: [0, 0.5, 1, 1.5, 2].map((v) => [v, off(v)]), xlab: "side of a square, km", ylab: "typical error", lines: () => [...K.map(([n, , c]) => ({ y: V[n + s].errors, colour: c, dots: true })), { y: D.flat.errors, colour: "ink", dash: true }], keys: [...K.map(([, w, c]) => [c, w]), ["ink", "no satellite: our guess, the same everywhere"]], first: 0, tell: (i) => [`Squares of ${km(B[i])}: `, [K.map(([n, w]) => `${w} ${off(V[n + s].errors[i])}`).join(", ")], `. The guess without any satellite: ${off(D.flat.errors[i])}.`] }); });
}
const FIGURES = { field, real, sizes, blocks };
