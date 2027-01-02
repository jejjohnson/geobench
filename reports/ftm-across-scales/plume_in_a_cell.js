// ---- tutorial 30.5: a plume inside a grid cell
const D = DATA, T = D.table, N = D.at.length, BEST = T.findIndex((t) => t.hand === D.best);

// ---- one afternoon, three ways
function afternoon(box, alt) {
  const K = [["truth", "puffs all the way"], ["0", "the grid alone"], [String(D.best), "puffs, then the grid"]];
  swap(box, K.map(([, w]) => w), 0, (h, k) => { const V = D.maps[K[k][0]].flat(), s = N * D.pixel, c = D.cell / D.pixel; let m = 0; V.forEach((v) => { m = Math.max(m, v); });
    squares(h, alt, { rows: N, columns: N, size: [s, s], values: V.map((v) => Math.sqrt(Math.max(v, 0))), full: 1, start: [`${big(K[k][1])}: `, [`${num(m, 2)} ppb`], ` in the strongest pixel, for a leak of 1 t/h. The picture is ${count(s)} km wide.`], tell: (v) => ["This pixel: ", [`${num(v * v, 3)} ppb`], " for a leak of 1 t/h."] }); });
}

// ---- when to hand over
function handing(box, alt) {
  const X = T.map((_, i) => i), K = [["near", "pixels within 100 km", "f1"], ["cells", "grid cells, everywhere", "f3"]];
  curves(box, alt, { x: X, y: [0, 1], ticks: X.map((i) => [i, T[i].hand ? km(T[i].hand * D.cell).replace(" km", "") : "at once"]), rows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, off(v)]), xlab: "half-width σ of a puff when the grid takes it, km", ylab: "typical error", lines: () => K.map(([n, , c]) => ({ y: T.map((t) => t[n][1]), lo: T.map((t) => t[n][0]), hi: T.map((t) => t[n][2]), colour: c, dots: true })), keys: K.map(([, w, c]) => [c, w]), first: BEST, tell: (i) => [i ? `Handed over at ${km(T[i].hand * D.cell)}: ` : "All gas into the grid at once: ", [`${off(T[i].near[1])} off`], ` near the leak, ${off(T[i].cells[1])} in the cells. `, i ? `${T[i].left[1]} puffs at a time for each leak.` : "No puffs."] });
}

// ---- how wide a puff is, and a pixel, a cell, a global cell
function widths(box, alt) {
  const [a, w] = D.width; curves(box, alt, { x: a, log: true, y: [0, 22], ticks: [0.1, 1, 6, 24].map((v) => [v, v < 1 ? "6 min" : `${v} h`]), rows: step(0, 20, 5), xlab: "age of a puff", ylab: "half-width σ, km", lines: () => [{ y: w, colour: "f1", dots: true }, { y: a.map(() => D.best * D.cell), colour: "ink", dash: true }], keys: [["f1", "a puff"], ["ink", `where we hand it over, ${km(D.best * D.cell)}`]], first: 3, tell: (i) => [`After ${a[i] < 1 ? `${num(a[i] * 60, 0)} minutes` : `${a[i]} hour${a[i] > 1 ? "s" : ""}`} a puff is `, [`${km(w[i])}`], ` to each side. A grid cell is ${km(D.cell)} wide.`] });
}

// ---- the leak's rate from one picture
function rates(box, alt) {
  const r = (v) => num(v, 0); dots(box, alt, { x: [0, 45], y: [0, 45], xticks: step(0, 40, 10), yticks: step(0, 40, 10), xlab: "rate by the grid alone, t/h", ylab: "by puffs, then grid, t/h", r: 5, opacity: 0.8, points: () => D.rates.map(([x, y]) => ({ x, y, colour: "f1" })), lines: () => [[[D.leak, D.leak], [0, 45], "ink", true], [[0, 45], [D.leak, D.leak], "ink", true]], keys: [["f1", "one afternoon", "dot"], ["ink", `the true rate, ${D.leak} t/h`]], tell: (q) => ["On this afternoon the grid alone says ", [`${r(q.x)} t/h`], ` and puffs with the grid say ${r(q.y)}.`] });
}
const FIGURES = { afternoon, handing, widths, rates };
