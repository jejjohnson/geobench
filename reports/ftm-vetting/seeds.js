// ---- tutorial 18.2: seeds and a background pool
const D = DATA, GROWN = ["not grown", "grown by 1 pixel", "grown by 2"];
function choose_(box, alt) {
  const tools = make("div", box, "tools"), more = make("div", box, "tools"), host = make("div", box), { rows, columns } = D.map, M = opened(D.map); let k = 3, g = 1, hit = null; const on = (s, i) => s[i] === "1", now = () => `${D.counts[k]} ${D.grown[g]}`;
  const go = tiles(host, alt, rows, columns, (i) => [["f1", clamp(M[i] / 2500, 0, 0.85)], ["f4", on(D.pools[now()], i) ? 0.55 : 0], ["rule", on(D.taken, i) ? 0.9 : 0], ["ink", on(D.seeds[now()], i) ? 0.85 : 0]], (i) => on(D.outline, i), (i) => { hit = i; tell(); });
  key(box, [["ink", "seeds", "dot"], ["f4", "pool", "dot"], ["f1", "gas on the filter's map", "dot"], ["rule", "other candidates, kept out", "dot"]]); const out = quiet(box);
  const tell = () => { const s = [...D.seeds[now()]].filter((c) => c === "1").length, o = D.one[`seeds ${now()}`]; say(out, `${s} seeds of ${D.pixels} pixels, ${D.inpool[now()]} pixels in the whole pool. The test reads `, [`${about(o[0])} ppm m`], ` from them.`, hit == null ? "" : ` This pixel reads ${about(M[hit])}.`); };
  pick(tools, D.counts.map((c) => `${c}`), 3, (j) => { k = j; go(); tell(); }); pick(more, GROWN, 1, (j) => { g = j; go(); tell(); });
}
function bias(box, alt) {
  curves(box, alt, { x: D.counts, log: true, first: 3, ticks: D.counts.map((v) => [v]), xlab: "strongest pixels that are seeds", ylab: "gas, ppm m, where there is none", y: [-60, 560], rows: [0, 100, 200, 300, 400, 500].map((v) => [v, count(v)]), lines: () => [{ y: D.strongest[0], colour: "f4", dots: true }, { y: D.empty[0], colour: "f2", dots: true }, { y: D.empty[1], colour: "f1", dots: true }], keys: [["f4", "the filter at the seeds"], ["f2", "the test, not grown"], ["f1", "the test, grown by one pixel"]],
    tell: (i) => [`With the ${D.counts[i]} strongest pixels of an empty outline the filter reads `, [`${about(D.strongest[0][i])} ppm m`], ", the test ", [`${about(D.empty[0][i])}`], ", and with seeds that grew by one pixel ", [`${about(D.empty[1][i])}`], ". The right answer is zero."] });
}
function known(box, alt) {
  rowsOf(box, alt, D.known.map((r, i) => ({ ...r, colour: i === 3 ? "f1" : "f4" })), { x: [0.3, 2], ticks: [0.5, 1, 1.5, 2].map((v) => [v, num(v, 1)]), first: 3, xlab: "gas that the test reads, over the gas we put in", tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: the middle one of ${r.count} leaks reads `, [`${num(r.half, 2)}`], ` of its gas, and 8 of 10 lie between ${num(r.likely[0], 2)} and ${num(r.likely[1], 2)}. The seeds of the middle leak hold ${about(r.truth)} ppm m.`] });
}
const FIGURES = { choose: choose_, bias, known };
