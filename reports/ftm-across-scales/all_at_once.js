// ---- tutorial 30.4: one estimate for all satellites
const D = DATA, T = D.made.table, Q = D.real;
const WAYS = [["seen", "only the leaks that were found", "f4"], ["before", "our belief, no satellite", "f4"], ["point", "point imager and belief", "f3"], ["area", "area mapper and belief", "f3"], ["globe", "global mapper and belief", "f3"], ["twice", "the global map plus the finds", "f2"], ["product", "three answers multiplied", "f2"], ["firm", "all at once, no offsets", "f2"], ["joint", "all at once, with offsets", "f1"]];

// ---- errors of each way
function ways(box, alt) {
  const K = [["whole", "the whole box", 0.95, 0.25], ["wide", "a wide square", 1.25, 0.25], ["small", "a small square", 2.1, 0.5]];
  swap(box, K.map(([, w]) => w), 0, (h, k) => { const [n, w, e, d] = K[k]; told(h, alt, { first: 8, x: [0, e * 1.2], ticks: range(0, e, d).map((v) => [v, off(v)]), xlab: "typical error, over the mean", rows: WAYS.map(([m, words, colour]) => ({ words: big(words), value: T[m][n], colour, said: off(T[m][n]), m })), tell: (r) => { const t = T[r.m]; return [`${r.words}: ${w} is `, [`${off(t[n])} off`], t.whole_in == null ? `. The total is ${off(Math.abs(t.lean))} too ${t.lean > 0 ? "high" : "low"} on average.` : `. Its 90 % range holds the box's total in ${off(t.whole_in)} of the fields.`]; } }); });
}

// ---- made boxes one by one
function boxes(box, alt) {
  const P = D.made.pairs, K = [["point", "point imager"], ["area", "area mapper"], ["globe", "global mapper"], ["joint", "all at once"]];
  swap(box, K.map(([, w]) => w), 3, (h, k) => dots(h, alt, { x: [40, 160], y: [40, 160], xticks: step(50, 150, 25), yticks: step(50, 150, 50), xlab: "true gas of the box, t/h", ylab: "the estimate, t/h", r: 4, opacity: 0.8, points: () => P[K[k][0]].map(([x, y]) => ({ x, y, colour: k === 3 ? "f1" : "f3" })), lines: () => [[[40, 160], [40, 160], "ink", true]], keys: [[k === 3 ? "f1" : "f3", "a made box", "dot"], ["ink", "a perfect estimate"]], tell: (q) => ["This box held ", [th(q.x)], ` and the estimate says ${th(q.y)}.`] }));
}

// ---- the real box
function real(box, alt) {
  const K = [["before", "what we believed first", "f4"], ["point", "with Tanager-1", "f3"], ["area", "with MethaneSAT", "f3"], ["globe", "with TROPOMI", "f3"], ["no_point", "all but Tanager-1", "f2"], ["no_area", "all but MethaneSAT", "f2"], ["no_globe", "all but TROPOMI", "f2"], ["joint", "all three at once", "f1"]];
  rowsOf(box, alt, K.map(([n, w, c]) => ({ words: w, half: Q[n].total, likely: [Q[n].total - Q[n].bar, Q[n].total + Q[n].bar], colour: c, n })), { first: 7, x: [0, 140], ticks: step(0, 125, 25), xlab: "gas of the box, t/h", tell: (r) => [big(r.words) + ": ", [th(r.half)], `, and ${th(Math.max(r.likely[0], 0))} to ${th(r.likely[1])}. Large leaks hold ${th(Q[r.n].parts[0])} of it.`] });
}

// ---- where the gas is
function map(box, alt) {
  squares(box, alt, { rows: 15, columns: 20, grid: 5, size: D.box, values: Q.joint.map, full: 0.6, start: ["All three at once: ", [th(Q.joint.total)], " in the box. Full colour is 0.6 t/h in a small square."], tell: (v) => ["This small square: ", [`${num(v, 2)} t/h`], "."] });
}

// ---- what each satellite's own factor turned out to be
function factors(box, alt) {
  const K = [["point", "Tanager-1"], ["area", "MethaneSAT"], ["globe", "TROPOMI"]], o = D.real.joint.offsets;
  rowsOf(box, alt, K.map(([, w], k) => ({ words: w, half: 1 + o[k], likely: [1 - D.factor[k] * 1.645, 1 + D.factor[k] * 1.645], colour: "f1", k })), { x: [0.2, 1.8], ticks: [[0.5, "0.5"], [1, "1 = no offset"], [1.5, "1.5"]], xlab: "its own part, over what we believed first", tell: (r) => [`${r.words}: an offset of `, [`${r.half > 1 ? "+" : "−"}${off(Math.abs(r.half - 1))}`], ` of what we believed first. Over the joint map, it reads ${num(D.real.joint.reads[r.k], 1)} times what is there. The pale bar is what we allowed before.`] });
}
const FIGURES = { ways, boxes, real, map, factors };
