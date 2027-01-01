// ---- tutorial 17.3: a high line finds, a low line draws
const D = DATA, L = leafs(D.leaks).map((l) => ({ ...l, map: blur(l.map, l.rows, l.columns, 1.25) }));

function grow(box, alt) {
  const top = make("div", box, "tools"), tools = make("div", box, "tools"); let k = 1, mask, go; const lo = slider(tools, "The low line", 0, 2, 0.05, 0.6, (v) => num(v, 2)), hi = slider(tools, "The high line", 0.5, 4, 0.05, 1.7, (v) => num(v, 2)), host = make("div", box); key(box, [...OUTLINES, ["f3", "above the high line", "dot"]]); const out = quiet(box);
  const calc = () => { const l = L[k], low = Math.min(lo.value, hi.value); mask = grown(l.map, l.rows, l.columns, low, hi.value); if (go) go(); const g = groups(mask, l.rows, l.columns); let wrong = 0; for (let i = 0; i < mask.length; i++) wrong += mask[i] && !l.truth[i] ? 1 : 0; say(out, [`${g.sizes.length - 1} piece${g.sizes.length === 2 ? "" : "s"}`], ", of ", [`${count(sum(mask))} pixels`], `, ${count(wrong)} of them outside the plume. The plume has ${count(sum(l.truth))}. Overlap `, [num(iou(mask, l.truth), 2)], "."); };
  for (const s of [lo, hi]) s.input.addEventListener("input", () => { s.put(); calc(); }); calc();
  go = plate(host, alt, L[0].rows, L[0].columns, () => ({ value: L[k].map, full: 3, tint: (i) => (L[k].map[i] > hi.value ? ["f3", 0.8] : null), layers: [{ on: L[k].truth, colour: "ink", wide: 2 }, { on: mask, colour: "f2", wide: 3, shade: 0.2 }] }));
  pick(top, L.map((l) => kgs(l.rate)), 1, (j) => { k = j; calc(); });
}

// ---- percolation
function flood(box, alt) {
  views(box, ["as it is", "blurred"], 0, ["raw", "calm"].map((n, j) => (h) => { const S = D.flood[n], X = D.flood.lines, rows = [["40", "f3"], ["80", "f4"], ["320", "f1"]]; curves(h, `${alt}. Shown: ${n}`, { x: X, first: nearest(X, j ? 0 : 0.225), ticks: [-0.5, 0, 0.5, 1, 1.5].map((v) => [v, num(v, 1)]), xlab: "the low line, in spreads of the map", ylab: "share of the map in the largest piece", y: [0, 0.8], rows: [0, 0.25, 0.5, 0.75].map((v) => [v, pc(v, 0)]), lines: () => rows.map(([s, c]) => ({ y: S[s], colour: c })), keys: rows.map(([s, c]) => [c, `a map of ${s} × ${s}`]), more: (f, W, H) => (j ? "" : `<line x1="${f.X(0.235)}" x2="${f.X(0.235)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--f2)" stroke-width="2"/>` + text(f.X(0.235) + 5, f.T + 12, "where it floods", "start")), tell: (i) => [`With the line at ${num(X[i], 2)}, the largest piece holds `, [pc(S["320"][i], 1)], " of the large map and ", [pc(S["40"][i], 1)], " of the small one."] }); }));
}

// ---- where to put the low line
function lows(box, alt) { const R = D.lows, X = R.map((r) => r.low); curves(box, alt, { x: X, first: X.indexOf(0.6), ticks: [0.2, 0.6, 1, 1.4].map((v) => [v, String(v)]), xlab: "the low line, in noises", ylab: " ", y: [0, 3.2], rows: [0, 1, 2, 3].map((v) => [v, String(v)]), lines: () => [{ y: R.map((r) => r.high), colour: "f4", dots: true }, { y: R.map((r) => r.mass), colour: "f1", dots: true }, { y: R.map((r) => r.over), colour: "f2", dots: true, dash: true }], keys: [["f4", "the high line for ten false pieces"], ["f1", "gas read, over the true gas"], ["f2", "drawn outside, over the plume's size (dashed)"]], tell: (i) => [`Low ${num(X[i], 1)}, high ${num(R[i].high, 2)}: leaks of 548 kg/h read `, [pc(R[i].mass, 0)], " of their gas, and ", [pc(R[i].over, 0)], " of a plume's size is drawn outside. Half of ", [`${about(R[i].half)} kg/h`], " are found."] }); }

function worth(box, alt) { bySize(box, alt, D.worth); }

const FIGURES = { grow, flood, lows, worth };
