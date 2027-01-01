// ---- tutorial 16.3: simulated or published labels
const D = DATA;
const wide = (rows) => { const v = Math.max(...rows.flatMap((r) => [r.half, ...r.likely].filter((x) => x != null))), top = Math.ceil(v / 100) * 100, step = top > 1200 ? 500 : top > 500 ? 200 : 100; return { x: [0, top * 1.06], ticks: range(0, top, step).filter((t) => t <= top).map((t) => [t, count(t)]) }; };
const race = (h, alt, rows, colours, first) => rowsOf(h, alt, rows.map((r, i) => ({ ...r, colour: colours(i) })), { ...wide(rows), first, xlab: "leak that is found half of the time, kg/h", none: "above 2,200", tell: leaks });

// ---- trained here, tested there
function places(box, alt) { const G = ["desert", "city", "farmland"]; views(box, ["tested in the desert", "in the city", "on fields"], 1, G.map((g) => (h) => race(h, `${alt}. Tested: ${g}`, D.places[g], (i) => (i === 0 ? "f4" : i === 1 ? "f2" : "f1"), 2))); }

// ---- a line carried over
function carried(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), G = ["desert", "city", "farmland"], N = [["noise", "f2"], ["desert", "f1"], ["city", "f4"], ["both", "f3"]], keep = D.lines.map((v, i) => i).filter((i) => D.lines[i] >= -4 && D.lines[i] <= 6), X = keep.map((i) => D.lines[i]), at = (g, n) => keep.map((i) => D.counts[g][n][i]), chance = (v) => 1 / (1 + Math.exp(-v)); let g = "city";
  const top = 2.7, go = curves(host, alt, { x: X, first: nearest(X, 0), ticks: [-4, -2, 0, 2, 4, 6].map((v) => [v, pc(chance(v), Math.abs(v) > 3 ? 1 : 0)]), xlab: "the line, as a probability", ylab: "false finds", y: [-0.05, top], left: 48, rows: [1, 3, 10, 30, 100, 300].map((v) => [lg(v), count(v)]), lines: () => N.map(([n, c]) => ({ y: at(g, n).map((v) => (v ? lg(v) : null)), colour: c })), keys: N.map(([n, c]) => [c, D.words[n]]), tell: (i) => [`False finds with the line at ${pc(chance(X[i]), 0)}: `, ...N.flatMap(([n], j) => [j ? ", " : "", [`${at(g, n)[i]}`], ` ${D.words[n]}`]), "."] });
  pick(tools, ["in the desert", "in the city", "on fields"], 1, (j) => { g = G[j]; go(); });
}

// ---- around the outline
function rim(box, alt) {
  const S = [["sindh", "f1", "Pakistan"], ["yamal", "f4", "Siberia"], ["santos_2", "f3", "off Brazil"]], X = D.rims.sindh.rows.map((r) => r[0]), at = (n) => X.map((x) => (D.rims[n].rows.find((r) => r[0] === x) || [])[1]);
  curves(box, alt, { x: X, first: 4, ticks: [-4, 0, 4, 8, 12, 16].map((v) => [v, String(v)]), xlab: "pixels from the outline, inside is below zero", ylab: "the filter's map, mean in noises", y: [-0.3, 4.2], rows: [0, 1, 2, 3, 4].map((v) => [v, String(v)]), more: (f, W, H) => upright(f, H, f.X(0), "ink"), lines: () => S.map(([n, c]) => ({ y: at(n), colour: c, dots: true })), keys: S.map(([, c, w]) => [c, w]), tell: (i) => [X[i] < 0 ? `Mean score ${num(-X[i], 1)} pixels inside: ` : `Mean score ${num(X[i], 1)} pixels outside: `, ...S.flatMap(([n, , w], j) => [j ? ", " : "", [at(n)[i] == null ? "too few pixels" : num(at(n)[i], 2)], ` in ${w === "off Brazil" ? "Brazil" : w}`]), "."] });
}

// ---- one leak, five teachers
function masks(box, alt) {
  const N = [["gas", "the gas"], ["filter", "filter"], ["city", "generous"], ["city_strict", "strict"], ["city_forget", "forgetful"], ["real", "published"], ["mixed", "half and half"]], tools = make("div", box, "tools"), host = make("div", box); host.style.maxWidth = "420px"; const V = { gas: opened(D.gas), filter: opened(D.filter), ...Object.fromEntries(Object.entries(D.maps).map(([n, m]) => [n, opened(m)])) }, { rows, columns } = D.gas; let w = "city", hit = null;
  const full = () => (w === "gas" ? 6 * D.noise : w === "filter" ? 6 : 1), go = scene(host, alt, rows, columns, (i) => V[w][i], full, () => [], (r, c) => { hit = r * columns + c; tell(); }), out = quiet(box);
  const tell = () => { const s = D.said[w]; say(out, ...(s ? ["In all 24 leaks of 1,000 kg/h, this network marks ", [`${count(s.pixels)} of ${count(D.true)}`], ` pixels of plume and ${count(s.false)} others. They hold `, [pc(s.gas, 0)], " of our gas."] : [w === "gas" ? "The gas that we put in." : "The filter's map, in which the networks look."]), hit == null ? "" : ` This pixel has ${about(V.gas[hit])} ppm m.`); };
  pick(tools, N.map((n) => n[1]), 2, (k) => { w = N[k][0]; go(); tell(); });
}

// ---- mixtures
function mixtures(box, alt) { const S = ["published", "ragged"]; views(box, ["leaks with published shapes", "ragged leaks"], 0, S.map((s) => (h) => race(h, `${alt}. Leaks: ${s}`, D.mixtures[s], (i) => (i === 0 ? "f4" : i < 5 ? "f1" : "f2"), 1))); }

const FIGURES = { places, carried, rim, masks, mixtures };
