// ---- tutorial 17.1: smooth first
const D = DATA, L = leafs(D.leaks);

// ---- a leak, blurred while you drag
function blurs(box, alt) {
  const top = make("div", box, "tools"), tools = make("div", box, "tools"), KINDS = [["Gaussian", (m, l, v) => blur(m, l.rows, l.columns, v * 0.3)], ["median", (m, l, v) => median(m, l.rows, l.columns, 2 * Math.round(v) + 1)], ["total variation", (m, l, v) => flat(m, l.rows, l.columns, v * 0.3)]]; let k = 1, w = 0, v = 4, m, go;
  const words = () => [`${num(v * 0.3, 1)} pixels wide`, `${2 * v + 1} pixels wide`, `weight ${num(v * 0.3, 1)}`][w], calc = () => { m = KINDS[w][1](L[k].map, L[k], v); let t = 0, n = 0, e = 0; for (let i = 0; i < m.length; i++) if (!L[k].truth[i]) { t += m[i]; e += m[i] ** 2; n++; } const sd = Math.sqrt(e / n - (t / n) ** 2), peak = m.reduce((a, x, i) => (L[k].truth[i] && x > a ? x : a), -9); if (go) go(); say(out, KINDS[w][0], ", ", [words()], ". Outside the plume the noise is ", [num(sd, 2)], ", and the plume's brightest pixel ", [num(peak, 1)], ". That's ", [`${num(peak / sd, 0)} to one`], "."); };
  const s = slider(tools, "How much", 0, 8, 1, v, (x) => (x ? [`${num(x * 0.3, 1)} pixels`, `${2 * x + 1} × ${2 * x + 1} pixels`, `weight ${num(x * 0.3, 1)}`][w] : "nothing")); const host = make("div", box), out = (key(box, [["f1", "gas, full colour at 3 noises", "dot"], ["ink", "the true plume"]]), quiet(box));
  go = plate(host, alt, L[0].rows, L[0].columns, () => ({ value: m || L[k].map, full: 3, layers: [{ on: L[k].truth, colour: "ink", wide: 2 }] }));
  s.input.addEventListener("input", () => { v = s.value; s.put(); calc(); }); pick(top, KINDS.map((x) => x[0]), 0, (j) => { w = j; s.put(); calc(); }); pick(top, L.map((l) => kgs(l.rate)), 1, (j) => { k = j; calc(); });
}

// ---- a cut through a block of gas
function cut(box, alt) {
  const C = D.cut, X = range(0, C.truth.length - 1, 1); views(box, ["Gaussian", "median", "total variation"], 0, ["gaussian", "median", "variation"].map((n, j) => (h) => { const all = Object.entries(C[n]).filter(([m]) => [[0.5, 1.25, 3], [3, 5, 7], [0.5, 1, 2]][j].includes(+m)); let a = 1; const tools = make("div", h, "tools"), host = make("div", h); const show = () => { host.replaceChildren(); const y = all[a][1]; curves(host, `${alt}. Shown: ${n}`, { x: X, first: 8, ticks: [0, 20, 40, 60].map((v) => [v, String(v)]), xlab: "pixel along the cut", ylab: "reading, noises", y: [-3, 6.5], rows: [-2, 0, 2, 4, 6].map((v) => [v, num(v, 0)]), lines: () => [{ y: C.seen, colour: "muted", width: 1 }, { y: C.truth, colour: "ink", width: 1.6, dash: true }, { y, colour: ["f4", "f3", "f1"][j] }], keys: [["muted", "as read"], ["ink", "the gas (dashed)"], [["f4", "f3", "f1"][j], "smoothed"]], tell: (i) => [`Pixel ${i}: read `, [num(C.seen[i], 1)], ", smoothed ", [num(y[i], 1)], `, true ${num(C.truth[i], 0)}.`] }); }; pick(tools, all.map(([m]) => (j === 1 ? `${m} pixels` : j ? `weight ${m}` : `${m} pixels`)), 1, (q) => { a = q; show(); }); }));
}

// ---- what is left of the noise
function noise(box, alt) { const N = D.noise, n0 = N[0]; curves(box, alt, { x: N.map((r) => r.much), first: N.findIndex((r) => r.much === 1.25), ticks: [0, 1, 2, 3, 4].map((v) => [v, String(v)]), xlab: "width of the blur, pixels", ylab: "noise that is left", y: [0, 1.05], rows: shareRows, lines: () => [{ y: N.map((r) => r.white / n0.white), colour: "muted", dash: true, dots: true }, { y: N.map((r) => r.noise / n0.noise), colour: "f4", dots: true }], keys: [["f4", "the desert"], ["muted", "made-up noise without a pattern (dashed)"]], tell: (i) => [`A blur of ${num(N[i].much, 2)} pixels leaves `, [pc(N[i].noise / n0.noise, 0)], " of the desert's noise, and ", [pc(N[i].white / n0.white, 0)], " of made-up noise."] }); }

function worth(box, alt) { bySize(box, alt, D.worth); }

const FIGURES = { blurs, cut, noise, worth };
