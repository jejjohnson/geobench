// ---- tutorial 21.1: a plume inside the light model
const D = DATA, { rows, columns } = D.seen, SEEN = opened(D.seen), AT = D.leak, FULL = 15;
const IDEA = { line: ["straight line (the map)", "f2"], curve: ["curve, mean gas of the pixel", "f4"], one: ["light averaged in the pixel", "f3"] }, IDEAS = Object.keys(IDEA);

// ---- pixel
function pixel(box, alt) {
  const quietChannels = D.nm.map((v, i) => i).filter((i) => D.nm[i] < 2190), mean = (v) => quietChannels.reduce((t, i) => t + v[i], 0) / quietChannels.length;
  views(box, D.ways.map((m) => (m === "ground" ? "beside it" : `${m >= 1000 ? num(m / 1000, 1) + " km" : m + " m"}`)), 0, D.spectra.map((s, k) => (h) => {
    const P = IDEAS.map((n) => D.fits[n].spectra[k]), up = mean(s) - mean(P[2]), y = s.map((v) => v - up), top = Math.max(12, ...y, ...P[0]) * 1.08;
    curves(h, alt, { x: D.nm, first: D.nm.indexOf(D.channel), ticks: [2150, 2200, 2250, 2300, 2350].map((v) => [v, String(v)]), xlab: "wavelength, nm", ylab: "light that is missing, %", y: [-3, top], rows: [0, 10, 20, 30].filter((v) => v < top).map((v) => [v, String(v)]), lines: () => [{ y, colour: "ink", dots: true, width: 1 }, ...IDEAS.map((n, i) => ({ y: P[i], colour: IDEA[n][1] }))], keys: [["ink", "what we see"], ...IDEAS.map((n) => [IDEA[n][1], IDEA[n][0]])], tell: (i) => [`At ${count(D.nm[i])} nm, `, [`${num(y[i])} %`], ` is missing. Predicted: ${IDEAS.map((n, j) => num(P[j][i])).join(", ")} %, in the order of the key.`] });
  }));
}

// ---- maps
function maps(box, alt) {
  const V = Object.fromEntries(IDEAS.map((n) => [n, opened(D.fits[n].picture)])), tools = make("div", box, "tools"); let n = "line"; const turn = () => leak(AT[0] - 0.5, AT[1] - 0.5);
  const a = sheet(make("div", box), alt, rows, columns, (i) => SEEN[i], FULL, () => turn() + ruler(rows) + label(columns - 4, 8, "what we see", "end")), b = sheet(make("div", box), "The light that the plume predicts to be missing", rows, columns, (i) => V[n][i], FULL, () => turn() + label(columns - 4, 8, "what the plume predicts", "end")), c = sheet(make("div", box), "What is left", rows, columns, (i) => SEEN[i] - V[n][i], FULL, () => label(columns - 4, 8, "what is left", "end"));
  key(box, [["f1", "darker than the ground, full colour at 15 %", "dot"], ["f4", "brighter", "dot"]]); const out = quiet(box);
  pick(tools, ["straight line", "curve", "inside the pixel"], 0, (k) => { n = IDEAS[k]; a(); b(); c(); say(out, "Leak: ", [kgh(D.fits[n].rate)], ` (true: ${count(D.rate)}).`); });
}

// ---- handovers
function handovers(box, alt) {
  views(box, D.handovers.map((h) => `${num(h.size, 0)} m pixels`), 1, D.handovers.map((H) => (h) => curves(h, alt, { x: D.sizes, log: true, first: 3, ticks: [[300], [1000], [3000], [10000], [30000], [100000, "100,000"]], xlab: "leak, kg/h", ylab: "found, as a share of the truth", y: [0.68, 1.03], left: 46, rows: [0.7, 0.8, 0.9, 1].map((v) => [v, v === 1 ? "1" : num(v, 1)]), lines: () => IDEAS.map((n) => ({ y: H[n], colour: IDEA[n][1], dots: true })), keys: IDEAS.map((n) => [IDEA[n][1], IDEA[n][0]]), tell: (i) => [`A leak of ${count(D.sizes[i])} kg/h reads as `, [`${num(H.line[i], 3)}`], ` with the straight line, ${num(H.curve[i], 3)} with the curve and ${num(H.one[i], 3)} with the light averaged in the pixel.`] })));
}

// ---- scores
function scores(box, alt) {
  views(box, ["all 96", "below 2,000", "2,000 to 8,000", "above 8,000"], 3, D.torn.count.map((_, g) => (h) => rowsOf(h, alt, IDEAS.map((n) => ({ ...D.torn.ways[n][g], words: IDEA[n][0], colour: IDEA[n][1] })), { ...overTruth, first: 2, tell: ratio })));
}

// ---- blame
const FAULT = [["none", "Nothing is wrong"], ["torn", "The plume is torn"], ["shift", "Wavelengths off by 0.5 nm"], ["strong", "Lines 10 % stronger than we think"]];
function blame(box, alt) {
  views(box, ["nothing", "torn plume", "wavelengths", "line strength"], 2, FAULT.map(([n, words]) => (h) => {
    const f = D.faults[n]; curves(h, alt, { x: D.nm, first: D.nm.indexOf(D.channel), ticks: [2150, 2200, 2250, 2300, 2350].map((v) => [v, String(v)]), xlab: "wavelength, nm", ylab: "mean leftover in the plume, % of the light", y: [-0.95, 0.95], left: 46, rows: [-0.5, 0, 0.5].map((v) => [v, num(v, 1)]), lines: () => [{ y: f.mean, colour: "f1", dots: true }], tell: (i) => [`${words}: the leak reads as `, [kgh(f.rate)], ` (true: ${count(D.rate)}). Squared leftover of a pixel, beyond the ground: ${num(f.methane)} with methane's shape, ${num(f.rest)} with any other.`] });
  }));
}

const FIGURES = { pixel, maps, handovers, scores, blame };
