// ---- tutorial 24.7: a network in place of the particles
const D = DATA, G = D.grid, CELLS7 = G.along * G.aside;
const W7 = D.network.layers.map((l) => { const q = unpack(l.weight, Int8Array), b = unpack(l.bias, Float32Array); return { q, b, scale: unpack(l.scale, Float32Array), rows: l.rows, columns: l.columns }; });
// the network itself: 5 numbers in, one number for each cell out
function network(now, change, turn) {
  let z = [now, change, turn, 0, 0].map((v, i) => (v - D.network.mean[i]) / D.network.scale[i]);
  W7.forEach((l, k) => { const o = new Float32Array(l.rows); for (let r = 0; r < l.rows; r++) { let t = l.b[r]; for (let c = 0; c < l.columns; c++) t += l.q[r * l.columns + c] * l.scale[r] * z[c]; o[r] = k < W7.length - 1 ? Math.tanh(t) : D.network.out * Math.log1p(Math.exp(t)); } z = o; }); return z;
}
// the map with the wind of now to the right
const lay = (box, alt, value, full = D.full) => sheet(make("div", box), alt, G.aside, G.along, (i) => value((i % G.along) * G.aside + Math.floor(i / G.along)), full, () => stroke(1, G.aside - 1.6, 11, G.aside - 1.6, "ink", 0.45) + `<text x="6" y="${G.aside - 2.5}" text-anchor="middle" class="ink" style="font-size:2px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.6px">2 km</text>` + `<circle cx="1" cy="${G.aside / 2}" r="1" fill="none" stroke="var(--f3)" stroke-width="0.45"/>`);

// ---- live: the network runs here
function live(box, alt) {
  const tools = make("div", box, "tools"), L = D.ranges, a = slider(tools, "Turn of the wind in an hour", -100, 100, 5, 45, (v) => `${v}°`), u = slider(tools, "Wind now", L.now[0], L.now[1], 0.1, 3, (v) => `${num(v)} m/s`), b = slider(tools, "An hour ago", -0.4, 0.4, 0.05, 0, (v) => `${num(Math.exp(v) * u.value)} m/s`); let v, took = 0;
  const run = () => { const t = performance.now(); v = network(u.value, b.value, a.value); took = performance.now() - t; }; run(); const go = lay(box, alt, (i) => v[i]);
  key(box, [["f1", "how much this ground counts for the pixel", "dot"], ["f3", "the pixel", "dot"]]); const out = quiet(box), again = () => { [a, u, b].forEach((s) => s.put()); run(); go(); say(out, `Made on your device by a network with ${count(D.network.size)} numbers, in `, [`${num(Math.max(took, 0.1), 1)} ms`], ". ", Math.abs(a.value) > L.turn[1] ? "It has never seen a wind that turns this fast. Don't trust this one." : ""); }; [a, u, b].forEach((s) => (s.input.oninput = again)); again();
}

// ---- maps: one wind that none of them has seen
function maps(box, alt) {
  const S = D.shown, V = ["particles", "network", "between", "smooth", "straight"].map((k) => opened(S[k])), words = ["many more particles", "the network", "the plain interpolation", "the smoothed one", "as if it never turned"], tools = make("div", box, "tools"); let w = 0, diff = 0;
  const go = lay(box, alt, (i) => (diff ? V[w][i] - V[0][i] : V[w][i])); key(box, [["f1", "counts for the pixel (or too much)", "dot"], ["f4", "too little", "dot"]]); const out = quiet(box), show = () => { go(); say(out, `The wind is ${num(S.wind[0])} m/s now and turned by ${num(Math.abs(S.wind[2]), 0)}° in the last hour. `, w ? "Its error: " : "This run is the judge.", ...(w ? [[pc(S.errors[w - 1], 0)], "."] : [])); };
  pick(tools, words, 0, (k) => { w = k; show(); }); const g = make("div", box, "tools"); pick(g, ["the map", "less the particles"], 0, (k) => { diff = k; show(); });
}

// ---- runs
function runs(box, alt) {
  const T = D.table; curves(box, alt, { x: T.map((t) => t.cases), log: true, first: T.length - 1, ticks: T.map((t) => [t.cases, String(t.cases)]), xlab: "runs of the particles to learn from", ylab: "error for winds that are new", y: [0, D.top], rows: D.rows.map((v) => [v, pc(v, 0)]), lines: () => [{ y: T.map((t) => t.network), colour: "f3", dots: true }, { y: T.map((t) => t.between), colour: "f2", dots: true }, { y: T.map((t) => t.smooth), colour: "f1", dots: true }, { y: T.map(() => D.floor.again), colour: "ink", dash: true }, { y: T.map(() => D.floor.cheap), colour: "f4", dash: true }], keys: [["f3", "the network"], ["f2", "a plain interpolation, through every run"], ["f1", "a smoothed one, that may miss them"], ["f4", "one cheap run of the particles (dashed)"], ["ink", "the judge against itself (dashed)"]], tell: (i) => [`After ${T[i].cases} runs, half of the new winds are off by less than `, [pc(T[i].network, 0)], " (network), ", [pc(T[i].between, 0)], " (interpolation) and ", [pc(T[i].smooth, 0)], ` (smoothed). Forget the turn, and it's ${pc(D.floor.straight, 0)}.`] });
}

// ---- sites
const sites = (box, alt) => bars(box, alt, () => D.sites, { top: 1, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: the right site in `, [pc(r.value, 0)], ` of ${D.leaks} pictures. Half of its rates lie under ${num(r.ratio, 2)} times the truth.`] });

// ---- time
const spell = (s) => (s >= 1 ? `${num(s, 1)} s` : s >= 1e-3 ? `${num(1e3 * s, s < 0.01 ? 1 : 0)} ms` : `${num(1e6 * s, 0)} µs`);
function time(box, alt) {
  const T = D.time, N = [1, 10, 100, 1000, 1e4, 1e5, 1e6]; curves(box, alt, { x: N, log: true, first: 3, ticks: [[1, "1"], [100, "100"], [1e4, "10,000"], [1e6, "1 million"]], xlab: "footprints that you need", ylab: "time, all included", y: [-3, 6.5], rows: [[-3, "1 ms"], [0, "1 s"], [lg(60), "1 min"], [lg(3600), "1 h"], [lg(86400), "1 day"]], lines: () => [{ y: N.map((v) => lg(T.particles * v)), colour: "f4" }, { y: N.map((v) => lg(T.learn + T.network * v)), colour: "f3" }], keys: [["f4", "particles each time"], ["f3", "the network, with its training runs"]], tell: (i) => [`${count(N[i])} footprint${i ? "s" : ""}: the particles take `, [long(T.particles * N[i])], ", the network ", [long(T.learn + T.network * N[i])], `. One footprint: ${spell(T.particles)} against ${spell(T.network)}.`] });
}
const long = (s) => (s < 60 ? spell(s) : s < 3600 ? `${num(s / 60, 0)} min` : s < 86400 ? `${num(s / 3600, 1)} h` : `${num(s / 86400, 1)} days`);

// ---- far
const far = (box, alt) => bars(box, alt, () => D.far, { tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: off by `, [pc(r.value, 0)], " for half of the winds."] });

const FIGURES = { live, maps, runs, sites, time, far };
