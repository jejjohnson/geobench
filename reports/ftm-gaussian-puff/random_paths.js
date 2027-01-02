// ---- tutorial 4.3: random paths, and one picture against the mean
const D = DATA, M = D.memory, G = M.strong[1], x0 = D.x, metres = (a, b, s) => range(a, b, s).map((v) => [v, num(v, 0)]);
const spread = (x, g, l) => g * Math.sqrt(2 * l * l * (x / l - 1 + Math.exp(-x / l)));   // Taylor 1921
const normals = (seed) => { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * LN(1 - u())) * Math.cos(2 * Math.PI * u()); };
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));

// ---- how long a gust lasts
function gust(box, alt) {
  const t = M.lags, law = t.map((v) => Math.exp(-v / M.minutes));
  curves(box, alt, { x: t, first: 5, ticks: metres(0, 30, 10), xlab: "minutes later", ylab: "how alike the gust still is", y: [-0.35, 1.05], rows: [0, 0.5, 1].map((v) => [v, num(v, 1)]), lines: () => [{ y: law, colour: "f4", dash: true }, { y: M.kept, colour: "f1", dots: true }], keys: [["f1", `${count(M.hours)} hours at METEC`], ["f4", `e^(−t/τ) with τ = ${num(M.minutes, 1)} minutes`]], tell: (i) => [`${t[i]} minutes later a gust is `, [`${num(M.kept[i], 2)} alike`], `. The simple law says ${num(law[i], 2)}.`] });
}

// ---- puffs let go one after the other at the same place, each in its own hour
function walks(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), step = 50, x = range(0, 4000, step); let seed = 1, go;
  const S = slider(tools, "gusts, share of the wind", 0.05, 0.6, 0.01, Number(G.toFixed(2)), (v) => pc(v, 0)), L = slider(tools, "a gust lasts for", 100, 3000, 50, 1000, (v) => `${count(v)} m`);
  const all = () => { const r = normals(seed * 7919), a = Math.exp(-step / L.value); return range(1, 12, 1).map(() => { let g = S.value * r(), y = 0; return x.map((_, i) => { if (i) { y += g * step; g = a * g + Math.sqrt(1 - a * a) * S.value * r(); } return y; }); }); };
  let now = all(); go = curves(host, alt, { x, first: 20, ticks: metres(0, 4000, 1000), xlab: "metres downwind", ylab: "metres beside the wind's line", y: [-1300, 1300], rows: [-1000, -500, 0, 500, 1000].map((v) => [v, num(v, 0)]), lines: () => [{ y: x.map(() => 0), lo: x.map((v) => -1.2816 * spread(v, S.value, L.value)), hi: x.map((v) => 1.2816 * spread(v, S.value, L.value)), colour: "f4", width: 0.01 }, ...now.map((y) => ({ y, colour: "f1", width: 1.4 }))], keys: [["f1", "twelve puffs, each on another day"], ["f4", "where 8 of 10 puffs are", "band"]], tell: (i) => [`${count(x[i])} m downwind a puff is off the line by `, [`± ${num(spread(x[i], S.value, L.value), 0)} m`], ` (one σ). If a gust never ended it would be ${num(S.value * x[i], 0)} m.`] });
  const redo = () => { now = all(); go(); }; sliding([S, L], redo); pick(tools, ["these twelve", "twelve others"], 0, (k) => { seed = k ? seed + 1 : 1; redo(); });
}

// ---- the swing of the middle
function stray(box, alt) {
  const E = D.ways.eddies.sway; curves(box, alt, { x: x0, first: nearest(x0, 1000), ticks: metres(0, 4000, 1000), xlab: "metres downwind", ylab: "how far the middle swings, m (σ)", y: [0, 760], rows: metres(0, 600, 200), lines: () => [{ y: D.law, colour: "f4" }, { y: E, colour: "f1" }, { y: x0.map(() => D.default), colour: "ink", dash: true }], keys: [["f1", "400 simulated pictures"], ["f4", "METEC's gusts and Taylor's law"], ["ink", "plumax's own setting"]], tell: (i) => [`${about(x0[i])} m downwind the middle swings by `, [`${num(E[i], 0)} m in the simulation`], `. METEC and Taylor's law say ${num(D.law[i], 0)} m, and nothing in them was fitted.`] });
}

// ---- pictures of three worlds
function share(box, alt) {
  const kinds = { eddies: "eddies", shared: "all share a gust", own: "each keeps its own" }, names = [...range(1, D.shown, 1).map((k) => [`${k - 1}`, k === 1 ? "picture 1" : `${k}`]), ["m", "mean of 400"]], V = Object.fromEntries(Object.keys(D.maps).map((k) => [k, opened(D.maps[k])])), tools = make("div", box, "tools"), host = make("div", box); let k = "eddies", n = "0";
  const go = scene(host, alt, D.rows, D.columns, (i) => V[k + n][i], () => (n === "m" ? D.full / 2 : D.full), () => [], () => {}); key(host, [["f1", "gas; the leak is at the left edge", "dot"]]); const out = quiet(host), i = nearest(x0, 1000), tell = () => { const W = D.ways[k]; say(out, `1 km downwind, in this world: a picture is ${num(W.picture[i], 0)} m wide, its middle swings by ${num(W.sway[i], 0)} m, and the mean is `, [`${num(W.mean[i], 0)} m wide`], `. The thickest gas of a picture is ${num(W.peak[i], 1)} times that of the mean. Full colour is ${count(n === "m" ? D.full / 2 : D.full)} ppm·m.`); };
  pick(tools, Object.values(kinds), 0, (q) => { k = Object.keys(kinds)[q]; go(); tell(); }); pick(tools, names.map(([, w]) => w), 0, (q) => { n = names[q][0]; go(); tell(); });
}

// ---- which gusts make real plumes least surprising
function judged(box, alt) {
  const words = { offset: "moved once, at the start", own: "each puff keeps its own gust", slow: "all share it, and it lasts as at METEC", mast: "all share it, strength and memory from METEC", straight: "no gusts: a straight line" }, tint = { offset: "f3", own: "f2", slow: "f1", mast: "f4", straight: "ink" };
  views(box, [`${D.plumes[0]} real plumes`, "simulated plumes"], 0, ["real", "world"].map((w) => (h) => rowsOf(h, alt, Object.keys(words).map((k) => ({ words: words[k], half: lg(D.ahead[w][k].mean), likely: [D.ahead[w][k].likely[0], D.ahead[w][k].likely[2]].map(lg), real: D.ahead[w][k], colour: tint[k] })), { first: 0, x: [-0.6, 2.5], ticks: [0.5, 1, 5, 20, 100].map((v) => [lg(v), short(v)]), xlab: "behind a shared gust with a learned memory, nats a plume", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`${num(r.real.mean, 1)} nats a plume`], ` behind the best: gusts that all puffs share, with a strength and a memory learned from other plumes (it lasts for ${num(D.learned[w === "real" ? 0 : 2].shared.keeps, 0)} m). 8 of 10 redraws of the ${w === "real" ? "landfills" : "pictures"}: ${num(r.real.likely[0], 1)} to ${num(r.real.likely[2], 1)}.`] })));
}

// ---- how many pictures
function average(box, alt) {
  const c = D.counts, off = (k, q) => D.ways[k].off.map((v) => lg(v[q])); curves(box, alt, { x: c, log: true, first: 4, ticks: c.filter((_, i) => i % 2 === 0 || i === 7).map((v) => [v, `${v}`]), xlab: "pictures in the mean", ylab: "off from the mean of 400, at 1 km", y: [-1.1, 0.64], rows: [0.1, 0.2, 0.5, 1, 2].map((v) => [lg(v), pc(v, 0)]), lines: () => [{ y: off("eddies", 1), lo: off("eddies", 0), hi: off("eddies", 2), colour: "f1", dots: true }, { y: off("shared", 1), colour: "f4", dots: true }], keys: [["f1", "eddies, and 8 of 10 tries"], ["f4", "puffs that share a gust"]], tell: (i) => [`${c[i] === 1 ? "One picture is" : `The mean of ${c[i]} pictures is`} off by `, [pc(10 ** off("eddies", 1)[i], 0)], ` of the plume's own size in the world of eddies, and by ${pc(10 ** off("shared", 1)[i], 0)} with puffs.`] });
}

// ---- how uneven the gas is
function lumps(box, alt) {
  const words = { real: "real plumes over landfills", eddies: "simulated eddies", own: "puffs, each with its own gust", shared: "puffs that share a gust" }, tint = { real: "ink", eddies: "f1", own: "f2", shared: "f4" };
  rowsOf(box, alt, Object.keys(words).map((k) => ({ words: words[k], half: lg(D.clumps[k][1]), likely: [D.clumps[k][0], D.clumps[k][2]].map(lg), real: D.clumps[k], colour: tint[k] })), { first: 0, x: [lg(0.025), lg(1.3)], ticks: [0.03, 0.1, 0.3, 1].map((v) => [lg(v), pc(v, 0)]), xlab: "swing of the gas per metre along a plume", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": along the middle plume the gas per metre swings by a factor of ", [num(Math.exp(r.real[1]), 2)], `. In 8 of 10 plumes the factor is ${num(Math.exp(r.real[0]), 2)} to ${num(Math.exp(r.real[2]), 2)}.`] });
}

const FIGURES = { gust, walks, stray, share, judged, average, lumps };
