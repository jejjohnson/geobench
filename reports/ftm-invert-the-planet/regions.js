// ---- tutorial 33.1: the world in fourteen regions, and the closed answer
const P = D.puffs, K = D.known, R = D.real, C = D.kernel, T = D.trust, L = D.lumped;
const KIND = ["all but wetlands", "wetlands"], rowsFor = (kind) => SOURCES.map((s, k) => [s, k]).filter(([s]) => s[0] === kind), tint = ["f1", "f3"];

// a Tg of January on its way
function puffs(box, alt) {
  const V = maps(P.maps), tools = make("div", box, "tools"); let n = 0, hit = null, go; const bar = make("div", box, "tools"), month = slider(bar, "month", 0, 11, 1, 0, (k) => MONTH[k]); player(bar, month, 12, () => go(), 600);
  const map = world(box, alt, (i) => steep(V.at(n * 12 + +month.value)[i], 0.1, 10), { point: (i) => { hit = i; go(); } }); key(box, [["f1", "the column has more: pale from 0.1 ppb, full colour at 10", "dot"]]); const out = quiet(box);
  go = () => { map(); const k = +month.value; say(out, `${MONTH[k]}: the most in one box is `, [ppb(P.top[n][k], P.top[n][k] < 2 ? 2 : 1)], ".", ...(hit == null ? [] : [` ${spot(hit)}: ${ppb(V.at(n * 12 + k)[hit], 2)}.`])); };
  pick(tools, P.names.map(([kind, r]) => (kind === "wetlands" ? "wetlands, " : "") + r), 0, (k) => { n = k; if (go) go(); }); moved([month], go);
}

// a table of sources as rows: the maps in grey, the answer in colour, the truth as a tick
function sheet(box, alt, t, o = {}) {
  let kind = 0, go; const tools = make("div", box, "tools"), host = make("div", box);
  const rows = () => rowsFor(kind).map(([s, k]) => { const [lo, hi] = range90(t().found[k], t().sd[k]); return { words: s[1], k, value: t().found[k], lo, hi, pale: range90(t().prior[k], t().prior_sd[k]), truth: o.truth ? o.truth[k] : null, colour: tint[kind] }; });
  go = ranged(host, alt, rows, { x: [-20, 130], ticks: [0, 50, 100].map((v) => [v, String(v)]), xlab: "Tg in 2019", first: o.first ?? 11, tell: (r) => [`${r.words}, ${KIND[kind]}: `, [`${num(r.value, 0)} Tg`], ` (${num(r.lo, 0)} to ${num(r.hi, 0)}). The maps say ${num(t().prior[r.k], 0)}`, ...(r.truth == null ? [] : [`, the truth is ${num(r.truth, 0)}`]), "."] });
  key(box, [["muted", "the maps", "dot"], ["f1", "the answer with its 90 % range", "dot"], ...(o.truth ? [["ink", "the truth (the tick)"]] : [])]);
  pick(tools, KIND, 0, (k) => { kind = k; if (go) go(); }); return () => go();
}
const known = (box, alt) => { sheet(box, alt, () => K, { truth: K.truth }); };
function real(box, alt) { let w = "both", go; const tools = make("div", box, "tools"), host = make("div", box), out = quiet(box); go = sheet(host, alt, () => R[w]); const tell = () => { const s = R[w].whole; say(out, "All sources together: ", [`${count(s.found)} Tg`], ` (${count(range90(s.found, s.sd)[0])} to ${count(range90(s.found, s.sd)[1])}).`); }; pick(tools, ["satellite and flasks", "satellite", "flasks"], 0, (k) => { w = ["both", "sat", "flasks"][k]; if (go) { go(); tell(); } }); tell(); }

// what an answer is made of, and which answers hang together
function kernel(box, alt) {
  const names = SOURCES.map(([k, r]) => r + (k ? " (wet)" : "")), n = names.length, walls = range(0, n, 1); let w = 0, hit = [21, 9], go, out;
  const tools = make("div", box, "tools"), draw = section(box, alt, { height: 340, x: walls, y: walls, left: 20, xticks: [[7, "all but wetlands"], [19, "wetlands"]], yticks: [], xlab: "source", ylab: "answer", shade: (r, c) => { const v = (w ? C.together : C.kernel)[n - 1 - r][c]; return w && n - 1 - r === c ? 0 : v; }, more: (f) => `<line x1="${f.X(14)}" x2="${f.X(14)}" y1="${f.Y(0)}" y2="${f.Y(n)}" stroke="var(--ink)" stroke-dasharray="3 3"/><line x1="${f.X(0)}" x2="${f.X(n)}" y1="${f.Y(n - 14)}" y2="${f.Y(n - 14)}" stroke="var(--ink)" stroke-dasharray="3 3"/>`, point: (r, c) => { hit = [n - 1 - r, c]; go(); } });
  key(box, [["f1", "more, full colour at 1", "dot"], ["f4", "less", "dot"]]); out = quiet(box);
  go = () => { draw(); const [a, b] = hit; say(out, ...(w ? [`${names[a]} and ${names[b]}: the errors go together with a correlation of `, [num(C.together[a][b], 2)], "."] : [`1 Tg more from ${names[b]} moves the answer for ${names[a]} by `, [`${more(C.kernel[a][b], 2)} Tg`], "."])); };
  pick(tools, ["what becomes of 1 Tg", "errors that go together"], 0, (k) => { w = k; if (go) go(); }); go();
}

// how much a reading of the satellite counts
function trust(box, alt) {
  const x = T.map((t) => t.crowd), s = T.map((t) => t.whole);
  views(box, ["the sum", "the flasks it never saw"], 0, [(h) => curves(h, alt, { x, log: true, first: 3, ticks: x.map((v) => [v, String(v)]), xlab: "one error for so many boxes", ylab: "all sources, Tg in 2019", y: [500, 640], rows: [500, 550, 600].map((v) => [v, String(v)]), lines: () => [{ y: s.map((v) => v.found), lo: s.map((v) => range90(v.found, v.sd)[0]), hi: s.map((v) => range90(v.found, v.sd)[1]), colour: "f1", dots: true }], tell: (i) => [`If ${x[i]} boxes share one error, the sum is `, [`${count(s[i].found)} Tg`], ` (${count(range90(s[i].found, s[i].sd)[0])} to ${count(range90(s[i].found, s[i].sd)[1])}), and ${num(T[i].freedom, 0)} numbers were learned.`] }),
    (h) => curves(h, "How far flasks are off that the answer never saw, by how many boxes share one error", { x, log: true, first: 3, ticks: x.map((v) => [v, String(v)]), xlab: "one error for so many boxes", ylab: "typical miss of the flasks, ppb", y: [0, 50], rows: [0, 10, 20, 30, 40, 50].map((v) => [v, String(v)]), lines: () => [{ y: T.map((t) => t.flasks), colour: "f4", dots: true }], tell: (i) => [`${x[i]}: an answer from the satellite alone misses the flasks by `, [ppb(T[i].flasks, 1)], "."] })]);
}

// too few knobs
function lumped(box, alt) {
  const words = { one: "one for everything", halves: "north and south", kinds: "wetlands and the rest", regions: "one a region", sources: "one a source" }, ways = Object.keys(words);
  ranged(box, alt, () => [...ways.map((w) => { const t = L.ways[w].whole, [lo, hi] = range90(t.found, t.sd); return { words: words[w], w, value: t.found, lo, hi, truth: L.truth }; }), (() => { const [lo, hi] = range90(K.whole.found, K.whole.sd); return { words: "one a source, month", value: K.whole.found, lo, hi, truth: L.truth, colour: "f3" }; })()], { left: 152, x: L.axis, ticks: L.ticks.map((v) => [v, String(v)]), xlab: "all sources, Tg in the year", first: 0, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: `, [`${num(r.value, 0)} Tg`], ` (${num(r.lo, 0)} to ${num(r.hi, 0)}). The truth is ${num(r.truth, 0)}.`] });
  key(box, [["f1", "the answer with the 90 % range that it claims", "dot"], ["ink", "the truth (the tick)"]]);
}

const FIGURES = { puffs, known, real, kernel, trust, lumped };
