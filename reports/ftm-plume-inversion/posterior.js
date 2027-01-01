// ---- tutorial 20.3: every answer that fits
const D = DATA, { rows, columns } = D.reading, READ = opened(D.reading), AT = D.source, FULL = 12000;
const middle = (v) => ({ half: part(v, 0.5), likely: [part(v, 0.1), part(v, 0.9)] });
const A = D.normal;

// ---- the cloud
function cloudOf(box, alt) {
  const tools = make("div", box, "tools"), some = range(0, A.rate.length - 1, 1), view = make("div", box), draws = make("div", box); let i = 0;
  const go = sheet(view, alt, rows, columns, (k) => READ[k], FULL, () => some.filter((k) => k % 20 === 0).map((k) => wayOf(A.turn[k], [AT[0] + A.aside[k] / D.size, AT[1] + A.along[k] / D.size], "f4")).join("") + wayOf(A.turn[i], [AT[0] + A.aside[i] / D.size, AT[1] + A.along[i] / D.size], "ink") + leak(AT[0] - 0.5, AT[1] - 0.5) + ruler(rows));
  const sets = [["leak and wind", A.wind, A.rate, "wind at 10 m, m/s", "leak, kg/h"], ["leak and direction", A.turn, A.rate, "direction, degrees", "leak, kg/h"], ["direction and place", A.turn, A.aside, "direction, degrees", "leak lies so many m to the side"]], out = quiet(box);
  views(draws, sets.map((s) => s[0]), 0, sets.map(([, x, y, xlab, ylab]) => (h) => { const wide = (v) => { const a = Math.min(...v), b = Math.max(...v), p = 0.05 * (b - a); return [a - p, b + p]; }, grid = (v) => { const [a, b] = wide(v), s = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 2000, 5000, 10000].find((q) => (b - a) / q < 6) || 20000; return range(Math.ceil(a / s) * s, Math.floor(b / s) * s, s).map((v) => [v, s < 1 ? num(v, 1) : count(v)]); };
    dots(h, "Draws of the sampler: " + xlab + " against " + ylab, { points: () => some.map((k) => ({ x: x[k], y: y[k], colour: "f4" })), r: 2, opacity: 0.6, height: 260, x: wide(x), y: wide(y), xticks: grid(x), yticks: grid(y), xlab, ylab, lines: () => [], tell: (_, k) => { i = k; go(); return ["This answer: a leak of ", [kgh(A.rate[k])], ` in a wind of ${num(A.wind[k], 1)} m/s, ${turnOf(A.turn[k])}. True: ${kgh(D.rate)} at ${D.wind} m/s.`]; } }); }));
}

// ---- three ideas of an error
function noises(box, alt) {
  const R = [["each pixel off by itself, bell curve", A.rate, "f4"], ["each pixel off by itself, heavy tail", D.heavy.rate, "f1"], ["bell curve, and the whole plume may be off", D.own, "f3"]].map(([words, v, colour]) => ({ ...middle(v), words, colour }));
  rowsOf(box, alt, R, { x: [0, 20500], ticks: [0, 5000, 10000, 15000, 20000].map((v) => [v, v === 10000 ? "10,000 = true" : count(v)]), first: 0, xlab: "leak, kg/h", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [kgh(r.half)], `, ${share8(r.likely)}.`] });
}

// ---- could the model have made it
function check(box, alt) {
  const V = [["bell curve", "normal"], ["heavy tail", "heavy"]];
  views(box, V.map((v) => v[0]), 0, V.map(([words, n]) => (h) => { const c = D[n].check, all = [...c.made, ...c.seen], top = Math.max(...all) * 1.05, bins = 40, hist = (v) => { const b = new Array(bins).fill(0); for (const x of v) b[Math.min(bins - 1, Math.floor((x / top) * bins))]++; return b.map((k) => k / v.length); }, a = hist(c.made), b = hist(c.seen), high = Math.max(...a, ...b);
    const p = plot(h, alt, (W) => { const H = 230, s = [5, 10, 20, 50, 100].find((q) => top / 1000 / q < 6) || 200, f = frame(W, H, [0, top], [0, high * 1.1], { yticks: [], left: 8, xticks: range(0, Math.floor(top / 1000 / s) * s, s).map((v) => [v * 1000, String(v)]), x: "how much the leftover goes up and down along the plume", y: "how often" }), bar = (q, k, colour) => `<rect x="${f.X((k / bins) * top).toFixed(1)}" width="${((f.X(top) - f.X(0)) / bins - 1).toFixed(1)}" y="${f.Y(q).toFixed(1)}" height="${(f.Y(0) - f.Y(q)).toFixed(1)}" fill="var(--${colour})" opacity="0.75"/>`; return [H, f.s + a.map((q, k) => bar(q, k, "f4")).join("") + b.map((q, k) => bar(q, k, "f1")).join("")]; });
    key(h, [["f4", "pictures that the model makes up", "band"], ["f1", "the real one", "band"]]); say(quiet(h), `With the ${words}, the real leftover swings `, [`${num(part(c.seen, 0.5) / part(c.made, 0.5), 1)} times`], " as much as the ones that the model makes up."); }));
}

// ---- promises
function cover(box, alt) {
  const C = D.cover; views(box, ["true wind known", "wind 30 % off"], 1, [[[C.picture, "bar of the picture", "f4"], [C.picture_own, "and the plume's own error", "f3"]], [[C.wind, "picture and wind", "f4"], [C.all, "and the plume's own error", "f3"]]].map((s) => (h) => promise(h, alt, D.levels, s.map(([held, words, colour]) => ({ held, words, colour })))));
}

// ---- a roof
function roof(box, alt) {
  const R = D.roof, v = opened(R.reading), { rows: r, columns: c } = R.reading, go = sheet(box, alt, r, c, (i) => v[i], 4000, () => ""); go(); const line_ = (n, words, colour) => ({ ...R.of[n], words, colour }), host = make("div", box), top = Math.max(...Object.values(R.of).map((q) => q.likely[1])) * 1.08;
  const step = [20, 50, 100, 200, 500, 1000].find((s) => top / s < 6);
  rowsOf(host, alt, [line_("normal_clean", "bell curve, no roof", "f4"), line_("normal_odd", "bell curve, with the roof", "f4"), line_("heavy_clean", "heavy tail, no roof", "f1"), line_("heavy_odd", "heavy tail, with the roof", "f1")], { x: [0, top], ticks: range(0, Math.floor(top / step) * step, step).map((t) => [t, count(t)]), first: 1, xlab: "leak for each m/s of the wind that carries it, kg/h", tell: (q) => [q.words[0].toUpperCase() + q.words.slice(1) + ": ", [about(q.half)], ` kg/h for each m/s, 8 of 10 between ${about(q.likely[0])} and ${about(q.likely[1])}.`] });
}

// ---- published plumes
function real(box, alt) {
  views(box, D.real.map((p) => p.name), 0, D.real.map((p) => (h) => { const a = opened(p.reading), b = opened(p.model), { rows: r, columns: c } = p.reading, pair = make("div", h, "row keep"); sheet(make("div", pair), alt, r, c, (i) => a[i], 3000, () => label(c - 1, 4, "", "end"))(); sheet(make("div", pair), "The best plume for it", r, c, (i) => b[i], 3000, () => "")(); key(h, [["f1", "gas, full colour at 3,000 ppm m", "dot"]]);
    // gas in each column of cells, where the drawing has some, in the picture and in the drawing
    const sums = (m) => range(0, c - 1, 1).map((x) => { const col = range(0, r - 1, 1).map((y) => b[y * c + x]), top = Math.max(...col); return range(0, r - 1, 1).reduce((t, y) => t + (top > 0 && col[y] > 0.1 * top ? m[y * c + x] : 0), 0) / 1000; });
    const from = 3, km = (x) => ((x - AT[1] / 3) * 3 * D.size) / 1000, xs = range(from, c - 1, 1), seen = sums(a).slice(from), made = sums(b).slice(from), far = xs.map(km).findIndex((v) => v > 1), add = (v) => v.slice(far).reduce((t, x) => t + x, 0), high = Math.max(...seen, ...made);
    curves(make("div", h), `Gas across plume ${p.name} against the distance from the leak`, { x: xs.map(km), first: far, height: 200, ticks: [1, 2, 3, 4, 5].map((v) => [v, String(v)]), xlab: "km from the leak", ylab: "gas across the plume, 1,000 ppm m", y: [Math.min(0, ...seen) - 0.5, high * 1.08], rows: range(0, high, [1, 2, 5, 10].find((v) => high / v < 6) || 20).map((v) => [v, String(v)]), lines: () => [{ y: seen, colour: "f1" }, { y: made, colour: "f4" }], keys: [["f1", "picture"], ["f4", "drawing"]], tell: () => ["Beyond 1 km the picture holds ", [`${Math.round((100 * add(seen)) / add(made))} %`], " of the gas that the drawing has there."] });
    rowsOf(make("div", h), alt, [{ words: "our posterior", half: p.half, likely: p.likely, colour: "f3" }, { words: "Carbon Mapper, with its error", half: p.rate, likely: [p.rate - 1.28 * p.spread, p.rate + 1.28 * p.spread], colour: "f2" }], { x: [0, Math.max(p.likely[1], p.rate + 1.28 * p.spread) * 1.1], ticks: [0, 0.25, 0.5, 0.75, 1].map((k) => { const t = Number((k * Math.max(p.likely[1], p.rate + 1.28 * p.spread)).toPrecision(2)); return [t, count(t)]; }), first: 0, xlab: "leak, kg/h", tell: (q) => [`Plume ${p.name}, ${q.words}: `, [kgh(q.half)], `, ${share8(q.likely)}.`] }); }));
}

const FIGURES = { cloud: cloudOf, noises, check, cover, roof, real };
