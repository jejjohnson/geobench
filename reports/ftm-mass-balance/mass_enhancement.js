// ---- tutorial 19.2: mass, length, rate
const D = DATA, LEN = ["square", "longest", "circle"];

// ---- the mass so far
function sofar(box, alt) {
  const x = D.distance.map((v) => v / 1000), even = D.distance.map((v) => (D.rate / 3600 / D.wind) * v);
  curves(box, alt, { x, first: 50, ticks: [1, 2, 3, 4, 5].map((v) => [v, String(v)]), xlab: "distance downwind of the leak, km", ylab: "gas so far, kg", y: [0, 1050], rows: [0, 250, 500, 750, 1000].map((v) => [v, count(v)]), lines: () => [{ y: D.middle, colour: "f4", lo: D.low, hi: D.high, width: 0.01 }, { y: even, colour: "ink", dash: true }, { y: D.mine, colour: "f1" }], keys: [["f1", "our plume"], ["ink", "leak over wind, times distance"], ["f4", "8 of 10 other plumes of the same leak", "band"]], tell: (i) => [`The first ${num(x[i], 1)} km hold `, [kg(D.mine[i])], `. At ${D.wind} m/s the gas needs ${num(D.distance[i] / D.wind / 60, 0)} minutes for that way, so the leak would be `, [kgh((D.mine[i] / D.distance[i]) * D.wind * 3600)], `. It's ${kgh(D.rate)}.`] });
}

// ---- the lengths on the picture
function length(box, alt) {
  const { rows, columns } = D.reading, v = opened(D.reading), m = bits(D.mask), tools = make("div", box, "tools"); let n = "square";
  const px = (k) => (D.station[k].long / 1000) * KM, [r, c] = D.source, over = () => { const L = px(n), [[a, b], [e, g]] = D.ends; return outline(m, rows, columns) + (n === "square" ? `<rect x="${columns - L - 3}" y="3" width="${L}" height="${L}" fill="var(--paper)" fill-opacity="0.5" stroke="var(--f4)" stroke-width="1.2"/>` + label(columns - L / 2 - 3, L / 2 + 5, "same area") : n === "longest" ? stroke(b + 0.5, a + 0.5, g + 0.5, e + 0.5, "f2", 1.4) : `<circle cx="${c + 0.5}" cy="${r + 0.5}" r="${L}" fill="none" stroke="var(--f4)" stroke-width="1.4"/>`) + leak(r, c) + ruler(rows); };
  const go = sheet(box, alt, rows, columns, (i) => v[i], 2500, over); const out = quiet(box);
  pick(tools, LEN.map((k) => WORDS[k]), 0, (k) => { n = LEN[k]; go(); const s = D.station[n]; say(out, `${kg(s.mass)}, over a length of ${about(s.long)} m, times ${D.wind} m/s: `, [kgh(s.rate)], `. The true leak is ${kgh(D.rate)}.`); });
}

// ---- many plumes
function ensemble(box, alt) { const K = [["plain", "all 400"], ["calm", "wind below 3 m/s"], ["windy", "above 3 m/s"]]; views(box, K.map((k) => k[1]), 0, K.map(([k]) => (h) => rowsOf(h, alt, D.lengths[k].map((r, i) => ({ ...r, words: WORDS[LEN[i]], colour: INK[LEN[i]] })), { ...ratioRows, tell: ratio }))); }

// ---- published plumes
function published(box, alt) { dots(box, alt, { points: () => D.published.map((p) => ({ x: p.theirs, y: p.mass, colour: "CEFHIJKL".includes(p.name) ? "f4" : "f1", name: { E: "", F: "E, F" }[p.name] ?? p.name, p })), names: true, logx: true, logy: true, x: [3, 900], y: [3, 900], xticks: [10, 30, 100, 300].map((v) => [v, String(v)]), yticks: [10, 30, 100, 300].map((v) => [v, String(v)]), xlab: "mass that Carbon Mapper published, kg", ylab: "our mass in the same outline, kg", lines: () => [[[3, 900], [3, 900], "ink", true]], keys: [["f1", "alone", "dot"], ["f4", "small, or with a neighbour", "dot"]], first: 3, tell: ({ p }) => [`Plume ${p.name}: they have ${kg(p.theirs)}, we have `, [kg(p.mass)], `. Their wind of ${num(p.wind, 1)} m/s over ${count(p.fetch)} m gives ${kgh(p.again)}, and that's the published rate.`] }); }

const FIGURES = { sofar, length, ensemble, published };
