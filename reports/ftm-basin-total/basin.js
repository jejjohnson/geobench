// ---- what the figures of chapter 29 share: rates per hour, rows with a range on an axis, and the basin's map
const th = (v) => `${v < 10 ? num(v, 1) : count(Number(v.toPrecision(v < 100 ? 2 : 3)))} t/h`, big = (s) => s[0].toUpperCase() + s.slice(1);
const from = (r) => `${th(r[0]).replace(" t/h", "")} to ${th(r[2])}`;
const spanned = (r) => from(r).replace(" to ", " and ");
const step = (a, b, d, words = String) => range(a, b, d).map((v) => [v, words(v)]);
// a map of the basin's cells with the two regions drawn on it
const inMap = (m) => (la, lo) => [(lo - m.west) / m.step, (m.north - la) / m.step];
const frameOf = (m, r, colour, w) => { const at = inMap(m), [x0, y0] = at(r[1], r[2]), [x1, y1] = at(r[0], r[3]); return `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="none" stroke="var(--${colour})" stroke-width="${w}"/>`; };
const regions = (m) => frameOf(m, m.permian, "ink", 0.12) + frameOf(m, m.new_mexico, "ink", 0.22);
const where = (m, i) => { const r = Math.floor(i / m.columns), c = i % m.columns; return `${num(m.north - (r + 0.5) * m.step, 2)}° N, ${num(-(m.west + (c + 0.5) * m.step), 2)}° W`; };
// a button for each of several drawings of one figure
const swap = (box, words, first, act) => views(box, words, first, words.map((_, k) => (h) => act(h, k)));
