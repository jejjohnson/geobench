// ---- what the figures of chapter 30 share: squares of a box as a picture, leaks as circles, and typical errors
const km = (v) => `${num(v, v < 10 ? 1 : 0)} km`, off = (v) => pc(v, 0), fold = (v) => `${num(v, 1)} times`;
// squares come from the south up, a picture from the north down
const fromSouth = (rows, columns) => (k) => (rows - 1 - Math.floor(k / columns)) * columns + (k % columns);
const ring = (x, y, r, colour, more = "") => `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="${r.toFixed(2)}" fill="none" stroke="var(--${colour})" ${more}/>`;
// a picture of `o.values` (south first), full colour at `o.full`, with leaks [[x, y] in km, kg/h] on it. `o.grid`: lines between wide squares
function squares(box, alt, o) {
  let i = null; const at = fromSouth(o.rows, o.columns), w = o.columns, h = o.rows, lines = o.grid ? range(1, w / o.grid - 1, 1).map((k) => stroke(k * o.grid, 0, k * o.grid, h, "ink", w / 300)).join("") + range(1, h / o.grid - 1, 1).map((k) => stroke(0, k * o.grid, w, k * o.grid, "ink", w / 300)).join("") : "";
  const rings = (o.leaks || []).map(([p, q, c]) => ring((p[0] / o.size[0]) * w, h - (p[1] / o.size[1]) * h, (w / 160) * (0.5 + Math.sqrt(q) / 14), c || "ink", `stroke-width="${w / 260}" opacity="0.8"`)).join("");
  const go = sheet(box, alt, h, w, (k) => clamp((o.values[at(k)] ?? 0) / o.full, -1, 1), 1, () => lines + rings + (i == null ? "" : `<rect x="${i % w}" y="${Math.floor(i / w)}" width="1" height="1" fill="none" stroke="var(--ink)" stroke-width="${w / 120}"/>`), (r, c) => { i = r * w + c; go(); say(out, ...o.tell(o.values[at(i)])); });
  if (o.keys) key(box, o.keys); const out = quiet(box); go(); say(out, ...o.start); return go;
}
// bars of several ways, one pressed at a time
function told(box, alt, o) {
  let i = o.first || 0; const rows = o.rows, p = bars(box, alt, { x: o.x, ticks: o.ticks, xlab: o.xlab, rows: () => rows.map((r) => [r.words, r.value, r.colour, r.said]) }), out = quiet(box);
  const go = () => { p.redraw(); say(out, ...o.tell(rows[i])); };
  hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 6) / 42), 0, rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}
const reach = (r, f) => `${f(r[0])} to ${f(r[2])}`;
