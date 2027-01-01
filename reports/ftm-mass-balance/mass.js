// ---- what the figures of chapter 19 share: a picture of gas with lines drawn over it, and points with a pointer
const KM = 1000 / 39.2;   // pixels in a kilometre
const kgh = (v) => `${about(v)} kg/h`, kg = (v) => `${v < 10 ? num(v, 1) : about(v)} kg`, times = (v) => num(v, 2);
const bits = (s) => Uint8Array.from(s, (c) => +c);
// the outline of a mask, in pixels
const outline = (m, rows, columns, colour = "ink", w = 0.7) => { let d = ""; const on = (r, c) => r >= 0 && c >= 0 && r < rows && c < columns && m[r * columns + c]; for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) if (on(r, c)) { if (!on(r - 1, c)) d += `M${c},${r}h1`; if (!on(r + 1, c)) d += `M${c},${r + 1}h1`; if (!on(r, c - 1)) d += `M${c},${r}v1`; if (!on(r, c + 1)) d += `M${c + 1},${r}v1`; } return `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="square"/>`; };
const stroke = (x1, y1, x2, y2, colour = "ink", w = 1, more = "") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--${colour})" stroke-width="${w}" ${more}/>`;
const label = (x, y, s, anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="ink" style="font-size:5px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:1px">${s}</text>`;
const leak = (r, c) => `<circle cx="${c + 0.5}" cy="${r + 0.5}" r="2.4" fill="none" stroke="var(--ink)" stroke-width="0.9"/>`;
const ruler = (rows) => stroke(4, rows - 4, 4 + KM, rows - 4, "ink", 1.2) + label(4 + KM / 2, rows - 6, "1 km");
// a picture of readings, orange for gas and blue for less than none; `over()` is drawn on top, in pixels
function sheet(box, alt, rows, columns, value, full, over, point) {
  const host = make("div", box), go = scene(host, alt, rows, columns, value, () => full, () => [], point || (() => {})), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); host.lastChild.append(svg);
  svg.setAttribute("viewBox", `0 0 ${columns} ${rows}`); svg.setAttribute("aria-hidden", "true"); Object.assign(svg.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none", overflow: "hidden" });
  return () => { go(); svg.innerHTML = over(); };
}
// points over two axes. o: points [{x, y, colour}], logx, logy, x: [low, high], y, xticks [[v, words]], yticks, xlab, ylab, lines: () => [[xs, ys, colour, dash]], tell: (p) => [...], first
function dots(box, alt, o) {
  const a = o.logx ? lg : (v) => v, b = o.logy ? lg : (v) => v, id = "d" + Math.random().toString(36).slice(2, 8); let i = o.first || 0, f;
  const p = plot(box, alt, (W) => { const H = o.height || 290; f = frame(W, H, o.x.map(a), o.y.map(b), { yticks: [], left: 46, xticks: o.xticks.map(([v, w]) => [a(v), w]), x: o.xlab, y: o.ylab }); const P = o.points();
    return [H, f.s + rules(f, W, o.yticks.map(([v, w]) => [b(v), w])) + boxed(id, f, W, H, P.map((q) => `<circle cx="${f.X(a(q.x)).toFixed(1)}" cy="${f.Y(b(q.y)).toFixed(1)}" r="${o.r || 4}" fill="var(--${q.colour})" opacity="${o.opacity || 1}"/>`).join("") + o.lines().map(([xs, ys, c, dash]) => line(path(xs.map((v) => f.X(a(v))), ys.map((v) => f.Y(b(v)))), c, 2.3, dash ? 'stroke-dasharray="5 4"' : "")).join("") + dot(f.X(a(P[i].x)), f.Y(b(P[i].y)), "ink", 5) + (o.names ? P.map((q) => text(f.X(a(q.x)) + 8, f.Y(b(q.y)) + 4, q.name, "start", "ink")).join("") : ""))]; });
  if (o.keys) key(box, o.keys); const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(o.points()[i], i)); };
  hover(p.svg, (x, y) => { const P = o.points(); let best = Infinity; P.forEach((q, k) => { const d = Math.hypot(f.X(a(q.x)) - x, f.Y(b(q.y)) - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, o.points().length - 1); go(); }); go(); return go;
}
// rows of a rate over the true one: 1 is right
const ratioRows = { x: [0, 4.2], ticks: [0, 1, 2, 3, 4].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "estimated leak over the true one" };
const ratio = (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": half of the answers are above ", [`${times(r.half)} times`], ` the true leak, and 8 of 10 lie between ${times(r.likely[0])} and ${times(r.likely[1])}.`];
const WORDS = { square: "square root of the area", longest: "longest way across", circle: "circle around the leak", lines: "lines across" }, INK = { square: "f4", longest: "f2", circle: "f1", lines: "f3" };
