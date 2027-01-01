// ---- what the figures of chapter 25 share: a curve of detection, and passes as dots
const seenAt = (size, half, slope) => 1 / (1 + (size / half) ** -slope);
// each pass a dot: those that saw it on top, those that didn't at the bottom, spread a little so that they don't hide each other
const passes = (f, rates, seen, r = 2.6) => rates.map((q, k) => { const side = (((k * 7919) % 97) / 97) * 0.07; return dot(f.X(lg(q)), f.Y(seen[k] ? 1.02 + side : -0.02 - side), seen[k] ? "f3" : "f1", r); }).join("");
const TALL = [-0.1, 1.1];
// bars with words: rows [{words, value, colour, note}]
function bars(box, alt, rows, o) {
  let i = o.first ?? 0; const high = 38, p = plot(box, alt, (W) => { const H = rows.length * high + 6, X = (v) => 8 + (v / o.most) * (W - 70); return [H, rows.map((r, k) => { const y = 4 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 3}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 13, r.words, "start", "ink") + `<rect x="8" y="${y + 18}" height="12" width="${Math.max(X(r.value) - 8, 1)}" fill="var(--${r.colour || "f4"})"/>` + text(X(r.value) + 6, y + 28, o.show(r.value), "start"); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, ...o.tell(rows[i], i)); }; hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 4) / high), 0, rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}
// a day, written as 20211019
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], date = (d) => `${+d.slice(6)} ${MONTH[+d.slice(4, 6) - 1]} ${d.slice(0, 4)}`;
