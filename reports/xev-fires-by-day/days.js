// ---- what the figures of the fires by day share: values of the boxes of the weather on the map, days as words, scores in rows
const BOX = unpack(DATA.country.box, Uint8Array), MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const floats = (s) => unpack(s, Float32Array);
const inWords = (iso) => { const [y, m, d] = iso.split("-"); return `${+d} ${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][m - 1]} ${y}`; };
const boxAt = (x, y) => { const c = cellAt(x, y); return c < 0 ? -1 : BOX[c]; };
// an axis of days, as [day, month] marks, for a record that starts on 1 January
const newYear = (y, first) => Math.round((Date.UTC(y, 0, 1) - Date.UTC(first, 0, 1)) / 864e5);  // days from the start of the record to 1 January
const yearMarks = (first, many) => range(0, many - 1, 1).map((i) => { const d = Math.round(i * 365.25); return [d, first + i]; });
// rows of [name, [mean, low, high], colour]: a dot with its 90 % range
function gains(box, alt, rowsOf, [a, b], ticks, words, left = 128) {
  return plot(box, alt, (W) => { const R = rowsOf(), H = 60 + R.length * 28, f = frame(W, H, [a, b], [R.length - 0.4, -0.6], { yticks: [], left, xticks: ticks.map((v) => [v, num(v, ticks.some((t) => t % 0.5) ? 2 : 1)]), x: words, y: " " }), X = (v) => f.X(clamp(v, a, b)); return [H, f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)" stroke-width="1.5"/>` + R.map(([k, v, c], i) => text(left - 6, f.Y(i) + 4, k, "end", "ink") + line(`M${X(v[1]).toFixed(1)} ${f.Y(i)}H${X(v[2]).toFixed(1)}`, c, 3, 'opacity="0.5"') + dot(X(v[0]), f.Y(i), c, 4.5)).join("")]; });
}
