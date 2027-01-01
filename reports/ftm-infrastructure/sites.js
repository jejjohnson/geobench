// ---- what the figures of chapter 22 share: a satellite picture with outlines, boxes and points on it
// `look()` gives {shot: {src, rows, columns}, rings: [{at: [[x, y], …], colour, wide, dash, fill}], boxes: [{at: [top, left, bottom, right], …}], dots: [{at: [row, column], …}], scale}; `act(row, column)` is told where the pointer is
const ringed = (q, k) => `<path d="M${q.at.map(([x, y]) => `${(x * k).toFixed(1)},${(y * k).toFixed(1)}`).join("L")}Z" fill="${q.fill ? `var(--${q.colour})` : "none"}" fill-opacity="${q.fill || 0}" stroke="var(--${q.colour})" stroke-width="${q.wide || 2}" ${q.dash ? 'stroke-dasharray="5 3"' : ""}/>`;
const framed = (q, k) => { const [t, l, b, r] = q.at; return ringed({ ...q, at: [[l, t], [r, t], [r, b], [l, b]] }, k); };
function photo(parent, alt, look, act) {
  const p = plot(parent, alt, (W) => {
    const o = look(), k = W / o.shot.columns, H = o.shot.rows * k, metres = o.metres || 10, long = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000].find((m) => (m / metres) * k > 48) || 50000, wide = (long / metres) * k;
    const bar = `<g><rect x="8" y="${H - 30}" width="${wide + 12}" height="23" rx="3" fill="#000" opacity="0.55"/><path d="M14,${H - 13}h${wide}" stroke="#fff" stroke-width="3"/><text x="${14 + wide / 2}" y="${H - 18}" text-anchor="middle" style="fill:#fff">${long >= 1000 ? long / 1000 + " km" : long + " m"}</text></g>`;
    return [H, `<image href="${o.shot.src}" width="${W}" height="${H}" preserveAspectRatio="none" style="image-rendering:pixelated"/>` + (o.rings || []).map((q) => ringed(q, k)).join("") + (o.boxes || []).map((q) => framed(q, k)).join("") + (o.dots || []).map((q) => `<circle cx="${(q.at[1] * k).toFixed(1)}" cy="${(q.at[0] * k).toFixed(1)}" r="${q.size || 4}" fill="var(--${q.colour})" stroke="#fff" stroke-width="1"/>`).join("") + (o.more ? o.more(k, W, H) : "") + bar];
  });
  p.svg.style.display = "block"; p.svg.style.overflow = "hidden";
  if (act) { const go = (x, y) => { const o = look(), k = p.svg.clientWidth / o.shot.columns; act(clamp(y / k, 0, o.shot.rows), clamp(x / k, 0, o.shot.columns)); }; p.svg.style.cursor = "crosshair"; hover(p.svg, go, () => {}); }
  return p;
}
const common = ([t, l, b, r], [T, L, B, R]) => { const h = Math.min(b, B) - Math.max(t, T), w = Math.min(r, R) - Math.max(l, L), both = h > 0 && w > 0 ? h * w : 0; return both / ((b - t) * (r - l) + (B - T) * (R - L) - both); };
const some = (n, one, many = one + "s") => `${count(n)} ${n === 1 ? one : many}`;
const metresOf = (m) => (m >= 1000 ? `${num(m / 1000, 1).replace(/\.0$/, "")} km` : `${num(m, m < 10 ? 1 : 0)} m`);
