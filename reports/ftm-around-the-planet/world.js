// ---- what the maps of chapter 32 share: a globe of 46 rows from the south and 72 columns from 182.5° W, and its coasts
const COAST = unpack(D.coast, Int16Array), ROWS = 46, COLUMNS = 72, BOXES = ROWS * COLUMNS, WALL = [-90, ...range(-88, 88, 4), 90], rowAt = (r) => (WALL[r] + WALL[r + 1]) / 2;
const SIZE = WALL.slice(1).map((v, r) => Math.sin((v * Math.PI) / 180) - Math.sin((WALL[r] * Math.PI) / 180)), lonOf = (c) => -180 + 5 * c;
const side = (v, a, b) => (Math.abs(v) < 0.05 ? "0°" : `${num(Math.abs(v), 0)}° ${v < 0 ? a : b}`), spot = (i) => `${side(rowAt(Math.floor(i / COLUMNS)), "S", "N")}, ${side(lonOf(i % COLUMNS), "W", "E")}`;
const latTicks = [[-60, "60° S"], [-30, "30° S"], [0, "0°"], [30, "30° N"], [60, "60° N"]], MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], monthTicks = MONTH.map((m, k) => [k, m[0]]);
// `shade(i)` runs from -1 (blue) over 0 (the page) to 1 (orange); `marks()` are places [{lat, lon, words, colour}]; `point(i)` hears of the box under the pointer
function world(parent, alt, shade, o = {}) {
  const canvas = make("canvas", parent), k = 4; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.width = 360 * k; canvas.height = 180 * k; Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", aspectRatio: "2 / 1", cursor: "crosshair", touchAction: "pan-y", borderRadius: "6px" });
  const X = (lon) => (lon + 180) * k, Y = (lat) => (90 - lat) * k; let hit = null;
  const go = () => { const g = canvas.getContext("2d"), orange = ink("f1"), blue = ink("f4"); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, 360 * k, 180 * k);
    const box = (i) => { const r = Math.floor(i / COLUMNS), c = i % COLUMNS, y = Y(WALL[r + 1]), h = Y(WALL[r]) - y; return c ? [[X(-182.5 + 5 * c), y, 5 * k, h]] : [[0, y, 2.5 * k, h], [357.5 * k, y, 2.5 * k, h]]; };
    for (let i = 0; i < BOXES; i++) { const v = clamp(shade(i), -1, 1); if (Math.abs(v) < 0.01) continue; g.globalAlpha = Math.abs(v); g.fillStyle = v > 0 ? orange : blue; for (const b of box(i)) g.fillRect(...b); }
    g.globalAlpha = 0.6; g.strokeStyle = ink("ink"); g.lineWidth = 2.2; g.beginPath(); let on = false; for (let i = 0; i < COAST.length; i += 2) { if (COAST[i] > 30000) { on = false; continue; } g[on ? "lineTo" : "moveTo"](X(COAST[i] / 10), Y(COAST[i + 1] / 10)); on = true; } g.stroke(); g.globalAlpha = 1;
    for (const m of o.marks ? o.marks() : []) { const x = X(m.lon), y = Y(m.lat); g.beginPath(); g.arc(x, y, (m.size || 2.6) * k, 0, 7); g.fillStyle = ink(m.colour || "ink"); g.fill(); g.strokeStyle = ink("paper"); g.lineWidth = 3; g.stroke(); if (m.words) { g.font = `600 ${10 * k}px system-ui, sans-serif`; g.textAlign = x > 290 * k ? "right" : "left"; g.lineWidth = 8; g.strokeText(m.words, x + (x > 290 * k ? -5 : 5) * k, y - 3 * k); g.fillStyle = ink("ink"); g.fillText(m.words, x + (x > 290 * k ? -5 : 5) * k, y - 3 * k); } }
    if (hit != null) { g.strokeStyle = ink("ink"); g.lineWidth = 4; for (const b of box(hit)) g.strokeRect(...b); } };
  const on = (e) => { const b = canvas.getBoundingClientRect(), lat = 90 - ((e.clientY - b.top) / b.height) * 180, lon = ((e.clientX - b.left) / b.width) * 360 - 180; let r = 0; while (r < ROWS - 1 && WALL[r + 1] < lat) r++; hit = r * COLUMNS + (Math.floor((lon + 182.5) / 5) % COLUMNS); go(); if (o.point) o.point(hit); };
  canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on); new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  return go;
}
// a stack of maps as numbers: `at(k)` is the k-th
const maps = (m) => { const v = opened(m); return { at: (k) => v.subarray(k * BOXES, (k + 1) * BOXES), count: v.length / BOXES }; };
// a colour for amounts that differ by many powers of ten: nothing at `low`, full at `high`
const steep = (v, low, high) => (v <= low ? 0 : lg(v / low) / lg(high / low));
// a button that runs a slider from its first to its last value
function player(tools, s, steps, go, pause = 420) { let t = 0; const b = button(tools, "Play", () => { if (t) return end(); if (+s.value >= steps - 1) s.value = 0; b.textContent = "Pause"; if (still()) { s.value = steps - 1; go(); return end(); } t = setInterval(() => { if (+s.value >= steps - 1) return end(); s.value = +s.value + 1; go(); }, pause); go(); }), end = () => { clearInterval(t); t = 0; b.textContent = "Play"; }; return b; }
// boxes on two axes, such as latitude and height. o: x and y are the walls, shade(r, c) as in `world`, or null where there's nothing
function section(box, alt, o) {
  let f, hit = null; const p = plot(box, alt, (W) => { const H = o.height || 280; f = frame(W, H, [o.x[0], o.x.at(-1)], [o.y[0], o.y.at(-1)], { yticks: [], left: o.left || 44, xticks: o.xticks, x: o.xlab, y: o.ylab }); let s = `<rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}" fill="var(--panel)"/>`;
    for (let r = 0; r < o.y.length - 1; r++) for (let c = 0; c < o.x.length - 1; c++) { const v = o.shade(r, c); if (v == null || Math.abs(v) < 0.01) continue; s += `<rect x="${f.X(o.x[c]).toFixed(1)}" y="${f.Y(o.y[r + 1]).toFixed(1)}" width="${(f.X(o.x[c + 1]) - f.X(o.x[c]) + 0.4).toFixed(1)}" height="${(f.Y(o.y[r]) - f.Y(o.y[r + 1]) + 0.4).toFixed(1)}" fill="var(--${v > 0 ? "f1" : "f4"})" opacity="${Math.min(Math.abs(v), 1).toFixed(2)}"/>`; }
    if (hit) s += `<rect x="${f.X(o.x[hit[1]])}" y="${f.Y(o.y[hit[0] + 1])}" width="${f.X(o.x[hit[1] + 1]) - f.X(o.x[hit[1]])}" height="${f.Y(o.y[hit[0]]) - f.Y(o.y[hit[0] + 1])}" fill="none" stroke="var(--ink)" stroke-width="1.5"/>`;
    for (const [v, w] of o.yticks) s += text(f.L - 5, f.Y(v) + 4, w, "end"); return [H, f.s + s + (o.more ? o.more(f) : "")]; });
  const find = (walls, v) => clamp(walls.findIndex((w, k) => k && v < w) - 1 < 0 ? (v >= walls.at(-1) ? walls.length - 2 : 0) : walls.findIndex((w) => v < w) - 1, 0, walls.length - 2);
  hover(p.svg, (x, y) => { hit = [find(o.y, f.up(y)), find(o.x, f.back(x))]; p.redraw(); if (o.point) o.point(...hit); }, () => {}); return p.redraw;
}
// bars side by side, a row for each name. rows: [{words, value, colour, pale}]
function bars(box, alt, rows, o) {
  const p = plot(box, alt, (W) => { const list = rows(), high = 24, L = o.left || 110, low = o.x[0], X = (v) => L + ((v - low) / (o.x[1] - low)) * (W - L - 52), H = list.length * high + 6; return [H, list.map((r, k) => { const y = 4 + k * high, a = X(Math.min(0, r.value)), b = X(Math.max(0, r.value)); return text(L - 6, y + 13, r.words, "end", "ink") + (r.pale == null ? "" : `<rect x="${X(Math.min(0, r.pale))}" y="${y}" width="${Math.max(X(Math.max(0, r.pale)) - X(Math.min(0, r.pale)), 0.5)}" height="17" rx="3" fill="var(--muted)" opacity="0.28"/>`) + `<rect x="${a}" y="${y + (r.pale == null ? 0 : 4)}" width="${Math.max(b - a, 0.7)}" height="${r.pale == null ? 17 : 9}" rx="3" fill="var(--${r.colour || "f4"})"/>` + text(Math.max(b, r.pale == null ? 0 : X(r.pale)) + 5, y + 13, o.show(r), "start"); }).join("")]; }); return p.redraw;
}
