// ---- what the figures of chapter 14 share: a scene of pixels, rows from the top down, and the colours for gas
const D = DATA, gasWords = (v) => `${count(v)} ppm·m`, blend = (a, b, w) => a.map((v, i) => v + (b[i] - v) * clamp(w, 0, 1));
const themed = (act) => new MutationObserver(act).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
const inks = () => ({ none: rgb("panel"), more: rgb("f1"), less: rgb("f4"), dark: rgb("ink"), out: rgb("rule") });
const gasInk = (c, v, most) => blend(c.none, v > 0 ? c.more : c.less, Math.abs(v) / most);
// `colour(i, inks)` is a pixel's red, green and blue; `point(i)` is told the pixel under the pointer
function scene(parent, alt, columns, rows, colour, point) {
  const hold = make("div", parent), canvas = make("canvas", hold), ring = make("div", hold); hold.style.cssText = "position:relative;line-height:0"; ring.style.cssText = "position:absolute;width:14px;height:14px;margin:-8px 0 0 -8px;border:2px solid var(--ink);outline:1px solid var(--paper);border-radius:50%;pointer-events:none;display:none";
  canvas.width = columns; canvas.height = rows; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.style.cssText = `image-rendering:pixelated;cursor:crosshair;width:100%;height:auto;aspect-ratio:${columns} / ${rows};touch-action:pan-y`;
  const go = () => { const g = canvas.getContext("2d"), im = g.createImageData(columns, rows), c = inks(); for (let i = 0; i < columns * rows; i++) { const q = colour(i, c); im.data[4 * i] = q[0]; im.data[4 * i + 1] = q[1]; im.data[4 * i + 2] = q[2]; im.data[4 * i + 3] = 255; } g.putImageData(im, 0, 0); };
  const mark = (i) => { ring.style.display = i < 0 ? "none" : "block"; ring.style.left = `${(((i % columns) + 0.5) / columns) * 100}%`; ring.style.top = `${((Math.floor(i / columns) + 0.5) / rows) * 100}%`; };
  const on = (e) => { const b = canvas.getBoundingClientRect(), c = clamp(Math.floor(((e.clientX - b.left) / b.width) * columns), 0, columns - 1), r = clamp(Math.floor(((e.clientY - b.top) / b.height) * rows), 0, rows - 1); point(r * columns + c); };
  canvas.addEventListener("pointermove", on); canvas.addEventListener("pointerdown", on);
  themed(go);
  return { go, mark };
}
const photo = (s) => { const v = unpack(s, Uint8Array); return (i) => [v[3 * i], v[3 * i + 1], v[3 * i + 2]]; };
const zero = (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)"/>`;
// bars that lie down, one a row: [words, value, colour, what to write]
function lying(box, alt, rows, most, words = "") {
  return plot(box, alt, (W) => { const R = rows(), H = 34 * R.length + (words ? 18 : 2); return [H, (words ? text(0, 11, words, "start") : "") + R.map(([w, v, c, s], i) => { const y = (words ? 18 : 2) + 34 * i, x = clamp(v / most(), 0, 1) * (W - 90); return text(0, y + 10, w, "start", "ink") + `<rect x="0" y="${y + 15}" width="${Math.max(x, 1).toFixed(1)}" height="11" fill="var(--${c})"/>` + text(x + 6, y + 25, s, "start", "ink"); }).join("")]; });
}
