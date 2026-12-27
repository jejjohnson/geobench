// ---- the world map of chapter 3: 2 degrees a cell, drawn from 20° E to 20° E, so that the Pacific is in the middle
const SEA = unpack(DATA.sea.cells, Int16Array), WARM = Array.from(unpack(DATA.sea.warmer, Int16Array), (v) => v / 100), EARTH = 6.371, CELLS = Array.from(SEA, (c) => ({ row: Math.floor(c / 180), col: c % 180 })), radians = (v) => (v * Math.PI) / 180;
const POINT = CELLS.map(({ row, col }) => { const a = radians(row * 2 - 88), b = radians(col * 2); return [Math.cos(a) * Math.cos(b), Math.cos(a) * Math.sin(b), Math.sin(a)]; }), AREA = CELLS.map(({ row }) => Math.cos(radians(row * 2 - 88)));
const chordOf = (p, q) => { const x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2]; return EARTH * Math.sqrt(x * x + y * y + z * z); }, arcOf = (p, q) => 2 * EARTH * Math.asin(Math.min(1, chordOf(p, q) / (2 * EARTH)));
const BELL = { rbf: (d, l) => Math.exp(-0.5 * (d / l) ** 2), matern32: (d, l) => { const a = (Math.sqrt(3) * d) / l; return (1 + a) * Math.exp(-a); }, matern12: (d, l) => Math.exp(-d / l) };
// blue: colder than normal, orange: warmer; `top` is the end of the scale, `none` paints a cell that has no value
function worldMap(parent, alt, value, { top = 3, dots = () => [], bad = () => false } = {}) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%"; const small = document.createElement("canvas"); small.width = 180; small.height = 89; const at_ = (col) => (col + 170) % 180;
  const redraw = () => { const W = c.clientWidth; if (!W) return; const H = (W * 89) / 180, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); const s = small.getContext("2d"), im = s.createImageData(180, 89), land = mix(rgb("paper"), rgb("muted"), 0.35), zero = rgb("panel"), hot = rgb("f1"), cold = rgb("f4"), broken = rgb("ink"); for (let i = 0; i < 180 * 89; i++) { im.data.set([...land, 255], 4 * i); }
    CELLS.forEach(({ row, col }, i) => { const v = value(i); im.data.set([...(bad(i) ? broken : mix(zero, v < 0 ? cold : hot, Math.min(1, Math.abs(v) / top))), 255], 4 * ((88 - row) * 180 + at_(col))); }); s.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, W, H);
    for (const i of dots()) { const { row, col } = CELLS[i]; g.beginPath(); g.arc(((at_(col) + 0.5) / 180) * W, ((88 - row + 0.5) / 89) * H, W < 420 ? 0.9 : 1.5, 0, 7); g.fillStyle = `rgb(${rgb("ink")})`; g.fill(); } };
  new ResizeObserver(redraw).observe(c); onTheme(redraw); return { redraw };
}
const heat = (parent, top) => scale(parent, `−${top} °C`, `+${top} °C`, (t) => (t < 0.5 ? mix(rgb("panel"), rgb("f4"), 1 - 2 * t) : mix(rgb("panel"), rgb("f1"), 2 * t - 1)));
const offMap = (guess) => { let s = 0, w = 0; guess.forEach((v, i) => { s += AREA[i] * (v - WARM[i]) ** 2; w += AREA[i]; }); return Math.sqrt(s / w); };
