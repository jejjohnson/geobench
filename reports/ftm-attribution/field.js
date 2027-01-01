// ---- what the figures of chapter 24 share: the square of 10 by 10 km with its sites, and the gas that a leak puts into it
const { side: SIDE, cells: CELLS, noise: NOISE_MG } = DATA.field ? DATA.field.square : {}, STEP_M = SIDE / CELLS;   // m, cells, m, mg/m2
const GAS = DATA.field && (() => { const g = DATA.field.gas; return { ...g, v: signed(g.values, g.scale).map((v) => v * v), logs: g.speeds.map(Math.log) }; })();
const SITES = DATA.field ? DATA.field.sites : [], rad = (d) => (d * Math.PI) / 180;
// mg/m2 in a cell from 1 kg/h so far upwind and aside [m], for a wind [m/s]
function gasAt(up, aside, wind) {
  const q = up / GAS.cell - 0.25, c = Math.abs(aside) / GAS.cell - 0.5; if (q < -1 || q > GAS.along - 1 || c > GAS.aside - 1) return 0;
  const l = clamp(between(GAS.logs, range(0, GAS.logs.length - 1, 1), Math.log(wind)), 0, GAS.logs.length - 1), l0 = Math.min(Math.floor(l), GAS.logs.length - 2), r0 = Math.floor(q), c0 = Math.max(Math.floor(c), 0), fl = l - l0, fr = q - r0, fc = Math.max(c - c0, 0);
  const one = (k, i, j) => (i < 0 || i >= GAS.along || j >= GAS.aside ? 0 : GAS.v[(k * GAS.along + i) * GAS.aside + j]), flat = (k) => (1 - fr) * ((1 - fc) * one(k, r0, c0) + fc * one(k, r0, c0 + 1)) + fr * ((1 - fc) * one(k, r0 + 1, c0) + fc * one(k, r0 + 1, c0 + 1));
  return (1 - fl) * flat(l0) + fl * flat(l0 + 1);
}
// the picture of a leak of 1 kg/h at [east, north], rows from the north down; `toward` in degrees from the east to the north
function plumeOf([e, n], toward, wind) { const c = Math.cos(rad(toward)), s = Math.sin(rad(toward)), out = new Float32Array(CELLS * CELLS); for (let i = 0; i < CELLS; i++) for (let j = 0; j < CELLS; j++) { const x = (j + 0.5) * STEP_M - e, y = (CELLS - i - 0.5) * STEP_M - n, up = x * c + y * s; if (up > -STEP_M) out[i * CELLS + j] = gasAt(up, -x * s + y * c, wind); } return out; }
// where a cell, or a place in metres, lies in the picture
const cellAt = (r, c) => [(c + 0.5) * STEP_M, (CELLS - r - 0.5) * STEP_M], put = ([e, n]) => [e / STEP_M, CELLS - n / STEP_M];
const closest = (p) => SITES.reduce((b, s, i) => (Math.hypot(s[0] - p[0], s[1] - p[1]) < Math.hypot(SITES[b][0] - p[0], SITES[b][1] - p[1]) ? i : b), 0);
const pads = (size = () => 0.34, colour = () => "ink", o = 0.75) => SITES.map((s, i) => { const [x, y] = put(s), r = size(i); return `<rect x="${(x - r).toFixed(2)}" y="${(y - r).toFixed(2)}" width="${(2 * r).toFixed(2)}" height="${(2 * r).toFixed(2)}" fill="var(--${colour(i)})" opacity="${o}"/>`; }).join("");
const around = (p, colour = "ink", r = 1.3, more = "") => { const [x, y] = put(p); return `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="${r + 0.18}" fill="none" stroke="var(--paper)" stroke-width="0.75"/><circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="${r}" fill="none" stroke="var(--${colour})" stroke-width="0.42" ${more}/>`; };
const word = ([e, n], s, dy = -2, size = 2) => { const [x, y] = put([e, n]); return `<text x="${clamp(x, 6, 44).toFixed(1)}" y="${clamp(y + dy, 2.4, 49).toFixed(1)}" text-anchor="middle" class="ink" style="font-size:${size}px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.6px">${s}</text>`; };
// an arrow for the wind in the corner at the top right, and a bar of 2 km
const breeze = (toward, colour = "f4", at = [45, 5]) => { const a = rad(toward), c = Math.cos(a), s = -Math.sin(a), [x, y] = at, X = x + 3 * c, Y = y + 3 * s, w = (t, k) => `${(X + 1.6 * Math.cos(t + k) * -1).toFixed(2)},${(Y + 1.6 * Math.sin(t + k) * -1).toFixed(2)}`, t = Math.atan2(s, c); return `<path d="M${x - 3 * c},${y - 3 * s}L${X},${Y}M${w(t, 0.5)}L${X},${Y}L${w(t, -0.5)}" fill="none" stroke="var(--paper)" stroke-width="1.3"/><path d="M${x - 3 * c},${y - 3 * s}L${X},${Y}M${w(t, 0.5)}L${X},${Y}L${w(t, -0.5)}" fill="none" stroke="var(--${colour})" stroke-width="0.6" stroke-linecap="round"/>`; };
const ruler2 = stroke(2, 48, 12, 48, "ink", 0.5) + `<text x="7" y="47.2" text-anchor="middle" class="ink" style="font-size:2px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.6px">2 km</text>`;
// the square as a picture. o: value(i) in mg/m2, full, over: () => svg, point: ([east, north], cell) => …
const square = (box, alt, o) => sheet(make("div", box), alt, CELLS, CELLS, o.value, o.full || 1500, () => o.over() + ruler2, (r, c) => o.point && o.point(cellAt(r, c), r * CELLS + c));
// bars from the left, one below the other. rows: [{words, value, colour, show}]; `o.tell(row)`, o.high, o.mark
function bars(box, alt, rows, o = {}) {
  let i = o.first ?? 0; const tall = 38, top = o.top || Math.max(...rows().map((r) => r.value)) * 1.02 || 1;
  const p = plot(box, alt, (W) => { const R = rows(), X = (v) => clamp(v / top, 0, 1) * (W - 78); return [R.length * tall + 4, R.map((r, k) => { const y = k * tall; return (k === i ? `<rect width="${W}" y="${y}" height="${tall - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(6, y + 14, r.words, "start", "ink") + `<rect x="6" y="${y + 20}" width="${Math.max(X(r.value), 1.5).toFixed(1)}" height="11" rx="2" fill="var(--${r.colour || "f4"})"/>` + text(Math.max(X(r.value), 1.5) + 12, y + 30, r.show ?? pc(r.value, 0), "start", "ink"); }).join("")]; });
  const out = o.tell ? quiet(box) : null, go = () => { p.redraw(); if (out) say(out, ...o.tell(rows()[i], i)); }; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top) / tall), 0, rows().length - 1); go(); };
  p.svg.style.touchAction = "pan-y"; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows().length - 1); go(); }); go(); return go;
}
const compass = (t) => ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"][((Math.round(t / 45) % 8) + 8) % 8];
const metres = (v) => (v < 1000 ? `${count(Math.round(v / 10) * 10)} m` : `${num(v / 1000, 1)} km`);
// the rates of all sites at once: Q = A + B Hᵀ (…)⁻¹ …, as a solve with one row a site. y and H in noises
function ratesOf(seen, toward, wind, prior = { rate: 50, spread: 1000 }) {
  const H = SITES.map((s) => plumeOf(s, toward, wind).map((v) => v / NOISE_MG)), n = H.length, on = H.map((h) => { const k = []; h.forEach((v, i) => { if (v > 1e-7) k.push(i); }); return k; });
  const A = H.map((h, a) => H.map((g, b) => { if (b > a) return 0; let t = a === b ? 1 / prior.spread ** 2 : 0; const k = on[a].length < on[b].length ? on[a] : on[b]; for (const i of k) t += h[i] * g[i]; return t; }));
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) A[a][b] = A[b][a];
  const y = H.map((h, a) => on[a].reduce((t, i) => t + (h[i] * seen[i]) / NOISE_MG, 0) + prior.rate / prior.spread ** 2);
  const L = cholesky(A); return backward(L, forward(L, y));
}
