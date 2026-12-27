// ---- one RBF and the maps in front of it. A point is [years since 2000, depth in m]
const M = DATA.maps, X = DATA.fit.map((r) => [r[0], r[1]]), Y = DATA.fit.map((r) => r[2]), NEW = DATA.hidden, LATE = DATA.later, YEARLONG = 365.2422;
const MIDDLE = Y.reduce((a, b) => a + b, 0) / Y.length, rootMean = (v) => Math.sqrt(v.reduce((t, e) => t + e * e, 0) / v.length), twice = (z) => Math.log2(z / 10), TURN = 2 * Math.PI;
const MAPS = {
  one: (t, z, s) => [(t * YEARLONG) / s.ell, z / s.ell],
  columns: (t, z, s) => [t / s.a, z / s.b],
  log: (t, z, s) => [t / s.a, twice(z) / s.b],
  circle: (t, z, s) => [Math.cos(TURN * t) / s.a, Math.sin(TURN * t) / s.a, twice(z) / s.b],
  tilt: (t, z, s) => { const p = TURN * (t - s.late * twice(z)); return [Math.cos(p) / s.a, Math.sin(p) / s.a, twice(z) / s.b]; },
};
const NAMES = { one: ["ell"], columns: ["a", "b"], log: ["a", "b"], circle: ["a", "b"], tilt: ["a", "b", "late"] };
const best = (id) => Object.fromEntries(NAMES[id].map((n, i) => [n, M[id].settings[i]]));
const alike = (u, v) => { let d = 0; for (let i = 0; i < u.length; i++) d += (u[i] - v[i]) ** 2; return Math.exp(-0.5 * d); };
const warm = (v) => mix(rgb("panel"), rgb("f1"), clamp((v - 12.8) / 11, 0, 1) ** 0.6), signed = (v) => mix(rgb("panel"), rgb(v < 0 ? "f4" : "f1"), Math.abs(v)), near = (v) => mix(rgb("panel"), rgb("f4"), v);

// a picture of time against depth: the depth doubles with every step, from 8 to 512 m
const FROM = -2, TO = 2, DEEP = [10, 20, 50, 100, 200, 400], NT = 96, NZ = 36, SHALLOW = 3, BOTTOM = 9;
const CELLS = range(0, NZ - 1, 1).flatMap((j) => range(0, NT - 1, 1).map((i) => [FROM + ((i + 0.5) / NT) * (TO - FROM), 2 ** (SHALLOW + ((j + 0.5) / NZ) * (BOTTOM - SHALLOW))]));
function section(parent, alt, colour, over = () => {}, tap) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%"; let width = 0;
  const L = 34, H = 210, B = 18, x = (t) => L + ((t - FROM) / (TO - FROM)) * (width - L - 2), y = (z) => 2 + ((Math.log2(z) - SHALLOW) / (BOTTOM - SHALLOW)) * (H - B - 2);
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d);
    const small = document.createElement("canvas"); small.width = NT; small.height = NZ; const q = small.getContext("2d"), im = q.createImageData(NT, NZ), paint = colour(); CELLS.forEach((p, i) => im.data.set([...paint(p, i), 255], 4 * i)); q.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, L, 2, W - L - 2, H - B - 2);
    over(g, x, y); g.strokeStyle = ink("rule"); g.strokeRect(L, 2, W - L - 2, H - B - 2); g.fillStyle = ink("muted"); g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "right"; for (const z of DEEP) g.fillText(z === 10 ? "10 m" : z, L - 4, y(z) + 4); g.textAlign = "center"; for (const t of [-2, -1, 0, 1]) g.fillText(2000 + t, x(t + 0.5), H - 4); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw);
  if (tap) { c.style.cursor = "crosshair"; c.style.touchAction = "pan-y"; c.addEventListener("pointerdown", (e) => { const [px, py] = at(c, e); tap(clamp(FROM + ((px - L) / (width - L - 2)) * (TO - FROM), FROM, TO), 2 ** clamp(SHALLOW + ((py - 2) / (H - B - 2)) * (BOTTOM - SHALLOW), SHALLOW + 0.1, BOTTOM - 0.1)); }); }
  return { redraw };
}
const ring = (g, x, y, r, inner, edge) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = inner; g.fill(); g.strokeStyle = edge; g.lineWidth = 1.2; g.stroke(); };

/* the four pictures for an RBF of mapped inputs: `kernels` { id: word }, `sliders` as in `recipe` of kern-ligurian-sea */
function recipe2(box, alt, kernels, sliders, chosen = [0.6, 20]) {
  const ids = Object.keys(kernels), tools = make("div", box, "tools"), levers = {}; let id = ids.at(-1), set = best(id), seed = 1, here = chosen, U, model, sample, view;
  const to = (p) => MAPS[id](p[0], p[1], set), [a, b] = halves(box, ["How alike is each place and day to one of them?", `Its matrix: ${X.length} readings`]);
  const curve = section(a, `${alt} The kernel around one point`, () => { const u = to(here); return (_, i) => near(alike(u, view[i])); }, (g, x, y) => ring(g, x(here[0]), y(here[1]), 5, ink("f1"), ink("paper")), (t, z) => { here = [t, z]; curve.redraw(); });
  make("div", a, "say", "Tap to choose another point.");
  const n = X.length, order = range(0, n - 1, 1).sort((i, j) => X[i][1] - X[j][1] || X[i][0] - X[j][0]), sheet = make("canvas", b); sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", `${alt} The kernel matrix`); sheet.style.cssText = "display:block;width:100%;max-width:210px"; sheet.width = sheet.height = n;
  const matrix = () => { const g = sheet.getContext("2d"), im = g.createImageData(n, n), low = rgb("panel"), high = rgb("f4"); order.forEach((p, i) => order.forEach((q, j) => im.data.set([...mix(low, high, alike(U[p], U[q])), 255], 4 * (i * n + j)))); g.putImageData(im, 0, 0); };
  make("div", b, "say", "Six blocks: 10, 20, 50, 100, 200 and 400 m. In each block the cruises follow each other.");
  const below = make("div", box); below.style.marginTop = "0.8rem"; const [c, d] = halves(below, ["A function drawn from it", "One ridge fit, and what it sees"]);
  const drawn = section(c, `${alt} A function drawn from the kernel`, () => { const top = Math.max(...sample.map(Math.abs)); return (_, i) => signed(sample[i] / top); });
  const fitted = section(d, `${alt} The ridge fit to the cruises`, () => (_, i) => warm(model(view[i])), (g, x, y) => X.forEach((p, i) => ring(g, x(p[0]), y(p[1]), 2.6, `rgb(${warm(Y[i])})`, ink("ink"))));
  scale(d, "13 °C", "24 °C", (t) => warm(12.8 + 11.2 * t)); const out = quiet(box);
  // a draw: the RBF is the mean of many waves with random frequencies
  const draw = () => { const e = normals(seed * 131), D = view[0].length, R = 300, W = range(1, R, 1).map(() => [range(1, D, 1).map(() => e()), e(), e()]); sample = view.map((u) => { let s = 0; for (const [w, p, q] of W) { let f = 0; for (let i = 0; i < D; i++) f += w[i] * u[i]; s += p * Math.cos(f) + q * Math.sin(f); } return s / Math.sqrt(R); }); };
  const go = () => { U = X.map(to); view = CELLS.map(to); const ratio = (M[id].noise / M[id].size) ** 2, L = cholesky(plusRidge(table(U, U, alike), ratio)), alpha = solveWith(L, Y.map((v) => v - MIDDLE)); model = (u) => { let s = MIDDLE; for (let i = 0; i < n; i++) s += alpha[i] * alike(u, U[i]); return s; };
    draw(); curve.redraw(); matrix(); drawn.redraw(); fitted.redraw(); const off = (rows) => rootMean(rows.map((r) => model(to(r)) - r[2])); say(out, `${kernels[id]}. Error at the four hidden depths `, [`${num(off(NEW), 2)} °C`], ", for the later cruises ", [`${num(off(LATE), 2)} °C`], "."); };
  const show = () => { for (const [k, l] of Object.entries(levers)) { const on = NAMES[id].includes(k); l.input.closest("label").style.display = on ? "" : "none"; if (on) l.value = sliders[k][6](set[k]); } };
  const pick = (q) => { id = q; set = best(id); show(); go(); }, first = ids.length > 1 ? choose(tools, ids.map((q) => [q, kernels[q]]), id, pick) : () => pick(id);
  for (const [k, [words, low, high, step, say_, there, back]] of Object.entries(sliders)) { levers[k] = slider(tools, words, low, high, step, back(set[k] ?? there(low)), (v) => say_(there(v))); levers[k].input.oninput = () => { set[k] = there(levers[k].value); levers[k].put(); go(); }; }
  button(tools, "Draw again", () => { seed++; draw(); drawn.redraw(); }); first(); onTheme(matrix);
}
const TEN = [(v) => 10 ** v, Math.log10], PLAIN = [(v) => v, (v) => v], days = (y) => `${count(y * YEARLONG)} days`;
const TIME = ["Length in time", -1.5, 0.5, 0.01, days, ...TEN], METRES = ["Length in depth", 0, 2.7, 0.01, (v) => `${v < 10 ? num(v, 1) : count(v)} m`, ...TEN], STEPS = ["Length in depth", -0.7, 0.7, 0.01, (v) => `${num(v, 1)} doublings`, ...TEN], ROUND = ["Length on the circle", -0.7, 0.7, 0.01, (v) => num(v, 1), ...TEN];
const columns = (box, alt) => recipe2(box, alt, { one: "One length for both", columns: "A length for each column" }, { ell: ["Length", 0.5, 3, 0.01, (v) => `${count(v)} days or metres`, ...TEN], a: TIME, b: METRES });
const depth = (box, alt) => recipe2(box, alt, { columns: "Depth in metres", log: "Depth in doublings" }, { a: TIME, b: ["Length in depth", 0, 2.7, 0.01, (v) => num(v, 1), ...TEN] });
const circle = (box, alt) => recipe2(box, alt, { log: "Time on a line", circle: "Time on a circle" }, { a: ["Length in time", -1.5, 0.7, 0.01, (v) => num(v, 2), ...TEN], b: STEPS });
const tilt = (box, alt) => recipe2(box, alt, { circle: "Straight", tilt: "Tilted" }, { late: ["Later by", -0.1, 0.2, 0.004, (v) => `${count(v * YEARLONG)} days for each doubling`, ...PLAIN], a: ROUND, b: STEPS }, [0.62, 14]);

// the mean year at six depths
function sink(box, alt) {
  const D = DATA.months, Z = Object.keys(D), NAMES_ = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], shade = (i) => `rgb(${mix(rgb("f1"), rgb("f4"), i / (Z.length - 1))})`;
  const [a, b] = halves(box, ["The mean year", "The same, each from its coldest to its warmest month"]), ticks = NAMES_.map((w, i) => [i, w]), curves = (f, v) => v.map((row, i) => { const m = row.indexOf(Math.max(...row)); return `<path d="${path(row.map((_, k) => f.X(k)), row.map(f.Y))}" fill="none" stroke="${shade(i)}" stroke-width="2"/><circle cx="${f.X(m).toFixed(1)}" cy="${f.Y(row[m]).toFixed(1)}" r="4" fill="${shade(i)}"/>`; }).join("");
  const one = plot(a, alt, (W) => { const f = frame(W, 250, [0, 11], [12, 23], { yticks: [14, 18, 22], xticks: ticks, x: " ", y: "°C" }); return [250, f.s + curves(f, Z.map((z) => D[z]))]; });
  const two = plot(b, "The warmest month is August at 10 metres and December at 100 metres", (W) => { const f = frame(W, 250, [0, 11], [0, 1.08], { yticks: [], xticks: ticks, x: " ", y: " " }); return [250, f.s + curves(f, Z.map((z) => { const lo = Math.min(...D[z]), hi = Math.max(...D[z]); return D[z].map((v) => (v - lo) / (hi - lo)); }))]; });
  const legend = make("div", box, "say"), put = () => { legend.innerHTML = Z.map((z, i) => `<span style="white-space:nowrap;margin-right:1em"><span style="display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:.35em;background:${shade(i)}"></span>${z} m</span>`).join("") + "The dot is the warmest month."; }; put(); onTheme(() => { put(); one.redraw(); two.redraw(); });
}

// ---- two maps of the same kernel around one island: distance in degrees, and through the Earth
function globe(box, alt) {
  const PLACES = { Suva: [178.4, -18.1], Honolulu: [-157.9, 21.3], Longyearbyen: [15.6, 78.2] }, KM = 6371, RAD = Math.PI / 180, tools = make("div", box, "tools"); let name = "Suva";
  const unit = ([o, p]) => [Math.cos(p * RAD) * Math.cos(o * RAD), Math.cos(p * RAD) * Math.sin(o * RAD), Math.sin(p * RAD)], ell = slider(tools, "Length", 500, 5000, 250, 2000, (v) => `${count(v)} km`);
  const flat = (p, q) => alike([(p[0] * 111.2) / ell.value, (p[1] * 111.2) / ell.value], [(q[0] * 111.2) / ell.value, (q[1] * 111.2) / ell.value]), solid = (p, q) => alike(unit(p).map((v) => (v * KM) / ell.value), unit(q).map((v) => (v * KM) / ell.value));
  const sheet = (parent, words, k) => { const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", words); c.style.cssText = "display:block;width:100%"; let width = 0;
    const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const H = W / 2 + 16, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); const small = document.createElement("canvas"); small.width = 180; small.height = 90; const q = small.getContext("2d"), im = q.createImageData(180, 90); for (let j = 0; j < 90; j++) for (let i = 0; i < 180; i++) im.data.set([...near(k(PLACES[name], [2 * i - 179, 89 - 2 * j])), 255], 4 * (j * 180 + i)); q.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, W, W / 2);
      g.strokeStyle = ink("muted"); g.lineWidth = 0.7; g.globalAlpha = 0.5; const x = (o) => ((o + 180) / 360) * W, y = (p) => ((90 - p) / 180) * (W / 2); for (const o of [-120, -60, 0, 60, 120]) { g.beginPath(); g.moveTo(x(o), 0); g.lineTo(x(o), W / 2); g.stroke(); } for (const p of [-60, -30, 0, 30, 60]) { g.beginPath(); g.moveTo(0, y(p)); g.lineTo(W, y(p)); g.stroke(); } g.globalAlpha = 1; g.strokeRect(0.5, 0.5, W - 1, W / 2 - 1);
      const [o, p] = PLACES[name]; ring(g, x(o), y(p), 4.5, ink("f1"), ink("paper")); g.fillStyle = ink("muted"); g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "center"; for (const v of [-120, 0, 120]) g.fillText(v ? `${Math.abs(v)}° ${v < 0 ? "W" : "E"}` : "0°", x(v), H - 3); };
    new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw }; };
  const [a, b] = halves(box, ["Longitude and latitude as they are", "Longitude and latitude as a point in 3-D"]), one = sheet(a, `${alt} Degrees`, flat), two = sheet(b, `${alt} Points in 3-D`, solid), out = quiet(box);
  const TOLD = { Suva: ["Apia in Samoa", [-171.8, -13.8]], Honolulu: ["Tokyo", [139.7, 35.7]], Longyearbyen: ["Utqiaġvik in Alaska", [-156.8, 71.3]] };
  const go = () => { one.redraw(); two.redraw(); const [w, q] = TOLD[name], u = unit(PLACES[name]), v = unit(q), km = KM * Math.acos(clamp(dotted(u, v), -1, 1)); say(out, `From ${name} to ${w} it is ${count(+km.toPrecision(2))} km. Similarity with degrees `, [num(flat(PLACES[name], q), 2)], ", with points in 3-D ", [num(solid(PLACES[name], q), 2)], "."); };
  ell.input.oninput = () => { ell.put(); go(); }; choose(tools, Object.keys(PLACES).map((k) => [k, k]), name, (k) => { name = k; go(); })();
}

const FIGURES = { columns, depth, circle, sink, tilt, globe };
