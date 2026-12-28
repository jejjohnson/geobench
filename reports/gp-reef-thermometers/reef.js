
// ---- thermometers around the Great Barrier Reef: temperatures in °C above normal, places in km, one GP computed in the browser
const { nx: NX, ny: NY, north: NORTH, west: WEST, step: DEG, noise: NOISE, size: SIZE, length: LENGTH, reach: REACH } = DATA.sea;
const CELL = unpack(DATA.sea.cell, Uint16Array), REEF = unpack(DATA.sea.reef, Uint8Array), WARM = unpack(DATA.sea.warm, Int8Array), M = CELL.length, ALL = Array.from({ length: M }, (_, i) => i), REEFS = ALL.filter((i) => REEF[i]);
const EAST_KM = ALL.map((i) => (CELL[i] % NX) * DEG * 111.195 * REACH), NORTH_KM = ALL.map((i) => -Math.floor(CELL[i] / NX) * DEG * 111.195), WHERE = new Int32Array(NX * NY).fill(-1); CELL.forEach((c, i) => { WHERE[c] = i; });
const stops = (R) => (u) => { const x = clamp(u, 0, 1) * (R.length - 1), k = Math.min(R.length - 2, Math.floor(x)); return mix(R[k], R[k + 1], x - k); };
const heat = (v) => (dark() ? stops([[60, 150, 250], [28, 70, 120], [30, 34, 40], [150, 60, 34], [250, 120, 50], [255, 214, 120]]) : stops([[28, 92, 190], [150, 190, 232], [250, 248, 244], [244, 164, 120], [208, 62, 24], [110, 10, 20]]))((v + 1) / 3 + 0.0667 * (1 - Math.min(1, Math.abs(v))));
const unsure = (u) => (dark() ? stops([[20, 60, 74], [40, 44, 66], [96, 62, 130], [190, 130, 220]]) : stops([[222, 244, 238], [226, 224, 242], [170, 150, 214], [96, 60, 150]]))(u);
const land = () => (dark() ? [58, 56, 54] : [214, 210, 202]);
const RULES = [["reef", "The reef"], ["sea", "The whole sea"], ["doubt", "Largest doubt"]], degrees = (v, d = 2) => `${num(v, d)} °C`;

// ---- the GP: after each thermometer one more row, so that the variance left is SIZE² − Σ rows²
const kernel2 = (i, j) => SIZE * SIZE * Math.exp(-Math.hypot(EAST_KM[i] - EAST_KM[j], NORTH_KM[i] - NORTH_KM[j]) / LENGTH);
class Net {
  constructor(places = []) { this.places = []; this.rows = []; this.left = new Float64Array(M).fill(SIZE * SIZE); places.forEach((i) => this.add(i)); }
  add(i) { const row = new Float64Array(M), size = Math.sqrt(this.left[i] + NOISE * NOISE); for (let c = 0; c < M; c++) { let v = kernel2(i, c); for (const r of this.rows) v -= r[i] * r[c]; row[c] = v / size; } this.places.push(i); this.rows.push(row); for (let c = 0; c < M; c++) this.left[c] -= row[c] * row[c]; }
  without(n) { return new Net(this.places.filter((_, k) => k !== n)); }
  sd(cells) { return Math.sqrt(cells.reduce((s, i) => s + this.left[i], 0) / cells.length); }
  next(rule) {
    const worth = new Float64Array(M); if (rule === "doubt") worth.set(this.left);
    else for (const t of rule === "reef" ? REEFS : ALL) for (let c = 0; c < M; c++) { let v = kernel2(t, c); for (const r of this.rows) v -= r[t] * r[c]; worth[c] += v * v; }
    if (rule !== "doubt") for (let c = 0; c < M; c++) worth[c] /= this.left[c] + NOISE * NOISE;
    this.places.forEach((i) => (worth[i] = -1)); return worth.indexOf(Math.max(...worth));
  }
  map(readings) { const z = []; this.places.forEach((i, n) => { let v = readings[n]; for (let k = 0; k < n; k++) v -= this.rows[k][i] * z[k]; z.push(v / PIVOT(this, n)); }); return ALL.map((c) => z.reduce((s, v, n) => s + v * this.rows[n][c], 0)); }
}
const PIVOT = (net, n) => { let v = SIZE * SIZE + NOISE * NOISE; for (let k = 0; k < n; k++) v -= net.rows[k][net.places[n]] ** 2; return Math.sqrt(v); };
let nets = null; const netOf = () => (nets ??= Object.fromEntries(RULES.map(([k]) => [k, new Net(DATA.places[k].slice(0, DATA.count))])));

// a map of the sea; `value(i)` is the colour of a cell
function chart(W, value, more = () => "") {
  const w = Math.min(W, 520), h = (w * NY) / (NX * REACH), X = (i) => (((CELL[i] % NX) + 0.5) * w) / NX, Y = (i) => ((Math.floor(CELL[i] / NX) + 0.5) * h) / NY;
  return [h, picture(0, 0, w, h, NX, NY, (i, j) => { const c = WHERE[j * NX + i]; return c < 0 ? land() : value(c); }) + more(X, Y, w, h)];
}
const reefs = (X, Y, w) => REEFS.map((i) => `<circle cx="${X(i).toFixed(1)}" cy="${Y(i).toFixed(1)}" r="${(w / 260).toFixed(1)}" fill="none" stroke="var(--ink)" stroke-width="0.7"/>`).join("");
const sensors = (net, X, Y) => net.places.map((i, n) => dot(X(i), Y(i), "f1", 7) + `<text x="${X(i).toFixed(1)}" y="${(Y(i) + 3.5).toFixed(1)}" text-anchor="middle" style="fill:#fff;font-size:9.5px;font-weight:600">${n + 1}</text>`).join("");
const names = (w, h) => text(w * 0.13, h * 0.62, "Queensland", "start", "ink") + text(w * 0.72, h * 0.32, "Coral Sea", "middle", "ink");
const warmKey = (box) => legend(box, "1 °C colder than normal", "2 °C warmer", (u) => heat(3 * u - 1));

// ---- six summers (measured)
function summers(box, alt) {
  let k = 4, p = null; const pick = choose(box, DATA.months.map((m, i) => [i, m]), k, (v) => { k = v; if (p) show(); });
  p = plot(make("div", box), alt, (W) => chart(W, (i) => heat(WARM[k * M + i] / DATA.sea.steps), (X, Y, w, h) => reefs(X, Y, w) + names(w, h))); repaint(p); warmKey(box); key(box, [["ink", "a cell with reefs of the marine park", "dot"]]);
  const out = quiet(box), show = () => { p.redraw(); const v = REEFS.map((i) => WARM[k * M + i] / DATA.sea.steps), m = v.reduce((a, b) => a + b, 0) / v.length; say(out, "On the reef it was ", [degrees(m, 1)], " warmer than normal on average, and between ", [degrees(Math.min(...v), 1)], " and ", [degrees(Math.max(...v), 1)], " from cell to cell."); }; pick(); show();
}

// ---- place them yourself (live)
function spots(box, alt) {
  let rule = "reef", net = new Net(), p = null; const top = 12;
  const pick = choose(box, RULES, rule, (k) => { rule = k; }); p = plot(make("div", box), alt, (W) => chart(W, (i) => unsure((Math.sqrt(net.left[i]) - 0.05) / (SIZE - 0.05)), (X, Y, w, h) => reefs(X, Y, w) + names(w, h) + sensors(net, X, Y))); repaint(p);
  const tools = spaced(box), more = button(tools, "Next one, by this rule", () => step(1)), four = button(tools, "Four more", () => step(4)); button(tools, "Start again", () => { net = new Net(); show(); });
  legend(box, "sure (0.05 °C)", `not sure (${num(SIZE, 2)} °C)`, unsure); key(box, [["f1", "a thermometer, in the order of the choice", "dot"], ["ink", "a cell with reefs", "dot"]]); const out = quiet(box);
  const step = (n) => { for (let i = 0; i < n && net.places.length < top; i++) net.add(net.next(rule)); show(); }, show = () => { more.disabled = four.disabled = net.places.length >= top; p.redraw(); say(out, [net.places.length], ` thermometer${net.places.length === 1 ? "" : "s"}. Typical doubt on the reef `, [degrees(net.sd(REEFS))], ", in the whole sea ", [degrees(net.sd(ALL))], ". Tap the sea to add one, or a thermometer to take it away."); };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [a, b] = at(p.svg, e), w = Math.min(p.svg.clientWidth, 520), z = w / NX, i = Math.floor(a / z), j = Math.floor(b / (z / REACH)), n = net.places.findIndex((q) => Math.hypot(((CELL[q] % NX) + 0.5) * z - a, ((Math.floor(CELL[q] / NX) + 0.5) * z) / REACH - b) < 11); if (n >= 0) net = net.without(n); else if (i >= 0 && i < NX && j >= 0 && j < NY && WHERE[j * NX + i] >= 0 && net.places.length < top) net.add(WHERE[j * NX + i]); show(); });
  pick(); show();
}

// ---- what each one adds (computed)
function gains(box, alt) {
  const G = DATA.nats, more = (v) => v.map((a, i) => a - (i ? v[i - 1] : 0));
  plot(make("div", box), alt, (W) => { const n = G.greedy.length, F = frame(W, 250, [0.4, n + 0.6], [0, 1.2], { left: 32, digits: 1, yticks: [0, 0.4, 0.8, 1.2], xticks: [1, 5, 10, 15, 20, 25, 30].map((v) => [v, v]), x: "thermometer", y: "what it adds, in nats" }), b = (F.X(2) - F.X(1)) * 0.7; return [250, F.s + more(G.greedy).map((v, i) => `<rect x="${(F.X(i + 1) - b / 2).toFixed(1)}" y="${F.Y(v).toFixed(1)}" width="${b.toFixed(1)}" height="${(F.Y(0) - F.Y(v)).toFixed(1)}" fill="var(--f1)" opacity="0.75"/>`).join("")]; }).redraw();
}

// ---- every set of four (computed)
function every(box, alt) {
  let k = "nats", p = null; const E = DATA.every, go = choose(box, [["nats", "Information"], ["left", "Doubt on the reef"]], k, (v) => { k = v; if (p) show(); });
  p = plot(make("div", box), alt, (W) => { const { count: n, edge: x, best, greedy } = E[k], top = Math.max(...n) * 1.25, pad = (x.at(-1) - x[0]) * 0.04, F = frame(W, 250, [x[0] - pad, x.at(-1) + pad], [0, top], { left: 8, yticks: [], xticks: (k === "nats" ? [2, 2.5, 3, 3.5] : [0.25, 0.3, 0.35, 0.4, 0.45]).filter((v) => v > x[0] && v < x.at(-1)).map((v) => [v, k === "nats" ? num(v, 1) : num(v, 2)]), x: k === "nats" ? "information, nats" : "typical doubt on the reef, °C", y: "sets" }); const flag = (v, c, h) => `<line x1="${F.X(v)}" x2="${F.X(v)}" y1="${F.Y(top * h)}" y2="${F.Y(0)}" stroke="var(--${c})" stroke-width="2"/>`; return [250, F.s + n.map((v, i) => `<rect x="${F.X(x[i]).toFixed(1)}" y="${F.Y(v).toFixed(1)}" width="${(F.X(x[i + 1]) - F.X(x[i]) - 0.6).toFixed(1)}" height="${(F.Y(0) - F.Y(v)).toFixed(1)}" fill="var(--f4)" opacity="0.45"/>`).join("") + flag(best, "ink", 0.5) + flag(greedy, "f1", 0.8)]; });
  key(box, [["f4", `all ${count(E.sets)} sets`, "band"], ["f1", "one by one (greedy)"], ["ink", "the best set"]]); const out = quiet(box), show = () => { p.redraw(); say(out, [count(E[k].better)], ` of the ${count(E.sets)} sets are better than the greedy one.`); }; go(); show();
}

// ---- measured errors
function errors(box, alt) {
  const C = DATA.curves, looks = { doubt: ["largest doubt", "f2"], far: ["evenly spread", "muted"], sea: ["for the whole sea", "f4"], reef: ["for the reef", "f1"], random_reef: ["any place on the reef", "ink"] }; let where = "reef", p = null;
  const go = choose(box, [["reef", "Error on the reef"], ["sea", "Error in the whole sea"]], where, (v) => { where = v; if (p) p.redraw(); });
  p = plot(make("div", box), alt, (W) => { const n = C.counts, z = Math.log, F = frame(W, 300, [z(1), z(30)], [0.1, 0.47], { left: 36, digits: 1, yticks: [0.1, 0.2, 0.3, 0.4], xticks: [1, 2, 3, 5, 8, 12, 20, 30].map((v) => [z(v), v]), x: "thermometers", y: "typical error in °C, summers 2011 to 2026" }), xs = n.map((v) => F.X(z(v))), r = C.random_reef[where]; return [300, F.s + fill(area(xs, r.low.map(F.Y), r.high.map(F.Y)), "ink", 0.1) + Object.entries(looks).map(([k, [, c]]) => line(path(xs, (k === "random_reef" ? r.middle : C[k][where]).map(F.Y)), c, 2.2, k === "random_reef" ? 'stroke-dasharray="5 4"' : "")).join("")]; });
  key(box, Object.values(looks).map(([w, c]) => [c, w])); go(); p.redraw();
}

// ---- eight readings make a map (live, from measured temperatures)
function maps(box, alt) {
  let k = 4, rule = "reef", ready = false; const months = choose(box, DATA.months.map((m, i) => [i, m]), k, (v) => { k = v; if (ready) show(); }), rules = choose(box, RULES, rule, (v) => { rule = v; if (ready) show(); }), warm = (i) => WARM[k * M + i] / DATA.sea.steps, net = () => netOf()[rule];
  let guess = []; const row = halves(box, ["Measured by the satellite", `From ${DATA.count} thermometers`]), plots = row.map((c, n) => plot(c, alt, (W) => chart(W, (i) => heat(n ? guess[i] : warm(i)), (X, Y, w) => reefs(X, Y, w) + (n ? sensors(net(), X, Y) : "")))); plots.forEach(repaint); warmKey(box); const out = quiet(box);
  const show = () => { guess = net().map(net().places.map((i, n) => warm(i) + DATA.shaky[k][n])); plots.forEach((p) => p.redraw()); const off = (cells) => Math.sqrt(cells.reduce((s, i) => s + (guess[i] - warm(i)) ** 2, 0) / cells.length); say(out, "Typical error on the reef ", [degrees(off(REEFS))], ", in the whole sea ", [degrees(off(ALL))], "."); };
  months(); rules(); ready = true; show();
}

const FIGURES = { summers, spots, gains, every, errors, maps };
