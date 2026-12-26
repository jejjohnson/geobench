// ---- the map around the pole: 4,900 km to each side, areas are true, 0° E at the top
const HALF = 4900, SIDE = 98, RIM = DATA.rim, CELL = unpack(DATA.cell, Uint8Array), WAVES = DATA.waves.map((w) => unpack(w.map, Uint8Array)), L10 = Math.log10;
const toDU = (v) => 100 + 1.5 * v, SUP = (k) => "10" + String(k).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
const ORBITS = DATA.orbs.map((o) => unpack(o, Uint8Array)), seen = (o, c) => (ORBITS[o][c >> 3] >> (7 - (c & 7))) & 1;
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), 0.08 + 0.92 * Math.abs(t));   // −1 blue, 0 pale, 1 orange
const hole = (v) => both(v < 220 ? (v - 220) / 100 : (v - 220) / 220);
function scale(parent, low, high, colour, middle) { const g = make("div", parent, "line"); g.style.cssText = "display:flex;gap:0.5rem;align-items:center;margin:0.3rem 0;flex-wrap:wrap"; make("span", g, "", low); const c = make("span", g); c.style.cssText = "flex:0 1 9rem;height:9px;border-radius:2px"; const paint = () => (c.style.background = `linear-gradient(90deg, ${range(0, 16, 1).map((k) => `rgb(${colour(k / 16)})`).join(",")})`); paint(); onTheme(paint); make("span", g, "", high); if (middle) make("span", g, "", middle); }
const holeScale = (box) => scale(box, "120 DU", "440 DU", (t) => hole(120 + 320 * t), "in between: 220 DU, the edge of the hole");
// `paint(g, P)` draws inside the circle; P turns km into pixels
function polar(parent, alt, paint, o = {}) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%;max-width:" + (o.wide || 420) + "px;margin:0 auto"; let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = c.height = W * d; c.style.height = W + "px"; g.scale(d, d); g.clearRect(0, 0, W, W);
    const pad = 15, s = (W - 2 * pad) / (2 * RIM), P = (x, y) => [W / 2 + x * s, W / 2 - y * s]; g.save(); g.beginPath(); g.arc(W / 2, W / 2, RIM * s, 0, 7); g.clip(); g.fillStyle = ink("panel"); g.fillRect(0, 0, W, W); paint(g, P, s, W);
    g.strokeStyle = ink("ink"); g.lineWidth = 1; g.globalAlpha = 0.75; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(...P(r[i], r[i + 1])); g.stroke(); } g.globalAlpha = 1; if (o.over) o.over(g, P, s, W); g.restore();
    g.strokeStyle = ink("muted"); g.beginPath(); g.arc(W / 2, W / 2, RIM * s, 0, 7); g.stroke(); g.fillStyle = ink("muted"); g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "center"; g.fillText("0°", W / 2, 11); g.fillText("180°", W / 2, W - 3); for (const [q, w] of [[-1, "90° W"], [1, "90° E"]]) { g.save(); g.translate(q < 0 ? 11 : W - 11, W / 2); g.rotate((q * Math.PI) / 2); g.fillText(w, 0, 4); g.restore(); } };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw);
  const back = (e) => { const b = c.getBoundingClientRect(), s = (b.width - 30) / (2 * RIM); return [(e.clientX - b.left - b.width / 2) / s, (b.height / 2 - e.clientY + b.top) / s]; };
  return { redraw, c, back };
}
const cells = (g, P, s, colour) => { for (let i = 0; i < SIDE * SIDE; i++) { const q = colour(i); if (!q) continue; g.fillStyle = `rgb(${q})`; const [x, y] = P(-HALF + 100 * (i % SIDE), -HALF + 100 * Math.floor(i / SIDE) + 100); g.fillRect(x, y, 100 * s + 0.6, 100 * s + 0.6); } };
const halves = (box, words) => { const two = make("div", box, "row"); return words.map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); };

// ---- what we have (real readings)
function data(box, alt) {
  let whole = true; const tools = make("div", box, "tools"), o = slider(tools, "Orbit", 1, 14, 1, 1, (v) => `${v} of 14`), m = polar(make("div", box), alt, (g, P, s) => cells(g, P, s, (i) => (CELL[i] === 255 || !(whole || seen(o.value - 1, i)) ? null : hole(toDU(CELL[i])))), { wide: 480 });
  holeScale(box); const go = choose(box, [["day", "The whole day"], ["one", "One orbit"]], "day", (k) => { whole = k === "day"; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { tools.style.display = whole ? "none" : ""; m.redraw(); if (whole) say(out, [count(DATA.N)], " readings in 24 hours, averaged here in cells of 100 km."); else say(out, `Orbit ${o.value}: `, [count(DATA.norb[o.value - 1])], " readings in one strip, 2,600 km wide. The next one starts 100 minutes later and 25° further west."); };
  o.input.oninput = () => { o.put(); draw(); }; go();
}

// ---- rings and waves: exactly low rank (computed with all readings)
function waves(box, alt) {
  const tools = make("div", box, "tools"), w = slider(tools, "Waves around the pole", 0, 4, 1, 2, (v) => (v ? `up to ${v}` : "none")), [a, b] = halves(box, ["What the patterns can say", "What they leave out"]);
  const inside = (i) => WAVES[w.value][i] !== 255, p = polar(a, alt, (g, P, s) => cells(g, P, s, (i) => (inside(i) ? hole(toDU(WAVES[w.value][i])) : null)));
  const q = polar(b, alt, (g, P, s) => cells(g, P, s, (i) => (inside(i) && CELL[i] !== 255 ? both(clamp((1.5 * (CELL[i] - WAVES[w.value][i])) / 60, -1, 1)) : null)));
  holeScale(a); scale(b, "−60 DU", "+60 DU", (t) => both(2 * t - 1)); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); q.redraw(); const r = DATA.waves[w.value]; say(out, [`${r.M} patterns`], " for ", [count(DATA.N)], " readings. They miss a reading by ", [`${num(r.rms, 0)} DU`], " on average (root mean square). Without any pattern it would be 107 DU."); };
  w.input.oninput = () => { w.put(); draw(); }; draw();
}

// ---- Nyström, computed here: the kernel seen through M places
const SIZE2 = 6400, FAR = 1600, matern = (d) => SIZE2 * (1 + (Math.sqrt(3) * d) / FAR) * Math.exp((-Math.sqrt(3) * d) / FAR);
function honeycomb(M) { let a = Math.sqrt(((2 / Math.sqrt(3)) * Math.PI * RIM * RIM) / M), Z = []; for (let tries = 0; tries < 40; tries++) { Z = []; const q = Math.ceil((2 * RIM) / a) + 2; for (let i = -q; i <= q; i++) for (let j = -q; j <= q; j++) { const x = a * (i + (Math.abs(j) % 2) / 2), y = (a * Math.sqrt(3) * j) / 2; if (Math.hypot(x, y) < RIM + 0.35 * a) Z.push([x, y]); } if (Math.abs(Z.length - M) <= Math.max(2, 0.02 * M)) break; a *= Math.sqrt(Z.length / M); } return { a, Z }; }
function factorize(Z) { const n = Z.length, L = Z.map(() => new Float64Array(n)); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = matern(Math.hypot(Z[i][0] - Z[j][0], Z[i][1] - Z[j][1])) + (i === j ? 0.0064 : 0); for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j]; } return L; }
const column = ({ Z, L }, x, y) => { const u = new Float64Array(Z.length); for (let i = 0; i < Z.length; i++) { let s = matern(Math.hypot(Z[i][0] - x, Z[i][1] - y)); for (let k = 0; k < i; k++) s -= L[i][k] * u[k]; u[i] = s / L[i][i]; } return u; };
const times = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function kernel(box, alt) {
  const sizes = [10, 20, 40, 80, 160, 300], tools = make("div", box, "tools"), m = slider(tools, "Places", 0, 5, 1, 1, (v) => `about ${sizes[v]}`), [l, r] = halves(box, ["Tap the map to choose a place", "Its covariance along the dashed line"]); let at0 = [900, 600], net, XS = range(-4800, 4800, 100), Q = [];
  const p = polar(l, alt, (g, P, s) => { g.fillStyle = ink("f3"); for (const [x, y] of net.Z) { g.beginPath(); g.arc(...P(x, y), 2.6, 0, 7); g.fill(); } }, { over: (g, P, s, W) => { g.strokeStyle = ink("ink"); g.setLineDash([5, 4]); g.beginPath(); g.moveTo(0, P(0, at0[1])[1]); g.lineTo(W, P(0, at0[1])[1]); g.stroke(); g.setLineDash([]); g.fillStyle = ink("f1"); g.beginPath(); g.arc(...P(...at0), 6, 0, 7); g.fill(); } });
  const f1 = plot(make("div", r), alt, (W) => { const f = frame(W, 270, [-4900, 4900], [0, 6600], { left: 44, yticks: [0, 2000, 4000, 6000], x: "km along the line", y: "covariance, DU²", xticks: [[-4000, "−4,000"], [0, "0"], [4000, "4,000"]] }), X = XS.map(f.X), T = XS.map((x) => matern(Math.abs(x - at0[0]))); return [270, f.s + fill(area(X, Q.map(f.Y), T.map(f.Y)), "f1", 0.3) + line(path(X, T.map(f.Y)), "ink", 2, 'stroke-dasharray="5 4"') + line(path(X, Q.map(f.Y)), "f3", 2.6)]; });
  key(r, [["ink", "the kernel we meant"], ["f3", "the kernel through the places"], ["f1", "forgotten", "band"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { const u = column(net, ...at0); Q = XS.map((x) => times(u, column(net, x, at0[1]))); p.redraw(); f1.redraw(); const lost = Math.max(0, SIZE2 - times(u, u)); say(out, [`${net.Z.length} places`], `, one every ${count(net.a)} km. At the orange place the simpler prior has forgotten `, [`${num((100 * lost) / SIZE2, lost < 64 ? 1 : 0)} %`], " of the variance: ", [`${num(Math.sqrt(lost), 0)} DU`], " that it doesn't know about."); };
  const build = () => { net = honeycomb(sizes[m.value]); net.L = factorize(net.Z); draw(); };
  p.c.style.cursor = "crosshair"; p.c.addEventListener("click", (e) => { const q = p.back(e), h = Math.hypot(...q); if (h > RIM - 100) return; at0 = q; draw(); }); m.input.oninput = () => { m.put(); build(); }; build();
}

// ---- the error bar along 55° S, with a wedge that nobody measured (computed)
function ring(box, alt) {
  const D = DATA.ring, X0 = range(-180, 180, 2), tools = make("div", box, "tools"), m = slider(tools, "Places", 0, 5, 1, 1, (v) => `${D.low[v].M}`);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [-180, 180], [0, 80], { yticks: [0, 20, 40, 60, 80], xticks: [[-180, ""], [-90, "90° W"], [0, "0°"], [90, "90° E"], [170, "180°"]], x: "along 55° S", y: "error bar (one standard deviation), DU" }), q = D.low[m.value], xs = X0.map(f.X), L = (v, c, w, more) => line(path(xs, v.map(f.Y)), c, w, more); return [270, `<rect x="${f.X(60)}" y="18" width="${f.X(120) - f.X(60)}" height="218" fill="var(--muted)" opacity="0.13"/>` + f.s + text(f.X(90), 32, "nobody looks") + L(q.dtc, "f2", 2.2) + L(q.sor, "f3", 2.8) + L(D.exact, "ink", 2, 'stroke-dasharray="5 4"')]; });
  key(box, [["ink", "the exact GP"], ["f3", "the simpler prior"], ["f2", "with the forgotten variance added back"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const q = D.low[m.value]; say(out, `In the middle of the wedge: exact `, [`±${num(D.exact[135], 0)} DU`], `, the simpler prior with ${q.M} places `, [`±${num(q.sor[135], 0)} DU`], ", with the forgotten part ", [`±${num(q.dtc[135], 0)} DU`], "."); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- interpolation weights (computed here)
function weights(box, alt) {
  let kind = 1, at0 = [0.35, 0.6]; const [l, r] = halves(box, ["Tap to move the reading", "Worst error of the kernel"]), K1 = (x) => 1.5 * x ** 3 - 2.5 * x * x + 1, K2 = (x) => -0.5 * x ** 3 + 2.5 * x * x - 4 * x + 2, W1 = (t) => (kind ? [K2(1 + t), K1(t), K1(1 - t), K2(2 - t)] : [0, 1 - t, t, 0]);
  const p = plot(make("div", l), alt, (W) => { const H = Math.min(W, 300), s = H / 4.4, X = (v) => W / 2 + (v - 0.5) * s, Y = (v) => H / 2 - (v - 0.5) * s, wx = W1(at0[0]), wy = W1(at0[1]); let o = ""; for (let k = -1; k <= 2; k++) o += `<line x1="${X(-1.6)}" x2="${X(2.6)}" y1="${Y(k)}" y2="${Y(k)}" stroke="var(--rule)"/><line y1="${Y(-1.6)}" y2="${Y(2.6)}" x1="${X(k)}" x2="${X(k)}" stroke="var(--rule)"/>`; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { const w = wx[i] * wy[j]; o += w ? `<circle cx="${X(i - 1)}" cy="${Y(j - 1)}" r="${3 + 24 * Math.sqrt(Math.abs(w))}" fill="var(--${w > 0 ? "f3" : "f1"})" opacity="0.55"/>` + (Math.abs(w) > 0.004 ? text(X(i - 1), Y(j - 1) + 4, num(w, 2), "middle", "ink") : "") : `<circle cx="${X(i - 1)}" cy="${Y(j - 1)}" r="2.5" fill="var(--muted)"/>`; } const cx = X(at0[0]), cy = Y(at0[1]); return [H, o + `<path d="M${cx - 6},${cy - 6}L${cx + 6},${cy + 6}M${cx - 6},${cy + 6}L${cx + 6},${cy - 6}" stroke="var(--ink)" stroke-width="2.6"/>`]; });
  const set = (k) => DATA.kiss.filter((q) => q.cubic === k), g2 = plot(make("div", r), alt, (W) => { const f = frame(W, 270, [L10(90), L10(900)], [0, 3.3], { left: 48, yticks: [], xticks: [[2, "100"], [L10(200), "200"], [L10(400), "400"], [L10(800), "800"]], x: "distance between grid points, km", y: "DU², out of 6,400" }); let s = f.s; for (const k of [0, 1, 2, 3]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k)}" y2="${f.Y(k)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, count(10 ** k), "end"); for (const [k, c] of [[0, "f2"], [1, "f3"]]) { const q = set(k), x = q.map((v) => f.X(L10(v.h))), y = q.map((v) => f.Y(L10(v.gap))); s += line(path(x, y), c, k === kind ? 3 : 1.6) + x.map((v, i) => dot(v, y[i], c, k === kind ? 4 : 3)).join(""); } return [270, s]; });
  key(r, [["f3", "16 grid points (cubic)"], ["f2", "4 grid points (linear)"]]);
  const go = choose(box, [["1", "16 grid points"], ["0", "4 grid points"]], "1", (k) => { kind = +k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); g2.redraw(); const q = set(kind).find((v) => v.h === 200); say(out, `The cross reads its value from ${kind ? 16 : 4} grid points, and the weights add up to `, ["1"], ". With a grid point every 200 km the kernel is off by at most ", [`${num(q.gap, 0)} DU²`], ` out of 6,400.`); };
  p.svg.style.cursor = "crosshair"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), W = p.svg.clientWidth, H = Math.min(W, 300), s = H / 4.4; at0 = [clamp((x - W / 2) / s + 0.5, 0, 1), clamp((H / 2 - y) / s + 0.5, 0, 1)]; draw(); }); go();
}

// ---- how far from the kernel we meant (computed on 5,000 readings)
function compare(box, alt) {
  const cubic = DATA.kiss.filter((q) => q.cubic).map((q) => ({ ...q, M: q.G })), rows = [["ny", DATA.ny, "f3"], ["fitc", DATA.fitc, "f2"], ["kiss", cubic, "f4"]], tools = make("div", box, "tools"), m = slider(tools, "Places", 0, 7, 1, 4, (v) => count(DATA.ny[v].M)), parts = halves(box, ["Nats lost, KL(p ‖ p̃)", "Error of the map, DU"]), ticks = [[L10(20), "20"], [2, "100"], [3, "1,000"], [4, "10,000"]];
  const draw1 = (what, lo, hi, words) => (W) => { const f = frame(W, 260, [1.2, 4.1], [lo, hi], { left: 46, yticks: [], xticks: ticks, x: "places, or grid points", y: words }); let s = f.s; for (let k = Math.ceil(lo); k <= hi; k++) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k)}" y2="${f.Y(k)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, k < 0 ? num(10 ** k, -k) : count(10 ** k), "end"); s += `<line x1="${f.X(L10(DATA.ny[m.value].M))}" x2="${f.X(L10(DATA.ny[m.value].M))}" y1="18" y2="226" stroke="var(--ink)" stroke-dasharray="3 4"/>`; for (const [, q, c] of rows) { const x = q.map((v) => f.X(L10(v.M))), y = q.map((v) => f.Y(clamp(L10(v[what]), lo, hi))); s += line(path(x, y), c, 2.4) + x.map((v, i) => dot(v, y[i], c)).join(""); } return [260, s]; };
  const a = plot(make("div", parts[0]), alt, draw1("kl", -1, 4.6, "nats, out of 19,623")), b = plot(make("div", parts[1]), alt, draw1("rms", -2, 2, "typical error, DU"));
  key(box, [["f3", "Nyström"], ["f2", "Nyström with its diagonal (FITC)"], ["f4", "KISS-GP, cubic"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { a.redraw(); b.redraw(); const q = DATA.ny[m.value]; say(out, [`${count(q.M)} places`], `, one every ${count(q.a)} km: `, [`${q.kl < 10 ? num(q.kl, 1) : count(q.kl)} nats`], " lost, and the map is off by ", [`${num(q.rms, 1)} DU`], ". The forgotten part is ", [`${num(q.lost, 0)} DU`], " and the noise is 10 DU."); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- memory and work (counted, not timed)
function cost(box, alt) {
  const Ms = [100, 200, 400, 800, 1600, 3200], G = 3025, tools = make("div", box, "tools"), m = slider(tools, "Places", 0, 5, 1, 2, (v) => count(Ms[v])), parts = halves(box, ["Memory", "Work for one map"]), xs = range(3, 7, 0.05);
  const mem = [["f1", (n) => (8 * n * n) / 1e9], ["f2", (n, M) => (8 * n * M) / 1e9], ["f3", (n, M) => (8 * (M * M * 2 + 1e5 * M)) / 1e9], ["f4", () => (8 * (2 * G * G + 256 * 1e5)) / 1e9]], work = [["f1", (n) => n ** 3 / 3], ["f3", (n, M) => n * M * (50 + 2 * M) + M ** 3 / 3], ["f4", (n) => 512 * n + (13 * G ** 3) / 3]];
  const pic = (parent, set, y0, y1, tk, words, limit) => plot(make("div", parent), alt, (W) => { const f = frame(W, 260, [3, 7], [y0, y1], { left: 48, yticks: [], xticks: [[3.1, "1,000"], [5, "100,000"], [6.75, "10 million"]], x: "readings", y: words }), M = Ms[m.value]; let s = f.s; for (const [v, w] of tk) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); s += `<line x1="${f.X(L10(DATA.N))}" x2="${f.X(L10(DATA.N))}" y1="18" y2="226" stroke="var(--muted)" stroke-dasharray="2 4"/>` + text(f.X(L10(DATA.N)) - 5, 30, "one day", "end"); if (limit) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(L10(16))}" y2="${f.Y(L10(16))}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + text(f.L + 4, f.Y(L10(16)) - 5, "16 GB", "start", "ink"); for (const [c, h] of set) { const q = xs.filter((x) => { const v = L10(h(10 ** x, M)); return v >= y0 && v <= y1; }); s += line(path(q.map(f.X), q.map((x) => f.Y(L10(h(10 ** x, M))))), c, 2.6); } return [260, s]; });
  const a = pic(parts[0], mem, -4, 6, [[-3, "1 MB"], [0, "1 GB"], [3, "1 TB"]], "\u00a0", true), b = pic(parts[1], work, 6, 21, [[9, SUP(9)], [12, SUP(12)], [15, SUP(15)], [18, SUP(18)]], "operations", false);
  key(box, [["f1", "the exact GP"], ["f2", "low rank, U stored"], ["f3", "low rank, block by block"], ["f4", "KISS-GP, 3,025 grid points, added up"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { a.redraw(); b.redraw(); const M = Ms[m.value], u = mem[1][1](DATA.N, M), k = mem[2][1](DATA.N, M); say(out, "For the whole day: ", ["192 TB"], " for the exact table, ", [`${num(u, 0)} GB`], ` for U with ${count(M)} places, and `, [`${num(k, 1)} GB`], " if we go block by block."); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}


// ---- how far an orbit shares its error (measured)
const mapOf = (b64) => unpack(b64, Int8Array), NONE = -128;
function shared(box, alt) {
  const S = DATA.shared, maps = S.maps.map((m) => mapOf(m.map)), [l, r] = halves(box, ["What the next orbit saw, minus this one", "How far the difference is shared"]); let now = 0;
  const p = polar(l, alt, (g, P, s) => cells(g, P, s, (i) => (maps[now][i] === NONE ? null : both(clamp(maps[now][i] / 30, -1, 1)))));
  scale(l, "−30 DU", "+30 DU", (t) => both(2 * t - 1));
  plot(make("div", r), alt, (W) => { const f = frame(W, 270, [0, 1450], [0, 1.05], { left: 34, yticks: [0, 0.5, 1], digits: 1, x: "distance, km", y: "correlation" }); return [270, f.s + `<line x1="${f.X(S.reach)}" x2="${f.X(S.reach)}" y1="18" y2="${f.Y(0)}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + text(f.X(S.reach) + 6, 32, `${count(S.reach)} km`, "start", "ink") + line(path(S.far.map(f.X), S.rho.map(f.Y)), "f1", 2.8) + S.far.map((v, i) => dot(f.X(v), f.Y(S.rho[i]), "f1")).join("")]; });
  const go = choose(box, S.maps.map((m, k) => [String(k), `Orbits ${m.first} and ${m.first + 1}`]), "0", (k) => { now = +k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, "100 minutes later, the same places are off by ", [`${num(S.maps[now].rms, 0)} DU`], " on average. This comes in large patches of one sign, and not as noise from pixel to pixel."); }; go();
}

// ---- the whole day (the GP on all readings)
function result(box, alt) {
  const R = DATA.day, maps = Object.fromEntries(Object.entries(R.maps).map(([k, m]) => [k, { mean: unpack(m.mean, Uint8Array), sd: unpack(m.sd, Uint8Array) }])); let kind = "shared";
  const [l, r] = halves(box, ["The best guess", "The error bar"]), bar = (t) => mix(rgb("paper"), rgb("f2"), 0.08 + 0.9 * clamp(t, 0, 1));
  const p = polar(l, alt, (g, P, s) => cells(g, P, s, (i) => (maps[kind].mean[i] === 255 ? null : hole(toDU(maps[kind].mean[i]))))), q = polar(r, alt, (g, P, s) => cells(g, P, s, (i) => (maps[kind].mean[i] === 255 ? null : bar(maps[kind].sd[i] / 10 / 20))));
  holeScale(l); scale(r, "0 DU", "20 DU", bar);
  const [x0, x1] = R.range, wide = (x1 - x0) / R.hist.shared.length, a = plot(make("div", box), alt, (W) => { const f = frame(W, 190, [x0, x1], [0, 1.1], { left: 12, yticks: [], xticks: range(19.8, 20.4, 0.2).map((v) => [v, num(v, 1)]), x: "size of the hole, million km²", y: "400 possible maps" }); let s = f.s; for (const [k, c] of [["alone", "f1"], ["shared", "f3"]]) { const h = R.hist[k], top = Math.max(...h); h.forEach((v, i) => { if (v) s += `<rect x="${f.X(x0 + i * wide).toFixed(1)}" width="${(f.X(x0 + wide) - f.X(x0)).toFixed(1)}" y="${f.Y(v / top).toFixed(1)}" height="${(f.Y(0) - f.Y(v / top)).toFixed(1)}" fill="var(--${c})" opacity="${k === kind ? 0.75 : 0.25}"/>`; }); } return [190, s + `<line x1="${f.X(R.counted)}" x2="${f.X(R.counted)}" y1="18" y2="${f.Y(0)}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + text(f.X(R.counted) - 5, 28, "counted cells", "end", "ink")]; });
  key(box, [["f3", "pixels of an orbit share their error", "band"], ["f1", "every pixel has its own error", "band"]]);
  const go = choose(box, [["shared", "They share it"], ["alone", "Every pixel its own"]], "shared", (k) => { kind = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); q.redraw(); a.redraw(); const v = R.rows[kind]; say(out, "The hole has ", [`${num(v.mean, kind === "shared" ? 1 : 2)} million km²`], ", with 95 % of the maps between ", [num(v.low, 2)], " and ", [num(v.high, 2)], `. The map itself is uncertain by ${num(v.sd, 1)} DU on average.`); }; go();
}

// ---- hidden orbits
function hidden(box, alt) {
  const H = DATA.hidden, ways = [["latitude", "muted"], ["thousandth", "f1"], ["alone", "f2"], ["shared", "f3"]], tools = make("div", box, "tools"), o = slider(tools, "Hidden orbit", 1, 14, 1, 1, (v) => `${v} of 14`), top = 40;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 280, [0.5, 14.5], [0, top], { left: 30, yticks: [0, 10, 20, 30, 40], xticks: range(1, 14, 1).map((v) => [v, String(v)]), x: "hidden orbit", y: "typical error, DU" }), wide = f.X(1) - f.X(0); let s = `<rect x="${f.X(o.value - 0.5)}" width="${wide}" y="18" height="228" fill="var(--muted)" opacity="0.15"/>` + f.s; for (const [name, c] of ways) H[name].by.forEach((v, i) => { const x = f.X(i + 1); s += v > top ? text(x, 28, W < 500 ? "▲" : "▲ " + num(v, 0)) : dot(x, f.Y(v), c, name === "shared" ? 5.5 : 4); }); return [280, s]; });
  key(box, [["muted", "mean of the latitude", "dot"], ["f1", "every thousandth reading, exact", "dot"], ["f2", "all readings, each its own error", "dot"], ["f3", "all readings, shared errors", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const v = (k) => [`${num(H[k].by[o.value - 1], 1)} DU`]; say(out, `Orbit ${o.value}, predicted from the 13 others: `, v("shared"), " off with shared errors, ", v("alone"), " if every pixel has its own, and ", v("thousandth"), " with every thousandth reading."); };
  o.input.oninput = () => { o.put(); draw(); }; draw();
}
const FIGURES = { data, waves, kernel, ring, weights, compare, shared, cost, result, hidden };
