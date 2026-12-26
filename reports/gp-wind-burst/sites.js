// ---- the box in degrees: 160° E to 150° W, 12.5° S to 12.5° N. More orange is more wind
const WIDTH = 50, HEIGHT = 25, heat = (t) => mix(rgb("panel"), rgb("f1"), t), paint = (q) => `rgb(${q})`, wind = (v) => heat(v / 14), quiet = (box, lines = 2) => { const out = make("div", box, "say"); out.style.minHeight = lines * 1.4 + "em"; return out; };
const where = (lon) => { const l = ((lon + 180) % 360) - 180; return `${num(Math.abs(l), Math.abs(l) % 1 ? 1 : 0)}° ${l < 0 ? "W" : "E"}`; }, north = (lat) => (Math.abs(lat) < 0.05 ? "the equator" : `${num(Math.abs(lat), Math.abs(lat) % 1 ? 1 : 0)}° ${lat < 0 ? "S" : "N"}`);
// `draw(X, Y, s)` in degrees from 185° E and from the equator
function chart(parent, alt, draw) {
  return plot(parent, alt, (W) => { const L = 30, s = (W - L - 4) / WIDTH, H = HEIGHT * s, X = (x) => L + (x + 25) * s, Y = (y) => 4 + H / 2 - y * s; let o = `<rect x="${L}" y="4" width="${WIDTH * s}" height="${H}" fill="var(--panel)"/>` + draw(X, Y, s);
    for (const [x, w] of [[-20, "165° E"], [-5, "180°"], [10, "165° W"], [20, "155° W"]]) if (W > 380 || x !== 20) o += text(X(x), H + 19, w); for (const y of [-10, 0, 10]) o += text(L - 4, Y(y) + 4, y ? `${Math.abs(y)}° ${y < 0 ? "S" : "N"}` : "0°", "end"); return [H + 24, o]; });
}
function arrow(x, y, u, v, k, colour = "var(--ink)", w = 1.3) {   // from its middle, k pixels for 1 m/s
  const a = (u * k) / 2, b = (-v * k) / 2, n = Math.hypot(a, b); if (n < 0.6) return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="0.9" fill="${colour}"/>`;
  const h = Math.min(4.5, n * 0.9), c = a / n, d = b / n, p = (q, r) => `${(x + a - h * (c * q - d * r)).toFixed(1)},${(y + b - h * (d * q + c * r)).toFixed(1)}`;
  return `<path d="M${(x - a).toFixed(1)},${(y - b).toFixed(1)}L${(x + a).toFixed(1)},${(y + b).toFixed(1)}M${p(1, 0.6)}L${(x + a).toFixed(1)},${(y + b).toFixed(1)}L${p(1, -0.6)}" fill="none" stroke="${colour}" stroke-width="${w}"/>`;
}

// ---- the readings of one day (real)
function data(box, alt) {
  const S = DATA.data.speeds, day = unpack(S.day, Uint8Array), lat = unpack(S.lat, Int16Array), lon = unpack(S.lon, Int16Array), v = unpack(S.v, Uint8Array), A = DATA.data.ascat, a = { day: unpack(A.day, Uint8Array), i: unpack(A.i, Uint8Array), j: unpack(A.j, Uint8Array), u: unpack(A.u, Int16Array), v: unpack(A.v, Int16Array) };
  let show = "speeds"; const tools = make("div", box, "tools"), d = slider(tools, "Day", 0, 9, 1, 6, (k) => `${5 + k} October 2026`);
  const p = chart(make("div", box), alt, (X, Y, s) => { let o = ""; if (show === "speeds") { const r = Math.max(1.6, 0.42 * s); for (let n = 0; n < v.length; n++) if (day[n] === d.value) o += `<circle cx="${X(lon[n] / 100).toFixed(1)}" cy="${Y(lat[n] / 100).toFixed(1)}" r="${r.toFixed(1)}" fill="${paint(wind(v[n] / 10))}"/>`; } else for (let n = 0; n < a.u.length; n++) if (a.day[n] === d.value) { const x = X(a.i[n] * 2.5 - 23.75), y = Y(a.j[n] * 2.5 - 11.25), q = 2.5 * s, u = a.u[n] / 10, w = a.v[n] / 10; o += `<rect x="${(x - q / 2).toFixed(1)}" y="${(y - q / 2).toFixed(1)}" width="${q.toFixed(1)}" height="${q.toFixed(1)}" fill="${paint(wind(Math.hypot(u, w)))}"/>` + arrow(x, y, u, w, 0.21 * s, "var(--ink)", 1); } for (const [t, la, lo, u, w] of DATA.data.buoys) if (t === d.value) o += `<circle cx="${X(lo)}" cy="${Y(la)}" r="3.2" fill="var(--f4)"/>` + arrow(X(lo) + (u * 0.3 * s) / 2, Y(la) - (w * 0.3 * s) / 2, u, w, 0.3 * s, "var(--f4)", 2.4); return o; });
  scale(box, "0", "14 m/s", heat); key(box, [["f4", "a buoy, and where its wind blows to", "dot"]]);
  const go = choose(box, [["speeds", "What we use"], ["ascat", "The check: ASCAT"]], "speeds", (k) => { show = k; draw(); }), out = quiet(box);
  function draw() { p.redraw(); let n = 0, m = 0; for (let i = 0; i < v.length; i++) if (day[i] === d.value) { n++; m += v[i] > 80; } const b = DATA.data.buoys.filter((r) => r[0] === d.value); say(out, show === "speeds" ? "The altimeters know how strong the wind is, but not where it blows to. " : "ASCAT sees both parts of the wind. No fit on this page uses it. ", [`${count(b.length)} buoys`], " reported on this day, and ", [`${count((100 * m) / n)} %`], " of the track had more than 8 m/s."); }
  d.input.oninput = () => { d.put(); draw(); }; onTheme(() => p.redraw()); go();
}

// ---- Gaussian integrals on a grid, computed here
const GRID = 0.25, SPAN = 15, AX = range(-SPAN, SPAN, GRID), NOISE = 0.48;
const ellipse = (f, m, c, k, colour, more = "") => { const [a, b, d] = c, t = (a + d) / 2, r = Math.hypot((a - d) / 2, b), l1 = Math.sqrt(Math.max(1e-6, t + r)), l2 = Math.sqrt(Math.max(1e-6, t - r)), w = 0.5 * Math.atan2(2 * b, a - d), xs = [], ys = []; for (let i = 0; i <= 60; i++) { const q = (i / 60) * 2 * Math.PI, x = k * l1 * Math.cos(q), y = k * l2 * Math.sin(q); xs.push(f.X(m[0] + x * Math.cos(w) - y * Math.sin(w))); ys.push(f.Y(m[1] + x * Math.sin(w) + y * Math.cos(w))); } return line(path(xs, ys), colour, 2.4, more); };
const plane = (W, x, y) => { const f = frame(W, W + 12, [-SPAN, SPAN], [-SPAN, SPAN], { left: 34, yticks: [-10, 0, 10], xticks: [-10, 0, 10].map((v) => [v, num(v, 0)]), x, y }); return f; };
function hidden9(g, m, S, C) {   // moments of g under a Gaussian, on a fine grid
  let Z = 0, h = 0, hh = 0; const c = [0, 0], D = S[0] * S[2] - S[1] ** 2; for (const u of AX) for (const v of AX) { const a = u - m[0], b = v - m[1], w = Math.exp((-0.5 * (S[2] * a * a - 2 * S[1] * a * b + S[0] * b * b)) / D), y = g(u, v); Z += w; h += w * y; hh += w * y * y; c[0] += w * a * y; c[1] += w * b * y; } return { mean: h / Z, var: hh / Z - (h / Z) ** 2, cross: [c[0] / Z, c[1] / Z] };
}
function solve(m, s2, A, b, r, y) {   // one linear reading of a round Gaussian
  const Q = s2 * (A[0] ** 2 + A[1] ** 2) + r, k = [(s2 * A[0]) / Q, (s2 * A[1]) / Q], e = y - A[0] * m[0] - A[1] * m[1] - b; return { m: [m[0] + k[0] * e, m[1] + k[1] * e], S: [s2 - k[0] * s2 * A[0], -k[0] * s2 * A[1], s2 - k[1] * s2 * A[1]] };
}
function ring(box, alt) {
  const tools = make("div", box, "tools"), y = slider(tools, "The altimeter says", 1, 13, 0.5, 9, (v) => `${num(v, 1)} m/s`), a = slider(tools, "Before it: east wind", 0, 10, 0.5, 3, (v) => `${num(v, 1)} m/s`), s = slider(tools, "give or take", 1, 4, 0.25, 2.5, (v) => `${num(v, 2)} m/s`); let now, way = "round";
  const p = plot(make("div", box), alt, (W) => { const w = Math.min(W, 420), f = plane(w, "wind to the east, m/s", "wind to the north, m/s"), q = f.X(GRID) - f.X(0) + 0.4; let o = ""; const top = Math.max(...now.P); now.P.forEach((v, i) => { if (v > 0.012 * top) { const t = v / top; o += `<rect x="${f.X(AX[Math.floor(i / AX.length)] - GRID / 2).toFixed(1)}" y="${f.Y(AX[i % AX.length] + GRID / 2).toFixed(1)}" width="${q.toFixed(1)}" height="${q.toFixed(1)}" fill="var(--f1)" opacity="${(0.12 + 0.88 * t).toFixed(2)}"/>`; } }); o += f.s + ellipse(f, [a.value, 0], [s.value ** 2, 0, s.value ** 2], 2, "f4", 'stroke-dasharray="5 4"'); const g = now[way]; o += ellipse(f, g.m, g.S, 2, "ink") + dot(f.X(g.m[0]), f.Y(g.m[1]), "ink", 4); return [w + 12, `<g transform="translate(${(W - w) / 2},0)">${o}</g>`]; });
  key(box, [["f1", "the exact answer", "band"], ["f4", "before the reading, two error bars"], ["ink", "the Gaussian after the reading, two error bars"]]);
  const go = choose(box, [["round", "Straight line by moments"], ["slope", "Straight line by the slope"], ["exact", "Same mean and variance as the exact answer"]], "round", (k) => { way = k; draw(); }), out = quiet(box, 4);
  function draw() {
    const m = [a.value, 0], s2 = s.value ** 2, Y = y.value, P = [], M = [0, 0], V = [0, 0]; let Z = 0; for (const u of AX) for (const v of AX) { const r = Math.hypot(u, v), w = Math.exp(-0.5 * (((u - m[0]) ** 2 + v * v) / s2 + ((Y - r) / NOISE) ** 2)); P.push(w); Z += w; M[0] += w * u; V[0] += w * u * u; V[1] += w * v * v; }
    M[0] /= Z; V[0] = V[0] / Z - M[0] ** 2; V[1] /= Z; const h = hidden9(Math.hypot, m, [s2, 0, s2]), A = [h.cross[0] / s2, 0], extra = h.var - A[0] ** 2 * s2;
    now = { P, exact: { m: [M[0], 0], S: [V[0], 0, V[1]] }, round: solve(m, s2, A, h.mean - A[0] * m[0], NOISE ** 2 + extra, Y), slope: solve(m, s2, [m[0] ? 1 : 0, 0], 0, NOISE ** 2, Y) }; p.redraw();
    const l = [1 / V[0] - 1 / s2, 1 / V[1] - 1 / s2];
    if (way === "round") say(out, "The made-up reading is ", [`${num(A[0], 2)} × east wind + ${num(h.mean - A[0] * m[0], 1)}`], ", with an error bar of ", [`${num(Math.sqrt(NOISE ** 2 + extra), 1)} m/s`], `, where the instrument has ${num(NOISE, 1)}. `, A[0] < 0.35 ? "We hardly know the direction, so the speed says little about either part." : "About the north wind it says nothing.");
    else if (way === "slope") say(out, m[0] ? "The slope at the mean is one, towards the east. So the speed is taken as an east wind, with the small error bar of the instrument. " : "At zero wind the speed has no slope, so nothing happens. ", m[0] && A[0] < 0.6 ? "Look how much of the ring is outside." : "");
    else say(out, "To give this Gaussian, a made-up reading needs the precision ", [num(l[0], 2)], " for the east wind and ", [num(l[1], 2)], " for the north wind. ", Math.min(...l) < -0.004 ? "A negative one means: after the reading we are less sure than before." : "Both are positive here.");
  }
  for (const c of [y, a, s]) c.input.oninput = () => { c.put(); draw(); }; go();
}

// ---- Gauss–Hermite points: Newton on the polynomials, computed here
function points(n) {
  const He = (x) => { let a = 1, b = x; for (let k = 1; k < n; k++) [a, b] = [b, x * b - k * a]; return n === 1 ? [x, 1] : [b, a]; }, out = []; let f = 1; for (let k = 2; k <= n; k++) f *= k;
  let last = null; for (let x = -2 * Math.sqrt(n) - 1; x < 2 * Math.sqrt(n) + 1; x += 0.01) { const v = He(x)[0]; if (last !== null && last * v <= 0 && v !== last) { let q = x - 0.005; for (let t = 0; t < 30; t++) { const [b, a] = He(q); q -= b / (n * a); } if (!out.length || q - out[out.length - 1][0] > 1e-6) out.push([q, f / (n * He(q)[1]) ** 2]); } last = v; } return out;
}
const BENT = { square: [(f) => f * f, "f²", [-1, 26]], exp: [Math.exp, "exp(f)", [-3, 60]], length: [Math.abs, "|f|", [-0.3, 6]], step: [(f) => (f > 2 ? 1 : 0), "1 if f > 2", [-0.1, 1.4]] };
function hermite(box, alt) {
  const L = DATA.line, xs = range(-4, 6, 0.02), tools = make("div", box, "tools"), p = slider(tools, "Points", 1, 20, 1, 3, (v) => `${v}`); let what = "square", set;
  const q = plot(make("div", box), alt, (W) => { const [g, words, [lo, hi]] = BENT[what], f = frame(W, 290, [-4, 6], [lo, hi], { left: 40, yticks: { square: [0, 10, 20], exp: [0, 20, 40, 60], length: [0, 2, 4, 6], step: [0, 1] }[what], xticks: [-4, -2, 0, 2, 4, 6].map((v) => [v, num(v, 0)]), x: "f", y: words }), base = f.Y(lo), up = xs.filter((x) => g(x) <= hi), bell = xs.map((x) => base - 90 * Math.exp(-0.5 * ((x - L.mean) / L.sd) ** 2)); let o = fill(area(xs.map(f.X), xs.map(() => base), bell), "f4", 0.16) + f.s + line(path(up.map(f.X), up.map((x) => f.Y(g(x)))), "f1", 2.4); for (const [z, w] of set) { const x = L.mean + L.sd * z; if (x > -4 && x < 6) o += `<line x1="${f.X(x)}" x2="${f.X(x)}" y1="${base}" y2="${f.Y(clamp(g(x), lo, hi))}" stroke="var(--ink)" stroke-dasharray="2 3"/>` + dot(f.X(x), f.Y(clamp(g(x), lo, hi)), "ink", 2 + 7 * Math.sqrt(w)); } return [290, o]; });
  key(box, [["f1", "the function"], ["f4", "the Gaussian: 1 ± 1.5", "band"], ["ink", "where we look, larger with more weight", "dot"]]);
  const go = choose(box, [["square", "Square"], ["exp", "Exponential"], ["length", "Length"], ["step", "Step"]], "square", (k) => { what = k; draw(); }), out = quiet(box);
  function draw() { set = points(p.value); q.redraw(); const s = set.reduce((t, [z, w]) => t + w * BENT[what][0](L.mean + L.sd * z), 0), e = L.exact[what], off = Math.abs(s - e), r = (v) => (Math.abs(v) < 0.00005 ? "0" : num(v, Math.abs(v) < 0.01 ? 4 : 3)); say(out, "The rule says ", [r(s)], " and the true mean is ", [r(e)], ", so it is off by ", [off < 1e-7 ? "nothing" : r(off)], ". ", what === "square" ? (p.value > 1 ? "Two points are exact up to the third power." : "") : what === "exp" ? "Every point helps a lot, because the curve is smooth." : "The corner lies between the points, and more points don't help much."); }
  p.input.oninput = () => { p.put(); draw(); }; go();
}

// ---- points and errors against the dimension (computed)
function growth(box, alt) {
  const LOOK = { cubature: ["f4", "cubature, 2D points"], unscented: ["f3", "unscented, 2D + 1"], fifth: ["f1", "fifth order, 2D² + 1"], hermite_3: ["f2", "Gauss–Hermite, 3 on each axis"], random: ["muted", "as many random draws as fifth order"] }, DS = [2, 4, 8, 16, 32], [l, r] = halves(box, ["How often we call the instrument", "Error of the mean speed"]), X = (f, D) => f.X(Math.log2(D)), ticks = DS.map((d) => [Math.log2(d), `${d}`]);
  const grid = (f, W, t) => t.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
  const many = { cubature: (D) => 2 * D, unscented: (D) => 2 * D + 1, fifth: (D) => 2 * D * D + 1, hermite_3: (D) => 3 ** D };
  plot(l, alt, (W) => { const f = frame(W, 290, [0.8, 5.2], [0, 16], { left: 58, yticks: [], xticks: ticks, x: "hidden numbers behind one reading", y: "points" }); let o = f.s + grid(f, W, [[0, "1"], [3, "1,000"], [6, "1 million"], [9, "10⁹"], [12, "10¹²"], [15, "10¹⁵"]]); for (const k in many) o += line(path(DS.map((d) => X(f, d)), DS.map((d) => f.Y(Math.log10(many[k](d))))), LOOK[k][0], 2.4) + DS.map((d) => dot(X(f, d), f.Y(Math.log10(many[k](d))), LOOK[k][0], 3.4)).join(""); return [290, o]; });
  plot(r, alt, (W) => { const f = frame(W, 290, [0.8, 5.2], [0, 0.8], { left: 34, yticks: [0, 0.2, 0.4, 0.6, 0.8], digits: 1, xticks: ticks, x: "hidden numbers behind one reading", y: "m/s" }); let o = f.s; for (const k in LOOK) { const rows = DATA.rules.filter((q) => q.rule === k); o += line(path(rows.map((q) => X(f, q.D)), rows.map((q) => f.Y(q.mean))), LOOK[k][0], 2.4, k === "random" ? 'stroke-dasharray="4 4"' : "") + rows.map((q) => dot(X(f, q.D), f.Y(q.mean), LOOK[k][0], 3.4)).join(""); } return [290, o]; });
  key(box, Object.values(LOOK));
}

// ---- the slope at one place, and the line that fits on average: computed here
function straight(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "We believe: east wind", -8, 8, 0.5, 2, (v) => `${num(v, 1)} m/s`), s = slider(tools, "give or take", 0.5, 4, 0.25, 2.5, (v) => `${num(v, 2)} m/s`), c = slider(tools, "North wind", 0, 5, 0.5, 1, (v) => `${num(v, 1)} m/s`), xs = range(-12, 12, 0.1); let now;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 310, [-12, 12], [-4, 13], { left: 34, yticks: [0, 5, 10], xticks: [-10, -5, 0, 5, 10].map((v) => [v, num(v, 0)]), x: "east wind, m/s", y: "speed, m/s" }), X = xs.map(f.X), base = f.Y(-4), lin = (A, b, e) => xs.map((x) => f.Y(clamp(A * x + b + e, -4, 13))), straight = (A, b, ...more) => { const on = xs.filter((x) => Math.abs(A * x + b - 4.5) <= 8.5); return line(path(on.map(f.X), on.map((x) => f.Y(A * x + b))), ...more); }; return [310, fill(area(X, xs.map(() => base), xs.map((x) => base - 70 * Math.exp(-0.5 * ((x - a.value) / s.value) ** 2))), "f4", 0.16) + f.s + fill(area(X, lin(now.A, now.b, -2 * now.e), lin(now.A, now.b, 2 * now.e)), "f1", 0.18) + straight(now.A, now.b, "f1", 2.6) + straight(now.T, now.t, "f3", 2.4, 'stroke-dasharray="6 4"') + line(path(X, xs.map((x) => f.Y(Math.min(13, Math.hypot(x, c.value))))), "ink", 2.4) + dot(f.X(a.value), f.Y(Math.hypot(a.value, c.value)), "f3", 4)]; });
  key(box, [["ink", "the instrument"], ["f4", "what we believe", "band"], ["f3", "the slope at the mean"], ["f1", "the line that fits on average, with the extra variance (two error bars)"]]); const out = quiet(box, 3);
  function draw() { let Z = 0, h = 0, hh = 0, x = 0; for (const z of range(-6, 6, 0.02)) { const w = Math.exp(-0.5 * z * z), y = Math.hypot(a.value + s.value * z, c.value); Z += w; h += w * y; hh += w * y * y; x += w * z * y; } h /= Z; hh = hh / Z - h * h; x /= Z; const A = x / s.value, e = Math.sqrt(Math.max(0, hh - x * x)), y0 = Math.hypot(a.value, c.value), T = y0 ? a.value / y0 : 0; now = { A, b: h - A * a.value, e, T, t: y0 - T * a.value }; p.redraw(); say(out, "Slope at the mean: ", [num(T, 2)], ". Slope that fits on average: ", [num(A, 2)], ". Mean speed: ", [`${num(h, 1)} m/s`], ` where the slope method says ${num(y0, 1)}. What the line can't follow has an error bar of `, [`${num(e, 1)} m/s`], ", and we add it to the noise of the reading."); }
  for (const q of [a, s, c]) q.input.oninput = () => { q.put(); draw(); }; draw();
}

// ---- draws from the exact posterior and three Gaussians (computed)
function judge(box, alt) {
  const J = DATA.judge, tools = make("div", box, "tools"), k = slider(tools, "Place", 1, J.length, 1, 3, (i) => `${i} of ${J.length}`), LOOK = { round_1: ["f2", "One round of moments"], round_10: ["f1", "Ten rounds"], slope_10: ["f3", "The slope, ten rounds"] }; let way = "round_1";
  const p = plot(make("div", box), alt, (W) => { const w = Math.min(W, 420), f = plane(w, "wind to the east, m/s", "wind to the north, m/s"), q = J[k.value - 1], g = q.ways[way], b = q.ways.buoys, inside = (v) => Math.abs(v) <= SPAN; let o = f.s; for (const [u, v] of q.draws) if (inside(u) && inside(v)) o += `<circle cx="${f.X(u).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="2.6" fill="var(--muted)" opacity="0.6"/>`; o += ellipse(f, b.slice(0, 2), b.slice(2), 2, "f4", 'stroke-dasharray="5 4"') + ellipse(f, g.slice(0, 2), g.slice(2), 2, LOOK[way][0]) + dot(f.X(g[0]), f.Y(g[1]), LOOK[way][0], 4.4); return [w + 12, `<g transform="translate(${(W - w) / 2},0)">${o}</g>`]; }), legend = make("div", box);
  const go = choose(box, Object.entries(LOOK).map(([n, v]) => [n, v[1]]), "round_1", (n) => { way = n; draw(); }), out = quiet(box, 4);
  function draw() { p.redraw(); legend.replaceChildren(); key(legend, [["muted", "draws from the exact answer", "dot"], ["f4", "only the buoys, two error bars"], [LOOK[way][0], LOOK[way][1].toLowerCase() + ", two error bars"]]); const q = J[k.value - 1], e = q.ways.exact, g = q.ways[way]; say(out, `${north(q.lat)}, ${where(q.lon)}. The speed was `, [`${num(q.speed, 1)} m/s`], `, and the mean wind of the buoys is ${num(q.known, 1)} times its error bar. North wind: exact `, [`${num(e[1], 1)} ± ${num(e[3], 1)}`], ", this Gaussian ", [`${num(g[1], 1)} ± ${num(Math.sqrt(g[4]), 1)}`], "."); }
  k.input.oninput = () => { k.put(); draw(); }; go();
}

// ---- against ASCAT, by how well the buoys know the direction (computed)
function known(box, alt) {
  const K = DATA.known, LOOK = { round_1: ["f2", "one round"], round_2: ["f4", "two rounds"], round_10: ["f1", "ten rounds"], slope_10: ["f3", "the slope, ten rounds"] }, words = ["below 1", "1 to 2", "2 to 3", "above 3"], [l, r] = halves(box, ["Better or worse than the buoys alone", "Error of the wind"]);
  const at = (i) => i + 0.5, tick = words.map((w, i) => [at(i), w]);
  plot(l, alt, (W) => { const f = frame(W, 300, [0, 4], [-3.4, 0.6], { left: 34, yticks: [-3, -2, -1, 0], xticks: tick, x: "mean wind of the buoys, in error bars", y: "nats per cell, higher is better" }); let o = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)"/>`; for (const n in LOOK) { const v = K.map((b) => b.ways[n].gain); o += line(path(v.map((_, i) => f.X(at(i))), v.map(f.Y)), LOOK[n][0], 2.4) + v.map((g, i) => dot(f.X(at(i)), f.Y(g), LOOK[n][0], 4)).join(""); } return [300, o]; });
  plot(r, alt, (W) => { const f = frame(W, 300, [0, 4], [0, 4], { left: 30, yticks: [0, 1, 2, 3, 4], xticks: tick, x: "mean wind of the buoys, in error bars", y: "m/s" }); let o = f.s; for (const [part, dash] of [["east", ""], ["north", 'stroke-dasharray="5 4"']]) for (const [n, c] of [["buoys", "muted"], ["round_1", "f2"]]) { const v = K.map((b) => b.ways[n][part]); o += line(path(v.map((_, i) => f.X(at(i))), v.map(f.Y)), c, 2.4, dash) + v.map((g, i) => dot(f.X(at(i)), f.Y(g), c, 3.6)).join(""); } return [300, o + text(f.X(at(2)), f.Y(3.3), "dashed: north wind", "start")]; });
  key(box, [...Object.values(LOOK), ["muted", "only the buoys"]]);
}

// ---- the wind over ten days (computed)
function maps(box, alt) {
  const M = DATA.maps, nx = M.lon.length, ny = M.lat.length, T = {}; for (const n of ["buoys", "round_1"]) T[n] = { u: unpack(M[n].u, Int16Array), v: unpack(M[n].v, Int16Array), sd: unpack(M[n].sd, Uint8Array) }; let show = "wind"; const least = (sd) => heat((sd - 1) / 2.5);
  const tools = make("div", box, "tools"), t = slider(tools, "Time", 0, M.hours.length - 1, 1, 12, (i) => `${5 + Math.floor(M.hours[i] / 24)} October, ${M.hours[i] % 24 === 6 ? "6" : "18"}:00 UTC`), parts = halves(box, ["Only the buoys", "Buoys and speeds"]);
  const one = (parent, n) => chart(parent, alt, (X, Y, s) => { let o = ""; const q = 2 * s + 0.4; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const k = (t.value * ny + j) * nx + i, u = T[n].u[k] / 10, v = T[n].v[k] / 10, x = X(M.lon[i] - 185), y = Y(M.lat[j]); o += `<rect x="${(x - q / 2).toFixed(1)}" y="${(y - q / 2).toFixed(1)}" width="${q.toFixed(1)}" height="${q.toFixed(1)}" fill="${paint(show === "wind" ? wind(Math.hypot(u, v)) : least(T[n].sd[k] / 10))}"/>` + (show === "wind" ? arrow(x, y, u, v, 0.2 * s, "var(--ink)", 0.9) : ""); } const day = Math.floor(M.hours[t.value] / 24); for (const [d, la, lo] of DATA.data.buoys) if (d === day) o += `<circle cx="${X(lo)}" cy="${Y(la)}" r="2.6" fill="var(--f4)"/>`; return `<clipPath id="c${n}"><rect x="${X(-25)}" y="${Y(12.5)}" width="${WIDTH * s}" height="${HEIGHT * s}"/></clipPath><g clip-path="url(#c${n})">${o}</g>`; }), a = one(parts[0], "buoys"), b = one(parts[1], "round_1"), bar = make("div", box); key(box, [["f4", "the buoys of this day", "dot"]]);
  const go = choose(box, [["wind", "The wind"], ["sd", "Its error bar"]], "wind", (k) => { show = k; bar.replaceChildren(); k === "wind" ? scale(bar, "0", "14 m/s", heat) : scale(bar, "1", "3.5 m/s", heat); draw(); }), out = quiet(box, 4);
  const wide = (u, v) => `${num(Math.hypot(u, v), 1)} m/s to the ${["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"][(Math.round(Math.atan2(v, u) / (Math.PI / 4)) + 8) % 8]}`;
  function draw() { a.redraw(); b.redraw(); const day = Math.floor(M.hours[t.value] / 24), E = DATA.belts.equator[day], S = DATA.belts.south[day]; say(out, "Mean wind of this day within 3° of the equator: ", [wide(E[2], E[3])], " from the buoys, ", [wide(E[4], E[5])], ` with the speeds, and ASCAT saw ${wide(E[0], E[1])}. From 7° to 13° S: `, [wide(S[2], S[3])], ", ", [wide(S[4], S[5])], `, and ASCAT saw ${wide(S[0], S[1])}.`); }
  t.input.oninput = () => { t.put(); draw(); }; onTheme(() => { a.redraw(); b.redraw(); }); go();
}

const FIGURES = { data, ring, hermite, growth, straight, judge, known, maps };
