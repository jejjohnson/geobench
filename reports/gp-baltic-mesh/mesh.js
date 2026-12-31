// ---- the Baltic Sea on a flat map, km around 59.5° N, 19.5° E
const XL = [-720, 620], YL = [-660, 780], SVG = "http://www.w3.org/2000/svg";
const MESH = Object.fromEntries(Object.entries(DATA.mesh).map(([k, m]) => [k, { ...m, v: Float32Array.from(unpack(m.v, Int16Array), (q) => q / 20), t: unpack(m.t, Uint16Array) }])), SEA = MESH[20];
const CELL = { x: unpack(DATA.cx, Uint8Array), y: unpack(DATA.cy, Uint8Array), v: unpack(DATA.cv, Uint8Array) }, SPREAD = Float32Array.from(unpack(DATA.spread, Uint8Array), (v) => v / 50);
// from the paper to a colour, and the colours of the salinity
const tint = (name) => (t) => mix(mix(rgb("paper"), rgb(name), 0.08), rgb(name), t), salty = (v) => tint("f4")(Math.pow(clamp(v / 32, 0, 1), 0.7));
const cells = (box, words) => { const two = make("div", box, "row"); return words.map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); };
const TOWNS = [["Denmark", -714, -345, "start"], ["Sweden", -330, 60], ["Finland", 330, 330], ["Gotland", -30, -170, "end"], ["Riga", 300, -345]];
// a map on a canvas; `paint(g, X, Y, k)` draws, with k pixels per km. `view` is [x0, x1, y0, y1]
function seaMap(parent, alt, paint, o = {}) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.maxWidth = "26rem"; let width = 0; const [x0, x1, y0, y1] = o.view || [...XL, ...YL];
  const X = (v) => ((v - x0) / (x1 - x0)) * width, Y = (v) => ((y1 - v) / (x1 - x0)) * width;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const H = (W * (y1 - y0)) / (x1 - x0), d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); g.lineJoin = "round";
    const land = () => { g.fillStyle = `rgb(${mix(rgb("paper"), rgb("muted"), 0.28)})`; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(X(r[i]), Y(r[i + 1])); g.closePath(); g.fill(); } };
    land(); paint(g, X, Y, W / (x1 - x0));
    if (!o.quiet) { g.fillStyle = ink("ink"); g.font = `${W < 300 ? 11 : 12}px ui-sans-serif, system-ui, sans-serif`; for (const [w, x, y, a] of TOWNS) { g.textAlign = a || "center"; g.fillText(w, X(x), Y(y)); } } };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw, c, back: (px, py) => [x0 + (px / width) * (x1 - x0), y1 - (py / width) * (x1 - x0)] };
}
// every triangle in one colour, from the values at its three corners
function tiles(g, X, Y, m, value, colour) { for (let k = 0; k < m.t.length; k += 3) { const [a, b, c] = [m.t[k], m.t[k + 1], m.t[k + 2]], q = `rgb(${colour((value(a) + value(b) + value(c)) / 3)})`; g.fillStyle = g.strokeStyle = q; g.lineWidth = 0.7; g.beginPath(); for (const i of [a, b, c]) g.lineTo(X(m.v[2 * i]), Y(m.v[2 * i + 1])); g.closePath(); g.fill(); g.stroke(); } }
function wires(g, X, Y, m, w) { g.strokeStyle = ink("f4"); g.lineWidth = w; g.beginPath(); for (let k = 0; k < m.t.length; k += 3) for (let e = 0; e < 3; e++) { const a = m.t[k + e], b = m.t[k + ((e + 1) % 3)]; g.moveTo(X(m.v[2 * a]), Y(m.v[2 * a + 1])); g.lineTo(X(m.v[2 * b]), Y(m.v[2 * b + 1])); } g.stroke(); }

// ---- what we have (real readings), and the triangles
function data(box, alt) {
  const [left, right] = cells(box, ["The readings", "The triangles"]); let size = "20";
  seaMap(left, alt, (g, X, Y, k) => { for (let i = 0; i < CELL.x.length; i++) { g.fillStyle = `rgb(${salty(CELL.v[i] / 7)})`; g.fillRect(X(-680 + 8 * CELL.x[i]), Y(-682 + 8 * CELL.y[i]), 8 * k + 0.6, 8 * k + 0.6); } }); scale(left, "0", "32", (t) => salty(32 * t));
  const m = seaMap(right, alt, (g, X, Y) => wires(g, X, Y, MESH[size], size === "12" ? 0.35 : 0.6)), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const go = choose(right, [["40", "40 km"], ["20", "20 km"], ["12", "12 km"]], "20", (k) => { size = k; m.redraw(); say(out, `With edges of at most ${k} km: `, [`${count(MESH[k].n)} nodes`], " and ", [`${count(MESH[k].m)} triangles`], `. The number of readings stays ${count(DATA.N)}.`); }); go();
}

// ---- noise in, a Matérn field out (computed here, on a square of 640 km that closes on itself)
function equation(box, alt) {
  const n = 64, tools = make("div", box, "tools"), r = slider(tools, "Range r", 40, 400, 20, 150, (v) => `${v} km`), two = make("div", box, "row keep"), panes = ["Noise 𝒲", "The field f"].map((w) => { const c = make("div", two); make("b", c, "", w); const q = make("canvas", c); q.style.maxWidth = "20rem"; q.setAttribute("role", "img"); q.setAttribute("aria-label", alt); return q; });
  let seed = 7; const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }, cos = range(0, n - 1, 1).map((k) => Math.cos((2 * Math.PI * k) / n)), sin = range(0, n - 1, 1).map((k) => Math.sin((2 * Math.PI * k) / n));
  const pass = (re, im, sign) => { const R = new Float64Array(n * n), I = new Float64Array(n * n); for (let y = 0; y < n; y++) for (let k = 0; k < n; k++) { let a = 0, b = 0; for (let x = 0; x < n; x++) { const c = cos[(k * x) % n], s = sign * sin[(k * x) % n], p = re[y * n + x], q = im[y * n + x]; a += p * c - q * s; b += p * s + q * c; } R[k * n + y] = a; I[k * n + y] = b; } return [R, I]; }, both = (re, im, s) => pass(...pass(re, im, s), s);
  let noise, F; const fresh = () => { noise = Float64Array.from({ length: n * n }, () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand())); F = both(noise, new Float64Array(n * n), -1); };
  const show = (c, v) => { let s = 0; for (const q of v) s += q * q; s = Math.sqrt(s / v.length); c.width = c.height = n; c.style.imageRendering = "pixelated"; c.style.aspectRatio = "1"; const g = c.getContext("2d"), im = g.createImageData(n, n), [p, a, b] = [rgb("paper"), rgb("f4"), rgb("f1")]; for (let i = 0; i < v.length; i++) { const t = v[i] / s / 2.4, q = mix(p, t < 0 ? b : a, Math.abs(t)); im.data.set([...q, 255], 4 * i); } g.putImageData(im, 0, 0); };
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { const kap = Math.sqrt(8) / r.value, w = (k) => (2 * Math.PI * Math.min(k, n - k)) / 640, g = (i) => 1 / (kap * kap + w(i % n) ** 2 + w(Math.floor(i / n)) ** 2); show(panes[0], noise); show(panes[1], both(F[0].map((v, i) => v * g(i)), F[1].map((v, i) => v * g(i)), 1)[0]); say(out, "κ = √8 / r = ", [`${num(1000 * kap, 1)} per 1,000 km`], ". The noise is the same for every range, only the smoothing changes."); };
  r.input.oninput = () => { r.put(); draw(); }; button(spaced(box), "New noise", () => { fresh(); draw(); }); onTheme(draw); fresh(); draw();
}

// ---- a reading inside a triangle: its three weights
function triangle(box, alt) {
  const V = [[4, 14], [84, 30], [38, 88]], S = [7.0, 7.6, 8.9], NAMES = ["a", "b", "c"]; let at0 = [47, 38], sc = 1, off = 0;
  const w = ([x, y]) => { const [[ax, ay], [bx, by], [cx, cy]] = V, D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay), u = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / D, v = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / D; return [1 - u - v, u, v]; };
  const p = plot(make("div", box), alt, (W) => { const H = 270; sc = Math.min((W * 0.62) / 100, 2.6); off = W < 480 ? 6 : W * 0.1; const X = (x) => off + x * sc, Y = (y) => H - 14 - y * sc, q = w(at0); let s = `<polygon points="${V.map(([x, y]) => `${X(x)},${Y(y)}`).join(" ")}" fill="var(--f4)" opacity="0.13"/><polygon points="${V.map(([x, y]) => `${X(x)},${Y(y)}`).join(" ")}" fill="none" stroke="var(--f4)" stroke-width="2"/>`;
    V.forEach(([x, y], i) => { s += `<line x1="${X(x)}" y1="${Y(y)}" x2="${X(at0[0])}" y2="${Y(at0[1])}" stroke="var(--f1)" stroke-width="${(1 + 9 * q[i]).toFixed(1)}" opacity="0.45"/>` + dot(X(x), Y(y), "f4", 6) + text(X(x) + 10, Y(y) + (i === 0 ? 16 : 4), `${NAMES[i]}: ${num(S[i])}`, "start", "ink"); }); s += dot(X(at0[0]), Y(at0[1]), "f1", 7);
    const bx = off + 104 * sc + 14, bw = Math.max(30, W - bx - 8); q.forEach((v, i) => { const y = 70 + i * 52; s += text(bx, y - 6, `${NAMES[i]}: ${num(v, 2)}`, "start", "ink") + `<rect x="${bx}" y="${y}" width="${bw}" height="9" fill="var(--rule)"/><rect x="${bx}" y="${y}" width="${bw * v}" height="9" fill="var(--f1)"/>`; }); s += text(bx, 34, "weights", "start"); return [H, s]; });
  const out = make("div", box, "say"), draw = () => { p.redraw(); const q = w(at0); say(out, "The field here is ", ...q.flatMap((v, i) => [`${num(v, 2)} × ${num(S[i])}${i < 2 ? " + " : " = "}`]), [num(q.reduce((s, v, i) => s + v * S[i], 0), 2)], ". Move the reading with your finger or the mouse."); };
  hover(p.svg, (x, y) => { let q = w([(x - off) / sc, (256 - y) / sc]).map((v) => Math.max(0, v)); const s = q.reduce((a, b) => a + b, 0); q = q.map((v) => v / s); at0 = [0, 1].map((k) => q.reduce((a, v, i) => a + v * V[i][k], 0)); draw(); }, () => {}); draw();
}

// ---- one row of the covariance and of the precision, on the real mesh east of Gotland
const FAR = unpack(DATA.near.c, Uint8Array);
function neighbours(box, alt) {
  const N = DATA.near, c = [SEA.v[2 * N.i], SEA.v[2 * N.i + 1]], view = [c[0] - 105, c[0] + 105, c[1] - 90, c[1] + 90], [left, right] = cells(box, ["The covariance: everybody", "The precision: two rings"]), q = Object.fromEntries(N.j.map((j, k) => [j, -N.q[k]]));
  const inside = (i) => Math.abs(SEA.v[2 * i] - c[0]) < 112 && Math.abs(SEA.v[2 * i + 1] - c[1]) < 97, nodes = range(0, SEA.n - 1, 1).filter(inside);
  seaMap(left, alt, (g, X, Y) => { wires(g, X, Y, SEA, 0.5); for (const i of nodes) spot(g, X(SEA.v[2 * i]), Y(SEA.v[2 * i + 1]), i === N.i ? 8 : 1 + 8 * (FAR[i] / 250), ink(i === N.i ? "ink" : "f1")); }, { view, quiet: true });
  seaMap(right, alt, (g, X, Y) => { wires(g, X, Y, SEA, 0.5); for (const i of nodes) if (q[i] !== undefined) spot(g, X(SEA.v[2 * i]), Y(SEA.v[2 * i + 1]), i === N.i ? 8 : 2 + 14 * Math.sqrt(Math.abs(q[i]) / 1.4), ink(i === N.i ? "ink" : q[i] > 0 ? "f1" : "f4")); }, { view, quiet: true });
  key(box, [["ink", "the node", "dot"], ["f1", "counts for", "dot"], ["f4", "counts against", "dot"]]); say(make("div", box, "say"), "On the left all ", [count(SEA.n)], " nodes of the sea have a say, and on the right only ", [`${N.j.length - 1} neighbours`], ". The other entries are exactly zero.");
}

// ---- how large may a triangle be (computed against the true kernel, on the casts of 2014)
const TEST = DATA.patch.filter((r) => r.extra === 1).sort((a, b) => a.edge - b.edge);
function size(box, alt) {
  const tools = make("div", box, "tools"), k = slider(tools, "Edge of a triangle", 0, TEST.length - 1, 1, 6, (v) => `${num(TEST[v].edge, 0)} km, r / ${num(300 / TEST[v].edge, 0)}`), [left, right] = cells(box, ["The kernel you meant, and the one you get", "What the readings lose"]);
  const mids = DATA.matern.map((v, i) => [25 * i + 12.5, v]).filter(([, v]) => v !== null), p = plot(make("div", left), alt, (W) => { const f = frame(W, 240, [0, 450], [0, 1.1], { yticks: [0, 0.5, 1], digits: 1, x: "distance, km", y: "share of the variance" }), row = TEST[k.value].kernel, xs = mids.map(([x]) => f.X(x)); return [240, f.s + line(path(xs, mids.map(([, v]) => f.Y(v))), "ink", 1.6, 'stroke-dasharray="4 4"') + line(path(xs, mids.map((_, i) => f.Y(row[i]))), "f4", 2.6)]; }); key(left, [["ink", "Matérn, ν = 1"], ["f4", "on the triangles"]]);
  const L = Math.log10, q = plot(make("div", right), alt, (W) => { const f = frame(W, 240, [1, 2.15], [-0.5, 3], { yticks: [], xticks: [[1, "10"], [1.301, "20"], [1.699, "50"], [2, "100"]], x: "edge of a triangle, km", y: "KL, nats", top: 28 }); let s = f.s; for (const [v, w] of [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); s += line(path(TEST.map((r) => f.X(L(r.edge))), TEST.map((r) => f.Y(L(r.kl)))), "f1", 2.4); TEST.forEach((r, i) => (s += dot(f.X(L(r.edge)), f.Y(L(r.kl)), "f1", i === k.value ? 7 : 3.5))); return [240, s]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { p.redraw(); q.redraw(); const r = TEST[k.value]; say(out, "KL ", [`${num(r.kl, r.kl < 10 ? 1 : 0)} nats`], ` for ${DATA.readings} readings. The map is off by `, [num(r.mean, 2)], " and its error bars by ", [num(r.sd, 2)], " (salinity, root mean square). In the triangles the variance runs from ", [`${num(100 * r.low, 0)}`], " to ", [`${num(100 * r.high, 0)} %`], " of what we asked for."); }; k.input.oninput = () => { k.put(); draw(); }; draw();
}

// ---- the edge of a mesh (computed, range 300 km)
function edge(box, alt) {
  const tools = make("div", box, "tools"), e = slider(tools, "Extra water around the map", 0, 1.4, 0.1, 0, (v) => `${num(v)} ranges`);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 250, [0, 450], [0.8, 2.1], { yticks: [1, 1.5, 2], digits: 1, x: "distance from the end of the mesh, km (range 300 km)", y: "standard deviation, 1 is what we asked for" }), xs = DATA.side.map((_, i) => f.X(10 * i)), at1 = f.X(300 * e.value); return [250, `<rect x="${f.L}" y="${f.T}" width="${at1 - f.L}" height="${250 - f.T - f.B}" fill="var(--muted)" opacity="0.16"/>` + f.s + line(path(xs, DATA.corner.map(f.Y)), "f1", 2.6) + line(path(xs, DATA.side.map(f.Y)), "f4", 2.6) + `<line x1="${at1}" x2="${at1}" y1="${f.T}" y2="${250 - f.B}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + (at1 < W - 120 ? text(at1 + 6, f.T + 12, "your map starts here", "start", "ink") : "")]; });
  key(box, [["f4", "towards the middle of a side"], ["f1", "towards a corner"], ["muted", "extra water, cut off at the end", "band"]]); const out = make("div", box, "say"), draw = () => { p.redraw(); const i = Math.min(45, Math.round(30 * e.value)), s = 100 * (DATA.side[i] - 1), c = 100 * (DATA.corner[i] - 1); say(out, "At the border of your map the standard deviation is ", [`${num(s, 0)} %`], " too large, and in a corner ", [`${num(c, 0)} %`], "."); }; e.input.oninput = () => { e.put(); draw(); }; draw();
}

// ---- who listens to whom, over land and through the water (computed, range 300 km)
const K1 = (u) => { const q = u / 0.05, i = Math.floor(q); return i >= 119 ? 0 : DATA.k1[i] + (q - i) * (DATA.k1[i + 1] - DATA.k1[i]); }, WHO = { kattegat: "Kattegat", kalmar: "Kalmar", riga: "Gulf of Riga", bothnia: "Bothnian Sea", finland: "Gulf of Finland" }, LINK = Object.fromEntries(Object.entries(DATA.src).map(([k, s]) => [k, { i: s.i, c: unpack(s.c, Uint8Array) }]));
function shore(box, alt) {
  const [left, right] = cells(box, ["Matérn, by straight distance", "On the mesh, through the water"]); let who = "kattegat"; const place = (k) => [SEA.v[2 * LINK[k].i], SEA.v[2 * LINK[k].i + 1]], straight = (i) => { const [x, y] = place(who); return K1((Math.hypot(SEA.v[2 * i] - x, SEA.v[2 * i + 1] - y) * Math.sqrt(8)) / 300); }, wet = (i) => LINK[who].c[i] / 250, mark = (g, X, Y) => { const [x, y] = place(who); spot(g, X(x), Y(y), 5, ink("ink")); };
  const a = seaMap(left, alt, (g, X, Y) => { tiles(g, X, Y, SEA, straight, tint("f1")); mark(g, X, Y); }), b = seaMap(right, alt, (g, X, Y) => { tiles(g, X, Y, SEA, wet, tint("f1")); mark(g, X, Y); }); scale(box, "correlation 0", "1", tint("f1"));
  const OTHER = { kattegat: "kalmar", kalmar: "kattegat", riga: "finland", bothnia: "finland", finland: "riga" }, out = make("div", box, "say"), go = choose(box, Object.entries(WHO), "kattegat", (k) => { who = k; a.redraw(); b.redraw(); const o = OTHER[k], [x, y] = place(k), [u, v] = place(o); say(out, `${WHO[k]} and ${WHO[o]} are ${count(Math.hypot(x - u, y - v))} km apart. Straight correlation: `, [num(straight(LINK[o].i), 2)], ", through the water: ", [num(wet(LINK[o].i), 2)], "."); }); out.style.minHeight = "2.8em"; box.append(out); go();
}

// ---- the standard deviation of the prior between two coasts (computed)
function even(box, alt) {
  const [left, right] = cells(box, ["Straight from the equation", "Evened out"]), c = (t) => tint("f2")(t); seaMap(left, alt, (g, X, Y) => tiles(g, X, Y, SEA, (i) => (SPREAD[i] - 0.5) / 2.5, c)); seaMap(right, alt, (g, X, Y) => tiles(g, X, Y, SEA, () => 0.2, c));
  scale(box, "0.5", "3 times σ_f", c); const s = [...SPREAD].sort((a, b) => a - b); say(make("div", box, "say"), "Before: half of the nodes vary by more than ", [`${num(s[s.length >> 1], 1)} times`], " what we asked for, and the worst one by ", [`${num(s.at(-1), 1)} times`], ". After: every node by exactly 1.");
}

// ---- memory of a table against a factor (counted)
function cost(box, alt) {
  const L = Math.log10, meshes = [["20 km", SEA.fill, "f4"], ["12 km", MESH[12].fill, "f3"], ["6 km", DATA.big.fill, "f2"]].map(([w, f, c]) => [w, (12 * f) / 1e9, c]), tools = make("div", box, "tools"), n = slider(tools, "Readings", 3, 7, 0.01, 4.83, (v) => count(Number((10 ** v).toPrecision(2)))), size0 = (gb) => (gb >= 1000 ? `${num(gb / 1000, 1)} TB` : gb >= 1 ? `${num(gb, 0)} GB` : `${num(1000 * gb, gb < 0.01 ? 1 : 0)} MB`);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [3, 7], [-3.5, 6], { left: 48, yticks: [], xticks: [[3.12, "1,000"], [4, "10,000"], [5, "100,000"], [6, "1 million"], [6.8, "10 million"]].filter((_, i) => W > 420 || i % 2 === 0), x: "readings", y: "memory", top: 24 }); let s = f.s; for (const [v, w] of [[-3, "1 MB"], [0, "1 GB"], [3, "1 TB"], [6, "1 PB"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(L(16))}" y2="${f.Y(L(16))}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + text(f.L + 4, f.Y(L(16)) - 5, "16 GB", "start", "ink"); s += line(path([f.X(3), f.X(7)], [3, 7].map((v) => f.Y(L(8e-9) + 2 * v))), "f1", 2.6); for (const [, g, c] of meshes) s += line(path([f.X(3), f.X(7)], [f.Y(L(g)), f.Y(L(g))]), c, 2.6); s += `<line x1="${f.X(n.value)}" x2="${f.X(n.value)}" y1="${f.T}" y2="${270 - f.B}" stroke="var(--muted)" stroke-dasharray="2 4"/>` + dot(f.X(n.value), f.Y(L(8e-9) + 2 * n.value), "f1", 5); return [270, s]; });
  key(box, [["f1", "table of the exact GP"], ...meshes.map(([w, , c]) => [c, `factor of the ${w} mesh`])]); const out = make("div", box, "say"), draw = () => { p.redraw(); say(out, "The table needs ", [size0(8e-9 * 10 ** (2 * n.value))], ". The factor of the 20 km mesh needs ", [size0(meshes[0][1])], ", with any number of readings."); }; n.input.oninput = () => { n.put(); draw(); }; draw();
}

// ---- the map from all casts, and its error bar
const BLIND = 1.5;   // where the error bar is larger, the mean is left out
function result(box, alt) {
  const m = MESH[12], mean = Float32Array.from(unpack(DATA.map.mean, Int16Array), (v) => v / 100), sd = Float32Array.from(unpack(DATA.map.sd, Int16Array), (v) => v / 100), [left, right] = cells(box, ["Surface salinity", "Error bar"]), paper = () => ink("paper");
  const spot0 = [-30, -250]; let at0 = spot0; const mark = (g, X, Y) => { g.strokeStyle = ink("ink"); g.lineWidth = 1.6; g.beginPath(); g.arc(X(at0[0]), Y(at0[1]), 6, 0, 7); g.stroke(); };
  const a = seaMap(left, alt, (g, X, Y) => { tiles(g, X, Y, m, (i) => mean[i], salty); g.fillStyle = g.strokeStyle = paper(); g.lineWidth = 0.9; for (let k = 0; k < m.t.length; k += 3) { const t = [m.t[k], m.t[k + 1], m.t[k + 2]]; if (t.reduce((s, i) => s + sd[i], 0) / 3 < BLIND) continue; g.beginPath(); for (const i of t) g.lineTo(X(m.v[2 * i]), Y(m.v[2 * i + 1])); g.closePath(); g.fill(); g.stroke(); } mark(g, X, Y); });
  const b = seaMap(right, alt, (g, X, Y) => { tiles(g, X, Y, m, (i) => Math.sqrt(sd[i] / 3), tint("f2")); mark(g, X, Y); });
  scale(left, "0", "32", (t) => salty(32 * t)); scale(right, "0", "3", (t) => tint("f2")(Math.sqrt(t)));
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const show = () => { let k = 0, d = Infinity; for (let i = 0; i < m.n; i++) { const q = Math.hypot(m.v[2 * i] - at0[0], m.v[2 * i + 1] - at0[1]); if (q < d) { d = q; k = i; } } at0 = [m.v[2 * k], m.v[2 * k + 1]]; a.redraw(); b.redraw(); if (sd[k] < BLIND) say(out, "At the ring: ", [`${num(mean[k], 1)} ± ${num(2 * sd[k], 1)}`], " (two error bars). Move it with your finger or the mouse. White water is where the error bar is above 1.5."); else say(out, "At the ring the error bar is ", [num(sd[k], 1)], ", so the readings say almost nothing there."); };
  for (const q of [a, b]) { q.c.style.cursor = "crosshair"; hover(q.c, (x, y) => { at0 = q.back(x, y); show(); }, () => {}); } show();
}

// ---- the hidden circles: who is closer, straight distance or water?
function hidden(box, alt) {
  const H = DATA.hidden, NAMES = { nearest: "nearest 20 casts", straight: "straight distance", water: "mesh of the water" }, view = [-720, 620, -660, 780]; let pick = 0; const [left, right] = cells(box, ["47 hidden circles", "One of them"]);
  const won = (c) => (Math.abs(c.straight - c.water) < 0.1 ? "muted" : c.water < c.straight ? "f4" : "f1");
  const m = seaMap(left, alt, (g, X, Y, k) => { H.forEach((c, i) => { spot(g, X(c.x), Y(c.y), 50 * k, null, ink(won(c)), i === pick ? 4 : 1.8); }); }, { view }); key(left, [["f4", "water is closer", "dot"], ["f1", "straight distance is closer", "dot"], ["muted", "the same, within 0.1", "dot"]]);
  const p = plot(make("div", right), alt, (W) => { const c = H[pick], top = Math.max(1, c.nearest, c.straight, c.water), wide = W - 60; let s = ""; Object.entries(NAMES).forEach(([k, w], i) => { const y = 34 + 56 * i; s += text(4, y - 8, w, "start", "ink") + `<rect x="4" y="${y}" width="${(wide * c[k]) / top}" height="16" fill="var(--${{ nearest: "muted", straight: "f1", water: "f4" }[k]})"/>` + text(10 + (wide * c[k]) / top, y + 13, num(c[k], 2), "start", "ink"); }); return [190, s]; });
  const out = make("div", right, "say"); out.style.minHeight = "2.8em"; const show = () => { m.redraw(); p.redraw(); const c = H[pick]; say(out, "Typical error of the salinity in ", [`${c.n} cells`], " with hidden casts. Their mean salinity is ", [num(c.truth, 1)], ". Pick another circle on the map."); };
  m.c.style.cursor = "pointer"; hover(m.c, (x, y) => { const [u, v] = m.back(x, y); let d = Infinity; H.forEach((c, i) => { const q = Math.hypot(c.x - u, c.y - v); if (q < d) { d = q; pick = i; } }); show(); }, () => {}); pick = H.reduce((b, c, i) => (Math.abs(c.straight - c.water) > Math.abs(H[b].straight - H[b].water) ? i : b), 0); show();
}
const FIGURES = { data, equation, triangle, neighbours, size, edge, shore, even, cost, result, hidden };
