// The figures of the page on stochastic dual descent: DATA is written by draw.py, the small tools come from the introduction
// ---- the pixels of February 2023, in squares of 0.1°, rows from south to north, µmol/m²
const NX = 60, NY = 40, KX = 110.7, KY = 110.6, ALL = DATA.readings, PASS = DATA.pass, { size: SIZE, reach: REACH } = DATA.month_settings;
const squares = (s) => Float32Array.from(new Int16Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer), (v) => (v === -32768 ? NaN : v / 100));
const MONTH = squares(DATA.month), DAY = squares(DATA.day), once = (f) => { let v; return () => (v ??= f()); };
const mol = (v, d = 1) => `${num(v, d)} µmol/m²`;
const dice = (seed) => { let a = seed; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };

// ---- drawing maps
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p)), css = (c) => `rgb(${c.map(Math.round)})`;
const dark = () => document.documentElement.classList.contains("dark"), BLANK = () => (dark() ? [52, 50, 48] : [232, 234, 236]);
const RAMP = [[247, 244, 236], [240, 200, 140], [221, 110, 66], [120, 24, 60]];
const gas = (v) => { if (Number.isNaN(v)) return BLANK(); const u = clamp((v - 4) / 11, 0, 1) * 3, k = Math.min(2, Math.floor(u)); return mix(RAMP[k], RAMP[k + 1], u - k); };
function picture(x, y, w, h, nx, ny, colour) { const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { im.data.set(colour(i, ny - 1 - j), 4 * (j * nx + i)); im.data[4 * (j * nx + i) + 3] = 255; } g.putImageData(im, 0, 0); return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated" href="${c.toDataURL()}"/>`; }
const chart = (W) => { const L = 34, w = W - L - 8, h = (w * NY * KY) / (NX * KX); return { L, w, h, H: h + 30, X: (lon) => L + ((lon - 84) / 6) * w, Y: (lat) => 6 + ((8 - lat) / 4) * h }; };
const lines = (b) => `<rect x="${b.L}" y="6" width="${b.w}" height="${b.h}" fill="none" stroke="var(--rule)"/>` + [85, 86, 87, 88, 89].map((v) => text(b.X(v), b.h + 24, `${v}° E`)).join("") + [5, 6, 7].map((v) => text(b.L - 5, b.Y(v) + 4, `${v}°`, "end")).join("");
const paintMap = (b, d) => picture(b.L, 6, b.w, b.h, NX, NY, (i, j) => gas(d[j * NX + i])) + lines(b);
function legend(box, low, high, colour) { const row = make("div", box, "say"), b = document.createElement("span"); b.style.background = `linear-gradient(90deg, ${range(0, 8, 1).map((u) => css(colour(u / 8))).join(",")})`; Object.assign(b.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)" }); row.append(low, b, high); return row; }
const gasKey = (box) => legend(box, "4", "15 µmol/m² of NO₂", (u) => gas(4 + 11 * u));
const repaint = (p) => new MutationObserver(() => p.redraw()).observe(document.documentElement, { attributeFilter: ["class"] });

// ---- where it is, one day, 24 days (real)
function data(box, alt) {
  let k = "day"; const F = { day: DAY, month: MONTH };
  const world = (W) => { const H = Math.min(W * 0.72, 380), u = Math.min(W / 38, H / 32), w = 38 * u, X = (v) => (W - w) / 2 + (v - 70) * u, Y = (v) => H - (v + 8) * u; const land = DATA.land.map((p) => `<path d="${path(p.map((q) => X(q[0])), p.map((q) => Y(q[1])))}Z" fill="var(--rule)" stroke="var(--muted)" stroke-width="0.6"/>`).join(""); return [H, land + `<rect x="${X(84)}" y="${Y(8)}" width="${6 * u}" height="${4 * u}" fill="var(--f1)" opacity="0.25"/><rect x="${X(84)}" y="${Y(8)}" width="${6 * u}" height="${4 * u}" fill="none" stroke="var(--f1)" stroke-width="2.5"/>` + text(X(87), Y(8) - 6, "our box", "middle", "ink") + text(X(77.6), Y(15), "India", "middle", "ink") + text(X(79.4), Y(4.2), "Sri Lanka", "middle", "ink") + text(X(101.5), Y(-2.2), "Sumatra", "middle", "ink")]; };
  const p = plot(make("div", box), alt, (W) => { if (k === "where") return world(W); const b = chart(W); return [b.H, paintMap(b, F[k])]; });
  const go = choose(box, [["where", "Where is this?"], ["day", "One day"], ["month", "24 days"]], "day", (q) => { k = q; p.redraw(); tell(); });
  const bar = gasKey(box), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = () => { bar.style.display = k === "where" ? "none" : ""; say(out, ...(k === "where" ? ["Open ocean, 660 by 440 km. Ships between Suez and Singapore pass south of Sri Lanka and cross it from west to east."] : k === "day" ? ["13 February 2023: ", ["11,900"], " pixels, the best day of the first half of the month. Grey is cloud. Could you draw the edges of the lane?"] : ["The mean of ", ["138,770"], " pixels, about 58 in each square. Tap a square to read it."])); };
  p.svg.addEventListener("click", (e) => { if (k === "where") return; const b = chart(p.svg.clientWidth), [x, y] = at(p.svg, e), i = Math.floor(((x - b.L) / b.w) * NX), j = NY - 1 - Math.floor(((y - 6) / b.h) * NY); if (i < 0 || i >= NX || j < 0 || j >= NY) return; const v = F[k][j * NX + i]; say(out, `${num(4.05 + j / 10, 2)}° N, ${num(84.05 + i / 10, 2)}° E: `, [Number.isNaN(v) ? "cloud" : mol(v)], "."); });
  repaint(p); go();
}

// ---- what one step has to look at (counted; the time of a pass is the race's)
function rows(box, alt) {
  let seed = 1; const tools = make("div", box, "tools"), size = slider(tools, "Rows in one step", 4, 18, 1, 9, (v) => count(Math.min(2 ** v, ALL)));
  const p = plot(make("div", box), alt, (W) => { const s = Math.min(W - 90, 300), x = (W - s) / 2, B = Math.min(2 ** size.value, ALL), shown = B === ALL ? 0 : Math.max(1, Math.round((B / ALL) * s)), u = dice(seed); let g = `<rect x="${x}" y="22" width="${s}" height="${s}" fill="var(--f4)" opacity="${B === ALL ? 0.85 : 0.1}"/><rect x="${x}" y="22" width="${s}" height="${s}" fill="none" stroke="var(--muted)"/>`; for (let i = 0; i < Math.max(shown, B === ALL ? 0 : 5); i++) { const y = 22 + u() * (s - 1); g += `<rect x="${x}" y="${y}" width="${s}" height="1" fill="var(--f4)"/>`; } return [s + 46, g + text(W / 2, 14, "138,770 readings") + text(W / 2, s + 40, B === ALL ? "all rows" : "a few random rows, drawn thicker than they are")]; });
  button(make("div", box, "group"), "Next step", () => { seed++; p.redraw(); }); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const B = Math.min(2 ** size.value, ALL), t = (PASS * B) / ALL, gb = (B * ALL * 4) / 1e9; say(out, "One step computes ", [`${num((B * ALL) / 1e6, B * ALL > 1e8 ? 0 : 1)} million`], " covariances, in about ", [t < 1 ? `${num(t, 3)} s` : `${num(t, 0)} s`], ". In the time of one pass over the whole table we make ", [count(ALL / B)], B === ALL ? " step. This is conjugate gradients." : B > ALL / 2 ? " step." : " steps.", gb < 16 ? ` The rows take ${num(gb, 2)} GB.` : ` All rows at once would take ${num(gb, 0)} GB, so they are computed in blocks.`); }; size.input.oninput = () => { size.put(); draw(); }; draw();
}

// ---- two readings, two weights (exact)
const V = SIZE ** 2, cov = (r) => { const a = (Math.sqrt(3) * r) / REACH; return V * (1 + a) * Math.exp(-a); };
function valleys(box, alt) {
  let k = "primal"; const tools = make("div", box, "tools"), far = slider(tools, "Distance between the two readings", 5, 150, 5, 15, (v) => `${v} km`), STEPS = 15, y = [5, 2], h = Math.SQRT1_2;
  const now = () => { const c = cov(far.value), a = [V + c + 1, V - c + 1], q = [(y[0] + y[1]) * h, (y[0] - y[1]) * h], best = [q[0] / a[0], q[1] / a[1]], H = k === "primal" ? [(V + c) * a[0], (V - c) * a[1]] : a, back = (s, d) => [(s + d) * h, (s - d) * h], goal = back(...best), way = [[0, 0]];
    if (k === "rows") { const v = [0, 0], u = dice(5); for (let t = 0; t < STEPS; t++) { const i = u() < 0.5 ? 0 : 1; v[i] += (0.9 * (y[i] - (V + 1) * v[i] - c * v[1 - i])) / (V + 1); way.push([...v]); } }
    else { const s = 2 / (H[0] + H[1]); let e = [-best[0], -best[1]]; for (let t = 0; t < STEPS; t++) { e = [e[0] * (1 - s * H[0]), e[1] * (1 - s * H[1])]; way.push(back(best[0] + e[0], best[1] + e[1])); } }
    return { H, goal, way, ratio: Math.max(...H) / Math.min(...H) }; };
  const p = plot(make("div", box), alt, (W) => { const { H, goal, way } = now(), S = Math.min(W - 36, 340), R = 1.45 * Math.max(0.3, Math.hypot(...goal)), Xv = (v) => W / 2 + ((v - goal[0] / 2) / R) * (S / 2), Yv = (v) => S / 2 - ((v - goal[1] / 2) / R) * (S / 2), px = S / 2 / R, e0 = [(goal[0] + goal[1]) * h, (goal[0] - goal[1]) * h], top = H[0] * e0[0] ** 2 + H[1] * e0[1] ** 2, id = `cut${Math.random().toString(36).slice(2)}`;
    let s = `<clipPath id="${id}"><rect x="${(W - S) / 2}" y="0" width="${S}" height="${S}"/></clipPath><g clip-path="url(#${id})">`;
    for (const f of [0.03, 0.15, 0.4, 1, 2, 4, 8, 16, 32, 64]) s += `<ellipse cx="${Xv(goal[0])}" cy="${Yv(goal[1])}" rx="${Math.sqrt((f * top) / H[0]) * px}" ry="${Math.sqrt((f * top) / H[1]) * px}" transform="rotate(-45 ${Xv(goal[0])} ${Yv(goal[1])})" fill="none" stroke="var(--f4)" stroke-width="1.2" opacity="0.45"/>`;
    s += line(path(way.map((v) => Xv(v[0])), way.map((v) => Yv(v[1]))), "f1", 1.8) + way.map((v) => dot(Xv(v[0]), Yv(v[1]), "f1", 3)).join("") + `</g><rect x="${(W - S) / 2}" y="0.5" width="${S}" height="${S - 1}" fill="none" stroke="var(--rule)"/>` + dot(Xv(goal[0]), Yv(goal[1]), "ink", 5.5);
    return [S + 20, s + text(W / 2, S + 15, "weight of the first reading") + `<text transform="translate(${(W - S) / 2 - 6} ${S / 2}) rotate(-90)" text-anchor="middle">weight of the second</text>`]; });
  const go = choose(box, [["primal", "The primal bowl"], ["dual", "The dual bowl"], ["rows", "Dual, one random row at a time"]], "primal", (q) => { k = q; draw(); }); key(box, [["f4", "lines of equal height"], ["f1", "15 steps from zero", "dot"], ["ink", "the bottom, where the exact weights are", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const { goal, way, ratio } = now(), end = way.at(-1), left = Math.hypot(end[0] - goal[0], end[1] - goal[1]) / Math.hypot(...goal); say(out, "The bowl is ", [`${num(ratio, ratio < 10 ? 1 : 0)} times`], " steeper across the valley than along it. After 15 steps, ", [`${num(100 * left, left < 0.1 ? 1 : 0)} %`], " of the way is still left.", k === "rows" ? " Each step moves only one weight, so the path has only horizontal and vertical pieces. And one of these steps costs half of a full one." : ""); }; far.input.oninput = () => { far.put(); draw(); }; go();
}

// ---- the strip at 87° E: 150 means of real pixels, solved exactly and by descent
const S = DATA.strip, M = S.length, MEAN = S.reduce((s, p) => s + p[1], 0) / M, Y = S.map((p) => p[1] - MEAN), BATCH = 10, SPAN = 40;
const TABLE = once(() => { const A = new Float64Array(M * M); for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) A[i * M + j] = cov(Math.abs(S[i][0] - S[j][0])) + (i === j ? 1 : 0); return A; });
const times = (v) => { const A = TABLE(), o = new Float64Array(M); for (let i = 0; i < M; i++) { let s = 0; for (let j = 0; j < M; j++) s += A[i * M + j] * v[j]; o[i] = s; } return o; }, inner = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function gradients(steps) { let v = new Float64Array(M), r = Float64Array.from(Y), p = r.slice(), rr = inner(r, r); const out = [v]; for (let t = 0; t < steps; t++) { if (rr > 1e-22) { const q = times(p), a = rr / inner(p, q); v = v.map((u, i) => u + a * p[i]); r = r.map((u, i) => u - a * q[i]); const n = inner(r, r); p = r.map((u, i) => u + (n / rr) * p[i]); rr = n; } out.push(v); } return out; }
const EXACT = once(() => gradients(400).at(-1)), mapOf = (v) => { const o = times(v); return o.map((u, i) => u - v[i]); };
const wrong = (v) => { const e = v.map((u, i) => u - EXACT()[i]), f = mapOf(e); return { map: Math.sqrt(inner(f, f) / M), weights: Math.sqrt(inner(e, e) / inner(EXACT(), EXACT())) }; };
const shuffled = (u) => { const o = range(0, M - 1, 1); for (let i = M - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; } return o; };
const steepest = (I) => { let v = I.map(() => 1), top = 1; for (let t = 0; t < 100; t++) { const w = I.map((i) => I.reduce((s, j, q) => s + TABLE()[i * M + j] * v[q], 0)); top = Math.hypot(...w); v = w.map((x) => x / top); } return top; };
const STEEP = once(() => { const o = shuffled(dice(9)); return Math.max(...[0, 1, 2, 3].map((k) => steepest(o.slice(k * BATCH, (k + 1) * BATCH)))); });
// one list of weights after every fifth of a pass; the step is pace · (1 − ρ) / λ, with λ from four batches
function descent({ pace = 1.5, momentum = 0.9, average = true, seed = 1 }) {
  const A = TABLE(), n = M / BATCH, share = average ? Math.max(100 / (SPAN * n), 1 / n) : 1, s = (pace * (1 - momentum)) / STEEP(), u = dice(seed), v = new Float64Array(M), w = new Float64Array(M), m = new Float64Array(M), out = [m.slice()];
  for (let p = 0; p < SPAN; p++) { const order = shuffled(u); for (let k = 0; k < n; k++) { const I = order.slice(k * BATCH, (k + 1) * BATCH), miss = I.map((i) => { let g = -Y[i]; for (let j = 0; j < M; j++) g += A[i * M + j] * (v[j] + momentum * w[j]); return g; }); for (let i = 0; i < M; i++) w[i] *= momentum; I.forEach((i, q) => (w[i] -= s * miss[q])); for (let i = 0; i < M; i++) { v[i] += w[i]; m[i] += share * (v[i] - m[i]); } if ((k + 1) % 3 === 0) out.push(m.slice()); } }
  return out;
}
const RUN = once(() => descent({})), CG = once(() => gradients(SPAN));
const degrees = [[0, "4° N"], [KY, "5° N"], [2 * KY, "6° N"], [3 * KY, "7° N"], [4 * KY - 8, "8° N"]];
function descend(box, alt) {
  let k = "sdd"; const tools = make("div", box, "tools"), J = [0, 1, 2, 3, 5, 10, 15, 25, 50, 100, 200], pick = slider(tools, "Work done", 0, J.length - 1, 1, 3, (v) => `${num(J[v] / 5, J[v] % 5 ? 1 : 0)} ${J[v] === 5 ? "pass" : "passes"}`);
  const got = () => (k === "sdd" ? RUN()[J[pick.value]] : CG()[Math.floor(J[pick.value] / 5)]);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 280, [0, 4 * KY], [4, 17], { yticks: [5, 10, 15], xticks: degrees, x: "latitude, from south to north", y: "NO₂, µmol/m²" }), xs = S.map((q) => f.X(q[0])), q = (v) => f.Y(clamp(v, 4, 17)); return [280, f.s + S.map((r, i) => dot(xs[i], q(r[1]), "muted", 2.2)).join("") + line(path(xs, [...mapOf(EXACT())].map((v) => q(v + MEAN))), "f4", 2.2) + line(path(xs, [...mapOf(got())].map((v) => q(v + MEAN))), "f1", 2.4)]; });
  const go = choose(box, [["sdd", "Random rows"], ["cg", "Conjugate gradients"]], "sdd", (q) => { k = q; draw(); }); key(box, [["muted", "means of about 41 pixels", "dot"], ["f4", "the exact curve"], ["f1", "the curve so far"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const e = wrong(got()); say(out, "The curve is off by ", [mol(e.map, e.map < 0.095 ? 3 : 2)], ", and the weights are off by ", [`${num(100 * e.weights, e.weights < 0.095 ? 1 : 0)} %`], ".", k === "cg" && J[pick.value] % 5 ? " Conjugate gradients can't stop in the middle of a pass, so this is the last complete step." : ""); }; pick.input.oninput = () => { pick.put(); draw(); }; go();
}

// ---- a curve on a log scale
function decades(W, H, [x0, x1], [lo, hi], o) { const f = frame(W, H, [x0, x1], [lo, hi], { ...o, yticks: [] }); let s = ""; for (let v = lo; v <= hi; v++) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, v < 0 ? (10 ** v).toFixed(-v) : count(10 ** v), "end"); return { ...f, s: s + f.s, Yl: (v) => f.Y(clamp(Math.log10(Math.max(v, 1e-12)), lo, hi)) }; }
const TWENTY = range(0, SPAN, 10).map((v) => [v, String(v)]);
function tricks(box, alt) {
  let k = "map"; const tools = make("div", box, "tools"), C = [0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6], pace = slider(tools, "Length of a step, η λ / (1 − ρ)", 0, C.length - 1, 1, 3, (v) => String(C[v])); let runs;
  const solve = () => { const o = { pace: C[pace.value] }, e = (v) => v.map(wrong); runs = [["muted", e(descent({ ...o, momentum: 0, average: false }))], ["f2", e(descent({ ...o, average: false }))], ["f1", e(descent(o))]]; }, cg = once(() => CG().map(wrong));
  const p = plot(make("div", box), alt, (W) => { const f = decades(W, 290, [0, SPAN], k === "map" ? [-3, 1] : [-3, 1], { left: 48, xticks: TWENTY, x: "passes over the table", y: k === "map" ? "error of the curve, µmol/m²" : "error of the weights, 1 is all of it" }); return [290, f.s + line(path(range(0, SPAN, 1).map((t) => f.X(t)), cg().map((e) => f.Yl(e[k]))), "f4", 2, 'stroke-dasharray="6 5"') + runs.map(([c, r]) => line(path(r.map((_, i) => f.X(i / 5)), r.map((e) => f.Yl(Number.isFinite(e[k]) ? e[k] : 1e9))), c, c === "f1" ? 2.6 : 1.5)).join("")]; });
  const go = choose(box, [["map", "Error of the curve"], ["weights", "Error of the weights"]], "map", (q) => { k = q; draw(); }); key(box, [["muted", "random rows only"], ["f2", "with momentum"], ["f1", "with momentum and average"], ["f4", "conjugate gradients"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const at10 = runs.map(([, r]) => r[50][k]), show = (v) => (!Number.isFinite(v) || v > 100 ? "blown up" : k === "map" ? num(v, 3) : `${num(100 * v, 1)} %`); say(out, "After 10 passes: rows only ", [show(at10[0])], ", with momentum ", [show(at10[1])], ", with both ", [show(at10[2])], ", conjugate gradients ", [show(cg()[10][k])], k === "map" ? " µmol/m²." : "."); }; pace.input.oninput = () => { pace.put(); solve(); draw(); }; solve(); go();
}

// ---- how much of each pattern is done (exact, plain descent with the step 1/λ₁)
function patterns(box, alt) {
  const tools = make("div", box, "tools"), T = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000], pick = slider(tools, "Passes", 0, T.length - 1, 1, 5, (v) => count(T[v])), E = DATA.eig, left = (l) => (1 - l / E[0][0]) ** T[pick.value], part = ([l, c]) => ((l - 1) * (c / l) * left(l)) / Math.sqrt(M), missing = ([l, c]) => ((c / l) * left(l)) ** 2, total = E.reduce((s, [l, c]) => s + (c / l) ** 2, 0), X0 = 100;
  const p = plot(make("div", box), alt, (W) => { const H = 210, one = (y0, hi, ticks, digits, words, value, colour) => { const f = frame(W, H, [0.4, X0 + 0.6], [0, hi], { yticks: ticks, digits, xticks: [[1, "1"], [25, "25"], [50, "50"], [75, "75"], [100, "100"]], x: "pattern, from the broadest to the finest", y: words, left: 40 }), w = Math.max(1, (f.X(2) - f.X(1)) * 0.75); return `<g transform="translate(0 ${y0})">${f.s}${E.slice(0, X0).map((e, i) => `<rect x="${f.X(i + 1) - w / 2}" y="${f.Y(Math.min(hi, value(e)))}" width="${w}" height="${f.Y(0) - f.Y(Math.min(hi, value(e)))}" fill="var(--${colour})"/>`).join("")}</g>`; }; return [2 * H + 14, one(0, 1, [0, 0.5, 1], 1, "share of the weight that is still missing", ([l]) => left(l), "f2") + one(H + 14, 1.6, [0, 0.5, 1, 1.5], 1, "what this does to the curve, µmol/m²", part, "f1")]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { p.redraw(); say(out, "All patterns together: the weights are off by ", [`${num(100 * Math.sqrt(E.reduce((s, e) => s + missing(e), 0) / total), 0)} %`], " and the curve by ", [mol(Math.sqrt(E.reduce((s, e) => s + part(e) ** 2, 0)), 2)], "."); }; pick.input.oninput = () => { pick.put(); draw(); }; draw();
}

// ---- who has a good map first (every number is saved by solve.py)
const WHO = [["descent", "f1", "stochastic dual descent"], ["prepared", "f4", "conjugate gradients, prepared"], ["plain", "f2", "conjugate gradients, plain"]];
function race(box, alt) {
  let k = "days", what = "off"; const tools = make("div", box, "tools"), pick = slider(tools, "Work done", 0, 30, 1, 3, (v) => `${v} ${v === 1 ? "pass" : "passes"}`), value = (name, t) => (t ? DATA.race[k][name][what][t - 1] : what === "off" ? DATA.race[k].start : DATA.race[k].flat);
  const p = plot(make("div", box), alt, (W) => { const off = what === "off", o = { left: 48, xticks: range(0, 30, 5).map((v) => [v, String(v)]), x: "passes over the table", y: off ? "distance from the final map, µmol/m²" : "error on the hidden days, µmol/m²" }, [lo, hi] = off ? [-5, 2] : [0, 2], f = decades(W, 300, [0, 30], [lo, hi], o), Yv = f.Yl, t = range(0, 30, 1), xs = t.map((v) => f.X(v));
    return [300, f.s + `<line x1="${f.X(pick.value)}" x2="${f.X(pick.value)}" y1="${f.Y(lo)}" y2="${f.Y(hi)}" stroke="var(--muted)" stroke-dasharray="2 4"/>` + WHO.map(([name, c]) => line(path(xs, t.map((v) => Yv(value(name, v)))), c, c === "f1" ? 2.6 : 2) + dot(f.X(pick.value), Yv(value(name, pick.value)), c, 4)).join("")]; });
  const model = choose(box, [["days", "With a field for each day"], ["month", "One field for the month"]], "days", (q) => { k = q; draw(); }), view = choose(box, [["off", "Distance from the final map"], ["hidden", "Error on the hidden days"]], "off", (q) => { what = q; draw(); }); key(box, WHO.map(([, c, w]) => [c, w])); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  function draw() { p.redraw(); const t = pick.value, digits = what === "off" ? 3 : 2, show = (v) => (v < 0.0005 ? "less than 0.001" : num(v, digits)); say(out, `After ${t} ${t === 1 ? "pass" : "passes"}: descent `, [show(value("descent", t))], ", prepared ", [show(value("prepared", t))], ", plain ", [show(value("plain", t))], " µmol/m²."); } pick.input.oninput = () => { pick.put(); draw(); }; model(); view();
}

// ---- the answer: maps on the way, the middle in 64 samples, and one cut
const LANES = Object.fromEntries(Object.entries(DATA.maps).map(([k, s]) => [k, squares(s)])), CUT = squares(DATA.cut), LINES = CUT.length / 221;
function lane(box, alt) {
  let k = "30"; const A = DATA.answer, xs = A.lon, km = (v) => 4 + v / KY;
  const cut = (W) => { const f = frame(W, 300, [0, 4 * KY], [4, 17], { yticks: [5, 10, 15], xticks: degrees, x: "latitude, from south to north", y: "NO₂, µmol/m²" }), X = range(1, 441, 2).map((v) => f.X(v)), one = (n) => path(X, [...CUT.subarray(221 * n, 221 * (n + 1))].map((v) => f.Y(clamp(v, 4, 17)))); return [300, f.s + S.map((r) => dot(f.X(r[0]), f.Y(clamp(r[1], 4, 17)), "muted", 2)).join("") + range(1, LINES - 1, 1).map((n) => line(one(n), "f4", 0.7, 'opacity="0.35"')).join("") + line(one(0), "f1", 2.6)]; };
  const p = plot(make("div", box), alt, (W) => { if (k === "cut") return cut(W); const b = chart(W); let s = paintMap(b, LANES[k === "middle" ? "30" : k]); if (k === "middle") { const X = xs.map(b.X); s += fill(area(X, A.middle.low.map((v) => b.Y(km(v))), A.middle.high.map((v) => b.Y(km(v)))), "f4", 0.45) + line(path(X, A.middle.best.map((v) => b.Y(km(v)))), "f4", 2); } return [b.H, s]; });
  const go = choose(box, [["1", "1 pass"], ["5", "5 passes"], ["30", "30 passes"], ["middle", "Middle of the lane"], ["cut", "Cut at 87° E"]], "30", (q) => { k = q; p.redraw(); tell(); }), bar = gasKey(box), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const at87 = xs.indexOf(87), tell = () => { bar.style.display = k === "cut" ? "none" : ""; say(out, ...(k === "cut" ? ["Grey: means of about 41 pixels. Orange: the best guess. Blue: ", [`${LINES - 1} samples`], ", each one a lane that agrees with all the pixels."] : k === "middle" ? ["Blue: the middle of the lane, and where 95 % of the samples put it. At 87° E: ", [`${num(km(A.middle.low[at87]), 2)} to ${num(km(A.middle.high[at87]), 2)}° N`], "."] : ["The part that stays the same all month, after ", [`${k} ${k === "1" ? "pass" : "passes"}`], ". It differs from the final map by ", [mol(DATA.race.days.descent.off[+k - 1], 2)], "."])); };
  repaint(p); go();
}
const FIGURES = { data, rows, valleys, descend, tricks, patterns, race, lane };
