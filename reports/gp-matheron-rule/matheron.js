// The figures of the page on Matheron's rule. `DATA` is written by draw.py.
// ---- the sea floor, depth in m, rows from south to north
const NX = 96, NY = 120, [DX, DY] = DATA.step, WEST = -170, SOUTH = -9.6, SIZE = DATA.best.size, REACH = DATA.best.reach, NOISE = DATA.best.noise;
const unpack16 = (s) => new Int16Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const REAL = unpack16(DATA.depth), SEEN = [];
for (let t = 0; t < 6; t++) for (let i = 0; i < NX; i++) SEEN.push((10 + 20 * t + roundEven((t % 2 ? -4 : 4) * (i / (NX - 1) - 0.5))) * NX + i);
function roundEven(v) { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; }
const LEVEL = SEEN.reduce((s, k) => s + REAL[k], 0) / SEEN.length;
const metres = (v) => `${count(v)} m`, once = (make_) => { let v; return () => (v ??= make_()); };
const matern = (r, reach = REACH) => { const a = (Math.sqrt(3) * r) / reach; return (1 + a) * Math.exp(-a); };
const dice = (seed) => { let a = seed, spare = null; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => { if (spare !== null) { const v = spare; spare = null; return v; } const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); spare = r * Math.sin(p); return r * Math.cos(p); }; };

// ---- dense solves, for a few hundred readings at most
function cholesky(A, n) { for (let j = 0; j < n; j++) { for (let k = 0; k < j; k++) { const g = A[j * n + k]; if (g) for (let i = j; i < n; i++) A[i * n + j] -= g * A[i * n + k]; } const d = Math.sqrt(A[j * n + j]); for (let i = j; i < n; i++) A[i * n + j] /= d; } return A; }
function solve(L, n, b) { const x = Float64Array.from(b); for (let i = 0; i < n; i++) { let v = x[i]; for (let k = 0; k < i; k++) v -= L[i * n + k] * x[k]; x[i] = v / L[i * n + i]; } for (let i = n - 1; i >= 0; i--) { x[i] /= L[i * n + i]; const v = x[i]; for (let k = 0; k < i; k++) x[k] -= L[i * n + k] * v; } return x; }

// ---- the torus: draws and products by FFT (256 × 256 here, because this FFT wants powers of two)
const T = 256;
function fft1(re, im, o, step, inverse) {
  for (let i = 1, j = 0; i < T; i++) { let b = T >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { const p = o + i * step, q = o + j * step; [re[p], re[q]] = [re[q], re[p]]; [im[p], im[q]] = [im[q], im[p]]; } }
  for (let len = 2; len <= T; len <<= 1) { const w = ((inverse ? 2 : -2) * Math.PI) / len; for (let k = 0; k < len / 2; k++) { const c = Math.cos(w * k), s = Math.sin(w * k); for (let i = k; i < T; i += len) { const p = o + i * step, q = p + (len / 2) * step, a = re[q] * c - im[q] * s, b = re[q] * s + im[q] * c; re[q] = re[p] - a; im[q] = im[p] - b; re[p] += a; im[p] += b; } } }
}
function fft2(re, im, inverse) { for (let j = 0; j < T; j++) fft1(re, im, j * T, 1, inverse); for (let i = 0; i < T; i++) fft1(re, im, i, T, inverse); if (inverse) for (let k = 0; k < T * T; k++) { re[k] /= T * T; im[k] /= T * T; } }
function waves(reach) { const re = new Float64Array(T * T), im = new Float64Array(T * T); for (let j = 0; j < T; j++) for (let i = 0; i < T; i++) re[j * T + i] = SIZE * SIZE * matern(Math.hypot(DY * Math.min(j, T - j), DX * Math.min(i, T - i)), reach); fft2(re, im); return re.map((v) => Math.max(v, 0)); }
const KEPT = once(() => waves(REACH));
function filter(re, s, power) { const im = new Float64Array(T * T); fft2(re, im); for (let k = 0; k < T * T; k++) { const g = power === 1 ? s[k] : Math.sqrt(s[k]); re[k] *= g; im[k] *= g; } fft2(re, im, true); return re; }
const drawTorus = (seed, s) => { const z = dice(seed), re = new Float64Array(T * T); for (let k = 0; k < T * T; k++) re[k] = z(); return filter(re, s, 0.5); };
const corner = (torus) => { const f = new Float64Array(NX * NY); for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) f[j * NX + i] = torus[j * T + i]; return f; };
const FACTOR = once(() => { const n = SEEN.length, A = new Float64Array(n * n), x = SEEN.map((k) => [DX * (k % NX), DY * Math.floor(k / NX)]); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) A[i * n + j] = SIZE * SIZE * matern(Math.hypot(x[i][0] - x[j][0], x[i][1] - x[j][1])) + (i === j ? NOISE * NOISE : 0); return cholesky(A, n); });
function spread(miss) { const w = solve(FACTOR(), SEEN.length, miss), re = new Float64Array(T * T); SEEN.forEach((k, n) => (re[Math.floor(k / NX) * T + (k % NX)] = w[n])); return corner(filter(re, KEPT(), 1)); }
const Y = SEEN.map((k) => REAL[k] - LEVEL), BEST = once(() => spread(Y));

// ---- the deepest route from the first crossing to the last one, and its shallowest place
const FROM = 10, TO = 110;
function walk(d, level) {   // the shortest way that never gets shallower than `level`
  const from = new Int32Array(NX * NY).fill(-2), queue = [];
  for (let i = 0; i < NX; i++) if (d[FROM * NX + i] >= level) { from[FROM * NX + i] = -1; queue.push(FROM * NX + i); }
  for (let n = 0; n < queue.length; n++) {
    const k = queue[n], j = Math.floor(k / NX), i = k % NX;
    if (j === TO) { const way = [k]; while (from[way[0]] >= 0) way.unshift(from[way[0]]); return way; }
    for (const [q, ok] of [[k + NX, true], [k - NX, j > FROM], [k + 1, i < NX - 1], [k - 1, i > 0]]) if (ok && from[q] === -2 && d[q] >= level) { from[q] = k; queue.push(q); }
  }
}
function route(d) { let low = 0, high = 8000, way; while (high - low > 0.01) { const half = (low + high) / 2, w = walk(d, half); if (w) { low = half; way = w; } else high = half; } const sill = way.reduce((a, b) => (d[b] < d[a] ? b : a)); return { depth: d[sill], way, sill }; }

// ---- drawing maps
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p));
const dark = () => document.documentElement.classList.contains("dark"), PAPER = () => (dark() ? [28, 25, 23] : [255, 255, 255]);
const RAMP = [[247, 236, 208], [139, 190, 190], [42, 120, 170], [16, 42, 92]];
const sea = (v) => { const u = clamp((v - 3600) / 1900, 0, 1) * 3, k = Math.min(2, Math.floor(u)); return mix(RAMP[k], RAMP[k + 1], u - k); };
const change = (v) => mix(PAPER(), v < 0 ? [235, 104, 52] : [42, 120, 214], Math.abs(v) / 900);
function picture(x, y, w, h, nx, ny, colour) { const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { im.data.set(colour(i, ny - 1 - j), 4 * (j * nx + i)); im.data[4 * (j * nx + i) + 3] = 255; } g.putImageData(im, 0, 0); return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated" href="${c.toDataURL()}"/>`; }
const chart = (W) => { const L = 42, h = Math.min(((W - L - 8) * NY * DY) / (NX * DX), 470), w = (h * NX * DX) / (NY * DY), X = (i) => L + ((i + 0.5) / NX) * w, Yq = (j) => 6 + (1 - (j + 0.5) / NY) * h; return { L, w, h, H: h + 34, X, Y: Yq, at: (k) => [X(k % NX), Yq(Math.floor(k / NX))] }; };
const lines = (b) => { let s = `<rect x="${b.L}" y="6" width="${b.w}" height="${b.h}" fill="none" stroke="var(--rule)"/>`; for (const lon of [169.5, 169]) s += text(b.X((170 - lon) * 60 - 0.5), b.h + 24, `${lon}° W`); for (const lat of [9.5, 9, 8.5, 8]) s += text(b.L - 5, b.Y((-lat - SOUTH) * 60 - 0.5) + 4, `${lat}° S`.replace("° S", "°"), "end"); return s; };
const paintMap = (b, d, colour = sea) => picture(b.L, 6, b.w, b.h, NX, NY, (i, j) => colour(d[j * NX + i]));
const ships = (b) => range(0, 5, 1).map((t) => line(path(range(0, NX - 1, 1).map((i) => b.X(i)), range(0, NX - 1, 1).map((i) => b.at(SEEN[t * NX + i])[1])), "f1", 1.8)).join("");
const wayLine = (b, r) => { const p = r.way.map(b.at), d = path(p.map((q) => q[0]), p.map((q) => q[1])), [x, y] = b.at(r.sill); return `<path d="${d}" fill="none" stroke="#fff" stroke-width="4.5" stroke-linejoin="round" opacity="0.9"/><path d="${d}" fill="none" stroke="#c2187f" stroke-width="2.2" stroke-linejoin="round"/><circle cx="${x}" cy="${y}" r="6.5" fill="#fff" stroke="#c2187f" stroke-width="3"/>`; };
function legend(box, low, high, colour) { const row = make("div", box, "say"), b = document.createElement("span"), paint = () => (b.style.background = `linear-gradient(90deg, ${range(0, 8, 1).map((u) => css(colour(u / 8))).join(",")})`); Object.assign(b.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)" }); row.append(low, b, high); paint(); new MutationObserver(paint).observe(document.documentElement, { attributeFilter: ["class"] }); return row; }
const depthKey = (box) => legend(box, "3,600 m", "5,500 m deep", (u) => sea(3600 + 1900 * u));
const place = (k) => `${num(-(SOUTH + (Math.floor(k / NX) + 0.5) / 60), 2)}° S, ${num(-(WEST + ((k % NX) + 0.5) / 60), 2)}° W`;

// ---- what the ships saw, and what is there (real)
function data(box, alt) {
  let k = "ships"; const seen = new Set(SEEN), truth = once(() => route(REAL));
  const p = plot(make("div", box), alt, (W) => { const b = chart(W); return [b.H, (k === "ships" ? picture(b.L, 6, b.w, b.h, NX, NY, (i, j) => (seen.has(j * NX + i) ? sea(REAL[j * NX + i]) : dark() ? [40, 48, 54] : [232, 237, 240])) : paintMap(b, REAL)) + (k === "route" ? wayLine(b, truth()) : "") + lines(b)]; });
  const go = choose(box, [["ships", "What the ships saw"], ["floor", "The whole sea floor"], ["route", "The deepest route"]], "ships", (q) => { k = q; p.redraw(); tell(); });
  depthKey(box); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = () => say(out, ...(k === "ships" ? [["576"], " of the 11,520 places are on one of the six crossings. This is all that we give to the model."] : k === "floor" ? ["The map of GEBCO. ", ["86 %"], " of it was measured by ships, the rest is filled in from gravity. Tap it to read a depth."] : ["The deepest way from the first crossing to the last one. Its shallowest place, the sill, is ", [metres(truth().depth)], ` deep, at ${place(truth().sill)}.`]));
  p.svg.addEventListener("click", (e) => { const b = chart(p.svg.clientWidth), [x, y] = at(p.svg, e), i = Math.floor(((x - b.L) / b.w) * NX), j = NY - 1 - Math.floor(((y - 6) / b.h) * NY), q = j * NX + i; if (i < 0 || i >= NX || j < 0 || j >= NY) return; say(out, `${place(q)}: `, [k === "ships" && !seen.has(q) ? "no reading" : metres(REAL[q])], "."); });
  themed(() => p.redraw()); go();
}

// ---- one line from south to north, with six readings (exact, with the settings of the page)
const COL = 79, AT = range(0, NY - 1, 1), HERE = SEEN.filter((k) => k % NX === COL).map((k) => Math.floor(k / NX)), LINE = AT.map((j) => REAL[j * NX + COL]), KM = AT.map((j) => j * DY);
const along = once(() => {
  const n = NY, K = new Float64Array(n * n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = SIZE * SIZE * matern(Math.abs(i - j) * DY) + (i === j ? 1e-3 : 0);
  const m = HERE.length, A = new Float64Array(m * m); for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) A[i * m + j] = K[HERE[i] * n + HERE[j]] + (i === j ? NOISE * NOISE : 0);
  const root = cholesky(K.slice(), n), L = cholesky(A, m), cross = (i) => HERE.map((h) => SIZE * SIZE * matern(Math.abs(i - h) * DY)), dotp = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const fix = (miss) => { const w = solve(L, m, miss); return AT.map((i) => dotp(cross(i), w)); }, y = HERE.map((h) => LINE[h] - LEVEL);
  const one = (seed) => { const z = dice(seed), e = AT.map(z), f0 = AT.map((i) => { let s = 0; for (let k = 0; k <= i; k++) s += root[i * n + k] * e[k]; return s; }), y0 = HERE.map((h) => f0[h] + NOISE * z()), miss = y.map((v, i) => v - y0[i]), fixed = fix(miss); return { f0, y0, miss, fixed, f: f0.map((v, i) => v + fixed[i]) }; };
  return { y, mean: fix(y), sd: AT.map((i) => { const c = cross(i); return Math.sqrt(Math.max(0, SIZE * SIZE - dotp(c, solve(L, m, c)))); }), one };
});
const section = (W, H, low, high, ticks, y) => { const f = frame(W, H, [0, 220], [low, high], { yticks: ticks, x: "distance from south to north, km", y, left: 48 }); return f; };
const DEPTHS = [-5500, -5000, -4500, -4000, -3500], asDepth = (s) => s.replace(/>−(\d)(\d{3})</g, ">$1,$2<");
function best(box, alt) {
  let seed = 11, k = "one"; const A = along(), low = (v) => v.reduce((a, b, i) => (b < v[a] ? i : a), 0), mean = A.mean.map((v) => v + LEVEL), sh = (i) => metres(i);
  const average = once(() => range(1, 400, 1).reduce((s, q) => s + Math.min(...A.one(q).f) + LEVEL, 0) / 400);
  const p = plot(make("div", box), alt, (W) => { const f = section(W, 280, -5800, -3300, DEPTHS, "depth, m"), xs = KM.map(f.X), Yd = (v) => f.Y(clamp(-v, -5800, -3300)); let s = asDepth(f.s) + fill(area(xs, mean.map((v, i) => Yd(v + 2 * A.sd[i])), mean.map((v, i) => Yd(v - 2 * A.sd[i]))), "f4", 0.16); const mark = (v, col) => { const i = low(v); return line(path(xs, v.map(Yd)), col, 2.2) + dot(xs[i], Yd(v[i]), col, 5.5); };
    if (k !== "mean") for (const q of k === "one" ? [seed] : range(seed, seed + 7, 1)) { const v = A.one(q).f.map((u) => u + LEVEL), i = low(v); s += line(path(xs, v.map(Yd)), "f1", k === "one" ? 2 : 1.1, k === "one" ? "" : 'opacity="0.6"') + dot(xs[i], Yd(v[i]), "f1", k === "one" ? 5.5 : 4); }
    return [280, s + mark(mean, "f4") + HERE.map((h) => dot(xs[h], Yd(LINE[h]), "ink", 4)).join("")]; });
  const go = choose(box, [["mean", "Only the best guess"], ["one", "One possible sea floor"], ["many", "Eight of them"]], "one", (q) => { k = q; draw(); }); button(make("div", box, "group"), "Draw again", () => { seed += 8; if (k === "mean") k = "one"; draw(); });
  key(box, [["ink", "the six readings on this line", "dot"], ["f4", "the best guess, with two error bars"], ["f1", "possible sea floors"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const m = mean[low(mean)]; say(out, "The big dots are the shallowest places. On the best guess it is ", [sh(m)], " deep", ...(k === "one" ? [", and on this sea floor ", [sh(Math.min(...A.one(seed).f) + LEVEL)]] : []), ". The average over 400 possible sea floors is ", [sh(average())], "."); }; go();
}

// ---- the rule, one step at a time (exact)
function rule(box, alt) {
  let step = 0, seed = 5; const A = along(), WORDS = ["1. Draw", "2. Pretend to measure", "3. The miss", "4. Spread it out", "5. Add it"];
  const p = plot(make("div", box), alt, (W) => {
    const r = A.one(seed), f = section(W, 290, -1700, 1700, [-1500, -1000, -500, 0, 500, 1000, 1500], "deeper (up) or shallower (down) than the mean, m"), xs = KM.map(f.X), q = (v) => f.Y(clamp(v, -1700, 1700)); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(220)}" y1="${q(0)}" y2="${q(0)}" stroke="var(--muted)" stroke-dasharray="2 4"/>`;
    s += line(path(xs, r.f0.map(q)), "f2", step === 4 ? 1.3 : 2.4, step === 4 ? 'opacity="0.45"' : "");
    if (step >= 3) s += line(path(xs, r.fixed.map(q)), "f3", step === 4 ? 1.3 : 2.4, step === 4 ? 'opacity="0.6"' : "");
    if (step === 2) s += HERE.map((h, i) => `<line x1="${xs[h]}" x2="${xs[h]}" y1="${q(r.y0[i])}" y2="${q(A.y[i])}" stroke="var(--f3)" stroke-width="3"/>`).join("");
    if (step === 3) s += HERE.map((h, i) => dot(xs[h], q(r.miss[i]), "f3", 4.5)).join("");
    if (step === 4) s += line(path(xs, r.f.map(q)), "f1", 2.6);
    if (step >= 1 && step <= 2) s += HERE.map((h, i) => dot(xs[h], q(r.y0[i]), "f2", 5)).join("");
    if (step === 2 || step === 4) s += HERE.map((h, i) => dot(xs[h], q(A.y[i]), "ink", 4.5)).join("");
    return [290, s]; });
  const g = spaced(box), all = WORDS.map((w, i) => button(g, w, () => { step = i; draw(); })); button(spaced(box), "Another draw", () => { seed++; draw(); });
  key(box, [["f2", "the draw, and what we would measure on it"], ["ink", "the real readings", "dot"], ["f3", "the miss, and its correction"], ["f1", "a possible sea floor"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { all.forEach((b, i) => b.setAttribute("aria-pressed", i === step)); p.redraw(); const r = A.one(seed), rms = (v) => Math.sqrt(v.reduce((s, u) => s + u * u, 0) / v.length); say(out, ...[["A sea floor from the prior. It has the right roughness, but it has never heard of our ships."], ["Send the same ships over it, with the same noise. This gives six ", ["pretend readings"], "."], ["The real readings minus the pretend ones. The typical miss is ", [metres(rms(r.miss))], "."], ["The best guess for a sea floor whose readings are the misses. It fades to zero far from the ships."], ["The draw plus the correction. It now passes the real readings within ", [metres(rms(HERE.map((h, i) => r.f[h] - A.y[i])))], ", and between them it keeps its own roughness."]][step]); }; draw();
}

// ---- pairs of a reading and a depth nearby (exact)
function pairs(box, alt) {
  let k = "all"; const tools = make("div", box, "tools"), far = slider(tools, "Distance to the ship", 0, 30, 1, 5, (v) => `${v} km`), got = slider(tools, "What the ship measured", -800, 800, 20, 400, (v) => `${num(v, 0)} m`), z = dice(3), Z = range(1, 400, 1).map(() => [z(), z()]), NEAR = 60;
  const now = () => { const c = SIZE * SIZE * matern(far.value), v = SIZE * SIZE + NOISE * NOISE, g = c / v, left = Math.sqrt(SIZE * SIZE - c * g); return { g, left, pts: Z.map(([a, b]) => [Math.sqrt(v) * a, g * Math.sqrt(v) * a + left * b]) }; };
  const p = plot(make("div", box), alt, (W) => { const { g, pts } = now(), y = got.value, H = 330, f = frame(W, H, [-1300, 1300], [-1300, 1300], { yticks: [-1000, 0, 1000], xticks: [[-1000, "−1000"], [0, "0"], [1000, "1000"]], x: "reading of the ship, m from the mean", y: "depth at our place, m from the mean", left: 48 }), q = (v) => f.Y(clamp(v, -1300, 1300)), qx = (v) => f.X(clamp(v, -1300, 1300)); let s = f.s + `<line x1="${f.X(y)}" x2="${f.X(y)}" y1="18" y2="${H - 34}" stroke="var(--ink)" stroke-width="1.5"/>`;
    if (k === "keep") s += `<rect x="${qx(y - NEAR)}" y="18" width="${qx(y + NEAR) - qx(y - NEAR)}" height="${H - 52}" fill="var(--f3)" opacity="0.15"/>`;
    for (const [i, [a, b]] of pts.entries()) { const hit = Math.abs(a - y) < NEAR; if (k === "slide") { if (i % 16 === 0) s += `<line x1="${qx(a)}" y1="${q(b)}" x2="${f.X(y)}" y2="${q(b + g * (y - a))}" stroke="var(--f2)" opacity="0.45"/>` + dot(qx(a), q(b), "f2", 2.6); s += dot(f.X(y), q(b + g * (y - a)), "f1", 2.6); } else s += `<g opacity="${k === "keep" && !hit ? 0.22 : 0.85}">${dot(qx(a), q(b), k === "keep" && hit ? "f3" : "f2", 2.8)}</g>`; } return [H, s]; });
  const go = choose(box, [["all", "400 draws"], ["keep", "Keep the ones that fit"], ["slide", "Slide them all"]], "all", (q) => { k = q; draw(); }); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const stat = (v) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return [m, Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1))]; };
  const draw = () => { p.redraw(); const { g, left, pts } = now(), y = got.value, exact = [" The exact answer is ", [`${num(g * y, 0)} ± ${num(left, 0)} m`], "."]; if (k === "all") return say(out, "Each dot is one sea floor from the prior: what the ship would measure on it, and how deep our place would be.", ...exact); const v = k === "keep" ? pts.filter(([a]) => Math.abs(a - y) < NEAR).map((q) => q[1]) : pts.map(([a, b]) => b + g * (y - a)); if (v.length < 2) return say(out, "Only ", [`${v.length} of 400`], " draws fit the reading, so we can say nothing.", ...exact); const [m, sd] = stat(v); say(out, k === "keep" ? "Draws that fit: " : "Draws that we can use: ", [`${v.length} of 400`], ". They say ", [`${num(m, 0)} ± ${num(sd, 0)} m`], ".", ...exact); };
  for (const s of [far, got]) s.input.oninput = () => { s.put(); draw(); }; go();
}

// ---- a draw on the torus (exact)
function torus(box, alt) {
  let seed = 4, cut = false; const tools = make("div", box, "tools"), reach = slider(tools, "Reach", 5, 60, 5, 10, (v) => `${v} km`); let f;
  const p = plot(make("div", box), alt, (W) => { const w = Math.min(W, 400), h = (w * DY) / DX, u = w / T, s = (i) => (i + (cut ? T / 2 : 0)) % T; return [h, picture(0, 0, w, h, T, T, (i, j) => change(f[s(j) * T + s(i)])) + (cut ? line(`M${w / 2},0V${h}M0,${h / 2}H${w}`, "muted", 1.2, 'stroke-dasharray="4 5"') : `<rect x="1.5" y="${h - NY * u}" width="${NX * u}" height="${NY * u - 1.5}" fill="none" stroke="var(--ink)" stroke-width="3"/>` + text(NX * u + 8, h - 10, "our map", "start", "ink"))]; });
  const g = spaced(box), b = button(g, "Move the edges to the middle", () => { cut = !cut; b.setAttribute("aria-pressed", cut); p.redraw(); }); button(g, "Another draw", () => { seed++; draw(); });
  legend(box, "900 m shallower", "900 m deeper", (u) => change(1800 * u - 900)); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { const t0 = performance.now(); f = drawTorus(seed, waves(reach.value)); const t1 = performance.now(); p.redraw(); say(out, "65,536 depths at once, by three two-dimensional FFTs. Your browser took ", [`${count(Math.max(1, t1 - t0))} ms`], "."); }; reach.input.oninput = () => { reach.put(); draw(); }; themed(() => p.redraw()); draw();
}

// ---- the rule on the whole map (exact, with the settings of the page)
function maps(box, alt) {
  let seed = 21, k = "floor", now; const start = () => { const f0 = corner(drawTorus(seed, KEPT())), z = dice(seed + 1000), fixed = spread(Y.map((v, n) => v - f0[SEEN[n]] - NOISE * z())), floor = f0.map((v, i) => v + fixed[i] + LEVEL); now = { f0, fixed, floor, r: route(floor) }; }, guess = once(() => { const d = BEST().map((v) => v + LEVEL); return { d, r: route(d) }; });
  const p = plot(make("div", box), alt, (W) => { const b = chart(W); return [b.H, (k === "draw" ? paintMap(b, now.f0, change) : k === "fixed" ? paintMap(b, now.fixed, change) : paintMap(b, k === "best" ? guess().d : now.floor)) + (k === "floor" ? wayLine(b, now.r) : k === "best" ? wayLine(b, guess().r) : ships(b)) + lines(b)]; });
  const go = choose(box, [["draw", "The draw"], ["fixed", "The correction"], ["floor", "A possible sea floor"], ["best", "The best guess"]], "floor", (q) => { k = q; draw(); }); button(make("div", box, "group"), "Another draw", () => { seed++; start(); if (k === "best") k = "floor"; go2(); }); const go2 = () => { box.querySelectorAll("button[aria-pressed]").forEach((b) => b.setAttribute("aria-pressed", b.textContent === { draw: "The draw", fixed: "The correction", floor: "A possible sea floor", best: "The best guess" }[k])); draw(); };
  const deep = depthKey(box), diff = legend(box, "900 m shallower", "900 m deeper", (u) => change(1800 * u - 900)), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { const d = k === "draw" || k === "fixed"; deep.style.display = d ? "none" : ""; diff.style.display = d ? "" : "none"; p.redraw(); say(out, ...(k === "draw" ? ["A sea floor from the prior. The orange lines are the six crossings, which it knows nothing about."] : k === "fixed" ? ["What we add so that the draw agrees with the ships. It is smooth, and it fades between the lines."] : ["The deepest route from the first crossing to the last one. Its sill is ", [metres((k === "best" ? guess().r : now.r).depth)], " deep", k === "best" ? ". There is only one best guess, so there is only one answer." : ". Draw again, and the route and the sill move."])); }; themed(() => p.redraw()); start(); go();
}


// ---- the sills of 1,000 possible sea floors (from fit.py)
const middle = (v) => (v[Math.floor((v.length - 1) / 2)] + v[Math.ceil((v.length - 1) / 2)]) / 2, thousands = (list) => list.map((v) => [v, count(v)]);
function histogram(box, alt) {
  let k = "sills"; const STEP = 25, all = [...DATA.sills, ...DATA.alone, DATA.truth, DATA.guess], low = Math.floor((Math.min(...all) - 20) / 100) * 100, high = Math.ceil((Math.max(...all) + 20) / 100) * 100;
  const tools = make("div", box, "tools"), ask = slider(tools, "Deeper than", low, high, STEP, 4800, metres), bins = range(low, high - STEP, STEP);
  const p = plot(make("div", box), alt, (W) => {
    const tall = bins.map((b) => DATA[k].filter((v) => v >= b && v < b + STEP).length), top = Math.max(...tall) * 1.12, wide = high - low, jump = [50, 100, 200, 500].find((d) => wide / d <= W / 75), f = frame(W, 250, [low, high], [0, top], { yticks: [0, 50, 100, 150, 200, 300, 400].filter((v) => v < top && (top < 220 || v % 100 === 0)), xticks: thousands(range(Math.ceil(low / jump) * jump, high, jump)), x: "depth of the sill, m", y: "possible sea floors in each 25 m" });
    const mark = (v, col, dash = "") => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="18" y2="216" stroke="var(--${col})" stroke-width="2.4" ${dash}/>`;
    return [250, f.s + bins.map((v, i) => (tall[i] ? `<rect x="${f.X(v) + 0.5}" y="${f.Y(tall[i])}" width="${Math.max(1, f.X(v + STEP) - f.X(v) - 1)}" height="${f.Y(0) - f.Y(tall[i])}" fill="var(--f1)" opacity="${v >= ask.value ? 0.85 : 0.3}"/>` : "")).join("") + mark(DATA.guess, "f4") + mark(DATA.truth, "ink", 'stroke-dasharray="6 4"')];
  });
  const go = choose(box, [["sills", "Whole sea floors"], ["alone", "Each place on its own"]], "sills", (q) => { k = q; draw(); });
  key(box, [["f1", "1,000 possible sea floors", "dot"], ["f4", "the sill of the best guess"], ["ink", "the real sill (dashed)"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, "Sea floors with a sill deeper than this: ", [`${num((100 * DATA[k].filter((v) => v >= ask.value).length) / DATA[k].length, 1)} %`], ". The one in the middle has its sill at ", [metres(middle(DATA[k]))], "."); }; ask.input.oninput = () => { ask.put(); draw(); }; go();
}

// ---- where the sill is, on each of them
function where(box, alt) {
  const real = route(REAL), total = DATA.places.reduce((s, q) => s + q[2], 0);
  const p = plot(make("div", box), alt, (W) => { const b = chart(W); return [b.H, `<g opacity="0.45">${paintMap(b, REAL)}</g>` + ships(b) + DATA.places.map(([j, i, n]) => `<circle cx="${b.X(i)}" cy="${b.Y(j)}" r="${(2 * Math.sqrt(n)).toFixed(1)}" fill="#c2187f" opacity="0.55"/>`).join("") + `<circle cx="${b.at(real.sill)[0]}" cy="${b.at(real.sill)[1]}" r="8" fill="none" stroke="var(--ink)" stroke-width="3"/>` + lines(b)]; });
  const east = DATA.places.filter((q) => q[1] >= NX / 2).reduce((s, q) => s + q[2], 0), near = DATA.places.filter(([j, i]) => Math.hypot(DY * (j - Math.floor(real.sill / NX)), DX * (i - (real.sill % NX))) <= 20).reduce((s, q) => s + q[2], 0);
  const out = make("div", box, "say"); say(out, "Pink: where the sill is on 1,000 possible sea floors, the larger the more often. Ring: the real one. It is in the eastern half on ", [`${num((100 * east) / total, 0)} %`], " of them, and within 20 km of the real place on ", [`${num((100 * near) / total, 0)} %`], "."); themed(() => p.redraw());
}

// ---- 57 other pieces of the ocean (from boxes.py): west, south, real, best guess, then low, middle and high of each way
function trust(box, alt) {
  let k = 4, pick = 0; const B = DATA.boxes, n = B.length, off = (b, v) => clamp(b[v] - b[2], -1200, 1200);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 300, [-0.5, n - 0.5], [-1200, 1200], { yticks: [-1000, 0, 1000], xticks: [[0, "shallowest"], [n - 4, "deepest"]], x: "piece of the ocean, by the depth of its sill", y: "m deeper than the real sill (up), or shallower (down)", left: 48 }); return [300, f.s + `<rect x="${f.X(pick - 0.5)}" y="18" width="${f.X(1) - f.X(0)}" height="248" fill="var(--muted)" opacity="0.15"/>` + B.map((b, i) => { const hit = b[k] <= b[2] && b[2] <= b[k + 2]; return `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${f.Y(off(b, k))}" y2="${f.Y(off(b, k + 2))}" stroke="var(--${hit ? "f3" : "f1"})" stroke-width="${Math.min(6, (f.X(1) - f.X(0)) * 0.7)}" opacity="0.6"/>` + (k === 4 ? dot(f.X(i), f.Y(off(b, 3)), "f4", 2.6) : ""); }).join("") + `<line x1="${f.X(-0.5)}" x2="${f.X(n - 0.5)}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)" stroke-width="1.6"/>`]; });
  const go = choose(box, [["4", "Whole sea floors"], ["7", "Each place on its own"]], "4", (q) => { k = +q; p.redraw(); tell(); });
  key(box, [["f3", "95 % of the possible sills, real one inside", "band"], ["f1", "real one outside", "band"], ["f4", "the best guess", "dot"], ["ink", "the real sill"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const deg = (v, plus, minus) => `${num(Math.abs(v), 1)}° ${v < 0 ? minus : plus}`, tell = () => { const b = B[pick]; say(out, "The real sill is inside for ", [`${B.filter((q) => q[k] <= q[2] && q[2] <= q[k + 2]).length} of ${n}`], `. Marked: the box at ${deg(b[1] + 1, "N", "S")}, ${deg(b[0] + 0.8, "E", "W")}, real sill `, [metres(b[2])], `, possible sills ${count(b[k])} to ${metres(b[k + 2])}. Tap another one.`); };
  hover(p.svg, (x) => { const L = 48, i = clamp(Math.floor(((x - L) / (p.svg.clientWidth - L - 6)) * n), 0, n - 1); if (i !== pick) { pick = i; p.redraw(); tell(); } }, () => {}); go();
}
const FIGURES = { data, best, rule, pairs, torus, maps, histogram, where, trust };
