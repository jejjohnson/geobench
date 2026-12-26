// The figures of the page on priors made of waves. `DATA` is written by draw.py.
// ---- the North Pacific, 180 to 120° W, 22 to 60° N; size, reach and noise are the first guesses
const [WEST, EAST, SOUTH, NORTH] = [-180, -120, 22, 60], MEAN = DATA.mean, RAD = Math.PI / 180, SIZE = 12, REACH = 1100, NOISE = 1;
const LAT = Float32Array.from(unpack(DATA.lat, Uint16Array), (v) => v / 1000 + 22), LON = Float32Array.from(unpack(DATA.lon, Uint16Array), (v) => v / 1000 - 180), HPA = Float32Array.from(unpack(DATA.p, Uint16Array), (v) => v / 10 + 900), WHEN = unpack(DATA.h, Uint8Array);
const hex = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16)); };
const mix = (a, b, t) => a.map((v, k) => Math.round(v + (b[k] - v) * clamp(t, 0, 1)));
const tint = (v) => mix(hex("paper"), hex(v < 0 ? "f4" : "f1"), 0.1 + 0.9 * Math.min(1, Math.abs(v)));   // −1 blue, 0 pale, 1 orange
const ofHpa = (p) => tint(p < MEAN ? (p - MEAN) / 45 : (p - MEAN) / 25), rgb = (c) => `rgb(${c})`;
const onTheme = (act) => new MutationObserver(act).observe(document.documentElement, { attributeFilter: ["class", "data-theme"] });
function scale(parent, low, high, colour) { const g = make("div", parent, "line"); g.style.cssText = "display:flex;gap:0.5rem;align-items:center;margin:0.3rem 0"; make("span", g, "", low); const c = make("span", g); c.style.cssText = "flex:0 1 9rem;height:9px;border-radius:2px"; const paint = () => (c.style.background = `linear-gradient(90deg, ${range(0, 12, 1).map((k) => rgb(colour(k / 12))).join(",")})`); paint(); onTheme(paint); make("span", g, "", high); }
const hpaScale = (box) => scale(box, "965 hPa", "1035 hPa", (t) => ofHpa(965 + 70 * t));
function canvas(parent, alt, ratio, paint) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const H = W * ratio, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); paint(g, W, H); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw };
}
const RATIO = (NORTH - SOUTH) / ((EAST - WEST) * Math.cos(41 * RAD));
const spot = (g, x, y, r, colour, ring) => { g.fillStyle = colour; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); if (ring) { g.strokeStyle = ring; g.lineWidth = 1; g.stroke(); } };
const seaMap = (parent, alt, paint, under) => canvas(parent, alt, RATIO, (g, W, H) => {
  const X = (l) => ((l - WEST) / (EAST - WEST)) * W, Y = (l) => ((NORTH - l) / (NORTH - SOUTH)) * H;
  g.fillStyle = rgb(mix(hex("paper"), hex("muted"), 0.08)); g.fillRect(0, 0, W, H); if (under) paint(g, X, Y, W);
  g.fillStyle = rgb(mix(hex("paper"), hex("muted"), 0.4)); for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(X(r[i]), Y(r[i + 1])); g.closePath(); g.fill(); }
  if (!under) paint(g, X, Y, W);
  g.fillStyle = ink("ink"); g.font = `${W < 330 ? 11 : 12}px ui-sans-serif, system-ui, sans-serif`; if (W > 250) { g.textAlign = "center"; g.fillText("Alaska", X(-153), Y(58.9)); g.textAlign = "right"; g.fillText("Canada", X(-120.4), Y(54)); g.textAlign = "center"; g.fillText("Hawaii", X(-160.5), Y(23.4)); }
});
function contours(g, z, nx, ny, w, h, levels) {   // lines of equal value through the centres of the cells
  const P = [[0, 0], [1, 0], [1, 1], [0, 1]]; g.strokeStyle = ink("ink"); g.lineWidth = 1; g.globalAlpha = 0.6; g.beginPath();
  for (const level of levels) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const c = P.map(([a, b]) => z[(j + b) * nx + i + a] - level), ends = [];
    for (let e = 0; e < 4; e++) { const u = c[e], v = c[(e + 1) % 4]; if (u > 0 !== v > 0) { const t = u / (u - v), a = P[e], b = P[(e + 1) % 4]; ends.push([(i + 0.5 + a[0] + t * (b[0] - a[0])) * w, (j + 0.5 + a[1] + t * (b[1] - a[1])) * h]); } }
    for (let e = 0; e + 1 < ends.length; e += 2) { g.moveTo(...ends[e]); g.lineTo(...ends[e + 1]); }
  }
  g.stroke(); g.globalAlpha = 1;
}
const day = (h) => `${20 + Math.floor(h / 24)} October, ${String(h % 24).padStart(2, "0")}:00 UTC`;
function data(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "Time", 0, 188, 4, 52, day);
  const m = seaMap(make("div", box), alt, (g, X, Y, W) => { for (let i = 0; i < HPA.length; i++) if (WHEN[i] === t.value) spot(g, X(LON[i]), Y(LAT[i]), W < 400 ? 3 : 4.5, rgb(ofHpa(HPA[i])), rgb(mix(hex("paper"), hex("ink"), 0.35))); const [a, o] = DATA.low[t.value / 4]; g.strokeStyle = ink("ink"); g.lineWidth = 2; g.beginPath(); g.arc(X(o), Y(a), 10, 0, 7); g.stroke(); });
  hpaScale(box); const out = make("div", box, "say");
  const draw = () => { m.redraw(); let n = 0; for (const h of WHEN) n += h === t.value; const [a, o, p] = DATA.low[t.value / 4]; say(out, [count(n)], " readings in this hour. The lowest one (circle) is ", [num(p) + " hPa"], ` at ${num(a)}° N, ${num(-o)}° W.`); };
  t.input.oninput = () => { t.put(); draw(); }; draw();
}

// ---- kernels and waves, in lengthscales
const S5 = Math.sqrt(5), KIND = { rbf: { say: "smoother", k: (r) => Math.exp((-r * r) / 2) }, m52: { say: "ours", k: (r) => (1 + S5 * r + (5 * r * r) / 3) * Math.exp(-S5 * r), nu: 2.5 }, m12: { say: "rough", k: (r) => Math.exp(-r), nu: 0.5 } };
const KINDS = [["rbf", "Smoother (squared exponential)"], ["m52", "Ours (Matérn-5/2)"], ["m12", "Rough (Matérn-1/2)"]];
// the spectral density in D dimensions, for a size of one; w2 is the squared frequency
const density = (kind, D, w2) => { const nu = KIND[kind].nu; if (!nu) return (2 * Math.PI) ** (D / 2) * Math.exp(-w2 / 2); const G = { 0.5: Math.sqrt(Math.PI), 2.5: 0.75 * Math.sqrt(Math.PI), 1: 1, 1.5: Math.sqrt(Math.PI) / 2, 3: 2, 3.5: 1.875 * Math.sqrt(Math.PI) }; return ((2 ** D * Math.PI ** (D / 2) * G[nu + D / 2] * (2 * nu) ** nu) / G[nu]) * (2 * nu + w2) ** (-nu - D / 2); };
const dice = (seed) => { let a = seed, spare = null; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => { if (spare !== null) { const v = spare; spare = null; return v; } const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); spare = r * Math.sin(p); return r * Math.cos(p); }; };
function drawn(kind, F, seed) { const z = dice(seed), out = [], nu = KIND[kind].nu; for (let j = 0; j < F / 2; j++) { const a = z(), b = z(); let c = 1; if (nu) { let s = 0; for (let q = 0; q < 2 * nu; q++) s += z() ** 2; c = 1 / Math.sqrt(s / (2 * nu)); } out.push([a * c, b * c]); } return out; }
const BOXED = [4.1, 4.1];   // half-widths of the box, in lengthscales
const fixedAt = (kind, m, L = BOXED) => { const out = []; for (let i = 1; i <= m; i++) for (let j = 1; j <= m; j++) { const a = (i * Math.PI) / (2 * L[0]), b = (j * Math.PI) / (2 * L[1]); out.push([a, b, Math.sqrt(density(kind, 2, a * a + b * b) / (L[0] * L[1]))]); } return out; };
const uRandom = (W) => { const s = 1 / Math.sqrt(W.length); return (x, y) => { const o = new Float64Array(2 * W.length); W.forEach((w, j) => { const a = w[0] * x + w[1] * y; o[2 * j] = s * Math.cos(a); o[2 * j + 1] = s * Math.sin(a); }); return o; }; };
const uFixed = (M, L = BOXED) => (x, y) => Float64Array.from(M, (w) => w[2] * Math.sin(w[0] * (x + L[0])) * Math.sin(w[1] * (y + L[1])));
const flat = (lat, lon) => { const p = lat * RAD, q = (lon + 150) * RAD, c = 41 * RAD, k = (6371 / REACH) * Math.sqrt(2 / (1 + Math.sin(c) * Math.sin(p) + Math.cos(c) * Math.cos(p) * Math.cos(q))); return [k * Math.cos(p) * Math.sin(q), k * (Math.cos(c) * Math.sin(p) - Math.sin(c) * Math.cos(p) * Math.cos(q))]; };
const inner = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function waves(box, alt) {
  let how = "random", seed = 3; const tools = make("div", box, "tools"), n = slider(tools, "Features", 2, 11, 1, 5, () => ""), row = make("div", box, "row"), left = make("div", row), right = make("div", row);
  make("b", left, "", "Which waves"); make("b", right, "", "One field that they make"); const list = () => (how === "random" ? drawn("m52", 2 * n.value ** 2, seed) : fixedAt("m52", n.value));
  const size = () => (how === "random" ? 2 * n.value ** 2 : n.value ** 2);
  const p = plot(left, alt, (W) => { const H = W * 0.86, R = 5.2, X = (v) => W / 2 + (v / R) * (W / 2), Y = (v) => H / 2 - (v / R) * (W / 2); let names = "", s = `<line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="var(--rule)"/><line x1="${W / 2}" x2="${W / 2}" y1="0" y2="${H}" stroke="var(--rule)"/>`;
    for (const km of [5000, 2500, 1500]) { const r = ((2 * Math.PI * REACH) / km / R) * (W / 2); s += `<circle cx="${W / 2}" cy="${H / 2}" r="${r}" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>`; names += `<g style="paint-order:stroke" stroke="var(--paper)" stroke-width="3">${text(W / 2 + 4, H / 2 - r - 3, count(km) + " km", "start")}</g>`; }
    const L = list(), top = how === "random" ? 1 : L[0][2]; for (const w of L) for (const [a, b] of how === "random" ? [[1, 1], [-1, -1]] : [[1, 1], [-1, -1], [1, -1], [-1, 1]]) if (Math.abs(w[0]) < R && Math.abs(Y(w[1]) - H / 2) < H / 2) s += dot(X(a * w[0]), Y(b * w[1]), how === "random" ? "f1" : "f4", how === "random" ? 3 : Math.max(1, 6.5 * Math.sqrt(w[2] / top))); return [H, s + names]; });
  const f = canvas(right, "A field made of these waves", 0.72, (g, W, H) => { const U = (how === "random" ? uRandom : uFixed)(list()), z = dice(seed + 77), a = Float64Array.from({ length: size() }, z), nx = 48, ny = 34; for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { g.fillStyle = rgb(tint(inner(a, U(((i + 0.5) / nx - 0.5) * 5.5, (0.5 - (j + 0.5) / ny) * 4)) / 2)); g.fillRect((i * W) / nx, (j * H) / ny, W / nx + 0.6, H / ny + 0.6); } });
  scale(right, "−24 hPa", "+24 hPa", (t) => tint(2 * t - 1)); const go = choose(box, [["random", "Random waves"], ["fixed", "Fixed waves"]], "random", (k) => { how = k; draw(); }); button(box.querySelector(".group:last-of-type") || box, "Roll again", () => { seed++; draw(); }); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { say(n.input.previousSibling, "Features ", [count(size())]); p.redraw(); f.redraw(); say(out, ...(how === "random" ? [[count(size() / 2)], " waves, each one as a cosine and a sine. Most of them fall where the kernel has its variance, and some leave a hole. Roll again, and the holes are somewhere else."] : [[`${n.value} × ${n.value}`], " waves on a lattice, always the same ones. A large dot is a wave with a large weight. Rolling again changes the field, but not the waves."])); };
  n.input.oninput = () => draw(); go();
}

const FS = [16, 36, 64, 121, 256, 484, 1024, 2025];
function gap(box, alt) {
  let kind = "m52", seed = 10; const tools = make("div", box, "tools"), n = slider(tools, "Features", 0, 7, 1, 3, (v) => count(FS[v])), row = make("div", box, "row"), draws = () => range(0, 4, 1).map((q) => drawn(kind, 2 * Math.round(FS[n.value] / 2), seed * 10 + q)), xs = range(0, 60, 1).map((v) => v * 83.33); let off = [0, 0];
  const panel = (name, how) => { const d = make("div", row); make("b", d, "", name); return plot(d, alt, (W) => { const H = 220, f = frame(W, H, [0, 5000], [-60, 160], { yticks: [0, 50, 100, 144], x: "distance, km", y: "covariance, hPa²" }), k = xs.map((x) => 144 * KIND[kind].k(x / REACH)); let s = f.s, worst = 0;
    const lines = how === "random" ? draws().map((L) => xs.map((x) => { let v = 0; for (const w of L) v += Math.cos((w[0] * x) / REACH); return (144 * v) / L.length; })) : [(() => { const U = uFixed(fixedAt(kind, Math.round(Math.sqrt(FS[n.value])))), a = U(-2, 0); return xs.map((x) => 144 * inner(a, U(-2 + x / REACH, 0))); })()];
    s += line(path(xs.map(f.X), k.map(f.Y)), "ink", 5, 'opacity="0.25"'); for (const l of lines) { l.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - k[i])))); s += line(path(xs.map(f.X), l.map((v) => f.Y(clamp(v, -60, 160)))), how === "random" ? "f1" : "f4", how === "random" ? 1.3 : 2.2); } off[how === "random" ? 0 : 1] = worst; return [H, s]; }); };
  const a = panel("Random waves, five rolls", "random"), b = panel("Fixed waves", "fixed"); key(box, [["ink", "the kernel we meant", "band"], ["f1", "random"], ["f4", "fixed"]]);
  const go = choose(box, KINDS, "m52", (k) => { kind = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { a.redraw(); b.redraw(); say(out, "Largest gap: ", [num(off[0]) + " hPa²"], " for the random waves (worst of five rolls), ", [num(off[1]) + " hPa²"], " for the fixed ones. The kernel starts at 144 hPa²."); };
  n.input.oninput = () => { n.put(); draw(); }; go();
}

function edge(box, alt) {
  const H1 = 2.754, tools = make("div", box, "tools"), c = slider(tools, "Width of the box, compared with the data", 1, 3, 0.05, 1, (v) => num(v, 2)), m = slider(tools, "Waves", 2, 40, 1, 11, (v) => v), xs = range(-100, 100, 1).map((v) => (v / 100) * H1);
  const spread = (x) => { const L = c.value * H1; let s = 0; for (let j = 1; j <= m.value; j++) { const w = (j * Math.PI) / (2 * L); s += (density("m52", 1, w * w) * Math.sin(w * (x + L)) ** 2) / L; } return 12 * Math.sqrt(s); };
  const p = plot(make("div", box), alt, (W) => { const H = 230, f = frame(W, H, [-9100, 9100], [0, 16], { yticks: [0, 4, 8, 12, 16], x: "km from the centre, west to east", y: "size of the prior, hPa" }), L = c.value * H1 * REACH, h = H1 * REACH; let s = f.s + `<rect x="${f.X(-h)}" y="${f.T}" width="${f.X(h) - f.X(-h)}" height="${H - f.B - f.T}" fill="var(--muted)" opacity="0.1"/>` + text(f.X(0), f.T + 12, "the data"); for (const v of [-L, L]) s += `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--f4)" stroke-width="2" stroke-dasharray="4 3"/>`; s += line(`M${f.X(-9100)},${f.Y(12)}H${f.X(9100)}`, "ink", 5, 'opacity="0.25"'); const all = range(-100, 100, 1).map((v) => (v / 100) * c.value * H1); return [H, s + line(path(all.map((x) => f.X(x * REACH)), all.map((x) => f.Y(spread(x)))), "f4", 2.4)]; });
  key(box, [["ink", "the prior we meant, 12 hPa everywhere", "band"], ["f4", "the prior made of waves, and the walls of its box"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); let low = 99; for (const x of xs) low = Math.min(low, spread(x)); const need = Math.round(2.65 * c.value * H1); say(out, "Inside the data the prior is at least ", [num(low) + " hPa"], ` instead of 12. For a box of this width the rule asks for `, [need], c.value < 1.49 ? " waves, but it also asks for a box that is at least 1.49 times as wide as the data." : " waves."); };
  for (const q of [c, m]) q.input.oninput = () => { q.put(); draw(); }; draw();
}

// ---- one hour, solved exactly and with waves
function factor(A, n) { for (let j = 0; j < n; j++) { for (let k = 0; k <= j; k++) { let s = A[j * n + k]; for (let q = 0; q < k; q++) s -= A[j * n + q] * A[k * n + q]; A[j * n + k] = j === k ? Math.sqrt(s) : s / A[k * n + k]; } } return A; }
const forward = (L, n, b) => { const x = Float64Array.from(b); for (let i = 0; i < n; i++) { let s = x[i]; for (let q = 0; q < i; q++) s -= L[i * n + q] * x[q]; x[i] = s / L[i * n + i]; } return x; };
const back = (L, n, b) => { const x = Float64Array.from(b); for (let i = n - 1; i >= 0; i--) { x[i] /= L[i * n + i]; for (let q = 0; q < i; q++) x[q] -= L[i * n + q] * x[i]; } return x; };
const NX = 40, NY = 26; let GRID, HOUR, TRUTH;
function setUp() { if (GRID) return; HOUR = DATA.hour.map(([a, o, p]) => [...flat(a, o), p - MEAN]); GRID = []; for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) GRID.push(flat(NORTH - ((j + 0.5) / NY) * (NORTH - SOUTH), WEST + ((i + 0.5) / NX) * (EAST - WEST))); const k = (a, b) => 144 * KIND.m52.k(Math.hypot(a[0] - b[0], a[1] - b[1])); TRUTH = solved((i, j) => k(HOUR[i], HOUR[j]), (g) => HOUR.map((h) => k(GRID[g], h)), () => 144); }
function solved(between, toward, prior) { const n = HOUR.length, A = new Float64Array(n * n); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) A[i * n + j] = between(i, j) + (i === j ? NOISE ** 2 : 0); factor(A, n); const v = back(A, n, forward(A, n, HOUR.map((h) => h[2]))), mean = new Float64Array(GRID.length); let bar = 0, q = 0; for (let g = 0; g < GRID.length; g++) { const k = toward(g); mean[g] = inner(k, v); if (g % 7 === 0) { const c = forward(A, n, k); bar += Math.sqrt(Math.max(0, prior(g) - inner(c, c))); q++; } } return { mean, bar: bar / q }; }
function patch(box, alt) {
  setUp(); let how = "random", seed = 5, now = TRUTH, last = ""; const tools = make("div", box, "tools"), n = slider(tools, "Features", 0, 6, 1, 3, (v) => count(FS[v])), row = make("div", box, "row"), maps = [];
  const cells = (g, X, Y, z) => { const w = X(WEST + 60 / NX), h = Y(NORTH - 38 / NY); z.forEach((v, q) => { g.fillStyle = rgb(ofHpa(MEAN + v)); g.fillRect((q % NX) * w, Math.floor(q / NX) * h, w + 0.6, h + 0.6); }); contours(g, z.map((v) => v + MEAN), NX, NY, w, h, [960, 970, 980, 990, 1000, 1010, 1020]); for (const [a, o] of DATA.hour) spot(g, X(o), Y(a), 1.3, ink("ink")); };
  for (const [name, z] of [["With the kernel we meant", () => TRUTH.mean], ["With waves", () => now.mean]]) { const d = make("div", row); make("b", d, "", name); maps.push(seaMap(d, alt, (g, X, Y) => cells(g, X, Y, z()), true)); }
  hpaScale(box); const go = choose(box, [["random", "Random waves"], ["fixed", "Fixed waves"]], "random", (k) => { how = k; draw(); }); button(box.querySelector(".group:last-of-type") || box, "Roll again", () => { seed++; draw(); }); const out = make("div", box, "say"); out.style.minHeight = "4em";
  const draw = () => { const id = `${how} ${n.value} ${how === "random" ? seed : ""}`; if (id !== last) { last = id; const F = FS[n.value], U = how === "random" ? uRandom(drawn("m52", 2 * Math.round(F / 2), seed)) : uFixed(fixedAt("m52", Math.sqrt(F))), R = HOUR.map((h) => U(h[0], h[1])), G = GRID.map((g) => U(g[0], g[1])); now = solved((i, j) => 144 * inner(R[i], R[j]), (g) => R.map((r) => 144 * inner(G[g], r)), (g) => 144 * inner(G[g], G[g])); }
    maps[1].redraw(); let s = 0; now.mean.forEach((v, i) => (s += (v - TRUTH.mean[i]) ** 2)); say(out, "The map is off by ", [num(Math.sqrt(s / GRID.length)) + " hPa"], " (root mean square). It claims an error bar of ", [num(now.bar, 2) + " hPa"], ", and the kernel we meant says ", [num(TRUTH.bar, 2) + " hPa"], "."); };
  n.input.oninput = () => { n.put(); draw(); }; go();
}

const lg = Math.log10, SUP = (k) => "10" + String(k).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
function logs(W, H, [x0, x1], [y0, y1], o) { const f = frame(W, H, [x0, x1], [y0, y1], { top: 26, ...o, yticks: [], xticks: o.xt.map((v) => [lg(v), count(v)]) }); for (let k = Math.ceil(y0); k <= y1; k += o.step || 1) f.s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k)}" y2="${f.Y(k)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, k >= -1 && k <= 2 ? String(10 ** k) : SUP(k), "end"); return f; }
function errors(box, alt) {
  let kind = "m52"; const row = make("div", box, "row"), panel = (name, col, span, y) => { const d = make("div", row); make("b", d, "", name); return plot(d, alt, (W) => { const H = 230, f = logs(W, H, [lg(7), lg(5000)], span, { xt: W < 260 ? [10, 100, 1000] : [10, 30, 100, 300, 1000, 4000], x: "features", y }); let s = f.s; for (const [how, c] of [["random", "f1"], ["fixed", "f4"]]) { const q = DATA.err[kind][how].filter((v) => lg(v[col]) >= span[0] - 0.01), xs = q.map((v) => f.X(lg(v[0]))), ys = q.map((v) => f.Y(lg(v[col]))); s += line(path(xs, ys), c, 2.2) + xs.map((x, i) => dot(x, ys[i], c)).join(""); } return [H, s]; }); };
  const a = panel("What the prior loses", 1, [-2, 4], "nats"), b = panel("What the map loses", 2, [-2, 1.2], "hPa"); key(box, [["f1", "random, mean of twenty rolls"], ["f4", "fixed"]]);
  const go = choose(box, KINDS, "m52", (k) => { kind = k; a.redraw(); b.redraw(); say(out, ...{ rbf: ["With this kernel ", ["121"], " fixed waves are already exact for every practical purpose. The random ones still lose a nat with 4,096."], m52: ["To lose less than 4 nats we need ", ["256"], " fixed waves. With 4,096 random ones we still lose 11."], m12: ["A rough field has variance at every wavelength, and nobody wins: with 1,024 features both lose more than ", ["100 nats"], "."] }[k]); }); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

function result(box, alt) {
  const [NY_, NX_] = DATA.week.shape, MAPS = unpack(DATA.week.mean, Uint8Array), BARS = unpack(DATA.week.sd, Uint8Array), tools = make("div", box, "tools"), t = slider(tools, "Time", 0, 188, 4, 52, day); let what = "mean";
  const most = 6, barColour = (v) => mix(hex("paper"), hex("f2"), v / most), at = () => (t.value / 4) * NY_ * NX_, hpa = (k) => 945 + 0.4 * MAPS[k], sd = (k) => BARS[k] / 40;
  const m = seaMap(make("div", box), alt, (g, X, Y) => {
    const w = X(WEST + 60 / NX_), h = Y(NORTH - 38 / NY_); for (let k = 0; k < NY_ * NX_; k++) { g.fillStyle = rgb(what === "mean" ? ofHpa(hpa(at() + k)) : barColour(sd(at() + k))); g.fillRect((k % NX_) * w, Math.floor(k / NX_) * h, w + 0.6, h + 0.6); }
    if (what === "mean") contours(g, Float32Array.from({ length: NY_ * NX_ }, (_, k) => hpa(at() + k)), NX_, NY_, w, h, range(950, 1035, 5));
    for (let i = 0; i < HPA.length; i++) if (WHEN[i] === t.value) spot(g, X(LON[i]), Y(LAT[i]), 1.5, ink("ink"));
  }, true);
  const scales = { mean: make("div", box), sd: make("div", box) }; hpaScale(scales.mean); scale(scales.sd, "0 hPa", most + " hPa or more", (v) => barColour(most * v));
  const go = choose(box, [["mean", "The pressure"], ["sd", "Its error bar"]], "mean", (k) => { what = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { m.redraw(); for (const k in scales) scales[k].style.display = k === what ? "" : "none"; let low = 0, bars = []; for (let k = 0; k < NY_ * NX_; k++) { if (MAPS[at() + k] < MAPS[at() + low]) low = k; bars.push(sd(at() + k)); } bars.sort((a, b) => a - b); say(out, "The deepest point of the map has ", [count(hpa(at() + low)) + " hPa"], `, at ${count(NORTH - ((Math.floor(low / NX_) + 0.5) * 38) / NY_)}° N, ${count(-WEST - (((low % NX_) + 0.5) * 60) / NX_)}° W. Half of the map has an error bar below `, [num(bars[bars.length >> 1]) + " hPa"], "."); };
  t.input.oninput = () => { t.put(); draw(); }; go();
}

function hidden(box, alt) {
  const S = DATA.hidden, tools = make("div", box, "tools"), which = slider(tools, "Barometer, from west to east", 1, S.length, 1, 1, (v) => `${v}: ${S[v - 1].place}`); let way = "fixed_small";
  const p = plot(make("div", box), alt, (W) => {
    const s = S[which.value - 1], y = s.measured, lo = Math.floor((Math.min(...y) - 6) / 10) * 10, hi = Math.ceil((Math.max(...y) + 6) / 10) * 10, H = 250, f = frame(W, H, [0, 192], [lo, hi], { left: 42, yticks: range(lo, hi, 10), xticks: (W < 420 ? [0, 2, 4, 6] : range(0, 7, 1)).map((d) => [24 * d + 12, `${20 + d} Oct`]), x: "October 2021", y: "pressure, hPa" }), [mean, sd] = s[way], X = s.hour.map(f.X), Y = (v) => f.Y(clamp(v, lo, hi));
    return [H, f.s + fill(area(X, mean.map((v, i) => Y(v - 1.96 * sd[i])), mean.map((v, i) => Y(v + 1.96 * sd[i]))), "f4", 0.25) + line(path(X, mean.map(Y)), "f4", 2) + X.map((x, i) => dot(x, f.Y(y[i]), "ink", 1.8)).join("")];
  });
  key(box, [["ink", "what it measured", "dot"], ["f4", "what the others say, with a 95 % bar", "band"]]);
  const go = choose(box, [["fixed_small", "2,420 fixed waves"], ["fixed_large", "8,704 fixed waves"], ["hours", "Each hour alone"]], "fixed_small", (k) => { way = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const s = S[which.value - 1], [mean, sd] = s[way]; let e = 0, n = 0; s.measured.forEach((v, i) => { e += (v - mean[i]) ** 2; n += Math.abs(v - mean[i]) < 1.96 * sd[i]; }); say(out, "Error ", [num(Math.sqrt(e / mean.length)) + " hPa"], ", and ", [count((100 * n) / mean.length) + " %"], " of the readings are inside the bar, over all hours of this barometer."); };
  which.input.oninput = () => { which.put(); draw(); }; go();
}

function cost(box, alt) {
  const row = make("div", box, "row"), J = slider(make("div", box, "tools"), "Waves", 200, 10000, 100, 2400, count); row.after(J.input.closest(".tools"));
  const panel = (name, span, y, curves, step) => { const d = make("div", row); make("b", d, "", name); return plot(d, alt, (W) => { const H = 230, xs = range(0, 40, 1).map((v) => 3 + v / 10), f = logs(W, H, [3, 7], span, { xt: W < 300 ? [1000, 1e5] : [1000, 1e4, 1e5, 1e6], x: "readings", y, step }); let s = f.s + `<line x1="${f.X(lg(34265))}" x2="${f.X(lg(34265))}" y1="${f.T}" y2="${H - f.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>`; for (const [c, g, dash] of curves) s += line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(lg(g(10 ** x)), ...span)))), c, 2.2, dash ? 'stroke-dasharray="6 4"' : ""); return [H, s]; }); };
  const a = panel("Memory", [-3, 6], "gigabytes", [["ink", (N) => (8 * N * N) / 1e9], ["f4", () => (16 * J.value ** 2) / 1e9]], 3), b = panel("Work for one score", [6, 21], "operations", [["ink", (N) => N ** 3 / 3], ["f4", (N) => N * J.value ** 2 + J.value ** 3 / 3, 1], ["f4", () => J.value ** 3 / 3]], 3);
  key(box, [["ink", "the kernel we meant, by Cholesky"], ["f4", "waves (dashed: the first pass over the readings, once)"]]); const out = make("div", box, "say"); const draw = () => { a.redraw(); b.redraw(); const x = 34265 ** 3 / J.value ** 3; say(out, "For our 34,265 readings (dotted line), each new setting is ", [count(+x.toPrecision(2)) + " times"], " less work than with the full table."); }; J.input.oninput = () => { J.put(); draw(); }; draw();
}
const FIGURES = { data, waves, gap, edge, patch, errors, result, hidden, cost };
