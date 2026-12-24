// The figures of the 'gp_start*.md' pages: sea level round the ring at 57.5°S, and small live
// Gaussian processes on it. Written by hand; only DATA is generated. Everything that moves is
// computed here from the 508 readings, with the formulas on the pages.
const DATA = JSON.parse(`__DATA__`);

const COLOURS = `html { --paper: #ffffff; --panel: #E4ECEF; --ink: #0E1E28; --muted: #4E616C; --rule: #C6D3D9; --f1: #eb6834; --f2: #8a5cd0; --f3: #1baa7a; --f4: #2a78d6; }
html.dark { --paper: #1c1917; --panel: #12212A; --ink: #DAE5EA; --muted: #8DA1AB; --rule: #23353F; --f1: #e76624; --f2: #9887ef; --f3: #00a888; --f4: #338ced; }`;

// ---- small tools
const make = (tag, parent, name = "", text = "") => { const e = document.createElement(tag); e.className = name; e.textContent = text; parent.append(e); return e; };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const num = (v, d = 1) => v.toFixed(d).replace(/^-(?=[0.]*$)/, "").replace("-", "−");
const count = (v) => (Math.round(v) || 0).toLocaleString("en-US").replace("-", "−");
const ink = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const place = (km) => { const lon = ((DATA.offset + (km / RING) * 360 + 180) % 360 + 360) % 360 - 180; return `${Math.abs(lon).toFixed(0)}°${lon < 0 ? "W" : "E"}`; };

function say(node, ...parts) {   // strings, and [value] in bold
  node.replaceChildren();
  for (const p of parts) Array.isArray(p) ? make("b", node, "", p[0]) : node.append(p);
}
function slider(parent, words, low, high, step, value, show) {
  const label = make("label", parent), text = make("span", label), input = make("input", label);
  Object.assign(input, { type: "range", min: low, max: high, step }); input.value = value;
  const put = () => say(text, words + " ", [show(+input.value)]);
  input.setAttribute("aria-label", words); put();
  return { input, get value() { return +input.value; }, set value(v) { input.value = v; put(); }, put };
}
const button = (parent, words, act) => { const b = make("button", parent, "", words); b.type = "button"; b.onclick = act; return b; };
function key(parent, entries) {   // [colour, words, "dot" | "band"]
  const row = make("div", parent, "key");
  for (const [colour, words, kind] of entries) { const s = make("span", row, kind === "dot" ? "dot" : "", words); s.style.setProperty("--k", `var(--${colour})`); if (kind === "band") { s.style.setProperty("--h", "9px"); s.style.setProperty("--o", "0.25"); } }
  return row;
}
// an SVG that is drawn again when its width changes; `draw(W)` returns [height, markup]
function plot(parent, alt, draw) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); parent.append(svg);
  svg.setAttribute("role", "img"); svg.setAttribute("aria-label", alt);
  let width = 0;
  const redraw = () => { const W = svg.clientWidth || svg.parentNode.clientWidth; if (!W) return; width = W; const [H, inside] = draw(W); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px"; svg.innerHTML = inside; };
  new ResizeObserver(() => { if (svg.clientWidth !== width) redraw(); }).observe(svg);
  return { svg, redraw };
}
const at = (svg, e) => { const b = svg.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
function hover(svg, move, leave) { svg.style.touchAction = "pan-y"; const go = (e) => move(...at(svg, e)); svg.addEventListener("pointermove", go); svg.addEventListener("pointerdown", go); svg.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") leave(); }); }
const path = (xs, ys) => { let s = "M"; for (let i = 0; i < xs.length; i++) s += (i ? "L" : "") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); return s; };
const area = (xs, lo, hi) => path([...xs, ...[...xs].reverse()], [...hi, ...[...lo].reverse()]) + "Z";
const line = (d, colour, w = 2, more = "") => `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linejoin="round" ${more}/>`;
const fill = (d, colour, o = 0.18) => `<path d="${d}" fill="var(--${colour})" opacity="${o}"/>`;
const dot = (x, y, colour = "ink", r = 3.2) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="var(--${colour})" stroke="var(--paper)" stroke-width="1"/>`;
const text = (x, y, s, anchor = "middle", name = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" class="${name}">${s}</text>`;

// axes for a height (cm) against a distance (km); returns the two scales and the markup
function frame(W, H, [x0, x1], [y0, y1], o = {}) {
  const L = o.left ?? 36, R = 6, T = o.top ?? 18, B = o.bottom ?? 34;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  let s = "";
  for (const v of o.yticks || [-20, 0, 20]) if (v >= y0 && v <= y1) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(L - 6, Y(v) + 4, num(v, o.digits || 0), "end");
  const span = x1 - x0, step = [50, 100, 200, 250, 500, 1000, 2000, 5000].find((k) => span / k <= Math.max(3, W / 95)) || 5000;
  for (let v = Math.ceil(x0 / step - 1e-9) * step; !o.xticks && v <= x1 + 1e-9; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + (X(v) < W - 12 ? text(X(v), H - B + 16, count(v)) : "");
  for (const [v, w] of o.xticks || []) s += text(X(v), H - B + 16, w);
  s += text((L + W) / 2, H - 2, o.x || "distance along the ring, km") + text(0, 11, o.y || "sea level, cm from the mean", "start");
  return { X, Y, s, L, R, T, B, back: (px) => x0 + ((px - L) / (W - L - R)) * (x1 - x0), up: (py) => y1 - ((py - T) / (H - T - B)) * (y1 - y0) };
}

// ---- the model: Matérn-3/2 on a ring, and the best settings
const N = 508, RING = DATA.ring, STEP = RING / N, y = Float64Array.from(DATA.y), BEST = { sd: 9.2, ell: 75.5, noise: 2.16 };
const matern = (d, ell) => { const a = (Math.sqrt(3) * Math.abs(d)) / ell; return (1 + a) * Math.exp(-a); };
const round = (d) => { d = Math.abs(d) % RING; return Math.min(d, RING - d); };
const kernel = (d, p) => p.sd ** 2 * matern(round(d), p.ell);
const COS = Float64Array.from({ length: N }, (_, k) => Math.cos((2 * Math.PI * k) / N)), SIN = Float64Array.from({ length: N }, (_, k) => Math.sin((2 * Math.PI * k) / N));
const HALF = N / 2, waveA = new Float64Array(HALF + 1), waveB = new Float64Array(HALF + 1);   // the DFT of y
for (let j = 0; j <= HALF; j++) for (let n = 0; n < N; n++) { waveA[j] += y[n] * COS[(j * n) % N]; waveB[j] -= y[n] * SIN[(j * n) % N]; }
const power = waveA.map((a, j) => (a * a + waveB[j] ** 2) / N);
const twice = (j) => (j === 0 || j === HALF ? 1 : 2);
function spectrum(p) {   // γ_j, the variance of wave j
  const g = new Float64Array(HALF + 1), c = Float64Array.from({ length: HALF + 1 }, (_, n) => kernel(n * STEP, p) * twice(n));
  let reach = HALF; while (reach > 1 && c[reach] < 1e-13 * c[0]) reach--;
  for (let j = 0; j <= HALF; j++) for (let n = 0; n <= reach; n++) g[j] += c[n] * COS[(j * n) % N];
  return g.map((v) => Math.max(v, 0));
}
function solveRing(p) {   // α = (K + σ_ε² I)⁻¹ y, the first column of the inverse, and the two halves of the score
  const g = spectrum(p), s2 = p.noise ** 2, alpha = new Float64Array(N), inverse = new Float64Array(N);
  let misfit = 0, volume = 0;
  for (let j = 0; j <= HALF; j++) {
    const v = g[j] + s2, m = twice(j), a = (m * waveA[j]) / v / N, b = (m * waveB[j]) / v / N, c = m / v / N;
    misfit += (m * power[j]) / v; volume += m * Math.log(v);
    for (let n = 0; n < N; n++) { const k = (j * n) % N; alpha[n] += a * COS[k] - b * SIN[k]; inverse[n] += c * COS[k]; }
  }
  return { alpha, inverse, misfit: -misfit / 2, volume: -volume / 2, score: -misfit / 2 - volume / 2 - (N / 2) * Math.log(2 * Math.PI) };
}
function mapOf(s, p, xs) {   // the mean and the standard deviation at xs (km)
  const reach = Math.min(HALF - 1, Math.ceil((9 * p.ell) / STEP) + 2), sds = new Map();
  const mean = [], sd = [];
  for (const x of xs) {
    const c = Math.round(x / STEP), ks = []; let m = 0;
    for (let i = -reach; i <= reach; i++) { const v = kernel(x - (c + i) * STEP, p); ks.push(v); m += v * s.alpha[(((c + i) % N) + N) % N]; }
    const where = Math.round((x / STEP - c) * 1000);
    if (!sds.has(where)) { let q = 0; for (let i = 0; i < ks.length; i++) for (let j = 0; j < ks.length; j++) q += ks[i] * ks[j] * s.inverse[Math.abs(i - j) % N]; sds.set(where, Math.sqrt(Math.max(p.sd ** 2 - q, 0))); }
    mean.push(m); sd.push(sds.get(where));
  }
  return { mean, sd };
}
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
let best; const fitted = () => (best ??= solveRing(BEST));
const readingsIn = (a, b) => { const out = []; for (let n = Math.ceil(a / STEP); n * STEP <= b; n++) out.push(((n % N) + N) % N); return out; };

function cholesky(A) { const n = A.length, L = A.map((r) => r.slice()); for (let j = 0; j < n; j++) { for (let i = j; i < n; i++) { let v = L[i][j]; for (let k = 0; k < j; k++) v -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(Math.max(v, 1e-9)) : v / L[j][j]; } for (let k = j + 1; k < n; k++) L[j][k] = 0; } return L; }
const forward = (L, b) => { const x = []; for (let i = 0; i < b.length; i++) { let v = b[i]; for (let k = 0; k < i; k++) v -= L[i][k] * x[k]; x.push(v / L[i][i]); } return x; };
function normals(seed) { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); }

// ---- the ring, seen from above the South Pole
function ring(box, alt, solved) {
  const canvas = make("canvas", box), tools = make("div", box, "tools"), order = [...DATA.day.keys()].sort((a, b) => DATA.day[a] - DATA.day[b]);
  canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt);
  let day = 9.9156, timer = 0, near = null;
  const play = button(tools, "Play the ten days", () => {
    if (timer) { cancelAnimationFrame(timer); timer = 0; play.textContent = "Play the ten days"; return; }
    if (day > 9.8) day = 0;
    if (still()) { day = 9.9156; scrub.value = day; draw(); return; }
    play.textContent = "Pause"; let last = performance.now();
    const go = (now) => { day = Math.min(9.9156, day + ((now - last) / 1000) * 1.1); last = now; scrub.value = day; draw(); if (day < 9.9156) timer = requestAnimationFrame(go); else { timer = 0; play.textContent = "Play again"; } };
    timer = requestAnimationFrame(go);
  });
  const scrub = slider(tools, "Day", 0, 9.9156, 0.0001, day, (v) => `${v.toFixed(1)} of 9.9, ${DATA.day.filter((d) => d <= v + 1e-6).length} readings`);
  scrub.input.oninput = () => { day = scrub.value; scrub.put(); draw(); };
  const out = make("div", box, "say");
  const names = [["South America", 297, 53], ["Africa", 21, 62], ["Australia", 134, 60], ["Antarctica", 80, 13]];
  const geometry = () => { const W = canvas.clientWidth, H = Math.min(W, 560), k = (H / 2 - 6) / 62; return { W, H, k, cx: W / 2, cy: H / 2, r0: 32.523 * k, up: 0.2 * k }; };
  const spot = (n, v, m) => { const a = ((DATA.offset + (n / N) * 360) * Math.PI) / 180, r = m.r0 + v * m.up; return [m.cx + r * Math.sin(a), m.cy - r * Math.cos(a)]; };
  function draw() {
    const m = geometry(), ratio = window.devicePixelRatio || 1; if (!m.W) return;
    canvas.style.height = m.H + "px"; canvas.width = m.W * ratio; canvas.height = m.H * ratio;
    const g = canvas.getContext("2d"); g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.save(); g.beginPath(); g.arc(m.cx, m.cy, 62 * m.k, 0, 7); g.clip();
    g.fillStyle = ink("panel"); g.globalAlpha = 0.55; g.fillRect(0, 0, m.W, m.H); g.globalAlpha = 1;
    g.fillStyle = ink("rule"); for (const p of DATA.land) { g.beginPath(); for (let i = 0; i < p.length; i += 2) g[i ? "lineTo" : "moveTo"](m.cx + p[i] * m.k, m.cy + p[i + 1] * m.k); g.fill(); }
    g.restore();
    g.fillStyle = ink("muted"); g.font = `12px ${"ui-sans-serif, system-ui, sans-serif"}`; g.textAlign = "center";
    for (const [name, lon, r] of names) { const a = (lon * Math.PI) / 180, q = Math.min(r, 56); g.fillText(name, m.cx + q * m.k * Math.sin(a), m.cy - q * m.k * Math.cos(a)); }
    g.strokeStyle = ink("muted"); g.lineWidth = 1; g.setLineDash([3, 4]); g.beginPath(); g.arc(m.cx, m.cy, m.r0, 0, 7); g.stroke(); g.setLineDash([]);
    if (solved && day > 9.9) { g.strokeStyle = ink("f4"); g.lineWidth = 1.4; g.beginPath(); const f = ringMap(); f.mean.forEach((v, i) => { const [a, b] = spot(i / 4, v, m); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.closePath(); g.stroke(); }
    for (const n of order) { const age = day - DATA.day[n]; if (age < -1e-6) break; const [a, b] = spot(n, y[n], m); g.fillStyle = ink(DATA.sat[n] ? "f1" : "ink"); g.globalAlpha = 1; g.beginPath(); g.arc(a, b, day < 9.9 && age < 0.12 ? 4.5 : 2, 0, 7); g.fill(); }
    if (near !== null && DATA.day[near] <= day + 1e-6) { const [a, b] = spot(near, y[near], m); g.strokeStyle = ink("ink"); g.lineWidth = 2; g.beginPath(); g.arc(a, b, 7, 0, 7); g.stroke(); }
  }
  canvas.style.touchAction = "pan-y";
  const go = (e) => { const [px, py] = at(canvas, e), m = geometry(); let d = 30 ** 2; near = null; for (let n = 0; n < N; n++) { const [a, b] = spot(n, y[n], m), q = (a - px) ** 2 + (b - py) ** 2; if (q < d) { d = q; near = n; } }
    if (near === null) out.textContent = "Point at a dot to read it."; else say(out, [place(near * STEP)], `: ${num(Math.abs(y[near]))} cm ${y[near] < 0 ? "below" : "above"} the mean of the ring, day ${DATA.day[near].toFixed(1)}, ${DATA.sat[near] ? "Sentinel-6" : "Jason-3"}`); draw(); };
  canvas.addEventListener("pointermove", go); canvas.addEventListener("pointerdown", go);
  out.textContent = "Point at a dot to read it.";
  key(box, [["ink", "Jason-3", "dot"], ["f1", "Sentinel-6", "dot"], ...(solved ? [["f4", "the map"]] : [])]);
  new ResizeObserver(draw).observe(box); new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
}
let whole; const ringMap = () => (whole ??= mapOf(fitted(), BEST, range(0, RING - STEP / 4, STEP / 4)));

// ---- two places: the whole of a GP in one picture
function pair(box, alt) {
  const tools = make("div", box, "tools"), row = make("div", box, "row"), a = make("div", row), b = make("div", row), out = make("div", box, "say");
  const far = slider(tools, "Distance between A and B", 0, 300, 1, 42, (v) => `${v} km`), seen = slider(tools, "What we read at A", -25, 25, 0.5, 14, (v) => `${num(v)} cm`);
  make("b", a, "", "Pairs of heights the model finds plausible"); make("b", b, "", "What we then believe about B");
  const S = BEST.sd, V = S * S + BEST.noise ** 2;
  const belief = () => { const c = kernel(far.value, BEST); return { c, mean: (c / V) * seen.value, sd: Math.sqrt(Math.max(S * S - (c * c) / V, 0)) }; };
  const left = plot(a, alt, (W) => {
    const H = 260, f = frame(W, H, [-28, 28], [-28, 28], { xticks: [[-20, "−20"], [0, "0"], [20, "20"]], x: "height at A, cm", y: "height at B, cm" }), { c, mean, sd } = belief();
    let s = f.s;
    const Laa = Math.sqrt(V), Lba = c / Laa, Lbb = Math.sqrt(Math.max(S * S - Lba * Lba, 0));
    for (const [q, o] of [[2, 0.12], [1, 0.2]]) { const xs = [], ys = []; for (let i = 0; i <= 72; i++) { const u = q * Math.cos((i * Math.PI) / 36), w = q * Math.sin((i * Math.PI) / 36); xs.push(f.X(Laa * u)); ys.push(f.Y(Lba * u + Lbb * w)); } s += fill(path(xs, ys) + "Z", "f4", o); }
    s += `<line x1="${f.X(seen.value)}" x2="${f.X(seen.value)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="4 3"/>`;
    s += `<line x1="${f.X(seen.value)}" x2="${f.X(seen.value)}" y1="${f.Y(mean - 2 * sd)}" y2="${f.Y(mean + 2 * sd)}" stroke="var(--f4)" stroke-width="4"/>` + dot(f.X(seen.value), f.Y(mean), "f4", 5);
    return [H, s];
  });
  const right = plot(b, "The belief about B before the reading, wide, and after it, narrower and shifted", (W) => {
    const H = 260, f = frame(W, H, [-28, 28], [0, 1.08], { xticks: [[-20, "−20"], [0, "0"], [20, "20"]], x: "height at B, cm", y: "how plausible", yticks: [], left: 6 }), { mean, sd } = belief(), xs = range(-28, 28, 0.25);
    let s = f.s;
    const top = Math.max(1 / S, 1 / sd), g = (m, q) => xs.map((x) => f.Y(Math.exp(-0.5 * ((x - m) / q) ** 2) / q / top)), px = xs.map(f.X), zero = xs.map(() => f.Y(0));
    s += line(path(px, g(0, S)), "muted", 1.5, 'stroke-dasharray="5 4"') + fill(area(px, zero, g(mean, sd)), "f4") + line(path(px, g(mean, sd)), "f4");
    return [H, s];
  });
  key(box, [["muted", "before the reading"], ["f4", "after the reading"]]);
  const go = () => { far.put(); seen.put(); left.redraw(); right.redraw(); const { c, mean, sd } = belief(); say(out, "Correlation of the two heights ", [num(c / S / S, 2)], ". Best guess at B ", [`${num(mean)} cm`], ", give or take ", [`${num(sd)} cm`], ` (it was ${num(S)} before).`); };
  far.input.oninput = seen.input.oninput = go; go();
}

// ---- conditioning, one reading at a time
function taps(box, alt) {
  const A = 9700, B = 10700, ids = readingsIn(A, B), on = new Set(), xs = range(A, B, 5), M = xs.length;
  let seed = 3;
  const tools = make("div", box, "tools"), g = make("div", tools, "group");
  const spread = []; { const step = [12, 4, 20, 8, 16, 0, 22, 2, 6, 10, 14, 18]; for (const i of step) if (i < ids.length) spread.push(i); for (let i = 0; i < ids.length; i++) if (!spread.includes(i)) spread.push(i); }
  const more = button(g, "Add a reading", () => { const n = spread.find((i) => !on.has(i)); if (n !== undefined) on.add(n); go(); });
  button(g, "Add them all", () => { ids.forEach((_, i) => on.add(i)); go(); }); button(g, "Start again", () => { on.clear(); go(); }); button(g, "Draw other curves", () => { seed++; go(); });
  let now;
  function condition() {   // f at xs given the readings that are on, by the two formulas of Step 3
    const k = [...on].sort((p, q) => p - q), X = k.map((i) => ids[i] * STEP), Y = k.map((i) => y[ids[i]]);
    const L = cholesky(X.map((p, i) => X.map((q, j) => kernel(p - q, BEST) + (i === j ? BEST.noise ** 2 : 0)))), z = k.length ? forward(L, Y) : [];
    const mean = [], sd = [], W = [];
    for (const x of xs) { const w = k.length ? forward(L, X.map((p) => kernel(x - p, BEST))) : []; W.push(w); mean.push(w.reduce((t, v, i) => t + v * z[i], 0)); sd.push(Math.sqrt(Math.max(BEST.sd ** 2 - w.reduce((t, v) => t + v * v, 0), 0))); }
    const few = range(0, M - 1, 2), C = cholesky(few.map((i) => few.map((j) => kernel(xs[i] - xs[j], BEST) - W[i].reduce((t, v, q) => t + v * W[j][q], 0) + (i === j ? 1e-5 : 0)))), rand = normals(seed * 7919);
    const draws = [0, 1, 2, 3, 4].map(() => { const e = few.map(rand); return few.map((i, r) => mean[i] + C[r].reduce((t, v, q) => (q <= r ? t + v * e[q] : t), 0)); });
    return { mean, sd, draws, few };
  }
  const p = plot(box, alt, (W) => {
    const H = 290, f = frame(W, H, [A, B], [-32, 32], { yticks: [-30, -15, 0, 15, 30] }), px = xs.map(f.X); let s = f.s;
    s += `<clipPath id="tc"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#tc)">` + fill(area(px, now.mean.map((m, i) => f.Y(m - 2 * now.sd[i])), now.mean.map((m, i) => f.Y(m + 2 * now.sd[i]))), "f4");
    for (const d of now.draws) s += line(path(now.few.map((i) => px[i]), d.map(f.Y)), "f4", 1, 'opacity="0.55"');
    s += line(path(px, now.mean.map(f.Y)), "f4", 2.5) + "</g>";
    ids.forEach((n, i) => { const x = f.X(n * STEP); s += on.has(i) ? dot(x, f.Y(y[n]), "ink", 4.5) : `<circle cx="${x}" cy="${H - f.B - 9}" r="5" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.5"/>`; });
    p_scale = f; return [H, s];
  });
  let p_scale; p.svg.style.cursor = "pointer";
  p.svg.addEventListener("click", (e) => { const [x] = at(p.svg, e); let k = 0; ids.forEach((n, i) => { if (Math.abs(p_scale.X(n * STEP) - x) < Math.abs(p_scale.X(ids[k] * STEP) - x)) k = i; }); on.has(k) ? on.delete(k) : on.add(k); go(); });
  const out = make("div", box, "say");
  key(box, [["ink", "a reading we use", "dot"], ["f4", "best guess"], ["f4", "two standard deviations", "band"]]);
  const go = () => { now = condition(); p.redraw(); more.disabled = on.size === ids.length; const mid = now.sd.reduce((t, v) => t + v, 0) / M; say(out, [`${on.size} of ${ids.length}`], ` readings used. On average the band says give or take `, [`${num(mid)} cm`], on.size ? "." : ": this is the prior, which has seen nothing yet."); };
  now = condition(); go();
}

// ---- the score, by hand
function dials(box, alt) {
  const tools = make("div", box, "tools"), A = 9000, B = 11000, xs = range(A, B, STEP / 6);
  const ell = slider(tools, "Lengthscale", 1, 3, 0.005, Math.log10(300), (v) => `${count(10 ** v)} km`), sd = slider(tools, "Size of the bumps", 2, 25, 0.1, 15, (v) => `${num(v)} cm`), noise = slider(tools, "Noise of a reading", 0.3, 10, 0.02, 1, (v) => `${num(v, 1)} cm`);
  const g = make("div", tools, "group"); let now, tried = -Infinity;
  button(g, "Show the best", () => { ell.value = Math.log10(BEST.ell); sd.value = BEST.sd; noise.value = BEST.noise; go(true); });
  const p = plot(box, alt, (W) => {
    const H = 250, f = frame(W, H, [A, B], [-36, 36], { yticks: [-30, -15, 0, 15, 30] }), px = xs.map(f.X), { mean, sd: s2 } = now;
    let s = f.s + fill(area(px, mean.map((m, i) => f.Y(clamp(m - 2 * s2[i], -36, 36))), mean.map((m, i) => f.Y(clamp(m + 2 * s2[i], -36, 36)))), "f4") + line(path(px, mean.map((v) => f.Y(clamp(v, -36, 36)))), "f4");
    for (const n of readingsIn(A, B)) s += dot(f.X(n * STEP), f.Y(y[n]), "ink", 2.8);
    return [H, s];
  });
  const row = make("div", box, "row"), left = make("div", row), right = make("div", row);
  const bars = plot(left, "Two bars: how well the readings fit, and the price of flexibility", (W) => {
    const low = 1600, X = (v) => 128 + (Math.min(Math.abs(v), low) / low) * (W - 190); let s = "";
    [["misfit", now.solved.misfit, "f1"], ["flexibility", now.solved.volume, "f2"]].forEach(([w, v, c], i) => { const Y = 8 + i * 30, x = X(v); s += text(120, Y + 13, w, "end") + `<rect x="128" y="${Y}" width="${Math.max(1, x - 128)}" height="18" rx="3" fill="var(--${c})"/>` + text(x + 6, Y + 13, num(v, 0), "start", "ink"); });
    return [68, s];
  });
  const out = make("div", right, "say");
  const go = (told) => {
    const q = { ell: 10 ** ell.value, sd: sd.value, noise: noise.value }; if (told === true) Object.assign(q, BEST);
    for (const d of [ell, sd, noise]) d.put();
    const solved = solveRing(q); now = { solved, ...mapOf(solved, q, xs) }; p.redraw(); bars.redraw();
    if (told !== true && told !== "first") tried = Math.max(tried, solved.score);
    say(out, "Score of all 508 readings: ", [num(solved.score, 1)], `. The best possible is ${num(fitted().score, 1)}`, tried > -Infinity ? `, and your best so far is ${num(tried, 1)}.` : ".");
  };
  for (const d of [ell, sd, noise]) d.input.oninput = go; now = null; go("first");
}

// ---- the matrices behind the four forms
function matrices(box, alt) {
  const n = 24, p = BEST, cov = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => { let d = Math.abs(i - j); d = Math.min(d, n - d) * STEP; return p.sd ** 2 * (matern(d, p.ell) + matern(n * STEP - d, p.ell)); }));
  const inverse = (A) => { const m = A.length, M = A.map((r, i) => [...r, ...r.map((_, j) => (i === j ? 1 : 0))]); for (let c = 0; c < m; c++) { let b = c; for (let r = c; r < m; r++) if (Math.abs(M[r][c]) > Math.abs(M[b][c])) b = r; [M[c], M[b]] = [M[b], M[c]]; const q = M[c][c]; M[c] = M[c].map((v) => v / q); for (let r = 0; r < m; r++) if (r !== c) { const t = M[r][c]; if (t) M[r] = M[r].map((v, k) => v - t * M[c][k]); } } return M.map((r) => r.slice(m)); };
  // the precision over heights and slopes, one step of the SDE at a time; slopes in units of λσ
  const lam = Math.sqrt(3) / p.ell, d = STEP * lam, e = Math.exp(-d), a = [[(1 + d) * e, d * e], [-d * e, (1 - d) * e]];
  const q = [[1 - e * e * ((1 + d) ** 2 + d * d), e * e * 2 * d * d], [0, 1 - e * e * (d * d + (1 - d) ** 2)]]; q[0][1] = -(a[0][0] * a[1][0] + a[0][1] * a[1][1]); q[1][0] = q[0][1];
  const qi = inverse(q), mul = (x, z) => x.map((r) => z[0].map((_, j) => r.reduce((t, v, k) => t + v * z[k][j], 0))), tr = (x) => x[0].map((_, j) => x.map((r) => r[j]));
  const at0 = mul(tr(a), mul(qi, a)), off = mul(qi, a).map((r) => r.map((v) => -v)), lamda = Array.from({ length: 2 * n }, () => new Array(2 * n).fill(0));
  for (let k = 0; k < n; k++) for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { lamda[2 * k + i][2 * k + j] += at0[i][j] + qi[i][j]; const m = (k + 1) % n; lamda[2 * m + i][2 * k + j] = off[i][j]; lamda[2 * k + j][2 * m + i] = off[i][j]; }
  const diag = cov.map((r, i) => r.map((_, j) => (i === j ? r.map((__, k) => cov[0][k] * Math.cos((2 * Math.PI * i * k) / n)).reduce((t, v) => t + v, 0) : 0)));
  const all = [["Moment: K", "how each pair of heights moves together", cov, "f4", "height"], ["Its inverse K⁻¹, heights only", "small away from the diagonal, but not zero", inverse(cov), "muted", "height"], ["Precision: Λ, heights and slopes", "exactly zero except between neighbours", lamda, "f1", "state"], ["Spectral: K seen in waves", "each wave on its own", diag, "f2", "wave"]];
  const row = make("div", box, "row keep"), out = make("div", box, "say"); out.textContent = "Point at a cell to read it.";
  for (const [title, words, A, colour, kind] of all) {
    const cell = make("div", row), m = A.length, top = Math.max(...A.flat().map(Math.abs)); make("b", cell, "", title); make("p", cell, "line", words);
    const used = A.flat().filter((v) => Math.abs(v) > 1e-9 * top).length;
    const f = plot(cell, `${title}: ${used} of ${m * m} cells are not zero`, (W) => { const w = Math.min(W, 330) / m; let s = `<rect width="${w * m}" height="${w * m}" fill="none" stroke="var(--rule)"/>`; for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) { const v = Math.abs(A[i][j]) / top; if (v > 1e-9) s += `<rect x="${(j * w).toFixed(2)}" y="${(i * w).toFixed(2)}" width="${(w * 0.94).toFixed(2)}" height="${(w * 0.94).toFixed(2)}" fill="var(--${colour})" opacity="${clamp(1 + Math.log10(v) / 6, 0.1, 1).toFixed(2)}"/>`; } return [w * m + 2, s]; });
    make("p", cell, "line", `${count(used)} of ${count(m * m)} cells are not zero`);
    const word = (i) => (kind === "state" ? `${i % 2 ? "slope" : "height"} ${Math.floor(i / 2) + 1}` : `${kind} ${i + (kind === "wave" ? 0 : 1)}`);
    hover(f.svg, (x, z) => { const w = Math.min(f.svg.clientWidth, 330) / m, j = Math.floor(x / w), i = Math.floor(z / w); if (i < 0 || j < 0 || i >= m || j >= m) return; const v = A[i][j] / top; say(out, `${title.split(":")[0]}, ${word(i)} and ${word(j)}: `, [Math.abs(v) < 1e-9 ? "exactly zero" : `${v < 0 ? "−" : ""}${Math.abs(v) < 0.001 ? Math.abs(v).toExponential(0).replace("e-", " × 10^−") : Math.abs(v).toFixed(3)}`], Math.abs(v) < 1e-9 ? "" : " of the largest entry"); }, () => { out.textContent = "Point at a cell to read it."; });
  }
}

// ---- the map as a sum of waves
function waves(box, alt) {
  const g = spectrum(BEST), s2 = BEST.noise ** 2, keep = g.map((v) => v / (v + s2)), A = 9000, B = 13000, xs = range(A, B, 10);
  const tools = make("div", box, "tools"), J = slider(tools, "Waves used", 0, HALF, 1, 20, (v) => `${v} of ${HALF}`);
  const sum = (top) => xs.map((x) => { let t = 0; for (let j = 0; j <= top; j++) { const a = (2 * Math.PI * j * x) / RING; t += ((twice(j) * keep[j]) / N) * (waveA[j] * Math.cos(a) - waveB[j] * Math.sin(a)); } return t; });
  const row = make("div", box), p = plot(row, alt, (W) => {
    const H = 230, f = frame(W, H, [A, B], [-36, 36], { yticks: [-30, -15, 0, 15, 30] }), px = xs.map(f.X); let s = f.s; for (const n of readingsIn(A, B)) s += dot(f.X(n * STEP), f.Y(y[n]), "muted", 2.2);
    return [H, s + line(path(px, sum(J.value).map(f.Y)), "f2", 2.2)];
  });
  make("b", box, "title", "How strong each wave is"); const lg = (v) => Math.log10(Math.max(v, 0.5));
  const q = plot(box, "The strength of each wave in the readings, scattered around the curve that the model expects, which falls to the noise level for short waves", (W) => {
    const H = 210, f = frame(W, H, [0, HALF], [-0.3, 3.4], { yticks: [], x: "waves in one trip round the ring", y: "variance, cm², log scale" }); let s = f.s;
    for (const v of [1, 10, 100, 1000]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lg(v))}" y2="${f.Y(lg(v))}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(lg(v)) + 4, v === 1000 ? "1,000" : v, "end");
    const js = [...g.keys()]; s += `<rect x="${f.L}" y="${f.T}" width="${f.X(J.value) - f.L}" height="${H - f.T - f.B}" fill="var(--f2)" opacity="0.1"/>`;
    for (const j of js) s += `<circle cx="${f.X(j).toFixed(1)}" cy="${f.Y(lg(power[j])).toFixed(1)}" r="1.8" fill="var(--muted)" opacity="0.7"/>`;
    s += line(path(js.map(f.X), js.map((j) => f.Y(lg(g[j] + s2)))), "f2") + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lg(s2))}" y2="${f.Y(lg(s2))}" stroke="var(--ink)" stroke-dasharray="4 3"/>`;
    return [H, s];
  });
  key(box, [["muted", "in the readings", "dot"], ["f2", "expected by the model, noise included"], ["ink", "noise alone (dashed)"]]);
  const out = make("div", box, "say"), go = () => { J.put(); p.redraw(); q.redraw(); const j = J.value; say(out, j ? `Wave ${j} is ` : "Wave 0 is the mean of the ring", ...(j ? [[`${count(RING / j)} km`], " long. The map keeps ", [`${Math.round(100 * keep[j])} %`], " of it and calls the rest noise."] : ["."])); };
  J.input.oninput = go; go();
}

// ---- the filter, walking
function walk(box, alt) {
  const A = 9700, B = 11300, r = 5, h = STEP / r, first = Math.ceil(A / STEP), M = Math.floor((B - first * STEP) / h), lam = Math.sqrt(3) / BEST.ell, d = lam * h, e = Math.exp(-d);
  const F = [[(1 + d) * e, h * e], [-lam * lam * h * e, (1 - d) * e]], P = [BEST.sd ** 2, 0, (lam * BEST.sd) ** 2], s2 = BEST.noise ** 2;
  const push = ([a, b, c]) => { const p = F[0][0] * a + F[0][1] * b, q = F[0][0] * b + F[0][1] * c, u = F[1][0] * a + F[1][1] * b, v = F[1][0] * b + F[1][1] * c; return [p * F[0][0] + q * F[0][1], p * F[1][0] + q * F[1][1], u * F[1][0] + v * F[1][1]]; }, PF = push(P), Q = P.map((v, i) => v - PF[i]);
  const lap = r * N, fm = [], fP = [], pm = [], pP = []; let m = [0, 0], C = P;   // one warm-up stretch before the window, then the window
  const lead = 60 * r, total = lead + M + 60 * r;
  for (let k = 0; k <= total; k++) {
    const cell = first * r - lead + k; if (k) { m = [F[0][0] * m[0] + F[0][1] * m[1], F[1][0] * m[0] + F[1][1] * m[1]]; C = push(C).map((v, i) => v + Q[i]); } pm.push(m); pP.push(C);
    if (((cell % r) + r) % r === 0) { const n = (((cell / r) % N) + N) % N, S = C[0] + s2, g0 = C[0] / S, g1 = C[1] / S, z = y[n] - m[0]; m = [m[0] + g0 * z, m[1] + g1 * z]; C = [C[0] - g0 * C[0], C[1] - g0 * C[1], C[2] - g1 * C[1]]; }
    fm.push(m); fP.push(C);
  }
  const sm = [...fm], sP = [...fP];
  for (let k = total - 1; k >= 0; k--) {
    const [a, b, c] = fP[k], [u, v, w] = pP[k + 1], det = u * w - v * v, FC = [[a * F[0][0] + b * F[0][1], a * F[1][0] + b * F[1][1]], [b * F[0][0] + c * F[0][1], b * F[1][0] + c * F[1][1]]];
    const G = FC.map(([p, q]) => [(p * w - q * v) / det, (q * u - p * v) / det]), dm = [sm[k + 1][0] - pm[k + 1][0], sm[k + 1][1] - pm[k + 1][1]], D = sP[k + 1].map((z, i) => z - pP[k + 1][i]);
    sm[k] = fm[k].map((z, i) => z + G[i][0] * dm[0] + G[i][1] * dm[1]); const gd = (i, j) => G[i][0] * (D[0] * G[j][0] + D[1] * G[j][1]) + G[i][1] * (D[1] * G[j][0] + D[2] * G[j][1]); sP[k] = [a + gd(0, 0), b + gd(0, 1), c + gd(1, 1)];
  }
  const cut = (z) => z.slice(lead, lead + M + 1), one = cut(fm).map((v) => v[0]), oneSd = cut(fP).map((v) => Math.sqrt(v[0])), two = cut(sm).map((v) => v[0]), twoSd = cut(sP).map((v) => Math.sqrt(v[0])), xs = one.map((_, k) => first * STEP + k * h);
  const tools = make("div", box, "tools"), play = button(tools, "Walk", () => { if (timer) { cancelAnimationFrame(timer); timer = 0; play.textContent = "Walk"; return; } if (K.value >= 2 * M) K.value = 0; if (still()) { K.value = K.value < M ? M : 2 * M; go(); return; } play.textContent = "Pause"; let last = performance.now(), at0 = K.value; const step = (now) => { at0 = Math.min(2 * M, at0 + ((now - last) / 1000) * 26); last = now; K.value = Math.round(at0); go(); if (at0 < 2 * M) timer = requestAnimationFrame(step); else { timer = 0; play.textContent = "Walk again"; } }; timer = requestAnimationFrame(step); });
  let timer = 0; const K = slider(tools, "Step", 0, 2 * M, 1, 62, (v) => (v <= M ? `${v}, on the way out` : `${v - M}, on the way back`));
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [A, B], [-36, 36], { yticks: [-30, -15, 0, 15, 30] }), px = xs.map(f.X), k = K.value, front = k <= M ? k : M, turn = k <= M ? M + 1 : 2 * M - k; let s = f.s;
    const show = (a, b, mean, sd, c, o) => { if (b <= a) return ""; const i = range(a, b, 1), x = i.map((q) => px[q]); return fill(area(x, i.map((q) => f.Y(clamp(mean[q] - 2 * sd[q], -36, 36))), i.map((q) => f.Y(clamp(mean[q] + 2 * sd[q], -36, 36)))), c, o) + line(path(x, i.map((q) => f.Y(mean[q]))), c); };
    s += show(0, Math.min(front, turn), one, oneSd, "muted", 0.2) + show(Math.min(turn, M), M, two, twoSd, "f3", 0.22);
    for (let q = 0; q <= M; q += r) { const n = (first + q / r) % N, read = q <= front; s += read ? dot(px[q], f.Y(y[n]), "ink", 3.4) : `<circle cx="${px[q]}" cy="${f.Y(y[n])}" r="3" fill="none" stroke="var(--rule)" stroke-width="1.5"/>`; }
    const here = k <= M ? k : 2 * M - k; s += `<line x1="${px[here]}" x2="${px[here]}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="3 3"/>`;
    return [H, s];
  });
  key(box, [["muted", "on the way out: knows only what is behind it"], ["f3", "on the way back: knows both sides"]]);
  const out = make("div", box, "say"), go = () => { K.put(); p.redraw(); const k = K.value, back = k > M, i = back ? 2 * M - k : k, v = back ? two[i] : one[i], q = back ? twoSd[i] : oneSd[i]; say(out, i % r === 0 && !back ? "Just read a height. " : "", "Here the walker says ", [`${num(v)} cm`], ", give or take ", [`${num(q)} cm`], back ? ` (on the way out it was ${num(oneSd[i])}).` : "."); };
  K.input.oninput = go; go();
}

// ---- five more satellites
function others(box, alt) {
  const tools = make("div", box, "tools"), g = make("div", tools, "group"), A = 9000, B = 11000; let used = false;
  const first = button(g, "Map from the first two satellites", () => set(false)), second = button(g, "Map from all seven", () => set(true));
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [A, B], [-36, 36], { yticks: [-30, -15, 0, 15, 30] }), q = readingsIn4(A, B), px = q.map((i) => f.X((i * STEP) / 4)), w = ringMap(), mean = q.map((i) => (used ? DATA.after[i] : w.mean[i])), sd = q.map((i) => (used ? DATA.afterSd[i] : w.sd[i]));
    let s = f.s + fill(area(px, mean.map((m, i) => f.Y(m - 2 * sd[i])), mean.map((m, i) => f.Y(m + 2 * sd[i]))), "f4", 0.22) + line(path(px, mean.map(f.Y)), "f4");
    DATA.others.x.forEach((x, i) => { if (x >= A && x <= B) s += `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(DATA.others.y[i]).toFixed(1)}" r="2.6" fill="${used ? "var(--f1)" : "none"}" stroke="var(--f1)" stroke-width="1.4"/>`; });
    for (const n of readingsIn(A, B)) s += dot(f.X(n * STEP), f.Y(y[n]), "ink", 3);
    return [H, s];
  });
  key(box, [["ink", "the 508 evenly spaced readings", "dot"], ["f1", "five other satellites", "dot"], ["f4", "map, with two standard deviations"]]);
  const out = make("div", box, "say"), set = (v) => { used = v; first.setAttribute("aria-pressed", !v); second.setAttribute("aria-pressed", v); p.redraw(); const sd = v ? DATA.afterSd : ringMap().sd, m = sd.reduce((a, b) => a + b, 0) / sd.length; say(out, "Averaged over the whole ring, the map says give or take ", [`${num(m, 2)} cm`], v ? ", from 1,736 readings." : ", from 508 readings."); };
  set(false);
}
const readingsIn4 = (a, b) => range(Math.ceil((4 * a) / STEP), Math.floor((4 * b) / STEP), 1);

// ---- the price of one score
const FORMS = { moment: ["Moment", "f4"], precision: ["Precision", "f1"], spectral: ["Spectral", "f2"], state: ["State space", "f3"] };
const LAW = { moment: (n) => 0.521 * (n / 4064) ** 3, precision: (n) => (0.0253 * n) / 8128, state: (n) => (0.158 * n) / 32512, spectral: (n) => (0.00237 * n * Math.log(n)) / (32512 * Math.log(32512)) };
const seconds = (t) => (t < 0.001 ? `${(t * 1e6).toPrecision(2) / 1} µs` : t < 1 ? `${+(t * 1e3).toPrecision(2)} ms` : t < 100 ? `${+t.toPrecision(2)} s` : t < 7200 ? `${count(t / 60)} min` : t < 172800 ? `${count(t / 3600)} hours` : t < 3e7 * 2 ? `${count(t / 86400)} days` : `${count(t / 3.15e7)} years`);
function clock(box, alt) {
  const lg = Math.log10, out = document.createElement("div");
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [lg(400), lg(45000)], [-4.3, 0.3], { yticks: [], xticks: [508, 2032, 8128, 32512].map((n) => [lg(n), count(n)]), x: "readings, log scale", y: "time for one score, log scale", left: 52 }); let s = f.s;
    for (const [v, w] of [[-4, "0.1 ms"], [-3, "1 ms"], [-2, "10 ms"], [-1, "0.1 s"], [0, "1 s"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end");
    for (const [k, [name, c]] of Object.entries(FORMS)) { const t = DATA.times[k], x = t.map((q) => f.X(lg(q[0]))), z = t.map((q) => f.Y(lg(q[1]))); s += line(path(x, z), c) + x.map((q, i) => dot(q, z[i], c, 4)).join(""); const end = k === "moment" ? [x[3], z[3] - 10, "middle"] : k === "precision" ? [x[2] - 2, z[2] + 20, "middle"] : k === "state" ? [x[3], z[3] - 10, "end"] : [x[3], z[3] + 20, "end"]; s += text(...end.slice(0, 2), name, end[2], "ink"); }
    return [H, s];
  });
  box.append(out); out.className = "say"; out.textContent = "Point at a dot to read its time.";
  hover(p.svg, (px, py) => { const W = p.svg.clientWidth, f = frame(W, 300, [lg(400), lg(45000)], [-4.3, 0.3], { left: 52 }); let b = 900, w = null; for (const k in FORMS) for (const [n, t] of DATA.times[k]) { const d = (f.X(lg(n)) - px) ** 2 + (f.Y(lg(t)) - py) ** 2; if (d < b) { b = d; w = [k, n, t]; } } if (w) say(out, `${FORMS[w[0]][0]}, ${count(w[1])} readings: `, [seconds(w[2])], " for one score"); }, () => { out.textContent = "Point at a dot to read its time."; });
}

// ---- which form, for your data
function choose(box, alt) {
  const tools = make("div", box, "tools"), state = { grid: "even", kernel: "matern", dim: "line" };
  const pick = (words, name, options) => { const g = make("div", tools, "group"); make("span", g, "", words); const all = options.map(([v, w]) => { const b = button(g, w, () => { state[name] = v; all.forEach((q) => q[1].setAttribute("aria-pressed", q[0] === v)); go(); }); b.setAttribute("aria-pressed", state[name] === v); return [v, b]; }); };
  pick("Where are the readings?", "grid", [["even", "on an even, complete ring or grid"], ["gaps", "on a grid with gaps"], ["free", "anywhere"]]);
  pick("How does the field vary?", "kernel", [["matern", "rough (Matérn)"], ["rbf", "perfectly smooth (RBF)"]]);
  pick("Along what?", "dim", [["line", "a line, a ring or time"], ["map", "a map"]]);
  const size = slider(make("div", box, "tools"), "Readings", 2, 6, 0.05, 3.5, (v) => count(+(10 ** v).toPrecision(2)));
  const list = make("div", box, "verdicts"); list.setAttribute("role", "status"); list.setAttribute("aria-label", alt);
  function verdicts() {
    const n = +(10 ** size.value).toPrecision(2), { grid, kernel: k, dim } = state, map = dim === "map", out = [];
    const memory = (n * n * 8) / 1e9;
    out.push(["moment", memory < 8, LAW.moment(n), memory < 8 ? "Works on anything: any kernel, any places." : `Exact on anything, but the matrix alone needs ${count(memory)} GB.`]);
    out.push(["precision", k === "matern", map ? null : LAW.precision(n), k === "rbf" ? "A perfectly smooth field has no neighbours-only form: every place depends on every other." : map ? "Good for maps with gaps. It is exact for a field defined on the mesh itself, and close to the Matérn for a fine mesh." : "Exact, and it does not mind gaps."]);
    out.push(["spectral", grid === "even", LAW.spectral(n), grid === "even" ? "The fastest there is, as long as nothing is missing and the edges wrap round." : `${grid === "gaps" ? "One gap" : "Uneven spacing"} mixes the waves, and they can no longer be solved one by one. With a few hundred waves it still works as an approximation.`]);
    out.push(["state", k === "matern" && !map, LAW.state(n), map ? "A map has no first and next place to walk through. If it also changes in time, walk through time instead." : k === "rbf" ? "A perfectly smooth curve needs infinitely many slopes in the state. A few of them give an approximation." : "Exact, in one walk there and back. New readings can be added as they arrive."]);
    return out;
  }
  const go = () => { size.put(); list.replaceChildren(); for (const [k, ok, t, words] of verdicts()) { const r = make("div", list, ok ? "" : "no"), mark = make("span", r, "", ok ? "✓" : "✗"); mark.style.color = ok ? `var(--${FORMS[k][1]})` : ""; make("b", r, "", FORMS[k][0]); make("span", r, "", ok && t ? `about ${seconds(t)}` : ok ? "exact on a mesh" : k === "moment" ? "too big" : k === "state" && state.dim === "map" ? "no order to walk in" : "not exact"); make("p", r, "", words); } };
  size.input.oninput = go; go();
}

const FIGURES = { ring, pair, taps, dials, matrices, waves, walk, others, clock, choose };

export default {
  async render({ model, el }) {
    if (!document.getElementById("gp-colours")) document.head.append(Object.assign(document.createElement("style"), { id: "gp-colours", textContent: COLOURS }));
    const style = el.querySelector("link");   // the plots measure themselves, so wait for their styles
    if (style && !style.sheet) await new Promise((go) => { style.onload = style.onerror = go; });
    const box = make("div", el, "fig"), alt = model.get("alt") || "";
    box.setAttribute("role", "group"); box.setAttribute("aria-label", alt);
    box.style.minHeight = "22rem";   // hold the place until the figure is drawn
    new IntersectionObserver((list, me) => { if (list.some((e) => e.isIntersecting)) { me.disconnect(); box.style.minHeight = ""; FIGURES[model.get("figure")](box, alt, model.get("solved")); } }, { rootMargin: "900px" }).observe(box);
  },
};
