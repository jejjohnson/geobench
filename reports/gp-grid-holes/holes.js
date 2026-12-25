// The figures of the page on a grid with holes. The three figures on one line through the bay are computed here, in the browser.
// ---- the bay: log10 of the chlorophyll, days × rows from the south × columns from the west (real)
const NT = 120, NY = 27, NX = 54, KMX = 12.95, KMY = 18.53, { size: SIZE, memory: MEMORY, reach: REACH, noise: NOISE } = DATA.settings, STEPS = 300;
const RAW = Uint8Array.from(atob(DATA.chl), (c) => c.charCodeAt(0)), cell = (t, j, i) => RAW[(t * NY + j) * NX + i], level = (q) => ((q - 1) / 253) * 3 - 1.5;
const DAY = (t) => new Date(Date.UTC(2021, 1, 1 + Math.round(t))).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" }), MONTHS = [[0, "Feb"], [28, "March"], [59, "April"], [89, "May"]];
const once = (work) => { let v; return () => (v ??= work()); }, percent = (v, d = 0) => `${num(100 * v, d)} %`;
const mg = (v) => `${num(10 ** v, 2)} mg/m³`, west = (i) => `${num(-(DATA.west + i / 6), 1)}° W`;
const dice = (seed) => { let a = seed, spare = null; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => { if (spare !== null) { const v = spare; spare = null; return v; } const r = Math.sqrt(-2 * Math.log(1 - u())), p = 2 * Math.PI * u(); spare = r * Math.sin(p); return r * Math.cos(p); }; };

// ---- colours and pictures
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p)), css = (c) => `rgb(${c.map(Math.round)})`, dark = () => document.documentElement.classList.contains("dark");
const RAMP = [[38, 34, 98], [33, 104, 148], [38, 160, 120], [150, 206, 78], [250, 236, 110]];
const green = (v) => { const u = clamp((v + 0.9) / 1.6, 0, 1) * 4, k = Math.min(3, Math.floor(u)); return mix(RAMP[k], RAMP[k + 1], u - k); };
const change = (v) => mix(dark() ? [28, 25, 23] : [255, 255, 255], v < 0 ? [42, 120, 214] : [20, 150, 100], Math.abs(v));
const LAND = () => (dark() ? [70, 64, 60] : [205, 198, 188]), CLOUD = () => (dark() ? [44, 50, 56] : [232, 236, 240]);
function picture(x, y, w, h, nx, ny, colour) { const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { im.data.set(colour(i, j), 4 * (j * nx + i)); im.data[4 * (j * nx + i) + 3] = 255; } g.putImageData(im, 0, 0); return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated" href="${c.toDataURL()}"/>`; }
function legend(box, low, high, colour) { const row = make("div", box, "say"), b = document.createElement("span"), paint = () => (b.style.background = `linear-gradient(90deg, ${range(0, 8, 1).map((u) => css(colour(u / 8))).join(",")})`); Object.assign(b.style, { display: "inline-block", width: "8rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)" }); row.append(low, b, high); paint(); new MutationObserver(paint).observe(document.documentElement, { attributeFilter: ["class"] }); return row; }
const greenKey = (box) => legend(box, "0.13", "5 mg of chlorophyll per m³", (u) => green(-0.9 + 1.6 * u));
const repaint = (p) => new MutationObserver(() => p.redraw()).observe(document.documentElement, { attributeFilter: ["class"] });

// ---- the bay from above (real)
function data(box, alt) {
  let k = "day"; const PLACES = [], tools = make("div", box, "tools"), day = slider(tools, "Day", 0, NT - 1, 1, 72, DAY);
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) if (cell(0, j, i) !== 255) PLACES.push([j, i]);
  const seen = (t) => PLACES.reduce((s, [j, i]) => s + (cell(t, j, i) > 0), 0), often = once(() => { const f = new Float64Array(NY * NX); for (const [j, i] of PLACES) for (let t = 0; t < NT; t++) f[j * NX + i] += (cell(t, j, i) > 0) / NT; return f; });
  const chart = (W) => { const L = 34, w = Math.min(W - L - 4, 620); return { L, w, h: (w * NY * KMY) / (NX * KMX) }; };
  const p = plot(make("div", box), alt, (W) => { const { L, w, h } = chart(W), t = day.value; let s = picture(L, 6, w, h, NX, NY, (i, r) => { const j = NY - 1 - r, q = cell(t, j, i); return q === 255 ? LAND() : k === "often" ? green(-0.9 + 3.2 * (often()[j * NX + i] - 0.1)) : q ? green(level(q)) : CLOUD(); });
    for (const lat of [44, 45, 46, 47, 48]) { const y = 6 + h * (1 - ((lat - DATA.south) * 6 + 0.5) / NY); if (y > 0) s += text(L - 5, y + 4, `${lat}°`, "end"); } for (const lon of [9, 7, 5, 3]) s += text(L + (w * ((-lon - DATA.west) * 6 + 0.5)) / NX, h + 22, `${lon}° W`); return [h + 28, s]; });
  const go = choose(box, [["day", "One day"], ["often", "How often we see each place"]], "day", (q) => { k = q; draw(); }), a = greenKey(box), b = legend(box, "10 % of the days", "60 %", (u) => green(-0.9 + 1.6 * u)), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); a.style.display = k === "day" ? "" : "none"; b.style.display = k === "day" ? "none" : ""; const n = seen(day.value); say(out, ...(k === "day" ? [`${DAY(day.value)}: `, [`${count(n)} of 1,353`], n ? " places seen, the rest is under clouds (pale) or land (brown)." : " places. There is no reading at all on this day."] : ["Over the whole spring, a typical place is seen on ", ["one day in three"], ". No place is seen every day."])); };
  day.input.oninput = () => { day.put(); draw(); }; repaint(p); go();
}

// ---- one line through the bay at 45.6° N: 120 days × 54 places (real readings, the settings of the page)
const ROW = 12, G = NT * NX, LINE = once(() => {
  const seen = [], y = [], mean = new Float64Array(NX), n = new Float64Array(NX);
  for (let t = 0; t < NT; t++) for (let i = 0; i < NX; i++) { const q = cell(t, ROW, i); if (q) { mean[i] += level(q); n[i]++; } }
  for (let i = 0; i < NX; i++) mean[i] /= n[i];
  for (let t = 0; t < NT; t++) for (let i = 0; i < NX; i++) { const q = cell(t, ROW, i); if (q) { seen.push(t * NX + i); y.push(level(q) - mean[i]); } }
  const Kt = new Float64Array(NT * NT), Ks = new Float64Array(NX * NX);
  for (let a = 0; a < NT; a++) for (let b = 0; b < NT; b++) Kt[a * NT + b] = Math.exp(-Math.abs(a - b) / MEMORY);
  for (let a = 0; a < NX; a++) for (let b = 0; b < NX; b++) Ks[a * NX + b] = SIZE * SIZE * Math.exp((-KMX * Math.abs(a - b)) / REACH);
  return { seen, y: Float64Array.from(y), mean, Kt, Ks };
});
// vec(L V Rᵀ) for a table V of nt × nx
function sides(left, V, right, nt = NT, nx = NX) { const A = new Float64Array(nt * nx), B = new Float64Array(nt * nx); for (let a = 0; a < nt; a++) for (let b = 0; b < nt; b++) { const g = left[a * nt + b]; if (g) for (let i = 0; i < nx; i++) A[a * nx + i] += g * V[b * nx + i]; } for (let t = 0; t < nt; t++) for (let i = 0; i < nx; i++) { let s = 0; for (let k = 0; k < nx; k++) s += right[i * nx + k] * A[t * nx + k]; B[t * nx + i] = s; } return B; }
const sheet = (p) => { const V = new Float64Array(G); LINE().seen.forEach((k, n) => (V[k] = p[n])); return V; }, everywhere = (p) => sides(LINE().Kt, sheet(p), LINE().Ks);
const apply = (p) => { const F = everywhere(p); return Float64Array.from(LINE().seen, (k, n) => F[k] + NOISE * NOISE * p[n]); };
const inner = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function cholesky(A, n) { for (let j = 0; j < n; j++) { for (let k = 0; k < j; k++) { const g = A[j * n + k]; if (g) for (let i = j; i < n; i++) A[i * n + j] -= g * A[i * n + k]; } const d = Math.sqrt(A[j * n + j]); for (let i = 0; i < j; i++) A[i * n + j] = 0; for (let i = j; i < n; i++) A[i * n + j] /= d; } return A; }
const READY = once(() => {   // P = L Lᵀ + σ_ε² I with 100 columns, by partial Cholesky
  const { seen, Kt, Ks } = LINE(), N = seen.length, R = 100, L = new Float64Array(N * R), d = new Float64Array(N).fill(SIZE * SIZE), s2 = NOISE * NOISE;
  for (let r = 0; r < R; r++) { let m = 0; for (let n = 1; n < N; n++) if (d[n] > d[m]) m = n; const root = Math.sqrt(d[m]), a = Math.floor(seen[m] / NX), i = seen[m] % NX, own = L.slice(m * R, m * R + r); for (let n = 0; n < N; n++) { let v = Kt[Math.floor(seen[n] / NX) * NT + a] * Ks[(seen[n] % NX) * NX + i]; for (let k = 0; k < r; k++) v -= L[n * R + k] * own[k]; L[n * R + r] = v / root; } for (let n = 0; n < N; n++) d[n] = Math.max(0, d[n] - L[n * R + r] ** 2); }
  const C = new Float64Array(R * R); for (let n = 0; n < N; n++) for (let a = 0; a < R; a++) { const g = L[n * R + a]; for (let b = 0; b < R; b++) C[a * R + b] += g * L[n * R + b]; } for (let a = 0; a < R; a++) C[a * R + a] += s2; cholesky(C, R);
  return (r) => { const x = new Float64Array(R); for (let n = 0; n < N; n++) for (let k = 0; k < R; k++) x[k] += L[n * R + k] * r[n]; for (let i = 0; i < R; i++) { for (let k = 0; k < i; k++) x[i] -= C[i * R + k] * x[k]; x[i] /= C[i * R + i]; } for (let i = R - 1; i >= 0; i--) { for (let k = i + 1; k < R; k++) x[i] -= C[k * R + i] * x[k]; x[i] /= C[i * R + i]; } return r.map((v, n) => { let s = v; for (let k = 0; k < R; k++) s -= L[n * R + k] * x[k]; return s / s2; }); };
});
function gradients(b, prepare, tolerance, most, keep) { let v = new Float64Array(b.length), r = b.slice(), z = prepare(r), p = z.slice(), rz = inner(r, z); const size = Math.sqrt(inner(b, b)), left = [1], all = [v]; for (let j = 0; j < most && left[j] > tolerance; j++) { const q = apply(p), a = rz / inner(p, q); v = v.map((u, n) => u + a * p[n]); r = r.map((u, n) => u - a * q[n]); z = prepare(r); const next = inner(r, z); p = z.map((u, n) => u + (next / rz) * p[n]); rz = next; left.push(Math.sqrt(inner(r, r)) / size); if (keep) all.push(v); } return { v, left, all }; }
const RUNS = once(() => ({ plain: gradients(LINE().y, (r) => r.slice(), 1e-6, STEPS, true), ready: gradients(LINE().y, READY(), 1e-6, STEPS, true) }));

// the line as a picture: days to the right, west at the top
const strip = (W, f, holes) => { const L = 44, w = W - L - 4, h = clamp(w * 0.42, 150, 250), seen = new Set(holes ? LINE().seen : []); let s = picture(L, 6, w, h, NT, NX, (t, i) => (holes && !seen.has(t * NX + i) ? CLOUD() : green(LINE().mean[i] + f[t * NX + i]))); for (const [t, m] of MONTHS) s += text(L + (w * t) / NT, h + 22, m, "start"); for (const lon of [9, 6, 3]) s += text(L - 5, 6 + (h * ((-lon - DATA.west) * 6 + 0.5)) / NX + 4, `${lon}° W`, "end"); return { L, w, h, H: h + 28, s }; };

// ---- one product, step by step, on 12 days and 10 places (exact)
function product(box, alt) {
  let step = 0; const T0 = 66, I0 = 18, nt = 12, nx = 10, { mean, Kt, Ks } = LINE(), V = new Float64Array(nt * nx), seen = new Uint8Array(nt * nx), kt = new Float64Array(nt * nt), ks = new Float64Array(nx * nx), eye = new Float64Array(nx * nx);
  for (let t = 0; t < nt; t++) for (let i = 0; i < nx; i++) { const q = cell(T0 + t, ROW, I0 + i); if (q) { seen[t * nx + i] = 1; V[t * nx + i] = level(q) - mean[I0 + i]; } }
  for (let a = 0; a < nt; a++) for (let b = 0; b < nt; b++) kt[a * nt + b] = Kt[a * NT + b]; for (let a = 0; a < nx; a++) { eye[a * nx + a] = 1; for (let b = 0; b < nx; b++) ks[a * nx + b] = Ks[a * NX + b]; }
  const days = sides(kt, V, eye, nt, nx), both = sides(kt, V, ks, nt, nx), n = seen.reduce((a, b) => a + b, 0), WORDS = ["1. The readings", "2. Zeros in the holes", "3. Along the days", "4. Along the places", "5. Pick up"];
  const p = plot(make("div", box), alt, (W) => { const L = 62, c = Math.min((W - L - 6) / nt, 34), F = [V, V, days, both, both][step], top = Math.max(...F.map(Math.abs)); let s = ""; for (let t = 0; t < nt; t++) for (let i = 0; i < nx; i++) { const k = t * nx + i, x = L + t * c, y = 6 + i * c, hole = !seen[k]; s += (step === 0 || step === 4) && hole ? `<rect x="${x + 1}" y="${y + 1}" width="${c - 2}" height="${c - 2}" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>` : `<rect x="${x + 1}" y="${y + 1}" width="${c - 2}" height="${c - 2}" fill="${css(change(F[k] / top))}" stroke="var(--rule)"/>` + (hole && step === 1 ? text(x + c / 2, y + c / 2 + 4, "0") : ""); }
    s += text(L, 6 + nx * c + 16, DAY(T0), "start") + text(L + nt * c, 6 + nx * c + 16, DAY(T0 + nt - 1), "end") + text(L - 6, 6 + c * 0.65, west(I0), "end") + text(L - 6, 6 + c * (nx - 0.35), west(I0 + nx - 1), "end"); return [nx * c + 28, s]; });
  const g = spaced(box), all = WORDS.map((w, i) => button(g, w, () => { step = i; draw(); })), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { all.forEach((b, i) => b.setAttribute("aria-pressed", i === step)); p.redraw(); say(out, ...[["One number for each of the ", [`${n}`], ` cells that we saw. The other ${nt * nx - n} are holes.`], ["Now the table is complete. The zeros are not readings: they are weights, and a weight of zero says nothing."], ["Mix the days within each place, with the ", ["12 × 12"], " matrix. Most holes get a value from the days around them."], ["Mix the places within each day, with the ", ["10 × 10"], " matrix. Now every cell has heard from every reading."], ["Keep the ", [`${n}`], " cells that we saw. These are exactly the numbers that the large matrix would have given."]][step]); }; repaint(p); draw();
}

// ---- when is the detour through the full grid worth it? (exact counts)
function stops(box, alt) {
  const tools = make("div", box, "tools"), size = (e) => { const v = 10 ** e, u = 10 ** Math.floor(Math.log10(v) - 2); return Math.round(v / u) * u; }, T = slider(tools, "Days", 1, 3.6, 0.02, 2.08, (e) => count(size(e))), S = slider(tools, "Places", 1, 4.4, 0.02, 3.13, (e) => count(size(e))), M = slider(tools, "Under clouds", 0, 0.995, 0.005, 0.665, (v) => percent(v, 1));
  const big = (v) => { const k = v >= 1e12 ? [1e12, "trillion"] : v >= 1e9 ? [1e9, "billion"] : v >= 1e6 ? [1e6, "million"] : [1, ""]; return `${k[0] === 1 ? count(v) : num(v / k[0], v / k[0] < 10 ? 1 : 0)} ${k[1]}`.trim(); };
  const p = plot(make("div", box), alt, (W) => { const t = size(T.value), s = size(S.value), g = t * s, mask = g * (t + s), low = Math.log10(mask) - 2.5, high = Math.max(2 * Math.log10(g), Math.log10(mask) + 1) + 0.3, H = 270, f = frame(W, H, [0, 1], [low, high], { yticks: [], xticks: [[0, "0 %"], [0.25, "25 %"], [0.5, "50 %"], [0.75, "75 %"]], x: "share of the cells without a reading", y: "multiplications for one product", left: 40 }); let a = f.s; for (let e = Math.ceil(low); e < high; e += Math.ceil((high - low) / 6)) a += `<line x1="${f.L}" x2="${W - 6}" y1="${f.Y(e)}" y2="${f.Y(e)}" stroke="var(--rule)"/><text x="${f.L - 6}" y="${f.Y(e) + 4}" text-anchor="end">10<tspan dy="-4" font-size="9">${e}</tspan></text>`;
    const xs = range(0, 0.999, 0.003), cost = (v) => clamp(2 * Math.log10((1 - v) * g), low, high), even = 1 - Math.sqrt(1 / t + 1 / s), m = M.value; a += line(path(xs.map(f.X), xs.map((v) => f.Y(cost(v)))), "f1", 2.4) + line(path([f.X(0), f.X(1)], [f.Y(Math.log10(mask)), f.Y(Math.log10(mask))]), "f3", 2.4) + `<line x1="${f.X(m)}" x2="${f.X(m)}" y1="18" y2="${H - 34}" stroke="var(--ink)" stroke-dasharray="3 4"/>` + dot(f.X(m), f.Y(cost(m)), "f1", 5) + dot(f.X(m), f.Y(Math.log10(mask)), "f3", 5); if (even > 0) a += `<circle cx="${f.X(even)}" cy="${f.Y(Math.log10(mask))}" r="7" fill="none" stroke="var(--ink)" stroke-width="1.6"/>`; return [H, a]; });
  key(box, [["f1", "all pairs of readings"], ["f3", "through the full grid"]]); const out = make("div", box, "say"); out.style.minHeight = "5.6em";
  const draw = () => { p.redraw(); const t = size(T.value), s = size(S.value), n = (1 - M.value) * t * s, r = (n * n) / (t * s * (t + s)), even = 1 - Math.sqrt(1 / t + 1 / s); say(out, ...(r >= 1 ? ["The full grid needs ", [`${num(r, r < 10 ? 1 : 0)} times fewer`], " multiplications"] : ["The full grid needs ", [`${num(1 / r, 1 / r < 10 ? 1 : 0)} times more`], " multiplications"]), ` than all pairs of the ${count(n)} readings. The two are even at `, [percent(even, 1)], " holes (the circle). To store the matrices takes ", [big(t * t + s * s)], " numbers against ", [big(n * n)], "."); };
  for (const q of [T, S, M]) q.input.oninput = () => { q.put(); draw(); }; draw();
}

// ---- conjugate gradients on the line (exact)
function steps(box, alt) {
  let k = "ready"; const wait = make("div", box, "say", "Working…"); setTimeout(() => {
    const runs = RUNS(), exact = everywhere(runs.ready.v), tools = make("div", box, "tools"), j = slider(tools, "Steps", 0, STEPS, 1, 10, count); wait.remove(); let f;
    const p = plot(make("div", box), alt, (W) => { const b = strip(W, f, false); return [b.H, b.s]; });
    const q = plot(make("div", box), "The residual against the number of steps, plain and prepared", (W) => { const g = frame(W, 190, [0, STEPS], [-6, 0.2], { yticks: [], xticks: range(0, 200, 100).map((v) => [v, `${v}`]), x: "steps", y: "residual, as a part of the readings", left: 44 }); let s = g.s; for (const e of [0, -2, -4, -6]) s += `<line x1="44" x2="${W - 6}" y1="${g.Y(e)}" y2="${g.Y(e)}" stroke="var(--rule)"/><text x="38" y="${g.Y(e) + 4}" text-anchor="end">${e === 0 ? "1" : `10<tspan dy="-4" font-size="9">−${-e}</tspan>`}</text>`; for (const [n, c] of [["plain", "f1"], ["ready", "f3"]]) { const y = runs[n].left.map((v) => g.Y(Math.max(-6, Math.log10(v)))); s += line(path(y.map((_, i) => g.X(i)), y), c, k === n ? 2.6 : 1.4); } const l = runs[k].left, at_ = Math.min(j.value, l.length - 1); return [190, s + dot(g.X(at_), g.Y(Math.max(-6, Math.log10(l[at_]))), k === "plain" ? "f1" : "f3", 5.5)]; });
    key(box, [["f1", "plain steps"], ["f3", "prepared with 100 columns"]]); const go = choose(box, [["plain", "Plain steps"], ["ready", "Prepared first"]], "ready", (v) => { k = v; draw(); }); greenKey(box); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
    const draw = () => { const r = runs[k], n = Math.min(j.value, r.all.length - 1); f = everywhere(r.all[n]); p.redraw(); q.redraw(); const off = Math.sqrt(f.reduce((s, v, i) => s + (v - exact[i]) ** 2, 0) / G); say(out, `After ${n} steps the residual is `, [r.left[n] < 0.01 ? `${num(r.left[n] * 10 ** Math.ceil(-Math.log10(r.left[n])), 1)} · 10⁻${[..."" + Math.ceil(-Math.log10(r.left[n]))].map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("")}` : num(r.left[n], 2)], ". A typical cell is ", [10 ** off - 1 < 1e-4 ? "less than 0.01 %" : percent(10 ** off - 1, off < 0.004 ? 2 : 1)], " away from the finished map."); };
    j.input.oninput = () => { j.put(); draw(); }; repaint(p); go(); }, 30);
}

// ---- the best guess and possible blooms on the line (exact)
function draws(box, alt) {
  let k = "best", seed = 3, kept = [], place = 27, took = 0; const wait = make("div", box, "say", "Working…"); setTimeout(() => {
    const { seen, y, mean, Kt, Ks } = LINE(), best = everywhere(RUNS().ready.v), Lt = cholesky(Kt.slice(), NT), Ls = cholesky(Ks.slice(), NX), flat = sheet(y), has = new Set(seen); wait.remove();
    const bloom = () => { const t0 = performance.now(), z = dice(seed++), f0 = sides(Lt, Float64Array.from({ length: G }, z), Ls), miss = Float64Array.from(seen, (c, n) => y[n] - f0[c] - NOISE * z()), fix = everywhere(gradients(miss, READY(), 1e-4, 1000, false).v); took = performance.now() - t0; kept = [f0.map((v, i) => v + fix[i]), ...kept].slice(0, 8); };
    const p = plot(make("div", box), alt, (W) => { const b = strip(W, k === "seen" ? flat : k === "best" ? best : kept[0], k === "seen"), y_ = 6 + (b.h * (place + 0.5)) / NX; return [b.H, b.s + `<line x1="${b.L}" x2="${b.L + b.w}" y1="${y_}" y2="${y_}" stroke="#fff" stroke-width="3" opacity="0.7"/><line x1="${b.L}" x2="${b.L + b.w}" y1="${y_}" y2="${y_}" stroke="#c2187f" stroke-width="1.6"/>`]; });
    const go = choose(box, [["seen", "What the satellite saw"], ["best", "The best guess"], ["bloom", "A possible spring"]], "best", (v) => { k = v; if (v === "bloom" && !kept.length) bloom(); draw(); }); greenKey(box);
    const tools = make("div", box, "tools"), where = slider(tools, "The pink line", 0, NX - 1, 1, place, west);
    const q = plot(make("div", box), "Chlorophyll at one place over the spring: the readings as dots, the best guess as a line and possible springs as thin lines", (W) => { const g = frame(W, 230, [0, NT - 1], [-1.05, 0.95], { yticks: [], xticks: MONTHS.map(([t, m]) => [t + 6, m]), x: "2021", y: "chlorophyll at this place, mg/m³", left: 44 }), xs = range(0, NT - 1, 1), Y_ = (v) => g.Y(clamp(v, -1.05, 0.95)), at_ = (f) => path(xs.map(g.X), xs.map((t) => Y_(mean[place] + f[t * NX + place]))); let s = g.s; for (const v of [0.1, 0.3, 1, 3]) s += `<line x1="44" x2="${W - 6}" y1="${g.Y(Math.log10(v))}" y2="${g.Y(Math.log10(v))}" stroke="var(--rule)"/>` + text(38, g.Y(Math.log10(v)) + 4, `${v}`, "end"); for (const f of kept) s += line(at_(f), "f1", 1.1, 'opacity="0.6"'); s += line(at_(best), "f4", 2.4); for (const t of xs) if (has.has(t * NX + place)) s += dot(g.X(t), Y_(mean[place] + flat[t * NX + place]), "ink", 3); return [230, s]; });
    key(box, [["ink", "readings", "dot"], ["f4", "the best guess"], ["f1", "possible springs"]]); button(spaced(box), "Draw another one", () => { bloom(); k = "bloom"; box.querySelectorAll("button[aria-pressed]").forEach((b) => b.setAttribute("aria-pressed", b.textContent === "A possible spring")); draw(); }); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
    const draw = () => { p.redraw(); q.redraw(); const n = range(0, NT - 1, 1).filter((t) => has.has(t * NX + place)).length; say(out, `This place was seen on `, [`${n} of 120`], " days.", ...(kept.length ? [" The last draw needed one solve, and your browser took ", [`${count(Math.max(1, took))} ms`], "."] : [" Draw a few springs: they agree where there are dots and spread where there are none."])); };
    where.input.oninput = () => { where.put(); place = where.value; draw(); }; repaint(p); go(); }, 60);
}

// ---- the error under borrowed clouds, and the clock (fits/hidden.json and fits/times.csv)
function cloud(box, alt) {
  let k = "age"; const WAYS = [["mean", "f3", "the mean of the place"], ["last", "f1", "the last thing we saw"], ["line", "ink", "a straight line in time"], ["day", "muted", "only the same day"], ["dineof", "f2", "patterns (DINEOF)"], ["grid", "f4", "this page"]];
  const p = plot(make("div", box), alt, (W) => {
    const rows = k === "age" ? DATA.hidden.by_age : DATA.hidden.by_round, high = 0.05 * Math.ceil(20 * Math.max(...rows.flatMap((q) => WAYS.map(([w]) => q[w]))) + 0.2), names = k === "age" ? rows.map((q) => (q.to === null ? `${q.from}+` : q.from === q.to ? `${q.from}` : `${q.from} to ${q.to}`)) : rows.map((_, i) => `round ${i + 1}`);
    const f = frame(W, 260, [-0.4, rows.length - 0.6], [0, high], { yticks: range(0, high, 0.1), digits: 1, xticks: names.map((n, i) => [i, n]), x: k === "age" ? "days since the place was last seen" : "", y: "typical error, log₁₀ units", left: 36 });
    return [260, f.s + WAYS.map(([w, c]) => line(path(rows.map((_, i) => f.X(i)), rows.map((q) => f.Y(q[w]))), c, w === "grid" ? 3 : 1.8) + rows.map((q, i) => dot(f.X(i), f.Y(q[w]), c, 3)).join("")).join("")];
  });
  key(box, WAYS.map(([, c, w]) => [c, w])); const out = make("div", box, "say"), draw = () => { p.redraw(); const a = DATA.hidden.by_age[0]; say(out, ...(k === "age" ? [`Of the ${count(DATA.hidden.cells)} hidden cells, `, [percent(a.cells / DATA.hidden.cells)], " had been seen on the day before."] : ["Four rounds with ten hidden days each."])); };
  choose(box, [["age", "By how long ago we saw it"], ["round", "By round"]], "age", (v) => { k = v; draw(); })();
}
function clock(box, alt) {
  const WAYS = [["patch", "f2", "patch every hole"], ["grid", "f3", "through the full grid"], ["pairs", "f1", "all pairs, same steps"], ["factor", "ink", "all pairs, factored"]], all = WAYS.flatMap(([w]) => DATA.times[w]), low = Math.floor(2 * Math.log10(Math.min(...all))) / 2, high = Math.ceil(2 * Math.log10(Math.max(...all))) / 2;
  plot(make("div", box), alt, (W) => { const f = frame(W, 270, [0, 1], [low, high], { yticks: [], xticks: [[0, "0 %"], [0.25, "25 %"], [0.5, "50 %"], [0.75, "75 %"]], x: "share of the cells without a reading", y: "seconds for the weights", left: 46 }); let s = f.s; for (let e = Math.ceil(low); e <= high; e++) s += `<line x1="46" x2="${W - 6}" y1="${f.Y(e)}" y2="${f.Y(e)}" stroke="var(--rule)"/>` + text(40, f.Y(e) + 4, num(10 ** e, Math.max(0, -e)), "end");
    const x = f.X(DATA.times.even); s += `<line x1="${x}" x2="${x}" y1="18" y2="236" stroke="var(--ink)" stroke-dasharray="3 4"/>`; return [270, s + WAYS.map(([w, c]) => line(path(DATA.times.share.map(f.X), DATA.times[w].map((v) => f.Y(Math.log10(v)))), c, 2.2) + DATA.times.share.map((v, i) => dot(f.X(v), f.Y(Math.log10(DATA.times[w][i])), c, 2.6)).join("")).join("")]; });
  key(box, WAYS.map(([, c, w]) => [c, w])); say(make("div", box, "say"), `${DATA.times.days} days and ${DATA.times.places} places, on four cores. The dashed line is the border from the count, `, [percent(DATA.times.even, 1)], ".");
}
const FIGURES = { data, product, stops, steps, draws, cloud, clock };
