// The figures of the page on Vecchia's approximation: DATA is written by draw.py, the small tools come from the introduction
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
// ---- the tropical Pacific, 150° E to 70° W, 30° S to 30° N, down to 1,500 m
const [WEST, EAST, SOUTH, NORTH] = [150, 290, -30, 30], T0 = DATA.settings, REACH = [T0.east, T0.north, T0.down], SIZE2 = T0.size ** 2, NOISE2 = T0.noise ** 2, ALL = DATA.bottles;
const LON = Float32Array.from(unpack(DATA.lon, Uint16Array), (v) => v / 2000 + 245), LAT = Float32Array.from(unpack(DATA.lat, Uint16Array), (v) => v / 2000 - 5), DEP = Float32Array.from(unpack(DATA.dep, Uint16Array), (v) => v / 20);
const CAST = unpack(DATA.stat, Uint16Array), RANK = { spread: unpack(DATA.spread, Uint16Array), random: unpack(DATA.random, Uint16Array) }, CELLS = DATA.cells.map((c) => unpack(c, Uint8Array));
{ const by = range(0, DATA.N - 1, 1).sort((a, b) => DEP[a] - DEP[b] || LAT[a] - LAT[b]), r = new Uint16Array(DATA.N); by.forEach((i, k) => (r[i] = k)); RANK.depth = r; }
const hex = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16)); };
const mix = (a, b, t) => a.map((v, k) => Math.round(v + (b[k] - v) * clamp(t, 0, 1)));
const both = (t) => mix(hex("paper"), hex(t < 0 ? "f4" : "f1"), 0.1 + 0.9 * Math.abs(t));   // −1 blue, 0 pale, 1 orange
const breath = (o) => `rgb(${both((100 - o) / 100)})`;   // little oxygen is orange, much is blue
const onTheme = (act) => new MutationObserver(act).observe(document.documentElement, { attributeFilter: ["class", "data-theme"] });
function scale(parent, low, high, colour) { const g = make("div", parent, "line"); g.style.cssText = "display:flex;gap:0.5rem;align-items:center;margin:0.3rem 0"; make("span", g, "", low); const c = make("span", g); c.style.cssText = "flex:0 1 9rem;height:9px;border-radius:2px"; const paint = () => (c.style.background = `linear-gradient(90deg, ${range(0, 10, 1).map((k) => colour(k / 10)).join(",")})`); paint(); onTheme(paint); make("span", g, "", high); }
const oxygenScale = (box) => scale(box, "0", "200 µmol/kg", (t) => breath(200 * t));
const lonName = (l) => (l === 180 ? "180°" : l < 180 ? `${l}° E` : `${360 - l}° W`), latName = (l) => (l === 0 ? "0°" : l > 0 ? `${l}° N` : `${-l}° S`), depName = (d) => (d ? `${count(d)} m` : "0");
const spot = (g, x, y, r, colour, edge) => { g.fillStyle = colour; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); if (edge) { g.strokeStyle = edge; g.lineWidth = 1.2; g.stroke(); } };
// a canvas with axes; `high` is the value at the top, so a depth can grow downwards
function panel(parent, alt, H, [x0, x1], [low, high], o, paint) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => {
    const W = c.clientWidth; if (!W) return; width = W; const h = typeof H === "function" ? H(W) : H, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), L = o.left ?? 56, B = 20;
    c.width = W * d; c.height = h * d; c.style.height = h + "px"; g.scale(d, d);
    const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - 6), Y = (v) => 6 + ((high - v) / (high - low)) * (h - B - 6);
    g.save(); g.beginPath(); g.rect(L, 6, W - L - 6, h - B - 6); g.clip(); g.fillStyle = `rgb(${mix(hex("paper"), hex("muted"), 0.07)})`; g.fillRect(0, 0, W, h); paint(g, X, Y, W); g.restore();
    g.fillStyle = ink("muted"); g.font = "12px ui-sans-serif, system-ui, sans-serif"; g.textBaseline = "middle"; g.textAlign = "right"; for (const v of o.ys) g.fillText(o.yname(v), L - 5, clamp(Y(v), 11, h - B - 2));
    g.textAlign = "center"; const xs = (W < 300 && o.xs.length > 3) || (W < 420 && o.xs.length > 5) ? o.xs.filter((_, k) => k % 2 === 0) : o.xs; for (const v of xs) { const s = o.xname(v), half = g.measureText(s).width / 2; g.fillText(s, clamp(X(v), half, W - half), h - 8); }
  };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw, c };
}
const ocean = (parent, alt, paint) => panel(parent, alt, (W) => (W - 62) * (60 / 140) + 26, [WEST, EAST], [SOUTH, NORTH], { xs: [160, 180, 200, 220, 240, 260, 280], xname: lonName, ys: [-20, 0, 20], yname: latName }, (g, X, Y, W) => {
  paint(g, X, Y, W); g.fillStyle = `rgb(${mix(hex("paper"), hex("muted"), 0.42)})`; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(X(r[i]), Y(r[i + 1])); g.closePath(); g.fill(); }
});
const DEEP = { ys: [0, 500, 1000, 1500], yname: depName, xname: latName };

// ---- what we have (real readings)
function data(box, alt) {
  let level = 1; make("b", box, "title", "Seen from above");
  const m = ocean(box, alt, (g, X, Y) => { CELLS[level].forEach((v, k) => { if (v === 255) return; const x = WEST + 2 * (k % 70), y = SOUTH + 2 * Math.floor(k / 70); g.fillStyle = breath(v); g.fillRect(X(x), Y(y + 2), X(x + 2) - X(x) + 0.5, Y(y) - Y(y + 2) + 0.5); }); });
  const go = choose(box, DATA.levels.map(([w], k) => [k, w]), 1, (k) => { level = k; m.redraw(); say(out, [count(DATA.levels[k][1])], ` bottles from ${DATA.levels[k][0]}, averaged in squares of 2°. `, [`${num((100 * DATA.levels[k][2]) / 2100, 0)} %`], " of the squares have at least one."); });
  const out = make("div", box, "say"); go(); make("b", box, "title", "One cruise, seen from the side").style.marginTop = "1rem";
  const { lat, dep, o } = DATA.sec; panel(box, alt, 230, [-30, 23], [1500, 0], { ...DEEP, xs: [-20, -10, 0, 10, 20] }, (g, X, Y, W) => lat.forEach((l, i) => spot(g, X(l), Y(dep[i]), W < 400 ? 2 : 2.8, breath(o[i]))));
  oxygenScale(box); say(make("div", box, "say"), "Cruise along about 110° W, November 2016 to January 2017: ", [`${DATA.sec.stations}`], " stations and ", [count(lat.length)], " bottles.");
}

// ---- who is close (computed here)
const cov = (i, j) => { const r = Math.sqrt(3 * (((LON[i] - LON[j]) * 111.2) / REACH[0]) ** 2 + 3 * (((LAT[i] - LAT[j]) * 111.2) / REACH[1]) ** 2 + 3 * ((DEP[i] - DEP[j]) / REACH[2]) ** 2); return SIZE2 * (1 + r) * Math.exp(-r); };
const km = (i, j) => Math.hypot((LON[i] - LON[j]) * 111.2, (LAT[i] - LAT[j]) * 111.2, (DEP[i] - DEP[j]) / 1000);
function solveSmall(M, b) { const n = b.length, A = M.map((r, i) => [...r, b[i]]); for (let i = 0; i < n; i++) for (let k = i + 1; k < n; k++) { const f = A[k][i] / A[i][i]; for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j]; } const x = Array(n); for (let i = n - 1; i >= 0; i--) { let s = A[i][n]; for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j]; x[i] = s / A[i][i]; } return x; }
function hears(i, list) { const M = list.map((a, p) => list.map((b, q) => cov(a, b) + (p === q ? NOISE2 : 0))), k = list.map((a) => cov(i, a)), b = list.length ? solveSmall(M, k) : []; return { b, d: SIZE2 + NOISE2 - b.reduce((s, v, p) => s + v * k[p], 0) }; }
const nearest = (lat, dep) => { let best = 0, gap = 1e9; for (let i = 0; i < DATA.N; i++) { const q = Math.hypot((LAT[i] - lat) / 9, (DEP[i] - dep) / 250) + Math.abs(LON[i] - 250) / 40; if (q < gap) { gap = q; best = i; } } return best; };
const twoViews = (box, alt, paint) => { const two = make("div", box, "row"), cells = ["Seen from above", "Seen from the side"].map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); two.style.setProperty("--n", 2);
  const above = panel(cells[0], alt, 250, [244.5, 262.5], [-5.5, 20.5], { xs: [250, 260], xname: lonName, ys: [0, 10, 20], yname: latName }, (g, X, Y) => paint(g, (i) => X(LON[i]), (i) => Y(LAT[i])));
  const side = panel(cells[1], alt, 250, [-5.5, 20.5], [1500, -20], { ...DEEP, xs: [0, 10, 20] }, (g, X, Y) => paint(g, (i) => X(LAT[i]), (i) => Y(DEP[i])));
  return { side, redraw() { above.redraw(); side.redraw(); } }; };
function listen(box, alt) {
  let how = "k", i = nearest(9, 420), list = [];
  const tools = make("div", box, "tools"), m = slider(tools, "Neighbours", 1, 30, 1, 10, (v) => `${v}`);
  const v = twoViews(box, alt, (g, X, Y) => { const grey = `rgb(${mix(hex("paper"), hex("muted"), 0.35)})`; for (let j = 0; j < DATA.N; j++) spot(g, X(j), Y(j), 1.1, grey); g.strokeStyle = ink("f1"); g.lineWidth = 1; for (const j of list) { g.beginPath(); g.moveTo(X(i), Y(i)); g.lineTo(X(j), Y(j)); g.stroke(); } for (const j of list) spot(g, X(j), Y(j), 3.6, ink("f1"), ink("paper")); spot(g, X(i), Y(i), 5, ink("ink"), ink("paper")); });
  key(box, [["ink", "the bottle that listens", "dot"], ["f1", "its neighbours", "dot"], ["muted", "all others", "dot"]]);
  const go = choose(box, [["k", "Closest for the kernel"], ["km", "Closest in km"]], "k", (k) => { how = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { list = range(0, DATA.N - 1, 1).filter((j) => j !== i).map((j) => [how === "k" ? -cov(i, j) : km(i, j), j]).sort((a, b) => a[0] - b[0]).slice(0, m.value).map((q) => q[1]); v.redraw(); const casts = new Set(list.map((j) => CAST[j])).size; say(out, `A bottle at ${latName(Math.round(LAT[i]))}, ${count(DEP[i])} m. It listens to `, [`${m.value}`], ` ${m.value === 1 ? "bottle" : "bottles"} from `, [`${casts}`], ` ${casts === 1 ? "station" : "stations"}, and its own value is then known to within `, [`± ${num(Math.sqrt(hears(i, list).d), 1)}`], " µmol/kg (", num(Math.sqrt(NOISE2), 0), " of it is the noise)."); };
  m.input.oninput = () => { m.put(); draw(); }; const pick = (e) => { const r = v.side.c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; i = nearest(-5.5 + ((x - 56) / (r.width - 62)) * 26, ((y - 6) / (r.height - 26)) * 1500); draw(); }; v.side.c.style.cursor = "pointer"; v.side.c.addEventListener("click", pick); go();
}

// ---- in which order (computed)
const ORDERS = [["spread", "Spread out", "f3"], ["random", "Random", "f4"], ["depth", "From the top down", "f1"]];
function order(box, alt) {
  let how = "spread", i = 0, list = []; const STEPS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000];
  const tools = make("div", box, "tools"), n = slider(tools, "Reading number", 0, 10, 1, 6, (v) => count(STEPS[v]));
  const v = twoViews(box, alt, (g, X, Y) => { const r = RANK[how], upTo = STEPS[n.value] - 1; for (let j = 0; j < DATA.N; j++) if (r[j] < upTo) spot(g, X(j), Y(j), upTo < 300 ? 2.4 : 1.3, `rgb(${mix(hex("paper"), hex("muted"), 0.55)})`); g.strokeStyle = ink("f1"); for (const j of list) { g.beginPath(); g.moveTo(X(i), Y(i)); g.lineTo(X(j), Y(j)); g.stroke(); } for (const j of list) spot(g, X(j), Y(j), 3.6, ink("f1"), ink("paper")); spot(g, X(i), Y(i), 5, ink("ink"), ink("paper")); });
  key(box, [["ink", "the reading whose turn it is", "dot"], ["f1", "the 10 it listens to", "dot"], ["muted", "others before it", "dot"]]);
  const go = choose(box, ORDERS.map(([k, w]) => [k, w]), "spread", (k) => { how = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  make("b", box, "title", "What each order costs").style.marginTop = "0.8rem";
  const p = plot(make("div", box), alt, (W) => { const L10 = Math.log10, f = frame(W, 230, [0, L10(80)], [0.5, 3.4], { left: 48, yticks: [], xticks: DATA.ms.map((q) => [L10(q), `${q}`]), x: "number of neighbours", y: "nats lost against the true kernel" }); let s = f.s; for (const t of [1, 2, 3]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(t)}" y2="${f.Y(t)}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(t) + 4, count(10 ** t), "end"); for (const [k, , c] of ORDERS) { const xs = DATA.ms.map((q) => f.X(L10(q))), ys = DATA.kl[k].map((q) => f.Y(L10(q))); s += line(path(xs, ys), c, k === how ? 3.4 : 1.8) + xs.map((x, t) => dot(x, ys[t], c, k === how ? 4 : 2.6)).join(""); } return [230, s]; });
  key(box, ORDERS.map(([, w, c]) => [c, w]));
  const draw = () => { const r = RANK[how], t = STEPS[n.value] - 1; i = r.indexOf(t); list = range(0, DATA.N - 1, 1).filter((j) => r[j] < t).map((j) => [-cov(i, j), j]).sort((a, b) => a[0] - b[0]).slice(0, 10).map((q) => q[1]); v.redraw(); p.redraw(); say(out, "After its neighbours, this reading is known to within ", [`± ${num(Math.sqrt(hears(i, list).d), 1)}`], " µmol/kg. With 10 neighbours for everybody, this order loses ", [`${count(DATA.kl[how][3])} nats`], "."); };
  n.input.oninput = () => { n.put(); draw(); }; go();
}

// ---- the table and its inverse for 48 readings (computed here)
const inverse = (M) => { const n = M.length, A = M.map((r, i) => [...r, ...r.map((_, j) => +(i === j))]); for (let k = 0; k < n; k++) { const p = A[k][k]; for (let j = 0; j < 2 * n; j++) A[k][j] /= p; for (let i = 0; i < n; i++) if (i !== k) { const f = A[i][k]; if (f) for (let j = 0; j < 2 * n; j++) A[i][j] -= f * A[k][j]; } } return A.map((r) => r.slice(n)); };
function matrix(box, alt) {
  const T = DATA.toy, n = T.length, A = T.map((a, p) => T.map((b, q) => cov(a, b) + (p === q ? NOISE2 : 0))), P = inverse(A), tools = make("div", box, "tools"), m = slider(tools, "Neighbours", 1, 47, 1, 5, (v) => `${v}`);
  const top = P.reduce((s, r, i) => Math.max(s, ...r.map((v, j) => (i === j ? 0 : Math.abs(v) / Math.sqrt(P[i][i] * P[j][j])))), 0);
  let B, V; const two = make("div", box, "row"); two.style.setProperty("--n", 3);
  const show = [["The weights: I − B", () => B, 0], ["The simpler precision", () => V, 1], ["The true precision", () => P, 1]].map(([w, get]) => { const c = make("div", two); make("b", c, "", w); const v = make("canvas", c); v.setAttribute("role", "img"); v.setAttribute("aria-label", alt); v.style.maxWidth = "17rem"; v.style.aspectRatio = "1"; v.style.imageRendering = "pixelated"; const paint = () => { v.width = v.height = n * 6; const g = v.getContext("2d"), M = get(); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const q = M[i][j], z = q === 0; g.fillStyle = z ? `rgb(${mix(hex("paper"), hex("muted"), 0.07)})` : i === j ? ink("ink") : `rgb(${both(M === B ? q / 0.6 : q / Math.sqrt(M[i][i] * M[j][j]) / top)})`; g.fillRect(j * 6, i * 6, 6, 6); } }; onTheme(paint); return paint; });
  scale(box, "pulls together", "pushes apart", (t) => `rgb(${both(2 * t - 1)})`); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => {
    B = range(0, n - 1, 1).map(() => Array(n).fill(0)); const d = []; for (let i = 0; i < n; i++) { const list = range(0, i - 1, 1).filter(() => i > 0).sort((a, b) => A[i][b] - A[i][a]).slice(0, m.value), h = hears(T[i], list.map((j) => T[j])); B[i][i] = 1; list.forEach((j, k) => (B[i][j] = -h.b[k])); d.push(h.d); }
    V = range(0, n - 1, 1).map((i) => range(0, n - 1, 1).map((j) => { let s = 0; for (let k = Math.max(i, j); k < n; k++) s += (B[k][i] * B[k][j]) / d[k]; return s; }));
    show.forEach((q) => q()); let filled = 0; for (const r of V) for (const v of r) filled += v !== 0; let loga = 0; const C = A.map((r) => [...r]); for (let k = 0; k < n; k++) { loga += Math.log(C[k][k]); for (let i = k + 1; i < n; i++) { const f = C[i][k] / C[k][k]; for (let j = k; j < n; j++) C[i][j] -= f * C[k][j]; } }
    const kl = Math.max(0, (d.reduce((s, v) => s + Math.log(v), 0) - loga) / 2); say(out, "Filled entries of the simpler precision: ", [`${num((100 * filled) / n / n, 0)} %`], ". Lost against the true kernel: ", [`${num(kl, kl < 0.1 ? 3 : 1)} nats`], m.value === 47 ? ". Everybody listens to everybody before them, so nothing is lost." : ".");
  };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- the section at 110° W, exact and with neighbours (from fits/explain.*)
const SECT = Object.fromEntries(Object.entries(DATA.maps).map(([k, s]) => [k, Float32Array.from(unpack(s, Int16Array), (v) => v / 10)]));
function section(box, alt) {
  const tools = make("div", box, "tools"), m = slider(tools, "Neighbours", 0, 7, 1, 2, (v) => `${DATA.ms[v]}`), two = make("div", box, "row"); two.style.setProperty("--n", 2);
  const view = (w, get, colour) => { const c = make("div", two); make("b", c, "", w); return panel(c, alt, 230, [-5, 20], [1500, 0], { ...DEEP, xs: [0, 10, 20] }, (g, X, Y) => { const F = get(), w1 = X(0.5) - X(0) + 0.7, h1 = Y(30) - Y(0) + 0.7; for (let d = 0; d < 51; d++) for (let l = 0; l < 51; l++) { g.fillStyle = colour(F(d * 51 + l)); g.fillRect(X(-5 + l / 2) - w1 / 2, Y(d * 30) - h1 / 2, w1, h1); } }); };
  const now = () => SECT[DATA.ms[m.value]], a = view("Oxygen, with these neighbours", () => { const F = now(); return (k) => F[k]; }, breath), b = view("Minus the exact answer", () => { const F = now(), E = SECT.exact; return (k) => F[k] - E[k]; }, (v) => `rgb(${both(-v / 20)})`);
  const g = make("div", box, "row"); g.style.setProperty("--n", 2); oxygenScale(make("div", g)); scale(make("div", g), "−20", "+20 µmol/kg", (t) => `rgb(${both(1 - 2 * t)})`);
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { a.redraw(); b.redraw(); say(out, "Typical distance from the exact map: ", [`${num(DATA.rmse[m.value], 1)} µmol/kg`], ". Mean error bar: ", [`${num(DATA.sd[m.value], 1)}`], `, and ${num(DATA.sdx, 1)} for the exact answer.`); }; m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- compare with the kernel that we meant (computed)
function judge(box, alt) {
  let m = "10"; const two = make("div", box, "row"); two.style.setProperty("--n", 2); const [l, r] = ["The kernel, pair by pair", "What it does to the map"].map((w) => { const c = make("div", two); make("b", c, "", w); return c; });
  const p = plot(make("div", l), alt, (W) => { const f = frame(W, 240, [0, 4], [0, 1.1], { left: 34, yticks: [0, 0.5, 1], digits: 1, xticks: range(0, 4, 1).map((v) => [v, `${v}`]), x: "distance in lengthscales", y: "covariance, share of the variance" }); let s = f.s; DATA.pr.forEach((d, i) => { if (d <= 4) s += `<circle cx="${f.X(d).toFixed(1)}" cy="${f.Y(clamp(DATA.pair[m][i], -0.02, 1.1)).toFixed(1)}" r="1.6" fill="var(--f1)" opacity="0.55"/>`; }); const xs = range(0, 4, 0.05); s += line(path(xs.map(f.X), xs.map((d) => f.Y((1 + Math.sqrt(3) * d) * Math.exp(-Math.sqrt(3) * d)))), "ink", 2); return [240, s]; });
  key(l, [["ink", "the kernel we meant"], ["f1", "the kernel we got", "dot"]]);
  const L10 = Math.log10; plot(make("div", r), alt, (W) => { const f = frame(W, 240, [0, L10(80)], [0, 16], { left: 34, yticks: [0, 5, 10, 15], digits: 0, xticks: DATA.ms.map((q) => [L10(q), `${q}`]), x: "number of neighbours", y: "µmol/kg" }), xs = DATA.ms.map((q) => f.X(L10(q))); return [240, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.sdx)}" y2="${f.Y(DATA.sdx)}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + line(path(xs, DATA.sd.map(f.Y)), "f4", 2.4) + line(path(xs, DATA.rmse.map(f.Y)), "f1", 2.4) + xs.map((x, i) => dot(x, f.Y(DATA.sd[i]), "f4") + dot(x, f.Y(DATA.rmse[i]), "f1")).join("")]; });
  key(r, [["f1", "distance from the exact map"], ["f4", "mean error bar"], ["ink", "error bar of the exact answer"]]);
  const out = make("div", box, "say"), go = choose(box, ["5", "10", "30", "80"].map((k) => [k, `${k} neighbours`]), "10", (k) => { m = k; p.redraw(); const far = DATA.pair[k].map((v, i) => Math.abs(v - DATA.pk[i])); say(out, `With ${k} neighbours, the covariance of a random pair is off by `, [`${num(100 * Math.sqrt(far.reduce((s, v) => s + v * v, 0) / far.length), 1)} %`], " of the variance (root mean square over 1,500 pairs)."); }); box.append(out); go();
}

// ---- memory and work (counted)
function cost(box, alt) {
  const tools = make("div", box, "tools"), m = slider(tools, "Neighbours", 5, 80, 5, 30, (v) => `${v}`), two = make("div", box, "row"), L10 = Math.log10; two.style.setProperty("--n", 2);
  const flops = (k) => k ** 3 / 3 + 25 * k * k, view = (w, hi, lo, dense, few, names) => { const c = make("div", two); make("b", c, "", w); return plot(make("div", c), alt, (W) => { const f = frame(W, 240, [3, 6], [lo, hi], { left: 58, yticks: [], xticks: [[3, "1,000"], [4, "10,000"], [5, "100,000"], [5.86, "1 million"]], x: "readings" , y: " " }), xs = [3, 6]; let s = f.s; for (const [v, t] of names) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(v) + 4, t, "end"); const x = f.X(L10(ALL)); s += `<line x1="${x}" x2="${x}" y1="${f.Y(hi)}" y2="${f.Y(lo)}" stroke="var(--ink)" stroke-dasharray="3 4"/>`; return [240, s + line(path(xs.map(f.X), xs.map((v) => f.Y(clamp(dense(v), lo, hi + 9)))), "f1", 2.6) + line(path(xs.map(f.X), xs.map((v) => f.Y(few(v)))), "f4", 2.6)]; }); };
  const a = view("Memory", 13, 5, (v) => L10(8) + 2 * v, (v) => L10(16 * m.value) + v, [[6, "1 MB"], [9, "1 GB"], [12, "1 TB"]]), b = view("Work for one score", 18, 6, (v) => 3 * v - L10(3), (v) => L10(flops(m.value)) + v, [[9, "10⁹"], [12, "10¹²"], [15, "10¹⁵"], [18, "10¹⁸"]]);
  key(box, [["f1", "all pairs, factored"], ["f4", "a few neighbours each"], ["ink", `our ${count(ALL)} bottles`]]); const out = make("div", box, "say"); const draw = () => { a.redraw(); b.redraw(); say(out, "For our bottles: ", [`${num((16 * m.value * ALL) / 1e6, 0)} MB`], " instead of ", num((8 * ALL ** 2) / 1e9, 0), " GB, and ", [`${count((ALL ** 2 / 3) / flops(m.value))} times`], " less work, once the neighbours are found."); }; m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- where the layer begins (from the draws in fits/maps.npz)
function result(box, alt) {
  const L = DATA.layer, [top, low, high, share] = ["top", "low", "high", "share"].map((k) => unpack(L[k], Int16Array)); let show = "top", pick = null;
  const at = (x, y) => Math.floor((y - SOUTH) / 2) * 70 + Math.floor((x - WEST) / 2), have = (k) => share[k] >= 50;
  const colour = { top: (k) => both((450 - top[k]) / 400), bar: (k) => mix(hex("paper"), hex("f2"), 0.08 + (high[k] - low[k]) / 2 / 160), share: (k) => mix(hex("paper"), hex("f1"), share[k] / 100) };
  const m = ocean(box, alt, (g, X, Y) => {
    for (let k = 0; k < 2100; k++) { if (show === "share" ? share[k] < 1 : !have(k)) continue; const x = WEST + 2 * (k % 70), y = SOUTH + 2 * Math.floor(k / 70); g.fillStyle = `rgb(${colour[show](k)})`; g.fillRect(X(x), Y(y + 2), X(x + 2) - X(x) + 0.5, Y(y) - Y(y + 2) + 0.5); }
    if (pick !== null) { const x = WEST + 2 * (pick % 70), y = SOUTH + 2 * Math.floor(pick / 70); g.strokeStyle = ink("ink"); g.lineWidth = 2; g.strokeRect(X(x), Y(y + 2), X(x + 2) - X(x), Y(y) - Y(y + 2)); }
  });
  const legend = make("div", box), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const words = () => { if (pick === null || share[pick] < 1) return say(out, "Tap on the map to read a square. No colour: ", show === "share" ? "no draw has such water there." : "less than half of the draws have such water there."); const x = WEST + 1 + 2 * (pick % 70), y = SOUTH + 1 + 2 * Math.floor(pick / 70); say(out, `At ${latName(y)}, ${lonName(x)}: `, [`${share[pick]} %`], " of the draws have a layer with less than 20 µmol/kg. ", ...(have(pick) ? ["It begins at ", [`${count(top[pick])} m`], `, 95 % of them between ${count(low[pick])} and ${count(high[pick])} m.`] : [])); };
  const scales = { top: ["850 m", "50 m", (t) => `rgb(${both(2 * t - 1)})`], bar: ["± 0", "± 150 m", (t) => `rgb(${mix(hex("paper"), hex("f2"), 0.08 + 0.94 * t)})`], share: ["no draw", "all draws", (t) => `rgb(${mix(hex("paper"), hex("f1"), t)})`] };
  const go = choose(box, [["top", "Where the layer begins"], ["bar", "How sure that is"], ["share", "Is there a layer?"]], "top", (k) => { show = k; m.redraw(); legend.replaceChildren(); scale(legend, ...scales[k]); words(); }); box.append(legend, out);
  m.c.style.cursor = "pointer"; m.c.addEventListener("click", (e) => { const r = m.c.getBoundingClientRect(), x = WEST + ((e.clientX - r.left - 56) / (r.width - 62)) * (EAST - WEST), y = NORTH - ((e.clientY - r.top - 6) / (r.height - 26)) * (NORTH - SOUTH); if (x < WEST || x >= EAST || y < SOUTH || y >= NORTH) return; pick = at(x, y); m.redraw(); words(); }); go();
}
const FIGURES = { data, listen, order, matrix, section, judge, cost, result };
