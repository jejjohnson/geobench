// ---- the North Atlantic, 70° W to 0°, 35 to 65° N
const [WEST, EAST, SOUTH, NORTH] = [-70, 0, 35, 65], KM = 111.2;
const LON = Float32Array.from(unpack(DATA.lon, Uint16Array), (v) => v / 400 - 70), LAT = Float32Array.from(unpack(DATA.lat, Uint16Array), (v) => v / 400 + 35);
const VAL = unpack(DATA.val, Int8Array), MONTH = unpack(DATA.month, Uint8Array), CELLS = DATA.cells.map((c) => unpack(c, Int8Array)), PIVOT = unpack(DATA.piv, Int16Array);
const RES = unpack(DATA.res, Float32Array), RMS = unpack(DATA.rms, Float32Array), RANKS = DATA.R, L10 = Math.log10, SET = DATA.settings, NOISE = SET[8] ** 2;
const SUP = (k) => "10" + String(k).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), 0.12 + 0.88 * Math.abs(t));   // −1 blue, 0 pale, 1 orange
// a map on a canvas; `paint(g, X, Y, W)` draws what is below the land
function seaMap(parent, alt, paint, o = {}) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const H = (W * (NORTH - SOUTH)) / ((EAST - WEST) * Math.cos((50 * Math.PI) / 180)), d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d);
    const X = (l) => ((l - WEST) / (EAST - WEST)) * W, Y = (l) => ((NORTH - l) / (NORTH - SOUTH)) * H;
    g.fillStyle = `rgb(${mix(rgb("paper"), rgb("muted"), 0.08)})`; g.fillRect(0, 0, W, H); if (o.under) paint(g, X, Y, W);
    g.fillStyle = `rgb(${mix(rgb("paper"), rgb("muted"), 0.42)})`; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(X(r[i]), Y(r[i + 1])); g.closePath(); g.fill(); }
    if (!o.under) paint(g, X, Y, W);
    g.fillStyle = ink("ink"); g.font = `${W < 330 ? 11 : 12}px ui-sans-serif, system-ui, sans-serif`; g.textAlign = "center"; if (W > 250) { g.fillText("Greenland", X(-45), Y(62.6)); g.fillText("Canada", X(-64), Y(53.5)); g.fillText("Spain", X(-4), Y(40)); } };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw };
}
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

// ---- what we have (real readings)
function data(box, alt) {
  let show = "winter"; const tools = make("div", box, "tools"), mo = slider(tools, "Month", 1, 12, 1, 8, (v) => `${MONTHS[v - 1]} 2016`), hold = make("div", box);
  const m = seaMap(hold, alt, (g, X, Y, W) => {
    if (show === "ships") { for (let i = 0; i < DATA.N; i++) if (MONTH[i] === mo.value) spot(g, X(LON[i]), Y(LAT[i]), W < 400 ? 2 : 3, `rgb(${both(VAL[i] / 50)})`); return; }
    CELLS[show === "winter" ? 0 : 1].forEach((v, k) => { if (v === -128) return; const x = WEST + (k % 70), y = SOUTH + Math.floor(k / 70); g.fillStyle = `rgb(${both(v / 50)})`; g.fillRect(X(x), Y(y + 1), X(x + 1) - X(x) + 0.5, Y(y) - Y(y + 1) + 0.5); });
  });
  scale(box, "−50 µatm", "+50 µatm", (t) => both(2 * t - 1));
  const go = choose(box, [["winter", "20 winters"], ["summer", "20 summers"], ["ships", "The ships of 2016"]], "winter", (k) => { show = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { tools.hidden = show !== "ships"; tools.style.display = show === "ships" ? "" : "none"; m.redraw();
    if (show === "ships") { let n = 0; for (const q of MONTH) n += q === mo.value; say(out, [count(n)], ` hourly readings in ${MONTHS[mo.value - 1]} 2016. Each line of dots is a ship.`); }
    else say(out, ...(show === "winter" ? ["January to March, ", ["10,639"], " readings, averaged in cells of one degree. The north is ", ["high"], " in CO₂."] : ["July to September, ", ["15,410"], " readings, averaged in cells of one degree. Now the north is ", ["low"], " and the south is high."])); };
  mo.input.oninput = () => { mo.put(); draw(); }; go();
}

// ---- conjugate gradients on one real crossing, computed here
const SHIP = (() => { let made; return () => made || (made = (() => {
  const { x, t, y, lon, lat } = DATA.sec, n = y.length, rad = Math.PI / 180, P = lon.map((l, i) => { const a = l * rad, b = lat[i] * rad; return [6371 * Math.cos(b) * Math.cos(a), 6371 * Math.cos(b) * Math.sin(a), 6371 * Math.sin(b)]; });
  const mat = (d) => (1 + Math.sqrt(3) * d) * Math.exp(-Math.sqrt(3) * d), K = P.map((p, i) => P.map((q, j) => { const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]), s = Math.abs(t[i] - t[j]); return SET[0] ** 2 * mat(d / SET[1]) * Math.exp(-2 * Math.sin((Math.PI * s) / 365.25) ** 2) + SET[2] ** 2 * mat(d / SET[3]) * mat(s / SET[4]) + SET[5] ** 2 * mat(d / SET[6]) * mat(s / SET[7]); }));
  const L = [], left = K.map((r, i) => r[i]), pick = []; for (let k = 0; k < 30; k++) { const p = left.indexOf(Math.max(...left)), root = Math.sqrt(left[p]), c = K.map((r, i) => (r[p] - L.reduce((s, l) => s + l[i] * l[p], 0)) / root); L.push(c); pick.push(p); c.forEach((v, i) => (left[i] = Math.max(0, left[i] - v * v))); left[p] = -1; }
  return { x, y, n, K, L, pick }; })()); })();
function solveSmall(M, b) { const n = b.length, A = M.map((r, i) => [...r, b[i]]); for (let i = 0; i < n; i++) for (let k = i + 1; k < n; k++) { const f = A[k][i] / A[i][i]; for (let j = i; j <= n; j++) A[k][j] -= f * A[i][j]; } const x = Array(n); for (let i = n - 1; i >= 0; i--) { let s = A[i][n]; for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j]; x[i] = s / A[i][i]; } return x; }
const inner = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
function runShip(rank) {
  const S = SHIP(), F = S.L.slice(0, rank), C = F.map((a, i) => F.map((b, j) => inner(a, b) + (i === j ? NOISE : 0))), ready = (r) => { if (!rank) return r.map((v) => v / NOISE); const w = solveSmall(C, F.map((f) => inner(f, r))); return r.map((v, i) => (v - F.reduce((s, f, k) => s + f[i] * w[k], 0)) / NOISE); };
  let v = Array(S.n).fill(0), r = [...S.y], z = ready(r), s = [...z], rz = inner(r, z); const top = Math.sqrt(inner(r, r)), all = [{ f: [...v], r, left: 1 }];
  for (let j = 0; j < 40; j++) { const Ks = S.K.map((row) => inner(row, s)), As = Ks.map((q, i) => q + NOISE * s[i]), a = rz / inner(s, As); v = v.map((q, i) => q + a * s[i]); r = r.map((q, i) => q - a * As[i]); z = ready(r); const now = inner(r, z), b = now / rz; rz = now; s = z.map((q, i) => q + b * s[i]); all.push({ f: S.K.map((row) => inner(row, v)), r, left: Math.sqrt(inner(r, r)) / top }); if (all.at(-1).left < 1e-12) { while (all.length < 41) all.push(all.at(-1)); break; } }
  return all;
}
function steps(box, alt) {
  const S = SHIP(), tools = make("div", box, "tools"), j = slider(tools, "Steps", 0, 30, 1, 2, (v) => `${v}`), R = slider(tools, "Prepared with", 0, 30, 5, 0, (v) => (v ? `${v} readings` : "nothing")); let run = runShip(0); const exact = runShip(30).at(-1).f, end = S.x.at(-1);
  const top = make("div", box), low = make("div", box);
  const a = plot(top, alt, (W) => { const f = frame(W, 230, [0, end], [-80, 60], { yticks: [-80, -40, 0, 40], x: "distance along the way, km", y: "CO₂, µatm from the trend" }), X = S.x.map(f.X), q = run[j.value]; let s = f.s + S.y.map((y, i) => dot(X[i], f.Y(clamp(y, -80, 60)), "muted", 2.6)).join("") + line(path(X, exact.map(f.Y)), "ink", 1.4, 'stroke-dasharray="4 4"') + line(path(X, q.f.map((y) => f.Y(clamp(y, -80, 60)))), "f4", 2.6); if (R.value) for (const p of S.pick.slice(0, R.value)) s += `<circle cx="${X[p]}" cy="${f.Y(clamp(S.y[p], -80, 60))}" r="6" fill="none" stroke="var(--f1)" stroke-width="2"/>`; return [230, s]; });
  key(top, [["muted", "readings", "dot"], ["f4", "the guess after these steps"], ["ink", "the exact answer"], ["f1", "readings used to prepare", "dot"]]);
  const b = plot(low, alt, (W) => { const f = frame(W, 150, [0, end], [-50, 60], { yticks: [-40, 0, 40], x: "distance along the way, km", y: "residual: what is not explained yet, µatm" }), w = Math.max(1.5, ((W - 42) / S.n) * 0.6); return [150, f.s + run[j.value].r.map((v, i) => { const y0 = f.Y(0), y1 = f.Y(clamp(v, -50, 60)); return `<rect x="${f.X(S.x[i]) - w / 2}" y="${Math.min(y0, y1)}" width="${w}" height="${Math.abs(y1 - y0)}" fill="var(--f1)"/>`; }).join("")]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { a.redraw(); b.redraw(); const q = run[j.value], off = Math.max(...q.f.map((v, i) => Math.abs(v - exact[i]))), need = run.findIndex((u) => u.left < 0.01); say(out, "Residual ", [q.left < 0.001 ? "below 0.1 %" : `${num(100 * q.left, 1)} %`], " of the readings. The guess is at most ", [off < 0.05 ? "0.0 µatm" : `${num(off, 1)} µatm`], " off along the way. ", need < 0 ? "It needs more than 40 steps to drop below 1 %." : `It first drops below 1 % after ${need} steps.`); };
  j.input.oninput = () => { j.put(); draw(); }; R.input.oninput = () => { R.put(); run = runShip(R.value); draw(); }; draw();
}

// ---- residual and error of the map for 2016 (computed)
const HUES = ["muted", "f1", "f2", "f3", "f4"], SHOWN = [0, 100, 400, 800, 1600].map((r) => RANKS.indexOf(r));
function curves(box, alt) {
  const tools = make("div", box, "tools"), tol = slider(tools, "Stop at a residual of", -4, -1, 0.5, -2, (v) => `${num(100 * 10 ** v, v < -2 ? 2 : 0)} %`), two = make("div", box, "row"), cells = ["The residual, which the solver knows", "The error of the map, which it doesn't"].map((w) => { const c = make("div", two); make("b", c, "", w); return c; });
  const read = (A, k, j) => A[k * 301 + j], first = (k) => { for (let j = 0; j <= 300; j++) if (read(RES, k, j) <= 10 ** tol.value) return j; return -1; };
  const draw1 = (A, lo, hi, words, stop) => (W) => { const f = frame(W, 240, [0, 300], [lo, hi], { left: 40, yticks: [], xticks: [[0, "0"], [100, "100"], [200, "200"], [300, "300"]], x: "steps", y: words, top: 24 }); let s = f.s; for (let k = lo; k <= hi; k++) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k)}" y2="${f.Y(k)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, SUP(k), "end");
    if (stop) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(tol.value)}" y2="${f.Y(tol.value)}" stroke="var(--ink)" stroke-dasharray="4 4"/>`;
    SHOWN.forEach((k, c) => { const js = range(0, 300, 1).filter((j) => L10(read(A, k, j)) >= lo), e = first(k); s += line(path(js.map(f.X), js.map((j) => f.Y(clamp(L10(read(A, k, j)), lo, hi)))), HUES[c], 2.2); if (e >= 0) s += dot(f.X(e), f.Y(clamp(L10(read(A, k, e)), lo, hi)), HUES[c], 4.5); }); return [240, s]; };
  const p = plot(make("div", cells[0]), alt, draw1(RES, -6, 0, "share of the readings", true)), q = plot(make("div", cells[1]), alt, draw1(RMS, -4, 2, "typical error, µatm", false));
  key(box, SHOWN.map((k, c) => [HUES[c], RANKS[k] ? `prepared with ${count(RANKS[k])}` : "not prepared"])); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); q.redraw(); const e = SHOWN.map(first); say(out, "Steps: ", ...e.flatMap((j, c) => [[j < 0 ? "over 300" : `${j}`], c < 4 ? ", " : ". "]), "Error of the map there: ", [`${num(read(RMS, SHOWN[4], e[4]), tol.value < -2 ? 3 : 1)} µatm`], " with the best preparation."); };
  tol.input.oninput = () => { tol.put(); draw(); }; draw();
}

// ---- which readings are used to prepare (computed)
function pivots(box, alt) {
  const tools = make("div", box, "tools"), r = slider(tools, "Readings", 0, 7, 1, 3, (v) => count(RANKS[v])), two = make("div", box, "row"), left = make("div", two), right = make("div", two); make("b", left, "", "The readings that say the most"); make("b", right, "", "Steps to a residual of 1 %");
  const m = seaMap(left, alt, (g, X, Y, W) => { const pale = `rgb(${mix(rgb("paper"), rgb("muted"), 0.35)})`; for (let i = 0; i < DATA.N; i++) spot(g, X(LON[i]), Y(LAT[i]), 1, pale); const c = ink("f1"); for (let k = 0; k < RANKS[r.value]; k++) spot(g, X(LON[PIVOT[k]]), Y(LAT[PIVOT[k]]), W < 330 ? 1.6 : 2.2, c); });
  const need = RANKS.map((_, k) => range(0, 300, 1).find((j) => RES[k * 301 + j] <= 0.01));
  const p = plot(make("div", right), alt, (W) => { const f = frame(W, 240, [0, 8], [0, 300], { yticks: [0, 100, 200, 300], xticks: RANKS.map((q, k) => [k + 0.5, W < 330 && k % 2 ? "" : count(q)]), x: "readings used to prepare, R", y: "\u00a0", top: 26 }); return [240, f.s + need.map((n, k) => `<rect x="${f.X(k + 0.18)}" y="${f.Y(n)}" width="${f.X(0.64) - f.X(0)}" height="${f.Y(0) - f.Y(n)}" fill="var(--${k === r.value ? "f1" : "muted"})" opacity="${k === r.value ? 1 : 0.45}"/>` + text(f.X(k + 0.5), f.Y(n) - 5, `${n}`, "middle", "ink")).join("")]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { m.redraw(); p.redraw(); const k = r.value; say(out, RANKS[k] ? `Prepared with ${count(RANKS[k])} of ${count(DATA.N)} readings: ` : "Not prepared: ", ["condition number " + count(DATA.kappa[k])], ", ", [`${need[k]} steps`], "."); };
  r.input.oninput = () => { r.put(); draw(); }; draw();
}

// ---- the log-determinant from random probes (computed)
function probes(box, alt) {
  const rows = [["Not prepared", DATA.plain, "muted"], ["Prepared with 400", DATA.p400, "f2"], ["Prepared with 1,600", DATA.p1600, "f3"]], tools = make("div", box, "tools"), n = slider(tools, "Probes", 1, 64, 1, 10, (v) => `${v}`), mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 250, [-300, 1600], [0, 3], { left: 4, yticks: [], xticks: [[0, "exact"], [500, "+500"], [1000, "+1,000"], [1500, "+1,500"]], x: "nats from the exact log-determinant", y: "\u00a0" }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="14" y2="216" stroke="var(--ink)" stroke-dasharray="4 4"/>`; rows.forEach(([w, v, c], k) => { const y = f.Y(2.5 - k), a = v.slice(0, n.value), at0 = f.X(mean(a) - DATA.ld); s += text(W - 8, y - 16, w, "end", "ink"); a.forEach((q, i) => { s += `<circle cx="${f.X(clamp(q - DATA.ld, -300, 1600)).toFixed(1)}" cy="${(y + ((i * 7) % 13) - 6).toFixed(1)}" r="3" fill="var(--${c})" opacity="0.5"/>`; }); s += `<line x1="${at0}" x2="${at0}" y1="${y - 16}" y2="${y + 16}" stroke="var(--${c})" stroke-width="3.5"/>`; }); return [250, s]; });
  key(box, [["muted", "one probe", "dot"], ["muted", "thick line: the mean of the probes"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const e = rows.map(([, v]) => mean(v.slice(0, n.value)) - DATA.ld); say(out, `With ${n.value} probe${n.value > 1 ? "s" : ""} we are off by `, [`${num(e[0], 0)}`], ", ", [`${num(e[1], 0)}`], " and ", [`${num(e[2], 0)} nats`], ` out of ${count(DATA.ld)}.`); };
  n.input.oninput = () => { n.put(); draw(); }; draw();
}

// ---- memory and work (counted, not timed)
const ENTRY = 50;
function cost(box, alt) {
  const tools = make("div", box, "tools"), j = slider(tools, "Steps", 5, 300, 5, 60, (v) => `${v}`), two = make("div", box, "row"), cells = ["Memory", "Work for one map"].map((w) => { const c = make("div", two); make("b", c, "", w); return c; }), lo = 3, hi = 6, R = 1600, xs = range(lo, hi, 0.05), marks = [[L10(DATA.N), "2016"], [L10(55456), "20 years"]];
  const mem = [["f1", (n) => (8 * n * n) / 1e9], ["f4", (n) => (8 * n * (Math.min(R, n) + 256)) / 1e9]], work = [["f1", (n) => n ** 3 / 3], ["f4", (n) => j.value * (ENTRY * n * n + 2 * n * Math.min(R, n)) + n * Math.min(R, n) ** 2]];
  const both2 = (parent, set, y0, y1, ticks, words, limit) => plot(make("div", parent), alt, (W) => { const f = frame(W, 250, [lo, hi], [y0, y1], { left: 48, yticks: [], xticks: [[3.08, "1,000"], [4, "10,000"], [5, "100,000"], [5.86, "1 million"]], x: "readings", y: words, top: 24 }); let s = f.s; for (const [v, w] of ticks) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); for (const [x, w] of marks) s += `<line x1="${f.X(x)}" x2="${f.X(x)}" y1="18" y2="216" stroke="var(--muted)" stroke-dasharray="2 4"/>` + text(f.X(x), 21, w); if (limit) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(L10(16))}" y2="${f.Y(L10(16))}" stroke="var(--ink)" stroke-dasharray="4 4"/>` + text(f.L + 4, f.Y(L10(16)) - 5, "16 GB", "start", "ink"); for (const [c, g] of set) { const q = xs.filter((x) => { const v = L10(g(10 ** x)); return v >= y0 && v <= y1; }); s += line(path(q.map(f.X), q.map((x) => f.Y(L10(g(10 ** x))))), c, 2.6); } return [250, s]; });
  const p = both2(cells[0], mem, -3, 4, [[-3, "1 MB"], [0, "1 GB"], [3, "1 TB"]], "\u00a0", true), q = both2(cells[1], work, 8, 18, [[9, SUP(9)], [12, SUP(12)], [15, SUP(15)], [18, SUP(18)]], "operations", false);
  key(box, [["f1", "factor the table"], ["f4", "products only"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); q.redraw(); const n = 55456, cross = xs.find((x) => work[1][1](10 ** x) < work[0][1](10 ** x)); say(out, "For 20 years: ", [`${num(mem[0][1](n), 1)} GB`], " against ", [`${num(mem[1][1](n), 1)} GB`], `, and with ${j.value} steps `, [`${num(work[0][1](n) / work[1][1](n), 1)} times`], work[0][1](n) > work[1][1](n) ? " the work for the factor. " : " the work of the products. ", ...(cross ? ["The products win on work from about ", [`${count(Math.round(10 ** cross / 1000) * 1000)}`], " readings."] : [])); };
  j.input.oninput = () => { j.put(); draw(); }; draw();
}

// ---- the maps from all 20 years, and the hidden cruises (computed)
const GRID = { nx: 140, ny: 60, step: 0.5 }, MAPS = Object.fromEntries(Object.entries(DATA.maps).map(([k, m]) => [k, Float32Array.from(unpack(m, Int16Array), (v) => v / 100)]));
function result(box, alt) {
  let when = "aug"; const value = (x, y) => MAPS[when][y * GRID.nx + x];
  const m = seaMap(make("div", box), alt, (g, X, Y) => { for (let x = 0; x < GRID.nx; x++) for (let y = 0; y < GRID.ny; y++) { const l = WEST + x * GRID.step, b = SOUTH + y * GRID.step; const u = Math.round(X(l)), v = Math.round(Y(b + GRID.step)); g.fillStyle = `rgb(${both(value(x, y) / 75)})`; g.fillRect(u, v, Math.round(X(l + GRID.step)) - u, Math.round(Y(b)) - v); } }, { under: true });
  scale(box, "−75 µatm", "+75 µatm", (t) => both(2 * t - 1));
  const go = choose(box, [["feb", "15 February 2016"], ["aug", "15 August 2016"]], "aug", (k) => { when = k; m.redraw(); say(out, k === "aug" ? "Summer: high in the south, low in the north." : "Winter: the north is high, and the south is a little low."); }), out = make("div", box, "say"); go();
}
function hidden(box, alt) {
  let rival = "box"; const C = DATA.hidden, WORDS = { box: "one yearly cycle per box", alone: "a GP that sees one year only", trend: "the trend alone" }, top = 60, at = (v) => clamp(v, 0, top);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 300, [0, top], [0, top], { yticks: [0, 20, 40, 60], xticks: [0, 20, 40, 60].map((v) => [v, `${v}`]), x: `error of ${WORDS[rival]}, µatm`, y: "error of the GP on all 20 years, µatm", top: 26 }); return [300, f.s + line(path([f.X(0), f.X(top)], [f.Y(0), f.Y(top)]), "ink", 1.2, 'stroke-dasharray="4 4"') + C.n.map((n, i) => `<circle cx="${f.X(at(C[rival][i])).toFixed(1)}" cy="${f.Y(at(C.all[i])).toFixed(1)}" r="${(2 + Math.sqrt(n) / 2.2).toFixed(1)}" fill="var(--${C.all[i] < C[rival][i] ? "f4" : "f1"})" opacity="0.55"/>`).join("")]; });
  key(box, [["f4", "20 years are better", "dot"], ["f1", "the other one is better", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  choose(box, [["box", "Against the yearly cycle"], ["alone", "Against one year"], ["trend", "Against the trend"]], "box", (k) => { rival = k; p.redraw(); const won = C.n.filter((_, i) => C.all[i] < C[k][i]).length; say(out, "One dot is one hidden cruise, and a large dot has more readings. The GP on all 20 years is better on ", [`${won} of ${C.n.length}`], " cruises."); })();
}
const FIGURES = { data, steps, curves, pivots, probes, cost, result, hidden };
