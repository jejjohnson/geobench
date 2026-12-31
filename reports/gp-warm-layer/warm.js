// ---- the map around the pole: areas are true, 0° E at the bottom, 90° E to the right
const [WEST, SOUTH, WIDE] = [-1650, -1080, 3100], L10 = Math.log10, Z = range(100, 740, 10), T_OF = (v) => v / 50 - 2;
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), 0.08 + 0.92 * Math.abs(t));
const warmth = (v) => both(clamp(v < 1 ? (v - 1) / 0.7 : (v - 1) / 0.9, -1, 1)), deep = (v) => mix(rgb("paper"), rgb("f2"), 0.08 + 0.92 * clamp((v - 200) / 300, 0, 1)), chance = (v) => mix(rgb("paper"), rgb("f3"), 0.05 + 0.95 * v);
const warmScale = (box) => { scale(box, "0.3 °C", "1.9 °C", (t) => warmth(0.3 + 1.6 * t)); }, deepScale = (box) => scale(box, "200 m", "500 m", (t) => deep(200 + 300 * t));
function chart(parent, alt, paint) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%;max-width:460px;margin:0 auto"; let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), s = W / WIDE, P = (x, y) => [(x - WEST) * s, W - (y - SOUTH) * s]; c.width = c.height = W * d; c.style.height = W + "px"; g.scale(d, d); g.fillStyle = ink("panel"); g.fillRect(0, 0, W, W);
    g.globalAlpha = 0.35; g.fillStyle = ink("muted"); for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(...P(r[i], r[i + 1])); g.fill(); } g.globalAlpha = 1; paint(g, P, s);
    g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "center"; g.fillStyle = g.strokeStyle = ink("ink"); const [x, y] = P(0, 0); g.lineWidth = 1.2; g.beginPath(); g.moveTo(x - 4, y); g.lineTo(x + 4, y); g.moveTo(x, y - 4); g.lineTo(x, y + 4); g.stroke();
    for (const [w, u, v] of [["North Pole", 170, -75], ["Alaska", -900, 1880], ["Greenland", -520, -880], ["Siberia", 1130, 1500], ["Canada", -1420, 420], ["Fram Strait", 90, -1010]]) { g.lineWidth = 3; g.strokeStyle = ink("paper"); g.strokeText(w, ...P(u, v)); g.fillText(w, ...P(u, v)); } };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw);
  return { redraw, c, back: (e) => { const b = c.getBoundingClientRect(); return [WEST + ((e.clientX - b.left) / b.width) * WIDE, SOUTH + (1 - (e.clientY - b.top) / b.height) * WIDE]; } };
}
const halves = (box, words) => { const two = make("div", box, "row"); return words.map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); };
const place = (x, y) => { const lat = 90 - (2 * Math.asin(Math.hypot(x, y) / 12742) * 180) / Math.PI, lon = (Math.atan2(x, -y) * 180) / Math.PI; return `${num(lat)}° N, ${num(Math.abs(lon), 0)}° ${lon < 0 ? "W" : "E"}`; };
const when = (day) => new Date(Date.UTC(2007, 0, 1) + day * 864e5).toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" });

// ---- what we have (real visits)
function data(box, alt) {
  const V = DATA.visits, X = unpack(V.x, Int16Array), Y = unpack(V.y, Int16Array), D = unpack(V.day, Int16Array), I = unpack(V.instrument, Uint8Array), C = unpack(V.celsius, Uint8Array), n = X.length, L = Z.length, best = Uint8Array.from({ length: n }, (_, v) => { let k = 0; for (let l = 1; l < L; l++) if (C[v * L + l] > C[v * L + k]) k = l; return k; });
  const [a, b] = halves(box, ["Tap a track", "Its temperature against the depth"]); let now = V.first, kind = "warm";
  const p = chart(a, alt, (g, P) => { for (let v = 0; v < n; v++) { g.fillStyle = `rgb(${kind === "warm" ? warmth(T_OF(C[v * L + best[v]])) : deep(Z[best[v]])})`; g.beginPath(); g.arc(...P(X[v], Y[v]), 3, 0, 7); g.fill(); } g.strokeStyle = ink("ink"); g.lineWidth = 2; g.beginPath(); g.arc(...P(X[now], Y[now]), 7, 0, 7); g.stroke(); }), scales = [make("div", a), make("div", a)]; warmScale(scales[0]); deepScale(scales[1]);
  const q = plot(make("div", b), alt, (W) => { const H = 380, f = frame(W, H, [-2, 3], [-750, -90], { left: 40, yticks: [], xticks: [[-2, "−2"], [-1, "−1"], [0, "0"], [1, "1"], [2, "2"], [3, "3"]], x: "temperature, °C", y: "depth, m" }); let s = f.s; for (const d of [100, 200, 300, 400, 500, 600, 700]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(-d)}" y2="${f.Y(-d)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(-d) + 4, String(d), "end"); const curve = (v) => path(Z.map((_, l) => f.X(T_OF(C[v * L + l]))), Z.map((d) => f.Y(-d))); for (let v = 0; v < n; v += 23) s += line(curve(v), "muted", 1, 'opacity="0.35"'); s += line(curve(now), "f1", 3) + dot(f.X(T_OF(C[now * L + best[now]])), f.Y(-Z[best[now]]), "ink", 5); return [H, s]; });
  const go = choose(box, [["warm", "Warmest temperature"], ["deep", "Depth of it"]], "warm", (k) => { kind = k; scales[0].style.display = k === "warm" ? "" : "none"; scales[1].style.display = k === "warm" ? "none" : ""; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); q.redraw(); say(out, `Instrument ${I[now] + 1} of ${DATA.instruments}, ${when(D[now])}, ${place(X[now], Y[now])}: the core has `, [`${num(T_OF(C[now * L + best[now]]), 2)} °C`], " and is ", [`${Z[best[now]]} m`], " deep."); };
  p.c.style.cursor = "crosshair"; p.c.addEventListener("click", (e) => { const [x, y] = p.back(e); let near = 1e9; for (let v = 0; v < n; v++) { const d = Math.hypot(X[v] - x, Y[v] - y); if (d < near) { near = d; now = v; } } draw(); }); go();
}

// ---- a pretend line under the ice, computed here: 3,000 km, readings at both ends and none in the middle
const ELL = 300, NOISE = 0.15, matern = (d) => { const a = (Math.sqrt(5) * Math.abs(d)) / ELL; return (1 + a + (a * a) / 3) * Math.exp(-a); };
const random = (seed) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
const wave = (r) => { let q = 0; for (let k = 0; k < 5; k++) q += normal(r) ** 2; return (normal(r) * Math.sqrt(5 / q)) / ELL; };   // Student-t, 5 degrees of freedom
const factor = (A) => { const n = A.length, L = A.map(() => new Float64Array(n)); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = A[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j]; } return L; };
const down = (L, b) => { const u = new Float64Array(b.length); for (let i = 0; i < u.length; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * u[k]; u[i] = s / L[i][i]; } return u; };
const up = (L, b) => { const u = new Float64Array(b.length); for (let i = u.length - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < u.length; k++) s -= L[k][i] * u[k]; u[i] = s / L[i][i]; } return u; };
const times = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const XS = range(0, 3000, 25), GAP = [1000, 2050], ends = (n, r) => Array.from({ length: n }, (_, i) => { const t = r ? r() : (i + 0.5) / n; return t < 0.5 ? t * 2 * GAP[0] : GAP[1] + (2 * t - 1) * (3000 - GAP[1]); });
const HIDDEN = (() => { const r = random(12), w = Array.from({ length: 400 }, () => [wave(r), 2 * Math.PI * r(), normal(r)]); return (x) => Math.sqrt(2 / 400) * w.reduce((s, [k, b, a]) => s + a * Math.cos(k * x + b), 0); })();
const READ = (() => { const r = random(5), x = ends(400, r); return x.map((v) => [v, HIDDEN(v) + NOISE * normal(r)]); })();
// the posterior of one weight a pattern: `U(x)` gives the patterns at x
function weights(U, readings) { const F = U(0).length, B = Array.from({ length: F }, (_, i) => { const row = new Float64Array(F); row[i] = 1; return row; }), b = new Float64Array(F); for (const [x, y] of readings) { const u = U(x); for (let i = 0; i < F; i++) { b[i] += (u[i] * y) / NOISE ** 2; for (let j = 0; j <= i; j++) B[i][j] += (u[i] * u[j]) / NOISE ** 2; } } const L = factor(B); return { L, mean: up(L, down(L, b)) }; }
const placesAt = (M) => { const at = ends(M), L = factor(at.map((a, i) => at.map((c, j) => matern(a - c) + (i === j ? 1e-6 : 0)))); return { at, L, U: (x) => down(L, at.map((a) => matern(a - x))) }; };
const ownWaves = (r) => { const F = 200, w = Array.from({ length: F }, () => [wave(r), 2 * Math.PI * r(), normal(r)]); return (x) => Math.sqrt(2 / F) * w.reduce((s, [k, b, a]) => s + a * Math.cos(k * x + b), 0); };
const EXACT = {};
function exact(n) { return (EXACT[n] ??= (() => { const at = READ.slice(0, n), L = factor(at.map(([a], i) => at.map(([c], j) => matern(a - c) + (i === j ? NOISE ** 2 : 0)))), h = down(L, at.map((q) => q[1])); return XS.map((x) => { const u = down(L, at.map(([a]) => matern(a - x))); return [times(u, h), Math.sqrt(Math.max(1 - times(u, u), 0))]; }); })()); }
const lineFrame = (W, H, o = {}) => frame(W, H, [0, 3000], [-3.6, 3.6], { left: 28, yticks: [-2, 0, 2], x: "distance, km", xticks: [[0, "0"], [1000, "1,000"], [2000, "2,000"]], y: "warmer or colder than usual", ...o });
const gapBand = (f) => `<rect x="${f.X(GAP[0])}" y="${f.T}" width="${f.X(GAP[1]) - f.X(GAP[0])}" height="${f.Y(-3.6) - f.T}" fill="var(--muted)" opacity="0.1"/>` + text(f.X((GAP[0] + GAP[1]) / 2), f.T + 14, "no readings");

function starve(box, alt) {
  const tools = make("div", box, "tools"), n = slider(tools, "Readings", 0, 5, 1, 4, (v) => count([10, 25, 50, 100, 200, 400][v])), m = slider(tools, "Patterns", 10, 60, 2, 20, (v) => String(v)); let way = "waves", now;
  const p = plot(make("div", box), alt, (W) => { const H = 300, f = lineFrame(W, H), xs = XS.map(f.X), band = (q, c) => { const lo = q.map(([a, s]) => f.Y(clamp(a - 1.645 * s, -3.6, 3.6))), hi = q.map(([a, s]) => f.Y(clamp(a + 1.645 * s, -3.6, 3.6))); return [lo, hi, c]; }; let s = gapBand(f) + f.s; const [lo, hi] = band(now.map), [el, eh] = band(now.exact), c = way === "waves" ? "f1" : "f3"; s += fill(area(xs, lo, hi), c, 0.25) + now.draws.map((d) => line(path(xs, d.map((v) => f.Y(clamp(v, -3.6, 3.6)))), c, 1.2)).join("") + line(path(xs, el), "ink", 1.6, 'stroke-dasharray="5 4"') + line(path(xs, eh), "ink", 1.6, 'stroke-dasharray="5 4"'); for (const [x, y] of READ.slice(0, now.n)) s += dot(f.X(x), f.Y(y), "muted", 2.2); return [H, s]; });
  key(box, [["ink", "90 % of the exact GP"], ["f1", "shared waves only"], ["f3", "places, and waves of its own for each draw"]]);
  const go = choose(box, [["waves", "Shared waves only"], ["places", "Places plus own waves"]], "waves", (k) => { way = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { const N = [10, 25, 50, 100, 200, 400][n.value], M = m.value, r = random(3), e = exact(N); let U, extra = () => 0, net;
    if (way === "waves") { const w = Array.from({ length: M / 2 }, () => wave(r)); U = (x) => Float64Array.from({ length: M }, (_, j) => Math.sqrt(2 / M) * (j % 2 ? Math.sin(w[j >> 1] * x) : Math.cos(w[j >> 1] * x))); } else { net = placesAt(M); U = net.U; extra = (u) => 1 - times(u, u); }
    const q = weights(U, READ.slice(0, N)), us = XS.map(U), map = us.map((u) => { const h = down(q.L, u); return [times(u, q.mean), Math.sqrt(Math.max(times(h, h) + extra(u), 0))]; });
    const draws = range(1, 5, 1).map(() => { const w = up(q.L, Float64Array.from({ length: M }, () => normal(r))).map((v, i) => v + q.mean[i]); if (!net) return us.map((u) => times(u, w)); const f0 = ownWaves(r), h = down(net.L, net.at.map(f0)); return us.map((u, i) => f0(XS[i]) + times(u, w) - times(u, h)); });
    now = { n: N, exact: e, map, draws }; p.redraw(); const mid = XS.map((x, i) => i).filter((i) => XS[i] > GAP[0] + 200 && XS[i] < GAP[1] - 200), mean = (v) => mid.reduce((s, i) => s + v[i][1], 0) / mid.length, off = Math.sqrt(mid.reduce((s, i) => s + ((map[i][0] - e[i][0]) / e[i][1]) ** 2, 0) / mid.length);
    say(out, "In the middle of the gap the draws spread by ", [`${num(mean(map), 2)}`], ", and the exact GP by ", [num(mean(e), 2)], ". The best guess is off by ", [`${num(off, 1)} exact error bars`], "."); };
  n.input.oninput = () => { n.put(); draw(); }; m.input.oninput = () => { m.put(); draw(); }; go();
}

// ---- one draw, in three steps (computed here)
function rule(box, alt) {
  const M = 12, net = placesAt(M), q = weights(net.U, READ.slice(0, 100)); let step = "1", seed = 1, one;
  const deal = () => { const r = random(100 + seed), w = up(q.L, Float64Array.from({ length: M }, () => normal(r))).map((v, i) => v + q.mean[i]), f0 = ownWaves(r), u = net.L.map((row) => times(row, w)), miss = u.map((v, i) => v - f0(net.at[i])), h = down(net.L, miss); one = { before: XS.map(f0), u, miss, fix: XS.map((x) => times(net.U(x), h)) }; };
  const p = plot(make("div", box), alt, (W) => { const H = 300, f = lineFrame(W, H), xs = XS.map(f.X), y = (v) => f.Y(clamp(v, -3.6, 3.6)); let s = gapBand(f) + f.s + line(path(xs, one.before.map(y)), "f2", step === "1" ? 2.6 : 1.6, step === "1" ? "" : 'opacity="0.55"'); if (step === "2") s += line(path(xs, one.fix.map(y)), "f4", 2.4); if (step === "3") s += line(path(xs, one.before.map((v, i) => y(v + one.fix[i]))), "f3", 3); net.at.forEach((x, i) => { if (step === "2") s += `<line x1="${f.X(x)}" x2="${f.X(x)}" y1="${y(one.u[i] - one.miss[i])}" y2="${y(one.u[i])}" stroke="var(--ink)" stroke-width="1.5"/>`; s += dot(f.X(x), y(one.u[i]), "f1", 5); }); return [H, s]; });
  key(box, [["f2", "the draw from the prior"], ["f1", "a draw of the summary, at the places", "dot"], ["f4", "the correction"], ["f3", "the corrected draw"]]);
  const go = choose(box, [["1", "1. Random waves"], ["2", "2. The miss at the places"], ["3", "3. Corrected"]], "1", (k) => { step = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  button(make("div", box, "group"), "Another draw", () => { seed++; deal(); draw(); });
  const draw = () => { p.redraw(); say(out, ...{ 1: ["Two draws that don't know each other: random waves for the whole line, and values at the ", [`${M} places`], " that agree with the readings."], 2: ["The miss at each place is carried to its surroundings by the kernel. In the middle of the gap the correction goes back to ", ["zero"], "."], 3: ["Next to the places the draw goes through the dots. In the gap it keeps ", ["its own waves"], ", and every draw has other ones."] }[step]); }; deal(); go();
}

// ---- against the exact GP on 130 real visits
function compare(box, alt) {
  const R = DATA.explain, parts = halves(box, ["Spread of the draws, exact = 100 %", "Error of the core's distribution, °C"]), ticks = R.map((r) => [L10(r.M), count(r.M)]), set = [["waves", "f1"], ["places only", "f4"], ["places", "f3"]];
  const pic = (parent, kind, top, yticks, digits, o) => plot(make("div", parent), alt, (W) => { const f = frame(W, 260, [1.93, 3.28], [0, top], { left: 40, yticks, digits, xticks: ticks, x: "places, or shared waves", y: "\u00a0" }); let s = f.s + (o ? line(path([f.L, W - f.R], [f.Y(o), f.Y(o)]), "ink", 1.6, 'stroke-dasharray="5 4"') : ""); for (const [k, c] of set) if (`${k} ${kind}` in R[0]) { const x = R.map((r) => f.X(L10(r.M))), y = R.map((r) => f.Y(r[`${k} ${kind}`])); s += line(path(x, y), c, 2.6) + x.map((v, i) => dot(v, y[i], c, 4)).join(""); } return [260, s]; });
  pic(parts[0], "spread", 150, [0, 50, 100, 150], 0, 100); pic(parts[1], "core", 0.35, [0, 0.1, 0.2, 0.3], 1, DATA.byChance);
  key(box, [["f1", "shared waves only"], ["f4", "places, without the prior's part"], ["f3", "places plus own waves"], ["ink", "exact"]]);
}

// ---- the whole basin on 1 January 2008
function result(box, alt) {
  const R = DATA.region, X = unpack(R.x, Int16Array), Y = unpack(R.y, Int16Array), of = (s) => unpack(s, Uint8Array); let what = "celsius", which = "map";
  const [a, b] = halves(box, ["The deep basin", "Area with a core above 1 °C"]), p = chart(a, alt, (g, P, s) => { const v = of(which === "chance" ? R.chance : which === "map" ? R[what].map : R[what].draws[+which]), c = which === "chance" ? (q) => chance(q / 200) : what === "celsius" ? (q) => warmth(q / 100) : (q) => deep(q * 10); for (let i = 0; i < X.length; i++) { g.fillStyle = `rgb(${c(v[i])})`; const [x, y] = P(X[i] - 25, Y[i] + 25); g.fillRect(x, y, 50 * s + 0.6, 50 * s + 0.6); } });
  const scales = ["celsius", "metres", "chance"].map(() => make("div", a)); warmScale(scales[0]); deepScale(scales[1]); scale(scales[2], "0 %", "100 % chance", (t) => chance(t));
  const [x0, x1] = R.range, wide = (x1 - x0) / R.hist.places.length;
  plot(make("div", b), alt, (W) => { const top = Math.max(...Object.values(R.hist).flat()), f = frame(W, 260, [x0, x1], [0, top * 1.12], { left: 10, yticks: [], xticks: range(1.2, 2.2, 0.2).map((v) => [v, num(v, 1)]), x: "million km²", y: "200 draws" }); let s = f.s; for (const [k, c] of [["places only", "f4"], ["places", "f3"]]) R.hist[k].forEach((v, i) => { if (v) s += `<rect x="${f.X(x0 + i * wide).toFixed(1)}" width="${(f.X(x0 + wide) - f.X(x0)).toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${c})" opacity="0.55"/>`; }); return [260, s + `<line x1="${f.X(R.best)}" x2="${f.X(R.best)}" y1="18" y2="${f.Y(0)}" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="4 4"/>` + text(f.X(R.best) - 5, 28, "best map", "end", "ink")]; });
  key(b, [["f3", "places plus own waves", "band"], ["f4", "without the prior's part", "band"]]);
  const go2 = choose(box, [["celsius", "Temperature"], ["metres", "Depth"]], "celsius", (k) => { what = k; draw(); }), go = choose(box, [["map", "Best map"], ...R.celsius.draws.map((_, i) => [String(i), `Draw ${i + 1}`]), ["chance", "Chance above 1 °C"]], "map", (k) => { which = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const now = which === "chance" ? 2 : what === "celsius" ? 0 : 1; scales.forEach((s, i) => (s.style.display = i === now ? "" : "none")); if (!out) return; if (which === "chance") say(out, "The share of the 200 draws with a core above 1 °C. It is close to 0 or 100 % on most squares, and in between along the edge of the warm side."); else say(out, which === "map" ? "On the best map " : `In draw ${+which + 1} `, [`${num(which === "map" ? R.best : R.areas[+which], 2)} million km²`], " have a core above 1 °C, out of ", [`${num(R.area, 1)}`], "."); };
  what = "celsius"; which = "map"; box.querySelectorAll(".group").forEach((g) => g.querySelector("button").setAttribute("aria-pressed", "true")); draw();
}

// ---- hidden instruments
function hidden(box, alt) {
  const H = DATA.hidden, ways = [["nearest visit", "muted"], ["waves", "f1"], ["map, places", "f2"], ["places", "f3"]]; let kind = "miss";
  const p = plot(make("div", box), alt, (W) => { const inside = kind === "inside", f = frame(W, 280, [0, 4], inside ? [0, 105] : [0, 0.32], { left: 40, yticks: inside ? [0, 50, 90, 100] : [0, 0.1, 0.2, 0.3], digits: inside ? 0 : 1, xticks: H.map((h, i) => [i + 0.5, W < 520 ? h.name.replace(" to ", "–").replace(" km", "") : h.name]), x: "distance to the nearest visit of another instrument, km", y: inside ? "hidden cores in the 90 % range, %" : "typical error of the core, °C" }), use = ways.filter(([k]) => H[0][k][kind] !== undefined), w = (f.X(1) - f.X(0)) / (use.length + 1); let s = f.s + (inside ? line(path([f.L, W - f.R], [f.Y(90), f.Y(90)]), "ink", 1.5, 'stroke-dasharray="5 4"') : ""); H.forEach((h, i) => use.forEach(([k, c], j) => { const v = h[k][kind]; s += `<rect x="${(f.X(i) + w * (j + 0.5) + 1).toFixed(1)}" width="${(w - 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${c})"/>`; })); return [280, s]; });
  key(box, [["muted", "the nearest visit"], ["f1", "shared waves only"], ["f2", "best map"], ["f3", "places plus own waves"]]);
  const out = make("div", box, "say"), go = choose(box, [["miss", "Error"], ["inside", "Honest ranges?"]], "miss", (k) => { kind = k; p.redraw(); say(out, k === "miss" ? "The mean distance from the real core. For the draws it is taken from their median." : "How many hidden cores are in the range that should hold 90 % of them (dashed)."); }); go();
}

// ---- memory to draw at P places (counted)
function cost(box, alt) {
  const D = DATA.cost, xs = range(3, 6.3, 0.05), table = (P) => (8 * P * P) / 1e9, fixed = (8 * (2 * D.M * D.M + D.S * (6 * D.F + D.M))) / 1e9, tools = make("div", box, "tools"), P = slider(tools, "Places on the map", 3, 6.3, 0.05, L10(D.P), (v) => count(10 ** v));
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 280, [3, 6.3], [-3, 5], { left: 50, yticks: [], xticks: [[3.05, "1,000"], [4, "10,000"], [5, "100,000"], [6, "1 million"]], x: "places on the map", y: "memory" }); let s = f.s; for (const [v, w] of [[-3, "1 MB"], [0, "1 GB"], [3, "1 TB"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); s += line(path([f.L, W - f.R], [f.Y(L10(16)), f.Y(L10(16))]), "ink", 1.4, 'stroke-dasharray="4 4"') + text(f.L + 4, f.Y(L10(16)) - 5, "16 GB", "start", "ink") + line(path(xs.map(f.X), xs.map((x) => f.Y(L10(table(10 ** x))))), "f1", 2.8) + line(path(xs.map(f.X), xs.map(() => f.Y(L10(fixed)))), "f3", 2.8) + dot(f.X(P.value), f.Y(L10(table(10 ** P.value))), "f1", 5) + dot(f.X(P.value), f.Y(L10(fixed)), "f3", 5); return [280, s]; });
  key(box, [["f1", "one factor for all places of the map"], ["f3", "100 functions, asked block by block"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const g = table(10 ** P.value); say(out, `To draw ${count(10 ** P.value)} places together: `, [g > 1000 ? `${num(g / 1000, 1)} TB` : g < 0.1 ? `${num(g * 1000, 0)} MB` : `${num(g, 1)} GB`], " for the table, ", [`${num(fixed, 2)} GB`], " for the functions."); }; P.input.oninput = () => { P.put(); draw(); }; draw();
}
const FIGURES = { data, starve, rule, compare, result, hidden, cost };
