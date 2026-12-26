// ---- the box of the plume, and the colours of the salinity: blue is fresh, orange is salty
const L10 = Math.log10, WIDE = 2632, HIGH = 1668, KMX = 111.2 * Math.cos((9.5 * Math.PI) / 180), INKS = { exact: "ink", vfe: "f4", tight: "f2", power: "muted", fitc: "f1", cross: "f3" };
const WORDS = { exact: "the exact GP", vfe: "VFE", tight: "the tighter bound", power: "halfway (power EP)", fitc: "FITC", moved: "FITC, places moved" };
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), 0.06 + 0.94 * Math.min(1, Math.abs(t)));
const salt = (v) => both(v < 35.5 ? (v - 35.5) / 4.5 : (v - 35.5) / 2.2), bar = (v) => mix(rgb("paper"), rgb("f2"), clamp(v / 1.6, 0, 1)), paint = (q) => `rgb(${q})`;
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const saltScale = (box) => scale(box, "31 psu", "37.7 psu", (t) => salt(31 + 6.7 * t));
// `draw(g, X, Y, s)` in km; the coast is drawn on top
function chart(parent, alt, draw) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), s = W / WIDE, H = HIGH * s, X = (x) => x * s, Y = (y) => H - y * s; c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); g.fillStyle = ink("panel"); g.fillRect(0, 0, W, H); draw(g, X, Y, s);
    g.strokeStyle = ink("ink"); g.lineWidth = 1.1; for (const r of DATA.land) { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(X((r[i] + 60) * KMX), Y((r[i + 1] - 2) * 111.2)); g.stroke(); }
    g.fillStyle = ink("ink"); g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "center"; for (const k of [55, 50, 45, 40]) g.fillText(k + "° W", X((60 - k) * KMX), H - 4); g.textAlign = "right"; for (const k of [5, 10, 15]) g.fillText(k + "° N", W - 4, Y((k - 2) * 111.2) + 4); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw };
}
const squares = (g, X, Y, xs, ys, size, colour) => { for (let i = 0; i < xs.length; i++) { const q = colour(i); if (!q) continue; g.fillStyle = paint(q); g.fillRect(X(xs[i] - size / 2), Y(ys[i] + size / 2), X(size) + 0.6, X(size) + 0.6); } };
const rules = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");

// ---- the readings of nine days, pass by pass (real)
function data(box, alt) {
  const R = DATA.cells, x = unpack(R.x, Int16Array), yy = unpack(R.y, Int16Array), v = unpack(R.v, Uint8Array), p = unpack(R.pass, Uint8Array), names = R.passes; let all = true;
  const tools = make("div", box, "tools"), k = slider(tools, "Pass", 1, names.length, 1, 5, (i) => `${i} of ${names.length}`), m = chart(make("div", box), alt, (g, X, Y) => squares(g, X, Y, x, yy, 27, (i) => (all || p[i] === k.value - 1 ? salt(28 + v[i] / 20) : null)));
  saltScale(box); const go = choose(box, [["all", "All nine days"], ["one", "One pass"]], "all", (w) => { all = w === "all"; tools.style.display = all ? "none" : ""; draw(); }), out = quiet(box);
  function draw() { m.redraw(); const q = names[k.value - 1]; if (all) say(out, [`${count(x.length)} readings`], ` in ${names.length} passes. Where passes overlap, you see the last one.`); else say(out, `Day ${num(q.day, 1)}, flying ${q.up ? "north" : "south"}: `, [`${count(q.n)} readings`], ". The speckle is the noise of the instrument."); }
  k.input.oninput = () => { k.put(); draw(); }; go();
}

// ---- one line across the plume: everything below is computed here
const LINE = DATA.line, NL = LINE.km.length, SET = DATA.set, meanL = LINE.y.reduce((a, b) => a + b, 0) / NL, YL = LINE.y.map((v) => v - meanL), KL = (a, b) => { const d = (Math.sqrt(3) * Math.abs(a - b)) / SET.north; return SET.size ** 2 * (1 + d) * Math.exp(-d); };
const spots = (M) => Array.from({ length: M }, (_, i) => LINE.km[0] + ((i + 0.5) / M) * (LINE.km[NL - 1] - LINE.km[0]));
const dotp = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function feats(M) { const Z = spots(M), L = cholesky(Z.map((a, i) => Z.map((b, j) => KL(a, b) + (i === j ? 1e-6 * SET.size ** 2 : 0)))), u = (x) => forward(L, Z.map((z) => KL(z, x))); return { Z, u, U: LINE.km.map(u) }; }
// the score of a way, and what the map needs: log 𝒩(y | 0, U Uᵀ + D) − fine
function sparse(way, { U }, noise) {
  const M = U[0].length, s2 = noise ** 2, lost = U.map((u) => Math.max(0, SET.size ** 2 - dotp(u, u))), D = lost.map((v) => s2 + (way === "fitc" ? v : 0)), B = Array.from({ length: M }, (_, i) => Array.from({ length: M }, (_, j) => (i === j ? 1 : 0))), b = new Float64Array(M); let fit = 0, det = 0, fine = 0;
  for (let n = 0; n < NL; n++) { const w = 1 / D[n], u = U[n]; for (let i = 0; i < M; i++) { b[i] += w * u[i] * YL[n]; for (let j = 0; j <= i; j++) B[i][j] += w * u[i] * u[j]; } fit += w * YL[n] ** 2; det += Math.log(D[n]); if (way === "vfe") fine += lost[n] / (2 * s2); if (way === "tight") fine += 0.5 * Math.log1p(lost[n] / s2); }
  for (let i = 0; i < M; i++) for (let j = i + 1; j < M; j++) B[i][j] = B[j][i];
  const L = cholesky(B), c = forward(L, b); for (let i = 0; i < M; i++) det += 2 * Math.log(L[i][i]);
  return { score: -0.5 * (fit - dotp(c, c) + det + NL * Math.log(2 * Math.PI)) - fine, L, c, lost };
}
function whole(noise) { const L = cholesky(LINE.km.map((a, i) => LINE.km.map((b, j) => KL(a, b) + (i === j ? noise ** 2 : 0)))), a = forward(L, YL); let det = 0; for (let i = 0; i < NL; i++) det += 2 * Math.log(L[i][i]); return { L, a, score: -0.5 * (dotp(a, a) + det + NL * Math.log(2 * Math.PI)) }; }
const north = (km) => 2 + km / 111.2, LATS = [[333.6, "5° N"], [889.6, "10° N"], [1445.6, "15° N"]];
function strip(box, alt) {
  let way = "vfe"; const xs = range(0, 1660, 20), exact = whole(SET.noise), eb = xs.map((x) => forward(exact.L, LINE.km.map((a) => KL(a, x)))), em = eb.map((t) => meanL + dotp(t, exact.a)), es = eb.map((t) => Math.sqrt(SET.size ** 2 - dotp(t, t))), tools = make("div", box, "tools"), m = slider(tools, "Inducing places", 2, 16, 1, 5, (v) => `${v}`); let now;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 290, [0, 1660], [28.5, 39.5], { yticks: [30, 32, 34, 36, 38], xticks: LATS, x: "latitude, along 47° W", y: "salinity, psu" }), X = xs.map(f.X), b = (mean, sd, s) => mean.map((v, i) => f.Y(v + s * sd[i])); let s = f.s + fill(area(X, b(now.mean, now.wide, -2), b(now.mean, now.wide, 2)), INKS[way], 0.14) + fill(area(X, b(now.mean, now.sd, -2), b(now.mean, now.sd, 2)), INKS[way], 0.25); LINE.km.forEach((x, i) => (s += dot(f.X(x), f.Y(LINE.y[i]), "muted", 2.6))); s += line(path(X, em.map(f.Y)), "ink", 1.6, 'stroke-dasharray="5 4"') + line(path(X, now.mean.map(f.Y)), INKS[way], 2.6); for (const z of now.Z) s += `<path d="M${f.X(z)},${f.Y(28.5)}l-5,-9h10z" fill="var(--f3)"/>`; return [290, s]; });
  const legend = make("div", box); const go = choose(box, [["vfe", "Lost variance is a fine (VFE)"], ["fitc", "Lost variance is noise (FITC)"]], "vfe", (k) => { way = k; draw(); }), out = quiet(box);
  function draw() { const F = feats(m.value), r = sparse(way, F, SET.noise), t = xs.map((x) => { const u = F.u(x), q = forward(r.L, u); return [meanL + dotp(q, r.c), Math.sqrt(dotp(q, q) + Math.max(0, SET.size ** 2 - dotp(u, u)))]; }), typical = Math.sqrt(r.lost.reduce((a, b) => a + b, 0) / NL); now = { Z: F.Z, mean: t.map((v) => v[0]), sd: t.map((v) => v[1]), wide: t.map((v) => Math.hypot(v[1], SET.noise)) }; p.redraw(); legend.replaceChildren(); key(legend, [["ink", "the exact map"], [INKS[way], WORDS[way] + ", two error bars"], [INKS[way], "the same for a new reading", "band"], ["f3", "inducing places", "dot"], ["muted", "readings", "dot"]]);
    say(out, `${m.value} places lose `, [`${num(typical, 2)} psu`], ` at a typical reading, and the noise is ${num(SET.noise, 2)} psu. The exact score is `, [num(exact.score, 1)], `, and ${WORDS[way]} says `, [num(r.score, 1)], "."); }
  m.input.oninput = () => { m.put(); draw(); }; go();
}
function peak(box, alt) {
  const ns = range(L10(0.3), L10(2.2), 0.02).map((v) => 10 ** v), exact = ns.map((n) => whole(n).score), tools = make("div", box, "tools"), m = slider(tools, "Inducing places", 2, 16, 1, 5, (v) => `${v}`); let set = {}; const top = Math.ceil(Math.max(...exact) / 10) * 10 + 10, best = (v) => v.indexOf(Math.max(...v));
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 290, [L10(0.3), L10(2.2)], [top - 130, top + 6], { left: 42, yticks: range(top - 120, top, 20), xticks: [0.4, 0.6, 1, 1.5, 2].map((v) => [L10(v), `${v}`]), x: "noise that we try, psu", y: "score of the 73 readings, nats" }); let s = f.s; for (const [way, v] of [["exact", exact], ["fitc", set.fitc], ["vfe", set.vfe], ["tight", set.tight]]) { const on = ns.map((_, i) => i).filter((i) => v[i] > top - 130), b = best(v); if (on.length > 1) s += line(path(on.map((i) => f.X(L10(ns[i]))), on.map((i) => f.Y(v[i]))), INKS[way], 2.4, way === "exact" ? 'stroke-dasharray="5 4"' : ""); if (v[b] > top - 130) s += `<line x1="${f.X(L10(ns[b]))}" x2="${f.X(L10(ns[b]))}" y1="${f.Y(v[b])}" y2="${290 - f.B}" stroke="var(--${INKS[way]})" stroke-dasharray="2 4"/>` + dot(f.X(L10(ns[b])), f.Y(v[b]), INKS[way], 5); } return [290, s]; });
  key(box, ["exact", "fitc", "vfe", "tight"].map((w) => [INKS[w], WORDS[w]])); const out = quiet(box), draw = () => { const F = feats(m.value); for (const way of ["fitc", "vfe", "tight"]) set[way] = ns.map((n) => sparse(way, F, n).score); p.redraw(); const at = (v) => [`${num(ns[best(v)], 2)} psu`]; say(out, "The best noise: ", at(exact), " for the exact score, ", at(set.fitc), " for FITC, ", at(set.vfe), " for VFE, and ", at(set.tight), " for the tighter bound."); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- all 3,347 readings: the scores with the settings held (computed)
const MS = [25, 50, 100, 200, 400, 800, 1600], MT = [[L10(25), "25"], [L10(100), "100"], [L10(400), "400"], [L10(1600), "1,600"]], pick = (way) => DATA.places.filter((q) => q.way === way).sort((a, b) => a.M - b.M);
function gap(box, alt) {
  const tools = make("div", box, "tools"), m = slider(tools, "Inducing places", 0, 6, 1, 4, (v) => count(MS[v])), E = DATA.exact.score, p = plot(make("div", box), alt, (W) => { const f = frame(W, 290, [L10(23), L10(1750)], [0.7, 4.25], { left: 50, yticks: [], xticks: MT, x: "inducing places", y: "nats below the exact score" }); let s = f.s + rules(f, W, [[1, "10"], [2, "100"], [3, "1,000"], [4, "10,000"]]) + `<line x1="${f.X(L10(MS[m.value]))}" x2="${f.X(L10(MS[m.value]))}" y1="18" y2="${290 - f.B}" stroke="var(--ink)" stroke-dasharray="3 4"/>`; for (const way of ["vfe", "tight", "power", "fitc"]) { const q = pick(way), x = q.map((v) => f.X(L10(v.M))), y = q.map((v) => f.Y(L10(E - v.fixed))); s += line(path(x, y), INKS[way], 2.6) + x.map((v, i) => dot(v, y[i], INKS[way], 4)).join(""); } return [290, s]; });
  key(box, ["vfe", "tight", "power", "fitc"].map((w) => [INKS[w], WORDS[w]])); const out = quiet(box), draw = () => { p.redraw(); const g = (w) => count(E - pick(w)[m.value].fixed); say(out, [`${count(MS[m.value])} places`], ": VFE is ", [`${g("vfe")} nats`], " below the exact score, the tighter bound ", [`${g("tight")}`], ", and FITC ", [`${g("fitc")}`], ". Only for the first two does this say how good the summary is."); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- the noise that each score prefers (computed)
function noise(box, alt) {
  const tools = make("div", box, "tools"), m = slider(tools, "Inducing places", 0, 6, 1, 4, (v) => count(MS[v])), parts = halves(box, ["The noise it finds, psu", "The map is off by, psu"]), ways = ["vfe", "tight", "power", "fitc"];
  const one = (parent, what, y0, y1, ticks, more) => plot(make("div", parent), alt, (W) => { const f = frame(W, 270, [L10(23), L10(1750)], [y0, y1], { yticks: ticks, digits: 1, xticks: MT, x: "inducing places", y: "\u00a0" }); let s = f.s + more(f, W) + `<line x1="${f.X(L10(MS[m.value]))}" x2="${f.X(L10(MS[m.value]))}" y1="18" y2="${270 - f.B}" stroke="var(--ink)" stroke-dasharray="3 4"/>`; for (const way of ways) { const q = pick(way), x = q.map((v) => f.X(L10(v.M))), y = q.map((v) => f.Y(v[what])); s += line(path(x, y), INKS[way], 2.4) + x.map((v, i) => dot(v, y[i], INKS[way])).join(""); } return [270, s]; });
  const flat = (v, c, w) => (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--${c})" stroke-width="${w}" stroke-dasharray="6 4"/>`, a = one(parts[0], "noise", 0.5, 1.1, [0.5, 0.7, 0.9, 1.1], (f, W) => flat(DATA.exact.noise, "ink", 2)(f, W) + flat(DATA.cross, "f3", 2)(f, W)), top = Math.ceil(Math.max(...ways.flatMap((w) => pick(w).map((q) => q.off))) * 5) / 5, b = one(parts[1], "off", 0, top, range(0, top, 0.2).filter((_, i) => top < 1.1 || i % 2 === 0), () => "");
  key(box, [...ways.map((w) => [INKS[w], WORDS[w]]), ["ink", "the exact GP"], ["f3", "crossing passes, no GP at all"]]); const out = quiet(box), draw = () => { a.redraw(); b.redraw(); const v = pick("vfe")[m.value], q = pick("fitc")[m.value]; say(out, `With ${count(MS[m.value])} places, VFE finds a noise of `, [`${num(v.noise, 2)} psu`], ` and a reach of ${count(v.north)} km to the north, and FITC `, [`${num(q.noise, 2)} psu`], ` and ${count(q.north)} km. The exact GP finds ${num(DATA.exact.noise, 2)} psu and ${count(DATA.exact.north)} km.`); };
  m.input.oninput = () => { m.put(); draw(); }; draw();
}

// ---- the places on the move (computed; the path is replayed)
function move(box, alt) {
  let way = "fitc", start = null; const tools = make("div", box, "tools"), MV = DATA.move, last = Math.max(...MV.at.fitc), k = slider(tools, "Step of the optimizer", 0, 100, 1, 100, (v) => count(Math.round(last * (v / 100) ** 2))), parts = halves(box, ["The noise, psu", "The score, nats"]), E = DATA.exact.score, now = () => last * (k.value / 100) ** 2, S = (v) => Math.sqrt(v);
  const one = (parent, what, y0, y1, ticks, words, Y, level) => plot(make("div", parent), alt, (W) => { const f = frame(W, 270, [0, S(last)], [y0, y1], { left: 50, yticks: [], xticks: [[0, "0"], [S(50), "50"], [S(200), "200"], [S(last), count(last)]].slice(0, 4), x: "step", y: words }); let s = f.s + rules(f, W, ticks) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(level)}" y2="${f.Y(level)}" stroke="var(--ink)" stroke-width="2" stroke-dasharray="6 4"/>`; for (const w of ["vfe", "fitc"]) { const on = MV.at[w].map((_, i) => i).filter((i) => MV.at[w][i] <= now() + 0.5); s += line(path(on.map((i) => f.X(S(MV.at[w][i]))), on.map((i) => f.Y(clamp(Y(MV[what][w][i]), y0, y1)))), INKS[w], 2.8); const i = on[on.length - 1]; s += dot(f.X(S(MV.at[w][i])), f.Y(clamp(Y(MV[what][w][i]), y0, y1)), INKS[w], 4.5); } return [270, s]; });
  const a = one(parts[0], "noise", -2.5, 0.2, [[-2, "0.01"], [-1, "0.1"], [0, "1"]], "psu, on a logarithmic scale", L10, L10(DATA.exact.noise)), b = one(parts[1], "score", -6600, -3500, [[-6000, "−6,000"], [-5000, "−5,000"], [-4000, "−4,000"]], "nats", (v) => v, E);
  key(box, [["f1", "FITC"], ["f4", "VFE"], ["ink", "the exact GP"]]); const out = quiet(box), near = (w) => { let i = 0; while (i + 1 < MV.at[w].length && MV.at[w][i + 1] <= now() + 0.5) i++; return i; };
  const draw = () => { a.redraw(); b.redraw(); const f = near("fitc"), v = near("vfe"), d = MV.score.fitc[f] - E; say(out, "FITC: noise ", [`${num(MV.noise.fitc[f], MV.noise.fitc[f] < 0.02 ? 4 : 3)} psu`], `, and its score is ${count(Math.abs(d))} nats `, [d > 0 ? "above" : "below"], " the exact one. VFE: noise ", [`${num(MV.noise.vfe[v], 2)} psu`], `, and ${count(E - MV.score.vfe[v])} nats below.`); };
  k.input.oninput = () => { k.put(); draw(); }; draw();
}

// ---- eight windows of 2024 (computed)
function windows(box, alt) {
  const R = DATA.windows; let moved = false; const p = plot(make("div", box), alt, (W) => { const f = frame(W, 300, [-0.5, 7.5], [0, 1.26], { yticks: [0, 0.3, 0.6, 0.9, 1.2], digits: 1, xticks: R.map((r, i) => [i, W > 520 || i % 2 === 0 ? r.name : ""]), x: "start of the nine days, 2024", y: "noise of one reading, psu" }); let s = f.s; R.forEach((r, i) => { const x = f.X(i), w = Math.min(26, (W / 8) * 0.34); s += `<line x1="${x - w}" x2="${x + w}" y1="${f.Y(r.cross)}" y2="${f.Y(r.cross)}" stroke="var(--f3)" stroke-width="3"/><line x1="${x - w}" x2="${x + w}" y1="${f.Y(r.exact)}" y2="${f.Y(r.exact)}" stroke="var(--ink)" stroke-width="2.4" stroke-dasharray="5 3"/>` + dot(x - w / 2, f.Y(moved ? r.vfe_moved : r.vfe), "f4", 5.5) + dot(x + w / 2, f.Y(moved ? r.fitc_moved : r.fitc), "f1", 5.5); }); return [300, s]; });
  key(box, [["f3", "crossing passes"], ["ink", "the exact GP"], ["f4", "VFE", "dot"], ["f1", "FITC", "dot"]]); const go = choose(box, [["stay", "400 places that stay"], ["move", "150 places that may move"]], "stay", (k) => { moved = k === "move"; p.redraw(); const m = (n) => [`${num(R.reduce((a, r) => a + r[n] - r.exact, 0) / 8, 2).replace(/^(?=\d)/, "+")} psu`]; say(out, "Against the exact GP, on average over the eight windows: VFE ", m(moved ? "vfe_moved" : "vfe"), ", FITC ", m(moved ? "fitc_moved" : "fitc"), "."); }), out = quiet(box); go();
}

// ---- the maps in the middle of the nine days (computed)
function maps(box, alt) {
  const G = DATA.maps, x = unpack(G.x, Int16Array), yy = unpack(G.y, Int16Array), T = {}; for (const w of Object.keys(G.mean)) T[w] = [unpack(G.mean[w], Int16Array), unpack(G.sd[w], Uint8Array)]; let way = "exact";
  const [l, r] = halves(box, ["Salinity", "Its error bar (one standard deviation)"]), a = chart(l, alt, (g, X, Y) => squares(g, X, Y, x, yy, 50, (i) => salt(T[way][0][i] / 100))), b = chart(r, alt, (g, X, Y) => squares(g, X, Y, x, yy, 50, (i) => bar(T[way][1][i] / 100))); saltScale(l); scale(r, "0", "1.6 psu", (t) => bar(1.6 * t));
  const go = choose(box, [["exact", "Exact"], ["vfe", "VFE, 400 places"], ["fitc", "FITC, 400 places"], ["moved", "FITC, 150 moved"]], "exact", (k) => { way = k; a.redraw(); b.redraw(); const q = G.said[k]; if (k === "exact") say(out, "All 3,347 readings and no approximation. The error bar is ", [`${num(q.bar, 2)} psu`], " on average."); else say(out, "Off by ", [`${num(q.off, 2)} psu`], " from the exact map, and it says ", [`±${num(q.bar, 2)} psu`], ` where the exact GP says ±${num(G.said.exact.bar, 2)}.`); }), out = quiet(box); go();
}

const FIGURES = { data, strip, peak, gap, noise, move, windows, maps };
