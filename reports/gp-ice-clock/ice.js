// ---- a clock in the ice: orange the evidence, blue leave-one-out, purple a wave or a smooth kernel, ages in thousand years
const T = DATA.age, Y = DATA.isotopes, S = DATA.scan, RED = S.settings, CLAIM = DATA.claimed, sum = (v) => v.reduce((a, b) => a + b, 0);
const thousands = (F, y) => ({ yticks: y, xticks: F, x: "thousand years ago", left: 34 });
const nats = (v, d = 1) => `${v > 0 ? "+" : ""}${num(v, d)}`, years = (p) => `${count(Math.round(p * 100) * 10)} years`;
// what a wave of a period adds to the evidence, and its best cosine and sine, for a prior spread w of both
function wave([a, b, c, u, v], w) {
  const A = 1 + w * w * a, B = w * w * b, C = 1 + w * w * c, D = A * C - B * B, p = (w * w * (C * u - B * v)) / D, q = (w * w * (A * v - B * u)) / D;
  return { gain: 0.5 * (u * p + v * q) - 0.5 * Math.log(D), cos: p, sin: q };
}
const nearest = (list, v) => list.reduce((k, p, i) => (Math.abs(Math.log(p / v)) < Math.abs(Math.log(list[k] / v)) ? i : k), 0);
const atWidth = (row, w) => { const W = S.widths, x = Math.log(w), k = clamp(W.findIndex((v) => v >= w - 1e-9), 1, W.length - 1), u = (x - Math.log(W[k - 1])) / Math.log(W[k] / W[k - 1]); return S.one[k - 1][row] * (1 - u) + S.one[k][row] * u; };

// ---- the record, and the wave of a period that fits it best
function core(box, alt) {
  const claim = nearest(S.periods, CLAIM), period = (v) => (v === claim ? CLAIM : S.periods[v]), at = (v) => (v === claim ? DATA.product : S.products[v]); let k = claim, out = null;
  const p = plot(make("div", box), alt, (W) => {
    const F = frame(W, 300, [50, 30], [-47, -36], { ...thousands([50, 45, 40, 35, 30].map((v) => [v, `${v}`]), [-46, -44, -42, -40, -38]), y: "δ¹⁸O, ‰: warm at the top, cold at the bottom" }), w = wave(at(k), S.width), P = period(k);
    const xs = range(30, 50, 0.05), middle = DATA.mean;
    return [300, F.s + line(path(T.map(F.X), Y.map(F.Y)), "ink", 1.1) + line(path(xs.map(F.X), xs.map((t) => F.Y(middle + w.cos * Math.cos((2 * Math.PI * t) / P) + w.sin * Math.sin((2 * Math.PI * t) / P)))), "f2", 2.4)];
  });
  key(box, [["ink", "the ice, an average over 20 years"], ["f2", "the most likely wave with this period"]]);
  const s = slider(make("div", box, "tools"), "Period", 0, S.periods.length - 1, 1, k, (v) => years(period(v))); out = quiet(box);
  const talk = () => { k = s.value; s.put(); p.redraw(); const w = wave(at(k), S.width); say(out, "This wave is ", [`${num(Math.hypot(w.cos, w.sin), 2)} ‰`], " high. For a clock with this period, the evidence says ", [nats(w.gain)], " nats, and leave-one-out ", [nats(atWidth(k, S.width), 2)], "."); };
  s.input.oninput = talk; talk();
}

// ---- lose a piece of the core (live)
function piece(box, alt) {
  const live = DATA.live, at = T.map((t, i) => i).filter((i) => T[i] > live[0] && T[i] <= live[1] + 1e-9), t = at.map((i) => T[i]), y = at.map((i) => Y[i]), N = t.length, middle = sum(y) / N;
  let kind = "rough", out = null; const tools = make("div", box, "tools"), long = slider(tools, "Missing piece", 1, 60, 1, 1, (v) => `${v * 20} years`), where = slider(tools, "Where", 0, N - 1, 1, 91, (v) => `${num(t[v], 1)} thousand years ago`);
  const cov = (r) => { const s = DATA.kernels[kind]; return s.size ** 2 * (kind === "rough" ? Math.exp(-Math.abs(r) / s.reach) : Math.exp(-0.5 * (r / s.reach) ** 2)) + DATA.middle ** 2; };
  const solve = () => {
    const a = clamp(where.value - Math.floor(long.value / 2), 0, N - long.value), gone = (i) => i >= a && i < a + long.value, rest = range(0, N - 1, 1).filter((i) => !gone(i)), noise = DATA.kernels[kind].noise ** 2;
    const L = cholesky(rest.map((i, m) => rest.map((j, n) => (n > m ? 0 : cov(t[i] - t[j]) + (i === j ? noise : 0))))), z = forward(L, rest.map((i) => y[i] - middle));
    const xs = range(0, N - 1, 1), fit = xs.map((i) => { const w = forward(L, rest.map((j) => cov(t[i] - t[j]))); return [middle + w.reduce((s, v, k) => s + v * z[k], 0), Math.sqrt(Math.max(cov(0) - w.reduce((s, v) => s + v * v, 0), 0) + noise)]; });
    return { a, gone, xs, fit };
  };
  let now = null; const p = plot(make("div", box), alt, (W) => {
    const q = (now = solve()), F = frame(W, 320, [live[1], live[0]], [-47.5, -36.5], { ...thousands([40, 39, 38, 37, 36].map((v) => [v, `${v}`]), [-46, -44, -42, -40, -38]), y: "δ¹⁸O, ‰" }), X = q.xs.map((i) => F.X(t[i])), half = Math.max(3, (F.X(t[0]) - F.X(t[1])) / 2), x0 = F.X(t[q.a]) + half, x1 = F.X(t[q.a + long.value - 1]) - half;
    return [320, F.s + `<rect x="${Math.min(x0, x1)}" y="${F.T}" width="${Math.abs(x1 - x0)}" height="${320 - F.T - F.B}" fill="var(--f1)" opacity="0.13"/>` + fill(area(X, q.fit.map(([m, s]) => F.Y(m - 1.645 * s)), q.fit.map(([m, s]) => F.Y(m + 1.645 * s))), "f4", 0.2) + line(path(X, q.fit.map(([m]) => F.Y(m))), "f4", 2) + q.xs.map((i) => dot(F.X(t[i]), F.Y(y[i]), q.gone(i) ? "f1" : "ink", q.gone(i) ? 3 : 1.8)).join("")];
  });
  key(box, [["ink", "readings that are used", "dot"], ["f1", "missing", "dot"], ["f4", "predicted, with the 90 % range of a reading", "band"]]);
  const talk = () => { long.put(); where.put(); p.redraw(); if (!out || !now) return; const g = now.xs.filter(now.gone), off = Math.sqrt(sum(g.map((i) => (y[i] - now.fit[i][0]) ** 2)) / g.length), said = Math.sqrt(sum(g.map((i) => now.fit[i][1] ** 2)) / g.length); say(out, g.length > 1 ? "Here the piece is wrong by " : "Here the reading is wrong by ", [`${num(off, 1)} ‰`], `${g.length > 1 ? ", typically" : ""}, and the model expected ${num(said, 1)} ‰.`); };
  long.input.oninput = where.input.oninput = talk; const go = choose(box, [["rough", "Red noise"], ["smooth", "A smooth kernel (RBF)"]], kind, (v) => { kind = v; talk(); }); out = quiet(box); go();
}

// ---- one reading after the other (measured)
function chain(box, alt) {
  const C = DATA.chain, WAYS = { "clock 1": ["A clock, weights of about 1 ‰", "f1"], "clock 10": ["A clock, weights up to 10 ‰ or so", "f2"], smooth: ["A smooth kernel", "f3"] }; let way = "clock 10", most = 1000, out = null;
  const p = plot(make("div", box), alt, (W) => {
    const g = C[way], n = C.n.filter((v) => v <= most), low = way === "smooth" ? (most < 1000 ? -8 : -36) : -7, F = frame(W, 290, [0, most], [low, 1.5], { left: 34, yticks: way === "smooth" ? (most < 1000 ? [-8, -6, -4, -2, 0] : [-30, -20, -10, 0]) : [-6, -4, -2, 0], xticks: (most < 1000 ? [0, 25, 50, 75, 100] : [0, 250, 500, 750, 1000]).map((v) => [v, count(v)]), x: "readings that were seen, in a random order", y: "gain over red noise so far, nats" });
    const m = n.length, end = [F.X(n[m - 1]), F.Y(g[m - 1])]; let s = F.s + line(path([F.L, W - F.R], [F.Y(0), F.Y(0)]), "ink", 1, 'stroke-dasharray="3 3"') + line(path([0, ...n].map(F.X), [0, ...g.slice(0, m)].map(F.Y)), WAYS[way][1], 2.6);
    if (most === 1000) s += dot(...end, WAYS[way][1], 4.5) + text(end[0] - 8, end[1] - 10, "the evidence", "end", "ink");
    return [290, s];
  });
  const talk = () => { p.redraw(); if (!out) return; const g = C[way], n = C.n; say(out, "After 100 readings: ", [nats(g[n.indexOf(100)])], ". After all 1,000: ", [nats(g[g.length - 1])], ". The last 500 add ", [nats(g[g.length - 1] - g[n.indexOf(500)])], ". Leave-one-out only looks at the slope at the end."); };
  const a = choose(box, Object.entries(WAYS).map(([k, v]) => [k, v[0]]), way, (v) => { way = v; talk(); }), b = choose(box, [[1000, "All readings"], [100, "The first hundred"]], most, (v) => { most = v; talk(); }); out = quiet(box); a(); b();
}

// ---- every period, asked twice
function scan(box, alt) {
  const lx = Math.log2, tools = make("div", box, "tools"), width = slider(tools, "Prior spread of the two weights", -1, 2, 0.05, Math.log10(S.width), (v) => `${num(10 ** v, 10 ** v < 10 ? 1 : 0)} ‰`); let out = null;
  const p = plot(make("div", box), alt, (W) => {
    const w = 10 ** width.value, F = frame(W, 310, [lx(0.5), lx(6)], [-12, 4], { left: 34, top: 26, yticks: [-12, -8, -4, 0, 4], xticks: [0.5, 1, 1.47, 3, 6].map((v) => [lx(v), count(v * 1000)]), x: "period of the clock, years", y: "gain from a clock, nats" }), X = S.periods.map((v) => F.X(lx(v)));
    return [310, F.s + `<line x1="${F.X(lx(CLAIM))}" x2="${F.X(lx(CLAIM))}" y1="${F.T}" y2="${310 - F.B}" stroke="var(--muted)" stroke-dasharray="2 3"/>` + line(path([F.L, W - F.R], [F.Y(0), F.Y(0)]), "ink", 1, 'stroke-dasharray="3 3"') + line(path(X, S.products.map((q) => F.Y(clamp(wave(q, w).gain, -12, 4)))), "f1", 2.2) + line(path(X, S.periods.map((_, i) => F.Y(atWidth(i, w)))), "f4", 2.4)];
  });
  key(box, [["f1", "the evidence"], ["f4", "leave-one-out"], ["ink", "dashed: no clock"]]); out = quiet(box);
  const talk = () => { width.put(); p.redraw(); const w = 10 ** width.value, g = S.products.map((q) => wave(q, w).gain), top = g.indexOf(Math.max(...g)), mean = Math.log(sum(g.map(Math.exp)) / g.length), c = wave(DATA.product, w).gain; say(out, `For ${years(CLAIM)} the evidence says `, [nats(c)], `. The best period is ${years(S.periods[top])} with ${nats(g[top])}, and for a clock of any period it is `, [nats(mean)], "."); };
  width.input.oninput = talk; talk();
}

// ---- cores with a clock that we put in (made up)
function planted(box, alt) {
  const D = DATA.planted, h = D.heights, NAMES = { evidence: ["the evidence, if we know the period", "f1"], any_period: ["the evidence for any period", "f2"], one: ["leave-one-out, if we know the period", "f4"] }; let how = "share";
  const p = plot(make("div", box), alt, (W) => {
    const share = how === "share", F = frame(W, 290, [0, 2], share ? [0, 100] : [-4, 34], { left: 34, top: 26, yticks: share ? [0, 25, 50, 75, 100] : [0, 10, 20, 30], xticks: [0, 0.5, 1, 1.5, 2].map((v) => [v, num(v)]), x: "height of the clock that we put in, ‰", y: share ? "made-up cores where it says “a clock”, %" : "typical gain from a clock, nats" });
    return [290, F.s + (share ? "" : line(path([F.L, W - F.R], [F.Y(0), F.Y(0)]), "ink", 1, 'stroke-dasharray="3 3"')) + Object.entries(NAMES).map(([k, [, c]]) => { const v = share ? D[k].map((u) => 100 * u) : D.median.map((m) => m[k === "evidence" ? 0 : k === "one" ? 1 : 2]); return line(path(h.map(F.X), v.map(F.Y)), c, 2.4) + h.map((x, i) => dot(F.X(x), F.Y(v[i]), c, 3.4)).join(""); }).join("")];
  });
  key(box, Object.values(NAMES).map(([w, c]) => [c, w])); choose(box, [["share", "How often it says yes"], ["size", "How sure it is"]], how, (v) => { how = v; p.redraw(); })();
}

// ---- the longer the piece, the larger the error (measured)
function gap(box, alt) {
  const C = DATA.curve, lx = Math.log2, p = plot(make("div", box), alt, (W) => { const F = frame(W, 270, [lx(18), lx(2200)], [0, 2], { left: 30, top: 26, digits: 1, yticks: [0, 0.5, 1, 1.5, 2], xticks: [20, 100, 400, 1000, 2000].map((v) => [lx(v), count(v)]), x: "missing piece, years", y: "typical error, ‰" }), X = C.map((c) => F.X(lx(20 * c.length))); return [270, F.s + line(path(X, C.map((c) => F.Y(c.said))), "f4", 2, 'stroke-dasharray="5 4"') + line(path(X, C.map((c) => F.Y(c.error))), "f1", 2.4) + C.map((c, i) => dot(X[i], F.Y(c.error), "f1", 3.4)).join("")]; });
  key(box, [["f1", "how wrong it was"], ["f4", "dashed: what the model expected"]]); return p;
}

const FIGURES = { core, piece, chain, scan, planted, gap };
