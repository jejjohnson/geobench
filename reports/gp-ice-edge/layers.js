// ---- the edge of the sea ice near Svalbard: places in 1000 km on an equal-area map, shares of ice in percent
const ONE = DATA.one, NC = ONE.cells, PCT = (s) => unpack(s, Int16Array), GRID = Object.fromEntries(Object.entries(ONE.grids).map(([k, s]) => [k, PCT(s)]));
const NAMES = { truth: "The satellite", smooth: "One smooth layer", pp: "Two layers", squashed: "One layer in an S-curve" };
const icy = (u) => mix(dark() ? [16, 52, 84] : [38, 104, 168], dark() ? [226, 236, 242] : [246, 250, 252], u), LANDS = () => (dark() ? [70, 66, 62] : [190, 184, 174]);
const PCTS = [[0, "0"], [50, "50"], [100, "100 %"]], cutAt = (id, F, W, H) => `<clipPath id="${id}"><rect x="${F.L}" y="${F.T}" width="${W - F.L - F.R}" height="${H - F.T - F.B}"/></clipPath>`;
const gridlines = (F, W, ticks) => ticks.map(([v, w]) => `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(v)}" y2="${F.Y(v)}" stroke="var(--rule)"/>` + text(F.L - 6, F.Y(v) + 4, w, "end")).join("");

// ---- the map, and a section across the edge
function map(box, alt) {
  let kind = "truth"; const row = make("div", box, "row"), left = make("div", row), right = make("div", row), S = ONE.section;
  const p = plot(left, alt, (W) => {
    const w = Math.min(W, 420), X = (x) => ((x + 1) / 2) * w, Y = (y) => ((1 - y) / 2) * w, V = GRID[kind];
    let s = picture(0, 0, w, w, NC, NC, (i, r) => { const k = (NC - 1 - r) * NC + i; return GRID.truth[k] < 0 ? LANDS() : icy(V[k] / 100); });
    ONE.x.forEach(([a, b], n) => (s += `<circle cx="${X(a).toFixed(1)}" cy="${Y(b).toFixed(1)}" r="3" fill="rgb(${icy(ONE.ice[n] / 100).map(Math.round)})" stroke="var(--f1)" stroke-width="1.2"/>`));
    return [w, s + `<path d="M${X(S.from[0])},${Y(S.from[1])}L${X(S.to[0])},${Y(S.to[1])}" stroke="var(--f2)" stroke-width="2" stroke-dasharray="6 4"/>`];
  });
  const q = plot(right, "The share of ice along the dashed line, from the satellite and from the chosen model", (W) => {
    const H = Math.min(Math.max(W * 0.8, 250), 360), F = frame(W, H, [0, S.length], [-25, 125], { left: 40, yticks: [], xticks: range(0, S.length, 400).map((v) => [v, count(v)]), x: "km from the southern end of the dashed line", y: "share of ice, %" }), xs = S.truth.map((_, i) => F.X((i * S.length) / (S.truth.length - 1)));
    let s = F.s + gridlines(F, W, PCTS.map(([v]) => [v, `${v}`])); if (kind !== "truth") { const [m, lo, hi] = S[kind]; s += cutAt("section", F, W, H) + `<g clip-path="url(#section)">` + fill(area(xs, lo.map(F.Y), hi.map(F.Y)), "f4", 0.22) + line(path(xs, m.map(F.Y)), "f4", 2.4) + "</g>"; }
    let pen = false, d = ""; S.truth.forEach((v, i) => { if (v === null) pen = false; else { d += `${pen ? "L" : "M"}${xs[i].toFixed(1)},${F.Y(v).toFixed(1)}`; pen = true; } });
    return [H, s + line(d, "ink", 1.8)];
  });
  repaint(p); key(box, [["f1", "a reading", "dot"], ["ink", "the satellite, on the dashed line"], ["f4", "the model, and its 90 % range"]]); legend(box, "open water", "ice", (u) => icy(u));
  choose(box, Object.entries(NAMES), kind, (k) => { kind = k; p.redraw(); q.redraw(); })();
}

// ---- the two layers of the fitted stack
function two(box, alt) {
  const row = make("div", box, "row"), left = make("div", row), right = make("div", row), C = ONE.curve, H0 = C.h[0], H1 = C.h[C.h.length - 1]; let spot = null;
  make("b", left, "", "First layer: a place becomes a number"); make("b", right, "", "Second layer: the number becomes ice");
  const tone = (u) => mix(mix(rgb("f2"), rgb("paper"), clamp(2 * u, 0, 1)), rgb("f3"), clamp(2 * u - 1, 0, 1)), h = GRID.hidden, val = (k) => h[k] / 1000, unit = (v) => (v - H0) / (H1 - H0);
  const p = plot(left, alt, (W) => {
    const w = Math.min(W, 420); let s = picture(0, 0, w, w, NC, NC, (i, r) => { const k = (NC - 1 - r) * NC + i; return GRID.truth[k] < 0 ? LANDS() : tone((Math.floor(4 * val(k)) / 4 + 0.125 - H0) / (H1 - H0)); });
    if (spot) s += `<circle cx="${((spot[0] + 0.5) * w) / NC}" cy="${w - ((spot[1] + 0.5) * w) / NC}" r="6" fill="none" stroke="var(--f1)" stroke-width="3"/>`; return [w, s];
  });
  const q = plot(right, "The share of ice against the hidden number: flat at zero, steep in the middle, flat at one hundred percent", (W) => {
    const H = Math.min(Math.max(W * 0.9, 260), 400), F = frame(W, H, [H0, H1], [-20, 120], { left: 40, yticks: [], xticks: range(Math.ceil(H0), Math.floor(H1), 1).map((v) => [v, num(v, 0)]), x: "hidden number", y: "share of ice, %" }), xs = C.h.map(F.X);
    let s = F.s + gridlines(F, W, PCTS.map(([v]) => [v, `${v}`])) + fill(area(xs, C.mean.map((m, i) => F.Y(m - 1.645 * C.sd[i])), C.mean.map((m, i) => F.Y(m + 1.645 * C.sd[i]))), "f4", 0.25);
    ONE.hidden.forEach((v, n) => (s += `<circle cx="${F.X(v).toFixed(1)}" cy="${F.Y(ONE.ice[n]).toFixed(1)}" r="2.6" fill="var(--f1)" opacity="0.6"/>`)); s += line(path(xs, C.mean.map(F.Y)), "f4", 2.6);
    if (spot) { const v = val(spot[1] * NC + spot[0]), i = Math.round(clamp(unit(v), 0, 1) * (C.h.length - 1)); s += `<line x1="${F.X(v)}" x2="${F.X(v)}" y1="${F.T}" y2="${H - F.B}" stroke="var(--f1)" stroke-dasharray="4 3"/>` + dot(F.X(v), F.Y(C.mean[i]), "f1", 6); }
    return [H, s];
  });
  repaint(p); key(box, [["f1", "a reading", "dot"], ["f4", "the second layer, and its 90 % range"]], ); const out = quiet(box); out.textContent = "Point at the map.";
  const go = (a, b) => { const w = Math.min(p.svg.clientWidth, 420), i = Math.floor((a / w) * NC), j = Math.floor(((w - b) / w) * NC); if (i < 0 || j < 0 || i >= NC || j >= NC || GRID.truth[j * NC + i] < 0) return; spot = [i, j]; p.redraw(); q.redraw(); say(out, "Hidden number ", [num(val(j * NC + i), 2)], ", so the ice covers ", [`${num(GRID.pp[j * NC + i], 0)} %`], `. The satellite says ${num(GRID.truth[j * NC + i], 0)} %.`); };
  hover(p.svg, go, () => {});
}

// ---- one layer, written with points or with waves (live)
const rough = (d, l) => { const a = (Math.sqrt(3) * Math.abs(d)) / l; return (1 + a) * Math.exp(-a); };
const back = (L, z) => { const w = z.slice(); for (let i = w.length - 1; i >= 0; i--) { w[i] /= L[i][i]; for (let j = 0; j < i; j++) w[j] -= L[i][j] * w[i]; } return w; };
const inner = (a, b) => { let v = 0; for (let i = 0; i < a.length; i++) v += a[i] * b[i]; return v; };
function layer(box, alt) {
  const K = ONE.kernel, use = DATA.few, X = use.map((n) => ONE.hidden[n]), Y = use.map((n) => (ONE.ice[n] - K.middle) / K.spread), lo = ONE.curve.h[0], hi = ONE.curve.h[ONE.curve.h.length - 1], at = range(0, 140, 1).map((i) => lo + (i * (hi - lo)) / 140), k = (a, b) => K.variance * rough(a - b, K.length); let kind = "points";
  const cols = { points: (M) => { const Z = range(0, M - 1, 1).map((i) => lo + 0.15 + (i * (hi - lo - 0.3)) / Math.max(M - 1, 1)), L = cholesky(Z.map((a, i) => Z.map((b, j) => k(a, b) + (i === j ? 1e-6 : 0)))); return { Z, of: (h) => forward(L, Z.map((z) => k(h, z))) }; }, waves: (M) => { const F = M / 2, a = Math.sqrt(K.variance / F); return { of: (h) => { const f = []; for (let i = 0; i < F; i++) { const t = (DATA.omega[i] * h) / K.length; f.push(a * Math.cos(t), a * Math.sin(t)); } return f; } }; } };
  const regress = ({ of }, rest) => { const P = X.map(of), M = P[0].length, A = range(0, M - 1, 1).map((i) => range(0, M - 1, 1).map((j) => P.reduce((s, r) => s + r[i] * r[j], 0) / K.noise + (i === j ? 1 : 0))), L = cholesky(A), w = back(L, forward(L, range(0, M - 1, 1).map((i) => P.reduce((s, r, n) => s + (r[i] * Y[n]) / K.noise, 0)))); return at.map((h) => { const u = of(h), z = forward(L, u); return [inner(u, w), inner(z, z), rest ? Math.max(K.variance - inner(u, u), 0) : 0]; }); };
  const Le = cholesky(X.map((a, i) => X.map((b, j) => k(a, b) + (i === j ? K.noise : 0)))), ze = forward(Le, Y), exact = at.map((h) => { const c = forward(Le, X.map((a) => k(h, a))); return [inner(c, ze), Math.sqrt(Math.max(K.variance - inner(c, c), 0))]; });
  const tools = make("div", box, "tools"), many = slider(tools, "Weights", 2, 40, 2, 4, (v) => `${v}`), pc = (v) => K.middle + K.spread * v;
  const p = plot(make("div", box), alt, (W) => {
    const H = 330, F = frame(W, H, [lo, hi], [-60, 170], { left: 40, yticks: [], xticks: range(Math.ceil(lo), Math.floor(hi), 1).map((v) => [v, num(v, 0)]), x: "hidden number", y: "share of ice, %" }), C = cols[kind](many.value), R = regress(C, kind === "points"), xs = at.map(F.X), band = (s) => area(xs, R.map((r, i) => F.Y(pc(r[0] - 1.645 * s(r)))), R.map((r) => F.Y(pc(r[0] + 1.645 * s(r)))));
    let s = F.s + gridlines(F, W, PCTS.map(([v]) => [v, `${v}`])) + cutAt("layer", F, W, H) + `<g clip-path="url(#layer)">`; if (kind === "points") s += fill(band((r) => Math.sqrt(r[1] + r[2])), "f3", 0.3);
    s += fill(band((r) => Math.sqrt(r[1])), "f4", 0.35) + line(path(xs, R.map((r) => F.Y(pc(r[0])))), "f4", 2.4); for (const q of [-1.645, 0, 1.645]) s += line(path(xs, exact.map((e) => F.Y(pc(e[0] + q * e[1])))), "ink", q ? 1.1 : 1.6, 'stroke-dasharray="5 4"');
    s += X.map((x, n) => dot(F.X(x), F.Y(pc(Y[n])), "f1", 3.6)).join("") + "</g>"; if (C.Z) s += C.Z.map((z) => `<path d="M${F.X(z)},${H - F.B - 10}l-4,8h8z" fill="var(--f3)"/>`).join(""); return [H, s];
  });
  key(box, [["f1", "a reading", "dot"], ["ink", "the exact GP, and its 90 % range"], ["f4", "the layer: what its weights know", "band"], ["f3", "the rest that the points miss", "band"]]);
  many.input.oninput = () => { many.put(); p.redraw(); }; choose(box, [["points", "Inducing points"], ["waves", "Random waves"]], kind, (k0) => { kind = k0; p.redraw(); })();
}

// ---- draws from the prior, layer by layer (live)
function depth(box, alt) {
  let linear = false, seed = 5; const n = 161, xs = range(0, n - 1, 1).map((i) => -2 + (4 * i) / (n - 1)), tools = make("div", box, "tools"), deep = slider(tools, "Layers", 1, 10, 1, 1, (v) => `${v}`), bumpy = (d) => Math.exp(-0.5 * d * d);
  let cache = null; const draws = () => { if (cache) return cache; let h = xs.slice(); const g = normals(seed * 7919), out = []; for (let l = 0; l < 10; l++) { const L = cholesky(h.map((a, i) => h.map((b, j) => (j > i ? 0 : bumpy(a - b)) + (i === j ? 1e-6 : 0)))), z = xs.map(g), s = linear ? DATA.inner : 1; h = h.map((v, i) => (linear ? v : 0) + s * inner(L[i].slice(0, i + 1), z)); out.push(h); } return (cache = out); };
  const p = plot(make("div", box), alt, (W) => { const h = draws()[deep.value - 1], lo = Math.min(...h), hi = Math.max(...h), m = (lo + hi) / 2, r = Math.max(hi - lo, 0.2) * 0.55, H = 260, F = frame(W, H, [-2, 2], [m - r, m + r], { left: 40, yticks: [], xticks: [-2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]), x: "place x", y: "what the last layer gives" }); return [H, F.s + gridlines(F, W, [lo, m, hi].map((v) => [v, num(v, 1)])) + line(path(xs.map(F.X), h.map(F.Y)), "f4", 2.4)]; });
  const out = quiet(box), told = () => { const h = draws()[deep.value - 1], flat = h.slice(1).filter((v, i) => Math.abs(v - h[i]) / (4 / (n - 1)) < 0.1).length / (n - 1); say(out, "Where the function hardly moves (a slope below 0.1): ", [`${num(100 * flat, 0)} %`], " of the places."); };
  const go = () => { p.redraw(); told(); }; deep.input.oninput = () => { deep.put(); go(); };
  const pick = choose(box, [[false, "Every layer has mean zero"], [true, "Every layer changes its input a little"]], linear, (k) => { linear = k; cache = null; go(); }); button(make("div", box, "tools"), "Another draw", () => { seed++; cache = null; go(); }); pick();
}

// ---- the stack as a network
function net(box, alt) {
  let kind = "points"; const p = plot(make("div", box), alt, (W) => {
    const w = Math.min(W, 760), H = 250, X = [0.05, 0.3, 0.52, 0.76, 0.96].map((v) => v * w), mid = 122, col = (n, gap) => range(0, n - 1, 1).map((i) => mid + (i - (n - 1) / 2) * gap), two = col(2, 60), many = col(7, 25), link = (x0, ys, x1, zs, c, o, t) => ys.map((a) => zs.map((b) => `<path d="M${x0},${a}L${x1},${b}" stroke="var(--${c})" stroke-width="${t}" opacity="${o}"/>`).join("")).join(""), points = kind === "points", c = points ? "f3" : "f2";
    let s = link(X[0], two, X[1], many, "muted", 0.35, 1) + link(X[1], many, X[2], [mid], "f4", 0.9, 1.8) + link(X[2], [mid], X[3], many, "muted", 0.35, 1) + link(X[3], many, X[4], [mid], "f4", 0.9, 1.8);
    s += `<path d="M${X[0]},${two[1] + 10}C${X[0] + 30},${H - 22} ${X[2] - 40},${H - 18} ${X[2]},${mid + 12}" fill="none" stroke="var(--ink)" stroke-width="1.4" stroke-dasharray="5 4"/>` + text((X[0] + X[2]) / 2, H - 14, "the linear part", "middle");
    for (const [x, ys, r] of [[X[0], two, 9], [X[2], [mid], 11], [X[4], [mid], 9]]) for (const y of ys) s += `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--panel)" stroke="var(--ink)" stroke-width="1.5"/>`;
    for (const x of [X[1], X[3]]) many.forEach((y, i) => { s += points ? `<rect x="${x - 7}" y="${y - 7}" width="14" height="14" rx="3" fill="var(--${c})"/>` : `<circle cx="${x}" cy="${y}" r="8" fill="var(--${c})"/>` + `<path d="M${x - 5},${y}q2.5,-${3 + (i % 3)} 5,0t5,0" fill="none" stroke="var(--paper)" stroke-width="1.4"/>`; });
    if (points) for (const x of [X[2], X[4]]) s += `<path d="M${x},${mid - 52}V${mid - 15}m-4,-7l4,7l4,-7" fill="none" stroke="var(--f3)" stroke-width="2"/>` + text(x, mid - 58, "the rest", x > w * 0.9 ? "end" : "middle");
    s += text(X[0], 12, "place", "start", "ink") + text(X[2], 12, "hidden number", "middle", "ink") + text(X[4] + 8, 12, "ice", "end", "ink"); for (const x of [X[1], X[3]]) s += text(x, 28, points ? "points" : "waves", "middle"); return [H, s];
  });
  key(box, [["f4", "weights: what is learned, each with an error bar"], ["muted", "how much of each unit a place gets"]]); const out = quiet(box);
  choose(box, [["points", "Inducing points"], ["waves", "Random waves"]], kind, (k) => { kind = k; p.redraw(); out.textContent = k === "points" ? "A unit answers when its input is near its own point. What no point covers comes in as noise of a known size." : "A unit is a cosine or a sine of its input, everywhere. Nothing else comes in."; })();
}

// ---- every model on ten maps (measured)
const LOOKS = { smooth: ["one layer, exact GP", "muted"], squashed: ["one layer in an S-curve", "f1"], p: ["one layer, points", "muted"], w: ["one layer, waves", "muted"], pp: ["points, then points", "f4"], pw: ["points, then waves", "f4"], wp: ["waves, then points", "f2"], ww: ["waves, then waves", "f2"] };
function kinds(box, alt) {
  let what = "nats"; const p = plot(make("div", box), alt, (W) => {
    const left = Math.min(168, W * 0.42), step = 30, top = 10, R = DATA.kinds, all = Object.values(R).flatMap((r) => r[what]), lo = what === "nats" ? Math.min(0, ...all) : 0, hi = Math.max(...all) * 1.04, X = (v) => left + ((v - lo) / (hi - lo)) * (W - left - 8), H = top + 8 * step + 34, ticks = what === "nats" ? range(Math.ceil(lo * 2) / 2, hi, 0.5) : range(0, hi, 5); let s = "";
    for (const v of ticks) if (v <= hi) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top}" y2="${top + 8 * step}" stroke="var(--rule)"/>` + text(X(v), top + 8 * step + 16, num(v, what === "nats" ? 1 : 0));
    Object.entries(LOOKS).forEach(([k, [w, c]], i) => { const y = top + (i + 0.5) * step, v = R[k][what], m = v.reduce((a, b) => a + b, 0) / v.length; s += text(left - 10, y + 4, w, "end", "ink") + v.map((a) => `<circle cx="${X(a).toFixed(1)}" cy="${y}" r="3" fill="var(--${c})" opacity="0.35"/>`).join("") + `<path d="M${X(m)},${y - 9}V${y + 9}" stroke="var(--${c})" stroke-width="4"/>`; });
    return [H, s + text((left + W) / 2, H - 2, what === "nats" ? "log score of a hidden cell, nats (more is better)" : "average error of a hidden cell, % of ice (less is better)")];
  });
  key(box, [["muted", "one map", "dot"], ["muted", "the average of ten maps"]]); choose(box, [["nats", "Log score"], ["error", "Average error"]], what, (k) => { what = k; p.redraw(); })();
}

// ---- more readings (measured)
function counts(box, alt) {
  const C = DATA.counts, lx = Math.log2, kind = { smooth: ["one smooth layer", "muted"], pp: ["two layers", "f4"], squashed: ["one layer in an S-curve", "f1"] };
  const row = make("div", box, "row"), panels = [["error", "Average error, % of ice", [0, 12.6], [0, 5, 10], 0], ["nats", "Log score, nats", [-0.2, 1.7], [0, 0.5, 1, 1.5], 1]].map(([m, words, y, yticks, digits]) => { const d = make("div", row); return plot(d, alt, (W) => { const F = frame(W, 270, [lx(C.many[0]) - 0.2, lx(C.many.at(-1)) + 0.2], y, { left: 30, digits, yticks, xticks: C.many.map((v) => [lx(v), num(v, 0)]), x: "readings", y: words }); return [270, F.s + Object.entries(kind).map(([k, [, c]]) => line(path(C.many.map((v) => F.X(lx(v))), C[k][m].map(F.Y)), c, 2.4) + C.many.map((v, i) => dot(F.X(lx(v)), F.Y(C[k][m][i]), c, 4)).join("")).join("")]; }); });
  key(box, Object.values(kind).map(([w, c]) => [c, w])); return panels;
}

const FIGURES = { map, two, layer, depth, net, kinds, counts };
