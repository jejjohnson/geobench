// ---- tutorial 13.6: many stations, and fields made of a few shapes
const MAPS6 = Object.fromEntries(Object.entries(DATA.maps).map(([k, v]) => [k, { middle: unpack(v.middle, Int16Array), sure: unpack(v.sure, Int16Array) }])), NC6 = unpack(DATA.map.row, Uint8Array).length, WAY6 = { waves: ["Waves", "f1"], bumps: ["Bumps", "f4"] }, plain6 = (n) => count(Math.round(n));

// ---- a record as a bell curve
function bell(box, alt) {
  let i = 0, k = "2"; const WHAT = { 0: ["Location", "log μ"], 1: ["Spread", "log(σ/μ)"], 2: ["Shape", "ξ"] }, one = choose(box, DATA.bells.map((b, j) => [j, `${b.years} years`]), i, (v) => { i = +v; go(); }), two = choose(box, Object.entries(WHAT).map(([j, w]) => [j, w[0]]), k, (v) => { k = +v; go(); });
  const p = plot(box, alt, (W) => { const H = 230, b = DATA.bells[i].numbers[k], n = b.density.length, all = DATA.bells.map((q) => q.numbers[k]), lo = Math.min(...all.map((q) => q.middle - 3.2 * q.spread)), hi = Math.max(...all.map((q) => q.middle + 3.2 * q.spread)), top = 0.46 / Math.min(...all.map((q) => q.spread)), high = Math.min(top, 0.52 / b.spread), f = frame(W, H, [lo, hi], [0, high], { yticks: [], xticks: range(0, 4, 1).map((j) => lo + ((j + 0.5) * (hi - lo)) / 5).map((v) => [v, num(v, 1)]), x: WHAT[k][1], y: "how likely" }); const at = (u) => b.middle + b.spread * u, us = range(0, n - 1, 1).map((j) => -4 + (8 * (j + 0.5)) / n);
    const w = f.X(at(8 / n)) - f.X(at(0)), bars = us.map((u, j) => `<rect x="${(f.X(at(u)) - w / 2).toFixed(1)}" y="${f.Y(b.density[j] / b.spread).toFixed(1)}" width="${(w + 0.3).toFixed(1)}" height="${(f.Y(0) - f.Y(b.density[j] / b.spread)).toFixed(1)}" fill="var(--f4)" opacity="0.35"/>`).join(""), xs = range(-4, 4, 0.1);
    return [H, f.s + inBox("bl", f, W, H, bars + line(path(xs.map((u) => f.X(at(u))), xs.map((u) => f.Y(Math.exp(-u * u / 2) / Math.sqrt(2 * Math.PI) / b.spread))), "f1", 2.4))]; });
  const out = quiet(box); key(box, [["f4", "what the record says", "band"], ["f1", "its bell curve"]]); const go = () => { p.redraw(); const b = DATA.bells[i], q = b.numbers[k]; say(out, `${b.name}, ${b.years} years: ${WHAT[k][1]} is `, [num(q.middle, 2)], `, give or take ${num(q.spread, 2)}.`); }; one(); two();
}

// ---- the kernel that a few shapes make
function kernel(box, alt) {
  let kind = "waves"; const L = 200, T0 = 0; let seed = 1; const tools = make("div", box, "tools"), show = choose(tools, Object.entries(WAY6).map(([k, w]) => [k, w[0]]), kind, (v) => { kind = v; go(); }), l = slider(tools, "Shapes", 0, 5, 1, 1, (v) => String([4, 10, 20, 50, 100, 200][v])); const many = () => [4, 10, 20, 50, 100, 200][+l.value];
  const random = () => { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; };
  // in one dimension the spectrum of a Matérn-3/2 kernel is a Student t with three degrees of freedom
  const drawn = (m) => { const u = random(), g = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u()); return range(1, m / 2, 1).map(() => g() / Math.sqrt((g() ** 2 + g() ** 2 + g() ** 2) / 3)); };
  const xs = range(-1000, 1000, 10), cov = () => { const m = many(); if (kind === "waves") { const w = drawn(m); return xs.map((x) => w.reduce((a, o) => a + Math.cos((o * (x - T0)) / L), 0) / w.length); } const z = range(0, m - 1, 1).map((i) => -1000 + (2000 * (i + 0.5)) / m), R = root(z.map((a, i) => z.map((b, j) => smooth(Math.abs(a - b), L) + (i === j ? 1e-6 : 0)))), v = solveWith(R, z.map((a) => smooth(Math.abs(a - T0), L))); return xs.map((x) => z.reduce((a, q, i) => a + smooth(Math.abs(x - q), L) * v[i], 0)); };
  const p = plot(box, alt, (W) => { const H = 250, f = frame(W, H, [-1000, 1000], [-0.6, 1.15], { yticks: [-0.5, 0, 0.5, 1], digits: 1, xticks: [-800, -400, 0, 400, 800].map((v) => [v, num(v, 0)]), x: "km from here", y: "correlation with here" }), X = xs.map(f.X); return [H, f.s + inBox("kn", f, W, H, line(path(X, xs.map((x) => f.Y(smooth(Math.abs(x), L)))), "ink", 1.6, 'stroke-dasharray="5 4"') + line(path(X, cov().map(f.Y)), WAY6[kind][1], 2.4))]; });
  const out = quiet(box), again = button(tools, "Other waves", () => { seed += 17; go(); }); key(box, [["ink", "the kernel (dashed)"], ["f1", "from waves"], ["f4", "from bumps"]]); const go = () => { l.put(); again.style.visibility = kind === "waves" ? "visible" : "hidden"; p.redraw(); const c = cov(), off = Math.max(...c.map((v, i) => Math.abs(v - smooth(Math.abs(xs[i]), L)))); say(out, `${many()} shapes along a line of 2,000 km: at worst off by `, [num(off, 2)], "."); }; l.input.oninput = go; show();
}

// ---- the evidence and the map, with more and more shapes
function ladder(box, alt) {
  let view = "fits"; const KIND = { fits: "The evidence", off: "The map", sure: "Its ranges" }, U = [...new Set(DATA.ladder.waves.map((r) => r[0]))], show = choose(box, Object.entries(KIND), view, (v) => { view = v; go(); }), at = { fits: 1, off: 2, sure: 3 };
  const ROWS6 = (w, m) => DATA.ladder[w].filter((r) => r[0] === m).map((r) => r[at[view]]), mid = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
  const p = plot(box, alt, (W) => { const H = 280, logs = view !== "sure", Y = (v) => (logs ? Math.log10(clamp(Math.abs(v), 0.001, 1e4)) : v), RANGE = { fits: [0, 4], off: [-2, 1], sure: [0, 3] }[view], f = frame(W, H, [Math.log(8), Math.log(1000)], RANGE, { yticks: [], xticks: [10, 20, 50, 100, 200, 400, 800].map((v) => [Math.log(v), String(v)]), x: "shapes for each field", y: { fits: "evidence off by, nats", off: "map off by, in units of its own spread", sure: "spread of the map over the exact one" }[view] });
    let s = f.s; (logs ? range(RANGE[0], RANGE[1], 1) : [0, 0.5, 1, 1.5, 2, 2.5, 3]).forEach((v) => { s += `<line x1="${f.X(Math.log(8))}" x2="${f.X(Math.log(1000))}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--line)" stroke-width="1"/>` + text(f.X(Math.log(8)) - 5, f.Y(v) + 4, logs ? (v < 0 ? num(10 ** v, -v) : num(10 ** v, 0)) : num(v, 1), "end"); });
    for (const [w, [, c]] of Object.entries(WAY6)) { const m = U.filter((q) => ROWS6(w, q).length); m.forEach((q) => ROWS6(w, q).forEach((v) => { s += dot(f.X(Math.log(q)), f.Y(clamp(Y(v), ...RANGE)), c, 2.2); })); s += line(path(m.map((q) => f.X(Math.log(q))), m.map((q) => f.Y(clamp(Y(mid(ROWS6(w, q))), ...RANGE)))), c, 2.4); } return [H, s]; });
  const out = quiet(box); key(box, [["f1", "waves"], ["f4", "bumps"]]); const go = () => { p.redraw(); const v = (w, m) => Math.abs(mid(ROWS6(w, m))), d = (x) => (x < 0.095 ? 2 : x < 9.5 ? 1 : 0), t = (x) => num(x, view === "sure" ? 2 : d(x)); say(out, `With 100 shapes: ${t(v("waves", 100))} for waves and `, [t(v("bumps", 100))], " for bumps."); }; show();
}

// ---- the map from a few shapes
function shapes(box, alt) {
  let way = "all", view = "middle"; const VIEWS = Object.fromEntries([["all", "Exact"], ...DATA.drawn.flatMap((m) => [[`waves${m}`, `${m} waves`], [`bumps${m}`, `${m} bumps`]])]), one = choose(box, Object.entries(VIEWS), way, (v) => { way = v; go(); }), two = choose(box, [["middle", "The map"], ["sure", "How unsure"]], view, (v) => { view = v; go(); });
  const map = chart(box, alt, DATA.map, () => (view === "middle" ? [-1, 1, "25 mm", "90 mm", "location of the wettest day"] : [-1, 1, "0 %", "30 %", "spread of the location"]), (i) => (view === "middle" ? inLogs(25, 90)(Math.exp(MAPS6[way].middle[i] / 1000)) : MAPS6[way].sure[i] / 150 - 1), (f) => (way.startsWith("bumps") ? DATA.chosen[way.slice(5)].map(([a, b]) => bead(...spot(f, DATA.map, a, b), 2.2, 'fill="var(--ink)"')).join("") : ""));
  const out = quiet(box), go = () => { map.redraw(); const s = [...MAPS6[way].sure].sort((a, b) => a - b)[Math.floor(NC6 / 2)] / 10; say(out, `${VIEWS[way]}: at a typical cell the location is known to `, [`${num(s, 1)} %`], " (one standard deviation)."); }; one(); two();
}

// ---- what it costs
function clock(box, alt) {
  let j = 2, f; const C = DATA.costs, LINES = { exact: ["The kernel", "ink"], waves: ["200 waves", "f1"], bumps: ["200 bumps", "f4"] }, xs = C.map((r) => Math.log(r.stations)), secs = (v) => (v < 0.95 ? `${num(1000 * v, 0)} ms` : `${num(v, 1)} s`);
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [xs[0] - 0.2, xs.at(-1) + 0.2], [-2.5, 2], { yticks: [], xticks: C.map((r) => [Math.log(r.stations), r.stations >= 1000 ? `${r.stations / 1000}k` : String(r.stations)]), x: "stations", y: "one look at the dials, seconds" }); let s = f.s; [-2, -1, 0, 1, 2].forEach((v) => { s += `<line x1="${f.X(xs[0] - 0.2)}" x2="${f.X(xs.at(-1) + 0.2)}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--line)" stroke-width="1"/>` + text(f.X(xs[0] - 0.2) - 5, f.Y(v) + 4, num(10 ** v, Math.max(0, -v)), "end"); }); s += upright(f, H, f.X(xs[j]), "muted"); for (const [k, [, c]] of Object.entries(LINES)) { const r = C.filter((q) => q[k]); s += line(path(r.map((q) => f.X(Math.log(q.stations))), r.map((q) => f.Y(Math.log10(q[k])))), c, 2.4) + r.map((q) => dot(f.X(Math.log(q.stations)), f.Y(Math.log10(q[k])), c, 3.4)).join(""); } return [H, s]; });
  const out = quiet(box); key(box, Object.values(LINES).map(([w, c]) => [c, w])); const go = () => { p.redraw(); const r = C[j]; say(out, `${plain6(r.stations)} stations: `, [r.exact ? `${secs(r.exact)} with the kernel` : "too much for the kernel here"], `, ${secs(r.waves)} with waves, ${secs(r.bumps)} with bumps.`); };
  const move = (i) => { j = clamp(i, 0, xs.length - 1); go(); }; hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(j + d)); go();
}

const FIGURES = { bell, kernel, ladder, shapes, clock };
