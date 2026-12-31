// ---- tutorial 8.2: a line, a line in the logarithm, or the exact law
const HERE = DATA.present, A = DATA.air_mass, WAYS = [["taylor", "f1", "a line from today's air"], ["log", "f2", "a line in the logarithm"], ["maclaurin", "muted", "a line from empty air (dashed)"]];
const ofBand = (x) => between(DATA.slant, DATA.curve, A * x);

// ---- the exact law and two straight lines, for one colour or for the band
function lines(box, alt) {
  const tools = make("div", box, "tools"), t = range(0, 3, 0.02), kc = DATA.colour_k, one = (v) => Math.exp(-A * kc * v * HERE), band = (v) => ofBand(v * HERE); let i = 75, f, of = 0;
  const laws = [{ exact: one, first: A * kc * HERE, at: A * kc * HERE * one(1) }, { exact: band, first: A * DATA.k_empty * HERE, at: A * DATA.k * HERE * band(1) }];
  const p = plot(box, alt, (W) => { const H = 290, L = laws[of], low = of ? 0.3 : -0.25; f = frame(W, H, [0, 3], [low, 1.02], { yticks: of ? [0.4, 0.6, 0.8, 1] : [0, 0.25, 0.5, 0.75, 1], digits: of ? 1 : 2, left: 40, xticks: [[0, "0"], [1, "today"], [2, "twice"], [2.92, "3 times"]], x: "methane above the ground", y: "light that is left" }); const px = t.map(f.X), v = t[i]; return [H, f.s + boxed("ln", f, W, H, line(path(px, t.map((x) => f.Y(1 - L.first * x))), "muted", 1.8, 'stroke-dasharray="5 4"') + line(path(px, t.map((x) => f.Y(L.exact(1) - L.at * (x - 1)))), "f1", 2) + line(path(px, t.map((x) => f.Y(L.exact(x)))), "f4", 2.8)) + dot(f.X(1), f.Y(L.exact(1)), "ink", 4) + upright(f, H, f.X(v), "ink") + dot(f.X(v), f.Y(L.exact(v)), "f4", 5)]; });
  key(box, [["f4", "the exact law"], ["f1", "the line from today's air"], ["muted", "the line from empty air (dashed)"]]); const out = quiet(box);
  const go = () => { p.redraw(); const L = laws[of], v = t[i], d = 1; say(out, `With ${num(v, 2)} times today's methane `, [pc(L.exact(v), d)], " of the light is left. The line from today says ", [pc(L.exact(1) - L.at * (v - 1), d)], ", and the line from empty air ", [pc(1 - L.first * v, of ? 1 : 0)], "."); };
  pick(tools, ["one colour, on a strong line", "the band"], 0, (n) => { of = n; go(); });
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x) / 0.02), 0, t.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 2 * d, 0, t.length - 1); go(); }); go();
}

// ---- how much too low each line reads, against the plume
function errors(box, alt) {
  const tools = make("div", box, "tools"), X = DATA.axis, names = ["band", "line", "between"]; let i = nearest(X, 10000), f, of = 0;
  const p = plot(box, alt, (W) => { const H = 290, C = DATA.curves[names[of]]; f = frame(W, H, [lg(X[0]), lg(X.at(-1))], [0, 1], { yticks: [0, 0.25, 0.5, 0.75, 1].map((v) => v), digits: 2, left: 40, xticks: tens(2, 5), x: "plume, ppm·m", y: "share of the plume that is missed" }); const px = X.map((v) => f.X(lg(v))); return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.tolerance)}" y2="${f.Y(DATA.tolerance)}" stroke="var(--ink)" stroke-dasharray="2 3"/>` + text(f.L + 4, f.Y(DATA.tolerance) - 5, pc(DATA.tolerance, 0), "start") + boxed("er", f, W, H, WAYS.map(([w, c]) => line(path(px, C[w].map((v) => f.Y(-v))), c, w === "maclaurin" ? 1.8 : 2.4, w === "maclaurin" ? 'stroke-dasharray="5 4"' : "")).join("")) + upright(f, H, px[i], "ink") + WAYS.map(([w, c]) => dot(px[i], f.Y(-C[w][i]), c, 4)).join("")]; });
  key(box, WAYS.map(([, c, w]) => [c, w])); const out = quiet(box);
  const go = () => { p.redraw(); const C = DATA.curves[names[of]], d = (v) => pc(-v, -v < 0.01 ? 2 : 0); say(out, `Of a plume of ${about(X[i])} ppm·m the line misses `, [d(C.taylor[i])], ", the logarithm ", [d(C.log[i])], " and the line from empty air ", [d(C.maclaurin[i])], "."); };
  pick(tools, ["wide band", "narrow, on a line", "narrow, between lines"], 0, (n) => { of = n; go(); });
  hover(p.svg, (x) => { i = nearest(X, 10 ** f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go();
}

// ---- a plume seen from above, read by the line
function picture(box, alt) {
  const tools = make("div", box, "tools"), E = DATA.every, [nx, ny] = DATA.size, times = DATA.times, F = unpack(DATA.cells, Uint16Array), S = slider(tools, "The source leaks", 0, E.length - 1, 1, 10, (n) => `${about(E[n].rate)} kg an hour`); let show = 0, at = -1, held = [], top = 0;
  const kA = A * DATA.k, wide = nx * times, tall = ny * times;
  // the plume is the same on both sides of the wind, so half of its cells are here. A pixel sees the mean light of its cells
  const cell = (a, x) => (F[Math.min(a, tall - 1 - a) * wide + x] / 65535) * DATA.top;
  const see = () => { const rate = E[S.value].rate, n = times * times; top = 0; held = Array.from({ length: nx * ny }, (_, i) => { let g = 0, light = 0; for (let k = 0; k < n; k++) { const v = rate * cell(Math.floor(i / nx) * times + Math.floor(k / times), (i % nx) * times + (k % times)); g += v / n; light += between(DATA.extra, DATA.ratio, A * v) / n; } top = Math.max(top, g); return [g, (1 - light) / kA]; }); };
  const gas = (i) => held[i][0], read = (i) => held[i][1], lost = (i) => (gas(i) <= 0 ? 0 : 1 - read(i) / gas(i));
  const shade = (i) => { const g = gas(i); if (g < 0.002 * top) return ["f4", 0]; return show === 2 ? ["f1", lost(i)] : ["f4", Math.sqrt((show ? read(i) : g) / top)]; };
  const words = [() => "Darker is more gas, from none to the richest pixel.", () => "The same scale, with the gas that the line reads.", () => "The share of the gas that the line misses, from none to all of it."];
  see();
  const go = pixelMap(box, alt, nx, ny, shade, (i) => { at = i; tell(); }), hint = quiet(box), out = quiet(box);
  const tell = () => { const e = E[S.value]; if (at >= 0 && gas(at) / DATA.ppm_m > 1) say(out, "This pixel holds ", [`${about(gas(at) / DATA.ppm_m)} ppm·m`], " and the line reads ", [about(read(at) / DATA.ppm_m)], "."); else say(out, `The richest pixel holds ${about(e.top)} ppm·m and loses ${pc(e.darkest)} of its light. Over the whole plume the line misses `, [pc(-e.mass.taylor)], " of the gas, and in that pixel ", [pc(-e.at_top.taylor)], "."); };
  const draw = () => { S.put(); see(); go(); say(hint, words[show]()); tell(); };
  pick(tools, ["the gas", "read by the line", "share missed"], 0, (n) => { show = n; draw(); }); S.input.oninput = () => { at = -1; draw(); }; draw();
}

const FIGURES = { lines, errors, picture };
