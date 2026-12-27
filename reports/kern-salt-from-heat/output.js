// ---- two outputs, one kernel. Output 0 is temperature, output 1 is salinity. Time in years since 2000
const DEPTH = [["10", "10 m"], ["600", "600 m"], ["800", "800 m"]], EVERY = 6, YEARS = [1998, 2000, 2002, 2004, 2006, 2008].map((y) => [y - 2000, `${y}`]), sharp = (d, ell) => Math.exp(-Math.abs(d) / ell), meanOf = (v) => v.reduce((a, b) => a + b, 0) / v.length, sizeOf = (v) => { const m = meanOf(v); return Math.sqrt(meanOf(v.map((x) => (x - m) ** 2))); }, rootMean = (v) => Math.sqrt(meanOf(v.map((x) => x * x))), ring = (x, y, colour = "ink") => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3" fill="var(--paper)" stroke="var(--${colour})" stroke-width="1.2"/>`;
const WORD = { alone: "Each alone", one: "One shared pattern", full: "Shared, and one of its own", cruise: "Shared pattern and shared cruise", fine: "Coarse and fine", line: "A line, no kernel" }, SETS = (z, name) => DATA.depths[z].models[name];
const seenAt = (n, off) => range(0, n - 1, 1).filter((i) => i % EVERY === off), straight = (x, y) => { const a = meanOf(x), b = meanOf(y), s = x.reduce((t, v, i) => t + (v - a) * (y[i] - b), 0) / x.reduce((t, v) => t + (v - a) ** 2, 0); return (v) => b + s * (v - a); };
const ends = (v, step) => [Math.floor(Math.min(...v) / step) * step, Math.ceil(Math.max(...v) / step) * step];

// ---- the two series, and one against the other
function together(box, alt) {
  const tools = make("div", box, "tools"), [a, b] = halves(box, ["In units of their own spread", "One against the other"]); let z = "600";
  const D = () => DATA.depths[z], unit = (v) => { const m = meanOf(v), s = sizeOf(v); return v.map((x) => (x - m) / s); };
  const one = plot(a, alt, (W) => { const { x, T, S } = D(), f = frame(W, 260, [-2.1, 8], [-4, 4], { yticks: [-3, 0, 3], xticks: W < 420 ? YEARS.filter((_, i) => i % 2 === 0) : YEARS, x: " ", y: "standard deviations" }), c = (v, k) => line(path(x.map(f.X), v.map((u) => f.Y(clamp(u, -4, 4)))), k, 1.6) + x.map((t, i) => dot(f.X(t), f.Y(clamp(v[i], -4, 4)), k, 1.8)).join(""); return [260, f.s + c(unit(T), "f1") + c(unit(S), "f4")]; });
  const two = plot(b, "Salinity against temperature, one dot a cruise", (W) => { const { T, S } = D(), deep = z !== "10", tx = ends(T, deep ? 0.1 : 5), sy = ends(S, deep ? 0.02 : 0.2), f = frame(W, 260, tx, sy, { left: 48, yticks: range(sy[0], sy[1], deep ? 0.04 : 0.4), digits: deep ? 2 : 1, xticks: range(tx[0], tx[1], deep ? 0.2 : 5).map((v) => [v, num(v, deep ? 1 : 0)]), x: "temperature, °C", y: "salinity" }), g = straight(T, S); return [260, f.s + line(path(tx.map(f.X), tx.map((v) => f.Y(clamp(g(v), sy[0], sy[1])))), "muted", 1.4, 'stroke-dasharray="4 3"') + T.map((t, i) => dot(f.X(t), f.Y(S[i]), "ink", 2.6)).join("")]; });
  key(box, [["f1", "temperature"], ["f4", "salinity"]]); const out = quiet(box), go = () => { one.redraw(); two.redraw(); say(out, "Correlation ", [num(D().correlation, 2)], ` over ${D().x.length} cruises.`); };
  choose(tools, DEPTH, z, (d) => { z = d; go(); })(); go();
}

// ---- the matrix for two outputs, block by block
function blocks(box, alt) {
  const tools = make("div", box, "tools"), R = slider(tools, "b, between the outputs", -1, 1, 0.05, 0.9, (v) => num(v, 2)), L = slider(tools, "Length in time", 0.1, 3, 0.1, 1, (v) => `${num(v, 1)} years`), [a, b] = halves(box, ["The matrix for both outputs", "Two curves drawn from it"]), t = range(0, 10, 0.1), n = 24, few = range(0, n - 1, 1).map((i) => (10 * i) / (n - 1)); let seed = 3;
  const sheet = make("canvas", a); sheet.width = sheet.height = 2 * n; sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", alt); sheet.style.cssText = "display:block;width:100%;max-width:250px;image-rendering:pixelated"; make("div", a, "say", "First all times of the temperature, then all times of the salinity."); scale(a, "−1", "1", (u) => (u < 0.5 ? mix(rgb("panel"), rgb("f1"), 1 - 2 * u) : mix(rgb("panel"), rgb("f4"), 2 * u - 1)));
  const matrix = () => { const g = sheet.getContext("2d"), im = g.createImageData(2 * n, 2 * n); for (let i = 0; i < 2 * n; i++) for (let j = 0; j < 2 * n; j++) { const c = (i < n === j < n ? 1 : R.value) * sharp(few[i % n] - few[j % n], L.value); im.data.set([...mix(rgb("panel"), rgb(c < 0 ? "f1" : "f4"), Math.abs(c)), 255], 4 * (2 * n * i + j)); } g.putImageData(im, 0, 0); };
  // two walks in time that forget at the same speed, mixed by the root of B
  const curves = plot(b, "A curve for the temperature and one for the salinity", (W) => { const e = normals(seed * 37), keep = sharp(0.1, L.value), walk = () => { let v = e(); return t.map((_, i) => (v = i ? keep * v + Math.sqrt(1 - keep * keep) * e() : v)); }, p = walk(), q = walk(), own = Math.sqrt(Math.max(0, 1 - R.value ** 2)), s = p.map((v, i) => R.value * v + own * q[i]), f = frame(W, 270, [0, 10], [-3.4, 3.4], { yticks: [-2, 0, 2], xticks: range(0, 10, 2).map((v) => [v, `${v}`]), x: "years", y: "standard deviations" }); return [270, f.s + [[p, "f1"], [s, "f4"]].map(([v, c]) => line(path(t.map(f.X), v.map((u) => f.Y(clamp(u, -3.4, 3.4)))), c, 1.9)).join("")]; });
  key(b, [["f1", "temperature"], ["f4", "salinity"]]); const go = () => { matrix(); curves.redraw(); }; for (const s of [R, L]) s.input.oninput = () => { s.put(); go(); }; button(tools, "Draw again", () => { seed++; go(); }); onTheme(matrix); go();
}

// ---- guess the salinity
function solver(z, name, off) {
  const { x, T, S } = DATA.depths[z], n = x.length, seen = seenAt(n, off), known = seen.map((i) => S[i]), m = meanOf(known), s = sizeOf(known), mT = meanOf(T), sT = sizeOf(T), { B0, ell0, B1, ell1, C } = SETS(z, name).offsets[off].parts;
  const at_ = [...x.map((v) => [v, 0]), ...seen.map((i) => [x[i], 1])], y = [...T.map((v) => (v - mT) / sT), ...known.map((v) => (v - m) / s)], k = ([a, o], [b, q]) => B0[o][q] * sharp(a - b, ell0) + B1[o][q] * sharp(a - b, ell1) + (a === b ? C[o][q] : 0), Lo = cholesky(plusRidge(table(at_, at_, k), 1e-8)), alpha = solveWith(Lo, y);
  return (t) => { const p = [t, 1], r = at_.map((q) => k(p, q)), w = forward(Lo, r); return [m + s * dotted(r, alpha), s * Math.sqrt(Math.max(0, k(p, p) - dotted(w, w)))]; };
}
function share(box, alt) {
  const tools = make("div", box, "tools"), O = slider(tools, "First cruise with salinity", 1, EVERY, 1, 4, (v) => `number ${v}`); let z = "600", name = "one", fit;
  const depths = make("div", box, "tools"), ways = make("div", box, "tools");
  const p = plot(box, alt, (W) => { const { x, S } = DATA.depths[z], deep = z !== "10", e = ends(S, deep ? 0.02 : 0.2), f = frame(W, 300, [-2.1, 8], e, { left: 48, yticks: range(e[0], e[1], deep ? 0.04 : 0.4), digits: deep ? 2 : 1, xticks: YEARS, x: " ", y: "salinity" }), g = fit(), off = O.value - 1; return [300, f.s + inside(f, W, 300, fill(area(x.map(f.X), g.map(([v, s]) => f.Y(v - 1.645 * s)), g.map(([v, s]) => f.Y(v + 1.645 * s))), "f4", name === "line" ? 0 : 0.2) + line(path(x.map(f.X), g.map(([v]) => f.Y(v))), "f4", 2)) + x.map((t, i) => (i % EVERY === off ? dot(f.X(t), f.Y(S[i]), "ink", 4.2) : ring(f.X(t), f.Y(S[i]), "muted"))).join("")]; });
  key(box, [["ink", "salinity that we see", "dot"], ["muted", "hidden salinity", "dot"], ["f4", "the guess, and its 90 % band", "band"]]); const out = quiet(box);
  const go = () => { const { x, T, S } = DATA.depths[z], off = O.value - 1, seen = seenAt(x.length, off), g = name === "line" ? ((l) => x.map((_, i) => [l(T[i]), 0]))(straight(seen.map((i) => T[i]), seen.map((i) => S[i]))) : x.map(solver(z, name, off)); fit = () => g; p.redraw(); const e = rootMean(x.flatMap((_, i) => (i % EVERY === off ? [] : [g[i][0] - S[i]]))); say(out, `${WORD[name]}: error at the hidden cruises `, [num(e, 4)], ", over all six choices ", [num(name === "line" ? DATA.depths[z].line : SETS(z, name).error, 4)], "."); };
  O.input.oninput = () => { O.put(); go(); }; fit = () => []; choose(depths, DEPTH, z, (d) => { z = d; go(); })(); choose(ways, Object.entries(WORD), name, (w) => { name = w; go(); })();
}

// ---- coarse and fine: the temperature times a number, and what is left
function parts(box, alt) {
  const tools = make("div", box, "tools"), R = slider(tools, "ρ", 0, 0.4, 0.01, 0.22, (v) => `${num(v, 2)} per °C`), O = 3, { x, T, S } = DATA.depths["600"], seen = seenAt(x.length, O), mT = meanOf(seen.map((i) => T[i]));
  const rest = () => S.map((s, i) => s - R.value * (T[i] - mT)), one = make("div", box), two = make("div", box); make("b", one, "", "Salinity, and ρ times the temperature"); make("b", two, "", "What is left: salinity minus ρ times the temperature");
  const high = plot(one, alt, (W) => { const v = rest(), m = meanOf(seen.map((i) => v[i])), f = frame(W, 200, [-2.1, 8], [38.46, 38.62], { left: 48, yticks: [38.48, 38.52, 38.56, 38.6], digits: 2, xticks: YEARS, x: " ", y: "salinity" }); return [200, f.s + inside(f, W, 200, line(path(x.map(f.X), T.map((t) => f.Y(m + R.value * (t - mT)))), "f1", 1.8)) + x.map((t, i) => (i % EVERY === O ? dot(f.X(t), f.Y(S[i]), "ink", 4.2) : ring(f.X(t), f.Y(S[i]), "muted"))).join("")]; });
  const low = plot(two, "What is left, on the same scale", (W) => { const v = rest(), m = meanOf(seen.map((i) => v[i])), f = frame(W, 200, [-2.1, 8], [-0.08, 0.08], { left: 48, yticks: [-0.04, 0, 0.04], digits: 2, xticks: YEARS, x: " ", y: "salinity" }); return [200, f.s + x.map((t, i) => (i % EVERY === O ? dot(f.X(t), f.Y(clamp(v[i] - m, -0.08, 0.08)), "ink", 4.2) : ring(f.X(t), f.Y(clamp(v[i] - m, -0.08, 0.08)), "muted"))).join("")]; });
  key(box, [["f1", "ρ times the temperature"], ["ink", "salinity that we see", "dot"], ["muted", "hidden salinity", "dot"]]); const out = quiet(box), go = () => { high.redraw(); low.redraw(); say(out, "The spread of what is left is ", [num(sizeOf(rest()), 4)], ", and of the salinity itself ", [num(sizeOf(S), 4)], "."); }; R.input.oninput = () => { R.put(); go(); }; go();
}

const FIGURES = { together, blocks, share, parts };
