// ---- tutorial 12.4: noise, threshold and the smallest plume
const D = DATA, tail = (z) => { const t = 1 / (1 + 0.2316419 * z); return 0.3989423 * Math.exp((-z * z) / 2) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); }, some = (v) => (v >= 10 ? about(v) : v >= 1 ? num(v, 1) : v >= 0.01 ? num(v, 2) : "fewer than 0.01");

// ---- the readings of clean ground
function spread(box, alt) {
  const tools = make("div", box, "tools"), z = slider(tools, "Line", 1, 6, 0.25, 3, (v) => `${num(v, 2).replace(/\.?0+$/, "")} noises`), names = ["one mean", "a mean for each column"]; let w = names[1], f;
  const p = plot(box, alt, (W) => { const H = 270, bins = D.spread[w].bins, all = bins.reduce((a, b) => a + b, 0), px = [], bell = []; f = frame(W, H, [-8, 8], [-0.3, 4.6], { yticks: [], left: 52, xticks: [-6, -3, 0, 3, 6].map((v) => [v, num(v, 0)]), x: "reading of a clean pixel, in noises", y: "pixels in each step of a quarter" }); for (const x of range(-8, 8, 0.1)) { px.push(f.X(x)); bell.push(f.Y(Math.max(lg(all * 0.25 * 0.3989423 * Math.exp((-x * x) / 2)), -2))); }
    const wide = f.X(0.25) - f.X(0); return [H, f.s + rules(f, W, tens(0, 4)) + boxed("sp", f, W, H, bins.map((n, k) => (n ? `<rect x="${f.X(-8 + 0.25 * k).toFixed(1)}" width="${(wide * 0.85).toFixed(1)}" y="${f.Y(lg(n) + 0.02).toFixed(1)}" height="${(f.Y(-0.3) - f.Y(lg(n) + 0.02)).toFixed(1)}" fill="var(--${-8 + 0.25 * k >= z.value - 1e-9 ? "f1" : "muted"})" opacity="${-8 + 0.25 * k >= z.value - 1e-9 ? 1 : 0.45}"/>` : "")).join("") + line(path(px, bell), "f4", 2)) + upright(f, H, f.X(z.value), "ink")]; });
  key(box, [["muted", "clean ground", "dot"], ["f1", "clean ground above the line", "dot"], ["f4", "the bell curve"]]); const out = quiet(box);
  const go = () => { z.put(); p.redraw(); const S = D.spread[w], above = S.bins.reduce((a, n, k) => a + (-8 + 0.25 * k >= z.value - 1e-9 ? n : 0), S.beyond); say(out, `The noise is ${about(S.noise)} ppm m, so the line is at ${about(z.value * S.noise)}. Of ${count(D.clean)} clean pixels, `, [count(above)], " are above it. The bell curve expects ", [some(D.clean * tail(z.value))], "."); };
  pick(tools, names, 1, (k) => { w = names[k]; go(); }); z.input.oninput = go;
}

// ---- a leak of your own in the real noise
const label = (V, rows, columns, line_, least) => { const seen = new Uint8Array(V.length), groups = []; for (let s = 0; s < V.length; s++) { if (seen[s] || !(V[s] > line_)) continue; const g = [s]; seen[s] = 1; for (let k = 0; k < g.length; k++) { const r = Math.floor(g[k] / columns), c = g[k] % columns; for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) { const y = r + a, x = c + b, j = y * columns + x; if (y >= 0 && x >= 0 && y < rows && x < columns && !seen[j] && V[j] > line_) { seen[j] = 1; g.push(j); } } } if (g.length >= least) groups.push(g); } return groups; };
function leak(box, alt) {
  const Q = D.quiet, E = D.plume, base = signed(Q.values, Q.scale), noise = D.spread["a mean for each column"].noise, tools = make("div", box, "tools"), rate = slider(tools, "Leak", 1.3, 3.5, 0.02, lg(300), (v) => `${about(Number((10 ** v).toPrecision(2)))} kg/h`), wind = slider(tools, "Wind", 1, 10, 0.5, 3, (v) => `${num(v, 1)} m/s`), z = slider(tools, "Line", 1.5, 6, 0.25, 3, (v) => `${num(v, 2).replace(/\.?0+$/, "")} noises`), least = slider(tools, "Touching pixels", 1, 10, 1, 5, (v) => count(v)), top = Math.floor((Q.rows - E.length) / 2), left = 30, V = new Float32Array(base.length); let groups = [], show = false;
  const lit = new Set(), go = scene(box, alt, Q.rows, Q.columns, (i) => (show ? (lit.has(i) ? 3000 : 0) : V[i]), () => (show ? 3000 : 1500), () => [{ row: top + (E.length - 1) / 2, column: left, size: 3 }], () => {}); key(box, [["f1", "gas, full colour at 1,500 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const update = () => { [rate, wind, z, least].forEach((s) => s.put()); const q = Number((10 ** rate.value).toPrecision(2)); V.set(base); E.forEach((row, r) => row.forEach((e, c) => { V[(top + r) * Q.columns + left + c] += between(D.amounts, D.read, (e * q) / wind.value); })); groups = label(V, Q.rows, Q.columns, z.value * noise, least.value); lit.clear(); groups.flat().forEach((i) => lit.add(i)); const strong = Math.max(...E.flat()) * D.own, own = groups.filter((g) => g.some((i) => { const r = Math.floor(i / Q.columns) - top, c = (i % Q.columns) - left; return r >= 0 && c >= 0 && r < E.length && c < E[0].length && E[r][c] > strong; })); go();
    say(out, own.length ? "The leak is " : "The leak isn't ", [own.length ? `found, with ${count(own.flat().length)} pixels` : "found"], `, and there ${groups.length - own.length === 1 ? "is 1 find" : `are ${count(groups.length - own.length)} finds`} where no gas was put. Its richest pixel holds ${about((Math.max(...E.flat()) * q) / wind.value)} ppm m.`); };
  pick(tools, ["the map", "only what passes the rule"], 0, (k) => { show = k === 1; update(); }); [rate, wind, z, least].forEach((s) => (s.input.oninput = update));
}

// ---- the chance to find a leak
function chance(box, alt) {
  const tools = make("div", box, "tools"), L = D.rates.map(lg), of = (u, z, n) => Object.values(D.chance).find((c) => c.wind === u && c.line === z && c.least === n), sets = [[[3, 3, 1], [3, 4, 1], [3, 5, 1], [3, 3, 5]], [[1.5, 3, 5], [3, 3, 5], [6, 3, 5]]], inks = [["muted", "f3", "f2", "f1"], ["f4", "f1", "f2"]]; let n = 0, i = nearest(L, lg(200)), f;
  const words = ([u, z, k]) => (n ? `wind ${num(u, 1)} m/s` : k === 1 ? `one pixel above ${z} noises` : `${k} touching pixels above ${z}`);
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [L[0], L.at(-1)], [0, 1.03], { yticks: [], left: 48, xticks: [30, 100, 300, 1000, 3000].map((v) => [lg(v), count(v)]), x: "leak, kg/h", y: "share of the leaks that are found" }); const px = L.map(f.X); return [H, f.s + rules(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)])) + upright(f, H, px[i], "ink") + sets[n].map((s, k) => { const y = of(...s).share.map(f.Y); return line(path(px, y), inks[n][k], 2.2) + dot(px[i], y[i], inks[n][k], 4.5); }).join("")]; });
  const keys = make("div", box), out = quiet(box), go = () => { p.redraw(); keys.replaceChildren(); key(keys, sets[n].map((s, k) => [inks[n][k], words(s)])); say(out, `A leak of ${about(D.rates[i])} kg/h: `, ...sets[n].flatMap((s, k) => [k ? ", " : "", words(s) + " ", [pc(of(...s).share[i], 0)]]), "."); };
  pick(tools, ["four rules", "three winds"], 0, (k) => { n = k; go(); }); hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, L.length - 1); go(); });
}

// ---- what the finds are like
function finds(box, alt) {
  const all = [...D.published.filter((p) => p.found).map((p) => ({ ...p, real: true })), ...D.wrong], noise = D.spread["a mean for each column"].noise; let i = -1, f;
  const spot = (p) => [f.X(p.mean / noise), f.Y(lg(p.left))];
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [3, 14], [-0.3, 2.6], { yticks: [], left: 48, xticks: [4, 6, 8, 10, 12].map((v) => [v, num(v, 0)]), x: "how strong it reads, in noises", y: "what methane can't explain, noise alone = 1" }); return [H, f.s + rules(f, W, tens(0, 2)) + all.map((q, k) => { const [x, y] = spot(q); return dot(x, y, q.real ? "f1" : "f4", k === i ? 8 : 5.5) + (q.real && k === i ? text(x, y - 11, q.name) : ""); }).join("")]; });
  key(box, [["f1", "a published plume", "dot"], ["f4", "a find where nobody published one", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const q = all[i]; q ? say(out, q.real ? `Plume ${q.name}, ${about(q.rate)} kg/h: ` : "Not published: ", [`${count(q.pixels)} pixels`], `, ${num(q.bright, 2)} times as bright as the ground around, and `, [`${num(q.left, 1)} times`], " as much left over as noise would leave.") : say(out, "Point at a find. The published plumes leave ", [`${num(Math.min(...all.filter((q) => q.real).map((q) => q.left)), 1)} to ${num(Math.max(...all.filter((q) => q.real).map((q) => q.left)), 1)}`], ", the others ", [`${num(Math.min(...D.wrong.map((q) => q.left)), 1)} to ${num(Math.max(...D.wrong.map((q) => q.left)), 0)}`], "."); };
  hover(p.svg, (x, y) => { let best = 40; i = -1; all.forEach((q, k) => { const [a, b] = spot(q), d = Math.hypot(a - x, b - y); if (d < best) { best = d; i = k; } }); go(); }, () => { i = -1; go(); }); arrows(p.svg, (d) => { i = clamp(i + d, 0, all.length - 1); go(); }); go();
}

const FIGURES = { spread, leak, chance, finds };
