// ---- tutorial 7.2: the shape of a line, the sum of many, and a table of the sum
const LN2 = Math.sqrt(2 * Math.LN2), L0 = DATA.line;
// Re w(x + iy) after Humlíček (1982), four rational functions, good to 1 part in 10,000
function faddeeva(x, y) {
  const s = Math.abs(x) + y, mul = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c], over = ([a, b], [c, d]) => { const q = c * c + d * d; return (a * c + b * d) / q; }, poly = (z, c) => c.reduce((r, v) => { const m = mul(r, z); return [m[0] + v, m[1]]; }, [0, 0]);
  const t = [y, -x], u = mul(t, t);
  if (s >= 15) return over([t[0] * 0.5641896, t[1] * 0.5641896], [0.5 + u[0], u[1]]);
  if (s >= 5.5) return over(mul(t, [1.410474 + u[0] * 0.5641896, u[1] * 0.5641896]), (() => { const m = mul(u, [3 + u[0], u[1]]); return [0.75 + m[0], m[1]]; })());
  if (y >= 0.195 * Math.abs(x) - 0.176) return over(poly(t, [0.5642236, 3.778987, 11.96482, 20.20933, 16.4955]), poly(t, [1, 6.699398, 21.69274, 39.27121, 38.82363, 16.4955]));
  const top = mul(t, poly([-u[0], -u[1]], [0.56419, 1.320522, 35.7668, 219.031, 1540.787, 3321.99, 36183.31])), low = poly([-u[0], -u[1]], [1, 1.84144, 61.5704, 364.219, 2186.18, 9022.23, 24322.8, 32066.6]);
  return Math.exp(u[0]) * Math.cos(u[1]) - over(top, low);
}
const voigt = (x, sigma, gamma) => faddeeva(Math.abs(x) / (sigma * Math.SQRT2), gamma / (sigma * Math.SQRT2)) / (sigma * Math.sqrt(2 * Math.PI));

// ---- speed and collisions together
function shape(box, alt) {
  let ten = false, p, out; const tools = make("div", box, "tools"), P = slider(tools, "Pressure", -3, 0, 0.02, -0.72, (v) => `${shorter(10 ** v)} atm, about ${num(Math.max(between(DATA.air.lnp, DATA.air.z, -v * Math.LN10), 0), 0)} km up`), T = slider(tools, "Temperature", 200, 310, 1, 217, (v) => `${v} K`), show = choose(box, [["flat", "Plain scale"], ["log", "Log scale, for the feet"]], "flat", (v) => { ten = v === "log"; go(); });
  const now = () => { const sigma = L0.nu / 299792458 * Math.sqrt((8.314462618 * T.value) / 0.0160313), gamma = L0.gamma * 10 ** P.value * (296 / T.value) ** L0.n; return { sigma, gamma }; };
  const go = () => { P.put(); T.put(); if (!out) return; p.redraw(); const { sigma, gamma } = now(), a = LN2 * sigma, both = 0.5346 * gamma + Math.sqrt(0.2166 * gamma ** 2 + a * a); say(out, "Half widths: speed ", [shorter(a)], ", collisions ", [shorter(gamma)], ", both together ", [`${shorter(both)} cm⁻¹`], `. The peak is ${pc(voigt(0, sigma, gamma) * sigma * Math.sqrt(2 * Math.PI))} of what speed alone would give.`); };
  p = plot(box, alt, (W) => {
    const { sigma, gamma } = now(), half = ten ? 0.3 : 0.08, xs = range(-half, half, half / 300), g = xs.map((x) => Math.exp(-0.5 * (x / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI))), l = xs.map((x) => gamma / Math.PI / (x * x + gamma * gamma)), v = xs.map((x) => voigt(x, sigma, gamma)), top = Math.max(...g) * 1.12, H = 290, f = frame(W, H, [-half, half], ten ? [-4, 2.2] : [0, top], { yticks: [], left: ten ? 44 : 34, xticks: (ten ? [-0.2, -0.1, 0, 0.1, 0.2] : [-0.05, 0, 0.05]).map((q) => [q, num(q, q && !ten ? 2 : 1)]), x: "distance from the middle of the line, cm⁻¹", y: ten ? "shape with area one, cm, log scale" : "shape with area one, cm" }), Y = ten ? (q) => f.Y(Math.log10(q + 1e-12)) : f.Y, px = xs.map(f.X);
    return [H, f.s + (ten ? rules(f, W, [-4, -2, 0, 2].map((e) => [e, e ? `10${raised(e)}` : "1"])) : rules(f, W, range(0, Math.floor(top / 20), 1).map((k) => [20 * k, 20 * k]))) + boxed("sh", f, W, H, line(path(px, g.map(Y)), "f4", 1.8, 'stroke-dasharray="6 4"') + line(path(px, l.map(Y)), "f1", 1.8, 'stroke-dasharray="2 3"') + line(path(px, v.map(Y)), "ink", 2.6))];
  });
  key(box, [["ink", "both: the Voigt shape"], ["f4", "speed alone (dashed)"], ["f1", "collisions alone (dotted)"]]); out = quiet(box); P.input.oninput = T.input.oninput = go; show();
}

// ---- the column without one of the two
const PART = Object.fromEntries(Object.entries(DATA.parts).map(([k, s]) => [k, Float32Array.from(unpack(s, Uint8Array), (v) => v / 250)]));
function without(box, alt) {
  let k = "both", p, out; const show = choose(box, [["both", "Both"], ["collisions", "Collisions alone"], ["speed", "Speed alone"]], k, (v) => { k = v; go(); }), go = () => { if (!out) return; p.redraw(); const q = DATA.kinds[k]; say(out, "Between 4300 and 4320 cm⁻¹ the methane takes ", [pc(q.lost, 1)], " of the light.", ...(k === "both" ? [" That's our truth."] : [" It's as if there were ", [`${num(-q.percent, q.percent > -10 ? 1 : 0)} % less`], " methane. A fit with this shape has to make up for it, and reads ", [`${num(q.read, q.read < 10 ? 1 : 0)} % too much`], "."])); };
  p = plot(box, alt, (W) => { const n = PART.both.length, H = 260, f = frame(W, H, [DATA.shown[0], DATA.shown[1]], [0, 1.03], { yticks: [], left: 40, xticks: range(DATA.shown[0], DATA.shown[1] - 1, 1).map((v, i) => [v + (i ? 0 : 0.12), v]), x: "wavenumber, cm⁻¹", y: "share of the light that is left" }), px = Array.from({ length: n }, (_, i) => f.X(DATA.shown[0] + ((i + 0.5) / n) * (DATA.shown[1] - DATA.shown[0]))), draw = (key, c, w) => line(path(px, Array.from(PART[key], (v) => f.Y(1 - v))), c, w); return [H, f.s + rules(f, W, [[0, "0 %"], [0.5, "50 %"], [1, "100 %"]]) + (k === "both" ? fill(area(px, px.map(() => f.Y(1)), Array.from(PART.both, (v) => f.Y(1 - v))), "f1", 0.2) + draw("both", "f1", 1.6) : draw("both", "muted", 1.2) + draw(k, "f4", 1.6))]; });
  key(box, [["f1", "both"], ["muted", "both, to compare with"], ["f4", "without one of them"]]); out = quiet(box); show();
}

// ---- how fine must the grid be?
const FINE = Float32Array.from(unpack(DATA.fine.depth, Float32Array));
function steps(box, alt) {
  const R = DATA.steps, tools = make("div", box, "tools"), s = slider(tools, "One sample every", 0, R.length - 1, 1, 2, (i) => `${R[i].step} cm⁻¹`), at0 = slider(tools, "Where the grid starts", 0, 1, 0.01, 0.3, (v) => `${pc(v)} of a step in`), F = DATA.fine;
  make("b", box, "title", "A stretch of the spectrum, and what the grid sees of it"); const lost = (i) => 1 - Math.exp(-DATA.path * FINE[i]);
  const picks = () => { const every = Math.round(R[s.value].step / F.step), out = []; for (let i = Math.round(at0.value * every); i < FINE.length; i += every) out.push(i); return out; };
  const p = plot(box, alt, (W) => { const n = FINE.length, H = 200, f = frame(W, H, [F.low, F.low + n * F.step], [0, 1.03], { yticks: [], left: 40, xticks: range(Math.ceil(F.low + 0.2), F.low + n * F.step - 0.45, 0.5).map((v) => [v, num(v, 1)]), x: "wavenumber, cm⁻¹", y: "share of the light that is left" }), X = (i) => f.X(F.low + i * F.step), Y = (i) => f.Y(1 - lost(i)), k = picks(), all = range(0, n - 1, 1); return [H, f.s + rules(f, W, [[0, "0 %"], [0.5, "50 %"], [1, "100 %"]]) + line(path(all.map(X), all.map(Y)), "muted", 1.2) + (k.length > 1 ? line(path(k.map(X), k.map(Y)), "f1", 1.6) : "") + (k.length < 90 ? k.map((i) => dot(X(i), Y(i), "f1", 4)).join("") : "")]; });
  make("b", box, "title", "The error in the methane");
  const q = plot(box, "The error in the methane against the step of the grid, both on log scales. It falls from 19 percent at one per centimetre to 0.02 percent at 0.01", (W) => { const H = 200, f = frame(W, H, [-2.8, 0.1], [-2.6, 1.6], { yticks: [], left: 48, xticks: [[-2, "0.01"], [-1, "0.1"], [0, "1"]], x: "step of the grid, cm⁻¹, log scale", y: "typical error in the methane, log scale" }), xs = R.map((r) => f.X(Math.log10(r.step))), ys = R.map((r) => f.Y(Math.log10(r.error))); return [H, f.s + rules(f, W, [[-2, "0.01 %"], [-1, "0.1 %"], [0, "1 %"], [1, "10 %"]]) + line(path(xs, ys), "f1", 2.4) + xs.map((x, i) => dot(x, ys[i], i === s.value ? "ink" : "f1", i === s.value ? 6 : 3.5)).join("")]; });
  key(box, [["muted", "the real spectrum"], ["f1", "through the samples"]]); const out = quiet(box), go = () => { s.put(); at0.put(); p.redraw(); q.redraw(); const r = R[s.value], d = r.high - r.low > 0.001 ? 1 : 2; say(out, "Over 4300 to 4320 cm⁻¹ this grid finds between ", [`${num(100 * r.low, d)} and ${num(100 * r.high, d)} %`], ` of the light missing, depending on where it starts. The truth is ${num(100 * DATA.lost, d)} %. In methane that's `, [`${shorter(r.error)} %`], "."); };
  s.input.oninput = at0.input.oninput = go; go();
}

// ---- one page of the table: a wavenumber at every pressure and temperature
const G = DATA.page, CUBE = Float32Array.from(unpack(G.sigma, Int16Array), (v) => v / 1000);   // log10 σ: wavenumber, temperature, pressure
function table(box, alt) {
  const NP = G.pressure.length, NT = G.temperature.length, tools = make("div", box, "tools"), n = CUBE.length / NP / NT; let at1 = [0, 2], cell, V = nearest(range(0, n - 1, 1).map((i) => G.low + i * G.step), L0.nu); const v = slider(tools, "Colour", 0, n - 1, 1, V, (i) => `${num(G.low + i * G.step, 2)} cm⁻¹`), get = (i, t, q) => CUBE[(i * NT + t) * NP + q], ends = () => { const all = CUBE.subarray(v.value * NT * NP, (v.value + 1) * NT * NP); return [Math.min(...all), Math.max(...all)]; };
  const s = plot(box, "The cross-section at the chosen pressure and temperature against the wavenumber, on a log scale", (W) => { const H = 170, xs = range(0, n - 1, 1), f = frame(W, H, [0, n - 1], [-22.4, -18.1], { yticks: [], left: 44, xticks: [0, 1, 2, 3, 4].map((k) => [k / G.step + (k ? 0 : 14), num(G.low + k, 0)]), x: "wavenumber, cm⁻¹", y: "cross-section, cm², log scale" }); return [H, f.s + rules(f, W, [-22, -20].map((e) => [e, `10${raised(e)}`])) + boxed("tb", f, W, H, line(path(xs.map(f.X), xs.map((i) => f.Y(get(i, at1[1], at1[0])))), "f4", 1.4)) + upright(f, H, f.X(v.value))]; });
  make("b", box, "title", "The page of this colour, darker where it absorbs more");
  const p = plot(box, alt, (W) => { const L = 44, T = 18, w = (W - L - 4) / NP, h = 24, H = T + NT * h + 34; cell = { L, T, w, h }; const [a, b] = ends(), shade = (l) => mix("f4", 0.06 + (0.94 * (l - a)) / (b - a)); let m = text(0, 11, "temperature, K", "start"); for (let t = 0; t < NT; t++) { m += text(L - 6, T + (NT - 1 - t) * h + 16, num(G.temperature[t], 0), "end"); for (let q = 0; q < NP; q++) m += `<rect x="${(L + q * w).toFixed(1)}" y="${T + (NT - 1 - t) * h}" width="${(w - 1).toFixed(1)}" height="${h - 1}" style="fill:${shade(get(v.value, t, q))}"/>`; } for (const q of [0, 5, 10, 15]) m += text(L + (q + 0.5) * w, H - 20, shorter(G.pressure[q])); return [H, m + text(L + (NP * w) / 2, H - 3, "pressure, atm") + `<rect x="${L + at1[0] * w - 0.5}" y="${T + (NT - 1 - at1[1]) * h - 0.5}" width="${w}" height="${h}" fill="none" stroke="var(--ink)" stroke-width="2"/>`]; });
  const out = quiet(box), go = () => { v.put(); s.redraw(); p.redraw(); const [q, t] = at1; say(out, `At ${shorter(G.pressure[q])} atm and ${num(G.temperature[t], 0)} K this page says `, [`${sci(10 ** get(v.value, t, q))} cm²`], `. From the lowest to the highest pressure it changes by a factor of `, [shorter(10 ** Math.abs(get(v.value, t, NP - 1) - get(v.value, t, 0)))], get(v.value, t, NP - 1) > get(v.value, t, 0) ? ", upwards." : ", downwards."); };
  hover(p.svg, (x, y) => { at1 = [clamp(Math.floor((x - cell.L) / cell.w), 0, NP - 1), NT - 1 - clamp(Math.floor((y - cell.T) / cell.h), 0, NT - 1)]; go(); }, () => {}); hover(s.svg, (x) => { v.value = clamp(Math.round(((x - 44) / (s.svg.clientWidth - 50)) * (n - 1)), 0, n - 1); go(); }, () => {}); v.input.oninput = go; go();
}

// ---- how many knots, or one shelf for all of the air
function knots(box, alt) {
  const plate = (words, v, c) => [`${words}: ${v > 0 ? "+" : "−"}${shorter(Math.abs(v))} %`, [Math.abs(v)], c], all = [...DATA.shelves.map((s) => plate(s.height === "mean" ? "The mean pressure and temperature" : s.height ? `One layer of air, as at ${s.height} km` : "One layer of air, as at the ground", s.percent, "f1")), ...DATA.knots.filter((k) => k.temperatures === 8 || k.pressures === 16).map((k) => plate(`Table of ${k.pressures} pressures and ${k.temperatures} temperatures`, k.percent, "f4"))];
  rows(box, alt, () => all, { scale: Math.log10, low: 0.01, high: 30, ticks: [[0.01, "0.01"], [0.1, "0.1"], [1, "1"], [10, "10"]], words: "like so much more or less methane, % (size, log scale)" });
  key(box, [["f1", "all the methane at one pressure", "dot"], ["f4", "a table for every layer", "dot"]] );
}

// ---- what five gases take over the whole range of the table
const GASES = { CH4: ["Methane", "f3"], H2O: ["Water", "f4"], CO2: ["CO₂", "f1"], N2O: ["N₂O", "f2"], CO: ["CO", "ink"] }, TAKES = Object.fromEntries(Object.entries(DATA.takes).map(([g, s]) => [g, Float32Array.from(unpack(s, Uint8Array), (v) => v / 250)]));
function whole(box, alt) {
  const W0 = DATA.window; let on = new Set(["CH4", "H2O"]), zoom = "all", i = 0, f, p, out; const row = spaced(box), all = Object.entries(GASES).map(([g, [w]]) => { const b = button(row, w, () => { on.has(g) ? on.delete(g) : on.add(g); go(); }); return [g, b]; }), n = TAKES.CH4.length, nm = Float64Array.from(TAKES.CH4, (_, k) => 1e7 / (W0.low + (k + 0.5) * W0.step)), show = choose(box, [["all", "1.54 to 2.5 µm"], ["long", "Near 2.3 µm"], ["short", "Near 1.65 µm"]], zoom, (v) => { zoom = v; i = nearest(nm, v === "short" ? 1666 : 2317); go(); });
  const go = () => { if (!out) return; all.forEach(([g, b]) => b.setAttribute("aria-pressed", on.has(g))); p.redraw(); say(out, [`${num(nm[i], 1)} nm`], on.size ? ": " : ": choose a gas.", ...[...on].flatMap((g, k) => [k ? ", " : "", `${GASES[g][0].toLowerCase().replace("co", "CO").replace("n₂o", "N₂O")} `, [TAKES[g][i] < 0.001 ? "under 0.1 %" : pc(TAKES[g][i], TAKES[g][i] < 0.1 ? 1 : 0)]]), on.size ? " of the light." : ""); };
  p = plot(box, alt, (W) => { const [a, b] = { all: [1540, 2500], long: [2280, 2400], short: [1620, 1690] }[zoom], H = 280, t = { all: 200, long: 25, short: 20 }[zoom]; f = frame(W, H, [a, b], [0, 1.03], { yticks: [], left: 40, xticks: range(Math.ceil((a + 1) / t), Math.floor((b - 1) / t), 1).map((k) => [k * t, count(k * t)]), x: "wavelength, nm", y: "light that the gas takes, means over 1 cm⁻¹" }); const ks = range(0, n - 1, 1).filter((k) => nm[k] >= a && nm[k] <= b), px = ks.map((k) => f.X(nm[k])); return [H, f.s + rules(f, W, [[0, "0 %"], [0.5, "50 %"], [1, "100 %"]]) + ["H2O", "CO2", "N2O", "CO", "CH4"].filter((g) => on.has(g)).map((g) => fill(area(px, px.map(() => f.Y(0)), ks.map((k) => f.Y(TAKES[g][k]))), GASES[g][1], 0.3) + line(path(px, ks.map((k) => f.Y(TAKES[g][k]))), GASES[g][1], zoom === "all" ? 0.7 : 1.3)).join("") + upright(f, H, clamp(f.X(nm[i]), f.L, W - f.R))]; });
  key(box, Object.values(GASES).map(([w, c]) => [c, w])); out = quiet(box); hover(p.svg, (x) => { i = nearest(nm, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i - d, 0, n - 1); go(); }); show();
}

const FIGURES = { shape, without, steps, table, knots, whole };
