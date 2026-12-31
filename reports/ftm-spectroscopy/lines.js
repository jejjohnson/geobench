// ---- tutorial 7.1: the lines of HITRAN, and what heat and pressure do to them
const S = DATA.sticks, BINS = Object.fromEntries(Object.entries(S.gases).map(([g, v]) => [g, Float32Array.from(unpack(v.bins, Int16Array), (q) => q / 100)])), MIDDLE = Array.from(BINS.CH4, (_, i) => S.first + (i + 0.5) * S.step), NM = MIDDLE.map((v) => 1e7 / v);
const NAMED = { CH4: "methane", H2O: "water", CO2: "carbon dioxide", N2O: "nitrous oxide", CO: "carbon monoxide" };

// ---- where five gases have their lines
function gases(box, alt) {
  let g = "H2O", i = nearest(NM, 2317), f, p, out; const low = -25, show = choose(box, [["H2O", "Water"], ["CO2", "CO₂"], ["N2O", "N₂O"], ["CO", "CO"], ["", "Methane alone"]], g, (k) => { g = k; go(); });
  const amount = (k, i) => (BINS[k][i] > -30 ? sci(10 ** BINS[k][i]) : "almost nothing"), go = () => { if (!out) return; p.redraw(); say(out, [`${num(NM[i], 0)} nm`], `, the lines within ${S.step} cm⁻¹ together: methane `, [amount("CH4", i)], ...(g ? [`, ${NAMED[g]} `, [amount(g, i)]] : []), " cm per molecule."); };
  p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [1540, 2500], [low, -19], { yticks: [], left: 44, top: 34, xticks: (W < 480 ? [1600, 1800, 2000, 2200, 2400] : [1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400]).map((v) => [v, count(v)]), x: "wavelength, nm", y: "strength of the lines, cm per molecule, log scale" });
    const steps = (k) => { let d = `M${f.X(NM[0]).toFixed(1)},${f.Y(low)}`; for (let i = 0; i < NM.length; i++) { const a = f.X(1e7 / (S.first + i * S.step)), b = f.X(1e7 / (S.first + (i + 1) * S.step)), y = f.Y(Math.max(BINS[k][i], low)).toFixed(1); d += `L${a.toFixed(1)},${y}L${b.toFixed(1)},${y}`; } return d + `L${f.X(NM.at(-1)).toFixed(1)},${f.Y(low)}Z`; };
    const bands = Object.entries(DATA.bands).map(([name, [a, b]], n) => `<rect x="${f.X(a)}" y="${f.T}" width="${f.X(b) - f.X(a)}" height="${H - f.T - f.B}" fill="var(--ink)" opacity="0.07"/>` + text((f.X(a) + f.X(b)) / 2, 29 - (n === 1 ? 0 : 0), name.replace("Sentinel-2 ", ""), "middle", "ink")).join("");
    return [H, bands + f.s + rules(f, W, [[-25, "10⁻²⁵"], [-23, "10⁻²³"], [-21, "10⁻²¹"], [-19, "10⁻¹⁹"]]) + boxed("ga", f, W, H, fill(steps("CH4"), "f3", 0.85) + (g ? fill(steps(g), "f4", 0.25) + line(steps(g), "f4", 1) : "")) + upright(f, H, f.X(NM[i]))];
  });
  key(box, [["f3", "methane", "band"], ["f4", "the other gas", "band"]]); out = quiet(box); hover(p.svg, (x) => { i = nearest(NM, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i - d, 0, NM.length - 1); go(); }); show();
}

// ---- one record of the list, field by field
const FIELDS = [
  [2, "Molecule", (v) => `number ${v} is methane`], [1, "Isotopologue", (v) => `number ${v} is the most common kind, ¹²CH₄`], [12, "Place ν₀", (v) => `${v} cm⁻¹, or ${num(1e7 / v, 2)} nm`], [10, "Strength S", (v) => `${sci(+v, 2)} cm per molecule, at 296 K`], [10, "Einstein A", (v) => `${num(+v, 2)} per second: how often an excited molecule sends out this light. It holds the same information as S`],
  [5, "Width from air γ", (v) => `${v.replace(/^\./, "0.")} cm⁻¹ at 1 atm: half the width at half the height, when air does the bumping`], [5, "Width from methane", (v) => `${v.replace(/^\./, "0.")} cm⁻¹ at 1 atm: the same, when other methane does the bumping. In air there's too little of it to matter`], [10, "Lower energy E″", (v) => `${v} cm⁻¹: the energy that the molecule must have before it can take this light`], [4, "Heat exponent n", (v) => `${v}: how fast the width shrinks when the air warms up`], [8, "Shift δ", (v) => `${v.replace("-.", "−0.").replace(/^\./, "0.")} cm⁻¹ at 1 atm: how far pressure moves the line`],
  [15, "Upper vibration", (v) => `how the molecule vibrates after it took the light: ${v} counts the quanta of its four vibrations`], [15, "Lower vibration", (v) => `how it vibrated before: ${v}, not at all`], [15, "Upper rotation", (v) => `how it turns after: ${v}`], [15, "Lower rotation", (v) => `how it turned before: ${v}. The first number is J`],
  [6, "How sure", (v) => `one digit each for ν₀, S, the two widths, n and δ. Higher is better, and 0 to 2 mean nobody knows. Here S has a ${v[1]}`], [12, "Where from", () => "the numbers of the papers behind these six"], [1, "Flag", () => "empty: no extra notes"], [7, "Weight above", (v) => `${v} ways to be in the upper state`], [7, "Weight below", (v) => `${v} ways to be in the lower state`],
];
function record(box, alt) {
  let r = 0, k = 3, pre, out; const colours = ["f1", "f4", "f3", "f2"], show = choose(box, DATA.records.map((q, i) => [i, `${num(+q.slice(3, 15), 1)} cm⁻¹`]), 0, (i) => { r = +i; go(); });
  pre = make("div", box); pre.setAttribute("role", "group"); pre.setAttribute("aria-label", alt); Object.assign(pre.style, { fontFamily: "ui-monospace, monospace", fontSize: "0.95rem", lineHeight: "2", whiteSpace: "pre-wrap", wordBreak: "break-all", margin: "0.8rem 0" }); out = quiet(box); out.style.minHeight = "4.2em";
  const go = () => { if (!pre) return; pre.replaceChildren(); let at = 0; FIELDS.forEach(([n, name], i) => { const s = make("span", pre, "", DATA.records[r].slice(at, at + n).replace(/ /g, "\u00a0")), c = colours[i % 4]; at += n; s.tabIndex = 0; s.setAttribute("role", "button"); s.setAttribute("aria-label", name); Object.assign(s.style, { cursor: "pointer", padding: "2px 0", color: i === k ? "var(--paper)" : "var(--ink)", background: i === k ? `var(--${c})` : `color-mix(in oklab, var(--${c}) 16%, transparent)`, borderBottom: `2px solid var(--${c})` }); const pick = () => { k = i; go(); }; s.onclick = pick; s.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); pre.children[i].focus(); } }; });
    let from = 0; for (let i = 0; i < k; i++) from += FIELDS[i][0]; say(out, [FIELDS[k][1]], ": " + FIELDS[k][2](DATA.records[r].slice(from, from + FIELDS[k][0]).trim().replace(/ +/g, " ")) + "."); };
  show();
}

// ---- heat moves the strength from line to line
function heat(box, alt) {
  const K = DATA.heat, E = unpack(K.energy, Uint16Array), Z = unpack(K.size, Uint8Array), top = 1600, tools = make("div", box, "tools"), t = slider(tools, "Temperature of the air", 200, 310, 1, 220, (v) => `${v} K, ${num(v - 273.15, 0)} °C`);
  const q = (v) => between(K.temperatures, K.q, v), ratio = (e, v) => q(v) * Math.exp(-DATA.c2 * e * (1 / v - 1 / 296));
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, top], [-1.4, 0.4], { yticks: [], left: 40, xticks: [0, 500, 1000, 1500].map((v) => [v || 14, count(v)]), x: "lower energy E″, cm⁻¹", y: "strength, times that at 296 K, log scale" }), xs = range(0, top, 20); let s = f.s + rules(f, W, [[lg(0.05), "0.05"], [-1, "0.1"], [lg(0.25), "0.25"], [lg(0.5), "0.5"], [0, "1"], [lg(2), "2"]]) + across(f, W, 0);
    let dots = ""; for (let i = E.length - 1; i >= 0; i--) if (E[i] <= top) dots += `<circle cx="${f.X(E[i]).toFixed(1)}" cy="${f.Y(lg(ratio(E[i], t.value))).toFixed(1)}" r="${(1.2 + (Z[i] / 255) * 7).toFixed(1)}" fill="var(--f1)" opacity="0.35"/>`; return [H, s + boxed("he", f, W, H, line(path(xs.map(f.X), xs.map((e) => f.Y(lg(ratio(e, t.value))))), "f1", 1.2) + dots)]; });
  key(box, [["f1", "a line of methane, larger if it's stronger", "dot"]]); const out = quiet(box), go = () => { t.put(); p.redraw(); say(out, `A line with E″ = 0 has `, [`${num(ratio(0, t.value), 2)} times`], " its strength at 296 K, one with E″ = 1,000 ", [`${num(ratio(1000, t.value), 2)} times`], ". All lines of the window together: ", [`${num(between(K.temperatures, K.total, t.value), 2)} times`], "."); }; t.input.oninput = go; go();
}

// ---- the two widths against the height
function widths(box, alt) {
  const D = DATA.width; let i = 5, f; const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [-4.6, -1], [0, 60], { yticks: [0, 20, 40, 60], left: 34, xticks: [[-4, "0.0001"], [-3, "0.001"], [-2, "0.01"], [-1.12, "0.1"]], x: "half width at half the height, cm⁻¹, log scale", y: "height, km" }); const ys = D.height.map(f.Y), a = D.collisions.map((v) => f.X(lg(v))), b = D.speed.map((v) => f.X(lg(v))); return [H, f.s + [-4, -3, -2, -1].map((e) => `<line x1="${f.X(e)}" x2="${f.X(e)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`).join("") + boxed("wi", f, W, H, across(f, W, D.cross, "muted") + line(path(a, ys), "f1", 2.8) + line(path(b, ys), "f4", 2.8)) + text(f.X(-4.55), f.Y(D.cross) - 6, `equal at ${num(D.cross, 0)} km`, "start") + dot(a[i], ys[i], "f1", 5.5) + dot(b[i], ys[i], "f4", 5.5)]; });
  key(box, [["f1", "from collisions"], ["f4", "from the speed of the molecules"]]); const out = quiet(box), go = () => { p.redraw(); const c = D.collisions[i], s = D.speed[i]; say(out, `At ${num(D.height[i], 1)} km (${shorter(1013.25 * D.p[i])} hPa, ${num(D.t[i], 0)} K): collisions `, [`${shorter(c)} cm⁻¹`], ", speed ", [`${shorter(s)} cm⁻¹`], c > s ? `, so collisions are ${shorter(c / s)} times wider.` : `, so the speed is ${shorter(s / c)} times wider.`); };
  hover(p.svg, (_, y) => { i = nearest(D.height, f.up(y)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, D.height.length - 1); go(); }); go();
}

// ---- one line at five heights
const SHAPES = DATA.shapes.map((v) => ({ ...v, shape: unpack(v.shape, Float32Array), sum: unpack(v.sum, Float32Array) }));
function levels(box, alt) {
  let h = 0, many = false, p, out; const a = choose(box, SHAPES.map((v, i) => [i, height(v.height)]), 0, (i) => { h = +i; go(); }), b = choose(box, [["one", "One line"], ["many", "With its neighbours"]], "one", (v) => { many = v === "many"; go(); });
  const go = () => { if (!out) return; p.redraw(); const s = SHAPES[h]; say(out, `${upTo(s.height)[0].toUpperCase()}${upTo(s.height).slice(1)}, ${shorter(1013.25 * s.p)} hPa and ${num(s.t, 0)} K: the peak is `, [`${sci(s.peak)} cm²`], `${h ? `, ${num(s.peak / SHAPES[0].peak, s.peak / SHAPES[0].peak < 10 ? 1 : 0)} times that at the ground,` : ""} and the area is `, [`${sci(s.strength)} cm`], "."); };
  p = plot(box, alt, (W) => { const H = 290, O = many ? DATA.look : DATA.offset, key = many ? "sum" : "shape", xs = Array.from(SHAPES[0][key], (_, i) => O[0] + i * O[1]), half = many ? null : 0.12, f = frame(W, H, many ? [O[0], xs.at(-1)] : [-half, half], [-22.6, -18.1], { yticks: [], left: 44, xticks: many ? [4313, 4314, 4315, 4316, 4317].map((v) => [v + (v === 4313 ? 0.15 : 0), v]) : [-0.1, -0.05, 0, 0.05, 0.1].map((v) => [v, num(v, 2)]), x: many ? "wavenumber, cm⁻¹" : "distance from the listed place, cm⁻¹", y: "cross-section, cm² per molecule, log scale" }); const px = xs.map(f.X), draw = (i, w, o) => line(path(px, Array.from(SHAPES[i][key], (v) => f.Y(Math.log10(v)))), i === h ? "f1" : "muted", w, `opacity="${o}"`); return [H, f.s + rules(f, W, [-22, -21, -20, -19].map((e) => [e, `10${raised(e)}`])) + boxed("le", f, W, H, SHAPES.map((_, i) => (i === h || many ? "" : draw(i, 1.2, 0.6))).join("") + (many && h ? draw(0, 1.3, 0.7) : "") + draw(h, 2.4, 1))]; });
  key(box, [["f1", "the height you chose"], ["muted", "the others (with its neighbours: the ground)"]]); out = quiet(box); a(); b();
}

const FIGURES = { gases, record, heat, widths, levels };
