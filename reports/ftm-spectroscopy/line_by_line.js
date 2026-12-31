// ---- tutorial 7.3: from the methane back to the lines, and the light that goes missing between them
const LN = DATA.lines, F32 = (s) => unpack(s, Float32Array), NU = F32(LN.nu), SIZE = F32(LN.size), SLOPE = Object.fromEntries(Object.entries(LN.slope).map(([k, s]) => [k, F32(s)]));
const KIND = { strength: ["Strength", "its strength were 1 % larger"], gamma_air: ["Width", "its width from collisions were 1 % larger"], n_air: ["Heat exponent", "its heat exponent were 1 % larger"], delta_air: ["Shift", "it shifted by 0.0001 cm⁻¹ more per atm"] };
const small = (v) => (Math.abs(v) < 5e-7 ? "0" : (v < 0 ? "−" : "+") + (Math.abs(v) < 1e-3 ? sci(Math.abs(v)) : shorter(Math.abs(v))));

// ---- one gradient: every line, and what it does to the methane
function pull(box, alt) {
  let k = "strength", i = SIZE.indexOf(Math.max(...SIZE)), f, p, out; const unit = (key) => (key === "delta_air" ? 0.01 : 1), show = choose(box, Object.entries(KIND).map(([q, [w]]) => [q, w]), k, (v) => { k = v; go(); }), nm = Float64Array.from(NU, (v) => 1e7 / v), SEE = DATA.scene;
  const go = () => { if (!out) return; p.redraw(); say(out, [`The line at ${num(NU[i], 2)} cm⁻¹`], `: if ${KIND[k][1]} than the list says, you'd read `, [`${small(SLOPE[k][i] * unit(k))} %`], " of methane. All lines together: ", [`${small(LN.sum[k] * unit(k))} %`], "."); };
  p = plot(box, alt, (W) => {
    const v = SLOPE[k], u = unit(k), top = Math.max(...v.map(Math.abs)) * u * 1.12, H = 300, S = 90; f = frame(W, H, [SEE.first, SEE.first + SEE.step * (SEE.seen.length - 1)], [-top, top], { yticks: [], left: 50, top: S + 26, xticks: [2310, 2315, 2320].map((q) => [q + (q === 2310 ? 0.35 : 0), count(q)]), x: "wavelength, nm", y: " " });
    const st = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05].find((q) => top / q < 2.6), Y = (q) => 22 + (1 - q) * (S - 22); let s = f.s + text(0, 11, "light that comes back", "start") + [0.5, 1].map((q) => `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(q)}" y2="${Y(q)}" stroke="var(--rule)"/>` + text(f.L - 5, Y(q) + 4, pc(q), "end")).join("") + line(path(SEE.seen.map((_, j) => f.X(SEE.first + j * SEE.step)), SEE.seen.map(Y)), "muted", 1.6) + text(0, S + 18, "change of the methane, %", "start");
    s += rules(f, W, range(-2, 2, 1).filter((q) => Math.abs(q * st) < top).map((q) => [q * st, q ? (q < 0 ? "−" : "+") + shorter(Math.abs(q * st)) : "0"])); const a = {}; for (let j = 0; j < v.length; j++) if (Math.abs(v[j] * u) > top / 200 && nm[j] >= SEE.first && f.X(nm[j]) <= W - f.R) { const c = v[j] < 0 ? "f1" : "f4"; a[c] = (a[c] || "") + `M${f.X(nm[j]).toFixed(1)},${f.Y(0).toFixed(1)}V${f.Y(v[j] * u).toFixed(1)}`; }
    for (const c in a) s += `<path d="${a[c]}" stroke="var(--${c})" stroke-width="1.5" fill="none"/>`; return [H, s + dot(clamp(f.X(nm[i]), f.L, W - f.R), f.Y(v[i] * u), "ink", 5)];
  });
  key(box, [["f4", "more methane"], ["f1", "less methane"], ["muted", "the light"]]); out = quiet(box); out.style.minHeight = "4.2em";
  hover(p.svg, (x) => { const c = f.back(x), r = 0.12; let b = -1; for (let j = 0; j < nm.length; j++) if (Math.abs(nm[j] - c) < r && (b < 0 || Math.abs(SLOPE[k][j]) > Math.abs(SLOPE[k][b]))) b = j; if (b >= 0) i = b; go(); }, () => {}); show();
}

// ---- what HITRAN's own error bars do to the methane
function budget(box, alt) {
  const B = DATA.budget, words = { strength: "strength", gamma_air: "width", n_air: "heat exponent", delta_air: "shift" }; let k = "alone"; let p, out; const show = choose(box, [["alone", "Each line errs by itself"], ["together", "All lines err the same way"]], k, (v) => { k = v; go(); });
  const go = () => { if (!out) return; p.redraw(); say(out, k === "alone" ? "All four together: " : "The strengths alone: ", [`${shorter(100 * (k === "alone" ? DATA.all : B.strength.together))} %`], ". The noise of the light gives ", [`${shorter(100 * DATA.noise)} %`], "."); };
  p = rows(box, alt, () => Object.keys(words).map((q) => [`The ${words[q]}: ${shorter(100 * B[q][k])} %`, [100 * B[q][k]], k === "alone" ? "f4" : "f1"]), { scale: Math.log10, low: 0.005, high: 20, ticks: [[0.005, "0.005"], [0.01, "0.01"], [0.1, "0.1"], [1, "1"], [10, "10"]].slice(1), words: "error in the methane, %, log scale", mark: () => 100 * DATA.noise });
  key(box, [["f4", "by itself", "dot"], ["f1", "the same way", "dot"], ["ink", "from the noise (dashed)"]]); out = quiet(box); show();
}

// ---- a cell in the laboratory pins the lines down
function lab(box, alt) {
  const L = DATA.lab, n = L.nu.length; let k = 0, i = 0, f, p, out; const show = choose(box, [[0, "Strength"], [1, "Width"]], 0, (v) => { k = +v; go(); }), go = () => { if (!out) return; p.redraw(); const j = k * n + i; say(out, [`${num(L.nu[i], 2)} cm⁻¹`], `: truth ${signed(100 * L.truth[j])} %, found `, [`${signed(100 * L.found[j])} ± ${shorter(100 * L.error[j])} %`], `. Before the cell we only knew ± ${num(100 * L.prior[j], 1)} %.`); };
  p = plot(box, alt, (W) => { const H = 290, top = k ? 28 : 48, prior = 100 * L.prior[k * n]; f = frame(W, H, [-top, top], [-top, top], { yticks: k ? [-20, 0, 20] : [-40, -20, 0, 20, 40], left: 38, xticks: (k ? [-20, 0, 20] : [-40, -20, 0, 20, 40]).map((v) => [v, num(v, 0)]), x: "the true error of the list, %", y: "what the fit finds, %" }); let s = `<rect x="${f.L}" y="${f.Y(prior)}" width="${W - f.L - f.R}" height="${f.Y(-prior) - f.Y(prior)}" fill="var(--muted)" opacity="0.13"/>` + f.s + line(path([f.X(-top), f.X(top)], [f.Y(-top), f.Y(top)]), "muted", 1.3, 'stroke-dasharray="5 4"'); for (let j = 0; j < n; j++) { const q = k * n + j, x = f.X(100 * L.truth[q]), y = f.Y(100 * L.found[q]), e = 100 * L.error[q]; s += `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.Y(100 * L.found[q] - e).toFixed(1)}" y2="${f.Y(100 * L.found[q] + e).toFixed(1)}" stroke="var(--f4)" stroke-width="1.5" opacity="0.5"/>` + (j === i ? "" : dot(x, y, "f4", 3)); } return [H, boxed("la", f, W, H, s) + f.s + dot(f.X(100 * L.truth[k * n + i]), f.Y(100 * L.found[k * n + i]), "f1", 6)]; });
  key(box, [["f4", "a line of methane, with its error", "dot"], ["muted", "what HITRAN promises", "band"]]); out = quiet(box); hover(p.svg, (x, y) => { let b = 1e9; for (let j = 0; j < n; j++) { const q = k * n + j, d = (f.X(100 * L.truth[q]) - x) ** 2 + (f.Y(100 * L.found[q]) - y) ** 2; if (d < b) { b = d; i = j; } } go(); }, () => {}); show();
}

// ---- made line lists, before and after the laboratory
function lists(box, alt) {
  let k = "before", p, out; const D = DATA.draws, lo = -9, step = 0.5, show = choose(box, [["before", "HITRAN's promise"], ["after", "After the cell"]], k, (v) => { k = v; go(); }), bins = Array(36).fill(0); D.forEach((v) => { const b = Math.floor((100 * v - lo) / step); if (b >= 0 && b < 36) bins[b] += 1; });
  const sd = () => 100 * (k === "before" ? DATA.all : Math.hypot(DATA.lab.after, DATA.lab.rest)), go = () => { if (!out) return; p.redraw(); say(out, "The methane is wrong by ", [`${shorter(sd())} %`], k === "before" ? " typically, by the same amount in every pixel and every orbit." : ` typically: ${shorter(100 * DATA.lab.after)} % from the ${DATA.lab.nu.length} fitted lines and ${shorter(100 * DATA.lab.rest)} % from what the cell didn't fit.`); };
  p = plot(box, alt, (W) => { const s = sd(), H = 250, xs = range(-9, 9, 0.02), g = xs.map((x) => (Math.exp(-0.5 * (x / s) ** 2) / s / Math.sqrt(2 * Math.PI))), top = k === "before" ? 0.2 : Math.max(...g) * 1.08, f = frame(W, H, [-9, 9], [0, top], { yticks: [], left: 8, xticks: [-8, -4, 0, 4, 8].map((v) => [v, num(v, 0)]), x: "error in the methane, %", y: k === "before" ? `${D.length} made line lists` : "how plausible" }); return [H, f.s + (k === "before" ? bins.map((c, i) => bar(f, f.X(lo + i * step) + 0.5, f.X(step) - f.X(0) - 1, c / D.length / step, "f4", 0.5)).join("") : "") + line(path(xs.map(f.X), g.map(f.Y)), k === "before" ? "f4" : "f3", 2.4) + upright(f, H, f.X(1), "muted") + upright(f, H, f.X(-1), "muted")]; });
  key(box, [["f4", "with HITRAN's error bars"], ["f3", "after the cell"], ["muted", "± 1 % (dashed)"]]); out = quiet(box); show();
}

// ---- the continuum of water over the whole range
const CO = DATA.continuum;
function between_lines(box, alt) {
  let k = "standard", i = nearest(CO.nu.map((v) => 1e7 / v), 2317), f, p, out; const nm = CO.nu.map((v) => 1e7 / v), show = choose(box, [["standard", "Standard air"], ["tropical", "Three times the water"]], k, (v) => { k = v; go(); }), both = (j) => 1 - (1 - CO.whole[k][0][j]) * (1 - CO.whole[k][1][j]);
  const go = () => { if (!out) return; p.redraw(); say(out, [`${num(nm[i], 0)} nm`], ": the continuum takes ", [pc(both(i), both(i) < 0.1 ? 1 : 0)], ` of the light, ${pc(CO.whole[k][0][i], CO.whole[k][0][i] < 0.1 ? 1 : 0)} from water meeting water. Methane's lines take ${pc(CO.lines.CH4[i], CO.lines.CH4[i] < 0.1 ? 1 : 0)}.`); };
  p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [1540, 2500], [0, 1.03], { yticks: [], left: 40, xticks: [1600, 1800, 2000, 2200, 2400].map((v) => [v, count(v)]), x: "wavelength, nm", y: "light that is taken, means over 10 cm⁻¹" }); const px = nm.map(f.X), base = px.map(() => f.Y(0)); return [H, f.s + rules(f, W, [[0, "0 %"], [0.5, "50 %"], [1, "100 %"]]) + fill(area(px, base, CO.lines.CH4.map(f.Y)), "f3", 0.55) + fill(area(px, base, px.map((_, j) => f.Y(both(j)))), "f4", 0.18) + line(path(px, px.map((_, j) => f.Y(both(j)))), "f4", 2) + line(path(px, CO.whole[k][0].map(f.Y)), "f4", 1.4, 'stroke-dasharray="3 3"') + upright(f, H, px[i])]; });
  key(box, [["f4", "the continuum"], ["f4", "its part from water meeting water (dashed)"], ["f3", "methane's lines", "band"]]); out = quiet(box); hover(p.svg, (x) => { i = nearest(nm, f.back(x)); go(); }, () => {}); show();
}

// ---- forgetting it, and letting the ground bend
function bend(box, alt) {
  let w = "2.3", p, out; const show = choose(box, [["2.3", "Near 2.3 µm"], ["1.65", "Near 1.65 µm"]], w, (v) => { w = v; go(); }), WORDS = ["Flat ground", "A slope", "One bend", "Two bends"];
  const go = () => { if (!out) return; p.redraw(); const a = CO.windows[w]; say(out, "In this window the continuum takes ", [pc(a.standard.taken, a.standard.taken < 0.01 ? 2 : 1)], " of the light in standard air and ", [pc(a.tropical.taken, a.tropical.taken < 0.01 ? 2 : 0)], " with three times the water."); };
  p = plot(box, alt, (W) => { const h = 46, L = 6, H = 4 * h + 38, top = w === "2.3" ? 1.6 : 0.1, X = (v) => L + ((v + top * 0.12) / (top * 1.12)) * (W - L - 60), ticks = w === "2.3" ? [0, 0.5, 1, 1.5] : [0, 0.05, 0.1]; let s = ticks.map((v) => `<line x1="${X(v)}" x2="${X(v)}" y1="0" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 20, String(v))).join("") + text(W / 2, H - 3, "error in the methane if you forget the continuum, % (size)"); WORDS.forEach((name, n) => { s += text(L, n * h + 13, name, "start", "ink"); [["standard", "f4"], ["tropical", "f1"]].forEach(([q, c], m) => { const v = 100 * CO.windows[w][q].bias[n], y = n * h + 18 + m * 12; s += `<rect x="${X(0)}" y="${y}" width="${Math.max(X(Math.abs(v)) - X(0), 1).toFixed(1)}" height="10" fill="var(--${c})"/>` + text(Math.max(X(Math.abs(v)), X(0)) + 5, y + 9, Math.abs(v) < 0.0005 ? "0" : (v < 0 ? "−" : "+") + shorter(Math.abs(v)), "start"); }); }); return [H, s]; });
  key(box, [["f4", "standard air", "dot"], ["f1", "three times the water", "dot"]]); out = quiet(box); show();
}

const FIGURES = { pull, budget, lists, lab, between_lines, bend };
