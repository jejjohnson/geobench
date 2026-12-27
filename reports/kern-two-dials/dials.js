// ---- kernel ridge regression with one column, solved here, and tables of errors over the two dials
const X0 = DATA.few.x, Y0 = DATA.few.y, M = X0.length, power = (v) => { const e = Math.round(Math.log10(v)); return e === 0 ? "1" : e === 1 ? "10" : e === 2 ? "100" : e === 3 ? "1,000" : e > -4 ? `${v.toFixed(-e)}` : `10⁻${"⁰¹²³⁴⁵⁶"[-e]}`; };
const average = (v) => v.reduce((a, b) => a + b, 0) / v.length, size = (v) => Math.sqrt(average(v.map((q) => q * q)));

// ---- the fit, live
function fit(box, alt) {
  const tools = make("div", box, "tools"), len = slider(tools, "Length", -1.7, 1, 0.1, -0.2, (v) => `${num(10 ** v, 10 ** v < 0.95 ? 2 : 1)} °C`), rid = slider(tools, "Ridge", -5, 2, 0.25, -1, (v) => small10(10 ** v)), buttons = make("div", box, "tools"); let bells = false, s;
  const m = average(Y0), z = Y0.map((v) => v - m), k = (a, b) => Math.exp(-0.5 * ((a - b) / 10 ** len.value) ** 2), xs = range(0.9, 5.1, 0.02);
  const solve = () => { const c = 10 ** rid.value, L = cholesky(plusRidge(table(X0, X0, k), c)), a = solveWith(L, z), one = solveWith(L, X0.map(() => 1)), inverse = X0.map((_, n) => solveWith(L, X0.map((_, j) => +(j === n)))[n]); s = { a, seen: size(a.map((v) => v * c)), out: size(a.map((v, n) => (v + (z[n] / (M - 1)) * one[n]) / inverse[n])) /* without pixel n, the mean is z[n] / (M - 1) lower */, free: M - c * inverse.reduce((p, q) => p + q, 0) }; s.line = xs.map((x) => m + dotted(a, X0.map((q) => k(x, q)))); };
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [0.9, 5.1], [0, 14], { yticks: [0, 5, 10], xticks: [1, 2, 3, 4, 5].map((v) => [v, `${v}`]), x: "how much warmer 11.2 µm is than 12.3 µm, °C", y: "how much too cold the satellite is, °C" }); return [300, f.s + level(f, W, m, "muted") + inside(f, W, 300, (bells ? X0.map((q, n) => line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(m + s.a[n] * k(x, q), -20, 40)))), "f2", 0.9, 'opacity=".45"')).join("") : "") + line(path(xs.map(f.X), s.line.map((v) => f.Y(clamp(v, -20, 40)))), "f4", 2.6)) + X0.map((x, n) => dot(f.X(x), f.Y(Y0[n]), "ink", 3)).join("")]; });
  key(box, [["ink", `${M} pixels with a buoy`, "dot"], ["f4", "the fit"], ["muted", "the mean"], ["f2", "one bell for each pixel"]]); const out = quiet(box);
  const go = () => { solve(); p.redraw(); say(out, "Error on the pixels it has seen: ", [`${num(s.seen, 2)} °C`], ". On a pixel that was left out: ", [`${s.out > 99 ? "more than 99" : num(s.out, 2)} °C`], `. The fit uses ${num(s.free, 1)} of its ${M} free numbers.`); };
  choose(buttons, [["0", "The fit"], ["1", "The fit and its bells"]], "0", (v) => { bells = v === "1"; go(); })(); for (const t of [len, rid]) t.input.oninput = () => { t.put(); go(); };
}
const small10 = (v) => (v >= 0.95 ? num(v, v < 9.5 ? 1 : 0) : v >= 0.0095 ? num(v, v < 0.095 ? 3 : 2) : v.toExponential(0).replace(/e-(\d+)/, (_, e) => ` × 10⁻${"⁰¹²³⁴⁵⁶⁷⁸⁹"[e]}`));

// ---- the errors over both dials
function both(box, alt) {
  const T = { seen: [DATA.seen, "On the pixels it has seen"], one_out: [DATA.one_out, "On a pixel left out"], days: [DATA.days, "On a day left out"] }, L = DATA.lengths, R = DATA.ridges, tools = make("div", box, "tools"); let id = "seen", near = null, f;
  const H = 34 * L.length + 56, shade = (v) => mix(rgb("f4"), rgb("paper"), clamp((v - 0.55) / 1.3, 0, 1)), p = plot(box, alt, (W) => { const left = 40, w = (W - left - 6) / R.length; f = { left, w }; const best = [].concat(...T[id][0].map((r, i) => r.map((v, j) => [v, i, j]))).reduce((a, b) => (b[0] < a[0] ? b : a)); return [H, text(0, 11, "length, in standard deviations", "start") + T[id][0].map((r, i) => text(left - 6, 18 + 34 * (L.length - 1 - i) + 21, L[i] < 1 ? `${L[i]}` : count(L[i]), "end") + r.map((v, j) => { const x = left + j * w, y = 18 + 34 * (L.length - 1 - i), on = near && near[0] === i && near[1] === j, c = shade(v); return `<rect x="${x.toFixed(1)}" y="${y}" width="${(w - 1).toFixed(1)}" height="33" fill="rgb(${c})" ${on ? 'stroke="var(--ink)" stroke-width="2"' : i === best[1] && j === best[2] ? 'stroke="var(--f1)" stroke-width="3"' : ""}/>` + (w > 34 ? `<text x="${(x + w / 2).toFixed(1)}" y="${y + 21}" text-anchor="middle" style="fill:rgb(${c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11 > 135 ? "14,30,40" : "255,255,255"})">${num(v, 2)}</text>` : ""); }).join("")).join("") + R.map((v, j) => (w > 34 || j % 3 === 0 ? text(left + (j + 0.5) * w, H - 22, power(v)) : "")).join("") + text((left + W) / 2, H - 4, "ridge")]; }), out = quiet(box);
  const tell = () => { p.redraw(); if (near) { const [i, j] = near; say(out, `Length ${L[i]}, ridge ${power(R[j])}: `, [`${num(DATA.seen[i][j], 2)} °C`], " on the seen pixels, ", [`${num(DATA.one_out[i][j], 2)} °C`], " on one left out, ", [`${num(DATA.days[i][j], 2)} °C`], ` on a day left out. It uses ${num(DATA.free[i][j], 0)} free numbers.`); } else say(out, "The best cell has an orange frame. Point at a cell to read all three errors."); };
  hover(p.svg, (x, y) => { const j = Math.floor((x - f.left) / f.w), i = L.length - 1 - Math.floor((y - 18) / 34), q = i >= 0 && i < L.length && j >= 0 && j < R.length ? [i, j] : null; if (`${q}` !== `${near}`) { near = q; tell(); } }, () => { near = null; tell(); }); choose(tools, Object.entries(T).map(([k, v]) => [k, v[1]]), id, (k) => { id = k; tell(); })();
}

// ---- what the ridge keeps of each pattern
function keeps(box, alt) {
  const tools = make("div", box, "tools"), len = slider(tools, "Length", 0, DATA.lengths.length - 1, 1, 4, (v) => `${DATA.lengths[v]}`), rid = slider(tools, "Ridge", -6, 3, 1, -2, (v) => power(10 ** v)), SHOW = 60;
  const p = plot(box, alt, (W) => { const g = DATA.values[len.value], c = 10 ** rid.value, f = frame(W, 220, [0.2, SHOW + 0.8], [0, 1], { left: 44, yticks: [], xticks: [1, 10, 20, 30, 40, 50, 60].map((v) => [v, `${v}`]), x: "pattern, from the smoothest to the roughest", y: "how much of the pattern is kept" }), w = Math.max(1.5, (f.X(1) - f.X(0)) * 0.7); return [220, f.s + [0, 0.5, 1].map((v) => level(f, W, v, "rule", "") + text(f.L - 6, f.Y(v) + 4, `${100 * v} %`, "end")).join("") + range(0, SHOW - 1, 1).map((n) => { const v = g[n] / (g[n] + c); return `<rect x="${(f.X(n + 1) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)"/>`; }).join("")]; }), out = quiet(box);
  const go = () => { p.redraw(); const i = len.value, j = DATA.ridges.findIndex((r) => Math.abs(Math.log10(r) - rid.value) < 0.01); say(out, "All bars together, also the ones that don't fit here: ", [`${num(DATA.free[i][j], 0)} free numbers`], `. The error on a day left out is ${num(DATA.days[i][j], 2)} °C.`); }; for (const t of [len, rid]) t.input.oninput = () => { t.put(); go(); }; go();
}

// ---- guess the edge of the disk from its middle
function beyond(box, alt) {
  const E = DATA.edges, x = E.slice(1).map((v, i) => (v + E[i]) / 2), B = DATA.beyond, WHO = { line: ["f1", "a straight line"], short: ["f4", "RBF, length 2"], bell: ["f3", "RBF, length 16"], both: ["f2", "line + RBF, length 2"] };
  const p = plot(box, alt, (W) => { const f = frame(W, 280, [12, 69], [-2.6, 3], { yticks: [-2, -1, 0, 1, 2], xticks: [20, 30, 40, 50, 60].map((v) => [v, `${v}°`]), x: "slant of the view", y: "mean of guess minus buoy, °C" }); return [280, f.s + `<rect x="${f.X(DATA.far.slant)}" y="${f.T}" width="${W - f.R - f.X(DATA.far.slant)}" height="${280 - f.T - f.B}" fill="var(--panel)" opacity=".6"/>` + text(f.X(DATA.far.slant) + 5, f.T + 12, "never seen", "start") + level(f, W, 0) + Object.entries(WHO).map(([k, [c]]) => line(path(x.map(f.X), B[k].bins.map((v) => f.Y(v))), c, 2.4) + x.map((v, i) => dot(f.X(v), f.Y(B[k].bins[i]), c, 3)).join("")).join("")]; });
  key(box, Object.values(WHO)); const out = quiet(box); say(out, `Error above ${DATA.far.slant}°: line ${num(B.line.edge, 1)}, `, [`RBF with length 2 ${num(B.short.edge, 1)} °C`], `, RBF with length 16 ${num(B.bell.edge, 1)}, line + RBF ${num(B.both.edge, 1)} °C.`);
}

// ---- how many pixels
function enough(box, alt) {
  const S = DATA.sizes, log = Math.log10, p = plot(box, alt, (W) => { const f = frame(W, 250, [1.6, 3.4], [0.64, 0.84], { yticks: [0.65, 0.7, 0.75, 0.8], digits: 2, xticks: S.map((s) => [log(s.many), count(s.many)]), x: "pixels to learn from", y: "error on a day left out, °C" }); return [250, f.s + [["line", "f1", -3], ["bell", "f4", 3]].map(([k, c, by]) => line(path(S.map((s) => f.X(log(s.many)) + by), S.map((s) => f.Y(average(s[k])))), c, 2.2) + S.map((s) => s[k].map((v) => dot(f.X(log(s.many)) + by, f.Y(v), c, 3)).join("")).join("")).join("")]; });
  key(box, [["f1", "a straight line"], ["f4", "kernel ridge, length 16"]]); const out = quiet(box), a = S[0], b = S.at(-1); say(out, `With ${a.many} pixels: line ${num(average(a.line), 2)}, kernel `, [`${num(average(a.bell), 2)} °C`], `. With ${count(b.many)}: line ${num(average(b.line), 2)}, kernel `, [`${num(average(b.bell), 2)} °C`], ". A dot is one draw of pixels.");
}

const FIGURES = { fit, both, keeps, beyond, enough };
