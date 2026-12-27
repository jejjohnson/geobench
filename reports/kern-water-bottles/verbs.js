// ---- the bottles, and the one matrix that everything on the page is made of
const short = (s, by) => Float64Array.from(unpack(s, Int16Array), (v) => v / by);
const Tn = short(DATA.t, 1000), Sn = short(DATA.s, 1000), No = short(DATA.n, 100), Dp = short(DATA.z, 10), PART = DATA.part, STN = DATA.station, { ELL, RIDGE } = DATA.set;
const TOTAL = Tn.length, every = range(0, TOTAL - 1, 1), of = (p) => every.filter((i) => PART[i] === p), MINE = of(0), HIDDEN = of(1), LATER = of(2), FIRST = every.filter((i) => PART[i] < 2);
const A1 = Float64Array.from(Tn, (v) => (v - DATA.mean[0]) / DATA.sd[0]), B1 = Float64Array.from(Sn, (v) => (v + 33 - DATA.mean[1]) / DATA.sd[1]), M = MINE.length;
const like = (a, b, c, d, l = ELL) => Math.exp((-0.5 * ((a - c) ** 2 + (b - d) ** 2)) / l ** 2), pair = (i, j, l) => like(A1[i], B1[i], A1[j], B1[j], l);
const MEAN = MINE.reduce((t, i) => t + No[i], 0) / M;
let solved; const alphas = () => (solved ??= (() => { const L = cholesky(plusRidge(table(MINE, MINE, pair), RIDGE * M)); return Float64Array.from(solveWith(L, MINE.map((i) => No[i] - MEAN))); })());
const nitrate = (a, b) => { const w = alphas(); let t = 0; for (let n = 0; n < M; n++) t += w[n] * like(a, b, A1[MINE[n]], B1[MINE[n]]); return MEAN + t; };
const slope = (a, b) => { const w = alphas(); let u = 0, v = 0; for (let n = 0; n < M; n++) { const j = MINE[n], k = w[n] * like(a, b, A1[j], B1[j]); u += k * (A1[j] - a); v += k * (B1[j] - b); } return [u / ELL ** 2 / DATA.sd[0], v / ELL ** 2 / DATA.sd[1] / 10]; };   // per °C, and per 0.1 of salinity
const density = (rows) => (a, b) => { let t = 0; for (const j of rows) t += like(a, b, A1[j], B1[j]); return t / rows.length; };
const TS = { x: "salinity", y: "temperature, °C", xticks: [33, 33.5, 34].map((v) => [v, num(v, 1)]), yticks: [5, 10, 15, 20] };
const sheet = (W, H = 300) => frame(W, H, [32.65, 34.45], [4.5, 23.5], TS), sx = (i) => Sn[i] + 33;
const std = (s, t) => [(t - DATA.mean[0]) / DATA.sd[0], (s - DATA.mean[1]) / DATA.sd[1]];
const speck = (f, i, fill, r = 2.4, o = 1, more = "") => `<circle cx="${f.X(sx(i)).toFixed(1)}" cy="${f.Y(Tn[i]).toFixed(1)}" r="${r}" fill="${fill}" opacity="${o}" ${more}/>`;
const css = ([r, g, b]) => `rgb(${r | 0},${g | 0},${b | 0})`;
const ramp = (from, to) => { const a = rgb(from), b = rgb(to); return (t) => css(a.map((v, k) => v + clamp(t, 0, 1) * (b[k] - v))); };
const both = () => { const lo = ramp("rule", "f4"), hi = ramp("rule", "f1"); return (t) => (t < 0 ? lo(-t) : hi(t)); };
const legend = (box, low, high, from, to, middle) => { const s = make("div", box, "key"), put = () => { s.replaceChildren(); make("span", s, "plain", low); const b = make("i", s); b.style.cssText = `display:inline-block;width:8rem;height:.7rem;margin:0 .5rem;vertical-align:middle;background:linear-gradient(90deg,var(--${from}),${middle ? `var(--${middle}),` : ""}var(--${to}))`; make("span", s, "plain", high); }; put(); };
const nearestTo = (f, rows, x, y, reach = 18) => { let q = reach, k = null; for (const i of rows) { const e = Math.hypot(f.X(sx(i)) - x, f.Y(Tn[i]) - y); if (e < q) { q = e; k = i; } } return k; };
const watch = (p) => new MutationObserver(p.redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
// the value of a function of temperature and salinity in small tiles, only where the bottles of `rows` are near
function tiles(f, W, H, value, colour, rows, dense = 0.02) {
  const n = 46, m = 38, near = density(rows); let s = "";
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const sal = 32.65 + ((i + 0.5) / n) * 1.8, tem = 4.5 + ((j + 0.5) / m) * 19, [a, b] = std(sal, tem); if (near(a, b) < dense) continue; const w = (W - f.L - f.R) / n, h = (H - f.T - f.B) / m; s += `<rect x="${(f.L + i * w).toFixed(1)}" y="${(f.Y(tem) - h / 2).toFixed(1)}" width="${(w + 0.5).toFixed(1)}" height="${(h + 0.5).toFixed(1)}" fill="${colour(value(a, b))}"/>`; }
  return s;
}

function bottles(box, alt) {
  const tools = make("div", box, "tools"); let year = 0, near = null, spots = [];
  const [a, b] = halves(box, ["The stations", "The bottles"]), rows = () => (year ? LATER : FIRST);
  const map = plot(a, alt, (W) => {
    const wide = Math.min(W, 420), k = wide / 9, H = (6.9 * k) / Math.cos((33 * Math.PI) / 180), x = (v) => (v + 125.5) * k, y = (v) => ((36.2 - v) / 6.9) * H;
    let s = `<rect width="${wide}" height="${H.toFixed(1)}" fill="var(--panel)"/>`;
    for (const p of DATA.land) { let d = "M"; for (let i = 0; i < p.length; i += 2) d += `${i ? "L" : ""}${x(p[i]).toFixed(1)},${y(p[i + 1]).toFixed(1)}`; s += `<path d="${d}Z" fill="var(--rule)"/>`; }
    s += text(x(-118.2), y(34.45), "Los Angeles") + text(x(-117.25), y(33.62), "San Diego");
    spots = DATA.places.map(([lat, lon, part], n) => [x(lon), y(lat), n, part]).filter((q) => (q[3] === 2) === !!year);
    for (const [p, q, n] of spots) s += dot(p, q, near !== null && STN[near] === n ? "f1" : "f4", near !== null && STN[near] === n ? 7 : 3.6);
    return [H, s];
  });
  const p = plot(b, "Every bottle by its salinity and temperature, coloured by its nitrate", (W) => { const f = (p.f = sheet(W, 330)), c = ramp("rule", "f3"); let s = f.s; for (const i of rows()) s += speck(f, i, c(No[i] / 35), near !== null && STN[near] === STN[i] ? 5 : 2.4, 1, near !== null && STN[near] === STN[i] ? 'stroke="var(--f1)" stroke-width="1.5"' : ""); return [330, s]; });
  legend(box, "no nitrate", "35 µmol/kg", "rule", "f3");
  const out = quiet(box), go = () => { map.redraw(); p.redraw(); near === null ? say(out, [`${count(rows().length)} bottles`], ` from ${spots.length} stations in ${year ? "autumn 2015" : "autumn 2012"}. Point at a bottle or a station.`) : say(out, [`${num(Dp[near], 0)} m`], ` deep: ${num(Tn[near], 1)} °C, salinity ${num(sx(near), 2)}, nitrate `, [`${num(No[near], 1)} µmol/kg`], ". The ringed bottles are from the same station."); };
  choose(tools, [["a", "Autumn 2012"], ["b", "Autumn 2015"]], "a", (k) => { year = +(k === "b"); near = null; go(); })();
  hover(p.svg, (x, y) => { const k = nearestTo(p.f, rows(), x, y); if (k !== near) { near = k; go(); } }, () => { near = null; go(); });
  hover(map.svg, (x, y) => { let q = 20, k = null; for (const [c, d, n] of spots) { const e = Math.hypot(c - x, d - y); if (e < q) { q = e; k = n; } } const i = k === null ? null : rows().find((r) => STN[r] === k); if (i !== near) { near = i; go(); } }, () => { near = null; go(); });
  watch(p);
}

function matrix(box, alt) {
  const order = [...MINE].sort((i, j) => Tn[j] - Tn[i]); let at0 = 300;
  const [a, b] = halves(box, ["The matrix, bottles sorted by temperature", "One row of it, on the bottles"]);
  const canvas = make("canvas", a); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.style.cssText = "width:100%;max-width:340px;aspect-ratio:1;cursor:crosshair;touch-action:none";
  const draw = () => { const g = canvas.getContext("2d"); canvas.width = canvas.height = M; const p = g.createImageData(M, M), lo = rgb("paper"), hi = rgb("f4"); for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) { const v = pair(order[r], order[c]), q = 4 * (r * M + c); for (let k = 0; k < 3; k++) p.data[q + k] = lo[k] + v * (hi[k] - lo[k]); p.data[q + 3] = 255; } g.putImageData(p, 0, 0); keep = p; mark(); };
  let keep; const mark = () => { const g = canvas.getContext("2d"); g.putImageData(keep, 0, 0); g.fillStyle = ink("f1"); g.fillRect(0, at0 - 1, M, 3); };
  const p = plot(b, "The bottles coloured by how alike they are to the chosen one", (W) => { const f = (p.f = sheet(W, 330)), i = order[at0]; let s = f.s; const c = ramp("rule", "f4"); for (const j of MINE) s += speck(f, j, c(pair(i, j)), 3); return [330, s + speck(f, i, "var(--f1)", 6)]; });
  legend(box, "not alike, 0", "the same, 1", "paper", "f4"); const out = quiet(box);
  const go = () => { mark(); p.redraw(); const i = order[at0], near = MINE.filter((j) => pair(i, j) > 0.5).length, m = MINE.reduce((t, j) => t + pair(i, j), 0) / M; say(out, `Row ${at0 + 1}: a bottle with ${num(Tn[i], 1)} °C and salinity ${num(sx(i), 2)}. `, [`${near} of the ${M}`], " are more alike than 0.5. The mean of the row is ", [num(m, 3)], "."); };
  const pick = (e) => { const r = canvas.getBoundingClientRect(), v = Math.round(clamp((e.clientY - r.top) / r.height, 0, 1) * (M - 1)); if (v !== at0) { at0 = v; go(); } };
  canvas.addEventListener("pointermove", pick); canvas.addEventListener("pointerdown", pick);
  hover(p.svg, (x, y) => { const k = nearestTo(p.f, order, x, y, 30); if (k !== null && order[at0] !== k) { at0 = order.indexOf(k); go(); } }, () => {});
  draw(); go(); new MutationObserver(() => { draw(); p.redraw(); }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
}

function average(box, alt) {
  const tools = make("div", box, "tools"); let show = "gap"; const d12 = density(FIRST), d15 = density(LATER), s = DATA.average;
  const [a, b] = halves(box, ["Where the water is", "Is it chance? 1,000 shuffles of the stations"]);
  const p = plot(a, alt, (W) => { const f = sheet(W, 300), c = show === "gap" ? both() : ramp("paper", "f4"), v = show === "gap" ? (x, y) => (d15(x, y) - d12(x, y)) / 0.09 : show === "a" ? (x, y) => d12(x, y) / 0.27 : (x, y) => d15(x, y) / 0.27; return [300, f.s + tiles(f, W, 300, v, c, every)]; });
  plot(b, "The distance between the two years is far to the right of all shuffled ones", (W) => { const bins = new Array(37).fill(0); for (const v of s.shuffled) bins[Math.min(36, Math.floor(v / 0.001))]++; const f = frame(W, 300, [0, 0.037], [0, 1.25 * Math.max(...bins)], { yticks: [], left: 10, xticks: [0, 0.01, 0.02, 0.03].map((v) => [v, num(v, 2)]), x: "squared distance between two groups of stations", y: "shuffles" }); let q = f.s; bins.forEach((n, i) => { if (n) q += `<rect x="${f.X(i * 0.001).toFixed(1)}" width="${(f.X(0.001) - f.X(0) - 1).toFixed(1)}" y="${f.Y(n).toFixed(1)}" height="${(f.Y(0) - f.Y(n)).toFixed(1)}" fill="var(--muted)"/>`; }); return [300, q + plumb(f.X(s.gap), f.T + 24, 300 - f.B, "f1", 'stroke-width="3"') + text(f.X(s.gap) + 6, f.T + 14, "2012 against 2015", "end") + plumb(f.X(s.halves), f.T + 24, 300 - f.B, "f4", 'stroke-width="3"') + text(f.X(s.halves) + 8, f.T + 34, "two halves of 2012", "start")]; });
  key(box, [["f1", "more of this water in 2015"], ["f4", "less (or, for one year, much of it)"]]); const out = quiet(box);
  choose(tools, [["gap", "2015 minus 2012"], ["a", "2012"], ["b", "2015"]], "gap", (k) => { show = k; p.redraw(); say(out, k === "gap" ? "The difference of two averages. " : `The mean similarity to the bottles of ${k === "a" ? 2012 : 2015}. `, "Its squared size is ", [num(s.gap, 3)], `, and the largest of 5,000 shuffles has ${num(s.largest, 3)}.`); })(); watch(p);
}

function solve(box, alt) {
  const tools = make("div", box, "tools"); let part = HIDDEN, near = null; const guess = {}, all = (r) => (guess[r === HIDDEN] ??= r.map((i) => nitrate(A1[i], B1[i])));
  const [a, b] = halves(box, ["Nitrate for every kind of water", "Predicted against measured"]);
  const p = plot(a, alt, (W) => { const f = sheet(W, 310), c = ramp("rule", "f3"); let s = f.s + tiles(f, W, 310, (x, y) => nitrate(x, y) / 35, c, MINE); for (const i of part) s += speck(f, i, c(No[i] / 35), 2.6, 1, 'stroke="var(--ink)" stroke-width="0.6"'); if (near !== null) s += speck(f, part[near], "none", 7, 1, 'stroke="var(--f1)" stroke-width="2.5"'); return [310, s]; });
  const q = plot(b, "Predicted nitrate against measured nitrate, close to the diagonal", (W) => { const f = (q.f = frame(W, 310, [-2, 41], [-2, 41], { yticks: [0, 10, 20, 30, 40], xticks: [0, 10, 20, 30, 40].map((v) => [v, v]), x: "measured, µmol/kg", y: "predicted, µmol/kg" })), g = all(part); let s = f.s + line(path([f.X(0), f.X(40)], [f.Y(0), f.Y(40)]), "muted", 1.2); part.forEach((i, n) => { s += dot(f.X(No[i]), f.Y(clamp(g[n], -2, 41)), "f4", n === near ? 6 : 2.6); }); return [310, s]; });
  legend(box, "no nitrate", "35 µmol/kg", "rule", "f3"); const out = quiet(box);
  const go = () => { p.redraw(); q.redraw(); const g = all(part), e = Math.sqrt(part.reduce((t, i, n) => t + (g[n] - No[i]) ** 2, 0) / part.length); near === null ? say(out, part === HIDDEN ? "Stations of 2012 that the matrix has not seen: " : "The same weights, three years later: ", "typical error ", [`${num(e, 2)} µmol/kg`], ` over ${count(part.length)} bottles.`) : say(out, `A bottle from ${num(Dp[part[near]], 0)} m with ${num(Tn[part[near]], 1)} °C: predicted `, [num(g[near], 1)], ", measured ", [`${num(No[part[near]], 1)} µmol/kg`], "."); };
  hover(q.svg, (x, y) => { let r = 16, k = null; const g = all(part); part.forEach((i, n) => { const e = Math.hypot(q.f.X(No[i]) - x, q.f.Y(g[n]) - y); if (e < r) { r = e; k = n; } }); if (k !== near) { near = k; go(); } }, () => { near = null; go(); });
  choose(tools, [["a", "Hidden stations, 2012"], ["b", "All of 2015"]], "a", (k) => { part = k === "a" ? HIDDEN : LATER; near = null; go(); })(); watch(p);
}

function decompose(box, alt) {
  const tools = make("div", box, "tools"), which = slider(tools, "Component", 1, 8, 1, 1, (v) => `${v}`), U = DATA.parts.map((s) => short(s, 1000));
  const [a, b] = halves(box, ["The component on the bottles", "Share of each component, and how much of it the solve keeps"]);
  const p = plot(a, alt, (W) => { const f = sheet(W, 310), c = both(), u = U[which.value - 1]; let s = f.s; MINE.forEach((i, n) => { s += speck(f, i, c(u[n] / 2.2), 3.2); }); return [310, s]; });
  const q = plot(b, "The share of the eigenvalues falls from 35 percent; the solve keeps nearly all of the first twenty and nothing after about forty", (W) => { const f = frame(W, 310, [0, 61], [0, 1.02], { yticks: [0, 0.5, 1], digits: 1, xticks: [1, 20, 40, 60].map((v) => [v, v]), x: "component", y: "share" }); let s = f.s; DATA.share.forEach((v, j) => { s += `<rect x="${(f.X(j + 1) - W / 160).toFixed(1)}" width="${(W / 80).toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${j + 1 === which.value ? "ink" : "f2"})"/>`; }); return [310, s + line(path(DATA.kept.map((_, j) => f.X(j + 1)), DATA.kept.map((v) => f.Y(v))), "f3", 2)]; });
  key(box, [["f2", "share of the matrix"], ["f3", "kept by the solve"], ["f1", "component above zero"], ["f4", "below zero"]]); const out = quiet(box);
  const go = () => { which.put(); p.redraw(); q.redraw(); const j = which.value - 1; say(out, `Component ${j + 1} holds `, [`${num(100 * DATA.share[j], 0)} %`], " of the matrix. Its correlation with nitrate, which it has never seen, is ", [num(DATA.corr[j], 2)], ". Without it the solve would explain ", [`${num(100 * DATA.adds[j], 1)} %`], " less of the nitrate."); };
  which.input.oninput = go; go(); watch(p);
}

function differentiate(box, alt) {
  const tools = make("div", box, "tools"); let k = 0, at0 = null, f0;
  const [a, b] = halves(box, ["How nitrate changes", "Both slopes, by temperature of the water"]);
  const p = plot(a, alt, (W) => { const f = (f0 = sheet(W, 310)), c = both(); return [310, f.s + tiles(f, W, 310, (x, y) => slope(x, y)[k] / 5, c, MINE) + (at0 ? `<circle cx="${f.X(at0[0]).toFixed(1)}" cy="${f.Y(at0[1]).toFixed(1)}" r="6" fill="none" stroke="var(--ink)" stroke-width="2"/>` : "")]; });
  plot(b, "Bars of the mean slope in five bands of temperature. Below 15 degrees nitrate falls by 2 to 3 for one degree and rises by 1 to 2 for 0.1 of salinity. Above 15 degrees both are zero", (W) => { const f = frame(W, 310, [0, 5], [-3.6, 3.6], { yticks: [-3, -2, -1, 0, 1, 2, 3], xticks: DATA.bands.map((r, i) => [i + 0.5, W < 330 ? `${r.low}` : `${r.low} to ${r.high}`]), x: W < 330 ? "from, °C" : "temperature of the water, °C", y: "µmol/kg" }); let s = f.s; DATA.bands.forEach((r, i) => { [[r.warm, "f1", 0.14], [r.salt, "f2", 0.52]].forEach(([v, c, o]) => { const y0 = f.Y(0), y1 = f.Y(v), w = (f.X(1) - f.X(0)) * 0.34; s += `<rect x="${f.X(i + o).toFixed(1)}" width="${w.toFixed(1)}" y="${Math.min(y0, y1).toFixed(1)}" height="${Math.max(1, Math.abs(y1 - y0)).toFixed(1)}" fill="var(--${c})"/>`; }); }); return [310, s]; });
  legend(box, "−5 µmol/kg", "+5, on the left", "f4", "f1", "rule"); key(box, [["f1", "for 1 °C more (bars)"], ["f2", "for 0.1 more salinity (bars)"]]); const out = quiet(box);
  const go = () => { p.redraw(); if (!at0) return say(out, "Point at the picture on the left to read both slopes."); const g = slope(...std(...at0)); say(out, `Water with ${num(at0[1], 1)} °C and salinity ${num(at0[0], 2)}: one degree warmer means `, [`${num(g[0], 1)} µmol/kg`], ", and 0.1 more salinity ", [`${num(g[1], 1)}`], "."); };
  choose(tools, [["t", "with temperature"], ["s", "with salinity"]], "t", (v) => { k = +(v === "s"); go(); })();
  hover(p.svg, (x, y) => { const s = f0.back(x), t = f0.up(y), ok = density(MINE)(...std(s, t)) >= 0.02; at0 = ok ? [s, t] : null; go(); }, () => { at0 = null; go(); }); watch(p);
}

const FIGURES = { bottles, matrix, average, solve, decompose, differentiate };
