// ---- 77 Novembers as coarse maps, their dot products, and the rain of 76 winters
const YEAR = DATA.year, RAIN = DATA.rain, N = RAIN.length, ALL = YEAR.length, BLOCK = unpack(DATA.block, Int16Array), P = DATA.blocks, MAPS = unpack(DATA.maps, Int8Array), GRAM = Array.from(unpack(DATA.K, Int16Array), (v) => v / 1e4);
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length, MIDDLE = mean(RAIN), winter = (n) => `${YEAR[n]}/${String((YEAR[n] + 1) % 100).padStart(2, "0")}`, product = (a, b) => GRAM[a * ALL + b], cellOf = (n, i) => MAPS[n * P + BLOCK[i]] * DATA.step;
const AVERAGE = range(0, P - 1, 1).map((p) => { let s = 0; for (let n = 0; n < N; n++) s += MAPS[n * P + p]; return (s / N) * DATA.step; });
// the solve with one weight for each of the first n winters, and the guess for another November from similarities
function solveWinters(ridge, n = N) {
  const rows = range(0, n - 1, 1), mid = rows.map((a) => mean(rows.map((b) => product(a, b)))), all = mean(mid), y = RAIN.slice(0, n), top = mean(y);
  const K = rows.map((a) => rows.map((b) => product(a, b) - mid[a] - mid[b] + all)), alpha = solveWith(cholesky(plusRidge(K, ridge)), y.map((v) => v - top));
  const alike = (q) => { const k = rows.map((b) => product(q, b)), m = mean(k); return k.map((v, b) => v - m - mid[b] + all); };
  return { alpha, mean: top, alike, guess: (q) => top + dotted(alpha, alike(q)) };
}
const years = (by) => range(1950, 2020, by).map((v) => [v, `${v}`]), RIDGE = [-2, 2, 0.1, Math.log10(DATA.ridge), (v) => `${num(10 ** v, 10 ** v < 0.095 ? 3 : 2)} °C²`];
const bars = (f, v, colour, x = YEAR, wide = 0.62) => v.map((q, n) => { const a = f.Y(0), b = f.Y(q), w = (f.X(1) - f.X(0)) * wide; return `<rect x="${(f.X(x[n]) - w / 2).toFixed(1)}" y="${Math.min(a, b).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(0.8, Math.abs(a - b)).toFixed(1)}" fill="var(--${colour(q, n)})"/>`; }).join("");
const nearest = (f, x, last = N - 1) => clamp(Math.round(f.back(x)) - YEAR[0], 0, last);

// ---- the data: pick a winter, see the sea before it
function rain(box, alt) {
  let n = YEAR.indexOf(1997), f; const m = worldMap(box, alt, (i) => cellOf(n, i)); heat(box, 3);
  const p = plot(box, "The rain of each winter in Florida, as bars. Point at one to see the sea before it", (W) => { f = frame(W, 190, [1948.6, 2027.4], [0, 560], { yticks: [0, 200, 400], xticks: years(W < 420 ? 20 : 10), x: "year of the November", y: "rain from December to February, mm" }); return [190, f.s + bars(f, RAIN, (_, q) => (q === n ? "f1" : "f4")) + level(f, W, MIDDLE) + (n === N ? plumb(f.X(YEAR[N]), f.T, f.Y(0), "f1") : "")]; }), out = quiet(box);
  const go = () => { p.redraw(); m.redraw(); say(out, `November ${YEAR[n]}: the middle of the Pacific was `, [`${num(Math.abs(DATA.warm[n]), 1)} °C ${DATA.warm[n] < 0 ? "colder" : "warmer"}`], " than normal. ", ...(n === N ? ["The winter after it is not over yet."] : ["The winter after it brought ", [`${num(RAIN[n], 0)} mm`], ` to Florida, ${num(Math.abs(RAIN[n] - MIDDLE), 0)} ${RAIN[n] < MIDDLE ? "less" : "more"} than the mean.`])); };
  hover(p.svg, (x) => { const q = nearest(f, x, N); if (q !== n) { n = q; go(); } }, () => {}); go();
}

// ---- the weight of each cell, winter by winter
function weights(box, alt) {
  const tools = make("div", box, "tools"), many = slider(tools, "Winters in the sum", 1, N, 1, N, (v) => `${v} of ${N}`), ridge = slider(tools, "Ridge", ...RIDGE), s = {};
  let G = new Float64Array(P), top = 1; const m = worldMap(box, alt, (i) => (3 * G[BLOCK[i]]) / top); const bar = make("div", box); heat(bar, 3); const spans = bar.querySelectorAll("span"), ends = [spans[0], spans[2]], out = quiet(box);
  const at_ = (list) => { const g = new Float64Array(P); for (const n of list) for (let p = 0; p < P; p++) g[p] += s.alpha[n] * (MAPS[n * P + p] * DATA.step - AVERAGE[p]); return g; };
  const solve = () => { Object.assign(s, solveWinters(10 ** ridge.value)); s.order = range(0, N - 1, 1).sort((a, b) => Math.abs(s.alpha[b]) - Math.abs(s.alpha[a])); s.whole = at_(s.order); top = [...s.whole].map(Math.abs).sort((a, b) => a - b)[Math.floor(0.99 * P)]; };
  const go = () => { G = at_(s.order.slice(0, many.value)); m.redraw(); ends.forEach((e, k) => (e.textContent = `${"−+"[k]}${num(top / 100, 1)} mm`)); const last = s.order[many.value - 1], a = s.alpha[last]; say(out, "Last one added: ", [`November ${YEAR[last]}`], `, with the weight ${num(a, 0)} mm/°C². The largest difference to the full map is `, [`${num(Math.max(...G.map((v, p) => Math.abs(v - s.whole[p]))) / 100, 1)} mm`], ", for 1 °C on 1 % of the sea."); };
  many.input.oninput = () => { many.put(); go(); }; ridge.input.oninput = () => { ridge.put(); solve(); go(); }; solve(); go();
}

// ---- the weights of the winters are what is left over
function leftover(box, alt) {
  const tools = make("div", box, "tools"), ridge = slider(tools, "Ridge", ...RIDGE); let s, n = YEAR.indexOf(1997), f;
  const [a, b] = [make("div", box), make("div", box)]; make("b", a, "", "Rain, and the fit"); make("b", b, "", "The weight of each winter");
  const x = [1948.6, 2027.4], p = plot(a, alt, (W) => { f = frame(W, 190, x, [0, 560], { yticks: [0, 200, 400], xticks: years(W < 420 ? 20 : 10), x: " ", y: "mm" }); const g = RAIN.map((v, q) => v - 10 ** ridge.value * s.alpha[q]); return [190, f.s + RAIN.map((v, q) => plumb(f.X(YEAR[q]), f.Y(v), f.Y(g[q]), v > g[q] ? "f4" : "f1", `stroke-width="${q === n ? 4 : 2}"`) + dot(f.X(YEAR[q]), f.Y(v), "ink", q === n ? 5 : 2.8)).join("") + line(path(YEAR.slice(0, N).map(f.X), g.map(f.Y)), "muted", 1.2)]; });
  const q = plot(b, "The weight of each winter as a bar, up if the winter was wetter than the fit", (W) => { const top = 1.1 * Math.max(...s.alpha.map(Math.abs)), step = Number((top / 2).toPrecision(1)), g = frame(W, 170, x, [-top, top], { yticks: [-step, 0, step], digits: step < 1 ? 2 : 0, xticks: years(W < 420 ? 20 : 10), x: "year of the November", y: "mm/°C²" }); return [170, g.s + bars(g, s.alpha, (v, k) => (k === n ? "ink" : v < 0 ? "f1" : "f4"))]; });
  key(box, [["ink", "rain", "dot"], ["muted", "fit"], ["f4", "wetter than the fit"], ["f1", "drier"]]); const out = quiet(box);
  const go = () => { s = solveWinters(10 ** ridge.value); show(); }, show = () => { p.redraw(); q.redraw(); const v = s.alpha[n], w = 10 ** ridge.value; say(out, `Winter ${winter(n)}: the weight is `, [`${num(v, Math.abs(v) < 10 ? 1 : 0)} mm/°C²`], `. Times the ridge this is ${num(v * w, 0)} mm, and the fit is ${num(Math.abs(v * w), 0)} mm ${v < 0 ? "above" : "below"} the rain.`); };
  for (const c of [p, q]) hover(c.svg, (e) => { const k = nearest(f, e); if (k !== n) { n = k; show(); } }, () => {}); ridge.input.oninput = () => { ridge.put(); go(); }; go();
}

// ---- seconds
function clock(box, alt) {
  const C = DATA.clock, log = Math.log10, tens = [[-4, "0.1 ms"], [-2, "10 ms"], [0, "1 s"]];
  halves(box, ["76 winters, more and more cells", "6 columns, more and more rows"]).forEach((side, k) => {
    const x = (k ? C.rows : C.cells).map(log), T = k ? C.tall : C.wide;
    plot(side, k ? "With six columns, the weights per row get slow with many rows" : alt, (W) => { const f = frame(W, 250, [0.4, 4.2], [-4.7, 1.3], { left: 52, yticks: [], xticks: [[1, "10"], [2, "100"], [3, "1,000"], [4, "10,000"]], x: k ? "rows" : "cells of each map", y: " " }); return [250, f.s + tens.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("") + (k ? plumb(f.X(log(6)), f.T, 250 - f.B) + text(f.X(log(6)) + 5, f.T + 10, "rows = columns", "start") : plumb(f.X(log(76)), f.T, 250 - f.B) + text(f.X(log(76)) + 5, f.T + 10, "cells = winters", "start")) + ["f2", "f4"].map((c, j) => line(path(x.map(f.X), T.map((t) => f.Y(log(t[j])))), c, 2.2) + x.map((v, i) => dot(f.X(v), f.Y(log(T[i][j])), c, 3)).join("")).join("")]; });
  });
  key(box, [["f2", "a weight per column"], ["f4", "a weight per row"]]);
}

// ---- one set of eigenvalues, a map and a series for each
function patterns(box, alt) {
  const maps = DATA.patterns.map((s) => Array.from(unpack(s, Int16Array), (v) => v / 100)), total = DATA.values.reduce((a, b) => a + b, 0), tools = make("div", box, "tools"); let j = 0;
  const m = worldMap(box, alt, (i) => maps[j][i], { top: 1 }); heat(box, 1);
  const p = plot(box, "The series of the pattern, one number for each winter", (W) => { const f = frame(W, 170, [1948.6, 2027.4], [-0.45, 0.45], { yticks: [-0.4, 0, 0.4], digits: 1, xticks: years(W < 420 ? 20 : 10), x: "year of the November", y: "weight of the pattern" }); return [170, f.s + bars(f, DATA.series[j], (v) => (v < 0 ? "f4" : "f1"))]; }), out = quiet(box);
  const like = () => { const u = DATA.series[j], c = mean(u); let a = 0, b = 0, d = 0; u.forEach((v, n) => { a += (v - c) * (RAIN[n] - MIDDLE); b += (v - c) ** 2; d += (RAIN[n] - MIDDLE) ** 2; }); return a / Math.sqrt(b * d); };
  choose(tools, range(0, 5, 1).map((k) => [`${k}`, `No. ${k + 1}`]), "0", (k) => { j = +k; m.redraw(); p.redraw(); const g = DATA.values[j]; say(out, `Pattern ${j + 1}: eigenvalue ${num(g, 2)} °C², `, [`${num((100 * g) / total, 0)} %`], " of the total. Correlation of its series with the rain: ", [num(like(), 2)], ". The fit keeps ", [`${num((100 * g) / (g + DATA.ridge), 0)} %`], " of it."); })();
}

// ---- a forecast: each old winter votes
function similar(box, alt) {
  const tools = make("div", box, "tools"), first = YEAR.indexOf(DATA.forward[0].year), pick = slider(tools, "November", first, N, 1, N, (v) => `${YEAR[v]}`), ridgeOf = (n) => (n === N ? DATA.ridge : DATA.forward[n - first].ridge); let part = [], n = N, k = [], f, g, near = null;
  const x = [1948.6, 2027.4], [a, b] = [make("div", box), make("div", box)]; make("b", a, "", "How alike was each older November?"); make("b", b, "", "Its vote: how alike it was, times its weight");
  const p = plot(a, alt, (W) => { const top = 1.1 * Math.max(...k.map(Math.abs)), step = Number((top / 2).toPrecision(1)); f = frame(W, 160, x, [-top, top], { yticks: [-step, 0, step], digits: step < 0.1 ? 2 : 1, xticks: years(W < 420 ? 20 : 10), x: " ", y: "°C²" }); return [160, f.s + bars(f, k, (v, i) => (i === near ? "ink" : v < 0 ? "f1" : "f4")) + plumb(f.X(YEAR[n]), f.T, 126, "ink")]; });
  const q = plot(b, "The vote of each older winter in mm", (W) => { const top = 1.1 * Math.max(...part.map(Math.abs)), step = Number((top / 2).toPrecision(1)); g = frame(W, 160, x, [-top, top], { yticks: [-step, 0, step], xticks: years(W < 420 ? 20 : 10), x: "year of the November", y: "mm" }); return [160, g.s + bars(g, part, (v, i) => (i === near ? "ink" : v < 0 ? "f1" : "f4")) + plumb(g.X(YEAR[n]), g.T, 126, "ink")]; }), out = quiet(box); let s;
  const show = () => { p.redraw(); q.redraw(); if (near !== null && near < n) return say(out, `November ${YEAR[near]}: similarity ${num(k[near], 2)} °C², times the weight ${num(s.alpha[near], 0)} mm/°C², gives `, [`${num(part[near], 0)} mm`], "."); say(out, `The mean of the ${n} winters before is ${num(s.mean, 0)} mm, and the votes add ${num(part.reduce((u, v) => u + v, 0), 0)}. Forecast for ${winter(n)}: `, [`${num(s.mean + dotted(s.alpha, k), 0)} mm`], n === N ? ". We don't know the rain yet." : `. It was ${num(RAIN[n], 0)} mm.`); };
  const go = () => { n = pick.value; near = null; s = solveWinters(ridgeOf(n), n); k = s.alike(n); part = k.map((v, i) => v * s.alpha[i]); show(); };
  pick.input.oninput = () => { pick.put(); go(); }; for (const c of [p, q]) hover(c.svg, (e) => { near = nearest(f, e, n - 1); show(); }, () => { near = null; show(); }); go();
}

// ---- the test
function ahead(box, alt) {
  const F = DATA.forward, WHO = { map: ["f4", "all cells"], nino: ["f1", "the middle of the Pacific"], mean: ["muted", "the mean of the winters before"] }, tools = make("div", box, "tools"); let id = "map", near = null, f;
  const p = plot(box, alt, (W) => { f = frame(W, 270, [1989, 2027], [0, 560], { yticks: [0, 200, 400], xticks: range(1990, 2025, W < 420 ? 10 : 5).map((v) => [v, `${v}`]), x: "year of the November", y: "rain from December to February, mm" }); const c = WHO[id][0]; return [270, f.s + F.map((r) => plumb(f.X(r.year), f.Y(r.rain), f.Y(r[id]), c, 'stroke-width="1.6" opacity=".6"')).join("") + F.map((r) => dot(f.X(r.year), f.Y(r[id]), c, r.year === near ? 6 : 4) + dot(f.X(r.year), f.Y(r.rain), "ink", r.year === near ? 5 : 3)).join("") + (id === "mean" ? "" : `<circle cx="${f.X(DATA.next.year)}" cy="${f.Y(DATA.next[id])}" r="4.5" fill="var(--paper)" stroke="var(--${c})" stroke-width="2"/>`)]; });
  key(box, [["ink", "rain", "dot"], ...Object.values(WHO).map(([c, w]) => [c, w, "dot"])]); const out = quiet(box), off = (k) => Math.sqrt(mean(F.map((r) => (r[k] - r.rain) ** 2)));
  const tell = () => { p.redraw(); const r = F.find((q) => q.year === near); r ? say(out, `Winter ${winter(YEAR.indexOf(near))}: ${num(r.rain, 0)} mm. Forecast from `, [`all cells ${num(r.map, 0)}, the middle of the Pacific ${num(r.nino, 0)}, the mean ${num(r.mean, 0)}`], ".") : say(out, `${F.length} winters, error of the forecast from ${WHO[id][1]}: `, [`${num(off(id), 0)} mm`], id === "mean" ? "." : `. The open circle is the winter ${winter(N)}: ${num(DATA.next[id], 0)} mm.`); };
  hover(p.svg, (x) => { near = Math.round(f.back(x)); tell(); }, () => { near = null; tell(); }); choose(tools, Object.entries(WHO).map(([k, [, w]]) => [k, w[0].toUpperCase() + w.slice(1)]), id, (k) => { id = k; tell(); })();
}

const FIGURES = { rain, weights, leftover, clock, patterns, similar, ahead };
