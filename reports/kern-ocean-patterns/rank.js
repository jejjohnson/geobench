const NAME = { rbf: "RBF", matern32: "Matérn 3/2", matern12: "Matérn 1/2" }, TONE = { rbf: "f4", matern32: "f1", matern12: "f2" }, TITLE = Object.entries(NAME).map(([k, w]) => [TONE[k], w]), M = DATA.kernels, VAR = DATA.noise ** 2, KINDS = Object.keys(NAME), cells = (s) => Array.from(unpack(s, Int16Array), (v) => v / 1000);
for (const k of KINDS) for (const n in M[k].values) M[k].values[n] = cells(M[k].values[n]);   // powers of ten
const grid10 = (f, W, marks) => marks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join(""), COUNT = [[1, "10"], [2, "100"], [3, "1,000"]], log = Math.log10;

// ---- three kernels, one map
function maps(box, alt) {
  const G = Object.fromEntries(Object.entries(DATA.maps).map(([k, v]) => [k, Array.from(unpack(v, Int16Array), (q) => q / 100)])), tools = make("div", box, "tools"); let id = "rbf";
  const show = () => (id === "truth" ? WARM : G[id]), m = worldMap(box, alt, (i) => show()[i]); heat(box, 3); const out = quiet(box);
  choose(tools, [...Object.entries(NAME), ["truth", "The true map"]], id, (k) => { id = k; m.redraw(); if (k === "truth") return say(out, "December 2015, without noise."); const n = M[k].held.at(-1); say(out, `${NAME[k]}: error `, [`${num(offMap(show()), 2)} °C`], ", and it holds ", [`${num(n, 0)} patterns`], "."); })();
}

// ---- how fast the eigenvalues fall
function fall(box, alt) {
  const COUNTS = Object.keys(M.rbf.values), tools = make("div", box, "tools"), S = slider(tools, "Noise of a reading", 0.05, 2, 0.05, 0.5, (v) => `${num(v, 2)} °C`); let n = COUNTS.at(-1);
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [0, 3.5], [-4, 3.2], { left: 52, yticks: [], xticks: [[0, "1"], ...COUNT], x: "number of the pattern, largest first", y: "eigenvalue, °C²" }); return [300, f.s + grid10(f, W, [[2, "100"], [0, "1"], [-2, "0.01"], [-4, "0.0001"]]) + inside(f, W, 300, KINDS.map((k) => { const v = M[k].values[n]; return line(path(v.map((_, i) => f.X(log(i + 1))), v.map((q) => f.Y(Math.max(q, -5)))), TONE[k], 2.2); }).join("")) + level(f, W, log(S.value ** 2)) + text(W - f.R - 4, f.Y(log(S.value ** 2)) - 6, "noise", "end")]; });
  key(box, TITLE); const out = quiet(box), go = () => { p.redraw(); const h = (k) => M[k].values[n].reduce((s, v) => s + 10 ** v / (10 ** v + S.value ** 2), 0); say(out, `Of ${num(+n, 0)} patterns, the kernels hold `, [KINDS.map((k) => `${NAME[k]} ${num(h(k), 0)}`).join(", ")], "."); };
  S.input.oninput = () => { S.put(); go(); }; choose(tools, COUNTS.map((c) => [c, `${num(+c, 0)} readings`]), n, (c) => { n = c; go(); })();
}

// ---- one pattern as a map
function pattern(box, alt) {
  const P = DATA.patterns.map((v) => Array.from(unpack(v, Int16Array), (q) => q / 100)), v = M.matern32.values[3000], tools = make("div", box, "tools"); let j = 0;
  const m = worldMap(box, alt, (i) => P[j][i], { top: 2.5 }); const out = quiet(box);
  choose(tools, DATA.shown.map((n, i) => [`${i}`, `No. ${n}`]), "0", (k) => { j = +k; m.redraw(); const g = 10 ** v[DATA.shown[j] - 1]; say(out, `Pattern ${DATA.shown[j]}: eigenvalue ${num(g, g < 10 ? 1 : 0)} °C². With a noise of ${num(DATA.noise, 1)} °C, the fit keeps `, [`${num((100 * g) / (g + VAR), 0)} %`], " of it."); })();
}

// ---- more readings
function grow(box, alt) {
  const x = DATA.counts.map(log), [a, b] = halves(box, ["Patterns that it holds", "Error of the map, °C"]);
  plot(a, alt, (W) => { const f = frame(W, 250, [1.9, 3.6], [1.4, 3.6], { left: 46, yticks: [], xticks: COUNT.slice(1), x: "readings", y: " " }); return [250, f.s + grid10(f, W, COUNT.slice(1)) + line(path([1.9, 3.6].map(f.X), [1.9, 3.6].map(f.Y)), "muted", 1.4, 'stroke-dasharray="4 3"') + KINDS.map((k) => line(path(x.map(f.X), M[k].held.map((v) => f.Y(log(v)))), TONE[k], 2.2) + x.map((q, i) => dot(f.X(q), f.Y(log(M[k].held[i])), TONE[k], 3)).join("")).join("")]; });
  plot(b, "The error of the map falls in the same way for all three kernels", (W) => { const f = frame(W, 250, [1.9, 3.6], [0, 0.6], { left: 40, yticks: [0, 0.2, 0.4, 0.6], digits: 1, xticks: COUNT.slice(1), x: "readings", y: " " }); return [250, f.s + KINDS.map((k) => line(path(x.map(f.X), M[k].error.map(f.Y)), TONE[k], 2.2) + x.map((q, i) => dot(f.X(q), f.Y(M[k].error[i]), TONE[k], 3)).join("")).join("")]; });
  key(box, [...TITLE, ["muted", "as many patterns as readings", "dash"]]);
}

// ---- fewer patterns, fewer places, fewer readings
function less(box, alt) {
  const HOW = { patterns: ["f3", "the largest patterns, all readings"], places: ["f4", "bumps at some of the places, all readings"], readings: ["muted", "only some of the readings"] }, x = DATA.keep.map(log), tools = make("div", box, "tools"); let id = "matern32";
  const p = plot(box, alt, (W) => { const L = M[id].less, h = log(M[id].held.at(-1)), f = frame(W, 290, [0.95, 3.35], [0, 0.75], { left: 44, yticks: [0, 0.2, 0.4, 0.6], digits: 1, xticks: COUNT, x: "how many we keep", y: "error of the map, °C" }); return [290, f.s + level(f, W, L.all) + plumb(f.X(h), f.T, 290 - f.B, "ink") + text(f.X(h) - 6, f.T + 12, "patterns that it holds", "end") + Object.entries(HOW).map(([k, [c]]) => line(path(x.map(f.X), L[k].map(f.Y)), c, 2.2) + x.map((q, i) => dot(f.X(q), f.Y(L[k][i]), c, 3)).join("")).join("")]; });
  key(box, [...Object.values(HOW), ["ink", "everything", "dash"]]); const out = quiet(box);
  choose(tools, Object.entries(NAME), id, (k) => { id = k; p.redraw(); const L = M[k].less, i = DATA.keep.indexOf(300); say(out, `${NAME[k]}, everything: ${num(L.all, 2)} °C. With 300: `, [`patterns ${num(L.patterns[i], 2)}, places ${num(L.places[i], 2)}, readings ${num(L.readings[i], 2)}`], "."); })();
}

const FIGURES = { maps, fall, pattern, grow, less };
