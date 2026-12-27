// ---- the tropical Pacific from 120° E to 70° W and from 20° S to 20° N: the sea on cells of 2 degrees, the rain on 2.5
const GRID = { sea: { cols: 86, rows: 21, at: Array.from(unpack(DATA.sea_cells, Int16Array)) }, rain: { cols: 68, rows: 16 } }, NEW = DATA.learn + DATA.choose, monthOf = (i) => `${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][i % 12]} ${DATA.first + Math.floor(i / 12)}`;
GRID.rain.at = Array.from({ length: GRID.rain.cols * GRID.rain.rows }, (_, i) => i);
function ocean(parent, alt, kind, value, words) {   // `value(i)` between −1 (blue) and 1 (orange); rain is drawn blue for more
  const G = GRID[kind], head = make("div", parent, "", words), c = make("canvas", parent); head.style.marginTop = "0.5rem"; c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%"; const small = document.createElement("canvas"); small.width = G.cols; small.height = G.rows;
  const redraw = () => { const W = c.clientWidth; if (!W) return; const H = (W * 42) / 172, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), s = small.getContext("2d"), im = s.createImageData(G.cols, G.rows), land = mix(rgb("paper"), rgb("muted"), 0.35); c.width = W * d; c.height = H * d; c.style.height = `${H}px`; g.scale(d, d);
    for (let i = 0; i < G.cols * G.rows; i++) im.data.set([...land, 255], 4 * i);
    G.at.forEach((cell, i) => { const v = clamp(value(i), -1, 1) * (kind === "rain" ? -1 : 1), y = Math.floor(cell / G.cols); im.data.set([...mix(rgb("panel"), rgb(v < 0 ? "f4" : "f1"), Math.abs(v)), 255], 4 * ((G.rows - 1 - y) * G.cols + (cell % G.cols))); });
    s.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, W, H); g.fillStyle = `rgb(${rgb("ink")})`; g.font = "11px sans-serif"; g.textAlign = "center";
    for (const [lon, w] of [[140, "140° E"], [180, "180°"], [220, "140° W"], [260, "100° W"]]) g.fillText(w, ((lon - 119) / 172) * W, H - 4); };
  new ResizeObserver(redraw).observe(c); onTheme(redraw); return { redraw };
}
const bar = (box, a, b, flip) => scale(box, a, b, (t) => mix(rgb("panel"), rgb((t < 0.5) !== !!flip ? "f4" : "f1"), Math.abs(2 * t - 1)));

// ---- the two maps of a month
function months(box, alt) {
  const M = DATA.months, tools = make("div", box, "tools"); let k = "0", sea = [], rain = []; const load = () => { sea = Array.from(unpack(M[k].sea, Int8Array)); rain = Array.from(unpack(M[k].rain, Int8Array)); }; load();
  const a = ocean(box, alt, "sea", (i) => sea[i] / 20 / 4, "Sea temperature"); bar(box, "4 °C colder", "4 °C warmer"); const b = ocean(box, alt, "rain", (i) => rain[i] / 5 / 15, "Rain"); bar(box, "15 mm a day less", "15 mm more", true);
  choose(tools, M.map((m, i) => [`${i}`, monthOf(m.at)]), k, (v) => { k = v; load(); a.redraw(); b.redraw(); })();
}

// ---- the shared pairs
function pairs(box, alt) {
  const one = make("div", box, "tools"), two = make("div", box, "tools"); let kind = "linear", j = "0"; const D = () => DATA.pairs[kind], P = (i) => D().P[i][j], Q = (i) => D().Q[i][j];
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [-4, 4], [-5, 5], { yticks: [-4, -2, 0, 2, 4], xticks: [-4, -2, 0, 2, 4].map((v) => [v, num(v, 0)]), x: "score of the sea", y: "score of the rain" }), at = (i, c, r) => `<circle cx="${f.X(P(i)).toFixed(1)}" cy="${f.Y(Q(i)).toFixed(1)}" r="${r}" fill="var(--${c})" fill-opacity="0.75"/>`; return [300, f.s + inside(f, W, 300, D().P.map((_, i) => (i < DATA.learn ? at(i, "muted", 2.4) : i >= NEW ? at(i, "f1", 3.2) : "")).join(""))]; });
  key(box, [["muted", "years to learn, 1979 to 2004", "dot"], ["f1", "new years, 2012 to 2025", "dot"]]); const out = quiet(box);
  const a = ocean(box, "Map of the sea", "sea", (i) => D().sea[j][i], "The sea, when its score is high"); bar(box, "colder", "warmer"); const b = ocean(box, "Map of the rain", "rain", (i) => D().rain[j][i], "The rain, when its score is high"); bar(box, "less", "more", true);
  const go = () => { p.redraw(); a.redraw(); b.redraw(); say(out, "Correlation: ", [num(D().learn[j], 2)], " in the years to learn, ", [num(D().test[j], 2)], " in the new years."); };
  choose(one, [["linear", "Linear"], ["rbf", "RBF"]], kind, (v) => { kind = v; go(); })(); choose(two, [["0", "First pair"], ["1", "Second"], ["2", "Third"]], j, (v) => { j = v; go(); })();
}

// ---- the penalty, for the right years and the wrong ones
function penalty(box, alt) {
  const tools = make("div", box, "tools"), LINES = { right: ["f3", "right years, learned"], new: ["f1", "right years, new"], wrong: ["f3", ""], wrong_new: ["f1", ""] }; let kind = "linear"; const X = DATA.path.map((v) => Math.log10(v)), t = slider(tools, "Penalty", 0, X.length - 1, 1, 12, (i) => (X[i] > -3 ? num(10 ** X[i], X[i] > -1.2 ? 2 : 3) : `10^${num(X[i], 1)}`));
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [-8.2, 0.2], [-0.25, 1.08], { yticks: [0, 0.5, 1], digits: 1, xticks: [-8, -6, -4, -2, 0].map((v) => [v, v ? `10${{ 8: "⁻⁸", 6: "⁻⁶", 4: "⁻⁴", 2: "⁻²" }[-v]}` : "1"]), x: "penalty, as a share of the largest eigenvalue", y: "correlation of the first pair" }), D = DATA.pairs[kind].path, x = f.X(X[t.value]); return [300, f.s + `<line x1="${x}" x2="${x}" y1="${f.Y(1.08)}" y2="${f.Y(-0.25)}" stroke="var(--rule)" stroke-width="2"/>` + Object.entries(LINES).map(([k, [c]]) => line(path(X.map((v) => f.X(v)), D[k].map((v) => f.Y(v))), c, 2.4, k.startsWith("wrong") ? 'stroke-dasharray="6 4"' : "") + dot(x, f.Y(D[k][t.value]), c, 4)).join("")]; });
  key(box, [["f3", "learned years"], ["f1", "new years"], ["muted", "dashed: the rain of wrong years"]]); const out = quiet(box), go = () => { const D = DATA.pairs[kind].path, i = t.value; p.redraw(); say(out, "Right years: ", [num(D.right[i], 2)], " learned, ", [num(D.new[i], 2)], " new. Wrong years: ", [num(D.wrong[i], 2)], " learned, ", [num(D.wrong_new[i], 2)], " new."); };
  t.input.oninput = () => { t.put(); go(); }; choose(tools, [["linear", "Linear"], ["rbf", "RBF"]], kind, (v) => { kind = v; go(); })();
}

// ---- the sea as one number
function one(box, alt) {
  const tools = make("div", box, "tools"), D = DATA.one, N = DATA.nino, order = N.map((_, i) => i).sort((a, b) => N[a] - N[b]); let j = "1";
  const p = plot(box, alt, (W) => { const f = frame(W, 310, [-2.6, 3], [-5, 5], { yticks: [-4, -2, 0, 2, 4], xticks: [-2, -1, 0, 1, 2, 3].map((v) => [v, num(v, 0)]), x: "Niño 3.4: how much warmer the sea is, °C", y: "score" }); return [310, f.s + inside(f, W, 310, N.map((x, i) => (i < DATA.learn || i >= NEW ? `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(D.rbf.Q[i][j]).toFixed(1)}" r="${i < NEW ? 2.4 : 3.2}" fill="var(--${i < NEW ? "muted" : "f1"})" fill-opacity="0.75"/>` : "")).join("") + line(path(order.map((i) => f.X(N[i])), order.map((i) => f.Y(D.rbf.P[i][j]))), "f4", 3))]; });
  key(box, [["f4", "score of the sea"], ["muted", "score of the rain, years to learn", "dot"], ["f1", "new years", "dot"]]); const out = quiet(box);
  choose(tools, [["0", "First pair"], ["1", "Second pair"]], j, (v) => { j = v; p.redraw(); say(out, "Correlation in the new years: ", [num(D.rbf.test[j], 2)], j === "0" ? `. The linear kernel finds this pair too (${num(D.linear.test[0], 2)}).` : ". The linear kernel can't make a second pair from one number."); })();
}

const FIGURES = { months, pairs, penalty, one };
