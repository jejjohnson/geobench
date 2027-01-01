// ---- tutorial 24.6: the wind is wrong, so ask many winds
const D = DATA, S = D.shown, N = S.turns.length;

// ---- real: how wrong a weather model is
function real(box, alt) {
  const R = D.real, sp = unpack(R.speed, Int16Array), off = unpack(R.off, Int16Array), m = sp.length; let i = 3, f;
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [0, 12], [-185, 185], { yticks: [], left: 46, xticks: [0, 2, 4, 6, 8, 10, 12].map((v) => [v, String(v)]), x: "wind of the weather model, m/s", y: "angle between the plume and that wind" }); const r = R.rows[i], x = f.X(r.speeds[0]), w = f.X(Math.min(r.speeds[1], 12)) - x; let s = f.s + rules(f, W, [-180, -90, 0, 90, 180].map((v) => [v, `${num(v, 0)}°`])) + `<rect x="${x}" width="${w}" y="${f.Y(r.line)}" height="${f.Y(-r.line) - f.Y(r.line)}" fill="var(--f3)" opacity="0.28"/>`; for (let k = 0; k < m; k++) s += `<circle cx="${f.X(sp[k] / 100).toFixed(1)}" cy="${f.Y(off[k]).toFixed(1)}" r="1.7" fill="var(--f4)" opacity="0.55"/>`; return [H, s]; });
  key(box, [["f4", "a real plume", "dot"], ["f3", "two of three plumes lie in here", "band"]]); const out = quiet(box), go = () => { p.redraw(); const r = R.rows[i]; say(out, `Winds of ${r.speeds[0]} to ${r.speeds[1]} m/s, ${r.count} plumes: two of three point within `, [`${num(r.line, 0)}°`], ` of the model's wind, and ${pc(r.backwards, 0)} point backwards.`); };
  hover(p.svg, (x) => { const v = f.back(x), k = R.rows.findIndex((r) => v >= r.speeds[0] && v < r.speeds[1]); if (k >= 0) { i = k; go(); } }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.rows.length - 1); go(); }); go();
}

// ---- members: one plume for each wind
const M = S.turns.map((a, k) => plumeOf(S.place, a, S.winds[k]).map((v) => v * S.rate)), mean = M[0].map((_, i) => M.reduce((t, m) => t + m[i], 0) / N), spread = mean.map((v, i) => Math.sqrt(M.reduce((t, m) => t + (m[i] - v) ** 2, 0) / (N - 1)));
function members(box, alt) {
  const tools = make("div", box, "tools"), V = [opened(S.seen), null, mean, spread]; let w = 0, k = 0; const s = slider(tools, "Wind number", 1, N, 1, 1, (v) => `${v} of ${N}`), words = ["what we see", "one wind", `the mean of ${N}`, "how much they differ"];
  const value = (i) => (w === 1 ? M[k][i] : V[w][i]), go = square(box, alt, { value, full: 1500, over: () => pads() + around(S.place, "ink", 1.6) + (w === 1 ? breeze(S.turns[k]) : w === 0 ? breeze(S.told) : S.turns.map((a) => breeze(a)).join("")) }); key(box, [["f1", "gas", "dot"], ["ink", "the ring is the leak", "dot"]]); const out = quiet(box);
  const show = () => { s.put(); go(); say(out, ...[["The gas that the satellite sees. The arrow is the wind of the weather model. It is off by ", [`${num(Math.abs(S.off), 0)}°`], "."], [`Wind ${k + 1}: ${num(S.winds[k])} m/s towards the ${compass(S.turns[k])}. This is where the gas would be.`], ["Averaged over all winds, the gas is a fan. ", ["No single wind"], " makes such a picture."], ["Near the leak and along the fan the winds disagree most. There the model may be off by far more than the noise."]][w]); };
  s.input.oninput = () => { k = s.value - 1; if (w !== 1) buttons.children[1].click(); else show(); }; const buttons = (() => { pick(tools, words, 0, (i) => { w = i; show(); }); return tools.lastChild; })();
}

// ---- together: errors that come in groups
function together(box, alt) {
  const own = (i) => M.map((m) => m[i] - mean[i]); let at_ = D.cell, c; const calc = () => { const a = own(at_), sa = Math.hypot(...a) + 1e-6; c = Float32Array.from(mean, (_, i) => { if (spread[i] < 5) return 0; const b = own(i); let t = 0; for (let k = 0; k < N; k++) t += a[k] * b[k]; return t / sa / Math.hypot(...b); }); }; calc();
  const go = square(box, alt, { value: (i) => c[i], full: 1, over: () => around(S.place, "ink", 1.6) + around(cellAt(Math.floor(at_ / CELLS), at_ % CELLS), "f3", 1.1) + S.turns.map((a) => breeze(a)).join(""), point: (_, i) => { if (spread[i] < 5) return; at_ = i; calc(); go(); tell(); } }); key(box, [["f1", "too much gas here when there is too much in the green ring", "dot"], ["f4", "too little here then", "dot"], ["f3", "the cell that you tapped", "dot"]]); const out = quiet(box);
  const tell = () => { const k = c.reduce((a, v) => a + (v > 0.5), 0); say(out, `When the model puts too much gas into this cell, it also does so in `, [`${k - 1} others`], ", and too little in the blue ones. Noise doesn't do that."); }; go(); tell();
}

// ---- ways
function ways(box, alt) {
  views(box, ["right site", "its bar holds", "by the error of the wind"], 0, [
    (h) => bars(h, alt, () => D.right, { top: 1, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: the right site is named for `, [pc(r.value, 0)], ` of ${D.pictures} leaks.`] }),
    (h) => bars(h, "How often a bar that promises 80 % holds the rate of the leaking site", () => D.held, { top: 1, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: a bar that promises 80 % holds the rate of the leaking site in `, [pc(r.value, 0)], `. Half of the rates are under ${num(r.ratio, 2)} times the truth.`] }),
    (h) => curves(h, "The same by the error of the wind", { x: [0, 1, 2], first: 2, ticks: [[0.08, "under 15°"], [1, "15 to 40°"], [1.9, "over 40°"]], xlab: "how far off our wind is", ylab: "right site", y: [0, 1], rows: shareRows, lines: () => D.by.map((w) => ({ y: w.y, colour: w.colour, dots: true })), keys: D.by.map((w) => [w.colour, w.words]), tell: (i) => [`${D.bands[i]} pictures: `, ...D.by.flatMap((w, j) => [j ? ", " : "", [pc(w.y[i], 0)], ` (${w.words})`]), "."] }),
  ]);
}

// ---- count
function count_(box, alt) {
  curves(box, alt, { x: D.counts, log: true, first: 3, ticks: D.counts.map((v) => [v, String(v)]), xlab: "winds", ylab: `at least one within ${D.close}° of the real wind`, y: [0, 1], rows: shareRows, lines: () => [{ y: D.nearest, colour: "f3", dots: true }], tell: (i) => [`With ${D.counts[i]} wind${i ? "s" : ""}, one of them is within ${D.close}° of the real one in `, [pc(D.nearest[i], 0)], " of the cases."] });
}

const FIGURES = { real, members, together, ways, count: count_ };
