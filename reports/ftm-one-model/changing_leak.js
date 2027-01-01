// ---- tutorial 21.2: a leak that changes, and the grid model run backwards
const D = DATA, { rows, columns } = D, [R, C] = D.source, WAITS = ["15", "30", "60"], KM1 = 1000 / D.size, mg = (v) => `${count(v)} mg/m²`;
// the cells of this page are 100 m wide, so its words are smaller
const word = (x, y, s, anchor = "end") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="ink" style="font-size:3.6px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.8px">${s}</text>`;
const well = () => `<circle cx="${C}" cy="${R}" r="1.5" fill="none" stroke="var(--ink)" stroke-width="0.6"/>`, scale1 = () => stroke(2, rows - 2, 2 + KM1, rows - 2, "ink", 0.8) + word(2 + KM1 / 2, rows - 3.4, "1 km", "middle");

// ---- tape
function tape(box, alt) {
  const T = opened(D.tape), n = D.left.length, all = Array.from({ length: rows * columns }, (_, i) => { let t = 0; for (let k = 0; k < n; k++) t += T[i * n + k]; return t; }), top = Math.max(...all); let at = [R, C + 20], i = 0;
  const of = () => { const j = at[0] * columns + at[1]; return Array.from({ length: n }, (_, k) => T[j * n + k]); };
  const go = sheet(box, alt, rows, columns, (j) => all[j], top * 0.35, () => well() + scale1() + `<rect x="${at[1] - 0.6}" y="${at[0] - 0.6}" width="2.2" height="2.2" fill="none" stroke="var(--ink)" stroke-width="0.6"/>` + word(columns - 2, 5, "tap the plume"), (r, c) => { at = [r, c]; go(); act(); });
  let f; const p = plot(box, "The share of the gas in the tapped cell that left the well in each five minutes", (W) => { const H = 190, v = of(), m = Math.max(...v), x = D.left.map((t) => t - D.taken), w = (W - 60) / n; f = frame(W, H, [x[0] - 2.5, 2.5], [0, 1.05], { yticks: [], left: 14, xticks: [-40, -30, -20, -10, 0].map((t) => [t, t ? `−${-t}` : "picture"]), x: "minutes before the picture", y: "how much of it left then" }); return [H, f.s + (m > top * 1e-3 ? v.map((q, k) => `<rect x="${(f.X(x[k]) - w * 0.42).toFixed(1)}" width="${(w * 0.84).toFixed(1)}" y="${f.Y(q / m).toFixed(1)}" height="${(f.Y(0) - f.Y(q / m)).toFixed(1)}" fill="var(--f3)"/>`).join("") : "")]; });
  const out = quiet(box), act = () => { p.redraw(); const v = of(), t = v.reduce((a, b) => a + b, 0), km = (at[1] - C + 0.5) / KM1; if (t < top * 2e-3) return say(out, "No gas of the well gets here."); const mean = v.reduce((a, q, k) => a + q * (D.taken - D.left[k]), 0) / t; say(out, `${num(Math.max(km, 0), 1)} km downwind: this gas left `, [`${count(mean)} minutes`], " before the picture, give or take a few."); };
  go(); act();
}

// ---- histories
const limits = [0, 8700], hourTicks = [0, 30, 60, 90, 120, 150, 180].map((t) => [t, String(t)]), kgRows = [0, 2000, 4000, 6000, 8000].map((v) => [v, count(v)]), from0 = D.rates.findIndex((t) => t >= 0);
function history(h, alt, s, wait, o = {}) {
  const cut = (v) => v.slice(from0), x = cut(D.rates), y = cut(s.rates), b = cut(s.bar).map((v) => 1.28 * v * (o.by || 1)), visits = range(+wait, 180, +wait), A = o.alone;
  curves(h, alt, { x, first: x.indexOf(75), ticks: hourTicks, xlab: "time, min (the marks are the pictures)", ylab: "leak, kg/h", y: limits, left: 48, rows: kgRows, lines: () => [{ y: cut(D.true), colour: "ink", dash: true, width: 1.6 }, { y, lo: y.map((v, k) => v - b[k]), hi: y.map((v, k) => v + b[k]), colour: "f1" }], more: (f, W, H) => visits.map((t) => `<path d="M${f.X(t) - 4},${H - f.B} l4,-8 l4,8 Z" fill="var(--muted)"/>` + (A ? dot(f.X(t), f.Y(A[D.alone.times.indexOf(t)]), "f4", 4) : "")).join(""), keys: [["ink", "true leak (dashed)"], ["f1", "found, and where 80 % should lie"], ...(A ? [["f4", "from one picture alone", "dot"]] : [])], tell: (i) => [`At ${count(x[i])} minutes: `, [kgh(y[i])], `, give or take ${count(b[i])} (true: ${count(cut(D.true)[i])}). Gas of the burst, from minute 50 to 100: ${about(s.event)} kg (true: ${about(D.kg)}).`] });
}
const visitWords = WAITS.map((w) => (w === "60" ? "every hour" : `every ${w} min`));
function calm(box, alt) { views(box, visitWords, 0, WAITS.map((w) => (h) => history(h, alt, D.calm[w], w))); }
function torn(box, alt) { views(box, visitWords, 0, WAITS.map((w) => (h) => history(h, alt, D.torn[w].waves.shown, w, { by: D.torn[w].waves.by[0], alone: D.alone.shown }))); }

// ---- film
function film(box, alt) {
  const A = D.film.map(opened), B = D.smooth.map(opened), tools = make("div", box, "tools"), t = slider(tools, "Picture at", 0, D.times.length - 1, 1, 2, (k) => `${count(D.times[k])} min`), full = 800;
  const a = sheet(make("div", box), alt, rows, columns, (i) => A[+t.value][i], full, () => well() + scale1() + word(columns - 2, 5, "torn gas")), b = sheet(make("div", box), "The gas of the grid model with the same leak", rows, columns, (i) => B[+t.value][i], full, () => well() + word(columns - 2, 5, "the grid model")), c = sheet(make("div", box), "Torn gas less the grid model", rows, columns, (i) => A[+t.value][i] - B[+t.value][i], full, () => word(columns - 2, 5, "the difference"));
  key(box, [["f1", "gas, full colour at 800 mg/m²", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box), rmsOf = (v) => Math.sqrt(v.reduce((s, q) => s + q * q, 0) / v.length);
  const go = () => { t.put(); a(); b(); c(); const k = +t.value; say(out, "A typical cell is off by ", [mg(rmsOf(A[k].map((v, i) => v - B[k][i])))], ". The camera alone is off by 52."); }; t.input.oninput = go; go();
}

// ---- bars
const BELIEF = [["noise", "only the camera errs", "f4"], ["cells", "the model errs, cell by cell", "f2"], ["waves", "the model errs, in clumps", "f3"]];
function bars(box, alt) {
  const S = D.torn["15"], held = { x: [-0.04, 1.06], ticks: [[0, "0"], [0.4, "40 %"], [0.8, "80 % = promised"]], xlab: "how often the bars hold the truth" }, row = (v, words, colour) => ({ half: v, likely: [v, v], words, colour });
  views(box, ["rate every 5 min", "gas of the burst"], 0, [["holds", 0], ["event_holds", 1]].map(([n, j]) => (h) => rowsOf(h, alt, BELIEF.flatMap(([k, words, colour]) => [row(S[k][n], words, colour), row(S[k].checked[n], `… with bars ${num(S[k].by[j], S[k].by[j] < 10 ? 1 : 0)} times as long`, colour)]), { ...held, first: 4, tell: (r, i) => { const k = BELIEF[i >> 1][0]; return [`The bars promise 80 % and hold `, [pc(r.half, 0)], `. Typical error of a rate: ${count(S[k].off)} kg/h. Burst: 8 of 10 between ${times(S[k].event[0])} and ${times(S[k].event[2])} of the truth.`]; } })));
}

// ---- wrong
function wrong(box, alt) {
  const row = (o, words, colour) => ({ half: o.event[1], likely: [o.event[0], o.event[2]], words, colour }), W = D.winds, A = D.air;
  views(box, ["wind", "gas from elsewhere"], 0, [[row(W[0], "wind 20 % too low", "f2"), row(W[1], "right wind", "f3"), row(W[2], "wind 20 % too high", "f2")], [row(A.none, "none", "f3"), row(A.forgotten, "there, and forgotten", "f2"), row(A.found, "there, and looked for", "f1")]].map((r) => (h) => rowsOf(h, alt, r, { ...overTruth, xlab: "gas of the burst over the true one", first: 0, tell: (q) => [q.words[0].toUpperCase() + q.words.slice(1) + ": in the middle ", [`${times(q.half)} times`], ` the gas of the burst, and 8 of 10 between ${times(q.likely[0])} and ${times(q.likely[1])}.`] })));
}

const FIGURES = { tape, calm, film, torn, bars, wrong };
