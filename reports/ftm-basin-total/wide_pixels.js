// ---- tutorial 29.3: a basin from wide pixels
const D = DATA, M = D.maps, R = { new_mexico: "New Mexico's part", permian: "the whole Permian" }, MONTHS = ["Jan, Feb", "Mar, Apr", "May, Jun", "Jul, Aug", "Sep, Oct", "Nov, Dec"];
const flat = (m) => m.flat();

// ---- one look beside the year's mean
function air(box, alt) {
  const V = { one: flat(M.one), mean: flat(M.mean) }, tools = make("div", box, "tools"), host = make("div", box); let w = "one", i = null;
  const go = sheet(host, alt, M.rows, M.columns, (k) => (V[w][k] ?? 0) / (w === "one" ? 30 : 12), 1, () => regions(M) + V[w].map((v, k) => (v == null ? `<rect x="${k % M.columns}" y="${Math.floor(k / M.columns)}" width="1" height="1" fill="var(--muted)" opacity="0.35"/>` : "")).join(""), (r, c) => { i = r * M.columns + c; tell(); });
  key(box, [["f1", "more than the background", "dot"], ["f4", "less", "dot"], ["muted", "no reading", "dot"]]); const out = quiet(box), tell = () => { say(out, w === "one" ? `One look, ${D.one.day}. Full colour is 30 ppb. ` : `The mean of ${D.looks} looks. Full colour is 12 ppb. `); if (i != null) out.append(V[w][i] == null ? "No reading here." : `${where(M, i)}: ${num(V[w][i], 1)} ppb.`); else out.append("The small box is New Mexico's part, the large one the basin."); };
  const act = (k) => { w = ["one", "mean"][k]; go(); tell(); }; pick(tools, ["one look", "the year"], 0, act);
}

// ---- extra times wind times length
function quick(box, alt) {
  const tools = make("div", box, "tools"), Q = D.quick, air0 = Q.permian.air, x = slider(tools, "extra over the area", 0.5, 20, 0.05, 4.15, (v) => `${num(v, 2)} ppb`), u = slider(tools, "wind", 1, 12, 0.05, 5.45, (v) => `${num(v, 2)} m/s`), l = slider(tools, "length of the area", 20, 800, 1, 406, (v) => `${count(v)} km`), t2 = make("div", box, "tools"), out = quiet(box);
  const go = () => { const one = x.value * D.unit * air0 * 1e6, e = (x.value * D.unit * air0 * l.value * 1e3 * u.value * 3.6 * 2); say(out, `${num(x.value, 2)} ppb is ${num(one, 0)} mg of methane over each square metre. Times the wind, the length and 2: `, [th(e)], "."); }; sliding([x, u, l], go);
  pick(t2, [R.permian, R.new_mexico].map(big), 0, (k) => { const q = Q[["permian", "new_mexico"][k]]; x.value = q.extra; u.value = q.speed; l.value = q.length; go(); });
}

// ---- the map that the fit starts from and the one it ends with
function answer(box, alt) {
  const V = { answer: flat(M.answer), prior: flat(M.prior) }, tools = make("div", box, "tools"), host = make("div", box); let w = "answer", i = null;
  const go = sheet(host, alt, M.rows, M.columns, (k) => V[w][k] / 15, 1, () => regions(M), (r, c) => { i = r * M.columns + c; tell(); }); const out = quiet(box);
  const tell = () => { const t = w === "answer" ? D.answer : D.prior; say(out, `${w === "answer" ? "The fit" : "The start"}: `, [th(t.permian)], ` in the large box, ${th(t.new_mexico)} in the small one. Full colour is 15 t/h in a square.`); if (i != null) out.append(` ${where(M, i)}: ${num(V[w][i], 1)} t/h.`); };
  pick(tools, ["the fit's answer", "what it starts from"], 0, (k) => { w = ["answer", "prior"][k]; go(); tell(); });
}

// ---- a total from each look
function alone(box, alt) {
  const A = D.alone, P = A.day.map((d, k) => ({ x: d, y: A.rate[k], colour: "f4", k })).filter((q) => q.y > -300 && q.y < 1300), m = [0, 60, 121, 182, 244, 305].map((v, k) => [v + 15, ["Jan", "Mar", "May", "Jul", "Sep", "Nov"][k]]);
  dots(box, alt, { x: [0, 366], y: [-300, 1300], xticks: m, yticks: step(0, 1200, 400, count), xlab: "2024", ylab: "t/h from the whole Permian", points: () => P, lines: () => [[[0, 366], [D.answer.permian, D.answer.permian], "f1"]], keys: [["f4", "one look", "dot"], ["f1", "all looks together"]], tell: (q) => ["This look alone says ", [th(q.y).replace("-", "−")], `. All ${D.looks} together say ${th(D.answer.permian)}.`] });
}

// ---- made basins: what went in and what came out
function worlds(box, alt) {
  swap(box, [R.new_mexico, R.permian].map(big), 0, (host, k) => { const n = ["new_mexico", "permian"][k], w = D.worlds[n], a = D.answer[n], e = k ? 1000 : 250, near = (b) => Math.abs(b / a - 1) < 0.15;
    dots(host, alt, { x: [0, e], y: [0, e], xticks: step(0, e, e / 5, count), yticks: step(0, e, e / 5, count), xlab: "t/h that we put in", ylab: "t/h that the fit gives back", r: 3, opacity: 0.7, points: () => w.truth.map((t, i) => ({ x: t, y: w.back[i], colour: near(w.back[i]) ? "f1" : "f4" })).filter((q) => q.x < e && q.y > 0), lines: () => [[[0, e], [0, e], "ink", true], [[0, e], [a, a], "f1"]], keys: [["f1", `like our answer, ${th(a)}`, "dot"], ["f4", "other made basins", "dot"], ["ink", "a perfect fit"]], tell: (q) => [`We put in ${th(q.x)}, and the fit gave back `, [th(q.y)], `. Of the basins that came out like ours, 9 of 10 held ${from(w.range)}.`] }); });
}

// ---- other choices
function choices(box, alt) {
  const W = [["half_a", "one random half of the looks"], ["half_b", "the other half"], ["flat", "background: one number a look"], ["plane", "background without the ground's height"], ["bent", "a curved background"], ["half_day", "air followed for 12 hours, not 24"], ["two_days", "air followed for 48 hours"], ["low", "start from half as much gas"], ["high", "start from twice as much"], ["epa", "start from the EPA's map"], ["gas", "start from a map of gas output"], ["oil", "start from a map of oil output"], ["wells", "start from a map of wells"]];
  const K = [["gas", "gas output"], ["oil", "oil output"], ["epa", "the EPA's map"], ["wells", "the wells"]];
  swap(box, [R.new_mexico, R.permian].map(big), 0, (host, k) => { const n = ["new_mexico", "permian"][k], r = D.redrawn[n], e = k ? 450 : 80; const rows = [{ words: "our fit", half: D.answer[n], likely: [r[0], r[2]], colour: "f1" }, ...W.map(([c, w]) => ({ words: w, half: D.choices[c][n], likely: [D.choices[c][n], D.choices[c][n]] })), ...K.map(([c, w]) => ({ words: `a fixed map, one number: ${w}`, half: D.knobs[c][n], likely: [D.knobs[c][n], D.knobs[c][n]], colour: "f2" }))];
    rowsOf(host, alt, rows, { x: [0, e], ticks: step(0, e, k ? 100 : 20), xlab: "t/h, before the correction", tell: (q, i) => [big(q.words) + ": ", [th(q.half)], i ? "." : `, ${from([q.likely[0], 0, q.likely[1]])} if the looks are drawn again.`] }); });
}

// ---- two months at a time
function season(box, alt) {
  const H2 = D.halves;
  swap(box, [R.new_mexico, R.permian].map(big), 0, (host, k) => { const n = ["new_mexico", "permian"][k]; bars(host, alt, { x: [0, k ? 560 : 110], ticks: step(0, k ? 400 : 80, k ? 100 : 20), xlab: "t/h, before the correction", rows: () => D.season.map((s, i) => [`${MONTHS[i]}, ${s.looks} looks`, s[n], i < 3 ? "f1" : "f4", th(s[n])]) }); const h = H2[n], j = k; say(quiet(host), "January to June: ", [th(h[0])], ", July to December: ", [th(h[1])], `. Of ${H2.splits} random halves of the looks, ${H2.beaten[j] ? count(H2.beaten[j]) : "none"} ${H2.beaten[j] === 1 ? "is" : "are"} this far apart.`); });
}

const FIGURES = { air, quick, answer, alone, worlds, choices, season };
