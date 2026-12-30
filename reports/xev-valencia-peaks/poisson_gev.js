// ---- tutorial 5.4: one law for how often and how large, in the numbers of the GEV of a year
const D = days(), U = DATA.record.line, [FIRST, LAST] = DATA.record.years, HALF = DATA.half, YEARS = DATA.years, STORMS = DATA.place.map((i) => ({ t: D.at(i), year: D.year(i), z: D.x[i] })), K = DATA.kept;
const often = (z, m, s, x) => passes(z - m, s, x);   // Λ(z): storms a year above z

// ---- points in time and size, and the number that a box should have
function plane(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Above", Math.ceil(U), 200, 1, 75, (v) => mm(v)), b = slider(tools, "From", FIRST, LAST, 1, 1970, (v) => String(v)), c = slider(tools, "To", FIRST, LAST, 1, 1999, (v) => String(v));
  const span = () => [Math.min(b.value, c.value), Math.max(b.value, c.value)];
  const p = plot(box, alt, (W) => { const H = 310, [p0, p1] = span(), f = frame(W, H, [FIRST - 0.5, LAST + 1.5], [0, 280], { yticks: range(0, 250, 50), xticks: decades(FIRST, LAST, W), x: "year", y: "peak of a storm, mm" }), z = a.value; return [H, f.s + `<rect x="${f.X(p0).toFixed(1)}" width="${(f.X(p1 + 1) - f.X(p0)).toFixed(1)}" y="${f.T}" height="${(f.Y(z) - f.T).toFixed(1)}" fill="var(--f2)" opacity="0.16" stroke="var(--f2)"/>` + STORMS.map((q) => { const on = q.z > z && q.year >= p0 && q.year <= p1; return dot(f.X(q.t), f.Y(q.z), on ? "f2" : "f4", on ? 4 : 2.4); }).join("") + line(`M${f.L} ${f.Y(U)}H${W - f.R}`, "f1", 1.8)]; });
  const out = quiet(box); key(box, [["f4", "the peak of a storm", "dot"], ["f2", "your box", "band"], ["f1", "the line"]]);
  const go = () => { for (const q of [a, b, c]) q.put(); p.redraw(); const [p0, p1] = span(), n = p1 - p0 + 1, e = rangeOf(K.location.map((m, j) => n * often(a.value, m, K.scale[j], K.shape[j]))), seen = STORMS.filter((q) => q.z > a.value && q.year >= p0 && q.year <= p1).length; say(out, `${n} ${n === 1 ? "year" : "years"}, above ${mm(a.value)}: the law expects `, [num(e[0], 1)], ` storms, and there ${seen === 1 ? "was" : "were"} `, [String(seen)], ". By chance alone the number can be off by about ", [num(Math.sqrt(e[0]), 1)], "."); };
  for (const q of [a, b, c]) q.input.oninput = go; go();
}

// ---- what stays when the line goes up
function moves(box, alt) {
  let what = "mm", i = 2, f; const M = DATA.moved, show = choose(box, [["mm", "Scales and location"], ["shape", "Shape"]], what, (v) => { what = v; go(); }), SETS = { mm: [["sigma", "f2", -1], ["scale", "f3", 0], ["location", "f4", 1]], shape: [["shape", "f2", 0]] };
  const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [11, 64], what === "mm" ? [0, 80] : [-0.3, 0.6], { yticks: what === "mm" ? range(0, 80, 20) : [-0.2, 0, 0.2, 0.4], digits: what === "mm" ? 0 : 1, xticks: M.map((m) => [m.line, num(m.line, 0)]), x: "line, mm", y: what === "mm" ? "mm" : "shape ξ" }); let s = f.s; for (const [k, c, off] of SETS[what]) s += line(path(M.map((m) => f.X(m.line) + 4 * off), M.map((m) => f.Y(m[k][0]))), c, 1.4, 'opacity="0.6"') + M.map((m, j) => { const x = f.X(m.line) + 4 * off; return line(`M${x} ${f.Y(m[k][1])}V${f.Y(m[k][2])}`, c, j === i ? 4 : 2.2) + dot(x, f.Y(m[k][0]), c, j === i ? 5 : 3.6); }).join(""); return [H, s]; });
  const out = quiet(box), k = make("div", box); const go = () => { p.redraw(); k.replaceChildren(); key(k, what === "mm" ? [["f4", "location μ of the year"], ["f3", "scale of the year"], ["f2", "scale of the excess, the GPD's"]] : [["f2", "shape, the same for both"]]); const m = M[i]; if (what === "mm") say(out, `Line at ${num(m.line, m.line % 1 ? 1 : 0)} mm, ${m.many} storms. The year: μ = `, [mm(m.location[0])], ` (${both(m.location)}), scale `, [mm(m.scale[0])], ` (${both(m.scale)}). The excess: scale `, [mm(m.sigma[0])], ` (${both(m.sigma)}).`); else say(out, `Line at ${num(m.line, m.line % 1 ? 1 : 0)} mm: shape `, [num(m.shape[0], 2)], ` (${both(m.shape, 2)}).`); };
  hover(p.svg, (x) => { const v = f.back(x); i = M.reduce((b, m, j) => (Math.abs(m.line - v) < Math.abs(M[b].line - v) ? j : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, M.length - 1); go(); }); show();
}

// ---- the level curve from maxima, from storms, and from some of each
function ways(box, alt) {
  let who = "maxima"; const NAMES = { maxima: "88 maxima", points: "270 storms", half: `Storms since ${HALF}`, mixed: `… and ${HALF - FIRST} older maxima` }, show = choose(box, Object.entries(NAMES), who, (v) => { who = v; go(); }), P = DATA.periods, tops = DATA.maxima.map((z, j) => ({ z, year: FIRST + j }));
  const p = plot(box, alt, (W) => {
    const H = 380, h = 118, w = DATA.ways[who].curve, all = DATA.ways.points.curve, X = (t) => 36 + ((t - FIRST) / (LAST + 1 - FIRST)) * (W - 42), Y = (z) => h - 14 - (z / 280) * (h - 30), f = frame(W, H - h, [Math.log10(1.2), 3], [0, 700], { yticks: range(0, 600, 200), xticks: logTicks([2, 10, 100, 1000]), x: "once in so many years, on average", y: "storm, mm" }), cl = (v) => f.Y(Math.min(v, 760)), px = P.map((t) => f.X(Math.log10(t)));
    const used = who === "maxima" ? tops : who === "mixed" ? tops.filter((q) => q.year < HALF) : [], pts = who === "maxima" ? [] : STORMS.filter((q) => who === "points" || q.year >= HALF); let s = text(0, 11, "what it gets to see, mm", "start") + `<line x1="36" x2="${W - 6}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--rule)"/>`;
    s += used.map((q) => `<line x1="${X(q.year + 0.5)}" x2="${X(q.year + 0.5)}" y1="${Y(0)}" y2="${Y(q.z)}" stroke="var(--f1)" stroke-width="1" opacity="0.5"/>` + dot(X(q.year + 0.5), Y(q.z), "f1", 2.8)).join("") + pts.map((q) => dot(X(q.t), Y(q.z), "f4", 2.4)).join("");
    return [H, s + `<g transform="translate(0 ${h})">` + f.s + inBox("wa" + who, f, W, H - h, fill(area(px, all.map((v) => cl(v[1])), all.map((v) => cl(v[2]))), "muted", 0.16) + fill(area(px, w.map((v) => cl(v[1])), w.map((v) => cl(v[2]))), "f2", 0.24) + line(path(px, w.map((v) => cl(v[0]))), "f2", 2.4)) + "</g>"];
  });
  const out = quiet(box); key(box, [["f1", "the largest of a year", "dot"], ["f4", "a storm above the line", "dot"], ["f2", "the level, with 90 %"], ["muted", "from all 270 storms", "band"]]);
  const go = () => { p.redraw(); const v = DATA.ways[who].level; say(out, "Storm of 100 years: ", [mm(v[0])], ` (${both(v)}), a range of ${mm(v[2] - v[1])}.`); }; show();
}

// ---- location and scale of a block, for blocks of another length
function blocks(box, alt) {
  const r = slider(make("div", box, "tools"), "Blocks", 1, 3, 0.001, Math.log10(YEARS), (v) => count(Math.round(10 ** v)));
  const now = () => { const n = 10 ** r.value, part = YEARS / n; return K.location.map((m, j) => { const x = Math.abs(K.shape[j]) < 1e-4 ? 1e-4 : K.shape[j], g = part ** x; return [m + (K.scale[j] * (g - 1)) / x, K.scale[j] * g]; }); };
  const p = plot(box, alt, (W) => { const q = now(), H = 300, xs = q.map((v) => v[0]), ys = q.map((v) => v[1]), wide = (v) => { const [m, lo, hi] = rangeOf(v), d = (hi - lo) * 0.95; return [m - d, m + d]; }, [x0, x1] = wide(xs), [y0, y1] = wide(ys), at = ([a, b], n) => { const step = [1, 2, 5, 10, 20, 50, 100, 200].find((k) => (b - a) / k <= n) || 500; return range(Math.ceil(a / step) * step, b, step); }, f = frame(W, H, [x0, x1], [y0, y1], { yticks: at([y0, y1], 5), xticks: at([x0, x1], 5).map((v) => [v, num(v, 0)]), x: "location of a block, mm", y: "scale of a block, mm" }); return [H, f.s + inBox("bl", f, W, H, q.map(([a, b]) => dot(f.X(a), f.Y(b), "f2", 3)).join(""))]; });
  const out = quiet(box); const go = () => { r.put(); p.redraw(); const q = now(), n = q.length, mean = (k) => q.reduce((t, v) => t + v[k], 0) / n, [a, b] = [mean(0), mean(1)], cov = (i, j) => q.reduce((t, v) => t + (v[i] - [a, b][i]) * (v[j] - [a, b][j]), 0), c = cov(0, 1) / Math.sqrt(cov(0, 0) * cov(1, 1)), m = Math.round(10 ** r.value); say(out, `The record in ${count(m)} blocks of ${num(YEARS / m, YEARS / m < 3 ? 2 : 0)} years. Correlation of the two: `, [num(c, 2)], "."); }; r.input.oninput = go; go();
}

const FIGURES = { plane, moves, ways, blocks };
