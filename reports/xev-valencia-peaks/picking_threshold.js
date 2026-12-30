// ---- tutorial 5.2: where to draw the line
const S = DATA.sweep, U = DATA.record.line, LINES = DATA.lines, lineName = (u) => (Math.abs(u - U) < 0.01 ? num(u, 1) : num(u, u % 1 ? 1 : 0));
const swept = (f, key, c = "f2") => { const px = S.line.map(f.X), py = (j) => S[key].map((v) => f.Y(v[j])); return fill(area(px, py(1), py(2)), c, 0.18) + line(path(px, py(0)), c, 2.4); };

// ---- the plot, one line at a time: how many storms are left, and how much further they go
function further(box, alt) {
  const r = slider(make("div", box, "tools"), "Line", 5, 100, 1, 20, (v) => mm(v)); let law = "none"; const show = choose(box, [["none", "The storms"], ["law", "A law fitted at your line"]], law, (v) => { law = v; go(); });
  const at = () => S.line.indexOf(Math.round(r.value));
  const p = plot(box, alt, (W) => {
    const H = 310, u = r.value, i = at(), f = frame(W, H, [0, 105], [0, 80], { yticks: range(0, 80, 20), xticks: range(0, 100, 20).map((v) => [v, String(v)]), x: "line, mm", y: "a storm above it goes this much further, mm" }), xi = S.shape[i][0], s = S.scale[i][0] + xi * u, m = (v) => (s + xi * (v - u)) / (1 - xi), xs = range(u, 105, 1);
    return [H, f.s + inBox("fu", f, W, H, swept(f, "mean", "f4") + (law === "law" ? line(path(xs.map(f.X), xs.map((v) => f.Y(m(v)))), "f2", 2.4, 'stroke-dasharray="6 4"') : "") + line(`M${f.X(u)} ${f.Y(0)}V${f.Y(80)}`, "f1", 1.6)) + dot(f.X(u), f.Y(S.mean[i][0]), "f1", 5.5)];
  });
  const out = quiet(box); key(box, [["f4", "the mean, with 90 %"], ["f1", "your line"], ["f2", "what the law says (dashed)"]]);
  const go = () => { r.put(); p.redraw(); const i = at(), q = S.mean[i]; say(out, `${count(S.many[i])} storms are above ${mm(r.value)}. They go `, [mm(q[0], 1)], ` further on average (${both(q, 1)}).`, law === "law" ? ` The law fitted there has shape ${num(S.shape[i][0], 2)} (${both(S.shape[i], 2)}).` : ""); }; r.input.oninput = go; show();
}

// ---- the two numbers that shouldn't move
function stable(box, alt) {
  let what = "shape"; const show = choose(box, [["shape", "Shape ξ"], ["scale", "Scale, brought back to zero"]], what, (v) => { what = v; go(); }), r = slider(make("div", box, "tools"), "Line", 5, 100, 1, 26, (v) => mm(v));
  const p = plot(box, alt, (W) => {
    const H = 300, i = S.line.indexOf(Math.round(r.value)), shape = what === "shape", v = S[what][i], f = frame(W, H, [0, 105], shape ? [-0.3, 0.5] : [0, 80], { yticks: shape ? [-0.2, 0, 0.2, 0.4] : range(0, 80, 20), digits: shape ? 1 : 0, xticks: range(0, 100, 20).map((q) => [q, String(q)]), x: "line, mm", y: shape ? "shape ξ" : "σ − ξu, mm" });
    return [H, f.s + inBox("sa", f, W, H, `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(v[2]).toFixed(1)}" height="${(f.Y(v[1]) - f.Y(v[2])).toFixed(1)}" fill="var(--f1)" opacity="0.13"/>` + swept(f, what) + line(`M${f.X(r.value)} ${f.Y(v[1])}V${f.Y(v[2])}`, "f1", 2.4)) + dot(f.X(r.value), f.Y(v[0]), "f1", 5.5)];
  });
  const out = quiet(box); key(box, [["f2", "the fit at each line, with 90 %"], ["f1", "the range at your line, carried across", "band"]]);
  const go = () => { r.put(); p.redraw(); const i = S.line.indexOf(Math.round(r.value)), v = S[what][i], up = S[what].slice(i + 1), off = up.filter((q) => q[0] < v[1] || q[0] > v[2]).length, d = what === "shape" ? 2 : 0; say(out, `At ${mm(r.value)}: `, [num(v[0], d) + (d ? "" : " mm")], ` (${both(v, d)}). `, up.length ? `${off} of the ${up.length} lines above it are outside this range.` : ""); }; r.input.oninput = go; show();
}

// ---- five made-up records from one exact law, and the real one
function lineup(box, alt) {
  let how = "guess", told = false; const [M] = DATA.made, REAL = 3, all = [...M.examples.slice(0, REAL), M.seen, ...M.examples.slice(REAL)], show = choose(box, [["guess", "Six records"], ["band", "2,000 made-up ones"]], how, (v) => { how = v; go(); });
  const p = plot(box, alt, (W) => {
    if (how === "band") { const H = 320, f = frame(W, H, [0, 105], [0, 100], { yticks: range(0, 100, 20), xticks: range(0, 100, 20).map((v) => [v, String(v)]), x: "line, mm", y: "goes this much further, mm" }), px = M.lines.map(f.X); return [H, f.s + inBox("li", f, W, H, fill(area(px, M.low.map(f.Y), M.high.map(f.Y)), "f2", 0.2) + line(path(px, M.middle.map(f.Y)), "f2", 1.8, 'stroke-dasharray="6 4"') + line(path(px, M.seen.map(f.Y)), "f1", 2.6))]; }
    const n = W < 560 ? 2 : 3, rows = 6 / n, w = W / n, h = 118, H = rows * h + 8; let s = "";
    all.forEach((c, j) => { const x0 = (j % n) * w + 6, y0 = Math.floor(j / n) * h + 6, X = (v) => x0 + 4 + ((v - 5) / 95) * (w - 20), Y = (v) => y0 + h - 14 - (Math.min(v, 70) / 70) * (h - 38), keep = c.map((v, i) => [M.lines[i], v]).filter(([, v]) => v > 0), real = told && j === REAL; s += `<rect x="${x0}" y="${y0}" width="${w - 12}" height="${h - 12}" rx="5" fill="none" stroke="var(${real ? "--f1" : "--rule"})" stroke-width="${real ? 2.4 : 1}"/>` + text(x0 + 8, y0 + 16, "ABCDEF"[j], "start") + line(path(keep.map(([u]) => X(u)), keep.map(([, v]) => Y(v))), real ? "f1" : "f4", 2); });
    return [H, s];
  });
  const g = spaced(box); button(g, "Show me", () => { told = true; how = "guess"; go(); }); const out = quiet(box), k = make("div", box); const go = () => { p.redraw(); k.replaceChildren(); if (how === "band") key(k, [["f1", "València"], ["f2", "records from one law, 90 % of them", "band"]]); if (how === "band") say(out, "Inside the band at every line. València's plot isn't special."); else if (told) say(out, "It's ", ["D"], ". The other five come from one law that holds from 5 mm up."); else say(out, "One is València. Five are made up, from a law that's exact from 5 mm. Which one is real?"); };
  show();
}

// ---- the storm of 100 years, line by line, and what the rules make of it
function levels(box, alt) {
  let i = 0, f; const RULES = { fit: "it fits, and so do all lines above", calm: "the shape stays where it is", unseen: "it says the most about hidden storms" };
  const p = plot(box, alt, (W) => {
    const H = 360, low = 262, n = LINES.length, L = 40, X = (j) => L + 14 + (j / (n - 1)) * (W - L - 28), Y = (v) => low - 8 - ((v - 150) / 320) * (low - 34); let s = text(2, 14, "storm of 100 years, mm", "start"); f = X;
    for (const v of range(200, 400, 100)) s += `<line x1="${L}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(L - 5, Y(v) + 4, String(v), "end");
    const v = DATA.told.vote; s += `<rect x="${L}" width="${W - L}" y="${Y(v[2]).toFixed(1)}" height="${(Y(v[1]) - Y(v[2])).toFixed(1)}" fill="var(--f3)" opacity="0.13"/>` + line(`M${L} ${Y(v[0])}H${W}`, "f3", 1.8);
    DATA.rows.forEach((r, j) => { const c = j === i ? "f1" : "f2"; s += line(`M${X(j)} ${Y(r.level[1])}V${Y(r.level[2])}`, c, j === i ? 3.4 : 2.2) + dot(X(j), Y(r.level[0]), c, j === i ? 5.5 : 4); if (W > 480 || j % 2 === 0) s += text(X(j), H - 22, num(LINES[j], 0), "middle"); const h = (DATA.weight[j] / Math.max(...DATA.weight)) * 38; s += `<rect x="${X(j) - 7}" width="14" y="${H - 38 - h}" height="${h}" fill="var(--f3)" opacity="0.6"/>`; });
    return [H, s + text(2, low + 6, "say in the vote", "start") + text((W + L) / 2, H - 5, "line, mm", "middle")];
  });
  const out = quiet(box); key(box, [["f2", "the fit at one line, with 90 %"], ["f3", "all lines, by vote", "band"]]);
  const go = () => { p.redraw(); const r = DATA.rows[i], by = Object.keys(RULES).filter((k) => DATA.chosen[k] === i).map((k) => RULES[k]); say(out, `At ${lineName(LINES[i])} mm, ${count(r.many)} storms: `, [mm(r.level[0])], ` (${both(r.level)}). It has ${num(100 * DATA.weight[i], 0)} % of the vote. `, by.length ? `Picked because ${by.join(", and ")}.` : ""); };
  hover(p.svg, (x) => { i = LINES.reduce((b, _, j) => (Math.abs(f(j) - x) < Math.abs(f(b) - x) ? j : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, LINES.length - 1); go(); }); go();
}

// ---- the rules on climates whose storm of 100 years is known
function rules(box, alt) {
  const NAMES = { 5: "always 5 mm", 26.489: "always 26.5 mm", 60: "always 60 mm", fit: "the lowest that fits", calm: "the shape is calm", unseen: "best on hidden storms", vote: "all lines, by vote" }, KEYS = ["5", "26.489", "60", "fit", "calm", "unseen", "vote"], TITLES = { "one law": "One law", "a bend": "A bend", "never exact": "Never exact" };
  let c = DATA.rules[1], pick = "vote", f; const show = choose(box, DATA.rules.map((q) => [q.climate, TITLES[q.climate]]), c.climate, (v) => { c = DATA.rules.find((q) => q.climate === v); go(); });
  const p = plot(box, alt, (W) => {
    const row = 44, H = KEYS.length * row + 36, end = 500, L = 6, X = (v) => L + ((v - 100) / (end - 100)) * (W - 2 * L), top = 6; let s = ""; f = (y) => KEYS[clamp(Math.floor((y - top) / row), 0, KEYS.length - 1)];
    KEYS.forEach((k, j) => { const q = c.rules[k], y = top + j * row, on = k === pick; s += text(L, y + 14, NAMES[k], "start") + text(W - L, y + 14, `${num(100 * q.holds, 0)} %`, "end"); q.middles.forEach((v) => { if (v <= end) s += `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${y + 20}" y2="${y + 36}" stroke="var(${on ? "--f1" : "--f4"})" stroke-width="1.6" opacity="0.3"/>`; }); if (q.middles[0] > end) s += text(W - L, y + 33, "all further right →", "end"); });
    KEYS.forEach((_, j) => { s += line(`M${X(c.truth)} ${top + j * row + 18}v20`, "ink", 2.2); }); for (const v of range(100, 500, 100)) s += text(X(v), H - 14, String(v), v === 100 ? "start" : v === 500 ? "end" : "middle"); return [H, s + text(W / 2, H - 1, "storm of 100 years, mm", "middle")];
  });
  const out = quiet(box); key(box, [["f4", "the middle of one record"], ["ink", "the truth"]]);
  const go = () => { p.redraw(); const q = c.rules[pick]; say(out, `${NAMES[pick][0].toUpperCase()}${NAMES[pick].slice(1)}: the range holds the truth of ${mm(c.truth)} in `, [`${num(100 * q.holds, 0)} %`], ` of ${q.middles.length} records. It's too low in ${num(100 * q.low, 0)} %, too high in ${num(100 * q.high, 0)} %, and ${mm(q.wide)} wide.`); };
  hover(p.svg, (_, y) => { if (y !== undefined) { pick = f(y); go(); } }, () => {}); arrows(p.svg, (d) => { pick = KEYS[clamp(KEYS.indexOf(pick) + d, 0, KEYS.length - 1)]; go(); }); show();
}

const FIGURES = { further, stable, lineup, levels, rules };
