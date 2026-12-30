// ---- how much the days above a line clump: a day above the line is f4, a clump f2, θ of a record f4, of a record without weather ink
const KINDS = { rain: ["Rain", "mm", "days"], nights: ["Hot nights", "°C", "nights"] }, two = (v) => num(v, 2), kinds = (box, start, act) => choose(box, Object.entries(KINDS).map(([k, w]) => [k, w[0]]), start, act);
const rowsOf = (above) => { const all = []; let last = -9; above.forEach((on, i) => { if (!on) return; i - last === 1 ? all.at(-1).push(i) : all.push([i]); last = i; }); return all; };
const waysOf = (o) => Object.keys(o), wayName = (w) => (w === "gaps" ? "from the gaps" : w.replace("runs ", "runs, r = "));

// ---- the same days, with more or less memory: X_t = max((1 − θ) X_{t−1}, θ Z_t)
function chain(box, alt) {
  const C = DATA.chain, n = C.days, theta = slider(make("div", box, "tools"), "Extremal index θ", 0.1, 1, 0.05, C.start, two); let seed = C.seed; button(spaced(box), "Draw other days", () => { seed++; go(); });
  const draw = (s) => { let a = (s * 2654435761) >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; }; return Array.from({ length: n + 1 }, () => -1 / Math.log(u())); }, LINE = -1 / Math.log(C.share); let x;
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [0, n], [-0.8, 3.6], { yticks: [], left: 8, xticks: [0, 200, 400, 600].map((v) => [v, String(v)]), x: "day", y: "size, in steps that multiply" }), Y = (v) => f.Y(clamp(Math.log10(v), -0.8, 3.6)); let s = f.s;
    x.forEach((v, i) => { s += `<path d="M${f.X(i).toFixed(1)} ${f.Y(-0.8).toFixed(1)}V${Y(v).toFixed(1)}" stroke="var(--${v > LINE ? "f4" : "muted"})" stroke-width="${v > LINE ? 1.8 : 0.8}" opacity="${v > LINE ? 1 : 0.45}"/>`; });
    rowsOf(x.map((v) => v > LINE)).forEach((c) => { s += `<path d="M${f.X((c[0] + c.at(-1)) / 2).toFixed(1)} 26l-5 -9h10z" fill="var(--f2)"/>`; });
    return [H, s + `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(LINE)}" y2="${Y(LINE)}" stroke="var(--f1)" stroke-width="2"/>`];
  });
  const out = quiet(box); key(box, [["f4", "a day above the line", "dot"], ["f1", "the line"], ["f2", "a clump", "dot"]]);
  const go = () => { theta.put(); const z = draw(seed), t = theta.value; x = []; let last = z[n]; for (let i = 0; i < n; i++) { last = Math.max((1 - t) * last, t * z[i]); x.push(last); } p.redraw(); const above = x.map((v) => v > LINE), many = above.filter(Boolean).length, c = rowsOf(above).length; say(out, [`${many} days`], " above the line in ", [`${c} clump${c === 1 ? "" : "s"}`], `. In the long run it's ${num(n * (1 - C.share))} days in two years, for every θ, and ${num(1 / t)} days in a clump.`); };
  theta.input.oninput = go; go();
}

// ---- how often does a year stay below?
function year(box, alt) {
  let k = "rain", q = 0, f; const one = kinds(box, k, (v) => { k = v; theta.value = DATA.start[k]; q = DATA.year[k].share.findIndex((v) => v <= 1 - DATA.chain.share); go(); }), theta = slider(make("div", box, "tools"), "Extremal index θ", 0.05, 1, 0.01, DATA.start.rain, two), below = (p, t) => 100 * (1 - p) ** (365.25 * t);
  const p = plot(box, alt, (W) => {
    const Y = DATA.year[k], H = 300, rain = k === "rain"; f = frame(W, H, rain ? [15, 180] : [23, 27.6], [0, 100], { left: 44, yticks: [0, 25, 50, 75, 100], xticks: (rain ? [25, 50, 75, 100, 125, 150, 175] : [23, 24, 25, 26, 27]).map((v) => [v, String(v)]), x: rain ? "amount of rain, mm" : "temperature of the night, °C", y: "% of the years that stay below" }); const px = Y.z.map(f.X), steps = Y.z.flatMap((_, i) => (i ? [[px[i], f.Y(100 * Y.below[i - 1])], [px[i], f.Y(100 * Y.below[i])]] : [[px[0], f.Y(100 * Y.below[0])]]));
    return [H, f.s + inBox("yr", f, W, H, line(path(steps.map((s) => s[0]), steps.map((s) => s[1])), "ink", 2) + line(path(px, Y.share.map((s) => f.Y(below(s, 1)))), "f1", 2, 'stroke-dasharray="5 4"') + line(path(px, Y.share.map((s) => f.Y(below(s, theta.value)))), "f4", 2.6)) + upright(f, H, f.X(Y.z[q]), "muted")];
  });
  const out = quiet(box); key(box, [["ink", "in the record"], ["f1", "if every day forgets, θ = 1"], ["f4", "with your θ"]]);
  const go = () => { theta.put(); p.redraw(); const Y = DATA.year[k]; say(out, `Years that stay below ${num(Y.z[q])} ${KINDS[k][1]}: `, [`${num(100 * Y.below[q], 0)} %`], " in the record, ", [`${num(below(Y.share[q], 1), 0)} %`], " if every day forgets, and ", [`${num(below(Y.share[q], theta.value), 0)} %`], " with your θ."); };
  theta.input.oninput = go; hover(p.svg, (x) => { const v = f.back(x); q = DATA.year[k].z.reduce((b, z, i, a) => (Math.abs(z - v) < Math.abs(a[b] - v) ? i : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 0, DATA.year[k].z.length - 1); go(); }); one();
}

// ---- weather, season, climate
function layers(box, alt) {
  const LINES = { one: ["One line for all days", "one line"], month: ["A line for each month", "a line a month"], both: ["Each month of 11 years", "each month of 11 years"] }; let k = "nights", at = 0, l = "one", f; const kind = kinds(box, k, (v) => { k = v; go(); }), which = choose(box, Object.entries(LINES).map(([q, w]) => [q, w[0]]), l, (v) => { l = v; go(); });
  const p = plot(box, alt, (W) => {
    const o = DATA.lines[k][l], names = waysOf(o.seen), B = 36, H = 20 + names.length * B + 34, X = (v) => 104 + v * (W - 104 - 14); let s = ""; f = { B }; for (const v of [0, 0.25, 0.5, 0.75, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="12" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 18, String(v)); s += text(X(0.5), H - 2, "θ: 1 is no clumps");
    names.forEach((n, i) => { const y = 20 + i * B + B / 2 - 6; s += text(96, y + 4, wayName(n), "end") + `<line x1="${X(o.seen[n])}" x2="${X(o.forget[n])}" y1="${y}" y2="${y}" stroke="var(--f4)" stroke-width="${i === at ? 6 : 4}" opacity="0.3"/>` + dot(X(o.forget[n]), y, "ink", i === at ? 6 : 4.5) + dot(X(o.seen[n]), y, "f4", i === at ? 7.5 : 6); }); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "the record", "dot"], ["ink", "the same record without its weather", "dot"]]);
  const go = () => { p.redraw(); const o = DATA.lines[k][l], n = waysOf(o.seen)[at]; say(out, `With ${LINES[l][1]}, ${wayName(n)}: θ is `, [two(o.seen[n])], " in the record and ", [two(o.forget[n])], " without the weather."); };
  p.svg.addEventListener("pointermove", (e) => { at = clamp(Math.floor((e.clientY - p.svg.getBoundingClientRect().top - 14) / f.B), 0, waysOf(DATA.lines[k][l].seen).length - 1); go(); }); arrows(p.svg, (d) => { at = clamp(at + d, 0, waysOf(DATA.lines[k][l].seen).length - 1); go(); }); kind(); which();
}

// ---- θ against the height of the line
function heights(box, alt) {
  const COLOURS_ = { "runs 1": "f4", "runs 3": "f2", "runs 10": "f3", gaps: "f1" }; let k = "rain", q = 5, f; const one = kinds(box, k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const h = DATA.heights[k], X = h.map((_, i) => i), H = 290; f = frame(W, H, [-0.3, h.length - 0.7], [0, 1.04], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: h.map((o, i) => [i, W < 480 && i % 2 ? "" : num(100 * o.share, 100 * o.share % 1 > 0.01 ? (Math.abs((1000 * o.share) % 1) > 0.01 ? 2 : 1) : 0)]), x: "percentile of the line", y: "θ: 1 is no clumps" }); let s = f.s + upright(f, H, f.X(q)); for (const [w, c] of Object.entries(COLOURS_)) s += line(path(X.map(f.X), h.map((o) => f.Y(o[w]))), c, 2.3) + dot(f.X(q), f.Y(h[q][w]), c, 4.5); return [H, s]; });
  const out = quiet(box); key(box, Object.entries(COLOURS_).map(([w, c]) => [c, wayName(w)]));
  const go = () => { p.redraw(); const o = DATA.heights[k][q]; say(out, `Above ${num(o.line)} ${KINDS[k][1]} (${o.days} ${KINDS[k][2]}): θ is `, [two(o["runs 1"])], ", ", [two(o["runs 3"])], " or ", [two(o["runs 10"])], " by runs, and ", [two(o.gaps)], " from the gaps."); };
  hover(p.svg, (x) => { q = clamp(Math.round(f.back(x)), 0, DATA.heights[k].length - 1); go(); }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 0, DATA.heights[k].length - 1); go(); }); one();
}

// ---- can a known θ be found?
function known(box, alt) {
  const HOW = { plain: "No season", season: "With a season", months: "A season, and a line for each month" }, T = Object.keys(DATA.known), C = { "1.0": "f4", 0.6: "f2", 0.3: "f3" }, names = [...new Set(waysOf(DATA.known[T[0]]).map((k) => k.split(", ")[1]))].filter((n) => n !== "runs 2"); let how = "plain", at = 3, f; const one = choose(box, Object.entries(HOW), how, (v) => { how = v; go(); });
  const p = plot(box, alt, (W) => {
    const B = 48, H = 16 + names.length * B + 34, X = (v) => 104 + v * (W - 104 - 14); f = { B }; let s = ""; for (const v of [0, 0.25, 0.5, 0.75, 1]) s += text(X(v), H - 18, String(v)); s += text(X(0.5), H - 2, "estimate of θ");
    for (const t of T) s += `<line x1="${X(+t)}" x2="${X(+t)}" y1="8" y2="${H - 34}" stroke="var(--${C[t]})" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    names.forEach((n, i) => { const y0 = 16 + i * B + 8; s += text(96, y0 + 16, wayName(n), "end"); T.forEach((t, j) => { const o = DATA.known[t][`${how}, ${n}`], y = y0 + 12 * j; s += `<line x1="${X(o.spread[0])}" x2="${X(o.spread[1])}" y1="${y}" y2="${y}" stroke="var(--${C[t]})" stroke-width="${i === at ? 6 : 4}" stroke-linecap="round" opacity="0.4"/>` + dot(X(o.mean), y, C[t], 4.5); }); }); return [H, s];
  });
  const out = quiet(box); key(box, T.map((t) => [C[t], `θ is ${+t}`]));
  const go = () => { p.redraw(); say(out, `${wayName(names[at])}, on average: `, ...T.flatMap((t, j) => [[two(DATA.known[t][`${how}, ${names[at]}`].mean)], ` where θ is ${+t}${j < T.length - 1 ? ", " : "."}`])); };
  p.svg.addEventListener("pointermove", (e) => { at = clamp(Math.floor((e.clientY - p.svg.getBoundingClientRect().top - 16) / f.B), 0, names.length - 1); go(); }); arrows(p.svg, (d) => { at = clamp(at + d, 0, names.length - 1); go(); }); one();
}

const FIGURES = { chain, year, layers, heights, known };
