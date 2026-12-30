// ---- tutorial 8.3: a Gaussian process for the location
const SPAN = [FIRST - 1, LAST + 1], YEARS = range(FIRST, LAST, 1), axisOf = (W, H, [a, b] = SPAN, [lo, hi] = [37, 48]) => frame(W, H, [a, b], [lo, hi], { yticks: range(38, hi - 2, 2), xticks: yearAxis(a, b, W), x: "year", y: "hottest day of the year, °C" });

// ---- draws from the prior
function prior(box, alt) {
  const D = DATA.prior, tools = make("div", box, "tools"), l = slider(tools, "Lengthscale ℓ", 0, D.length - 1, 1, 2, (v) => `${D[v].length} years`);
  const p = plot(box, alt, (W) => { const H = 280, f = frame(W, H, SPAN, [-2.6, 2.6], { yticks: [-2, -1, 0, 1, 2], xticks: yearAxis(...SPAN, W), x: "year", y: "distance from the mean, °C" }); return [H, f.s + rule(f, f.L, W - f.R, 0, "ink", "") + inBox("pr", f, W, H, D[l.value].draws.map((d, i) => line(path(YEARS.map(f.X), d.map(f.Y)), ["f4", "f1", "f3", "f2", "muted"][i % 5], 2)).join(""))]; });
  const out = quiet(box), go = () => { l.put(); p.redraw(); const v = D[l.value].length, r = (gap) => { const q = (Math.sqrt(5) * gap) / v; return (1 + q + (q * q) / 3) * Math.exp(-q); }; say(out, `Two years that are ten years apart have a correlation of `, [num(r(10), 2)], `, and with fifty years between them it's ${num(r(50), 2)}. The size a is ${num(DATA.size, 1)} °C in all of them.`); };
  l.input.oninput = go; go();
}

// ---- the curve for one lengthscale at a time
function lengths(box, alt) {
  const D = DATA.dial, tools = make("div", box, "tools"), l = slider(tools, "Lengthscale ℓ", 0, D.length - 1, 1, 0, (v) => `${D[v].length} years`);
  const p = plot(box, alt, (W) => { const H = 310, f = axisOf(W, H), q = D[l.value].location; return [H, f.s + inBox("ln", f, W, H, band(f, YEARS, q, "f4") + dots(f) + middle(f, YEARS, q, "f4", 2.6))]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of each year", "dot"], ["f4", "the location, and 90 %", "band"]]);
  const go = () => { l.put(); p.redraw(); const q = D[l.value].location, a = q[0], b = q.at(-1); say(out, `The location goes from ${degrees(a[0])} in ${FIRST} to `, [degrees(b[0])], ` in ${LAST} (${both(b)}).`); };
  l.input.oninput = go; go();
}

// ---- before and after the data
function known(box, alt) {
  const K = DATA.known, n = K.lengths.length; let i = 4, f;
  const p = plot(box, alt, (W) => {
    const H = 260; f = frame(W, H, [-0.6, n - 0.4], [0, 1.15 * Math.max(...K.before, ...K.after)], { yticks: [], left: 6, xticks: K.lengths.map((v, k) => [k, num(v, 0)]).filter((_, k) => W > 480 || k % 2 === 0), x: "lengthscale, years", y: "share of the belief" }); const w = (f.X(1) - f.X(0)) * 0.36, bar = (k, v, c, side) => `<rect x="${(f.X(k) + (side ? 0 : -w)).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${c})" opacity="${k === i ? 1 : 0.6}"/>`;
    return [H, f.s + K.before.map((v, k) => bar(k, v, "f2", 0) + bar(k, K.after[k], "f4", 1)).join("")];
  });
  const out = quiet(box); key(box, [["f2", "before the data", "band"], ["f4", "after the data", "band"]]);
  const go = () => { p.redraw(); say(out, `A lengthscale near ${num(K.lengths[i], 0)} years had ${num(100 * K.before[i], 0)} % of the belief, and after 72 summers it has `, [`${num(100 * K.after[i], 0)} %`], "."); }, move = (v) => { i = clamp(v, 0, n - 1); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(i + d)); go();
}

// ---- after the last year
const KIND = [["gp", "A flat mean"], ["both", "Around a line"]];
function future(box, alt) {
  let who = "gp", what = "location", year = 2060, f; const a = choose(box, KIND, who, (v) => { who = v; go(); }), b = choose(box, [["location", "Location"], ["level", `${DATA.period}-year level`]], what, (v) => { what = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, xs = DATA.years, rows = DATA.curves[who][what]; f = axisOf(W, H, [xs[0] - 1, xs.at(-1) + 1], [37, 52]); const q = rows[year - xs[0]];
    return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("fu", f, W, H, band(f, xs, rows, "f4") + dots(f) + middle(f, xs, rows, "f4") + rings(f, DATA.later)) + `<line x1="${f.X(year)}" x2="${f.X(year)}" y1="${f.Y(q[1])}" y2="${f.Y(q[2])}" stroke="var(--f1)" stroke-width="3.5"/>` + dot(f.X(year), f.Y(q[0]), "f1", 5.5)];
  });
  const out = quiet(box); key(box, [["ink", "years that the fit has seen", "dot"], ["f4", "median and 90 %", "band"], ["ink", "2023 to 2026, not in the fit (rings)"]]);
  const go = () => { p.redraw(); const q = DATA.curves[who][what][year - DATA.years[0]]; say(out, `${year}: `, [degrees(q[0])], ` (${both(q)}).`); };
  const move = (v) => { year = clamp(v, DATA.years[0], DATA.years.at(-1)); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); a(); b();
}

// ---- years that are hidden
function gap(box, alt) {
  const [from, to] = DATA.hidden, inside = (t) => t >= from && t <= to; let who = "gp"; const a = choose(box, KIND, who, (v) => { who = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, f = axisOf(W, H), q = DATA.gap[who]; return [H, `<rect x="${f.X(from - 0.5).toFixed(1)}" y="${f.T}" width="${(f.X(to + 1) - f.X(from)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.7"/>` + f.s + inBox("ga", f, W, H, band(f, YEARS, q, "f4") + middle(f, YEARS, q, "f4", 2.6) + TOP.map((v, i) => (inside(FIRST + i) ? "" : dot(f.X(FIRST + i), f.Y(v), "ink", 3))).join("") + rings(f, [YEARS.filter(inside), TOP.filter((_, i) => inside(FIRST + i))]))];
  });
  const out = quiet(box); key(box, [["ink", "years that the fit has seen", "dot"], ["ink", "hidden years (rings)"], ["f4", "the location, and 90 %", "band"]]);
  const go = () => { p.redraw(); const m = Math.round((from + to) / 2), q = DATA.gap[who][m - FIRST]; say(out, `${m}, in the middle of the gap: `, [degrees(q[0])], ` (${both(q)}).`); }; a();
}

const FIGURES = { prior, lengths, known, future, gap };
