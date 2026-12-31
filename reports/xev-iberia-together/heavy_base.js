// ---- tutorial 14.6: one spline on four bases
const BASES = { half_normal: ["half-normal", "f4"], exponential: ["exponential", "f3"], lognormal: ["lognormal", "f2"], pareto: ["generalised Pareto", "f1"] }, KEYS = Object.keys(BASES), lg = Math.log10;
const yearsSaid = (v) => (v < 10 ? num(v, 1) : v < 1e6 ? count(+v.toPrecision(2)) : v < 1e12 ? "more than a million" : "practically never, so more than a million million");

// ---- what a base is: its own tail
function bases(box, alt) {
  const X = DATA.bases.z; let k = nearest(X, 5), f; const lo = -12;
  const p = plot(box, alt, (W) => { const H = 290; f = board(W, H, [0, X.at(-1)], [lo, 0], { left: 58, yticks: [-12, -9, -6, -3, 0], ytext: (v) => (v ? (v === -3 ? "1 in 1000" : `10${{ 6: "⁻⁶", 9: "⁻⁹", 12: "⁻¹²" }[-v]}`) : "1"), xticks: range(0, X.at(-1), 5).map((v) => [v, String(v)]), x: "value of the base", y: "chance to pass it" }); return [H, f.s + inBox("bs", f, W, H, KEYS.map((b) => line(path(X.map(f.X), DATA.bases[b].map((v) => f.Y(Math.max(v, lo - 9)))), BASES[b][1], 2.6)).join("")) + upright(f, H, f.X(X[k]), "muted")]; });
  const out = quiet(box); key(box, KEYS.map((b) => [BASES[b][1], BASES[b][0]])); const said = (v) => (v > -6 ? `1 in ${count(+(10 ** -v).toPrecision(2))}` : `1 in 10${String(Math.round(-v)).replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])}`); const go = () => { p.redraw(); say(out, `A value above ${num(X[k], 1)}: ${KEYS.map((b) => `${said(DATA.bases[b][k])} (${BASES[b][0]})`).join(", ")}.`); }; const move = (i) => { k = clamp(i, 1, X.length - 1); go(); }; sweep(p, () => f, X, move); arrows(p.svg, (d) => move(k + d)); go();
}

// ---- 20,000 values from a known law, and what the flows say beyond them
function beyondData(box, alt) {
  const D = DATA.made, xs = D.chance.map((c) => -lg(c)), seen = lg(DATA.values); let k = nearest(xs, 6), f; const lo = lg(0.3), hi = lg(2000), y = (v) => lg(Math.max(v, 1e-3));
  const p = plot(box, alt, (W) => { const H = 330; f = board(W, H, [0, xs.at(-1)], [lo, hi], { left: 44, yticks: [1, 10, 100, 1000].map(lg), ytext: (v) => count(10 ** v), xticks: [0, 2, 4, 6, 8].map((v) => [v, v ? `10${"⁰¹²³⁴⁵⁶⁷⁸⁹"[v]}` : "1"]), x: "passed by 1 value in …", y: "value, log scale" }); return [H, f.s + `<rect x="${f.X(seen)}" y="${f.T}" width="${W - f.R - f.X(seen)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + text(f.X(seen) + 6, f.T + 14, "no data here", "start") + inBox("by", f, W, H, line(path(xs.map(f.X), D.truth.map((v) => f.Y(y(v)))), "ink", 5, 'opacity="0.35"') + KEYS.map((b) => line(path(xs.map(f.X), D[b].level.map((v) => f.Y(y(v)))), BASES[b][1], 2.4)).join("")) + upright(f, H, f.X(xs[k]), "muted")]; });
  const out = quiet(box); key(box, [["muted", "the truth"], ...KEYS.map((b) => [BASES[b][1], `flow, ${BASES[b][0]} base`])]); const s = (v) => num(v, v < 10 ? 1 : 0), go = () => { p.redraw(); say(out, `1 in ${count(+(10 ** xs[k]).toPrecision(2))}: the truth is `, [s(D.truth[k])], `. The flows say ${KEYS.map((b) => `${s(D[b].level[k])} (${BASES[b][0]})`).join(", ")}.`); }; const move = (i) => { k = clamp(i, 0, xs.length - 1); go(); }; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(k + d)); go();
}

// ---- the storms of València
function valencia(box, alt) {
  let b = "pareto", k = nearest(DATA.periods.map(lg), 2), f; const xs = DATA.periods.map(lg), n = DATA.storms.length, order = [...DATA.storms].sort((a, c) => c - a), show = choose(box, KEYS.map((q) => [q, BASES[q][0]]), b, (v) => { b = v; go(); });
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [xs[0], xs.at(-1)], [0, 800], { yticks: range(0, 800, 200), xticks: [1, 10, 100, 1000, 10000].map((v) => [lg(v), count(v)]), x: "return period, years", y: "rain of a storm's wettest day, mm" }); const rows = DATA[b].curve; return [H, f.s + inBox("va", f, W, H, band(f, xs, rows, BASES[b][1], 0.22) + KEYS.map((q) => line(path(xs.map(f.X), DATA[q].curve.map((r) => f.Y(r[0]))), BASES[q][1], q === b ? 3 : 1.4)).join("") + line(path(xs.map(f.X), DATA.plain.map((r) => f.Y(r[0]))), "ink", 1.6, 'stroke-dasharray="5 4"') + order.map((v, i) => { const T = (n + 1) / ((i + 1) * DATA.rate); return T >= 1 ? dot(f.X(lg(T)), f.Y(v), "ink", 3) : ""; }).join("")) + upright(f, H, f.X(xs[k]), "muted")]; });
  const out = quiet(box); key(box, [["ink", "storms", "dot"], ...KEYS.map((q) => [BASES[q][1], BASES[q][0]]), ["ink", "the law of 5.1, no flow (dashed)"]]); const go = () => { p.redraw(); const r = DATA[b].curve[k]; say(out, `Once in ${yearsSaid(DATA.periods[k])} years, with the ${BASES[b][0]} base: `, [`${num(r[0], 0)} mm`], ` (${num(r[1], 0)} to ${num(r[2], 0)}). Without a flow: ${num(DATA.plain[k][0], 0)} mm.`); }; const move = (i) => { k = clamp(i, 0, xs.length - 1); go(); }; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(k + d)); show(); go();
}

const FIGURES = { bases, beyondData, valencia };
