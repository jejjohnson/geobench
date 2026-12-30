// ---- tutorial 14.2: stations joined by a Gaussian copula
const CLASSES = classWords(DATA.bins), XS = DATA.levels.map(oddsAxis), rowsOf = (c, i) => c.seen[i].map((v, j) => [v, ...c.range[i][j]]);
const oneIn = (q) => `1 day in ${count(1 / (1 - q))}`;

// ---- two copulas with the same rank correlation, by hand
function dial(box, alt) {
  const B = DATA.toy, xs = B.levels.map(oddsAxis); let k = B.levels.indexOf(0.99), f; const tools = make("div", box, "tools"), l = slider(tools, "Correlation of the Gaussian", 0, B.rho.length - 1, 1, B.rho.indexOf(0.7), (v) => num(B.rho[v], 2));
  const p = plot(box, alt, (W) => { const H = 290, i = l.value; f = board(W, H, [xs[0], xs.at(-1)], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: LEVELTICKS.filter(([q]) => [0.9, 0.99, 0.999, 0.9999].includes(q)).map(([q, s]) => [oddsAxis(q), s]), x: "level: passed on 1 day in …", y: "chance that the other station passes it too, %" }); return [H, f.s + line(path(xs.map(f.X), B.levels.map((q) => f.Y(1 - q))), "ink", 1.6, 'stroke-dasharray="4 3"') + line(path(xs.map(f.X), B.gumbel[i].map(f.Y)), "f1", 2.8) + line(path(xs.map(f.X), B.gaussian[i].map(f.Y)), "f4", 2.8) + upright(f, H, f.X(xs[k]), "muted") + dot(f.X(xs[k]), f.Y(B.gumbel[i][k]), "f1", 5) + dot(f.X(xs[k]), f.Y(B.gaussian[i][k]), "f4", 5)]; });
  const out = quiet(box); key(box, [["f4", "Gaussian copula"], ["f1", "Gumbel copula"], ["ink", "by chance (dashed)"]]);
  const go = () => { l.put(); p.redraw(); const i = l.value; say(out, `At ${oneIn(B.levels[k])}: `, [`${per100(B.gaussian[i][k])}`], " with the Gaussian copula and ", [`${per100(B.gumbel[i][k])}`], " with the Gumbel one. Both have the same Kendall rank correlation."); };
  const move = (i) => { k = clamp(i, 0, xs.length - 1); go(); }; l.input.oninput = go; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(k + d)); go();
}

// ---- how much alike each pair is, against its distance
function apart(box, alt) {
  let kind = "heat", s = one(DATA.start), f; const P = []; for (let i = 0; i < S; i++) for (let j = i + 1; j < S; j++) P.push([i, j]);
  const show = choose(box, KINDS, kind, (v) => { kind = v; go(); }), top = 1100;
  const p = plot(box, alt, (W) => { const H = 300, D = DATA[kind], v = D.curve, xs = range(0, top, 10), on = (h) => (h ? v.share * Math.exp(-h / v.short) + (1 - v.share) * Math.exp(-h / v.long) : 1); f = frame(W, H, [0, top], [-0.6, 1], { yticks: range(-0.4, 1, 0.2).map((v) => +v.toFixed(1)), digits: 1, xticks: range(0, 1000, 250).map((q) => [q, String(q)]), x: "distance between the two stations, km", y: "correlation of the Gaussian copula" }); let d = "", mine = ""; P.forEach(([i, j], n) => { const x = f.X(DATA.away[n]), y = f.Y(D.rho[n]); if (i === s || j === s) mine += dot(x, y, "f1", 4); else d += `M${x.toFixed(1)} ${y.toFixed(1)}h0`; }); return [H, f.s + inBox("ap", f, W, H, `<path d="${d}" stroke="var(--f4)" stroke-width="3" stroke-linecap="round" opacity="0.35"/>` + line(path(xs.map(f.X), xs.map((h) => f.Y(on(h)))), "ink", 2.4) + mine)]; });
  const map = stationMap(box, "The stations. Tap one to see its pairs", (i) => ({ colour: "var(--f4)", r: 3.6, picked: i === s })), out = quiet(box); key(box, [["f4", "a pair of stations", "dot"], ["f1", "a pair with the picked station", "dot"], ["ink", "one curve for all pairs"]]);
  const go = () => { p.redraw(); map.redraw(); const near = P.map((q, n) => [q, n]).filter(([q, n]) => q.includes(s) && DATA.away[n] <= 200).map(([, n]) => DATA[kind].rho[n]); say(out, `${NAMES[s]} has ${near.length} stations within 200 km. Their correlations with it go from `, [`${num(Math.min(...near), 2)} to ${num(Math.max(...near), 2)}`], "."); }; map.pick((i) => { s = i; go(); }); show(); go();
}

// ---- what the copulas say above the level at which they agree with the days
function against(box, alt) {
  let kind = "rain", c = 1, k = DATA.levels.indexOf(0.99), f; const showKind = choose(box, KINDS, kind, (v) => { kind = v; go(); }), showC = choose(box, CLASSES.map((w, i) => [i, w]), c, (v) => { c = +v; go(); });
  const p = plot(box, alt, (W) => { const H = 310, D = DATA[kind], rows = rowsOf(D, c); f = board(W, H, [XS[0], XS.at(-1)], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: levelTicks(DATA.levels[0], DATA.levels.at(-1)), x: "level: passed on 1 day in …", y: "chance that the other station passes it too, %" }); return [H, f.s + band(f, XS, rows, "ink", 0.16) + line(path(XS.map(f.X), D.gumbel[c].map(f.Y)), "f1", 2.4) + line(path(XS.map(f.X), D.gaussian[c].map(f.Y)), "f4", 2.6) + rows.map((r, j) => dot(f.X(XS[j]), f.Y(r[0]), "ink", 4)).join("") + upright(f, H, f.X(XS[k]), "muted")]; });
  const out = quiet(box); key(box, [["ink", "the days, with 90 % range", "dot"], ["f4", "Gaussian copulas"], ["f1", "Gumbel copulas"]]);
  const go = () => { p.redraw(); const D = DATA[kind]; say(out, `${oneIn(DATA.levels[k])}, ${CLASSES[c]}: the days say `, [per100(D.seen[c][k])], `, the Gaussian copulas ${per100(D.gaussian[c][k])}, and the Gumbel ones ${per100(D.gumbel[c][k])}.`); };
  const move = (i) => { k = clamp(i, 0, XS.length - 1); go(); }; sweep(p, () => f, XS, move); arrows(p.svg, (d) => move(k + d)); showKind(); showC(); go();
}

// ---- how many stations pass the level on one day
function crowds(box, alt) {
  let kind = "rain", q = 0.99; const showKind = choose(box, KINDS, kind, (v) => { kind = v; go(); }), showQ = choose(box, DATA.counted.map((v) => [v, `Level: ${oneIn(v)}`]), q, (v) => { q = +v; go(); });
  const p = plot(box, alt, (W) => { const C = DATA[kind].crowds, k = DATA.levels.indexOf(q), M = DATA.many, H = 300, lo = -4.6, lg = (v) => Math.max(Math.log10(Math.max(v, 1e-9)), lo), f = board(W, H, [-0.5, M.length - 0.5], [lo, 0], { left: 62, yticks: [-4, -3, -2, -1, 0], ytext: (v) => (v ? `1 in ${count(10 ** -v)}` : "all"), xticks: M.map((v, i) => [i, String(v)]), x: "at least so many of the 67 stations pass the level", y: "share of the days" }); let s = f.s; M.forEach((_, i) => { const r = C.range[k][i], x = f.X(i); s += `<line x1="${x}" x2="${x}" y1="${f.Y(lg(r[0]))}" y2="${f.Y(lg(r[1]))}" stroke="var(--ink)" stroke-width="2"/>`; }); const pts = (v, h) => { const n = v.findIndex((u) => Math.log10(u) < lo), cut = n < 0 ? v.length : n; return line(path(M.slice(0, cut).map((_, i) => f.X(i)), v.slice(0, cut).map((u) => f.Y(lg(u)))), h, 2.4); }; return [H, s + pts(C.pairs[k], "f4") + C.seen[k].map((v, i) => (v ? dot(f.X(i), f.Y(lg(v)), "ink", 4.5) : "")).join("")]; });
  const out = quiet(box); key(box, [["ink", "the days, with 90 % range", "dot"], ["f4", "Gaussian copula of all stations"]]);
  const go = () => { p.redraw(); const C = DATA[kind].crowds, k = DATA.levels.indexOf(q), i = DATA.many.indexOf(10), often = (v) => (v ? `1 day in ${count(1 / v)}` : "never"); say(out, `Ten or more stations above the level: `, [often(C.seen[k][i])], ` in the record, ${often(C.pairs[k][i])} with the Gaussian copula.`); }; showKind(); showQ(); go();
}

// ---- how long a record tells the two apart
function tell(box, alt) {
  const R = DATA.tell, xs = R.map((r) => Math.log(r.years)); let k = R.findIndex((r) => r.years === 76), f;
  const p = plot(box, alt, (W) => { const H = 260; f = board(W, H, [xs[0], xs.at(-1)], [0.5, 1], { yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], ytext: inPercent, xticks: R.filter((_, i) => W > 480 || i % 2 === 0).map((r) => [Math.log(r.years), count(r.years)]), x: "years of record", y: "how often the record picks the right copula, %" }); return [H, f.s + line(path(xs.map(f.X), R.map((r) => f.Y(r.right))), "f4", 2.6) + R.map((r, i) => dot(f.X(xs[i]), f.Y(r.right), i === k ? "f1" : "f4", i === k ? 6 : 4)).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, `With ${count(R[k].years)} summers, the right copula wins in `, [per100(R[k].right)], " of the records. A coin gets 50 %."); }, move = (i) => { k = clamp(i, 0, R.length - 1); go(); }; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(k + d)); go();
}

const FIGURES = { dial, against, apart, crowds, tell };
