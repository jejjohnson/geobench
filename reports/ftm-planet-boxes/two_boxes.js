// ---- tutorial 31.2: two boxes
const C = D.clock, P = D.puff, M = D.methane, Q = D.parity, N = ["north", "south"], years20 = yearsAt(2000, 2005, 2010, 2015, 2020, 2025);

// the record of both halves
function halves(box, alt) {
  const [n, s] = M.seen; views(box, ["both halves", "the gap"], 0, [(h) => curves(h, alt, { x: M.years, first: 20, ticks: years20, xlab: "year", ylab: "methane, ppb", y: [1690, 2030], rows: every(1700, 2000, 100), lines: () => [{ y: n, colour: "f1", dots: true }, { y: s, colour: "f4", dots: true }], keys: [["f1", "north"], ["f4", "south"]], tell: (i) => [`${M.years[i]}: `, [ppb(n[i])], ` in the north, `, [ppb(s[i])], ` in the south. The gap is ${ppb(n[i] - s[i])}.`] }),
    (h) => curves(h, "The methane of the north less that of the south, from 2000 to 2025. It grows from 98 ppb to about 110", { x: M.years, first: 20, ticks: years20, xlab: "year", ylab: "north minus south, ppb", y: [0, 130], rows: every(0, 120, 40), lines: () => [{ y: n.map((v, i) => v - s[i]), colour: "ink", dots: true }], tell: (i) => [`${M.years[i]}: the north has `, [ppb(n[i] - s[i])], ` more, ${pc((n[i] - s[i]) / s[i], 1)} of the south.`] })]);
}

// sulphur hexafluoride tells the time
function clock(box, alt) {
  const [n, s] = C.seen; curves(box, alt, { x: C.years, first: 15, ticks: yearsAt(1995, 2000, 2005, 2010, 2015, 2020), xlab: "year", ylab: "sulphur hexafluoride, parts per trillion", y: [3, 11], rows: every(4, 10, 2), lines: () => [{ y: C.fit[0], colour: "f1" }, { y: C.fit[1], colour: "f4" }], more: (f) => dotsOf(f, C.years, n, "f1") + dotsOf(f, C.years, s, "f4"), keys: [["f1", "north: dots measured, line the two boxes"], ["f4", "south"]], tell: (i) => { const back = C.years[i] - between(C.fit[0], C.years, s[i]); return [`${C.years[i]}: ${num(n[i], 2)} in the north and ${num(s[i], 2)} in the south.`, ...(s[i] < C.fit[0][0] ? [] : [" The south is where the north was ", [`${num(back, 1)} years`], " before."])]; } });
}

// a puff, shared and then cleaned away
function puff(box, alt) {
  curves(box, alt, { x: P.years, first: 8, ticks: every(0, 30, 5), xlab: "years after the puff", ylab: "share of the puff", y: [0, 1.03], rows: shareRows, lines: () => [{ y: P.north, colour: "f1" }, { y: P.south, colour: "f4" }], keys: [["f1", "still in the north"], ["f4", "in the south"]], tell: (i) => [`After ${num(P.years[i], 2)} years `, [pc(P.north[i], 0)], ` of the puff is in the north and `, [pc(P.south[i], 0)], ` in the south. ${pc(1 - P.north[i] - P.south[i], 0)} is cleaned away.`] });
}

// the taps, for two beliefs about OH
function taps(box, alt) {
  const both = [["1.0", "OH the same in both halves"], ["1.26", "26 % more OH in the north"]];
  views(box, both.map((b) => b[1]), 0, both.map(([r, w]) => (h) => { const c = M.cases[r], of = (k) => ({ lo: c.range[k].low, hi: c.range[k].high }); curves(h, `${alt} This view: ${w}`, { x: M.years, first: 20, ticks: years20, xlab: "year", ylab: "Tg of methane a year", y: [0, 560], rows: every(0, 500, 100), lines: () => [{ y: c.north, ...of(0), colour: "f1" }, { y: c.south, ...of(1), colour: "f4" }], keys: [["f1", "the tap of the north, and 9 in 10 that fit"], ["f4", "the tap of the south"]], tell: (i) => [`${M.years[i]}: `, [tg(c.north[i])], ` in the north, `, [tg(c.south[i])], " in the south."] });
    say(quiet(h), "The north has ", [pc(c.share.mid, 0)], ` of the taps (${num(100 * c.share.low, 0)} to ${num(100 * c.share.high, 0)}). From 2000–06 to 2020–24 it grew by `, [tg(c.change[0].mid)], ` (${spread(c.change[0])}), and the south by `, [tg(c.change[1].mid)], ` (${spread(c.change[1])}).`); }));
}

// two sliders that undo one another
function guess(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), E = 575, TGP = 2.75, goal = M.seen[0].reduce((s, v, i) => s + v - M.seen[1][i], 0) / M.years.length, X = range(0.7, 1.5, 0.02); let go;
  const S = slider(tools, "share of the taps in the north", 0.5, 0.95, 0.01, 0.71, (v) => pc(v, 0)), R = slider(tools, "OH, north over south", 0.7, 1.5, 0.02, 1, (v) => num(v, 2));
  const gap = (share, r) => { const k = 1 / D.tau, rest = k * (1 - D.oh_share), low = (2 * k * D.oh_share) / (1 + r), s = low + rest, n = low * r + rest, m = 1 / C.mixing.mid, a = (2 * E * share) / TGP, b = (2 * E * (1 - share)) / TGP, d = (n + m) * (s + m) - m * m; return (a * (s + m) + b * m - b * (n + m) - a * m) / d; };
  const need = X.map((r) => { let lo = 0.3, hi = 1; for (let k = 0; k < 30; k++) { const q = (lo + hi) / 2; gap(q, r) < goal ? (lo = q) : (hi = q); } return lo; });
  const p = plot(host, alt, (W) => { const H = 260, f = frame(W, H, [0.68, 1.52], [0.5, 0.95], { yticks: [], left: 44, xticks: every(0.7, 1.5, 0.2, (v) => num(v, 1)), x: "OH in the north over OH in the south", y: "share of the taps in the north" }); return [H, f.s + rules(f, W, [0.5, 0.6, 0.7, 0.8, 0.9].map((v) => [v, pc(v, 0)])) + line(path(X.map(f.X), need.map(f.Y)), "f4", 2.4) + dot(f.X(R.value), f.Y(S.value), "f1", 6)]; });
  key(host, [["f4", `every planet with the measured gap of ${ppb(goal)}`], ["f1", "your planet", "dot"]]); const out = quiet(host);
  go = () => { p.redraw(); const g = gap(S.value, R.value); say(out, "Your planet has a gap of ", [ppb(g)], `. Measured: ${ppb(goal)}. ${Math.abs(g - goal) < 6 ? "It fits, and so does every other point of the line." : g > goal ? "Too much: move a source south, or clean the north better." : "Too little: move a source north, or clean it less."}`); };
  moved([S, R], go);
}

// methyl chloroform, and the ratio of OH that it allows
function parity(box, alt) {
  const top = Math.max(...Q.chance);
  views(box, ["the ratio", "the gas behind it"], 0, [(h) => { curves(h, alt, { x: Q.grid, first: nearest(Q.grid, Q.ratio.mid), ticks: every(0.6, 1.6, 0.2, (v) => num(v, 1)), xlab: "OH in the north over OH in the south", ylab: "how well it fits, best is 100 %", y: [0, 1.08], rows: shareRows, lines: () => [{ y: Q.chance.map((v) => v / top), lo: Q.chance.map(() => 0), hi: Q.chance.map((v) => v / top), colour: "f1" }], more: (f) => `<line x1="${f.X(1.26)}" x2="${f.X(1.26)}" y1="${f.Y(0)}" y2="${f.Y(1)}" stroke="var(--f4)" stroke-width="2"/>`, keys: [["f1", "from methyl chloroform, 1998 to 2014"], ["f4", "what chemistry models say"]], tell: (i) => [`A ratio of ${num(Q.grid[i], 2)} fits `, [pc(Q.chance[i] / top, 0)], ` as well as the best one. Nine in ten: ${spread(Q.ratio, 2)}.`] }); },
    (h) => curves(h, "The gap of methyl chloroform between north and south from 1998 to 2014, in percent: measured, in the best fit, and with the ratio of the models. All fall from about three percent, and the measured one stays near one to two percent", { x: Q.years, first: 8, ticks: yearsAt(1998, 2002, 2006, 2010, 2014), xlab: "year", ylab: "methyl chloroform, north over south, %", y: [0, 4.2], rows: every(0, 4, 1, (v) => (v ? `+${v}` : "0")), lines: () => [{ y: Q.fit, colour: "f1" }, { y: Q.models, colour: "f4" }], more: (f) => dotsOf(f, Q.years, Q.seen, "ink", 3.5), keys: [["ink", "measured", "dot"], ["f1", "the best fit"], ["f4", "with 26 % more OH in the north"]], tell: (i) => [`${Q.years[i]}: the north has `, [`${num(Q.seen[i], 1)} %`], ` more. The best fit says ${num(Q.fit[i], 1)} %, the models' ratio ${num(Q.models[i], 1)} %.`] })]);
}

const FIGURES = { halves, clock, puff, taps, guess, parity };
