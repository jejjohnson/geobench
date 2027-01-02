// ---- tutorial 27.5: a rate that drifts for reasons nobody knows
const D = DATA, T = D.tank, CALLED = ["production unit", "first wellheads", "second wellheads", "separator", "tanks"], START = Date.UTC(2023, 7, 21) / 864e5, on_ = (d) => { const t = new Date((START + d) * 864e5); return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]}`; }, dayTicks = [11, 41].map((d) => [d, on_(d)]);

// the tanks' rate, from all their leaks
function curve(box, alt) {
  const C = T.curve, X = Array.from(C.middle, (_, k) => k / 4), y = (v) => lg(clamp(v, 0.02, 90)), base = lg(0.02);
  curves(box, alt, { x: X, first: 172, ticks: [[11, "1 Sep"], [41, "1 Oct"], [71, "31 Oct"]].slice(0, 2), xlab: "2023", ylab: "leaks a day at the tanks", y: [base, 2], rows: [0.1, 1, 10].map((v) => [lg(v), String(v)]), lines: () => [{ y: C.middle.map(y), lo: C.low.map(y), hi: C.high.map(y), colour: "f1" }, { y: X.map(() => lg(T.usual)), colour: "muted", dash: true }], more: (f) => T.starts.map((s) => `<line x1="${f.X(s)}" x2="${f.X(s)}" y1="${f.Y(base)}" y2="${f.Y(base) - 12}" stroke="var(--f4)" stroke-width="1.5"/>`).join("") + T.weeks.filter((w) => w.hours > 30).map((w) => { const r = (24 * w.leaks) / w.hours; return line(path([f.X(w.first), f.X(w.first + 7)], [f.Y(y(r)), f.Y(y(r))]), "f4", 2); }).join(""), keys: [["f4", "each leak, and the count of each week"], ["f1", "the curve, and its range"], ["muted", "one rate for all days"]], tell: (i) => [`${on_(X[i])}: `, [`${short(C.middle[i])} leaks a day`], ` (${short(C.low[i])} to ${short(C.high[i])}).`] });
}

// how unevenly the leaks come
function uneven(box, alt) {
  const M = D.machines, cols = ["f2", "f3", "muted", "ink", "f4"], tank = M.at(-1).uneven; curves(box, alt, { x: tank.map((u) => u.days), log: true, first: 5, ticks: [[0.25, "6 h"], [1, "1 day"], [7, "a week"]], xlab: "length of a window", ylab: "scatter of the counts, over chance alone", y: [-0.5, 1.1], rows: [0.5, 1, 2, 5, 10].map((v) => [lg(v), String(v)]), lines: () => M.map((m, k) => ({ y: m.uneven.map((u) => lg(u.ratio)), colour: cols[k], dots: k === 4, width: k === 4 ? 2.6 : 1.6 })), keys: CALLED.map((w, k) => [cols[k], w]), tell: (i) => [`Windows of ${short(tank[i].days)} days: the tanks' counts scatter `, [`${num(tank[i].ratio, 1)} times`], ` as much as a steady rate would make them, the others' ${num(Math.min(...M.slice(0, 4).map((m) => m.uneven[i].ratio)), 1)} to ${num(Math.max(...M.slice(0, 4).map((m) => m.uneven[i].ratio)), 1)} times.`] });
}

// gains of the echo, the drift and both
function rivals(box, alt) {
  const M = D.machines, v = (k) => M.map((m) => Math.max(m.gain[k], 0)), neg = (x) => num(x, 1); barsOf(box, alt, () => [[v("after"), "f2"], [v("drift"), "f1"], [v("both"), "f3"]], { ticks: ["unit", "wells 1", "wells 2", "separator", "tanks"].map((w, k) => [k, w]), xlab: "machine", ylab: "gain over a steady rate on hidden days, nats", top: 38, rows: [0, 10, 20, 30].map((q) => [q, String(q)]), first: 4, keys: [["f2", "an echo", "dot"], ["f1", "a drift", "dot"], ["f3", "both", "dot"]], tell: (i) => [`The ${CALLED[i]}: an echo gains ${neg(M[i].gain.after)} nats, a drift `, [neg(M[i].gain.drift)], `, and both together ${neg(M[i].gain.both)}.`] });
}

// what the tools of 27.2 and 27.4 find in a drift
function fakes(box, alt) {
  const M = T.made, names = { flat: "a steady rate", drift: "only a drift", after: "only an echo" }, two = [["shape", "Shape of the pauses", [0.4, 1.35], [0.5, 1], 1], ["effect", "Size of the echo", [-0.1, 2.3], [0, 1, 2], 0]];
  views(box, two.map((t) => t[1]), 0, two.map(([k, , x, ticks, none]) => (host) => rowsOf(host, alt, Object.keys(names).map((n) => ({ words: names[n], half: M[n][k][1], likely: [M[n][k][0], M[n][k][2]], colour: n === "drift" ? "f1" : n === "after" ? "f2" : "muted", n })), { first: 1, x, ticks: ticks.map((t) => [t, String(t)]), xlab: k === "shape" ? "Weibull shape (1: no memory)" : "leaks that one leak seems to set off", tell: (r) => [`200 made records with ${names[r.n]}: `, [num(r.half, 2)], ` (${num(Math.abs(r.likely[0]), 2)} to ${num(r.likely[1], 2)}). Without any memory it should be ${none}.`] })));
}

// can the same record be told apart? Each dot is a made record
function told(box, alt) {
  const real = T.gains.drift - T.gains.after, R = [["echo worlds", T.made.after.gains, "f2"], ["drift worlds", T.made.drift.gains, "f1"], ["steady worlds", T.without, "muted"]].map(([w, g, c]) => [w, g.map((v) => v.drift - v.after), c]), all = R.flatMap((r) => r[1]), ends_ = [Math.min(...all, 0) - 2, Math.max(...all, real) + 2], right = (k, v) => v.filter((q) => (k ? q > 0 : q < 0)).length; let i = 0;
  const high = 62, p = plot(box, alt, (W) => { const H = 3 * high + 50, f = frame(W, H, ends_, [0, 3], { yticks: [], left: 8, top: 6, xticks: [-20, -10, 0, 10, 20].filter((v) => v > ends_[0] && v < ends_[1]).map((v) => [v, String(v)]), x: "fits better by, nats: echo (left) or drift (right)", y: " " }); return [H, f.s + R.map(([w, v, c], k) => (k === i ? `<rect x="0" width="${W}" y="${6 + k * high}" height="${high - 4}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, 6 + k * high + 16, w, "start", "ink") + v.map((q, n) => dot(f.X(q), 6 + k * high + 28 + ((n * 7) % 5) * 5, c, 3)).join("")).join("") + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="6" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="5 4"/><line x1="${f.X(real)}" x2="${f.X(real)}" y1="6" y2="${H - f.B}" stroke="var(--f4)" stroke-width="2.4"/>`]; });
  key(box, [["f4", `the real tanks, ${num(real, 0)} nats for the drift`]]); const out = quiet(box), go = () => { p.redraw(); const v = R[i][1], over = v.filter((q) => q >= real).length; say(out, `${R[i][0][0].toUpperCase() + R[i][0].slice(1)}: `, [i === 2 ? `${v.length} made records` : `${right(i, v)} of ${v.length}`], i === 2 ? ", and both stories fit about equally well." : ` made records fit their own story better.`, ` In ${over} the drift leads by as much as at the real tanks.`); }; p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, 2); go(); };
  p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, 2); go(); }); go();
}

// tomorrow
function ahead(box, alt) {
  const A = T.ahead, R = A.rows, X = R.map((r) => r.day); curves(box, alt, { x: X, first: 30, ticks: [[11, "1 Sep"], [41, "1 Oct"]], xlab: "2023", ylab: "chance of a leak at the tanks in the next day", y: [-0.06, 1.06], rows: shareRows, lines: () => [{ y: R.map((r) => r.flat), colour: "muted", dash: true }, { y: R.map((r) => r.week), colour: "f2", width: 1.6 }, { y: R.map((r) => r.drift), colour: "f1" }], more: (f) => R.map((r) => dot(f.X(r.day), f.Y(r.seen ? 1.02 : -0.02), r.seen ? "f4" : "muted", 3)).join(""), keys: [["f4", "a leak came (top) or not (bottom)", "dot"], ["f1", "the drift"], ["f2", "the count of the last week"], ["muted", "the count of all days so far"]], tell: (i) => [`For ${on_(R[i].day)}: the drift says `, [pc(R[i].drift, 0)], `, the last week ${pc(R[i].week, 0)}, all days so far ${pc(R[i].flat, 0)}. ${R[i].seen ? "A leak came." : "No leak came."}`] });
  const B = A.brier; say(quiet(box), "Mean squared miss over all days: ", [num(B.drift, 2)], ` with the drift, ${num(B.week, 2)} with the last week, ${num(B.flat, 2)} with all days so far.`);
}

const FIGURES = { curve, uneven, rivals, fakes, told, ahead };
