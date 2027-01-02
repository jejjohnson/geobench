// ---- tutorial 29.4: a list of machines against the sky
const D = DATA, KIND = { list: "f4", ground: "f3", sky: "f1" }, row = (n) => D.rows.find((r) => r.name === n), NEW = "The list, with today's gas", PLANE = "The plane's account", OURS = "TROPOMI, our fit", TOLD = "TROPOMI, published";

// ---- all totals, for New Mexico's part and for the basin
function totals(box, alt) {
  swap(box, ["New Mexico's part", "the whole Permian"], 0, (host, k) => { const R = k ? D.basin : D.rows, x = k ? [80, 700] : [7, 230], t = k ? [100, 200, 400] : [10, 20, 50, 100, 200];
    rowsOf(host, alt, R.map((r) => ({ words: `${r.name.replace(/, 20.*/, "")}, ${r.when}`, half: lg(r.rate), likely: [lg(r.low ?? r.rate), lg(r.high ?? r.rate)], colour: KIND[r.kind], r })), { first: k ? 0 : 1, x: x.map(lg), ticks: t.map((v) => [lg(v), String(v)]), xlab: "t/h", tell: ({ r }) => [`${r.name}: `, [th(r.rate)], r.low ? `, ${from([r.low, 0, r.high])}.` : ". No range was given."] }); key(host, [["f4", "a list of machines"], ["f3", "teams on the ground"], ["f1", "from the air or from space"]]); });
}

// ---- what lies between the list and the account
function steps(box, alt) {
  const S = D.steps, rows = [["the EPA's list for 2020", S.listed, "f4"], ["the same, with the gas output of 2024", S.grown, "f4"], ["leaks the plane saw, alone", S.seen, "f1"], ["with the leaks it missed", S.seen + S.missed, "f1"], ["with the small sites and cows", S.seen + S.missed + S.sites + D.lines.cows, "f1"]]; let i = 2;
  const p = bars(box, alt, { x: [0, 255], ticks: step(0, 200, 50), xlab: "t/h", rows: () => rows.map(([w, v, c]) => [w, v, c, th(v)]) }), out = quiet(box), go = () => { p.redraw(); say(out, big(rows[i][0]) + ": ", [`${num(rows[i][1] / S.grown, 1)} times`], " the list with today's gas output."); };
  hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 6) / 42), 0, rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}

// ---- turn each number by a factor and see who agrees
function whatif(box, alt) {
  const tools = make("div", box, "tools"), F = (v) => `× ${num(v, 2)}`, a = slider(tools, "every rate on the list", 0.5, 5, 0.05, 1, F), b = slider(tools, "every rate of the plane", 0.2, 1.5, 0.05, 1, F), c = slider(tools, "small sites", 0, 1.5, 0.05, 1, F), d = slider(tools, "the satellite's wind", 0.5, 2, 0.05, 1, F), host = make("div", box); let p;
  const rows = () => { const L = row(NEW), P = D.plain, v = (P.seen + P.missed) * b.value + D.lines.small[1] * c.value + D.lines.cows, t = row(PLANE), s = row(OURS), g = (r, x, f, col) => [r, x, (x * f.low) / f.rate, (x * f.high) / f.rate, col]; return [g("the list, with today's gas", L.rate * a.value, L, "f4"), g("the plane's account", v, t, "f1"), g("our fit of TROPOMI", s.rate * d.value, s, "f2")]; };
  p = plot(host, alt, (W) => { const H = 3 * 44 + 44, f = frame(W, H, [lg(8), lg(400)], [0, 3], { yticks: [], left: 8, top: 6, xticks: [10, 20, 50, 100, 200, 400].map((v) => [lg(v), String(v)]), x: "t/h", y: " " }); return [H, f.s + rows().map(([w, x, lo, hi, col], k) => { const y = 6 + k * 44, X = (v) => clamp(f.X(lg(v)), f.X(lg(8)), W - 8); return text(8, y + 14, w, "start", "ink") + `<line x1="${X(lo)}" x2="${X(hi)}" y1="${y + 28}" y2="${y + 28}" stroke="var(--${col})" stroke-width="8" opacity="0.35" stroke-linecap="round"/>` + dot(X(x), y + 28, col, 5); }).join("")]; }); const out = quiet(box);
  const gap = (A, B) => Math.abs(Math.log(A[1] / B[1])) / Math.hypot(Math.log(A[3] / A[2]) / 2 / D.ninety, Math.log(B[3] / B[2]) / 2 / D.ninety);
  const go = () => { p.redraw(); const [A, B, C] = rows(), q = [["the list and the plane", gap(A, B)], ["the list and the satellite", gap(A, C)], ["the plane and the satellite", gap(B, C)]], worst = q.reduce((m, r) => (r[1] > m[1] ? r : m)); say(out, `Furthest apart are ${worst[0]}: `, [`${num(worst[1], 1)} times their error`], worst[1] < 1 ? ". That's agreement." : worst[1] < D.ninety ? ". That can happen by chance." : ". That's rare if both error bars are right."); }; sliding([a, b, c, d], go); go();
}

// ---- gas lost over gas made
function loss(box, alt) {
  const S = D.loss.shares, names = [NEW, "Seen by the plane", PLANE, OURS, TOLD, "TROPOMI, our fit, the year", "MethaneSAT"];
  const tools = make("div", box, "tools"), s = slider(tools, "methane in the gas", 0.6, 0.95, 0.01, 0.8, (v) => pc(v, 0)), host = make("div", box), v = (n) => (S[n] * 0.8) / s.value, p = bars(host, alt, { x: [0, 0.05], ticks: step(0, 0.04, 0.01, (t) => pc(t, 0)), xlab: "methane lost over methane made", rows: () => names.map((n) => [n, v(n), KIND[row(n).kind], pc(v(n), 1)]) }), out = quiet(box);
  const go = () => { p.redraw(); say(out, `The wells of this box make about ${count(round2((D.loss.made * s.value) / 0.8))} t of methane an hour. The plane's account is `, [pc(v(PLANE), 1)], ` of it, and the list ${pc(v(NEW), 1)}.`); }; sliding([s], go); go();
}

// ---- the same numbers, added up in two ways
function together(box, alt) {
  const T = D.together, rows = [[PLANE, row(PLANE)], [OURS, row(OURS)], [TOLD, row(TOLD)]].map(([w, r]) => ({ words: w, half: r.rate, likely: [r.low, r.high], colour: "f4", say: "" }));
  rows.push({ words: "together, error bars as stated", half: T.sky.stated[1], likely: [T.sky.stated[0], T.sky.stated[2]], colour: "f2", say: " It believes every error bar." }, { words: "together, with an error nobody told", half: T.sky.honest[1], likely: [T.sky.honest[0], T.sky.honest[2]], colour: "f1", say: " It learns from the gaps how much is missing." });
  rowsOf(box, alt, rows, { first: 4, x: [30, 225], ticks: step(50, 200, 50), xlab: "t/h", tell: (r) => [big(r.words) + ": ", [th(r.half)], `, ${from([r.likely[0], 0, r.likely[1]])}.${r.say}`] });
}

const FIGURES = { totals, steps, whatif, loss, together };
