// ---- tutorial 28.1: when, how big, seen or not, and misread
const D = DATA, S = D.story, EYE = S.eye, LAW = S.law, SIGMA = Math.exp(LAW.spread), SLIP = Math.exp(EYE.misread), marks = [10, 30, 100, 300, 1000, 3000];

// an hour of flight over leaks of our own
function story(box, alt) {
  const tools = make("div", box, "tools"), wind = slider(tools, "Wind", 1, 12, 0.5, 3, (v) => `${num(v, 1)} m/s`); let what = 0, near = 0, f, p, out, one;
  const seen = () => S.size.map((z, i) => S.luck[i] < sees(EYE, z, wind.value)), read = S.size.map((z, i) => z + SLIP * S.slip[i]);
  const rows = range(1, 3, 1).map((v) => [v, short(10 ** v)]);
  p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [0, 60 * S.hours], [0.8, 3.9], { yticks: [], left: 48, xticks: range(0, 60, 15).map((v) => [v, String(v)]), x: "minutes in the air", y: what ? "kg/h, as the camera reads it" : "kg/h, as it really leaks" }); const on = seen(), y = what ? read : S.size;
    return [H, f.s + rules(f, W, rows) + S.when.map((t, i) => { const X = f.X(60 * t), Y = f.Y(clamp(y[i] / Math.LN10, 0.8, 3.9)); return on[i] ? dot(X, Y, what ? "f1" : "f4", i === near ? 7 : 4.5) : what ? "" : `<circle cx="${X}" cy="${Y}" r="${i === near ? 7 : 4.5}" fill="none" stroke="var(--muted)" stroke-width="1.5"/>`; }).join("")]; });
  pick(tools, ["What happened", "What we get"], 0, (k) => { what = k; go(); });
  key(box, [["f4", "a leak that the camera sees", "dot"], ["muted", "one that it misses", "dot"], ["f1", "a reading", "dot"]]); out = quiet(box); one = quiet(box); const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
  function go() { if (!out) return; wind.put(); p.redraw(); const on = seen(), all = S.size.map(Math.exp), got = read.filter((_, i) => on[i]).map(Math.exp); say(out, `${S.size.length} leaks in this hour, `, [`${got.length} plumes`], ` in the table. The average leak is `, [kgh(mean(all))], `, the average reading `, [kgh(mean(got))], "."); say(one, `Leak ${near + 1}: ${kgh(all[near])}, `, on[near] ? `seen, and read as ${kgh(Math.exp(read[near]))}.` : "missed."); }
  wind.input.addEventListener("input", go); hover(p.svg, (x) => { near = nearest(S.when, f.back(x) / 60); go(); }, () => {}); arrows(p.svg, (d) => { near = clamp(near + d, 0, S.when.length - 1); go(); }); go();
}

// one reading, and the leaks that may lie behind it
function behind(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "The camera reads", 1.5, 3.8, 0.02, 3, (v) => kgh(10 ** v)), u = slider(tools, "Wind", 1, 12, 0.5, 3, (v) => `${num(v, 1)} m/s`), X = range(0.8, 4.2, 0.02), Z = X.map((x) => x * Math.LN10);
  const scaled = (v) => { const m = Math.max(...v); return v.map((q) => q / m); }, belief = () => Z.map((z) => bell(z, LAW.mu, SIGMA) * sees(EYE, z, u.value) * bell(a.value * Math.LN10, z, SLIP));
  const p = plot(box, alt, (W) => { const H = 250, f = frame(W, H, [0.8, 4.2], [0, 1.06], { yticks: [], left: 8, xticks: rateTicks(1, 4), x: "size of the leak, kg/h", y: "how likely" }), c = (v, col, more = "") => line(path(X.map(f.X), scaled(v).map(f.Y)), col, 2.3, more), b = scaled(belief()); return [H, f.s + c(Z.map((z) => bell(z, LAW.mu, SIGMA)), "f4") + c(Z.map((z) => bell(a.value * Math.LN10, z, SLIP)), "f1", 'stroke-dasharray="5 4"') + fill(area(X.map(f.X), X.map(() => f.Y(0)), b.map(f.Y)), "f3", 0.2) + c(belief(), "f3")]; });
  key(box, [["f4", "all leaks"], ["f1", "the reading alone"], ["f3", "the leak behind it"]]); const out = quiet(box), go = () => { a.put(); u.put(); p.redraw(); const b = belief(), t = b.reduce((x, y) => x + y, 0); let s = 0; const q = [0.05, 0.5, 0.95].map((l) => { s = 0; return 10 ** X[b.findIndex((v) => (s += v) >= l * t)]; }); say(out, `A reading of ${kgh(10 ** a.value)} in this wind: the leak is probably `, [kgh(q[1])], ` (${short(q[0])} to ${short(q[2])}).`); };
  for (const e of [a, u]) e.input.addEventListener("input", go); go();
}

// every reading of spring 2024, and what the one likelihood expects
function sizes(box, alt) {
  const E = D.edges, over = (r, c) => (f) => fill(area(r.map((_, k) => f.X(k)), r.map((v) => f.Y(v[0])), r.map((v) => f.Y(v[2]))), c, 0.18) + line(path(r.map((_, k) => f.X(k)), r.map((v) => f.Y(v[1]))), c, 2.4), a = over(D.sizes.flown, "f4"), b = over(D.sizes.seen, "f1");
  barsOf(box, alt, () => [[D.came.bars, "muted"]], { ticks: binTicks(E, marks), xlab: "kg/h", ylab: "leaks in a bin", top: Math.max(...D.sizes.flown.map((v) => v[2])) * 1.04, rows: [0, 100, 200, 300, 400].map((v) => [v, String(v)]), first: 10, more: (f) => a(f) + b(f), keys: [["muted", "readings that came", "dot"], ["f1", "readings that the model expects"], ["f4", "all leaks that flew by, at their real size"]], tell: (i) => [`${short(E[i])} to ${short(E[i + 1])} kg/h: `, [`${D.came.bars[i]} readings`], `, ${num(D.sizes.seen[i][1], 0)} expected, and about `, [`${num(D.sizes.flown[i][1], 0)} leaks`], ` of this size (${num(D.sizes.flown[i][0], 0)} to ${num(D.sizes.flown[i][2], 0)}).`] });
}

// one fault of the camera after the other is left out
function parts(box, alt) {
  const P = D.parts, rows = [["neither", "a camera without faults"], ["sees_all", "it misreads, but sees everything"], ["all", "it misses leaks and misreads them"]].map(([k, w]) => ({ words: w, r: P[k].mean, k, colour: k === "all" ? "f1" : "f4" }));
  spans(box, alt, rows, { x: [150, 350], ticks: [150, 200, 250, 300, 350].map((v) => [v, String(v)]), xlab: "the average leak, kg/h", first: 2, tell: (r) => { const q = P[r.k]; return [`${r.words[0].toUpperCase() + r.words.slice(1)}: the average leak is `, [kgh(q.mean[1])], ` (${ends(q.mean, (v) => num(v, 0))}), and `, [`${num(q.pace[1], 0)} leaks`], ` pass below in an hour of flight (${ends(q.pace, (v) => num(v, 0))}). Together ${num(q.flow[1], 1)} t/h of gas.`]; } });
}

// the windy strips, from the calm ones
function windy(box, alt) {
  const T = D.tests.windy, E = D.edges, tools = make("div", box, "tools"); let k = "all", go, note; pick(tools, ["With missed leaks", "Without"], 0, (i) => { k = ["all", "sees_all"][i]; go && go(); note && tellIt(); }); const q = () => T[k].own_pace;
  go = barsOf(box, alt, () => [[T.came.bars, "muted"]], { ticks: binTicks(E, marks), xlab: "kg/h", ylab: "readings in a bin", top: 92, rows: [0, 25, 50, 75].map((v) => [v, String(v)]), first: 12, more: (f) => { const r = q().bars, c = k === "all" ? "f1" : "f2"; return fill(area(r.map((_, i) => f.X(i)), r.map((v) => f.Y(v[0])), r.map((v) => f.Y(Math.min(v[2], 92)))), c, 0.2) + line(path(r.map((_, i) => f.X(i)), r.map((v) => f.Y(v[1]))), c, 2.4); }, keys: [["muted", "what came", "dot"], ["f1", "forecast, with missed leaks"], ["f2", "forecast, if all leaks were seen"]], tell: (i) => [`${short(E[i])} to ${short(E[i + 1])} kg/h: `, [`${T.came.bars[i]} came`], `, forecast ${num(q().bars[i][1], 0)} (${num(q().bars[i][0], 0)} to ${num(q().bars[i][2], 0)}).`] });
  note = quiet(box); const tellIt = () => say(note, `Plumes: forecast `, [num(q().plumes[1], 0)], ` (${ends(q().plumes, (v) => num(v, 0))}), came `, [String(T.came.plumes)], `. Average reading: forecast `, [num(q().mean[1], 0)], ` kg/h (${ends(q().mean, (v) => num(v, 0))}), came `, [num(T.came.mean, 0)], "."); tellIt();
}

const FIGURES = { story, behind, sizes, parts, windy };
