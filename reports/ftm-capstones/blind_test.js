// ---- tutorial 35.5: error bars over a meter
const D = DATA, A = D.answer, T = D.teams, YEAR = { "2021_1": "2021", "2022_1": "2022", "2021_2": "2021, told the wind", "2022_2": "2022, told the wind" }, ids = Object.keys(YEAR);
const gasInk = (g, t) => { const o = rgb("f1"), b = rgb("f4"), p = rgb("panel"), a = clamp(Math.abs(t), 0, 1), c = t > 0 ? o : b; return p.map((v, k) => v + (c[k] - v) * a); };
const rimOf = (m, side) => (i) => { const r = Math.floor(i / side), c = i % side; return m[i] === "1" && [[0, 1], [1, 0], [0, -1], [-1, 0]].some(([a, b]) => m[(r + a) * side + c + b] !== "1"); };

// the picture of the test field, and the rates that fit it
function answer(box, alt) {
  const side = A.gas.columns, g = opened(A.gas), l = opened(A.light), rim = rimOf(A.mask, side), tools = make("div", box, "tools"); let mode = 0;
  const go = picture(box, alt, side, side, (i) => (rim(i) ? rgb("ink") : mode ? grey((l[i] - 50) / 1.1) : gasInk(0, g[i] / 1500)), () => {}); pick(tools, ["gas", "photo"], 0, (k) => { mode = k; go(); });
  const X = A.parts, n = X.length; let i = Math.floor(n / 2), f; const share = X.map((_, k) => 0.005 + (0.99 * k) / (n - 1));
  const p = plot(box, "how likely it is that the leak is smaller than each rate", (W) => { const H = 210; f = frame(W, H, [lg(150), lg(2600)], [0, 1], { yticks: [], left: 44, xticks: [200, 500, 1000, 2000].map((v) => [lg(v), count(v)]), x: "kg/h", y: "chance that the leak is smaller" }); return [H, f.s + rules(f, W, shareRows) + upright(f, H, f.X(lg(X[i])), "muted") + boxed("blind0", f, W, H, line(path(X.map((v) => f.X(lg(v))), share.map(f.Y)), "f1", 2.4)) + `<line x1="${f.X(lg(A.bar.likely[0]))}" x2="${f.X(lg(A.bar.likely[1]))}" y1="${f.Y(0.5)}" y2="${f.Y(0.5)}" stroke="var(--f1)" stroke-width="5" opacity="0.5"/>` + dot(f.X(lg(A.bar.half)), f.Y(0.5), "f1", 6)]; });
  const out = quiet(box), tell = () => { p.redraw(); say(out, `The leak is smaller than ${kgh(X[i])} with a chance of `, [pc(share[i], 0)], `. Our bar: ${kgh(A.bar.half)}, 90 % between ${about(A.bar.likely[0])} and ${about(A.bar.likely[1])}.`); };
  hover(p.svg, (x) => { i = nearest(X.map(lg), f.back(x)); tell(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 2 * d, 0, n - 1); tell(); }); tell();
}

// every bar over its meter, and a knob that makes the bars longer
function bars(box, alt) {
  const tools = make("div", box, "tools"), more = make("div", box, "tools"), s = slider(more, "Make every bar longer", 0.5, 4, 0.1, 1, (v) => `× ${num(+v, 1)}`), wide = 1.645; let w = ids[0], i = 3, f, R = [];
  const load = () => { R = T[w].rows.map((r) => ({ team: r[0], sat: r[1], day: r[2].slice(0, 10), rate: r[3], said: r[4], lo: r[5], hi: r[6] })).sort((a, b) => a.said / a.rate - b.said / b.rate); i = Math.min(i, R.length - 1); };
  const ends_ = (r) => [Math.max(r.said - wide * s.value * (r.said - r.lo), 1), r.said + wide * s.value * (r.hi - r.said)], ok = (r) => { const [a, b] = ends_(r); return a <= r.rate && r.rate <= b; };
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [-1, R.length], [lg(0.08), lg(12)], { yticks: [], left: 44, xticks: [], x: "answers, the lowest first", y: "answer over the meter" }); const Y = (v) => f.Y(clamp(lg(v), lg(0.08), lg(12))); return [H, f.s + rules(f, W, [0.1, 0.3, 1, 3, 10].map((v) => [lg(v), `× ${short(v)}`])) + `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(1)}" y2="${Y(1)}" stroke="var(--ink)" stroke-width="1.6"/>` + R.map((r, k) => { const [a, b] = ends_(r), c = ok(r) ? "f4" : "f2"; return `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${Y(a / r.rate)}" y2="${Y(b / r.rate)}" stroke="var(--${c})" stroke-width="${k === i ? 6 : 3}" opacity="${k === i ? 1 : 0.55}"/>` + dot(f.X(k), Y(r.said / r.rate), c, k === i ? 6 : 3); }).join("")]; });
  key(box, [["f4", "a 90 % bar that holds the meter"], ["f2", "one that misses it"], ["ink", "the meter"]]); const out = quiet(box), go = () => { s.put(); p.redraw(); const r = R[i], n = R.filter(ok).length; say(out, `${r.team} with ${r.sat}, ${r.day}: said ${kgh(r.said)}, the meter ${kgh(r.rate)}. The bars hold `, [`${n} of ${R.length}`], `, or ${pc(n / R.length, 0)}.`); };
  s.input.addEventListener("input", go); hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, R.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); });
  pick(tools, ids.map((k) => YEAR[k]), 0, (k) => { w = ids[k]; load(); go(); });
}

// what bars promise and what they hold
function coverage(box, alt) {
  const L = D.levels, tools = make("div", box, "tools"); let told = 0, i = 2; const host = make("div", box); let go;
  const now = () => (told ? ["2021_2", "2022_2"] : ["2021_1", "2022_1"]).map((k) => T[k]);
  go = curves(host, alt, { x: L, ticks: L.map((v) => [v, pc(v, 0)]), xlab: "what the bar promises", ylab: "what it holds", y: [0.1, 1.03], rows: shareRows.slice(1), first: i, lines: () => { const [a, b] = now(); return [{ y: L, colour: "ink", dash: true, width: 1.4 }, { y: a.holds, lo: a.range[0], hi: a.range[1], colour: "f4", dots: true }, { y: b.holds, lo: b.range[0], hi: b.range[1], colour: "f1", dots: true }]; }, keys: [["f4", "the test of 2021"], ["f1", "the test of 2022"], ["ink", "honest bars"]], tell: (k) => { const [a, b] = now(); return [`Bars that promise ${pc(L[k], 0)} hold the meter in `, [pc(a.holds[k], 0)], " in 2021 and in ", [pc(b.holds[k], 0)], " in 2022."]; } });
  pick(tools, ["blind", "told the wind"], 0, (k) => { told = k; go(); });
}

// nine passes of Sentinel-2 through our own chain
function passes(box, alt) {
  const P = D.passes, side = P[0].signal.columns, S = P.map((q) => opened(q.signal)); let i = 0, f; const day = (q) => dated(q.when.slice(0, 10).replaceAll("-", ""));
  const go0 = picture(box, alt, side, side, (k) => { const r = Math.floor(k / side) - side / 2, c = (k % side) - side / 2, ring = Math.abs(Math.hypot(r, c) - 7) < 0.6; return ring ? rgb("ink") : gasInk(0, S[i][k] / 8); }, () => {});
  key(box, [["f1", "darker where methane absorbs, full colour at 8 %", "dot"], ["f4", "brighter", "dot"], ["ink", "the pad"]]);
  const p = plot(box, "our rate and its range for each pass, and what the meter read", (W) => { const H = 250; f = frame(W, H, [-0.6, P.length - 0.4], [lg(90), lg(40000)], { yticks: [], left: 52, xticks: P.map((q, k) => [k, q.when.slice(2, 4) === "21" ? "’21" : "’22"]), x: "nine passes", y: "kg/h" }); return [H, f.s + rules(f, W, [100, 300, 1000, 3000, 10000, 30000].map((v) => [lg(v), count(v)])) + P.map((q, k) => `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${f.Y(lg(q.likely[0]))}" y2="${f.Y(lg(q.likely[1]))}" stroke="var(--${q.seen ? "f1" : "muted"})" stroke-width="${k === i ? 9 : 5}" opacity="0.45"/>` + dot(f.X(k), f.Y(lg(q.half)), q.seen ? "f1" : "muted", k === i ? 6 : 4) + `<line x1="${f.X(k - 0.32)}" x2="${f.X(k + 0.32)}" y1="${f.Y(lg(q.rate))}" y2="${f.Y(lg(q.rate))}" stroke="var(--ink)" stroke-width="2.6"/>`).join("")]; });
  key(box, [["f1", "a plume, and our 90 % bar"], ["muted", "no plume, and what may have been missed"], ["ink", "the meter"]]); const out = quiet(box), go = () => { go0(); p.redraw(); const q = P[i]; say(out, `${day(q)}: the meter read ${kgh(q.rate)}. We say `, [q.seen ? kgh(q.half) : "no plume"], `, 90 % between ${kgh(q.likely[0])} and ${kgh(q.likely[1])}.`); };
  const step = make("div", box, "tools"); button(step, "previous pass", () => { i = (i + P.length - 1) % P.length; go(); }); button(step, "next pass", () => { i = (i + 1) % P.length; go(); }); hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, P.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}

const FIGURES = { answer, bars, coverage, passes };
