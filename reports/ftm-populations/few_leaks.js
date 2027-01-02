// ---- tutorial 28.2: a few leaks make most of the gas. Or do they?
const D = DATA, R = D.rates, LN = R.map(Math.log), LAWS = { lognormal: ["a log-normal", "f1"], power_10: ["a power law from 10 kg/h", "f2"], power_50: ["a power law from 50 kg/h", "f2"], laser: ["the laser's list", "f3"] }, marks = [10, 30, 100, 300, 1000, 3000];

// the inverse of Φ, by halving
const quantile = (p) => { let a = -8, b = 8; for (let k = 0; k < 50; k++) { const m = (a + b) / 2; phi(m) < p ? (a = m) : (b = m); } return (a + b) / 2; };

// the share of the gas that the largest leaks make, for a log-normal of any width
function spread(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Spread σ of the sizes", 0.1, 3, 0.01, 1.47, (v) => `${num(v, 2)}, or a factor of ${short(Math.exp(v))}`), top = slider(tools, "The largest", 1, 50, 1, 5, (v) => `${v} % of the leaks`), P = range(0, 100, 1), q = P.map((v) => quantile(clamp(v / 100, 1e-9, 1 - 1e-9))), of = (z) => phi(s.value + z);
  const p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [0, 100], [0, 1.03], { yticks: [], left: 46, xticks: [0, 25, 50, 75, 100].map((v) => [v, `${v} %`]), x: "of the leaks, from the largest down", y: "of the gas" }), t = top.value, g = of(quantile(t / 100)); return [H, f.s + rules(f, W, shareRows) + line(path([f.X(0), f.X(100)], [f.Y(0), f.Y(1)]), "muted", 1.4, 'stroke-dasharray="5 4"') + line(path(P.map(f.X), q.map((z, k) => f.Y(k === 0 ? 0 : k === 100 ? 1 : of(z)))), "f4", 2.4) + dot(f.X(t), f.Y(g), "f1", 6)]; });
  key(box, [["f4", "a log-normal of this spread"], ["muted", "if all leaks were alike"]]); const out = quiet(box), go = () => { s.put(); top.put(); p.redraw(); const g = of(quantile(top.value / 100)); say(out, `The largest ${top.value} % of the leaks make `, [pc(g, 0)], ` of the gas. Two of three leaks lie between ${num(1 / Math.exp(s.value), 2)} and ${num(Math.exp(s.value), s.value < 2 ? 1 : 0)} times the middle one.`); }; for (const e of [s, top]) e.input.addEventListener("input", go); go();
}

// the readings under each law
function laws(box, alt) {
  const E = D.edges, names = Object.keys(LAWS), tools = make("div", box, "tools"); let k = "lognormal", go, note; const words = ["Log-normal", "Power, 10", "Power, 50", "Laser's list"], tell2 = () => say(note, `Under ${LAWS[k][0]} the flights are `, k === "lognormal" ? "as likely as under any law that we tried." : [`${num(D.laws.lognormal.nats - D.laws[k].nats, 0)} nats`], k === "lognormal" ? "" : " less likely than under the log-normal.");
  pick(tools, words, 0, (i) => { k = names[i]; if (go) { go(); tell2(); } });
  go = barsOf(box, alt, () => [[D.came, "muted"]], { ticks: binTicks(E, marks), xlab: "kg/h", ylab: "readings in a bin", top: 262, rows: [0, 50, 100, 150, 200, 250].map((v) => [v, String(v)]), first: 10, more: (f) => line(path(E.slice(1).map((_, i) => f.X(i)), D.laws[k].bars.map((v) => f.Y(Math.min(v, 262)))), LAWS[k][1], 2.4), keys: [["muted", "what came", "dot"], ["f1", "log-normal"], ["f2", "power law"], ["f3", "the laser's list"]], tell: (i) => [`${short(E[i])} to ${short(E[i + 1])} kg/h: `, [`${D.came[i]} came`], `, and ${num(D.laws[k].bars[i], 0)} under ${LAWS[k][0]}.`] });
  note = quiet(box); tell2();
}

// where the gas is, by the size of the leak
function below(box, alt) {
  const from = nearest(R, 0.3), to = nearest(R, 20000), at = range(from, to, 1), X = at.map((i) => R[i]), step = LN[1] - LN[0], gas = (d) => { const t = d.reduce((a, v, i) => a + v * R[i], 0) * step; return at.map((i) => (d[i] * R[i] * Math.LN10) / t); }, G = { lognormal: gas(D.laws.lognormal.density), power_10: gas(D.laws.power_10.density), laser: gas(D.laws.laser.density) }, eye = at.map((i) => D.eye[i]);
  curves(box, alt, { x: X, log: true, ticks: [[1], [10], [100], [1000], [10000, "10 t"]].map(([v, w]) => [v, w]), xlab: "size of the leak, kg/h", ylab: "gas, a factor of ten in size", y: [0, 1.25], rows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), first: nearest(X, 30), lines: () => [{ y: eye, lo: eye.map(() => 0), hi: eye, colour: "muted", dash: true, width: 1.4 }, { y: G.laser, colour: "f3" }, { y: G.power_10, colour: "f2" }, { y: G.lognormal, colour: "f1" }], keys: [["muted", "chance that the plane sees it", "band"], ["f1", "our log-normal"], ["f2", "power law from 10 kg/h"], ["f3", "the laser's list"]], tell: (i) => [`Around ${kgh(X[i])} the plane sees `, [pc(eye[i], 0)], ` of the leaks. Gas in a factor of ten around this size: log-normal `, [pc(G.lognormal[i], 0)], `, power law ${pc(G.power_10[i], 0)}, laser `, [pc(G.laser[i], 0)], "."] });
}

// plane over laser, size by size
function ratio(box, alt) {
  const Q = D.ratio, E = Q.edges, mid = E.slice(1).map((e, i) => Math.sqrt(e * E[i])); let i = 2, f;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [lg(25), lg(3200)], [0, 2], { yticks: [], left: 44, xticks: [[30, "30"], [100, "100"], [300, "300"], [1000, "1,000"], [3000, "3,000"]].map(([v, w]) => [lg(v), w]), x: "kg/h", y: "plumes for each of the laser's sites" }); return [H, f.s + rules(f, W, [0, 0.5, 1, 1.5].map((v) => [v, num(v, 1)])) + line(path(mid.map((m) => f.X(lg(m))), Q.should.map((v) => f.Y(v[1]))), "f1", 2, 'stroke-dasharray="5 4"') + mid.map((m, k) => `<line x1="${f.X(lg(m))}" x2="${f.X(lg(m))}" y1="${f.Y(Q.low[k])}" y2="${f.Y(Q.high[k])}" stroke="var(--f4)" stroke-width="3" opacity="0.4"/>` + dot(f.X(lg(m)), f.Y(Q.ratio[k]), "f4", k === i ? 7 : 5) + `<line x1="${f.X(lg(m)) + 7}" x2="${f.X(lg(m)) + 7}" y1="${f.Y(Q.should[k][0])}" y2="${f.Y(Q.should[k][2])}" stroke="var(--f1)" stroke-width="3" opacity="0.4"/>` + dot(f.X(lg(m)) + 7, f.Y(Q.should[k][1]), "f1", k === i ? 6 : 4)).join("")]; });
  key(box, [["f4", "what came", "dot"], ["f1", "what the camera's eye and ruler should give", "dot"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `${short(E[i])} to ${short(E[i + 1])} kg/h: ${some(Q.plane[i], "plume")} from the plane, ${some(Q.laser[i], "site")} on the laser's list. That's `, [num(Q.ratio[i], 2)], ` (${num(Q.low[i], 2)} to ${num(Q.high[i], 2)}) of the ratio above 300 kg/h. The eye and the ruler say `, [num(Q.should[i][1], 2)], ` (${num(Q.should[i][0], 2)} to ${num(Q.should[i][2], 2)}).`); };
  hover(p.svg, (x) => { i = nearest(mid.map(lg), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, mid.length - 1); go(); }); go();
}

// who makes the gas, for three lists
function top(box, alt) {
  const P = [0, ...D.parts, 1], of = (v) => [0, ...v, 1], sets = [["the plane's readings", of(D.readings), "muted"], ["our log-normal", of(D.laws.lognormal.gas.top[1].map((v) => v[1])), "f1"], ["the laser's sites", of(D.laser.top), "f3"]];
  curves(box, alt, { x: P, ticks: shareRows, xlab: "of the leaks, from the largest down", ylab: "of the gas", y: [0, 1.03], rows: shareRows, first: 3, lines: () => sets.map(([, y, colour]) => ({ y, colour, dots: true })), keys: sets.map(([w, , c]) => [c, w]), tell: (i) => [`The largest ${pc(P[i], 0)}: `, [pc(sets[0][1][i], 0)], ` of the gas in the plane's readings, ${pc(sets[1][1][i], 0)} in our log-normal, `, [pc(sets[2][1][i], 0)], " on the laser's list."] });
}

const FIGURES = { spread, laws, below, ratio, top };
