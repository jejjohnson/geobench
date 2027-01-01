// ---- tutorial 20.5: train once, answer at once
const D = DATA, { rows, columns } = D.reading, READ = opened(D.reading), SEEDS = [1, 2, 3];
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length, all = (kind, get) => SEEDS.map((s) => get(D.of[`${kind}_${s}`]));
const WAYS = [["ragged", "network, ragged plumes", "f3"], ["even", "network, smooth plumes", "f1"]];

// ---- clouds
function clouds(box, alt) {
  const S = D.station, go = sheet(box, alt, rows, columns, (i) => READ[i], 3000, () => ""); go(); key(box, [["f1", "gas, full colour at 3,000 ppm m", "dot"]]);
  const V = [["sampler", S.sampled, "the sampler, as if the plume were smooth"], ["sampler, plume's error added", S.own, "the sampler, and the plume's own error"], ["network", S.ragged_1, "the network"]], host = make("div", box), top = part([...V[0][1][0], ...V[1][1][0], ...V[2][1][0]], 0.985) * 1.1;
  views(host, V.map((v) => v[0]), 2, V.map(([, [rate, wind], words]) => (h) => { cloud(h, alt, [{ wind, rate, colour: "f4" }], [D.wind, D.rate], { top }); key(h, [["f4", "draws", "dot"], ["ink", "the truth", "dot"]]); say(quiet(h), `${words[0].toUpperCase() + words.slice(1)}: `, [kgh(part(rate, 0.5))], ` in the middle, 8 of 10 between ${about(part(rate, 0.1))} and ${about(part(rate, 0.9))}. True: ${kgh(D.rate)}.`); }));
}

// ---- learning
function learn(box, alt) {
  const P = D.paths, n = P[0].path.length, x = range(1, n, 1).map((k) => k * 50), low = Math.min(...P.flatMap((p) => p.path)) - 0.1, one = (kind) => P.filter((p) => p.kind === kind);
  curves(box, alt, { x: x.slice(2), first: n - 3, ticks: [1000, 2000, 3000, 4000].map((v) => [v, count(v)]), xlab: "steps of 128 pictures", ylab: "how surprised it is by the truth", y: [low, 1.2], rows: [-2, -1.5, -1, -0.5, 0, 0.5, 1].filter((v) => v > low).map((v) => [v, num(v, 1)]), lines: () => WAYS.flatMap(([k, , colour]) => one(k).map((p) => ({ y: p.path.slice(2), colour, width: 1.6 }))), keys: WAYS.map(([, w, c]) => [c, w]), tell: (i) => [`After ${count(x[i + 2])} steps: `, ...WAYS.flatMap(([k, w], j) => [j ? ", " : "", [num(mean(one(k).map((p) => p.path[i + 2])), 2)], ` (${w})`]), ". Each one on its own kind of plume."] });
}

// ---- promises
function held(box, alt) { const line_ = ([k, words, colour]) => ({ words, colour, held: D.levels.map((_, i) => mean(all(k, (o) => o.held[i]))) }); promise(box, alt, D.levels, [...WAYS.map(line_), { words: "fit, with the plume's own error", colour: "f4", held: D.of.fit.held }]); }

// ---- ranks
function ranks(box, alt) {
  const V = [["network, ragged", "ragged"], ["network, smooth", "even"]]; views(box, V.map((v) => v[0]), 0, V.map(([words, k]) => (h) => { const R = all(k, (o) => o.ranks), n = R[0].length, c = R[0].map((_, i) => mean(R.map((r) => r[i]))), total = c.reduce((a, b) => a + b, 0), top = Math.max(45, ...c) * 1.1; const p = plot(h, alt, (W) => { const H = 220, f = frame(W, H, [0, n], [0, top], { yticks: [], left: 40, xticks: [[0, "0"], [n / 2, "half"], [n, "all"]], x: "share of the draws that lie below the truth", y: "pictures" }), s = top > 100 ? 50 : 10; return [H, f.s + rules(f, W, range(0, Math.floor(top / s) * s, s).map((v) => [v, String(v)])) + c.map((v, i) => `<rect x="${f.X(i) + 1}" width="${f.X(1) - f.X(0) - 2}" y="${f.Y(v)}" height="${f.Y(0) - f.Y(v)}" fill="var(--${k === "even" ? "f1" : "f3"})"/>`).join("") + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(total / n)}" y2="${f.Y(total / n)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`]; }); key(h, [["ink", "as it should be (dashed)"]]); say(quiet(h), "In ", [pc((c[0] + c[n - 1]) / total, 0)], ` of the 200 pictures, the truth lies in the outermost fifth of the draws. It should be 20 %.`); }));
}

// ---- race
function race(box, alt) {
  const S = D.seconds, time = (s) => (s < 0.1 ? `${num(1000 * s, s < 1e-3 ? 2 : s < 0.01 ? 1 : 0)} ms` : `${num(s, 1)} s`), R = [["network, ragged plumes", mean(all("ragged", (o) => o.off)), S.net, "f3"], ["network, smooth plumes", mean(all("even", (o) => o.off)), S.net, "f1"], ["fit of 20.1", D.of.fit.off, S.fit, "f4"], ["fit, knowing which winds exist", D.of.fit_in.off, S.fit, "f2"], ["sampler of 20.3", null, S.sampler, "f2"]];
  let i = 0, f; const X = [lg(1e-5), lg(1000)], p = plot(box, alt, (W) => { const high = 40, H = R.length * high + 46; f = frame(W, H, X, [0, 4], { yticks: [], left: 8, top: 6, right: 10, xticks: [[lg(1e-4), "0.1 ms"], [lg(1e-2), "10 ms"], [lg(1), "1 s"], [lg(100), "100 s"]], x: "time for one picture", y: " " }); return [H, f.s + R.map(([w, , s, c], k) => { const y = 6 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 14, w, "start", "ink") + `<rect x="${f.X(X[0])}" y="${y + 20}" width="${f.X(lg(s)) - f.X(X[0])}" height="10" rx="3" fill="var(--${c})"/>` + text(Math.min(f.X(lg(s)) + 6, W - 50), y + 29, time(s), "start"); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const [w, off, s] = R[i]; say(out, `${w[0].toUpperCase() + w.slice(1)}: `, [time(s)], " for a picture", ...(off == null ? [". On the same plumes it agrees with the fit."] : [", and off by ", [pc(off, 0)], " with a wind that is 30 % off."])); }, on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / 40), 0, R.length - 1); go(); }; p.svg.style.touchAction = "pan-y"; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

// ---- a wind that is wrong for everybody
function told(box, alt) { const L = D.leans; curves(box, alt, { x: L.map((l) => l.factor), log: true, first: 0, ticks: L.map((l) => [l.factor, num(l.factor, l.factor % 1 ? 1 : 0)]), xlab: "wind that it is told, over the true one", ylab: "its answer over the truth", y: [0.4, 2.1], rows: [0.5, 1, 1.5, 2].map((v) => [v, v === 1 ? "true" : num(v, 1)]), lines: () => [{ y: L.map((l) => l.factor), colour: "muted", dash: true }, { y: L.map((l) => l.leak), colour: "f3", dots: true }, { y: L.map((l) => l.wind), colour: "f2", dots: true }], keys: [["muted", "an answer that believes the wind (dashed)"], ["f3", "the network's leak"], ["f2", "the network's wind"]], tell: (i) => [`Told ${num(L[i].factor, 1)} times the true wind, it says `, [`${num(L[i].wind, 2)} times`], " the true wind and ", [`${num(L[i].leak, 2)} times`], " the true leak."] }); }

// ---- beyond
function beyond(box, alt) { const B = D.beyond; curves(box, alt, { x: B.map((b) => b.rate), log: true, first: 3, ticks: [[1500], [5000], [15000], [40000], [100000]].map(([v]) => [v, v >= 1000 ? `${v / 1000}k` : String(v)]), xlab: "true leak, kg/h", ylab: "estimated leak over the true one", y: [0, 1.8], rows: [0, 0.5, 1, 1.5].map((v) => [v, v === 1 ? "true" : String(v)]), lines: () => [{ y: B.map((b) => b.ratio[1]), lo: B.map((b) => b.ratio[0]), hi: B.map((b) => b.ratio[2]), colour: "f3", dots: true }], more: (f, W, H) => upright(f, H, f.X(lg(20000)), "f1", ""), keys: [["f3", "network, ragged plumes"], ["f1", "largest leak it has learned from"]], tell: (i) => [`At ${kgh(B[i].rate)} it gives `, [times(B[i].ratio[1])], " times the leak in the middle, and its 80 % bar holds ", [pc(B[i].held, 0)], " of the time."] }); }

// ---- published
function real(box, alt) { views(box, D.published.map((p) => p.name), 0, D.published.map((p) => (h) => { const q = (v, words, colour) => ({ half: v[1], likely: [v[0], v[2]], words, colour }), R = [q([p.rate - 1.28 * p.spread, p.rate, p.rate + 1.28 * p.spread], "Carbon Mapper", "f2"), q([D.fits[p.name][0], D.fits[p.name][2], D.fits[p.name][1]], "posterior of 20.3", "f4"), ...SEEDS.map((s) => q(p[`ragged_${s}`], `network ${s}, ragged plumes`, "f3")), q(p.even_1, "network 1, smooth plumes", "f1")], top = Math.max(...R.map((r) => r.likely[1])) * 1.08, step = [200, 500, 1000, 2000, 5000].find((s) => top / s < 6) || 10000; rowsOf(h, alt, R, { x: [0, top], ticks: range(0, Math.floor(top / step) * step, step).map((t) => [t, count(t)]), first: 2, xlab: "leak, kg/h", tell: (r) => [`Plume ${p.name}, ${r.words}: `, [kgh(r.half)], `, ${share8(r.likely)}.`] }); })); }

const FIGURES = { clouds, learn, held, ranks, race, told, beyond, real };
