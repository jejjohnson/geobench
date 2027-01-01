// ---- tutorial 26.3: from a share of looks to events a day
const D = DATA, hours = (h) => (h < 48 ? `${short(h)} ${h === 1 ? "hour" : "hours"}` : `${short(h / 24)} days`), gapOf = (d) => (d < 1 / 24 ? `${num(d * 1440, 0)} minutes` : d < 0.8 ? `${num(d * 24, 1)} hours` : `${num(d, 1)} days`);

// the two laws, side by side
function limit(box, alt) {
  const P = D.pieces, m = D.expected; views(box, [`${P[0].looks} looks`, ...P.slice(1, 5).map((p) => `${p.looks}`), "how far apart"], 0, [...P.slice(0, 5).map((q) => (h) => barsOf(h, alt, () => [[q.chances, "f4"], [D.poisson, "f1"]], { ticks: range(0, D.events.length - 1, 2).map((v) => [v, String(v)]), xlab: "leaks seen in the whole time", ylab: "chance", top: 0.37, rows: [0, 0.1, 0.2, 0.3].map((v) => [v, pc(v, 0)]), first: 3, keys: [["f4", `binomial: ${q.looks} looks, each with a leak in ${pc(m / q.looks, m / q.looks < 0.1 ? 1 : 0)}`, "dot"], ["f1", "Poisson", "dot"]], tell: (k) => [`${k} leaks: `, [pc(q.chances[k])], ` by the binomial law and `, [pc(D.poisson[k])], ` by Poisson's. All in all the two differ by ${pc(q.apart)}.`] })),
    (h) => curves(h, alt, { x: P.map((p) => p.looks), log: true, first: 2, ticks: P.map((p) => [p.looks, count(p.looks)]).filter((_, k) => k !== 1), xlab: "looks in the same time", ylab: "how far the two laws are apart", y: [0, 0.24], rows: [0, 0.1, 0.2].map((v) => [v, pc(v, 0)]), lines: () => [{ y: P.map((p) => p.apart), colour: "f1", dots: true }], tell: (i) => [`${count(P[i].looks)} looks: `, [pc(P[i].apart, 2)], ` of the chance lies in the wrong place.`] })]);
}

// one leak, counted by a satellite that comes more or less often
function starts(box, alt) {
  const W = D.well, n = W.hit.length, tools = make("div", box, "tools"), K = W.kept.map((k) => k.every), s = slider(tools, "Use", 0, K.length - 1, 1, 0, (v) => (v === 0 ? "every look" : `every ${K[v]}${K[v] === 2 ? "nd" : K[v] === 3 ? "rd" : "th"} look`));
  const p = plot(box, alt, (w) => { const per = w < 480 ? 27 : 53, size = w / per, lines = Math.ceil(n / per), high = 30, m = K[s.value]; let prev = 0, out = ""; for (let i = 0; i < n; i++) { const x = (i % per) * size, y = 14 + Math.floor(i / per) * high, used = i % m === 0, h = W.hit[i]; out += `<rect x="${x + 0.8}" y="${y}" width="${size - 1.6}" height="14" rx="2" fill="var(--${h ? "f1" : "f4"})" opacity="${used ? 1 : 0.16}"/>`; if (used) { if (h && !prev) out += `<path d="M${x + size / 2 - 4},${y - 8}h8l-4,6z" fill="var(--ink)"/>`; prev = h; } } return [lines * high + 8, out]; });
  key(box, [["f1", "a plume", "dot"], ["f4", "no plume", "dot"], ["ink", "“a new leak”, if we count starts", "dot"]]); const out = quiet(box), go = () => { s.put(); p.redraw(); const q = W.kept[s.value]; say(out, `${num(q.looks, 0)} looks: `, [`${num(q.starts, 1)} starts`], ` on average, and a share of `, [pc(q.share, 0)], `. In truth one leak, ten months long.`); }; s.input.addEventListener("input", go); go();
}

// the rate that depends on who counts
function gaps(box, alt) {
  const G = D.gaps, X = G.map((g) => g.gap); curves(box, alt, { x: X, log: true, first: 0, ticks: [[1 / 144, "10 min"], [1 / 24, "1 h"], [0.25, "6 h"], [1, "1 day"], [6, "6 days"]], xlab: "time between two looks", ylab: "“new leaks” a day at a source", y: [-1.6, 1.5], rows: [[-1, "0.1"], [0, "1"], [1, "10"]], lines: () => [{ y: G.map((g) => lg(g.rate)), colour: "f1", dots: true }], tell: (i) => [`Looks about ${gapOf(X[i])} apart: after an empty one, the next saw a plume in `, [`${G[i].new} of ${G[i].pairs}`], ` cases (${pc(G[i].share, 0)}). That would make `, [`${short(G[i].rate)} new leaks`], " a day."] });
}

// one source, and the stretch of time that its looks cover
function covered(box, alt) {
  const S = D.source, R = S.rates; let i = R.findIndex((r) => r.spell === D.used_spell); const tools = make("div", box, "tools");
  const p = plot(box, alt, (W) => { const H = 120, end = Math.ceil(Math.max(...S.days)) + 0.5, f = frame(W, H, [-0.5, end], [0, 1], { yticks: [], left: 8, xticks: range(0, end, 3).map((v) => [v, String(v)]), x: "days since the first flight", y: "each look, and the hours before it that count" }), w = R[i].spell / 24; return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0.1)}" y2="${f.Y(0.1)}" stroke="var(--rule)"/>` + S.days.map((d, k) => { const c = S.seen[k] ? "f1" : "f4"; return `<rect x="${f.X(Math.max(d - w, -0.5))}" width="${f.X(d) - f.X(Math.max(d - w, -0.5))}" y="${f.Y(0.62)}" height="${f.Y(0.1) - f.Y(0.62)}" fill="var(--${c})" opacity="0.28"/><line x1="${f.X(d)}" x2="${f.X(d)}" y1="${f.Y(0.9)}" y2="${f.Y(0.1)}" stroke="var(--${c})" stroke-width="2.4"/>`; }).join("")]; });
  key(box, [["f1", "saw a plume"], ["f4", "saw nothing"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; say(out, `If a leak lasts ${hours(r.spell)}, the ${S.looks} looks watch `, `${num(24 * r.covered, 0)} hours`, `, or `, [`${num(24 * r.watched, 0)} hours`], ` if we take off the ${pc(1 - S.seen_again, 0)} that a look misses. Hours that two looks share count once. ${some(r.leaks, "leak")} in that time make `, [`${short(r.rate)} a day`], ` (${short(r.range[0])} to ${short(r.range[1])}). The share of the time stays ${pc(S.on, 0)}.`); }; pick(tools, R.map((r) => hours(r.spell)), i, (k) => { i = k; go(); });
}

// made sources: does the range hold the rate?
function trial(box, alt) {
  const T = D.trial, R = T.runs, X = R.map((r) => r.spell), ticks = X.map((v) => [v, String(v)]); views(box, ["the range", "the rate"], 0, [(h) => curves(h, alt, { x: X, log: true, first: 3, ticks, xlab: "how long a leak lasts, in gaps between two looks", ylab: "the range holds the true rate", y: [0, 1.03], rows: shareRows, lines: () => [{ y: R.map((r) => r.holds), colour: "f1", dots: true }], more: (f, W) => line(path([f.L, W - f.R], [f.Y(D.level), f.Y(D.level)]), "ink", 1.2, 'stroke-dasharray="5 4"'), tell: (i) => [`Leaks that last ${X[i]} ${X[i] === 1 ? "gap" : "gaps"}: the range for the rate holds the truth in `, [pc(R[i].holds, 0)], ` of ${T.looks}-look records. It promised ${pc(D.level, 0)}.`] }),
    (h) => curves(h, alt, { x: X, log: true, first: 3, ticks, xlab: "how long a leak lasts, in gaps between two looks", ylab: "leaks that begin, per gap", y: [-2.1, 1.3], rows: [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"]], lines: () => [{ y: R.map((r) => lg(r.true)), colour: "ink", dash: true, width: 1.3 }, { y: R.map((r) => lg(r.middle)), colour: "f1", dots: true }, { y: R.map((r) => lg(r.counted)), colour: "f4", dots: true }], keys: [["ink", "the truth (dashed)"], ["f1", "hits over the time really watched"], ["f4", "starts that we'd count"]], tell: (i) => [`Leaks that last ${X[i]} ${X[i] === 1 ? "gap" : "gaps"}: truly `, [short(R[i].true)], ` begin per gap. Hits over the time watched say ${short(R[i].middle)}, ${pc(D.level, 0)} of the records between ${short(R[i].spread[0])} and ${short(R[i].spread[1])}. Counting starts says `, [short(R[i].counted)], "."] })]);
}

const FIGURES = { limit, starts, gaps, covered, trial };
