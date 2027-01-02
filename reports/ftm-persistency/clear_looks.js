// ---- tutorial 26.2: which passes are looks, what they miss, and what fools them
const D = DATA, T = D.days.map(since), LEVEL = pc(D.level, 0), EYE = { p: "a plume", u: "not sure", n: "no plume", x: "nothing to see", f: "something at the well, after the leak ended" };
const ON = D.days.map((_, i) => i).filter((i) => D.leaking[i]), FIRST = ON[0], LAST = ON.at(-1);

// six passes, as changes against the days before the leak
function looks(box, alt) {
  const tools = make("div", box, "tools"), C = D.crops, V = C.map((c) => opened(c.map)), { rows, columns } = C[0].map; let w = 1;
  const go = scene(box, alt, rows, columns, (i) => V[w][i], () => D.full, () => [{ row: rows / 2, column: columns / 2, size: 3 }], () => {}); key(box, [["f1", `the ratio rose by ${D.full} % or more: gas`, "dot"], ["f4", "it fell", "dot"]]); const out = quiet(box);
  pick(tools, C.map((c) => dated(D.days[c.i]).replace(/ \d{4}$/, "")), 1, (k) => { w = k; go(); const i = C[k].i; say(out, `${dated(D.days[i])}, ${D.leaking[i] ? "during the leak" : i < FIRST ? "before the leak" : "after the leak ended"}. Cloud by the scene's label: ${num(D.clouds[i], 0)} %. The detector reads `, [`${num(D.reading[i], 1)} t/h`], ` at the well, and ${num(D.noise[i], 1)} at a typical empty place: `, [D.look[i] ? (D.hit[i] ? "a plume" : "no plume") : "not a look"], `. By eye: ${EYE[D.eye[i]]}.`); });
}

// what an empty place reads on each pass
function noise(box, alt) {
  let i = FIRST, f; const ticks = [0.3, 1, 3, 10], ys = D.noise, lo = lg(Math.min(...ys)) - 0.1, hi = lg(Math.max(...ys)) + 0.1, hue = (k) => (!D.look[k] ? "f4" : D.hit[k] ? "f1" : "f2");
  const draw = (by) => (h) => { const cloud = by === "cloud", p = plot(h, alt, (W) => { const H = 280, x = cloud ? D.clouds : T; f = frame(W, H, cloud ? [-3, 103] : [T[0] - 4, T.at(-1) + 4], [lo, hi], { yticks: [], left: 44, xticks: cloud ? [0, 25, 50, 75, 100].map((v) => [v, `${v} %`]) : monthTicks(T[0], T.at(-1), W < 480 ? 3 : 2), x: cloud ? "cloud, by the scene's own label" : "day of the pass", y: "what an empty place reads, t/h" }); return [H, f.s + rules(f, W, ticks.map((v) => [lg(v), String(v)])) + line(path([f.L, W - f.R], [f.Y(lg(D.usable)), f.Y(lg(D.usable))]), "ink", 1.3, 'stroke-dasharray="5 4"') + ys.map((v, k) => `<circle cx="${f.X(x[k]).toFixed(1)}" cy="${f.Y(lg(v)).toFixed(1)}" r="${k === i ? 6 : 3.6}" fill="var(--${hue(k)})" stroke="var(--paper)"/>`).join("")]; }); key(h, [["f4", "not a look", "dot"], ["f1", "a look, and a plume at the well", "dot"], ["f2", "a look, and no plume", "dot"]]); const out = quiet(h), go = () => { p.redraw(); say(out, `${dated(D.days[i])}: an empty place reads `, [`${num(ys[i], 1)} t/h`], `, the label says ${num(D.clouds[i], 0)} % cloud, and by eye there is ${EYE[D.eye[i]]}. ${D.look[i] ? "A look." : `Above ${D.usable} t/h: not a look.`}`); };
    hover(p.svg, (px, py) => { const x = cloud ? D.clouds : T, d = (k) => Math.hypot(f.X(x[k]) - px, f.Y(lg(ys[k])) - py); i = x.reduce((a, _, k) => (d(k) < d(a) ? k : a), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, ys.length - 1); go(); }); go(); const c = D.clouds_wrong; if (cloud) say(quiet(h), `While the well leaked, `, [String(c.cloudy_but_look)], ` passes with a label above ${D.labels[0]} % were fine, and `, [String(c.clear_but_not)], ` with less than ${D.labels[1]} % were not.`); };
  views(box, ["by day", "by the cloud label"], 0, [draw("day"), draw("cloud")]);
}

// leaks of our own: how often they are seen
function misses(box, alt) {
  const P = D.planted, names = ["calmest third of the looks", "middle third", "noisiest third"], hue = ["f3", "f4", "f2"];
  curves(box, alt, { x: P.rates, log: true, first: P.rates.findIndex((r) => r >= P.half), ticks: [0.5, 1, 2, 5, 10, 30].map((v) => [v, String(v)]), xlab: "the leak we put in, t/h", ylab: "seen", y: [0, 1.03], rows: shareRows, lines: () => [...P.by_noise.map((y, k) => ({ y, colour: hue[k], dots: true, width: 1.8 })), { y: P.cloudy, colour: "f1", dots: true, dash: true, width: 1.8 }], keys: [...names.map((w, k) => [hue[k], w]), ["f1", "passes that we don't count as looks (dashed)"]], tell: (i) => [`${P.rates[i]} t/h: seen in `, [pc(P.seen[i], 0)], ` of ${count(P.leaks)} looks (${P.by_noise.map((y) => pc(y[i], 0)).join(", ")} from calm to noisy), and in ${pc(P.cloudy[i], 0)} of the passes that are no looks.`] });
  say(quiet(box), "A leak is seen half of the time if it is ", [`${num(P.half, 1)} times`], ` what an empty place reads. The reading is typically ${pc(1 - Math.exp(P.bias), 0)} too low, and we correct for it. What is left scatters by ${pc(Math.exp(P.spread) - 1, 0)}. The curve has β₀ = ${num(P.curve[0], 1)} and β₁ = ${num(P.curve[1], 1)}.`);
}

// the places where nothing leaks
function alarms(box, alt) {
  const F = D.false, A = F.at, most = Math.max(...F.by_place); let i = F.by_place.indexOf(most), f;
  views(box, ["on the map", "counted"], 0, [(h) => { const p = plot(h, alt, (W) => { const H = Math.min(W, 380), lo = Math.min(...A.flat()) - 8, hi = Math.max(...A.flat()) + 8; f = frame(W, H, [lo, hi], [lo, hi], { yticks: [], left: 8, xticks: [], x: `${num(((hi - lo) * D.pixel) / 1000, 1)} km from side to side`, y: " " }); const Y = (r) => f.Y(lo + hi - r); return [H, f.s + `<path d="M${f.X(D.source[1]) - 6},${Y(D.source[0])}h12M${f.X(D.source[1])},${Y(D.source[0]) - 6}v12" stroke="var(--ink)" stroke-width="2.5"/>` + text(f.X(D.source[1]), Y(D.source[0]) - 12, "the well", "middle", "ink") + A.map(([r, c], k) => `<circle cx="${f.X(c)}" cy="${Y(r)}" r="${2 + 1.5 * Math.sqrt(F.by_place[k])}" fill="var(--${k === i ? "f1" : "f2"})" opacity="${k === i ? 1 : 0.6}"/>`).join("")]; }); const out = quiet(h), go = () => { p.redraw(); say(out, `At this place, where nothing leaks, `, [`${F.by_place[i]} of ${F.looks}`], ` looks show a plume. A larger dot is more of them.`); }; hover(p.svg, (x, y) => { const lo = Math.min(...A.flat()) - 8, hi = Math.max(...A.flat()) + 8, d = (k) => Math.hypot(f.X(A[k][1]) - x, f.Y(lo + hi - A[k][0]) - y); i = A.reduce((a, _, k) => (d(k) < d(a) ? k : a), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, A.length - 1); go(); }); go(); },
  (h) => { const B = Array.from({ length: most + 1 }, (_, k) => F.by_place.filter((v) => v === k).length), E = B.map((_, k) => F.places * binomial(k, F.looks, F.share)); barsOf(h, alt, () => [[B.map((v) => Math.sqrt(v)), "f2"], [E.map((v) => Math.sqrt(v)), "f4"]], { ticks: range(0, most, 10).map((v) => [v, String(v)]), rows: [0, 1, 4, 16, 36].map((v) => [Math.sqrt(v), String(v)]), xlab: `false alarms in ${F.looks} looks`, ylab: "places (the scale is squeezed)", first: 0, keys: [["f2", "what we count", "dot"], ["f4", "if every place were alike", "dot"]], tell: (k) => [`${k} false alarms: `, [some(B[k], "place")], `, and ${num(E[k], 1)} if all places were alike, with ${pc(F.share)} each time.`] }); }]);
}

// the same record, corrected step by step
function steps(box, alt) {
  const C = D.counts, E = D.by_eye, W = D.well, pub = D.published, eye = E.p.looks / C.looks.n, sure = (E.p.looks + E.u.looks) / C.looks.n, row = (words, half, likely, colour, tell) => ({ words, half, likely, colour, tell });
  rowsOf(box, alt, [
    row("plumes over passes", C.passes.share, C.passes.range, "f4", `${C.passes.k} plumes in ${C.passes.n} passes, clouds and all`),
    row("plumes over looks", C.looks.share, C.looks.range, "f4", `${C.looks.k} plumes in ${C.looks.n} looks`),
    row("corrected by the formula", D.simple, [D.simple, D.simple], "f2", `with ${pc(D.false.share)} false alarms and ${pc(D.chance, 0)} of its leaks seen`),
    row("hidden state: size and noise of every look", W.range[1], [W.range[0], W.range[2]], "f1", `with false alarms of ${pc(D.worse, 0)} instead, ${pc(W.worse[1], 0)}`),
    row("our eyes, on the same looks", (eye + sure) / 2, [eye, sure], "f3", `${E.p.looks} sure plumes, and ${E.u.looks} where we weren't sure`),
    row("the published eyes, on clear passes", pub.seen / pub.clear, [pub.seen / pub.clear, pub.seen / pub.clear], "f3", `${pub.seen} of ${pub.clear}`),
  ], { first: 3, x: [0.55, 1.02], ticks: [0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, pc(v, 0)]), xlab: "share of the time that the well leaks", tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: `, [pc(r.half, 0)], r.likely[1] > r.likely[0] ? ` (${pc(r.likely[0], 0)} to ${pc(r.likely[1], 0)}), ` : ", ", `${r.tell}.`] });
  const miss = C.looks.n - C.looks.k, off = C.off; say(quiet(box), `The hidden state puts the leak at ${num(W.centre, 1)} t/h, give or take ${pc(Math.exp(W.wide) - 1, 0)}. Of the ${miss} empty looks it takes `, [num(W.missed, 0)], ` for misses, and ${num(W.expected_false, 1)} of the plumes for false alarms. By eye, ${E.p.hits} of the ${C.looks.k} plumes are sure, ${E.u.hits} unsure and ${E.n.hits + E.x.hits} wrong.`);
  say(quiet(box), `Before and after the leak the detector calls `, [`${off.k} of ${off.n}`], ` looks a plume, all of them after the end, where a flame burns at the well. It calls ${C.cloudy.k} of the ${C.cloudy.n} passes that are no looks.`);
}

// what 84 of 106 says about two unknowns
function ridge(box, alt) {
  const A = D.alone, S = D.well.shares, R = S.map((_, i) => i).filter((i) => i % 2 === 0), C = A.chances.map((_, i) => i).filter((i) => i % 2 === 0); let hit = null, f;
  const p = plot(box, alt, (W) => { const H = Math.min(W * 0.85, 360); f = frame(W, H, [0, 1], [0, 1.03], { yticks: [], left: 44, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), x: "chance to see the leak", y: "share of the time it leaks" }); const w = f.X(2 / A.chances.length) - f.X(0) + 0.6, h = f.Y(0) - f.Y(2 / S.length) + 0.6; return [H, f.s + R.map((r) => C.map((c) => (A.fits[r][c] < D.faint ? "" : `<rect x="${(f.X(A.chances[c]) - w / 2).toFixed(1)}" y="${(f.Y(S[r]) - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="var(--f1)" opacity="${A.fits[r][c]}"/>`)).join("")).join("") + rules(f, W, shareRows) + upright(f, H, f.X(D.chance), "f4") + text(f.X(D.chance) - 6, f.Y(0.08), "what our planted leaks say", "end") + (hit ? dot(f.X(hit[0]), f.Y(hit[1]), "ink", 5) : "")]; });
  key(box, [["f1", `pairs that fit ${D.counts.looks.k} of ${D.counts.looks.n}`, "dot"]]); const out = quiet(box), go = () => { p.redraw(); const [c, s] = hit, q = s * c + (1 - s * c) * D.false.share; say(out, `On ${pc(s, 0)} of the time and seen in ${pc(c, 0)} of it: you'd expect `, [`${num(q * D.counts.looks.n, 0)} plumes`], ` in ${D.counts.looks.n} looks. We have ${D.counts.looks.k}.`); }; const set = (x, y) => { hit = [clamp(f.back(x), 0, 1), clamp(f.up(y), 0, 1)]; go(); }; hover(p.svg, set, () => {}); arrows(p.svg, (d) => { hit = [clamp(hit[0] + 0.02 * d, 0, 1), hit[1]]; go(); }); hit = [D.chance, D.simple]; go();
}

// the plan's site: 40 % of the time, seen half of the time
function fifteen(box, alt) {
  const E = D.example, tools = make("div", box, "tools"), a = slider(tools, "On", 0.05, 1, 0.05, E.share, (v) => pc(v, 0)), b = slider(tools, "Seen when on", 0.1, 1, 0.05, E.chance, (v) => pc(v, 0)), c = slider(tools, "Looks", 5, 60, 1, E.looks, (v) => String(v)); const host = make("div", box); let k0 = null;
  const P = () => range(0, c.value, 1).map((k) => binomial(k, c.value, a.value * b.value)), ends = (q) => { let s = 0, lo = null, hi = 0; q.forEach((v, k) => { s += v; if (lo == null && s >= (1 - D.level) / 2) lo = k; if (s < (1 + D.level) / 2) hi = k + 1; }); return [lo, hi]; };
  const draw = () => { host.replaceChildren(); const q = P(), [lo, hi] = ends(q), n = c.value, s = (k) => k / n / b.value; barsOf(host, alt, () => [[q, (k) => (k >= lo && k <= hi ? "f4" : "f2")]], { ticks: range(0, n, n > 30 ? 10 : n > 15 ? 5 : 3).map((v) => [v, String(v)]), rows: [0, 0.1, 0.2, 0.3, 0.4].map((v) => [v, pc(v, 0)]).filter(([v]) => v <= Math.max(...q) * 1.06), xlab: `plumes in ${n} looks`, ylab: "chance", first: Math.round(n * a.value * b.value), more: (f, W, H) => upright(f, H, f.X(n * a.value * b.value), "f1"), keys: [["f4", `${LEVEL} of the answers`, "dot"], ["f1", "what we'd expect"]], tell: (k) => [`${k} plumes come up in ${pc(q[k])} of such records, and the formula says `, [pc(s(k), 0)], s(k) > 1 ? ", which can't be" : "", `. ${LEVEL} of the answers lie between `, [`${pc(s(lo), 0)} and ${pc(s(hi), 0)}`], `. Never seen at all: ${pc(q[0])}.`] }); }; for (const e of [a, b, c]) e.input.addEventListener("input", () => { e.put(); draw(); }); draw();
}

// made records with a known share
function trial(box, alt) {
  const L = [...new Set(D.trial.map((r) => r.looks))]; views(box, L.map((n) => `${n} looks`), 1, L.map((n) => (h) => { const R = D.trial.filter((r) => r.looks === n), W2 = R.map((r) => r.share); curves(h, alt, { x: W2, first: 2, ticks: W2.map((v) => [v, pc(v, 0)]), xlab: "the share that we put in", ylab: "the share that comes out", y: [0, 1.03], rows: shareRows, lines: () => [{ y: W2, colour: "ink", dash: true, width: 1.2 }, { y: R.map((r) => r.counted.middle), colour: "f4", dots: true }, { y: R.map((r) => r.hidden.middle), colour: "f1", dots: true }], keys: [["ink", "right (dashed)"], ["f4", "plumes over looks"], ["f1", "hidden state"]], tell: (i) => [`${pc(W2[i], 0)} put in: counting says ${pc(R[i].counted.middle, 0)}, and its range holds the truth in ${pc(R[i].counted.holds, 0)}. The hidden state says `, [pc(R[i].hidden.middle, 0)], `, and holds it in `, [pc(R[i].hidden.holds, 0)], `. Its range is typically ${num(100 * R[i].width, 0)} points wide.`] }); }));
}

const FIGURES = { looks, noise, misses, alarms, steps, ridge, fifteen, trial };
