// ---- tutorial 21.2: the fires ink, the model f4, a map of past fires f1
const RAW = Object.fromEntries(Object.entries(DATA.raw).map(([k, v]) => [k, unpack(v, Float32Array)])), RATE = Array.from(unpack(DATA.rate, Uint16Array), (q) => q / 100), FIRES = places(DATA.fires);

// ---- the land, and the fires on it
function land(box, alt) {
  const SCALE = { people: [5, 3000, "5", "3,000", true], trees: [0, 60, "0", "60"], steep: [2, 120, "2", "120", true], height: [0, 1200, "0", "1,200"], crops: [0, 60, "0", "60"], rate: [0.2, 60, "0.2", "60", true] }; let which = "people", seen = true, show = false, c = cellAt(...[159.9, 464.6]);
  const pick = choose(box, [...Object.entries(SAY), ["rate", "The fit"]], which, (k) => { which = k; if (show) go(); }), t = make("div", box, "group"), b = button(t, "Hide the fires", () => { seen = !seen; b.textContent = seen ? "Hide the fires" : "Show the fires"; go(); });
  const map = country(box, alt, () => { const [a, z, lo, hi, log] = SCALE[which], v = which === "rate" ? RATE : RAW[which]; return [{ title: which === "rate" ? "fires in 100 km² and summer" : UNIT[which], ends: [lo, hi], shade: (i) => (log ? logs(v[i], a, z) : (v[i] - a) / (z - a)), over: (g) => (seen ? specks(FIRES.map((p) => [g.X(p[0]), g.Y(p[1])]), "ink", 1.7, 0.6) : "") + ringAt(g, COUNTRY.x[c], COUNTRY.y[c], 6) }]; }, 480);
  const out = quiet(box), go = () => { map.redraw(); say(out, `The square at the ring (${townOf(COUNTRY.x[c], COUNTRY.y[c])}): ${count(RAW.people[c])} people in a km², ${num(RAW.trees[c], 0)} % under trees, ${count(RAW.height[c])} m high. The fit expects `, [`${num(RATE[c], 1)} fires`], " in 100 km² and summer."); }; map.onPlace((x, y) => { c = cellAt(x, y); go(); }); show = true; pick();
}

// ---- the fires along one feature
function response(box, alt) {
  let which = "people", show = false; const pick = choose(box, Object.entries(SAY), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 290, B = DATA.bins[which], n = B.at.length, top = Math.max(...B.seen, ...B.fitted) * 1.1, step = top > 12 ? 5 : top > 6 ? 2 : 1, f = frame(W, H, [-0.6, n - 0.4], [0, top], { yticks: [], left: 34, xticks: [0, 3, 6, 9, 11].map((i) => [i, count(B.at[i] * (which === "crops" ? 100 : 1))]), x: UNIT[which] + ", each bar has the same land", y: "fires in 100 km² and summer" }), w = ((W - 40) / n) * 0.72; return [H, f.s + rows(f, W, range(0, Math.floor(top / step) * step, step).map((v) => [v, v])) + B.seen.map((v, i) => `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--muted)" opacity="0.45"/>`).join("") + line(path(B.fitted.map((_, i) => f.X(i)), B.fitted.map(f.Y)), "f4", 2.6) + B.fitted.map((v, i) => dot(f.X(i), f.Y(v), "f4", 4)).join("")]; });
  key(box, [["muted", "the fires of 2001 to 2010", "band"], ["f4", "the fit with all five features"]]); const out = quiet(box), go = () => { p.redraw(); const B = DATA.bins[which], n = B.at.length - 1; say(out, "From the lowest twelfth of the land to the highest: ", [`${num(B.seen[0], 1)} to ${num(B.seen[n], 1)} fires`], ` in 100 km² and summer. The fit says ${num(B.fitted[0], 1)} to ${num(B.fitted[n], 1)}.`); }; show = true; pick();
}

// ---- the slopes, and three ways to say how sure they are
function slopes(box, alt) {
  const WAYS = [["fit", "the fit's own", "f4", 9], ["summers", "summers drawn again", "f3", 3], ["squares", "squares of land drawn again", "f1", -3]], N = DATA.names;
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [-0.25, 1.3], [N.length - 0.4, -0.6], { yticks: [], left: 88, xticks: [0, 0.5, 1].map((v) => [v, v]), x: "slope, for one step of the feature's spread", y: " " }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)" stroke-width="1.5"/>`; N.forEach((k, i) => { s += text(82, f.Y(i) + 4, SAY[k], "end", "ink"); WAYS.forEach(([w, , c, up]) => { const y = f.Y(i) - up + 3, a = DATA.slope[i], d = DATA.z90 * DATA.sd[w][i]; s += line(`M${f.X(a - d).toFixed(1)} ${y}H${f.X(a + d).toFixed(1)}`, c, 3) + dot(f.X(a), y, c, 3.4); }); }); return [H, s]; });
  key(box, WAYS.map(([, w, c]) => [c, w])); const out = quiet(box), i = N.indexOf("trees"), r = N.map((_, k) => DATA.sd.squares[k] / DATA.sd.fit[k]); p.redraw(); say(out, "90 % ranges. With whole squares of 50 km drawn again they're ", [`${num(Math.min(...r), 0)} to ${num(Math.max(...r), 0)} times`], " as long as the fit's own. Then trees could go either way.");
}

// ---- hidden summers, hidden squares
function scores(box, alt) {
  let which = "summers", show = false; const pick = choose(box, [["summers", "Hidden summers"], ...DATA.hidden.map((v) => [`squares ${v}`, `${v} km squares`])], which, (k) => { which = k; if (show) go(); }), ROWS = [["people", "people alone", "f4"], ["steep", "rough ground alone", "f4"], ["trees", "trees alone", "f4"], ["all", "all five", "f4"], ["bends", "all five, with bends", "f4"], ...DATA.widths.map((v) => [`map ${v}`, `past fires, ${v} km`, "f1"])];
  const p = plot(box, alt, (W) => { const H = 62 + ROWS.length * 25, f = frame(W, H, [-1, 1.3], [ROWS.length - 0.4, -0.6], { yticks: [], left: 134, xticks: [-1, -0.5, 0, 0.5, 1].map((v) => [v, num(v, 1)]), x: "gain over an even map, nats a fire", y: " " }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)" stroke-width="1.5"/>`; ROWS.forEach(([k, w, c], i) => { const [m, a, b] = DATA.scores[k][which], cut = (v) => f.X(clamp(v, -1, 1.3)); s += text(128, f.Y(i) + 4, w, "end", "ink") + (m < -1 ? text(f.X(-1) + 2, f.Y(i) + 4, `← ${num(m, 1)}`, "start") : line(`M${cut(a).toFixed(1)} ${f.Y(i)}H${cut(b).toFixed(1)}`, c, 3, 'opacity="0.5"') + dot(f.X(m), f.Y(i), c, 4.5)); }); return [H, s]; });
  key(box, [["f4", "a model of the land", "dot"], ["f1", "a map of past fires, by the width of its bumps", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const best = Math.max(...DATA.widths.map((v) => DATA.scores[`map ${v}`][which][0])), a = DATA.scores.all[which][0], lead = DATA.lead[which].all_over_map, where = which === "summers" ? "In hidden summers" : `In hidden squares of ${which.slice(8)} km`; say(out, `${where} the land has `, [`${num(a, 2)} nats`], ` a fire, and the best map of past fires `, [num(best, 2)], `. The difference is ${num(Math.abs(lead[0]), 2)}, `, [lead[1] > 0 ? "and the land is ahead" : lead[2] < 0 ? "and the map is ahead" : "and its range includes zero"], "."); }; show = true; pick();
}

// ---- squares of 20 km: expected and counted
function boxes(box, alt) {
  const B = DATA.boxes, S = DATA.side, ids = B.x.map((_, i) => i).filter((i) => B.model[i] >= DATA.least), at20 = new Map(B.x.map((x, i) => [`${Math.floor(x / S)},${Math.floor(B.y[i] / S)}`, i])), of = (x, y) => at20.get(`${Math.floor(x / S)},${Math.floor(y / S)}`), ratio = (i) => Math.log2((B.seen[i] + 0.5) / (B.model[i] + 0.5)); let j = of(159.9, 464.6);
  const map = country(box, alt, () => [{ title: "counted, against expected", ends: ["¼", "× 4"], tint: twoSides, shade: (c) => { const i = of(COUNTRY.x[c], COUNTRY.y[c]); return i === undefined || B.model[i] < DATA.least ? null : (ratio(i) + 2) / 4; }, over: (g) => ringAt(g, B.x[j], B.y[j], 7) }], 470);
  const out = quiet(box), go = () => { map.redraw(); say(out, `The square near the ring (${townOf(B.x[j], B.y[j])}): `, [`${num(B.model[j], 0)} fires expected, ${B.seen[j]} came`], ` in the five hidden summers. In ${B.inside} of ${B.many} squares the count is in the 90 % range.`); }; map.onPlace((x, y) => { const i = of(x, y); if (i !== undefined) { j = i; go(); } }); go();
}

// ---- L once more, with the land in the null
function clumps(box, alt) {
  const K = DATA.k, x = K.r.slice(1), p = plot(box, alt, (W) => { const H = 280, f = frame(W, H, [0, 50], [-2, 38], { yticks: [], left: 32, xticks: [0, 10, 20, 30, 40, 50].map((v) => [v, v]), x: "distance r, km", y: "L(r) − r, km" }), px = x.map(f.X), [a, b] = K.band; return [H, f.s + rows(f, W, [0, 10, 20, 30].map((v) => [v, v])) + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "muted", 2, dashed) + fill(`${path([...px, ...[...px].reverse()], [...b.map(f.Y), ...[...a].reverse().map(f.Y)])}Z`, "f4", 0.4) + line(path(px, K.mean.map(f.Y)), "f4", 1.6) + line(path(px, K.seen.slice(1).map(f.Y)), "ink", 2.6)]; });
  key(box, [["ink", `the fires of ${DATA.year}`], ["f4", "drawn from the fit", "band"], ["muted", "an even map"]]); const out = quiet(box), i = K.r.findIndex((v) => v >= 20); p.redraw(); say(out, `At 20 km the fires are at ${num(K.seen[i], 1)} km, and patterns from the fit at `, [`${num(K.mean[i - 1], 1)} km`], ". So the five features explain part of the clumping.");
}

const FIGURES = { land, response, slopes, scores, boxes, clumps };
