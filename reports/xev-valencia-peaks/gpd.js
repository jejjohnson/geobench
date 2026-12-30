// ---- tutorial 5.1: the law of the excess
const U = DATA.record.line, PLACE = DATA.place, D = days(), PEAKS = PLACE.map((i) => D.x[i]), EXCESS = PEAKS.map((v) => v - U), BEST = DATA.best, MEAN = EXCESS.reduce((t, v) => t + v, 0) / EXCESS.length;

// ---- the storms, and by how much they pass the line: after the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  let how = "rain", i = PEAKS.indexOf(Math.max(...PEAKS)), f; const [A, B] = DATA.record.years, show = choose(box, [["rain", "The rain"], ["excess", "Only what's above the line"]], how, (v) => { how = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 320 : 380, side = W < 480 ? 50 : 80, top = how === "rain" ? 280 : 250, base = how === "rain" ? U : 0; f = frame(W - side, H, [A - 0.5, B + 1.5], [0, top], { yticks: range(0, 250, 50), xticks: decades(A, B, W - side), x: "year", y: how === "rain" ? "rain of the day, mm" : "excess, mm" });
    const w = 10, bins = range(0, 240, w).map((e) => EXCESS.filter((v) => v >= e && v < e + w).length), most = Math.max(...bins); let s = f.s + (how === "rain" ? cloud(f, D, 0) : "");
    PLACE.forEach((q, j) => { const x = f.X(D.at(q)), y = f.Y(base + EXCESS[j]); s += `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.Y(base)}" y2="${y.toFixed(1)}" stroke="var(--f4)" stroke-width="1" opacity="0.45"/>` + dot(x, y, j === i ? "f1" : "f4", j === i ? 5 : 2.6); });
    s += `<line x1="${f.L}" x2="${W - side - f.R}" y1="${f.Y(base)}" y2="${f.Y(base)}" stroke="var(--f1)" stroke-width="2"/>`;
    bins.forEach((n, k) => { if (n) s += `<rect x="${W - side}" width="${((n / most) * (side - 4)).toFixed(1)}" y="${f.Y(base + (k + 1) * w).toFixed(1)}" height="${(f.Y(0) - f.Y(w) - 1).toFixed(1)}" fill="var(--f4)" opacity="0.7"/>`; });
    return [H, s];
  });
  const out = quiet(box); key(box, [["muted", "a day", "dot"], ["f4", "the peak of a storm", "dot"], ["f1", "the line"]]);
  const go = () => { p.redraw(); say(out, `${D.named(PLACE[i])}: ${mm(PEAKS[i], 1)} of rain, so an excess of `, [mm(EXCESS[i], 1)], `. The mean of all ${EXCESS.length} is ${mm(MEAN, 1)}.`); };
  hover(p.svg, (x) => { const t = f.back(x); i = PLACE.reduce((b, q, j) => (Math.abs(D.at(q) - t) < Math.abs(D.at(PLACE[b]) - t) ? j : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, PLACE.length - 1); go(); }); show();
}

// ---- two numbers, by hand
function hand(box, alt) {
  const tools = make("div", box, "tools"), sg = slider(tools, "Scale σ", 8, 45, 0.5, 26, (v) => mm(v, 1)), sh = slider(tools, "Shape ξ", -0.3, 0.8, 0.01, 0, (v) => num(v, 2)), g = spaced(box); button(g, "The best one", () => { sg.value = BEST[0]; sh.value = BEST[1]; go(); }); button(g, "The exponential", () => { sg.value = MEAN; sh.value = 0; go(); });
  const w = 6, xs = range(0, 130, 0.5), bins = range(0, 126, w).map((e) => EXCESS.filter((v) => v >= e && v < e + w).length / EXCESS.length / w), fit = (s, x) => EXCESS.reduce((t, e) => t + Math.log(thick(e, s, x)), 0);
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [0, 130], [0, 0.056], { yticks: [], left: 6, xticks: range(0, 120, 20).map((v) => [v, String(v)]), x: "excess, mm", y: "how common it is" }), s = sg.value, x = sh.value; let t = f.s;
    bins.forEach((v, k) => { t += `<rect x="${(f.X(k * w) + 0.5).toFixed(1)}" width="${(f.X(w) - f.X(0) - 1).toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)" opacity="0.5"/>`; });
    return [H, t + inBox("ha", f, W, H, line(path(xs.map(f.X), xs.map((e) => f.Y(Math.min(thick(e, s, x), 0.2)))), "f2", 2.8))];
  });
  const out = quiet(box); key(box, [["f4", `the ${EXCESS.length} storms (${EXCESS.filter((v) => v >= 130).length} are further right)`, "band"], ["f2", "your law"]]);
  const go = () => { sg.put(); sh.put(); p.redraw(); const s = sg.value, x = sh.value, off = BEST[2] - fit(s, x), far = EXCESS.length * passes(150 - U, s, x); if (!Number.isFinite(off)) say(out, "This law has a ceiling at ", [mm(U - s / x)], ", and some storms had more. So it's impossible."); else say(out, off < 0.05 ? "This is the best one. " : `${num(off, 1)} nats behind the best one. `, "It expects ", [num(far, 1)], " storms with more than 150 mm. There were ", [String(PEAKS.filter((v) => v > 150).length)], "."); };
  sg.input.oninput = sh.input.oninput = go; go();
}

// ---- raise the line: the law moves, nobody fits again
function raise(box, alt) {
  const r = slider(make("div", box, "tools"), "Higher line", Math.ceil(U), 100, 1, 50, (v) => mm(v)); let unit = "mm"; const show = choose(box, [["mm", "In mm"], ["mean", "In units of the scale"]], unit, (v) => { unit = v; go(); }), { scale, shape } = DATA.draws;
  const now = () => { const v = r.value, e = PEAKS.filter((q) => q > v).map((q) => q - v).sort((a, b) => a - b), s = scale.map((a, j) => a + shape[j] * (v - U)), one = rangeOf(s)[0]; return { v, e, s, one }; };
  const p = plot(box, alt, (W) => {
    const { v, e, s, one } = now(), k = unit === "mm" ? 1 : one, end = unit === "mm" ? 200 : 6, H = 310, xs = range(0, end, end / 100), f = frame(W, H, [0, end], [-2.5, 0], { yticks: [], left: 44, xticks: (unit === "mm" ? range(0, 200, 50) : range(0, 6, 1)).map((q) => [q, String(q)]), x: unit === "mm" ? "how far above the higher line, mm" : "how far above it, in units of its scale", y: "share of the storms that go further" });
    let t = f.s; for (const [q, w] of [[1, "100 %"], [0.3, "30 %"], [0.1, "10 %"], [0.03, "3 %"], [0.01, "1 %"]]) t += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(Math.log10(q))}" y2="${f.Y(Math.log10(q))}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(Math.log10(q)) + 4, w, "end");
    const band = xs.map((q) => rangeOf(s.map((a, j) => passes(q * k, a, shape[j]))).map((c) => f.Y(Math.max(Math.log10(Math.max(c, 1e-9)), -4)))), px = xs.map(f.X);
    t += inBox("ra", f, W, H, fill(area(px, band.map((b) => b[1]), band.map((b) => b[2])), "f2", 0.2) + line(path(px, band.map((b) => b[0])), "f2", 2.4) + line(path(px, xs.map((q) => f.Y(-(q * k) / MEAN / Math.LN10))), "f3", 1.6, 'stroke-dasharray="5 4"') + e.map((q, j) => dot(f.X(q / k), f.Y(Math.log10((e.length - j - 0.5) / e.length)), "f4", 2.8)).join("")); return [H, t];
  });
  const out = quiet(box); key(box, [["f4", "storms above the higher line", "dot"], ["f2", "the first law, moved up, with 90 %"], ["f3", "exponential from the first line (dashed)"]]);
  const go = () => { r.put(); p.redraw(); const { e, s } = now(), b = rangeOf(s), m = rangeOf(s.map((a, j) => a / (1 - shape[j]))); say(out, `${e.length} storms are above ${mm(r.value)}. The scale there is `, [mm(b[0])], `. They go ${mm(e.reduce((t, q) => t + q, 0) / e.length)} further on average, and the law says `, [`${mm(m[0])}`], ` (${both(m)}).`); }; r.input.oninput = go; show();
}

// ---- other laws, cut higher and higher
function parents(box, alt) {
  let who = "normal"; const NAMES = { uniform: "Uniform", normal: "Normal", exponential: "Exponential", lognormal: "Log-normal", student: "Student t" }, P = DATA.parents, n = P.laws.normal.rows.length, show = choose(box, Object.entries(NAMES), who, (v) => { who = v; go(); }), share = (q) => (q >= 0.01 ? `${num(100 * q, 0)} %` : `1 in ${count(1 / q)}`), r = slider(make("div", box, "tools"), "Values above the line", 0, n - 1, 1, 1, (j) => share(P.laws.normal.rows[j].share));
  const p = plot(box, alt, (W) => {
    const H = 310, row = P.laws[who].rows[r.value], f = frame(W, H, [0, 8], [-3, 0], { yticks: [], left: 48, xticks: range(0, 8, 2).map((q) => [q, String(q)]), x: "excess, in units of its mean", y: "share of the excesses that go further" }); let t = f.s;
    for (const [q, w] of [[0, "100 %"], [-1, "10 %"], [-2, "1 %"], [-3, "0.1 %"]]) t += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(q)}" y2="${f.Y(q)}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(q) + 4, w, "end");
    const px = P.at.map(f.X), y = (c) => f.Y(Math.log10(Math.max(c, 1e-6)));
    return [H, t + inBox("pa", f, W, H, line(path(px, P.at.map((q) => y(Math.exp(-q)))), "f3", 1.6, 'stroke-dasharray="5 4"') + line(path(px, P.at.map((q) => y(passes(q, row.scale, row.shape)))), "f2", 6, 'opacity="0.45"') + line(path(px, row.passed.map(y)), "ink", 1.8))];
  });
  const out = quiet(box); key(box, [["ink", "the law, above the line"], ["f2", "the closest generalised Pareto"], ["f3", "exponential (dashed)"]]);
  const go = () => { r.put(); p.redraw(); const L = P.laws[who], s = (v) => num(v, 2); say(out, `${NAMES[who]}, with ${share(L.rows[r.value].share)} above the line: the closest shape is `, [s(L.rows[r.value].shape)], `. For a line that goes up for ever it's `, [s(L.limit)], "."); }; r.input.oninput = go; show();
}

// ---- every storm where the law puts it
function straight(box, alt) {
  let who = "gpd", i = EXCESS.length - 1, f; const S = DATA.straight, n = S.seen.length, at = S.seen.map((_, j) => n / (n - j - 0.5)), NAMES = { gpd: "Generalised Pareto", exponential: "Exponential" }, show = choose(box, Object.entries(NAMES), who, (v) => { who = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [0, Math.log10(700)], [0, 400], { yticks: range(0, 400, 100), xticks: logTicks([1, 3, 10, 30, 100, 300]), x: "one storm in so many", y: "goes this far above the line, mm" }); const px = at.map((v) => f.X(Math.log10(v))), [lo, hi] = S[who + "_ends"], c = who === "gpd" ? "f2" : "f3";
    return [H, f.s + inBox("st", f, W, H, fill(area(px, lo.map(f.Y), hi.map(f.Y)), c, 0.2) + line(path(px, S[who].map(f.Y)), c, 2.2) + S.seen.map((v, j) => dot(px[j], f.Y(v), "f4", j === i ? 5 : 2.6)).join(""))];
  });
  const out = quiet(box); key(box, [["f4", "a storm", "dot"], ["f2", "generalised Pareto"], ["f3", "exponential"], ["muted", "90 % of made-up records", "band"]]);
  const go = () => { p.redraw(); const [lo, hi] = S[who + "_ends"], off = S.seen.filter((v, j) => v < lo[j] || v > hi[j]).length; say(out, `The storm of rank ${n - i} goes `, [mm(S.seen[i])], ` above the line. This law says ${mm(S[who][i])} (${num(lo[i], 0)} to ${num(hi[i], 0)}). ${off} of ${n} storms are outside the band.`); };
  hover(p.svg, (x) => { const v = 10 ** f.back(x); i = at.reduce((b, q, j) => (Math.abs(Math.log(q / v)) < Math.abs(Math.log(at[b] / v)) ? j : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, n - 1); go(); }); show();
}

const FIGURES = { record, hand, raise, parents, straight };
