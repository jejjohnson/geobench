// ---- tutorial 19.5: cut, broken and shared plumes
const D = DATA, { rows, columns } = D.reading, READ = opened(D.reading), [R0, C0] = D.source, px = (m) => (m / 1000) * KM;
const gone = (a, b) => `<rect x="${a}" y="0" width="${Math.max(b - a, 0)}" height="${rows}" fill="var(--ink)" fill-opacity="0.75"/>`;

// ---- the edge
function edge(box, alt) {
  const E = D.edges, x = E.map((e) => e.edge / 1000), N = ["square", "longest", "circle", "lines"], m = bits(D.mask); let i = 1;
  const go = sheet(box, alt, rows, columns, (k) => READ[k], 12000, () => outline(m, rows, columns) + leak(R0, C0) + ruler(rows) + gone(C0 + 0.5 + px(E[i].edge), columns)), host = make("div", box);
  curves(host, alt, { x, first: 1, ticks: [1, 2, 3, 4, 5].map((v) => [v, String(v)]), xlab: "way from the leak to the edge of the picture, km", ylab: "estimated leak over the true one, the middle of many", y: [0.4, 1.2], rows: [0.4, 0.6, 0.8, 1, 1.2].map((v) => [v, v === 1 ? "true" : String(v)]), lines: () => N.map((n) => ({ y: E.map((e) => e.of[n].half), colour: INK[n], dots: true })), keys: N.map((n) => [INK[n], WORDS[n]]), tell: (k) => { i = k; go(); const c = D.cuts[k].of; return [`Cut at ${num(x[k], 1)} km, half of the plumes give more than `, ...N.flatMap((n, j) => [j ? ", " : "", [times(E[k].of[n].half)], ` (${WORDS[n]})`]), ` of their leak. The plume above leaks ${kgh(D.rate)} and gives ${N.map((n) => about(c[n])).join(", ")}.`]; } });
}

// ---- the strip
function strip(box, alt) {
  const S = D.strips, from = C0 + 0.5 + px(D.rule.blind.from), tools = make("div", box, "tools"); let i = 0;
  const go = sheet(box, alt, rows, columns, (k) => READ[k], 12000, () => gone(from, from + px(S[i].wide)) + outline(bits(S[i].all), rows, columns) + leak(R0, C0) + ruler(rows)), out = quiet(box);
  pick(tools, S.map((s) => (s.wide ? `${count(s.wide)} m hidden` : "nothing hidden")), 3, (k) => { i = k; go(); const q = S[k].of; say(out, "First piece alone: ", [kgh(q.first)], ". All pieces, as if there were no hole: ", [kgh(q.naive)], ". All pieces, without the length of the hole: ", [kgh(q.mended)], `. True: ${kgh(D.rate)}.`); });
}
function strips(box, alt) { const S = D.blind, x = S.map((s) => s.wide), N = [["first", "first piece alone", "f3"], ["naive", "all pieces, hole not counted", "f4"], ["mended", "all pieces, without the hole's length", "f1"]]; curves(box, alt, { x, first: 3, ticks: [0, 400, 800, 1200].map((v) => [v, count(v)]), xlab: "width of the hole, m", ylab: "estimated leak over the true one", y: [0.3, 1.3], rows: [0.4, 0.6, 0.8, 1, 1.2].map((v) => [v, v === 1 ? "true" : String(v)]), lines: () => N.map(([n, , c]) => ({ y: S.map((s) => s.of[n].half), lo: n === "naive" ? null : S.map((s) => s.of[n].likely[0]), hi: S.map((s) => s.of[n].likely[1]), colour: c, dots: true })), keys: N.map(([, w, c]) => [c, w]), tell: (i) => [`With a hole of ${count(x[i])} m: `, ...N.flatMap(([n, w], j) => [j ? ", " : "", [times(S[i].of[n].half)], ` (${w}; 8 of 10 between ${times(S[i].of[n].likely[0])} and ${times(S[i].of[n].likely[1])})`]), "."] }); }

// ---- two leaks
function two(box, alt) {
  const S = D.second, v = opened(S.reading), m = bits(S.mask), r = D.rule.second, at = C0 + 0.5 + px(r.at), down = R0 + Math.round(px(r.aside)); let i = 30, f;
  const go = sheet(box, alt, rows, columns, (k) => v[k], 6000, () => outline(m, rows, columns) + `<rect x="${i}" y="0" width="1" height="${rows}" fill="var(--f3)"/>` + leak(R0, C0) + leak(down, Math.floor(at)) + ruler(rows), (_, k) => { i = k; act(); });
  const top = Math.max(...S.through.map((q, k) => (S.way[k] >= D.rule.lines.gap && S.way[k] <= 2 * r.at ? q : 0))) * 1.1, step = top > 10000 ? 5000 : 2500, gap = D.rule.lines.gap, band = (a, b, q, c) => line(path([f.X(C0 + 0.5 + px(a)), f.X(C0 + 0.5 + px(b))], [f.Y(q), f.Y(q)]), c, 3);
  const p = plot(box, alt, (W) => { const H = 230; f = frame(W, H, [0, columns], [0, top], { yticks: [], left: 50, xticks: [0, 1, 2, 3, 4, 5].map((k) => [C0 + 0.5 + k * KM, String(k)]), x: "distance downwind of the first leak, km", y: "flux through the line, kg/h" }); const X = S.through.map((_, k) => f.X(k + 0.5)); return [H, f.s + rules(f, W, range(0, Math.floor(top / step) * step, step).map((k) => [k, count(k)])) + boxed("two", f, W, H, line(path(X, S.through.map((q) => f.Y(q))), "f1", 2)) + band(gap, r.at, S.of.first, "f4") + band(r.at + gap, 2 * r.at, S.of.first + S.of.second, "f2") + upright(f, H, X[i], "f3", "")]; });
  key(box, [["f1", "flux through each line"], ["f4", "mean before the second leak"], ["f2", "mean behind it"]]); const out = quiet(box), act = () => { go(); p.redraw(); say(out, `The line here says ${kgh(S.through[i])}. Before the second leak the mean is `, [kgh(S.of.first)], ", behind it there are ", [kgh(S.of.second)], ` more. True: ${kgh(r.rate)} each. One mask for both gives ${kgh(S.of.one)}.`); };
  hover(p.svg, (x) => { i = clamp(Math.floor(f.back(x)), 0, columns - 1); act(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, columns - 1); act(); }); act();
}
function second(box, alt) { const row = (q, words, colour) => ({ half: q[1], likely: [q[0], q[2]], words, colour }), S = D.seconds; views(box, S.map((s) => (s.ratio === 1 ? "as large" : s.ratio < 1 ? `${s.ratio} of the first` : `${s.ratio} times`)), 2, S.map((s) => (h) => rowsOf(h, alt, [row(s.of.first, "first leak, from the lines before", "f4"), row(s.of.second, `second leak, from the step (true: ${s.ratio})`, "f2"), row(s.of.one, `one mask for both (true: ${1 + s.ratio})`, "f1")], { x: [-0.8, 3.1], ticks: [0, 1, 2, 3].map((t) => [t, String(t)]), first: 1, xlab: "estimate, as a share of the first leak", tell: (r) => [r.words + ": in the middle ", [times(r.half)], `, and 8 of 10 between ${times(r.likely[0])} and ${times(r.likely[1])}.`] }))); }

// ---- published pairs
function shared(box, alt) { views(box, D.shared.map((s) => s.names.join(" and ")), 0, D.shared.map((s) => (h) => { const v = opened(s.reading), { rows: r, columns: c } = s.reading, m = bits(s.mask), go = sheet(h, alt, r, c, (k) => v[k], 2500, () => outline(m, r, c) + s.leaks.map(([a, b], k) => leak(a, b) + label(b - 3, a - 4, s.names[k], "end")).join("") + ruler(r)); go(); key(h, [["f1", "gas, full colour at 2,500 ppm m", "dot"], ["ink", "the published outline"]]); const out = quiet(h); say(out, `The leaks are ${about(s.apart)} m apart. Published masses: ${s.published.map(kg).join(" and ")}. In our map, their circles hold ${s.each.map(kg).join(" and ")}, and `, [kg(s.once)], ` if each pixel counts once. ${count(s.twice)} of ${count(s.pixels)} pixels are in both.`); })); }

const FIGURES = { edge, strip, strips, two, second, shared };
