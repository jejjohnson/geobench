// ---- tutorial 14.4: a network with a narrow door, and a flow
const [NX, NY] = D.size, NONE = -32768;

// ---- how narrow
function doors(box, alt) {
  const tools = make("div", box, "tools"), R = D.doors, X = R.map((r) => lg(r.code)); let i = 5, what = 0, f;
  const S = [["miss", [0, 8], [0, 2, 4, 6, 8], (r) => 100 * r.miss, "the miss, % of the light"], ["false", [0, 1100], [0, 250, 500, 750, 1000], (r) => r.false, "false gas in a pixel, ppm·m"], ["kept", [0, 105], [0, 25, 50, 75, 100], (r) => 100 * r.kept, "of a plume that is left, %"], ["honest", [0, 2400], [0, 500, 1000, 1500, 2000], (r) => r.honest, "false gas for each unit of plume that is left, ppm·m"]];
  const p = plot(box, alt, (W) => { const [, y, t, v, w] = S[what], H = 270; f = frame(W, H, [-0.04, X.at(-1) + 0.04], y, { yticks: t, left: 42, top: 26, xticks: R.map((r) => [lg(r.code), r.code]), x: "numbers behind the door", y: w }); return [H, f.s + boxed("do", f, W, H, line(path(X.map(f.X), R.map((r) => f.Y(v(r.patterns)))), "f4", 2.2) + line(path(X.map(f.X), R.map((r) => f.Y(v(r.door)))), "f2", 2.8)) + upright(f, H, f.X(X[i]), "ink") + dot(f.X(X[i]), f.Y(clamp(v(R[i].door), ...y)), "f2", 4.5) + dot(f.X(X[i]), f.Y(clamp(v(R[i].patterns), ...y)), "f4", 4.5)]; });
  key(box, [["f2", "the network"], ["f4", "as many patterns, without a network"]]); const out = quiet(box);
  const go = () => { p.redraw(); const q = R[i].door; say(out, `With a door of ${R[i].code} the network misses `, [`${num(100 * q.miss, 1)} %`], " of the light, keeps ", [pc(q.kept, 0)], " of the plume, and a pixel shows ", [gasWords(Number(q.false.toPrecision(2)))], " of false gas."); };
  pick(tools, ["the miss", "the false gas", "the plume", "all in all"], 0, (n) => { what = n; go(); });
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); });
}

// ---- the tail of the score
function tail(box, alt) {
  const s = slider(make("div", box, "tools"), "Call it a plume above", 1, 6, 1, 3, (v) => `${v} standard deviations`), Q = [0.158655, 0.02275, 0.0013499, 3.167e-5, 2.867e-7, 9.866e-10];
  const p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [0.8, 6.2], [-7, 0], { yticks: [], left: 70, top: 26, xticks: range(1, 6, 1).map((v) => [v, v]), x: "standard deviations", y: "pixels above that, without any gas" }), y = (v) => f.Y(Math.max(lg(Math.max(v, 1e-12)), -7)); return [H, f.s + rules(f, W, [[0, "all"], [-2, "1 in 100"], [-4, "1 in 10⁴"], [-6, "1 in 10⁶"]]) + boxed("ta", f, W, H, line(path(range(1, 6, 1).map(f.X), Q.map((v) => f.Y(lg(v)))), "ink", 1.8, 'stroke-dasharray="4 3"') + line(path(D.tail.map((r) => f.X(r[0])), D.tail.map((r) => y(r[1]))), "f1", 2.8)) + D.tail.map((r) => (r[1] > 0 ? dot(f.X(r[0]), y(r[1]), "f1", r[0] === s.value ? 6 : 3.5) : "")).join("")]; });
  key(box, [["f1", "real fields"], ["ink", "a normal law"]]); const out = quiet(box), one = (v) => (v > 0 ? `1 in ${count(Number((1 / v).toPrecision(2)))}` : "none");
  const go = () => { s.put(); p.redraw(); const v = D.tail[s.value - 1][1]; say(out, "False alarms: ", [one(v)], ". A normal law promises ", [one(Q[s.value - 1])], "."); }; s.input.oninput = go; go();
}

// ---- the likelihood of a pixel
function rare(box, alt) {
  const tools = make("div", box, "tools"), EYE = photo(D.rgb), O = unpack(D.order, Uint8Array), S = unpack(D.score, Int16Array); let show = 2;
  const m = scene(box, alt, NX, NY, (i, c) => (show === 0 ? EYE(i) : O[i] === 255 ? c.out : show === 1 ? gasInk(c, S[i] / 20, 4) : blend(c.none, c.more, O[i] < 3 ? 1 : O[i] < 13 ? 0.55 : 0)), (i) => { m.mark(i); if (O[i] === 255) return say(out, "A cloud, its edge, or dark water."); say(out, O[i] < 3 ? "One of the rarest pixels, " : "About ", [`${num(O[i] / 2.5, 0)} %`], O[i] < 3 ? " or less are as rare." : " of the pixels are rarer.", " The filter's score here is ", [`${num(S[i] / 20, 1)} standard deviations`], "."); }), hint = quiet(box), out = quiet(box);
  const words = ["The fields of Flevoland.", "The filter's score, up to 4 standard deviations. Orange looks like methane, and there is none.", "Orange: the 1 % of pixels with the strangest ground, to a flow that doesn't know the score. Pale orange: the next 4 %."];
  pick(tools, ["as the eye sees it", "the filter's score", "rare pixels"], 2, (n) => { show = n; m.go(); say(hint, words[n]); }); say(out, "Point at a pixel.");
}

// ---- found or not
function found(box, alt) {
  const tools = make("div", box, "tools"), A = Object.keys(D.found), top = D.found[A[0]].at(-1)[0]; let a = A[0], i = 2, f;
  const p = plot(box, alt, (W) => { const H = 260, R = D.found[a]; f = frame(W, H, [0, top * 1.05], [0, 1], { yticks: [], left: 46, top: 26, xticks: R.map((r) => [r[0], count(r[0])]).filter((_, k) => k !== 0 || W > 420), x: "gas over the pixel, ppm·m", y: "found" }); const q = R.map((r) => f.X(r[0])); return [H, f.s + rules(f, W, [[0, "0 %"], [0.5, "50 %"], [1, "100 %"]]) + line(path(q, R.map((r) => f.Y(r[1]))), "f4", 2.4) + line(path(q, R.map((r) => f.Y(r[2]))), "f2", 2.8) + dot(q[i], f.Y(R[i][1]), "f4", 4.5) + dot(q[i], f.Y(R[i][2]), "f2", 4.5)]; });
  key(box, [["f2", "the flow"], ["f4", "the filter's score alone"]]); const out = quiet(box);
  const go = () => { p.redraw(); const r = D.found[a][i]; say(out, `${gasWords(r[0])} over one pixel: the flow finds it in `, [pc(r[2], 0)], " of the cases, the filter in ", [pc(r[1], 0)], "."); };
  choose(tools, A.map((k) => [k, `1 false alarm in ${count(1 / +k)}`]), a, (k) => { a = k; go(); })();
  hover(p.svg, (x) => { i = nearest(D.found[a].map((r) => r[0]), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, D.found[a].length - 1); go(); });
}

const FIGURES = { doors, tail, rare, found };
