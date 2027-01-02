// ---- tutorial 30.2: up, without losing mass
const D = DATA, RULES = [["shared", "share each leak by area", "f1"], ["middle", "read the map at the pixel's middle", "f4"], ["between", "between four points", "f4"], ["touched", "count every square it touches", "f2"]];

// ---- the same gas on a tilted grid, by four rules
function rules4(box, alt) {
  swap(box, ["7 km pixels", "25 km pixels"], 0, (h, k) => { const G = D.grids[["7", "25"][k]], e = k ? 5 : 2.5; rowsOf(h, alt, RULES.map(([n, w, c]) => ({ words: w, half: G[n][1], likely: [G[n][0], G[n][2]], colour: c })), { x: [0, e * 1.04], ticks: step(0, e, k ? 1 : 0.5), xlab: "gas on the new pixels over the gas there was", tell: (r) => [big(r.words) + ": ", [r.likely[0] === r.likely[1] ? "always 1.00" : `${num(r.half, 2)} in the middle`], r.likely[0] === r.likely[1] ? ". Not a kilogram is lost." : `, and ${num(r.likely[0], 2)} to ${num(r.likely[1], 2)} in 9 of 10 cases.`] }); });
}

// ---- one leak in a pixel
function dilute(box, alt) {
  const U = D.diluted, tools = make("div", box, "tools"), q = slider(tools, "leak", 2, 4, 0.05, 3, (v) => `${about(10 ** v)} kg/h`), s = slider(tools, "pixel", lg(0.03), lg(400), 0.01, lg(7), (v) => { const k = 10 ** v; return k < 1 ? `${count(round2(k * 1e3))} m` : `${short(round2(k))} km`; }), u = slider(tools, "wind", 1, 12, 0.5, U.wind, (v) => `${num(v, 1)} m/s`), host = make("div", box), K = U.sides[3] * U.ppb[3] * U.wind;
  const at = (side) => (K * 10 ** q.value) / 1e3 / u.value / side, xs = range(lg(0.03), lg(400), 0.05), names = [[0.03, "30 m"], [0.4, "400 m"], [2, "2 km"], [7, "7 km"], [28, "28 km"], [400, "400 km"]];
  const p = plot(host, alt, (W) => { const H = 250, f = frame(W, H, [lg(0.03) - 0.1, lg(400) + 0.1], [-3, 4], { yticks: [], left: 46, xticks: names.filter((_, k) => k !== 3).map(([v, w]) => [lg(v), w.replace(" km", "").replace(" m", " m")]), x: "side of a pixel, km", y: "extra, ppb" }); return [H, f.s + rules(f, W, [[-2, "0.01"], [0, "1"], [2, "100"], [4, "10,000"]]) + line(path(xs.map(f.X), xs.map((v) => f.Y(clamp(lg(at(10 ** v)), -3, 4)))), "f1", 2.3) + stroke(f.L, f.Y(1), W - 6, f.Y(1), "ink", 1.4, 'stroke-dasharray="5 4"') + dot(f.X(s.value), f.Y(clamp(lg(at(10 ** s.value)), -3, 4)), "ink", 6)]; }), out = quiet(box);
  const go = () => { p.redraw(); const v = at(10 ** s.value); say(out, "It adds ", [`${short(Number(v.toPrecision(2)))} ppb`], ` to its pixel. `, v > 10 ? "You'd see it above a noise of 10 ppb (dashed)." : "That's under a noise of 10 ppb (dashed)."); }; sliding([q, s, u], go); go();
}

// ---- correct for what was missed
function misses(box, alt) {
  const B = D.blocks, K = [["seen", "only what was found", "f4"], ["all", "each find counts for its likes, plus small sites", "f2"], ["spread", "the same gas, spread over the sites", "f1"]], X = B.map((_, i) => i), W = B.map((v, i) => (i === B.length - 1 ? "box" : num(v, 0)));
  swap(box, ["one look", "17 looks"], 0, (h, k) => { const C = D.corrections[["1", "17"][k]]; curves(h, alt, { x: X, y: [0, k ? 1.7 : 4.8], ticks: X.map((i) => [i, W[i]]), rows: (k ? [0, 0.5, 1, 1.5] : [0, 1, 2, 3, 4]).map((v) => [v, off(v)]), xlab: "side of a square, km", ylab: "typical error", lines: () => K.map(([n, , c]) => ({ y: C[n].errors, colour: c, dots: true })), keys: K.map(([, w, c]) => [c, w]), first: X.length - 1, tell: (i) => [i === X.length - 1 ? "The whole box: " : `Squares of ${km(B[i])}: `, [`${off(C.seen.errors[i])} off`], ` with the finds alone, ${off(C.all.errors[i])} when each find counts for its likes, and ${off(C.spread.errors[i])} when that gas is spread over the sites.`] }); });
}

// ---- the plane's gas in wide squares beside two satellites'
function real(box, alt) {
  const Q = D.real, sum = Q.seen.map((v, k) => v + Q.missed[k] + Q.small[k]);
  swap(box, ["TROPOMI", "MethaneSAT"], 0, (h, k) => { const s = [Q.globe, Q.area][k], n = ["TROPOMI", "MethaneSAT"][k], alike = [Q.alike.globe, Q.alike.area][k]; dots(h, alt, { x: [0, 22], y: [-2, 12], xticks: step(0, 20, 5), yticks: step(0, 10, 5), xlab: "the plane, brought up, t/h", ylab: `${n}, t/h`, r: 6, points: () => sum.map((v, i) => ({ x: v, y: s[i], colour: "f1", i })), lines: () => [[[0, 12], [0, 12], "ink", true]], keys: [["f1", "a wide square", "dot"], ["ink", "the two agree"]], tell: (q) => ["The plane: ", [th(q.x)], ` (${num(Q.seen[q.i], 1)} seen, ${num(Q.missed[q.i], 1)} missed, ${num(Q.small[q.i], 1)} from small sites). ${n}: ${num(q.y, 1)} t/h. Over all twelve squares the correlation is ${num(alike, 2)}.`] }); });
}
const FIGURES = { rules: rules4, dilute, misses, real };
