// ---- the distance hidden in a kernel
const KERNEL = { bell: ["RBF", (d, l) => Math.exp(-0.5 * (d / l) ** 2)], m32: ["Matérn 3/2", (d, l) => { const a = (Math.sqrt(3) * d) / l; return (1 + a) * Math.exp(-a); }], m12: ["Matérn 1/2", (d, l) => Math.exp(-d / l)] };
function curves(box, alt) {
  const tools = make("div", box, "tools"), L = slider(tools, "Length", 100, 800, 20, 300, (v) => `${v} km`), [a, b] = halves(box, ["The kernel", "The distance that it hides"]), D = range(0, 2000, 10); let id = "bell"; const XT = [0, 500, 1000, 1500, 2000].map((v) => [v, count(v)]);
  const one = plot(a, "The kernel falls from one to zero", (W) => { const f = frame(W, 250, [0, 2000], [0, 1.05], { left: 34, yticks: [0, 0.5, 1], digits: 1, xticks: XT, x: "straight distance, km", y: "likeness k" }); return [250, f.s + line(path(D.map(f.X), D.map((d) => f.Y(KERNEL[id][1](d, L.value)))), "f4", 2.2)]; });
  const two = plot(b, alt, (W) => { const f = frame(W, 250, [0, 2000], [0, 1.55], { left: 34, yticks: [0, 0.5, 1, 1.5], digits: 1, xticks: XT, x: "straight distance, km", y: "hidden distance" }); return [250, f.s + level(f, W, Math.SQRT2, "muted") + line(path(D.map(f.X), D.map((d) => f.Y(Math.sqrt(2 - 2 * KERNEL[id][1](d, L.value))))), "f2", 2.2)]; });
  const out = quiet(box), go = () => { one.redraw(); two.redraw(); const h = (d) => num(Math.sqrt(2 - 2 * KERNEL[id][1](d, L.value)), 2); say(out, "Hidden distance at 100, 200 and 2,000 km: ", [`${h(100)}, ${h(200)}, ${h(2000)}`], ". It can't be more than 1.41, the dashed line."); };
  L.input.oninput = () => { L.put(); go(); }; choose(tools, Object.entries(KERNEL).map(([k, [w]]) => [k, w]), id, (k) => { id = k; go(); })();
}

// ---- pairs of places: how far apart, and how different
function cloud(box, alt) {
  const P = DATA.pairs, km = unpack(P.km, Int16Array), half = Array.from(unpack(P.half, Int16Array), (v) => v / 1000), same = unpack(P.same, Int16Array), C = { same: ["f4", "both in the same ocean"], other: ["f1", "one in each ocean"] }; let show = "both"; const tools = make("div", box, "tools");
  const p = plot(box, alt, (W) => { const f = frame(W, 320, [0, 2000], [0, 1.25], { left: 34, yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: [0, 500, 1000, 1500, 2000].map((v) => [v, count(v)]), x: "great-circle distance, km", y: "half of the mean squared difference" }); let s = ""; km.forEach((d, i) => { const k = same[i] ? "same" : "other"; if (show === "both" || show === k) s += `<circle cx="${f.X(d).toFixed(1)}" cy="${f.Y(half[i]).toFixed(1)}" r="1.7" fill="var(--${C[k][0]})" opacity="0.4"/>`; });
    for (const [k, [c]] of Object.entries(C)) if (show === "both" || show === k) { const B = DATA.bins[k].filter((b) => b[2] >= 5); s += line(path(B.map((b) => f.X(b[0])), B.map((b) => f.Y(b[1]))), c, 2.4) + B.map((b) => dot(f.X(b[0]), f.Y(b[1]), c, 4.5)).join(""); } return [320, f.s + s]; });
  key(box, Object.values(C)); choose(tools, [["both", "All pairs"], ["same", "Same ocean"], ["other", "One in each ocean"]], show, (k) => { show = k; p.redraw(); })();
}

// ---- a map made only from distances
function unfold(box, alt) {
  const tools = make("div", box, "tools"), T = slider(tools, "From the real map to the hidden one", 0, 1, 0.02, 0, (v) => `${num(100 * v, 0)} %`), M = DATA.maps; let id = "warm", timer = 0; const out = quiet(box);
  const p = plot(box, alt, (W) => { const { from, to, ocean, links } = M[id], t = T.value, at_ = from.map((a, i) => [a[0] + t * (to[i][0] - a[0]), a[1] + t * (to[i][1] - a[1])]), all = [...from, ...to], [x0, x1] = [Math.min(...all.map((q) => q[0])), Math.max(...all.map((q) => q[0]))], [y0, y1] = [Math.min(...all.map((q) => q[1])), Math.max(...all.map((q) => q[1]))], k = Math.min((W - 24) / (x1 - x0), 420 / (y1 - y0)), H = k * (y1 - y0) + 24, X = (v) => (W - k * (x1 - x0)) / 2 + k * (v - x0), Y = (v) => 12 + k * (y1 - v); let s = links.map(([a, b]) => `<line x1="${X(at_[a][0]).toFixed(1)}" y1="${Y(at_[a][1]).toFixed(1)}" x2="${X(at_[b][0]).toFixed(1)}" y2="${Y(at_[b][1]).toFixed(1)}" stroke="var(--${ocean[a] ? "f1" : "f4"})" opacity="0.35"/>`).join(""); const r = links.length ? 5 : Math.max(1.4, 0.36 * k * 27.6); at_.forEach((q, i) => { s += `<circle cx="${X(q[0]).toFixed(1)}" cy="${Y(q[1]).toFixed(1)}" r="${r.toFixed(1)}" fill="var(--${ocean[i] ? "f1" : "f4"})"/>`; }); return [H, s]; });
  box.append(out); key(box, [["f4", "Pacific", "dot"], ["f1", "Caribbean", "dot"]]); T.input.oninput = () => { T.put(); cancelAnimationFrame(timer); timer = requestAnimationFrame(p.redraw); };
  choose(tools, [["warm", "Hidden in the temperature"], ["sea", "Hidden in the way by sea"]], id, (k) => { id = k; p.redraw(); say(out, k === "warm" ? "65 places. At 100 % two places are close if their temperatures go up and down together." : "2,266 cells, each ocean alone. At 100 % the straight line between two dots is almost the way by sea."); })();
}

// ---- may this distance go into a kernel?
function tested(box, alt) {
  const W_ = { flat: "Flat map", block: "Along the streets", surface: "Surface, small region", globe: "Surface, whole globe", chord: "Through the Earth", sea: "By sea" }, tools = make("div", box, "tools"), L = DATA.lengths; let id = "flat"; const squash = (v) => Math.sign(v) * Math.sqrt(Math.abs(v));
  const p = plot(box, alt, (W) => { const lg = Math.log10, f = frame(W, 280, [lg(50), lg(20000)], [squash(-3.6), squash(1.1)], { left: 40, yticks: [], xticks: [100, 1000, 10000].map((v) => [lg(v), count(v)]), x: "length of the kernel, km", y: "smallest eigenvalue of 300 places" }); const ticks = [-3, -1, -0.1, 0, 0.1, 1].map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(squash(v))}" y2="${f.Y(squash(v))}" stroke="var(--${v ? "rule" : "ink"})"/>` + text(f.L - 6, f.Y(squash(v)) + 4, `${v}`.replace("-", "−"), "end")).join(""); return [280, f.s + ticks + [["bell", "f4"], ["exponential", "f3"]].map(([k, c]) => line(path(L.map((l) => f.X(lg(l))), DATA.tested[id][k].map((v) => f.Y(squash(v)))), c, 2.4)).join("")]; });
  key(box, [["f4", "RBF, exp(−d²/2ℓ²)"], ["f3", "Matérn 1/2, exp(−d/ℓ)"]]); const out = quiet(box);
  choose(tools, Object.entries(W_), id, (k) => { id = k; p.redraw(); const low = (m) => Math.min(...DATA.tested[k][m]), w = (m) => (low(m) < -1e-3 ? `breaks (${num(low(m), 2)})` : low(m) < -1e-7 ? "breaks a tiny bit" : "no problem"); say(out, `${W_[k]}. RBF: `, [w("bell")], ". Matérn 1/2: ", [w("exponential")], "."); })();
}

const FIGURES = { curves, cloud, unfold, tested };
