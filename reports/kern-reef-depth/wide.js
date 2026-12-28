// ---- page 9.4: a wide network, and the kernel it tends to
const average = (v) => v.reduce((a, b) => a + b, 0) / v.length, U = DATA.units;
const arc = (t) => (Math.sin(t) + (Math.PI - t) * Math.cos(t)) / (2 * Math.PI), tangent = (t) => arc(t) + (Math.cos(t) * (Math.PI - t)) / (2 * Math.PI);

// ---- two unit vectors, and random units
function angle(parent, alt) {
  const T = range(0, 60, 1).map((i) => (i * Math.PI) / 60), next = normals(7), draws = Float64Array.from({ length: 3 * 4096 }, next); let m = 16;
  const from = (t) => { let a = 0, b = 0; const c = Math.cos(t), s = Math.sin(t); for (let i = 0; i < m; i++) { const u = draws[3 * i], v = draws[3 * i + 1], w = draws[3 * i + 2] ** 2, q = u * c + v * s; if (u > 0 && q > 0) { a += u * q; b += w * c; } } return [a / m, (a + b) / m]; };
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 600), f = frame(W, 290, [0, 180], [-0.15, 1.5], { left: 30, yticks: [0, 0.5, 1], digits: 1, xticks: [0, 45, 90, 135, 180].map((v) => [v, `${v}°`]), x: "angle between the two inputs", y: "kernel" }), xs = T.map((t) => f.X((180 * t) / Math.PI)), F = T.map(from);
    return [290, f.s + inside(f, W, 290, [arc, tangent].map((k, j) => line(path(xs, F.map((v) => f.Y(v[j]))), j ? "f1" : "f4", 3) + line(path(xs, T.map((t) => f.Y(k(t)))), "ink", 1.4, 'stroke-dasharray="5 4"')).join(""))]; });
  key(parent, [["f4", "only the last layer learns"], ["f1", "both layers learn"], ["ink", "dashed: infinitely many units"]]);
  const s = slider(parent, "Units", 4, 12, 1, 4, (v) => count(2 ** v)); s.input.oninput = () => { s.put(); m = 2 ** s.value; p.redraw(); };
}

// ---- along one line of colours
function curve(parent, alt) {
  let k = 0; const P = DATA.path, sorted = [...DATA.depth].sort((a, b) => a - b), top = Math.ceil(sorted.at(-1) / 5) * 5;
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 640), H = 300, f = frame(W, H, [P[0], P.at(-1)], [-top, 5], { left: 34, yticks: [-20, -15, -10, -5, 0], xticks: [], x: "dark water → bright water", y: "depth, m" }), xs = P.map(f.X);
    return [H, f.s + inside(f, W, H, DATA.along.map((a, i) => `<circle cx="${f.X(a).toFixed(1)}" cy="${f.Y(-DATA.depth[i]).toFixed(1)}" r="2.2" fill="var(--muted)" opacity="0.45"/>`).join("") + line(path(xs, DATA.curves[U[k]].map((v) => f.Y(-v))), "f1", 3) + line(path(xs, DATA.curves[0].map((v) => f.Y(-v))), "ink", 1.8, 'stroke-dasharray="5 4"'))]; });
  key(parent, [["muted", "300 soundings, with all their colours", "dot"], ["f1", "the trained network"], ["ink", "dashed: the tangent kernel"]]);
  const s = slider(parent, "Units", 0, U.length - 1, 1, 0, (i) => count(U[i])), out = quiet(parent);
  const go = () => { k = s.value; p.redraw(); const e = DATA.curves[U[k]].map((v, i) => (v - DATA.curves[0][i]) ** 2); say(out, "The two lines differ by ", [`${num(Math.sqrt(average(e)), 2)} m`], " on this path."); }; s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- how fast things shrink
function shrink(parent, alt) {
  const WHAT = { drift: ["how much the kernel moves in training", "f1"], off: ["start against infinite width", "f4"], gap: ["network against kernel, m", "f3"] }, lg = Math.log10;
  plot(parent, alt, (W0) => { const W = Math.min(W0, 600), H = 310, f = frame(W, H, [lg(11), lg(6500)], [-2.3, 0.3], { left: 44, yticks: [], xticks: U.map((m) => [lg(m), count(m)]), x: "units in the hidden layer", y: "relative change, or metres (log scale)" });
    const grid = [0.01, 0.1, 1].map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lg(v))}" y2="${f.Y(lg(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(lg(v)) + 4, `${v}`, "end")).join(""), xs = U.map((m) => f.X(lg(m)));
    return [H, f.s + grid + Object.entries(WHAT).map(([k, [, c]]) => { const V = DATA.shrink[k]; return V.map((v, i) => v.map((q) => `<circle cx="${xs[i].toFixed(1)}" cy="${f.Y(lg(q)).toFixed(1)}" r="2" fill="var(--${c})" opacity="0.5"/>`).join("")).join("") + line(path(xs, V.map((v) => f.Y(lg(average(v))))), c, 2.6); }).join("")]; });
  key(parent, Object.values(WHAT).map(([w, c]) => [c, w]));
}

// ---- errors
function widths(parent, alt) {
  const SHOW = { net: ["the trained network", "f1", DATA.errors], ridge_before: ["ridge, kernel of the start", "f4", DATA.ridge.ridge_before], ridge_after: ["ridge, kernel after training", "f2", DATA.ridge.ridge_after] }, tools = make("div", parent, "tools"), n = DATA.limit.length; let id = "all";
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), H = 290, pick = (v) => (id === "all" ? average(v) : v[id]), top = 1.9, f = frame(W, H, [-0.2, U.length - 0.8], [0.4, top], { left: 34, yticks: [0.5, 1, 1.5], digits: 1, xticks: U.map((m, i) => [i, count(m)]), x: "units in the hidden layer", y: "error, m" }), xs = U.map((_, i) => f.X(i));
    return [H, f.s + level(f, W, pick(DATA.limit)) + Object.values(SHOW).map(([, c, V]) => line(path(xs, V.map((v) => f.Y(Math.min(top, pick(v))))), c, 2.6) + V.map((v, i) => dot(xs[i], f.Y(Math.min(top, pick(v))), c, 3.4)).join("")).join("")]; });
  key(parent, [...Object.values(SHOW).map(([w, c]) => [c, w]), ["ink", "dashed: infinitely wide, trained as long"]]);
  choose(tools, [["all", "Mean of the draws"], ...range(0, n - 1, 1).map((j) => [String(j), `Draw ${j + 1}`])], id, (a) => { id = a === "all" ? a : +a; p.redraw(); })();
}

const FIGURES = { angle, curve, shrink, widths };
