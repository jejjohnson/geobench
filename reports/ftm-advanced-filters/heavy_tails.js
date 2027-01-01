// ---- tutorial 13.6: heavy tails
const D = DATA;

// ---- the tail of the distance
function tail(box, alt) {
  const Q = D.distance, L = [["seen", "f1", "pixels of the city"], ["bell", "muted", "the bell curve"], ["t", "f4", `the t law with ν = ${num(D.weight, 1)}`]], low = 1e-5, of = (k) => Q[k].map((v) => (v > low ? lg(v) : null)), often = (v) => (v * D.clean < 0.5 ? "none" : count(Number((v * D.clean).toPrecision(2)))); // one in D.clean is one pixel
  curves(box, alt, { x: Q.lines, log: true, first: nearest(Q.lines, 3), ticks: [[0.1], [0.3], [1], [3], [10], [30], [100]], left: 62, xlab: "squared distance per channel, 1 on average", ylab: "share of clean pixels beyond it", y: [-5, 0.1], rows: [[0, "all"], [-1, "1 in 10"], [-2, "1 in 100"], [-3, "1 in 10³"], [-4, "1 in 10⁴"], [-5, "1 in 10⁵"]], lines: () => L.map(([k, c]) => ({ y: of(k), colour: c })), keys: L.map(([, c, t]) => [c, t]), tell: (i) => [`Beyond ${short(Q.lines[i])}: `, [`${often(Q.seen[i])} of ${count(D.clean)} pixels`], `. The bell curve expects ${often(Q.bell[i])}, the t law ${often(Q.t[i])}.`] });
}

// ---- the borders
function border(box, alt) {
  const tools = make("div", box, "tools"), B = [["its logarithm", "filter"], ["t 10", "fat tails"], ["the angle", "angle"]], z = D.line; let w = 1, f; const edge = (d) => (w === 0 ? z["its logarithm"] : w === 1 ? z["t 10"] * Math.sqrt((8 + d * d * D.bands) / 9) : z["the angle"] * d), over = (S) => S[0].filter((s, i) => s > edge(S[1][i])).length / S[0].length;
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [0, 3.2], [-6, 10], { yticks: [], left: 40, xticks: [0, 1, 2, 3].map((v) => [v, String(v)]), x: "distance from ordinary ground, per channel", y: "the filter's score, in noises" }); const all = ([s, d], c) => `<path d="${s.map((v, i) => `M${f.X(d[i]).toFixed(1)},${f.Y(v).toFixed(1)}h0`).join("")}" stroke="var(--${c})" stroke-width="2.6" stroke-linecap="round" opacity="0.55" fill="none"/>`, xs = range(0, 3.2, 0.05); return [H, f.s + rules(f, W, [-5, 0, 5, 10].map((v) => [v, num(v, 0)])) + boxed("edge", f, W, H, all(D.dots.clean, "f4") + all(D.dots.gas, "f1") + line(path(xs.map(f.X), xs.map((d) => f.Y(edge(d)))), "ink", 2.2))]; });
  key(box, [["f4", "clean pixels", "dot"], ["f1", "the same pixels with 1,000 ppm m", "dot"], ["ink", "the border"]]); const out = quiet(box); pick(tools, B.map((b) => b[1]), 1, (k) => { w = k; p.redraw(); say(out, "With gas, ", [pc(over(D.dots.gas), 0)], ` of these pixels lie above the border, without gas ${pc(over(D.dots.clean), 1)}. Each border lets 10 false finds through in the whole city.`); });
}

// ---- what is found
function found(box, alt) { views(box, D.falses.map((k) => `${k} false finds`), 1, D.falses.map((k) => (h) => rowsOf(h, alt, D.rows[k].map((r) => ({ ...r, colour: /fat/.test(r.words) ? "f1" : /angle/.test(r.words) ? "f2" : "f4" })), { x: [200, 1100], first: 1, ticks: [200, 400, 600, 800, 1000].map((v) => [v, count(v)]), xlab: "leak that is found half of the time, kg/h", none: "above 3,000", tell: leaks }))); }

const FIGURES = { tail, border, found };
