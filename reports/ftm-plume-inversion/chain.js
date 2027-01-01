// ---- what the figures of chapter 20 share: the chain of puffs of `inversion.py`, clouds of answers, and a leak over its truth
const kgHour = 3600, turnOf = (t) => `${num(Math.abs(t), 1)}° to the ${t < 0 ? "left" : "right"}`;
const erf = (x) => { const t = 1 / (1 + 0.5 * Math.abs(x)), r = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? 1 - r : r - 1; };
const bell = (x) => (1 + erf(x / Math.SQRT2)) / 2;
// kg in a metre of way, the turn in degrees, the place of the leak and the width at 1 km in m, the power of its growth -> ppm m in each pixel
function chainOf(t, rows, columns, [R, C], rule) {
  const out = new Float32Array(rows * columns), c = Math.cos((t.turn * Math.PI) / 180), s = Math.sin((t.turn * Math.PI) / 180), m = rule.size, mass = (t.line * rule.every) / (m * m) / rule.unit;
  const share = (at, wide, n, zero) => { const v = new Float32Array(n); let a = bell((-zero * m - at) / wide); for (let i = 0; i < n; i++) { const b = bell(((i + 1 - zero) * m - at) / wide); v[i] = b - a; a = b; } return v; };
  for (let k = 0; k < rule.count; k++) { const way = (k + 0.5) * rule.every, wide = Math.hypot(rule.start, t.width * (way / 1000) ** t.growth), y = share(t.place[1] + s * way, wide, rows, R), x = share(t.place[0] + c * way, wide, columns, C); for (let i = 0; i < rows; i++) if (y[i] > 1e-7) for (let j = 0; j < columns; j++) out[i * columns + j] += mass * y[i] * x[j]; }
  return out.map((g) => between(rule.gas, rule.reads, g));
}
// a dashed line from the leak to where a chain goes, in pixels
const wayOf = (turn, [R, C], colour = "ink", far = 5.6) => stroke(C, R, C + far * KM * Math.cos((turn * Math.PI) / 180), R + far * KM * Math.sin((turn * Math.PI) / 180), colour, 0.9, 'stroke-dasharray="3 2"');
// a cloud of answers: wind across, leak up. sets: [{wind, rate, colour, words}], true: [wind, rate]
function cloud(box, alt, sets, true_, o = {}) {
  const top = o.top || Math.max(...sets.flatMap((s) => [...s.rate].sort((a, b) => a - b).slice(0, Math.floor(0.99 * s.rate.length)))) * 1.1, right = o.right || 7, step = [500, 1000, 2000, 5000, 10000, 20000].find((s) => top / s < 6), id = "q" + Math.random().toString(36).slice(2, 8);
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, right], [0, top], { yticks: [], left: 50, xticks: range(1, right - 1, 1).map((v) => [v, String(v)]), x: "wind at 10 m, m/s", y: "leak, kg/h" });
    return [H, f.s + rules(f, W, range(0, Math.floor(top / step) * step, step).map((v) => [v, count(v)])) + boxed(id, f, W, H, sets.map((s) => s.wind.map((u, i) => `<circle cx="${f.X(u).toFixed(1)}" cy="${f.Y(s.rate[i]).toFixed(1)}" r="2" fill="var(--${s.colour})" opacity="0.45"/>`).join("")).join("")) + upright(f, H, f.X(true_[0]), "muted") + dot(f.X(true_[0]), f.Y(true_[1]), "ink", 6)]; });
  return p;
}
const share8 = (q) => `8 of 10 between ${about(q[0])} and ${about(q[1])} kg/h`;
const overTruth = { x: [0.3, 1.9], ticks: [0.5, 1, 1.5].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "estimated leak over the true one" };
// how often bars hold the truth, for each share that they promise. sets: [{words, colour, held, dash}]
function promise(box, alt, levels, sets, first = 2) {
  curves(box, alt, { x: levels, first, ticks: levels.map((v) => [v, pc(v, 0)]), xlab: "what the bar promises", ylab: "how often it holds the true leak", y: [0, 1], rows: shareRows, lines: () => [{ y: levels, colour: "muted", dash: true }, ...sets.map((s) => ({ y: s.held, colour: s.colour, dots: true, dash: s.dash }))], keys: [["muted", "a bar that keeps its promise (dashed)"], ...sets.map((s) => [s.colour, s.words])], tell: (i) => [`A bar that promises ${pc(levels[i], 0)} holds the true leak in `, ...sets.flatMap((s, j) => [j ? ", " : "", [pc(s.held[i], 0)], ` (${s.words})`]), " of the pictures."] });
}
// the value that a share q of some numbers lie below
const sorted = (v) => [...v].sort((a, b) => a - b), part = (v, q) => { const s = sorted(v); return s[Math.round(q * (s.length - 1))]; };
