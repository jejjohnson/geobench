// ---- tutorial 21.4: a crowd of guesses in place of slopes
const D = DATA, meanOf = (v) => v.reduce((a, b) => a + b, 0) / v.length, sdOf = (v) => { const m = meanOf(v); return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)); };

// ---- slope
function slope(box, alt) {
  views(box, ["left edge", "right edge"], 0, D.slopes.map((S) => (h) => { const lo = Math.min(...S.turn), hi = Math.max(...S.turn), top = Math.max(...S.reads) * 1.08, step = [50, 100, 200, 500].find((s) => top / s < 6), at = (m, k) => [lo, hi].map((x) => m[1] + k * (x - m[0]));
    const nice = range(Math.ceil(lo / 2) * 2, Math.floor(hi / 2) * 2, 2).map((v) => [v, `${num(v, 0)}°`]);
    dots(h, alt, { points: () => S.turn.map((x, i) => ({ x, y: S.reads[i], colour: "f4" })), x: [lo - 0.3, hi + 0.3], y: [0, top], xticks: nice, yticks: range(0, Math.floor(top / step) * step, step).map((v) => [v, count(v)]), xlab: "direction of the guessed plume", ylab: "what the model says of this cell, ppm m", lines: () => [[[lo, hi], at(S.middle, S.crowd), "f4", false], [[lo, hi], at(S.best, S.slope), "f1", true]], keys: [["f4", "a guess, and the line through them"], ["f1", "the slope at the best fit (dashed)"]], tell: (p) => [`The crowd says `, [`${num(S.crowd, 0)} ppm m`], ` a degree, the exact slope at the best fit is ${num(S.slope, 0)}. This guess: ${num(p.x, 1)}°, ${count(p.y)} ppm m.`] }); }));
}

// ---- crowd
function crowd(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "After step", 0, D.steps, 1, 0, (v) => String(v)), C = () => D.crowd[+s.value]; let f;
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [-60, 40], [1, 4.6], { yticks: [], left: 50, xticks: [-60, -40, -20, 0, 20, 40].map((v) => [v, `${num(v, 0)}°`]), x: "direction of the plume", y: "leak, kg/h" }); const c = C();
    return [H, f.s + rules(f, W, [10, 100, 1000, 10000].map((v) => [lg(v), count(v)])) + boxed("crowd", f, W, H, `<line x1="${f.L}" x2="${W}" y1="${f.Y(lg(D.rate))}" y2="${f.Y(lg(D.rate))}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + c.rate.map((r, i) => `<circle cx="${f.X(c.turn[i]).toFixed(1)}" cy="${f.Y(lg(r)).toFixed(1)}" r="4" fill="var(--f4)" opacity="0.55"/>`).join("") + dot(f.X(D.best.turn), f.Y(lg(D.best.rate)), "f1", 5))]; });
  key(box, [["f4", "a guess", "dot"], ["f1", "the fit with slopes (20.1)", "dot"], ["ink", "true leak (dashed)"]]); const out = quiet(box), go = () => { s.put(); p.redraw(); const r = C().rate.map(Math.log), m = Math.exp(meanOf(r)); say(out, +s.value ? "The crowd says " : "Before the picture: ", [kgh(m)], `, and the guesses scatter by ${+s.value < 5 && sdOf(r) > 0.5 ? `a factor of ${num(Math.exp(sdOf(r)), 1)}` : pc(sdOf(r), sdOf(r) < 0.1 ? 1 : 0)}. The fit with slopes: ${about(D.best.rate)} ± ${pc(D.best.bar, 1)}. True: ${count(D.rate)}.`); }; s.input.oninput = go; go();
}

// ---- members
function members(box, alt) {
  const x = D.sizes.map((s) => s.count), ticks = [5, 10, 20, 50, 100, 200].map((v) => [v, String(v)]);
  curves(box, alt, { x, log: true, first: x.indexOf(50), ticks, xlab: "guesses in the crowd", ylab: "leak that comes out, kg/h", y: [0, 2400], left: 48, rows: [0, 500, 1000, 1500, 2000].map((v) => [v, count(v)]), lines: () => [{ y: x.map(() => D.best.rate), colour: "f1", dash: true }, { y: D.sizes.map((s) => s.rates[1]), lo: D.sizes.map((s) => s.rates[0]), hi: D.sizes.map((s) => s.rates[2]), colour: "f4", dots: true }], keys: [["f1", "the fit with slopes (dashed)"], ["f4", "crowds, and 8 of 10 of them"]], tell: (i) => { const s = D.sizes[i]; return [`${s.count} guesses: 8 of 10 crowds end between `, [`${about(s.rates[0])} and ${about(s.rates[2])} kg/h`], `. That takes ${count(s.count * D.steps)} runs of the model. Their bar is ${num(s.bar, 2)} times that of the fit.`]; } });
}

// ---- station
function station(box, alt) {
  const end = D.crowd.at(-1).rate, row = (v, words, colour) => { const s = [...v].sort((a, b) => a - b), q = (p) => s[Math.round(p * (s.length - 1))]; return { half: q(0.5), likely: [q(0.1), q(0.9)], words, colour }; };
  rowsOf(box, alt, [row(D.station.before, "first guess, from a mask", "muted"), row(end, "crowd of smooth plumes", "f4"), row(D.station.after, "crowd of torn plumes", "f3")], { x: [0, 3200], ticks: [0, 1000, 1500, 2000, 3000].map((t) => [t, t === 1500 ? "true" : count(t)]), xlab: "leak, kg/h", first: 2, tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [kgh(r.half)], `, and 8 of 10 guesses between ${about(r.likely[0])} and ${about(r.likely[1])}. True: ${count(D.rate)}.`] });
}

// ---- numbers
function numbers(box, alt) {
  const x = D.numbers, C3 = ["f2", "f4", "f3"], words = D.members.map((n) => `${n} guesses`), ticks = x.map((v) => [v, count(v)]), keys = words.map((w, k) => [C3[k], w]), lines = (n) => D.torn.map((r, k) => ({ y: r.map((o) => o[n]), colour: C3[k], dots: true }));
  views(box, ["do the bars hold?", "how long is the bar?"], 0, [["holds", "how often an 80 % bar holds the truth", [0, 1]], ["bar", "one standard deviation, share of the leak", [0, 0.34]]].map(([n, ylab, y]) => (h) => curves(h, alt, { x, log: true, first: 1, ticks, xlab: "numbers taken from each picture", ylab, y, rows: n === "holds" ? [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => [v, pc(v, 0)]) : [0, 0.1, 0.2, 0.3].map((v) => [v, pc(v, 0)]), lines: () => lines(n), keys, tell: (i) => [`${count(x[i])} number${i ? "s" : ""} a picture: the bars hold the truth in `, ...D.torn.flatMap((r, k) => [k ? ", " : "", [pc(r[i].holds, 0)], ` (${words[k]}, a bar of ${pc(r[i].bar, 0)})`]), ". They promise 80 %."] })));
}

const FIGURES = { slope, crowd, members, station, numbers };
