// ---- tutorial 27.2: does the next leak know how long ago the last one was?
const D = DATA, T = D.site.tank, NAMES = { "Production.Unit": "production unit", Wellheads1: "first wellheads", Wellheads2: "second wellheads", Separator: "separator", Tanks: "tanks" }, gammaOf = (z) => { let s = 0; for (let t = 0.0005; t < 1; t += 0.001) s += (-Math.log(t)) ** (z - 1) * 0.001; return s; };

// a shape that you choose, with a mean pause of a day
function shapes(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Shape", 0.3, 4, 0.1, 0.5, (v) => num(v, 1)), X = range(0.5, 48, 0.5), soon = (h, c) => { const s = 24 / gammaOf(1 + 1 / c); return 1 - Math.exp(((h / s) ** c) - ((h + 1) / s) ** c); };
  const p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [0, 48], [0, 0.2], { yticks: [], left: 48, xticks: [0, 12, 24, 36, 48].map((v) => [v, `${v} h`]), x: "hours since the last leak", y: "chance of a leak in the next hour" }), id = "h" + Math.random().toString(36).slice(2); return [H, f.s + rules(f, W, [0, 0.05, 0.1, 0.15].map((v) => [v, pc(v, 0)])) + boxed(id, f, W, H, line(path(X.map(f.X), X.map(() => f.Y(soon(0, 1)))), "muted", 1.6, 'stroke-dasharray="5 4"') + line(path(X.map(f.X), X.map((h) => f.Y(soon(h, a.value)))), "f4", 2.6))]; });
  key(box, [["f4", "your shape"], ["muted", "no memory"]]); const out = quiet(box), go = () => { a.put(); p.redraw(); const c = a.value; say(out, [c < 0.95 ? "Leaks come in bunches. " : c > 1.05 ? "The site has to fill up. " : "The site forgets. "], `One hour after a leak the next hour brings another with ${pc(soon(1, c), 1)}, a day after it with ${pc(soon(24, c), 1)}. The mean pause is a day for every shape.`); }; a.input.addEventListener("input", go); go();
}

// the tanks, by the time since their last leak
function hazard(box, alt) {
  const R = T.table, x = T.age.map(lg), edge = (r) => [Math.max(r.low, 0.25), r.high]; let i = 0, f; const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [lg(0.25), lg(64)], [lg(0.003), lg(0.8)], { yticks: [], left: 48, xticks: [0.5, 2, 8, 32].map((v) => [lg(v), `${v} h`]), x: "hours since the last leak of the tanks", y: "leaks per hour" });
    return [H, f.s + rules(f, W, [0.01, 0.1, 0.5].map((v) => [lg(v), short(v)])) + line(path([f.X(x[0]), f.X(x.at(-1))], [f.Y(lg(T.flat)), f.Y(lg(T.flat))]), "muted", 1.8, 'stroke-dasharray="5 4"') + line(path(x.map(f.X), T.hazard.map((v) => f.Y(lg(v)))), "f1", 2.4) + R.map((r, k) => { const [a, b] = edge(r), m = (lg(a) + lg(b)) / 2, o = k === i ? 1 : 0.6; return `<g opacity="${o}"><line x1="${f.X(lg(a))}" x2="${f.X(lg(b))}" y1="${f.Y(lg(r.rate))}" y2="${f.Y(lg(r.rate))}" stroke="var(--f4)" stroke-width="3"/><line x1="${f.X(m)}" x2="${f.X(m)}" y1="${f.Y(lg(Math.max(r.ends[0], 0.003)))}" y2="${f.Y(lg(r.ends[1]))}" stroke="var(--f4)" stroke-width="1.5"/></g>`; }).join("")]; });
  key(box, [["f4", "counted, with its range"], ["f1", "Weibull"], ["muted", "no memory"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; say(out, `From ${r.low ? short(r.low) : "0"} to ${short(r.high)} hours after a leak: `, [`${r.leaks} leaks`], ` in ${num(r.hours, 0)} hours, so ${short(r.rate)} an hour (${short(r.ends[0])} to ${short(r.ends[1])}).`); };
  hover(p.svg, (px) => { const h = 10 ** f.back(px); i = R.findIndex((r) => h < r.high); if (i < 0) i = R.length - 1; go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

// five machines
function machines(box, alt) {
  const rows = D.site.joined.map((m) => ({ words: `${NAMES[m.name]}, ${m.pauses} pauses`, half: lg(m.shape), likely: m.ends.map(lg), m })); rows.push({ words: "made tanks without a memory", half: lg(D.null[2]), likely: D.null.slice(0, 2).map(lg), colour: "f1" });
  rowsOf(box, alt, rows, { first: 4, x: [lg(0.4), lg(2.2)], ticks: [0.5, 1, 2].map((v) => [lg(v), String(v)]), xlab: "shape of the pauses: below 1 in bunches, above 1 it fills up", tell: (r) => r.m ? [`The ${NAMES[r.m.name]}: shape `, [num(r.m.shape, 2)], ` (${num(r.m.ends[0], 2)} to ${num(r.m.ends[1], 2)}), a mean pause of ${num(r.m.mean, 0)} hours. On hidden parts of the record the memory ${r.m.gain > 0 ? "gains" : "loses"} `, [`${num(Math.abs(r.m.gain), 0)} nats`], "."] : ["Made sites whose leaks know nothing of each other, seen through the same wind: ", [num(D.null[2], 2)], ` (${num(D.null[0], 2)} to ${num(D.null[1], 2)}).`] });
}

// the next shift after a quiet spell
function quiet_(box, alt) {
  const Q = T.quiet; barsOf(box, alt, () => [[Q.map((q) => q.shift), "f4"]], { ticks: Q.map((q, k) => [k, q.hours ? `${q.hours} h` : "just now"]), xlab: "since the tanks leaked", ylab: `a leak in the next ${D.shift} hours`, top: 0.8, rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), first: 0, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(T.flat_shift)}" y2="${f.Y(T.flat_shift)}" stroke="var(--muted)" stroke-width="2" stroke-dasharray="5 4"/>`, keys: [["f4", "with the memory", "dot"], ["muted", "without"]], tell: (i) => [Q[i].hours ? `${Q[i].hours} quiet hours after a leak: ` : "Right after a leak: ", [pc(Q[i].shift, 0)], ` for the next ${D.shift} hours, and a mean wait of `, [`${num(Q[i].wait, 0)} hours`], `. Without a memory it's always ${pc(T.flat_shift, 0)}.`] });
}

// pairs of looks that it takes
function looks(box, alt) {
  const R = D.looks.rows, cap = 1e4, pairsOf = (k) => R.map((r) => lg(Math.min(r.pairs[k] ?? cap, cap))), said = (v) => (v == null || v >= cap ? "more than 10,000" : about(v));
  curves(box, alt, { x: R.map((r) => r.gap), log: true, first: 3, ticks: [[1, "1 h"], [4, "4 h"], [24, "1 day"], [120, "5 days"]], xlab: "time between two looks", ylab: "pairs of looks needed", y: [2, 4.05], rows: [[2, "100"], [3, "1,000"], [4, "10,000"]], lines: () => [{ y: pairsOf("0.5"), colour: "f4", dots: true }, { y: pairsOf("3.0"), colour: "f1", dots: true }], keys: [["f4", "bunches (shape 0.5)"], ["f1", "fills up (shape 3)"]], tell: (i) => [`Looks ${R[i].gap >= 48 ? num(R[i].gap / 24, 0) + " days" : num(R[i].gap, 0) + " h"} apart: `, [said(R[i].pairs["0.5"])], " pairs to tell bunches from no memory, ", [said(R[i].pairs["3.0"])], " to tell a site that fills up."] });
}

const FIGURES = { shapes, hazard, machines, quiet: quiet_, looks };
