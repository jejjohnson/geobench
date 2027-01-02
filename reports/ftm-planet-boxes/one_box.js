// ---- tutorial 31.1: one box
const C = D.constants, T = D.taps, F = D.forecast, B = D.backtest, K = D.feedback, restOf = (e, t) => (e * t) / C.tg;

// a tap, a drain, and the level they lead to
function tub(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), t = range(0, 50, 0.5); let go;
  const E = slider(tools, "tap", 300, 750, 5, 610, (v) => `${v} Tg a year`), L = slider(tools, "lifetime", 5, 15, 0.1, C.tau, (v) => `${num(v, 1)} years`), at = (y) => toward(1936, restOf(E.value, L.value), L.value, y);
  go = curves(host, alt, { x: t, first: 20, ticks: every(0, 50, 10), xlab: "years from now", ylab: "methane in the air, ppb", y: [500, 3000], rows: every(500, 3000, 500), lines: () => [{ y: t.map(() => restOf(E.value, L.value)), colour: "f4", dash: true }, { y: t.map(at), colour: "f1" }], keys: [["f1", "the level"], ["f4", "where it settles: tap times lifetime"]], tell: (i) => [`After ${num(t[i], 1)} years the air holds `, [ppb(at(t[i]))], `. It settles at `, [ppb(restOf(E.value, L.value))], `, and is halfway there after ${num(L.value * Math.LN2, 1)} years.`] });
  moved([E, L], go);
}

// what the record says about the tap
function taps(box, alt) {
  views(box, ["since 1984", "since 1855"], 0, [(h) => curves(h, alt, { x: T.years, first: T.years.length - 3, ticks: yearsAt(1985, 1995, 2005, 2015, 2024), xlab: "year", ylab: "Tg of methane a year", y: [470, 660], rows: every(500, 650, 50), lines: () => [{ y: T.drain, colour: "f4" }, { y: T.tap, colour: "f1", dots: true }], more: (f) => fill(area(T.years.map(f.X), T.drain.map(f.Y), T.tap.map(f.Y)), "f1", 0.12), keys: [["f1", "the tap: what came in"], ["f4", "the drain: what the air cleaned away"]], tell: (i) => [`${T.years[i]}: `, [`${num(T.tap[i], 0)} Tg in`], `, `, [`${num(T.drain[i], 0)} Tg out`], `. The rest, ${num(T.tap[i] - T.drain[i], 0)} Tg, stayed in the air: ${num((T.tap[i] - T.drain[i]) / C.tg, 1)} ppb.`] }),
    (h) => curves(h, "The tap from 1855 to 2020, five years apart. It climbs slowly from 250 Tg a year to about 300 in 1900, then fast after 1950 to about 600", { x: T.long.years, first: 20, ticks: yearsAt(1860, 1900, 1940, 1980, 2020), xlab: "year", ylab: "Tg of methane a year", y: [0, 660], rows: every(0, 600, 200), lines: () => [{ y: T.long.tap, colour: "f1" }], tell: (i) => [`Around ${T.long.years[i]} the tap gave `, [`${num(T.long.tap[i], 0)} Tg a year`], `, if the lifetime was ${num(C.tau, 1)} years then too.`] })]);
}

// 1984 to 1997 is all that the rivals see
function forecast(box, alt) {
  const x = [...F.learned.years, ...F.years], n = F.learned.years.length, pad = (v) => [...Array(n - 1).fill(null), F.learned.level.at(-1), ...v], all = [...F.learned.level, ...F.seen];
  curves(box, alt, { x, first: n + 8, height: 300, ticks: yearsAt(1985, 1995, 2005, 2015, 2025), xlab: "year", ylab: "methane, ppb", y: [1630, 2030], rows: every(1700, 2000, 100), lines: () => [{ y: pad(F.says.box), lo: pad(F.range.low), hi: pad(F.range.high), colour: "f4" }, { y: pad(F.says.line), colour: "f2", dash: true }, { y: pad(F.says.same), colour: "muted", dash: true }, { y: all, colour: "ink", dots: true, width: 1.2 }], keys: [["ink", "measured"], ["f4", "one box, and 9 in 10 boxes that fit"], ["f2", "a straight line"], ["muted", "the last value, kept"]], tell: (i) => { const k = i - n; return k < 0 ? [`${x[i]}: `, [ppb(all[i], 0)], ". The rivals may see this."] : [`${x[i]}: measured `, [ppb(all[i])], `. The box says `, [ppb(F.says.box[k])], ` (${num(F.range.low[k], 0)} to ${num(F.range.high[k], 0)}), the line ${ppb(F.says.line[k])}.`]; } });
}

// how far off, from every starting year
function backtest(box, alt) {
  const names = [["rising", "f1", "a box whose tap keeps rising"], ["box", "f4", "a box with a fixed tap"], ["line", "f2", "a straight line"], ["same", "muted", "the last value, kept"]];
  views(box, B.ahead.map((a) => `${a} years ahead`), 1, B.ahead.map((a, h) => (host) => { const keep = B.starts.map((_, i) => i).filter((i) => B.miss.box[h][i] != null), x = keep.map((i) => B.starts[i]), y = Object.fromEntries(names.map(([n]) => [n, keep.map((i) => B.miss[n][h][i])]));
    curves(host, alt, { x, first: 8, ticks: yearsAt(2000, 2005, 2010, 2015, 2020).filter(([v]) => v <= x.at(-1)), xlab: "the year of the forecast", ylab: "said minus measured, ppb", y: [[-50, 50], [-75, 75], [-125, 125]][h], rows: [[-40, 0, 40], [-60, 0, 60], [-100, 0, 100]][h].map((v) => [v, v ? more(v) : "0"]), lines: () => [...names].reverse().map(([n, c]) => ({ y: y[n], colour: c, dash: c === "muted" })), keys: names.map(([, c, w]) => [c, w]), tell: (i) => [`Said in ${x[i]} for ${x[i] + a}: the rising tap is `, [`${more(y.rising[i])} ppb`], ` off, the fixed tap ${more(y.box[i])}, the line ${more(y.line[i])}, the last value ${more(y.same[i])}.`] });
    say(quiet(host), `The usual miss over ${B.count[h]} forecasts: `, [ppb(B.rms.rising[h], 0)], ` for the rising tap, ${num(B.rms.line[h], 0)} for the line, ${num(B.rms.box[h], 0)} for the fixed tap, ${num(B.rms.same[h], 0)} for the last value.`); }));
}

// a puff, with and without the help it gives itself
function puff(box, alt) {
  const P = K.puff; curves(box, alt, { x: P.years, first: 12, ticks: every(0, 60, 10), xlab: "years after the puff", ylab: "share of the puff still in the air", y: [0, 1.03], rows: shareRows, lines: () => [{ y: P.fixed, colour: "f4", dash: true }, { y: P.moving, colour: "f1" }], keys: [["f4", "a drain that always works the same"], ["f1", "methane uses up its own cleaner"]], tell: (i) => [`After ${P.years[i]} years `, [pc(P.moving[i], 0)], ` of the puff is left. With a drain that never tires it would be ${pc(P.fixed[i], 0)}.`] });
}

// the whole rise, and the day after
function stop(box, alt) {
  const R = K.rise, S = K.stop, at = R.years.map((_, k) => k).filter((k) => R.seen[k] != null || k % 5 === 0), q = (v) => at.map((k) => v[k]), x = q(R.years), seen = q(R.seen);
  views(box, ["if people stopped", "from 1750"], 0, [(h) => curves(h, alt, { x: S.moving.map((_, k) => k), first: 20, ticks: every(0, 60, 10), xlab: "years after people stop", ylab: "methane, ppb", y: [400, 2000], rows: every(500, 2000, 500), lines: () => [{ y: S.moving.map(() => S.old), colour: "muted", dash: true }, { y: S.fixed, colour: "f4", dash: true }, { y: S.moving, colour: "f1" }], keys: [["f1", "a drain that recovers"], ["f4", "a drain that always works the same"], ["muted", "the air of 1750"]], tell: (i) => [`After ${i} years without people: `, [ppb(S.moving[i])], `. In 1750 it was ${ppb(S.old)}.`] }),
    (h) => curves(h, "Methane from 1750 to 2024: measured, and by the box when it is fed with lists of what people let out. The two boxes stay under the measured level at the end, by 260 and 116 ppb", { x, first: x.length - 1, ticks: yearsAt(1750, 1850, 1950, 2020), xlab: "year", ylab: "methane, ppb", y: [600, 2000], rows: every(800, 2000, 400), lines: () => [{ y: q(R.fixed), colour: "f4", dash: true }, { y: q(R.moving), colour: "f1" }], more: (f) => dotsOf(f, x, seen, "ink", 2.2), keys: [["ink", "measured", "dot"], ["f1", "the lists, and a drain that tires"], ["f4", "the lists, and a drain that always works the same"]], tell: (i) => [`${x[i]}: `, ...(seen[i] == null ? [] : ["measured ", [ppb(seen[i])], ". "]), `The lists give ${ppb(q(R.moving)[i])} with a drain that tires, ${ppb(q(R.fixed)[i])} without.`] })]);
}

const FIGURES = { tub, taps, forecast, backtest, puff, stop };
