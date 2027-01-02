// ---- tutorial 34.5: giants, small leaks, and no leak at all
const D = DATA, WHO = { planes: ["planes", "f2"], tanager: ["Tanager-1", "f1"], emit: ["EMIT", "f4"], tropomi: ["TROPOMI", "f3"] }, SIZES = [0.01, 0.1, 1, 10, 100];
const mid = D.sizes.planes.edges.slice(1).map((v, k) => Math.sqrt(v * D.sizes.planes.edges[k])), perHour = (v) => (v < 1 ? `${count(Number((1000 * v).toPrecision(2)))} kg/h` : `${short(Number(v.toPrecision(2)))} t/h`);

// ---- where the gas is, by the size of the leak
function sizes(box, alt) {
  const from = mid.findIndex((v) => v > 0.01), x = mid.slice(from), bin = lg(D.sizes.planes.edges[1] / D.sizes.planes.edges[0]), part = (k) => D.sizes[k].mass.map((v) => v * bin);
  curves(box, alt, { x, log: true, first: nearest(x.map(lg), lg(2)), ticks: SIZES.map((v) => [v, v < 1 ? `${1000 * v} kg` : `${v} t`]), xlab: "leak per hour", ylab: "share of its methane", y: [0, 0.165], rows: tenths(0, 0.15, 0.05), lines: () => Object.entries(WHO).map(([k, [, colour]]) => ({ y: part(k).slice(from), colour })), keys: Object.values(WHO).map(([w, c]) => [c, w]), tell: (i) => [`Leaks of about ${perHour(x[i])}, a bin a third wider than the last. They hold `, [Object.entries(WHO).map(([k, [w]]) => `${pc(part(k)[from + i], 0)} (${w})`).join(", ")], " of what each has seen."] });
}

// ---- the exponent, by where the tail begins
function tail(box, alt) {
  const rows = Object.entries(WHO).flatMap(([k, [w, colour]]) => D.sizes[k].tails.map((t) => ({ words: `${w}, above ${perHour(t.low)}`, half: t.exponent, likely: t.range, colour, t })));
  rowsOf(box, alt, rows, { first: 0, x: [1.4, 4.4], ticks: [1.5, 2, 2.5, 3, 3.5, 4].map((v) => [v, num(v, 1)]), xlab: "exponent of a power law", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`exponent ${num(r.half, 2)}`], ` from ${count(r.t.count)} plumes. ${r.t.bell_ahead > 2 ? `A bell in log size fits better, by ${num(r.t.bell_ahead, 0)} in log-likelihood.` : "A bell in log size fits no better."}`] });
}

// ---- all leaks together, for an exponent that the reader picks
function budget(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), out = quiet(box), B = D.shares; let p;
  const A = slider(tools, "small leaks: exponent", 1.5, 2.5, 0.05, 2, (v) => num(v, 2)), part = (a, x, y) => (Math.abs(a - 2) < 1e-6 ? Math.log(y / x) : (y ** (2 - a) - x ** (2 - a)) / (2 - a));
  const small = () => (B.giants * part(A.value, B.least, B.cut)) / part(A.value, B.cut, B.most);
  p = plot(host, alt, (W) => { const H = 236, s = small(), rows = [["giants above 25 t/h", B.giants, "f1"], ["leaks from 0.1 to 25 t/h, if the law holds", s, "f3"], ["all from coal, oil, gas and waste", D.known.spots, "f2"], ["all that people let go", D.known.human, "f4"]], f = frame(W, H, [0, 380], [0, 4], { yticks: [], left: 8, top: 6, xticks: [0, 100, 200, 300].map((v) => [v, String(v)]), x: "Tg a year", y: " " });
    return [H, f.s + rows.map(([w, v, c], k) => { const y = 8 + k * 46; return text(8, y + 13, w, "start", "ink") + `<rect x="${f.X(0)}" y="${y + 19}" width="${Math.max(1, f.X(Math.min(v, 340)) - f.X(0))}" height="15" fill="var(--${c})"/>` + text(Math.min(f.X(Math.min(v, 340)) + 6, W - 30), y + 31, short(Number(v.toPrecision(k > 1 ? 3 : 2))), "start", "ink"); }).join("")]; });
  const go = () => { p.redraw(); const s = small(); say(out, `With an exponent of ${num(A.value, 2)}, leaks from 0.1 to 25 t/h carry `, [`${short(Number(s.toPrecision(2)))} Tg a year`], `, ${num(s / B.giants, 1)} times the giants. ${s + B.giants > D.known.spots ? "Together that's more than coal, oil, gas and waste let go at all. So it can't be." : `Together that's ${pc((s + B.giants) / D.known.spots, 0)} of what coal, oil, gas and waste let go.`}`); }; sliding([A], go); go();
}

const FIGURES = { sizes, tail, budget };
