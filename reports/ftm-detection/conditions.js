// ---- tutorial 25.2: what moves the curve
const D = DATA, U = D.usual, NAMES = { insight: "Insight M, 2022", kairos: "Kairos, 2019" };
const WHERE = { goldfield: "Nevada", sonora_1: "Arizona", sonora_2: "Mexico", nubia: "Sudan", ferlo: "Senegal", kalahari: "South Africa", air: "Niger", egypt: "Egypt", saigon: "Ho Chi Minh City", portland: "Portland", nagoya: "Nagoya", oakland: "Oakland", jacksonville: "Jacksonville", rochester: "Rochester", thessaloniki: "Thessaloniki", detroit: "Detroit" };

function wind(box, alt) {
  const names = Object.keys(D.real); views(box, names.map((n) => NAMES[n]), 0, names.map((n) => (h) => {
    const t = D.real[n], tools = make("div", h, "tools"), middle = t.ways.none.half.best, [lo, hi] = n === "insight" ? [1, 120] : [10, 350]; let way = "none"; const half = (u) => (way === "none" ? middle : way === "over" ? (t.ways.over.half.best * u) / U.wind : t.ways.wind.half.best * (u / U.wind) ** t.ways.wind.wind.best);
    const p = plot(h, alt, (W) => { const H = 300, f = frame(W, H, [lg(0.45), lg(8)], [lg(lo), lg(hi)], { yticks: [], left: 44, xticks: [0.5, 1, 2, 4, 8].map((v) => [lg(v), short(v)]), x: "wind, m/s", y: "gas let go, kg/h" }), X = range(lg(0.45), lg(8), 0.02), inside = t.rate.map((q, k) => k).filter((k) => t.rate[k] >= lo && t.rate[k] <= hi); return [H, f.s + rules(f, W, [1, 3, 10, 30, 100, 300].filter((v) => v >= lo && v <= hi).map((v) => [lg(v), count(v)])) + inside.map((k) => dot(f.X(lg(clamp(t.wind[k], 0.45, 8))), f.Y(lg(t.rate[k])), t.seen[k] ? "f3" : "f1", 3.4)).join("") + boxed("w" + n, f, W, H, line(path(X.map(f.X), X.map((x) => f.Y(lg(half(10 ** x))))), "f4", 2.6))]; });
    key(h, [["f3", "seen", "dot"], ["f1", "missed", "dot"], ["f4", "seen half of the time"]]); const out = quiet(h), w = t.ways, P = w.wind.wind, go = () => { p.redraw(); const s = w[way]; say(out, ...(way === "none" ? ["One half-point for every wind: ", [`${short(middle)} kg/h`], ". "] : way === "over" ? ["The half-point in proportion to the wind: ", [`${short(s.half.best)} kg/h`], ` at ${U.wind} m/s. `] : ["The half-point goes with the wind to the power ", [num(P.best, 2)], ` (${num(P.low, 2)} to ${num(P.high, 2)}). `]), `Log-likelihood ${num(s.fit, 1)}.`); };
    pick(tools, ["no wind", "free power", "rate over wind"], 0, (k) => { way = ["none", "wind", "over"][k]; go(); });
  }));
}

function calm(box, alt) {
  const E = D.example, R = D.real.insight.calm; views(box, ["our leaks over deserts", "real releases"], 0, [(h) => curves(h, alt, { x: E.curves.rate, log: true, ticks: [10, 100, 1000, 10000].map((v) => [v]), xlab: "leak, kg/h", ylab: "chance to be seen", y: [0, 1.03], rows: shareRows, first: nearest(E.curves.rate.map(lg), lg(D.leak)), keys: [["f4", `fitted in ${D.ends.calm[0]} to ${D.ends.calm[1]} m/s`], ["f1", `what ${D.ends.windy} m/s makes of it`]], lines: () => [{ y: E.curves.calm, colour: "f4" }, { y: E.curves.windy, colour: "f1" }], tell: (i) => [[`${about(E.curves.rate[i])} kg/h`], ": the curve from calm air promises ", [pc(E.curves.calm[i], 0)], `, and in ${D.ends.windy} m/s it's `, [pc(E.curves.windy[i], 0)], "."] }),
    (h) => bars(h, alt, [{ words: `the curve from below ${D.limits.calm} m/s expects`, value: R.expects, colour: "f4" }, { words: "were seen", value: R.seen, colour: "f3" }, { words: "the same curve in rate over wind expects", value: R.expects_over, colour: "f2" }], { most: R.tested, show: (v) => num(v, 0), first: 1, tell: () => [`In winds from ${D.limits.windy} m/s up there were ${R.tested} passes over open gas, and `, [`${R.seen} of them`], ` saw it. A curve fitted to the ${R.passes} passes below ${D.limits.calm} m/s expects ${num(R.expects, 0)}, and with the wind in it ${num(R.expects_over, 0)}.`] })]);
}

function grounds(box, alt) {
  rowsOf(box, alt, D.scenes.map((s) => ({ words: WHERE[s.scene], half: lg(s.half.best), likely: [lg(s.half.low), lg(s.half.high)], colour: s.kind === "desert" ? "f1" : "f4", s })), { x: [1.85, 3.08], ticks: [100, 200, 500, 1000].map((v) => [lg(v), count(v)]), xlab: `kg/h seen half of the time in ${U.wind} m/s`, tell: ({ s }) => [`${WHERE[s.scene]}: `, [`${about(s.half.best)} kg/h`], `. The filter's noise here is ${about(s.noise)} ppm m, its line at ${num(s.line, 1)} noises, and the light ${num(s.light, 1)} mW m⁻² nm⁻¹ sr⁻¹.`] });
  key(box, [["f1", "desert", "dot"], ["f4", "city", "dot"]]);
}

const WAY = { none: "the rate alone", wind: "and the wind", light: "and the brightness of the ground", noise: "and the noise of the scene", all: "wind, brightness, noise and line", signal: "one number: signal over line" };
function one_number(box, alt) {
  const W = D.ways, names = Object.keys(WAY); bars(box, alt, names.map((n) => ({ words: WAY[n], value: -W[n].left_out, colour: n === "signal" ? "f1" : "f4", n })), { most: 0.36, first: names.length - 1, show: (v) => num(v, 3), tell: (r) => [`${WAY[r.n][0].toUpperCase() + WAY[r.n].slice(1)}: `, [num(r.value, 3)], " lost per leak in scenes that the curve has never seen (0 is perfect)."] });
}

function suns(box, alt) {
  const K = { desert: ["desert", "f1"], city: ["city", "f4"], farmland: ["fields", "f3"] }, names = Object.keys(K), of = (n) => D.suns.filter((s) => s.scene === n), at = of("desert").map((s, k) => names.reduce((a, n) => a + of(n)[k].sun, 0) / 3);
  curves(box, alt, { x: at, ticks: [40, 50, 60, 70, 78].map((v) => [v, `${v}°`]), xlab: "the Sun's angle from overhead", ylab: `kg/h seen half of the time in ${D.sun_wind} m/s`, y: [0, 1600], rows: [0, 500, 1000, 1500].map((v) => [v, count(v)]), left: 46, first: 0, keys: names.map((n) => [K[n][1], K[n][0]]), lines: () => names.map((n) => ({ y: of(n).map((s) => s.half.best), lo: of(n).map((s) => s.half.low), hi: of(n).map((s) => s.half.high), colour: K[n][1], dots: true })), tell: (i) => [`Sun at ${num(at[i], 0)}°: `, ...names.flatMap((n, k) => [k ? ", " : "", K[n][0] + " ", [`${about(of(n)[i].half.best)} kg/h`]]), "."] });
}

const FIGURES = { wind, calm, grounds, one_number, suns };
