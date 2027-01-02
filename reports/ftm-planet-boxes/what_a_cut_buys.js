// ---- tutorial 31.5: what a cut buys
const T = D.tonne, P = D.paths, F = D.flows, S = D.seen, L = D.leak, cut = (v, n) => v.slice(0, n + 1), WORLDS = [["rise", "f3", "it keeps rising"], ["hold", "muted", "nothing changes"], ["pledge", "f4", "30 % of people's tap by 2030"], ["half", "f1", "half of it by 2030"]];

// one tonne of each
function tonne(box, alt) {
  const x = cut(T.years, 100), both = (k) => { const m = cut(T[k].methane, 100), c = cut(T[k].co2, 100), top = Math.max(...m); return [m.map((v) => v / top), c.map((v) => v / top), m, c]; }, ticks = every(0, 100, 20), keys = [["f1", "a tonne of methane"], ["f4", "a tonne of CO₂"]];
  const one = (k, ylab, words, tell) => (h) => { const [m, c] = k === "left" ? [cut(T.left.methane, 100), cut(T.left.co2, 100)] : both(k); curves(h, words, { x, first: 20, ticks, xlab: "years after it got out", ylab, y: [0, 1.04], rows: shareRows, lines: () => [{ y: m, colour: "f1" }, { y: c, colour: "f4" }], keys, tell: (i) => tell(i, m, c) }); };
  const times = (i, m, c) => num(m[i] / c[i], 0);
  views(box, ["still in the air", "the push", "the warming"], 2, [one("left", "share still in the air", "What is left of a tonne of each gas over a century. Methane is nearly gone after fifty years, of carbon dioxide four tenths stay", (i, m, c) => [`After ${x[i]} years `, [pc(m[i], 0)], ` of the methane and `, [pc(c[i], 0)], " of the CO₂ are left."]),
    one("push", "push on the climate, methane's first year is 100 %", "The push of a tonne of each gas on the climate. Methane starts more than a hundred times higher and fades, carbon dioxide is hardly off the floor", (i, m, c) => [`After ${x[i]} years the methane pushes `, [`${times(i, m, c)} times`], " as hard as the CO₂."]),
    one("heat", "warming, the peak is 100 %", alt, (i, m, c) => (i ? [`After ${x[i]} years the methane has warmed the planet `, [`${times(i, m, c)} times`], " as much as the CO₂."] : ["The year it gets out: nothing yet."]))]);
}

// the exchange rate, year by year
function price(box, alt) {
  const x = T.years.slice(1, 101), g = T.gwp.slice(1, 101), h = T.gtp.slice(0, 100); curves(box, alt, { x, first: 19, ticks: yearsAt(1, 20, 40, 60, 80, 100), xlab: "how many years you look ahead", ylab: "tonnes of CO₂ for a tonne of methane", y: [0, 125], rows: every(0, 120, 20), lines: () => [{ y: g, colour: "f1" }, { y: h, colour: "f4" }], keys: [["f1", "the push, added up (GWP)"], ["f4", "the warming in that year (GTP)"]], tell: (i) => [`Over ${x[i]} years a tonne of methane counts as `, [`${num(g[i], 0)} tonnes`], ` of CO₂ by GWP, and as `, [`${num(h[i], 0)}`], " by GTP."] });
}

// two taps with the same price, for a hundred years and then shut
function flows(box, alt) {
  curves(box, alt, { x: F.years, first: 100, ticks: every(0, 200, 50), xlab: "years after the taps open; shut after 100", ylab: "warming, the highest is 100 %", y: [0, 1.04], rows: shareRows, lines: () => [{ y: F.methane, colour: "f1" }, { y: F.co2, colour: "f4" }], keys: [["f1", "a tap of methane"], ["f4", "a tap of CO₂ with the same GWP over 100 years"]], tell: (i) => [`After ${F.years[i]} years: `, [pc(F.methane[i], 0)], ` for methane, `, [pc(F.co2[i], 0)], " for CO₂."] });
}

// the world's tap, and what follows
function paths(box, alt) {
  const ticks = yearsAt(2025, 2040, 2060, 2080, 2100), x = P.years, W = P.worlds, keys = WORLDS.map(([, c, w]) => [c, w]), lines = (k, sign = 1) => WORLDS.map(([w, c]) => ({ y: W[w][k].map((v) => sign * v), colour: c, dash: w === "hold" }));
  const all = (i, k, d, sign = 1, f = (v) => num(v, d)) => WORLDS.flatMap(([w, , t], n) => [[f(sign * W[w][k][i])], ` if ${t}${n < 3 ? ", " : "."}`]);
  views(box, ["the tap", "the level", "the warming"], 1, [(h) => curves(h, "The world's tap in four futures, from about 609 Tg a year in 2025", { x, first: 15, ticks, xlab: "year", ylab: "Tg of methane a year", y: [350, 750], rows: every(400, 700, 100), lines: () => lines("tap"), keys, tell: (i) => [`${x[i]}, Tg a year: `, ...all(i, "tap", 0)] }),
    (h) => curves(h, alt, { x, first: 15, ticks, xlab: "year", ylab: "methane, ppb", y: [1200, 2600], rows: every(1200, 2400, 400), lines: () => lines("level"), keys, tell: (i) => [`${x[i]}, in ppb: `, ...all(i, "level", 0)] }),
    (h) => curves(h, "The warming of four futures against a tap that stays as it is. The pledge cools by about 0.1 degrees in 2050 and half by 0.16, and a tap that keeps rising warms by 0.05", { x, first: 25, ticks, xlab: "year", ylab: "°C against “nothing changes”", y: [-0.25, 0.16], left: 50, rows: every(-0.2, 0.1, 0.1, (v) => (Math.abs(v) < 0.01 ? "0" : more(v, 1))), lines: () => WORLDS.map(([w, c]) => ({ y: W[w].cooler, lo: w === "pledge" ? W[w].cooler_range.low : null, hi: w === "pledge" ? W[w].cooler_range.high : null, colour: c, dash: w === "hold" })), keys: [...keys, ["f4", "shaded: 9 in 10 for the pledge", "dot"]], tell: (i) => [`${x[i]}, in °C: `, ...all(i, "cooler", 2, 1, (v) => (Math.abs(v) < 0.005 ? "0" : more(v, 2)))] })]);
}

// how soon the record would show the pledge
function seen(box, alt) {
  curves(box, alt, { x: S.years, first: 2, ticks: yearsAt(2026, 2028, 2030, 2032, 2034, 2036), xlab: "year", ylab: "ppb", y: [0, 260], rows: every(0, 250, 50), lines: () => [{ y: S.off.map((v) => 2 * v), colour: "muted", dash: true }, { y: S.gap.pledge.map((v) => -v), colour: "f4" }, { y: S.gap.half.map((v) => -v), colour: "f1" }], keys: [["f4", "below “nothing changes”: 30 % by 2030"], ["f1", "half by 2030"], ["muted", "twice the usual miss of a forecast"]], tell: (i) => [`${S.years[i]}: the pledge has the air `, [ppb(-S.gap.pledge[i])], ` lower, and half ${ppb(-S.gap.half[i])}. A forecast for that year is usually off by ${ppb(S.off[i])}.`] });
}

// a leak in the coin of CO2
function leak(box, alt) {
  const tools = make("div", box, "tools"), R = slider(tools, "leak", 1, 4.5, 0.001, lg(L.rate), (v) => `${about(10 ** v)} kg/h`), G = slider(tools, "days that it lasts", 1, 365, 1, 365, (v) => `${v}`), host = make("div", box); let f;
  const t = () => (10 ** R.value * 24 * G.value) / 1000, g = D.fossil, marks = [[D.car, "a car, a year"], [1e3 * D.car, "1,000 cars"], [1e5 * D.car, "100,000"]], p = plot(host, alt, (W) => { const H = 158, v = g.map((x) => Math.max(lg(t() * x), 0)); f = frame(W, H, [0, 7.3], [0, 2], { yticks: [], left: 12, top: 6, xticks: [[0, "1"], [2, "100"], [4, "10,000"], [6, "1 million"]], x: "tonnes of CO₂", y: " " }); return [H, f.s + marks.map(([m, w]) => `<line x1="${f.X(lg(m))}" x2="${f.X(lg(m))}" y1="22" y2="${H - f.B}" stroke="var(--muted)" stroke-dasharray="3 4"/>` + text(f.X(lg(m)), 16, w, "middle")).join("") + v.map((x, k) => { const y = 52 + 42 * k, c = ["f1", "f4"][k]; return text(12, y - 9, ["over 20 years", "over 100 years"][k], "start", "ink") + `<line x1="${f.X(0)}" x2="${f.X(x)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="2"/>` + dot(f.X(x), y, c, 6); }).join("")]; });
  const out = quiet(box); moved([R, G], () => { p.redraw(); say(out, [`${about(t())} tonnes`], ` of methane count as `, [`${about(t() * g[0])} tonnes of CO₂`], ` over 20 years, or ${about(t() * g[1])} over 100. That's what `, [`${about((t() * g[0]) / D.car)} cars`], ` or ${about((t() * g[1]) / D.car)} put out in a year.`); });
}

const FIGURES = { tonne, price, flows, paths, seen, leak };
