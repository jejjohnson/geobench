// ---- the wettest days in València: rain in mm; the normal law is always f1, the GEV f4
const FIRST = DATA.first, TOP = DATA.top, YEARS = TOP.map((_, i) => FIRST + i), COUNT = TOP.length, STORM = DATA.storm, LAST = FIRST + COUNT - 1;
const mm = (v, d = 1) => `${num(v, d)} mm`;
const about = (n) => (n >= 1e6 ? "more than a million" : count(+n.toPrecision(2)));   // two digits are all that a tail knows
const LAWS = { normal: { colour: "f1", words: "normal law" }, gev: { colour: "f4", words: "GEV" } };
const DRAWS = Object.fromEntries(Object.entries(DATA.draws).map(([k, v]) => [k, unpack(v, Float32Array)]));

// ---- the two laws
const erfc = (x) => { const z = Math.abs(x), t = 1 / (1 + z / 2), r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? r : 2 - r; };
const beyond = (z) => 0.5 * erfc(z / Math.SQRT2);   // 1 − Φ
const DEVIATES = new Map();
function deviate(p) { if (!DEVIATES.has(p)) { let a = -9, b = 9; for (let i = 0; i < 50; i++) { const c = (a + b) / 2; beyond(c) > p ? (a = c) : (b = c); } DEVIATES.set(p, a); } return DEVIATES.get(p); }   // the z that a normal number passes with chance p
const over = (law, v, a) => (law === "normal" ? beyond((v - a[0]) / a[1]) : above(v, ...a));
const levelFor = (law, T, m, s, xi) => (law === "normal" ? m + s * deviate(1 / T) : levelOf(T, m, s, xi));
const shapeOf = (law, v, a) => (law === "normal" ? Math.exp(-0.5 * ((v - a[0]) / a[1]) ** 2) / a[1] / Math.sqrt(2 * Math.PI) : density(v, ...a));
const drawn = (from, law, T) => { const [m, s, xi] = ["location", "scale", "shape"].map((k) => DRAWS[`${from}_${k}`]); return ends(Array.from(m, (v, i) => levelFor(law, T, v, s[i], xi?.[i]))); };
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const PERIODS = [2, 5, 10, 20, 50, 100, 200, 500, 1000], periods = (W) => PERIODS.filter((v) => W > 480 || [2, 10, 100, 1000].includes(v)).map((v) => [Math.log10(v), count(v)]);

// ---- every day and the wettest of each year: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  let year = STORM.year; const START = FIRST - 0.5, END = LAST + 1.5, DAY = 86400000, rain = unpack(DATA.rain, Int16Array); let f;
  const begins = (y) => Date.UTC(y, 0, 1), when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); };
  const at = Array.from(rain, (_, i) => when(begins(FIRST) + i * DAY)), place = (i) => [f.X(when(Date.parse(DATA.days[i]))), f.Y(TOP[i])];
  const marked = () => `<rect x="${f.X(year).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f3)" opacity="0.2"/>` + dot(...place(year - FIRST), "f3", 5.5);
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 330 : 400; f = frame(W, H, [START, END], [0, 280], { yticks: [0, 50, 100, 150, 200, 250], xticks: decades(START, END, W), x: "year", y: "rain of the day, mm" });
    let d = ""; rain.forEach((v, i) => { if (v > 0) d += `M${f.X(at[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; });
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.6 : 2}" stroke-linecap="round" opacity="0.5"/>` + YEARS.map((_, i) => dot(...place(i))).join("") + `<g class="now">${marked()}</g>`];
  });
  const out = quiet(box); key(box, [["muted", "every day with rain", "dot"], ["ink", "wettest day of the year", "dot"]]);
  const go = () => { const now = p.svg.querySelector(".now"), i = year - FIRST, rank = TOP.filter((v) => v > TOP[i]).length + 1; if (now) now.innerHTML = marked(); say(out, [mm(TOP[i])], ` on ${date(DATA.days[i])}, the wettest day of ${year}. It's number ${rank} of the ${COUNT} years.`); };
  const move = (d) => { year = clamp(year + d, FIRST, LAST); go(); };
  hover(p.svg, (x) => { year = clamp(Math.floor(f.back(x)), FIRST, LAST); go(); }, () => {}); arrows(p.svg, move); go();
}

// ---- a mean and a standard deviation, for three heaps of numbers
function days(box, alt) {
  const rain = Array.from(unpack(DATA.rain, Int16Array)).filter((v) => v >= 0).map((v) => v / 10), WIDE = 10, bins = range(0, 270, WIDE);
  const heaps = { every: rain, wet: rain.filter((v) => v >= DATA.wet), top: TOP }, names = { every: "days", wet: "wet days", top: "years" }; let kind = "every";
  const counts = Object.fromEntries(Object.entries(heaps).map(([k, h]) => [k, bins.map((b) => h.filter((v) => v >= b && v < b + WIDE).length)]));
  const show = choose(box, [["every", "Every day"], ["wet", "Wet days"], ["top", "Wettest day of each year"]], kind, (k) => { kind = k; p.redraw(); go(); });
  const low = Math.log10(0.5);
  const p = plot(box, alt, (W) => {
    const H = 300, { mean, sd } = DATA.by_hand[kind], n = heaps[kind].length, f = frame(W, H, [0, 280], [low, 4.8], { left: 48, yticks: [], xticks: [0, 50, 100, 150, 200, 250].map((v) => [v, String(v)]), x: "rain, mm", y: `number of ${names[kind]}, each step is ten times more` });
    let s = f.s; for (const v of [1, 10, 100, 1000, 10000]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(Math.log10(v))}" y2="${f.Y(Math.log10(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(Math.log10(v)) + 4, count(v), "end");
    counts[kind].forEach((c, i) => { if (c) s += `<rect x="${(f.X(bins[i]) + 1).toFixed(1)}" y="${f.Y(Math.log10(c)).toFixed(1)}" width="${(f.X(WIDE) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(low) - f.Y(Math.log10(c))).toFixed(1)}" fill="var(--muted)" opacity="0.45"/>`; });
    const xs = range(0, 280, 1), ys = xs.map((x) => f.Y(clamp(Math.log10(Math.max(n * (beyond((x - WIDE / 2 - mean) / sd) - beyond((x + WIDE / 2 - mean) / sd)), 1e-9)), low - 1, 4.8)));
    return [H, s + inBox("dy", f, W, H, line(path(xs.map(f.X), ys), "f1", 2.4))];
  });
  const out = quiet(box); key(box, [["muted", "what came", "band"], ["f1", "a normal law with the same mean and spread"]]);
  const go = () => { const h = DATA.by_hand[kind]; say(out, "Mean ", [mm(h.mean, kind === "every" ? 2 : 1)], ", standard deviation ", [mm(h.sd)], `. The storm of ${STORM.year} is ${num(h.away, 0)} standard deviations above the mean, and the normal law puts ${num(100 * h.below_zero, 0)} % of the ${names[kind]} below zero rain.`); }; show();
}

// ---- both laws, in the middle and in the tail
function laws(box, alt) {
  let view = "middle", x = 150, f; const HIGH = 400, WIDE = 20, bins = range(0, 260, WIDE), bars = bins.map((b) => TOP.filter((v) => v >= b && v < b + WIDE).length / COUNT / WIDE), xs = range(0, HIGH, 1), sorted = [...TOP].sort((p, q) => q - p);
  const show = choose(box, [["middle", "The middle"], ["tail", "The tail"]], view, (k) => { view = k; if (k === "tail" && x < 200) x = 10 * Math.floor(STORM.value / 10); p.redraw(); go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, xticks = range(0, HIGH, 100).map((v) => [v, String(v)]), names = Object.entries(LAWS); let s;
    if (view === "middle") {
      f = frame(W, H, [0, HIGH], [0, 0.0165], { yticks: [], left: 6, xticks, x: "wettest day of the year, mm", y: "share of the years" }); s = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>`;
      bins.forEach((b, i) => { s += `<rect x="${(f.X(b) + 1).toFixed(1)}" y="${f.Y(bars[i]).toFixed(1)}" width="${(f.X(WIDE) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(0) - f.Y(bars[i])).toFixed(1)}" fill="var(--muted)" opacity="0.35"/>`; });
      for (const [law, { colour }] of names) s += line(path(xs.map(f.X), xs.map((v) => f.Y(shapeOf(law, v, DATA.best[law])))), colour, 2.4);
    } else {
      f = frame(W, H, [0, HIGH], [-6, 0], { left: 66, top: 24, yticks: [], xticks, x: "rain in a day, mm", y: "chance that a year passes it" }); s = f.s;
      ["always", "1 in 10", "1 in 100", "1 in 1,000", "10,000", "100,000", "million"].forEach((w, i) => { s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(-i)}" y2="${f.Y(-i)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(-i) + 4, w, "end"); });
      s += inBox("lw", f, W, H, names.map(([law, { colour }]) => line(path(xs.map(f.X), xs.map((v) => f.Y(clamp(Math.log10(Math.max(over(law, v, DATA.best[law]), 1e-9)), -8, 0)))), colour, 2.4)).join(""));
      sorted.forEach((v, i) => { s += dot(f.X(v), f.Y(Math.log10((i + 1) / (COUNT + 1))), "ink", 2.8); });
    }
    return [H, s + upright(f, H, f.X(x))];
  });
  const out = quiet(box); key(box, [["muted", `the ${COUNT} years`, "band"], ["f1", "normal law"], ["f4", "GEV"]]);
  const go = () => { p.redraw(); const [a, b] = ["normal", "gev"].map((law) => 1 / over(law, x, DATA.best[law])), seen = TOP.filter((v) => v > x).length; say(out, `A year with more than ${mm(x, 0)} in a day: once in `, [`${about(a)} years`], " for the normal law, once in ", [`${about(b)} years`], ` for the GEV. It came ${seen === 0 ? "in none" : `in ${seen}`} of the ${COUNT} years.`); };
  hover(p.svg, (q) => { x = clamp(Math.round(f.back(q)), 1, HIGH); go(); }, () => {}); arrows(p.svg, (d) => { x = clamp(x + 5 * d, 1, HIGH); go(); }); show();
}

// ---- return levels of both laws
const curves = (from, law, f, xs, high) => { const px = xs.map(f.X), b = xs.map((x) => drawn(from, law, 10 ** x)), Y = (v) => f.Y(Math.min(v, high)), { colour } = LAWS[law]; return fill(area(px, b.map((v) => Y(v[0])), b.map((v) => Y(v[2]))), colour) + line(path(px, b.map((v) => f.Y(v[1]))), colour, 2.4); };
const plotted = (tops, f) => [...tops].sort((p, q) => q - p).map((v, i) => [(tops.length + 1) / (i + 1), v]).filter(([T]) => T > 1.5).map(([T, v]) => dot(f.X(Math.log10(T)), f.Y(v), "ink", 2.8)).join("");
function levels(box, alt) {
  const tools = make("div", box, "tools"), wait = slider(tools, "Once in", Math.log10(2), 3, 0.005, Math.log10(DATA.period), (v) => `${count(10 ** v)} years`), xs = range(Math.log10(1.5), 3, 0.06), HIGH = 620; let f, kept = "";
  const p = plot(box, alt, (W) => {
    const H = 340; f = frame(W, H, [xs[0], 3.09], [0, HIGH], { yticks: [0, 100, 200, 300, 400, 500, 600], xticks: periods(W), x: "return period, years", y: "wettest day of the year, mm" }); const past = f.X(Math.log10(COUNT));
    kept = `<rect x="${past.toFixed(1)}" y="${f.T}" width="${(W - f.R - past).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + text(past + 6, H - f.B - 8, "beyond the data", "start") + inBox("lv", f, W, H, curves("gev", "gev", f, xs, HIGH) + curves("normal", "normal", f, xs, HIGH)) + plotted(TOP, f);
    return [H, kept + `<g class="now">${marks(W, H)}</g>`];
  });
  const marks = (W, H) => upright(f, H, f.X(wait.value)) + ["gev", "normal"].map((law) => dot(f.X(wait.value), f.Y(drawn(law, law, 10 ** wait.value)[1]), LAWS[law].colour, 5.5)).join("");
  const out = quiet(box); key(box, [["ink", `the ${COUNT} years`, "dot"], ["f1", "normal law, with 90 %"], ["f4", "GEV, with 90 %"]]);
  const go = () => { wait.put(); const now = p.svg.querySelector(".now"), H = p.svg.viewBox.baseVal.height; if (now) now.innerHTML = marks(0, H); const [a, b] = ["normal", "gev"].map((law) => drawn(law, law, 10 ** wait.value)); say(out, `Once in ${count(10 ** wait.value)} years: `, [mm(a[1], 0)], ` (${num(a[0], 0)} to ${num(a[2], 0)}) for the normal law, `, [mm(b[1], 0)], ` (${num(b[0], 0)} to ${num(b[2], 0)}) for the GEV.`); };
  wait.input.oninput = go; hover(p.svg, (x) => { wait.value = clamp(f.back(x), Math.log10(2), 3); go(); }, () => {}); go();
}

// ---- the check, for each law
function check(box, alt) {
  const seen = TOP.map((v, i) => [v, YEARS[i]]).sort((p, q) => p[0] - q[0]); let law = "normal", near = COUNT - 1, f;
  const show = choose(box, [["normal", "Normal law"], ["gev", "GEV"]], law, (k) => { law = k; go(); });
  const p = plot(box, alt, (W) => {
    const { fitted, low, high } = DATA.check[law], { colour } = LAWS[law], H = Math.min(W, 380), px = () => fitted.map(f.X), ticks = [0, 100, 200, 300]; f = frame(W, H, [-45, 320], [-60, 420], { yticks: [0, 100, 200, 300, 400], xticks: ticks.map((v) => [v, String(v)]), x: "what the law expects at this rank, mm", y: "what came, mm" });
    let s = f.s + fill(area(px(), low.map(f.Y), high.map((v) => f.Y(Math.min(v, 420)))), colour) + line(path([f.X(fitted[0]), f.X(fitted.at(-1))], [f.Y(fitted[0]), f.Y(fitted.at(-1))]), colour, 1.6);
    seen.forEach(([v], i) => { const off = v < low[i] || v > high[i]; s += i === near ? dot(px()[i], f.Y(v), "f3", 5.5) : off ? `<circle cx="${px()[i].toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="3.2" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.6"/>` : dot(px()[i], f.Y(v)); }); return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "a year (open: outside the band)", "dot"], ["muted", "what chance does, 90 %", "band"]]);
  const go = () => { p.redraw(); const { fitted, low, high, outside } = DATA.check[law], [v, y] = seen[near]; say(out, [`${outside} of ${COUNT}`], ` years are outside the band of the ${LAWS[law].words}. ${y}, number ${COUNT - near} from the top: ${mm(v)}. The law expects ${mm(fitted[near], 0)} there, and chance makes it anything from ${num(low[near], 0)} to ${num(high[near], 0)}.`); };
  hover(p.svg, (x) => { const v = f.back(x), { fitted } = DATA.check[law]; near = fitted.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(fitted[b] - v) ? i : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { near = clamp(near + d, 0, COUNT - 1); go(); }); show();
}

// ---- the same question, asked every year
function growing(box, alt) {
  const G = DATA.growing, START = G.gev[0][0], tools = make("div", box, "tools"), when = slider(tools, "You stand at the end of", START, LAST, 1, START, (v) => String(v)); let f;
  const p = plot(box, alt, (W) => {
    const H = 340; f = frame(W, H, [FIRST - 1, LAST + 1], [0, 550], { yticks: [0, 100, 200, 300, 400, 500], xticks: decades(FIRST, LAST, W), x: "year", y: "mm" }); let s = f.s;
    for (const law of ["gev", "normal"]) {
      const g = G[law].filter((q) => q[0] <= when.value), px = g.map((q) => f.X(q[0])), { colour } = LAWS[law], [, mid, lo, hi] = g.at(-1), x = px.at(-1);
      if (g.length > 1) s += fill(area(px, g.map((q) => f.Y(q[2])), g.map((q) => f.Y(q[3]))), colour) + line(path(px, g.map((q) => f.Y(q[1]))), colour, 2.2);
      s += line(path([x, f.X(LAST + 1)], [f.Y(mid), f.Y(mid)]), colour, 1.4, 'stroke-dasharray="5 4"') + `<line x1="${x}" x2="${x}" y1="${f.Y(lo)}" y2="${f.Y(hi)}" stroke="var(--${colour})" stroke-width="4"/>` + dot(x, f.Y(mid), colour, 5);
    }
    TOP.forEach((v, i) => { s += dot(f.X(YEARS[i]), f.Y(v), YEARS[i] > when.value ? "muted" : "ink", 3); }); return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "years you have seen", "dot"], ["muted", "years to come", "dot"], ["f1", "normal law, with 90 %"], ["f4", "GEV, with 90 %"]]);
  const go = () => { when.put(); p.redraw(); const [a, b] = ["normal", "gev"].map((law) => G[law].find((q) => q[0] === when.value)); say(out, `At the end of ${when.value}, a day like the storm of ${STORM.year} comes once in `, [`${about(a[4])} years`], " for the normal law, and once in ", [`${about(b[4])} years`], ` for the GEV. The ${DATA.period}-year levels are ${mm(a[1], 0)} and ${mm(b[1], 0)}.`); };
  when.input.oninput = go; hover(p.svg, (x) => { when.value = clamp(Math.round(f.back(x)), START, LAST); go(); }, () => {}); go();
}

// ---- the same two laws, for heat and for rain
function cities(box, alt) {
  const parts = halves(box, ["Hottest day in Seville", "Wettest day in València"]), xs = range(Math.log10(1.5), 3, 0.06);
  [["seville", "seville_gev", DATA.seville, [38, 51], range(40, 50, 2), "°C"], ["normal", "gev", TOP, [0, 620], range(0, 600, 100), "mm"]].forEach(([normal, gev, tops, span, yticks, unit], i) => plot(parts[i], i ? "The same for the rain of València: the two curves part after ten years, and the GEV is far higher" : alt, (W) => {
    const H = 280, f = frame(W, H, [xs[0], 3.09], span, { yticks, xticks: [2, 10, 100, 1000].map((v) => [Math.log10(v), count(v)]), x: "return period, years", y: unit });
    return [H, f.s + inBox(`ct${i}`, f, W, H, curves(gev, "gev", f, xs, span[1]) + curves(normal, "normal", f, xs, span[1])) + plotted(tops, f)];
  }));
  key(box, [["ink", "the years", "dot"], ["f1", "normal law, with 90 %"], ["f4", "GEV, with 90 %"]]);
}

const FIGURES = { record, days, laws, levels, check, growing, cities };

