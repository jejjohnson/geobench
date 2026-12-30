// ---- tutorial 4.1: winners of winners, three dials, and three types
const FIRST = DATA.first, TOP = DATA.maxima, LAST = FIRST + TOP.length - 1;

// ---- the standard plot of yearly maxima (docs/apps/plots, `block-maxima`), with longer blocks
function record(box, alt) {
  let k = 1, year = 1995, n = year - FIRST, f; const DAY = 86400000, highs = unpack(DATA.highs, Int16Array), START = FIRST - 0.5, END = LAST + 1.5, begins = (y) => Date.UTC(y, 0, 1);
  const when = (i) => { const ms = begins(FIRST) + i * DAY, y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); }, at = Array.from(highs, (_, i) => when(i));
  const blocks = () => range(0, Math.floor(TOP.length / k) - 1, 1).map((b) => { const mine = TOP.slice(b * k, b * k + k), v = Math.max(...mine); return [b * k, v, b * k + mine.indexOf(v)]; });
  const show = choose(box, [1, 2, 3, 4].map((v) => [String(v), v === 1 ? "Every year" : `Every ${v} years`]), "1", (v) => { k = +v; move(Math.floor((year - FIRST) / k), false); p.redraw(); go(); });
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 330 : 400, mine = blocks(); f = frame(W, H, [START, END], [0, 49], { yticks: [0, 10, 20, 30, 40], xticks: decades(START, END, W), x: "year", y: "highest temperature of the day, °C" });
    let d = "", s = ""; highs.forEach((v, i) => { if (v !== -999) d += `M${f.X(at[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; }); const won = new Set(mine.map((b) => b[2]));
    if (k > 1) TOP.forEach((v, i) => { if (!won.has(i)) s += `<circle cx="${f.X(when(DATA.at[i])).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="2.6" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.2"/>`; });
    s += mine.map(([, v, i]) => dot(f.X(when(DATA.at[i])), f.Y(v), "ink", 3.4)).join("");
    return [H, `<g class="now"></g>` + f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + s];
  });
  const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "largest of its block", "dot"]]);
  const go = () => { const mine = blocks(), [from, v, i] = mine[n], now = p.svg.querySelector(".now"), a = FIRST + from; if (now) now.innerHTML = `<rect x="${f.X(a).toFixed(1)}" y="${f.T}" width="${(f.X(k) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f1)" opacity="0.18"/>`; say(out, [`${mine.length} maxima`], `, each of ${k === 1 ? "one year" : `${k} years`}. The one of ${k === 1 ? a : `${a} to ${a + k - 1}`} is `, [degrees(v)], k === 1 ? "." : `, from ${FIRST + i}.`); };
  const move = (v, chosen = true) => { n = clamp(v, 0, Math.floor(TOP.length / k) - 1); if (chosen) { year = FIRST + n * k; go(); } }; hover(p.svg, (x) => move(Math.floor((Math.floor(f.back(x)) - FIRST) / k)), () => {}); arrows(p.svg, (d) => move(n + d)); show();
}

// ---- the maximum of n values from four laws: F(x)ⁿ, moved and scaled
const SQ = Math.sqrt(2 * Math.PI), erfc = (x) => { const z = Math.abs(x), t = 1 / (1 + z / 2), r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? r : 2 - r; };
const PARENTS = {   // over(x) = 1 − F(x), f(x), where they live, and the shape of their maxima
  uniform: { words: "With an end", over: (x) => clamp(1 - x, 0, 1), f: (x) => (x >= 0 && x <= 1 ? 1 : 0), ends: [0, 1], xi: -1, name: "a uniform law, which ends at 1" },
  normal: { words: "Normal", over: (x) => 0.5 * erfc(x / Math.SQRT2), f: (x) => Math.exp(-x * x / 2) / SQ, ends: [-6, 9], xi: 0, name: "a normal law" },
  exponential: { words: "Exponential", over: (x) => Math.exp(-Math.max(x, 0)), f: (x) => (x < 0 ? 0 : Math.exp(-x)), ends: [0, 40], xi: 0, name: "an exponential law" },
  pareto: { words: "Power law", over: (x) => Math.max(x, 1) ** -DATA.pareto, f: (x) => (x < 1 ? 0 : DATA.pareto * x ** (-DATA.pareto - 1)), ends: [1, 60], xi: 1 / DATA.pareto, name: "a power law" },
};
function parents(box, alt) {
  let kind = "exponential"; const show = choose(box, Object.entries(PARENTS).map(([k, q]) => [k, q.words]), kind, (k) => { kind = k; go(); }), tools = make("div", box, "tools"), many = slider(tools, "Values in a block, n", 0, 4, 0.02, 0, (v) => count(10 ** v)), xs = range(-4, 7, 0.02); let now;
  const law = () => { const q = PARENTS[kind], n = Math.round(10 ** many.value), logF = (x) => Math.log1p(-Math.min(q.over(x), 1 - 1e-300)); let [lo, hi] = q.ends; for (let i = 0; i < 80; i++) { const c = (lo + hi) / 2; n * logF(c) < -1 ? (lo = c) : (hi = c); } const b = (lo + hi) / 2, a = Math.exp(logF(b)) / (n * q.f(b)); return { q, n, b, a, ys: xs.map((z) => { const x = b + a * z, over = q.over(x); return over >= 1 ? 0 : a * n * q.f(x) * Math.exp((n - 1) * logF(x)); }) }; };
  const p = plot(box, alt, (W) => {
    const H = 290, limit = xs.map((z) => density(z, 0, 1, now.q.xi)), f = frame(W, H, [-4, 7], [0, 1.12 * Math.max(...limit, ...now.ys)], { yticks: [], left: 6, xticks: range(-4, 6, 2).map((v) => [v, num(v, 0)]), x: "maximum, moved and scaled", y: "density" }), px = xs.map(f.X), c = TYPES[typeOf(now.q.xi)].colour;
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>` + inBox("pa", f, W, H, fill(area(px, xs.map(() => f.Y(0)), now.ys.map((v) => f.Y(v))), "muted", 0.35) + line(path(px, limit.map((v) => f.Y(v))), c, 2.4))];
  });
  const out = quiet(box); key(box, [["muted", "largest of n values", "band"], ...Object.values(TYPES).map((t) => [t.colour, `limit: ${t.words}`])]);
  const go = () => { many.put(); now = law(); p.redraw(); say(out, now.n === 1 ? `One value from ${now.q.name}, so there's no maximum yet. ` : `The largest of ${count(now.n)} values from ${now.q.name}. `, "The limit has the shape ", [`ξ = ${num(now.q.xi, 2).replace(/\.?0+$/, "")}`], "."); };
  many.input.oninput = go; now = law(); show();
}

// ---- three dials on the axis where a Gumbel is a line
function dials(box, alt) {
  const [m, s, xi] = DATA.middle, tools = make("div", box, "tools"), a = slider(tools, "Location μ, the height at the mark", 38, 46, 0.01, m, (v) => degrees(v)), b = slider(tools, "Scale σ, the slope there", 0.4, 4, 0.01, s, (v) => degrees(v, 2)), c = slider(tools, "Shape ξ, the bend", -0.5, 0.5, 0.005, xi, (v) => num(v, 2)), g = make("div", tools, "group"), xs = range(-1.8, 7, 0.05), pts = ranked(TOP);
  button(g, "Seville's fit", () => set(m, s, xi)); button(g, "Same, straight", () => set(a.value, b.value, 0)); button(g, "Same, with ξ = 0.2", () => set(a.value, b.value, 0.2));
  const p = plot(box, alt, (W) => {
    const H = 330, v = [a.value, b.value, c.value], f = frame(W, H, [-1.8, 7], [36, 56], { yticks: [36, 40, 44, 48, 52, 56], xticks: [[0, "μ"], ...yearTicks(W).filter(([x]) => W > 480 || x > 1)], x: "return period, years", y: "hottest day of the year, °C" }), px = xs.map(f.X);
    const end = v[2] < -0.005 ? v[0] - v[1] / v[2] : null, lines = (end !== null && end < 56 ? `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(end)}" y2="${f.Y(end)}" stroke="var(--f4)" stroke-width="1.5" stroke-dasharray="2 4"/>` + text(f.L + 6, f.Y(end) - 5, "ceiling", "start") : "");
    return [H, f.s + inBox("di", f, W, H, `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1" stroke-dasharray="4 3"/>` + line(path(px, xs.map((x) => f.Y(v[0] + v[1] * x))), "muted", 1.5, 'stroke-dasharray="5 4"') + lines + line(path(px, xs.map((x) => f.Y(clamp(bent(x, ...v), 20, 90)))), TYPES[typeOf(v[2])].colour, 2.6)) + pts.filter(([x]) => x > -1.8).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 2.6)).join("") + dot(f.X(0), f.Y(v[0]), "f2", 5)];
  });
  const out = quiet(box); key(box, [["ink", `the ${TOP.length} years`, "dot"], ["muted", "the slope at μ (dashed)"], ...Object.values(TYPES).map((t) => [t.colour, t.words])]);
  const set = (...v) => { [a.value, b.value, c.value] = v; go(); }, go = () => { for (const d of [a, b, c]) d.put(); p.redraw(); const v = [a.value, b.value, c.value], over = TOP.filter((q) => q > v[0]).length; say(out, [`${over} of ${TOP.length} years`], ` are hotter than μ (the law expects ${num(TOP.length * (1 - Math.exp(-1)), 0)}). The ${DATA.period}-year level is `, [degrees(bent(flat(DATA.period), ...v))], v[2] < -0.005 ? `, and no year can pass ${degrees(v[0] - v[1] / v[2])}.` : ", and there is no ceiling."); };
  for (const d of [a, b, c]) d.input.oninput = go; go();
}

// ---- the yearly law, asked about longer blocks
function stable(box, alt) {
  let k = "2"; const xs = DATA.paper, show = choose(box, Object.keys(DATA.blocks).map((v) => [v, v === "1" ? "1 year" : `${v} years`]), k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 320, { maxima, curve } = DATA.blocks[k], one = DATA.blocks["1"].curve, f = frame(W, H, [-1.6, 5], [38, 49], { yticks: [38, 40, 42, 44, 46, 48], xticks: yearTicks(W, 100), x: "return period, blocks", y: "hottest day of the block, °C" }), px = xs.map(f.X), Y = (v) => f.Y(clamp(v, 30, 60));
    return [H, f.s + inBox("st", f, W, H, (k === "1" ? "" : line(path(px, one.map((b) => Y(b[0]))), "muted", 1.5, 'stroke-dasharray="5 4"')) + fill(area(px, curve.map((b) => Y(b[1])), curve.map((b) => Y(b[2]))), "f4") + line(path(px, curve.map((b) => Y(b[0]))), "f4", 2.4)) + ranked(maxima).filter(([x]) => x > -1.6).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 3)).join("")];
  });
  const out = quiet(box); key(box, [["ink", "the maxima of the blocks", "dot"], ["f4", "what the yearly law says about them, with 90 %"], ["muted", "one year (dashed)"]]);
  const go = () => { p.redraw(); const { maxima, said, own } = DATA.blocks[k]; say(out, `${maxima.length} blocks. `, ...(k === "1" ? ["This is the fit itself: "] : ["The yearly law says "]), ["μ = " + degrees(said.location[0]), ], ", ", ["σ = " + degrees(said.scale[0])], k === "1" ? "." : `. A fit to the ${maxima.length} blocks alone says ${degrees(own.location[0])} and ${degrees(own.scale[0])}.`); }; show();
}

// ---- the best law of each type
function types(box, alt) {
  let i = flat(DATA.period), f; const xs = range(-1.6, flat(1000) + 0.1, 0.05), pts = ranked(TOP), kinds = ["weibull", "gumbel"];
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [-1.6, flat(1000) + 0.1], [38, 54], { yticks: [38, 42, 46, 50, 54], xticks: yearTicks(W), x: "return period, years", y: "hottest day of the year, °C" }); const past = f.X(flat(TOP.length));
    let s = `<rect x="${past.toFixed(1)}" y="${f.T}" width="${(W - f.R - past).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s; for (const k of kinds) s += inBox("ty" + k, f, W, H, line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(bent(x, ...DATA.types[k].best), 20, 90)))), TYPES[k].colour, 2.6));
    return [H, s + pts.filter(([x]) => x > -1.6).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 2.8)).join("") + `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["ink", `the ${TOP.length} years`, "dot"], ["f4", "best Weibull"], ["f3", "best Gumbel, and best Fréchet"]]);
  const go = () => { p.redraw(); const T = 1 / -Math.expm1(-Math.exp(-i)), [a, b] = kinds.map((k) => bent(i, ...DATA.types[k].best)); say(out, `Once in ${T < 10 ? num(T, 1) : count(+T.toPrecision(2))} years: `, [degrees(a)], " for the Weibull, ", [degrees(b)], " for the Gumbel."); };
  hover(p.svg, (x) => { i = clamp(f.back(x), 0, flat(1000)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 0.1 * d, 0, flat(1000)); go(); }); go();
}

// ---- how long a record has to be to know its type
function signs(box, alt) {
  const COLOURS_OF = { ceiling: "f4", light: "f3", heavy: "f1" }, lengths = DATA.signs.ceiling.map((r) => r.years), tools = make("div", box, "tools"), pick = slider(tools, "Length of the record", 0, lengths.length - 1, 1, lengths.indexOf(TOP.length), (v) => `${lengths[v]} years`), LOW = -0.46, WIDE = 0.04, bins = range(LOW, 0.42, WIDE), rows = Object.entries(DATA.signs);
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [LOW, 0.46], [0, 3], { yticks: [], left: 6, xticks: [[-0.4, "−0.4"], [-0.2, "−0.2"], [0, "0"], [0.2, "0.2"], [0.4, "0.4"]], x: "estimated shape ξ", y: "number of records" }); let s = f.s;
    rows.forEach(([k, r], j) => { const mine = r[pick.value].middles, base = 2 - j, counts = bins.map((b) => mine.filter((v) => v >= b && v < b + WIDE).length), xi = DATA.shapes[k]; s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(base)}" y2="${f.Y(base)}" stroke="var(--rule)"/>`;
      counts.forEach((c, i) => { if (c) { const h = (0.8 * c) / (0.4 * mine.length); s += `<rect x="${(f.X(bins[i]) + 0.8).toFixed(1)}" y="${f.Y(base + h).toFixed(1)}" width="${(f.X(WIDE) - f.X(0) - 1.6).toFixed(1)}" height="${(f.Y(base) - f.Y(base + h)).toFixed(1)}" fill="var(--${COLOURS_OF[k]})" opacity="0.65"/>`; } });
      s += `<line x1="${f.X(xi)}" x2="${f.X(xi)}" y1="${f.Y(base)}" y2="${f.Y(base + 0.86)}" stroke="var(--ink)" stroke-width="1.6"/>` + text(f.X(xi) + (xi > 0.1 ? 6 : xi < -0.1 ? -6 : 6), f.Y(base + 0.8), `true ξ = ${num(xi, xi ? 2 : 0)}`, xi < -0.1 ? "end" : "start", "ink"); });
    return [H, s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 3"/>`];
  });
  const out = quiet(box); key(box, [["f4", "records from a Weibull", "band"], ["f3", "from a Gumbel", "band"], ["f1", "from a Fréchet", "band"]]);
  const go = () => { pick.put(); p.redraw(); const [a, , c] = rows.map(([, r]) => r[pick.value]); say(out, `With ${lengths[pick.value]} years, the ceiling is known for sure in `, [`${num(100 * a.ceiling, 0)} %`], " of the records that have one, and the heavy tail in ", [`${num(100 * c.heavy, 0)} %`], "."); };
  pick.input.oninput = go; go();
}

const FIGURES = { record, parents, dials, stable, types, signs };
