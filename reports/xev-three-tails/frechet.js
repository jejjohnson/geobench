// ---- tutorial 4.3: a power tail, what it does to records and averages, and two ways to its shape
const TOP = DATA.maxima, OLD = Math.max(...TOP), GEVLAW = ["location", "scale", "shape"].map((n) => DATA.opinions.gev[n][0]), LINE = ["location", "scale", "shape"].map((n) => DATA.opinions.gumbel[n][0]);
const mm = (v) => `${num(v, 0)} mm`, rateOf = (v, [m, s, xi]) => { const z = (v - m) / s; return Math.abs(xi) < 1e-9 ? Math.exp(-z) : Math.max(1 + xi * z, 0) ** (-1 / xi); }, passes = (v, law) => -Math.expm1(-rateOf(v, law)), passed = (p, law) => bent(-Math.log(-Math.log1p(-p)), ...law);
const gamma = (z) => (z < 0.5 ? Math.PI / (Math.sin(Math.PI * z) * gamma(1 - z)) : (() => { const c = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]; z -= 1; let a = 0.99999999999980993; c.forEach((v, i) => { a += v / (z + i + 1); }); const t = z + 7.5; return Math.sqrt(2 * Math.PI) * t ** (z + 0.5) * Math.exp(-t) * a; })());

// ---- when a record falls, by how much?
function broken(box, alt) {
  let u = OLD, f; const xs = range(100, 400, 2), more = (v, law, p) => passed(p * passes(v, law), law) - v, SHOWN = [["gumbel", LINE, "f3"], ["gev", GEVLAW, "f1"]];
  const p = plot(box, alt, (W) => {
    const H = 320; f = frame(W, H, [100, 400], [0, 420], { yticks: [0, 100, 200, 300, 400], xticks: range(100, 400, 100).map((v) => [v, num(v, 0)]), x: "old record, mm", y: "how far above it the new one lands, mm" }); const px = xs.map(f.X); let s = f.s;
    for (const [k, law, c] of SHOWN) s += inBox("br" + k, f, W, H, fill(area(px, xs.map((v) => f.Y(more(v, law, 0.95))), xs.map((v) => f.Y(more(v, law, 0.05)))), c, 0.18) + line(path(px, xs.map((v) => f.Y(more(v, law, 0.5)))), c, 2.6));
    return [H, s + `<line x1="${f.X(u)}" x2="${f.X(u)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["f3", "Gumbel, with 90 %"], ["f1", "GEV, with 90 %"]]);
  const go = () => { p.redraw(); say(out, `A year passes ${mm(u)}. Half of the time it's by more than `, [mm(more(u, LINE, 0.5))], " for the Gumbel, and by more than ", [mm(more(u, GEVLAW, 0.5))], " for the GEV."); };
  hover(p.svg, (x) => { u = clamp(f.back(x), 100, 400); go(); }, () => {}); arrows(p.svg, (d) => { u = clamp(u + 5 * d, 100, 400); go(); }); go();
}

// ---- averages of longer and longer records
function running(box, alt) {
  let shape = "0.18", what = "sd"; const R = DATA.running, at = R.at, show = choose(box, Object.keys(R.shapes).map((s) => [s, `ξ = ${s}`]), shape, (v) => { shape = v; go(); }), pick = choose(box, [["mean", "Mean"], ["sd", "Standard deviation"]], what, (v) => { what = v; go(); });
  const truth = () => { const x = +shape, g = (k) => gamma(1 - k * x); return what === "mean" ? (g(1) - 1) / x : 2 * x < 1 ? Math.sqrt(g(2) - g(1) ** 2) / x : Infinity; };
  const p = plot(box, alt, (W) => {
    const H = 310, rows = R.shapes[shape][what], most = Math.max(...rows.flat()) * 1.05, step = most > 60 ? 20 : most > 25 ? 10 : most > 10 ? 5 : most > 5 ? 2 : 1, f = frame(W, H, [Math.log10(at[0]), Math.log10(at.at(-1)) + 0.15], [0, most], { yticks: range(0, most, step), xticks: [10, 100, 1000, 10000, 100000].map((n) => [Math.log10(n), count(n)]), x: "years in the record", y: `${what === "mean" ? "mean" : "standard deviation"} so far, in units of σ` }), px = at.map((n) => f.X(Math.log10(n))), t = truth();
    return [H, f.s + (Number.isFinite(t) ? `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(t)}" y2="${f.Y(t)}" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="5 4"/>` : "") + rows.map((r, i) => line(path(px, r.map(f.Y)), ["f1", "f2", "f3", "f4"][i % 4], 2)).join("")];
  });
  const out = quiet(box); key(box, [["muted", "four made-up records, one colour each"], ["ink", "the value of the law, if it has one (dashed)"]]);
  const go = () => { p.redraw(); const t = truth(), rows = R.shapes[shape][what], j = at.findIndex((n) => n >= 100), ends = (i) => [Math.min(...rows.map((r) => r[i])), Math.max(...rows.map((r) => r[i]))].map((v) => num(v, 1)).join(" to "); say(out, `After 100 years: ${ends(j)} σ. After ${count(at.at(-1))}: ${ends(at.length - 1)} σ. `, Number.isFinite(t) ? "The law has " : "The law has ", [Number.isFinite(t) ? `${num(t, 2)} σ` : "no finite value"], "."); };
  show(); pick();
}

// ---- which storms make the average of yᵏ
function share(box, alt) {
  const tools = make("div", box, "tools"), power = slider(tools, "Damage grows like the rain to the power", 1, 5, 0.1, 1, (v) => num(v, 1)), xi = GEVLAW[2], seen = TOP.length, xs = range(-1.2, 9, 0.04);
  const part = (s, k) => { const y = Math.max(GEVLAW[0] + GEVLAW[1] * Math.expm1(-xi * s) / xi, 0); return y ? Math.exp(k * Math.log(y / 100) + s - Math.exp(s)) : 0; }, from = Math.log(-Math.log1p(-1 / seen));
  const beyond = (k) => { const low = -40 / (1 - k * xi), a = range(low, 3, (3 - low) / 6000).map((s) => [s, part(s, k)]); return a.filter(([s]) => s < from).reduce((t, [, v]) => t + v, 0) / a.reduce((t, [, v]) => t + v, 0); };
  const p = plot(box, alt, (W) => {
    const k = power.value, H = 300, ys = xs.map((x) => part(-x * Math.LN10, k)), f = frame(W, H, [-1.2, 9], [0, 1.1 * Math.max(...ys)], { yticks: [], left: 6, xticks: [[1, "10"], [3, "1,000"], [5, "100,000"], [7, "10 million"]], x: "return period of the storm, years", y: "share of the average damage" }), px = xs.map(f.X), cut = Math.log10(seen), far = xs.map((x, i) => i).filter((i) => xs[i] >= cut), near = xs.map((x, i) => i).filter((i) => xs[i] <= cut + 0.04), piece = (is, c) => fill(area(is.map((i) => px[i]), is.map(() => f.Y(0)), is.map((i) => f.Y(ys[i]))), c, 0.45);
    return [H, f.s + piece(near, "muted") + piece(far, "f1") + line(path(px, ys.map(f.Y)), "ink", 1.8) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>`];
  });
  const out = quiet(box); key(box, [["muted", `storms of up to ${seen} years`, "band"], ["f1", "rarer than that", "band"]]);
  const go = () => { power.put(); p.redraw(); const k = power.value; say(out, `Damage like y to the power ${num(k, 1)}: `, [`${num(100 * beyond(k), 0)} %`], ` of the average comes from storms rarer than once in ${seen} years.`); }; power.input.oninput = go; go();
}

// ---- Hill's estimate, for three records
function hill(box, alt) {
  let who = "power"; const WORDS = { power: "Pure power", shifted: "Power that starts at 0", rain: "València" }, H0 = DATA.hill, show = choose(box, Object.entries(WORDS), who, (v) => { who = v; go(); }); let i = 20, f;
  const p = plot(box, alt, (W) => {
    const H = 310, { k, shape } = H0[who], X = (n) => f.X(Math.log10(n)); f = frame(W, H, [1, 3], [0, 0.9], { yticks: [0, 0.2, 0.4, 0.6, 0.8], digits: 1, xticks: [10, 30, 100, 300, 1000].map((n) => [Math.log10(n), count(n)]), x: "largest days used", y: "estimated shape ξ" }); const px = k.map(X), off = (j) => (1.645 * shape[j]) / Math.sqrt(k[j]), b = DATA.opinions.gev.shape;
    const truth = who === "rain" ? `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(b[2])}" height="${f.Y(b[1]) - f.Y(b[2])}" fill="var(--f1)" opacity="0.16"/><line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(b[0])}" y2="${f.Y(b[0])}" stroke="var(--f1)" stroke-width="2"/>` : `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.power)}" y2="${f.Y(DATA.power)}" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="5 4"/>`;
    return [H, f.s + truth + inBox("hi", f, W, H, fill(area(px, shape.map((v, j) => f.Y(v - off(j))), shape.map((v, j) => f.Y(v + off(j)))), "f4", 0.2) + line(path(px, shape.map(f.Y)), "f4", 2.4)) + dot(px[i], f.Y(shape[i]), "f4", 4.5)];
  });
  const out = quiet(box); key(box, [["f4", "Hill's estimate, with 90 %"], ["ink", "true shape (dashed)"], ["f1", "València: the GEV of the yearly maxima, with 90 %"]]);
  const go = () => { p.redraw(); const { k, shape } = H0[who]; say(out, `The ${k[i]} largest of ${count(H0.days)} days say `, [`ξ = ${num(shape[i], 2)}`], who === "rain" ? `. The yearly maxima say ${num(DATA.opinions.gev.shape[0], 2)}.` : `. The truth is ${num(DATA.power, 2)}.`); };
  const near = (x) => { const v = 10 ** f.back(x), ks = H0[who].k; return ks.reduce((a, n, j) => (Math.abs(Math.log(n / v)) < Math.abs(Math.log(ks[a] / v)) ? j : a), 0); }; hover(p.svg, (x) => { i = near(x); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, H0[who].k.length - 1); go(); }); show();
}

// ---- three opinions about the shape
function opinions(box, alt) {
  let who = "gev"; const WORDS = { gev: "Any shape", frechet: "Fréchet only", world: "The world's stations" }, S = DATA.shapes, show = choose(box, Object.entries(WORDS), who, (v) => { who = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 280, most = 1.08 * Math.max(...Object.keys(WORDS).flatMap((k) => S[k])), f = frame(W, H, [-0.15, 0.55], [0, most], { yticks: [], left: 6, xticks: [[-0.1, "−0.1"], [0, "0"], [0.1, "0.1"], [0.2, "0.2"], [0.3, "0.3"], [0.4, "0.4"], [0.5, "0.5"]], x: "shape ξ", y: "posterior" }), px = S.at.map(f.X), ink = Object.keys(WORDS).filter((k) => k !== who);
    return [H, f.s + inBox("op", f, W, H, fill(area(px, S.at.map(() => f.Y(0)), S[who].map(f.Y)), "f1", 0.35) + ink.map((k) => line(path(px, S[k].map(f.Y)), "muted", 1.3)).join("") + line(path(px, S[who].map(f.Y)), "f1", 2.6)) + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["f1", "the chosen one", "band"], ["muted", "the other two"]]);
  const go = () => { p.redraw(); const o = DATA.opinions[who]; say(out, `${WORDS[who]}: ξ = ${num(o.shape[0], 2)} (${both(o.shape, 2)}). Once in ${DATA.period} years `, [mm(o.level[0])], ` (${both(o.level, 0)}).`); }; show();
}

const FIGURES = { broken, running, share, hill, opinions };
