
// ---- the hottest day in Seville: temperatures in °C, one GEV with a location, a scale and a shape
const FIRST = DATA.first, TOP = DATA.top, YEARS = TOP.map((_, i) => FIRST + i), COUNT = TOP.length, HOTTEST = Math.max(...TOP);
const [MU, SIGMA, XI] = ["location", "scale", "shape"].map((k) => unpack(DATA.draws[k], Float32Array)), DRAWS = MU.length;
const degrees = (v, d = 1) => `${num(v, d)} °C`;
const date = (s) => { const [y, m, d] = s.split("-"); return `${+d} ${MONTHS[m - 1]} ${y}`; };
const decades = (a, b, W) => { const out = [], step = W < 480 ? 20 : 10; for (let v = Math.ceil(a / step) * step; v <= b; v += step) out.push([v, String(v)]); return out; };
const quantile = (sorted, q) => { const at = q * (sorted.length - 1), i = Math.floor(at); return sorted[i] + (at - i) * ((sorted[i + 1] ?? sorted[i]) - sorted[i]); };
const ends = (values) => { const s = Float64Array.from(values).sort(); return [0.05, 0.5, 0.95].map((q) => quantile(s, q)); };
const upright = (f, H, x, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--${colour})" stroke-width="1.5" ${more}/>`;
const arrows = (svg, move) => { svg.setAttribute("tabindex", "0"); svg.addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); move(d); } }); };

// ---- the law
const reduced = (z, xi) => (Math.abs(xi) < 1e-6 ? Math.exp(-z) : 1 + xi * z <= 0 ? (xi < 0 ? 0 : Infinity) : (1 + xi * z) ** (-1 / xi));   // −log F
const density = (v, m, s, xi) => { const t = reduced((v - m) / s, xi); return t > 0 && t < 700 ? (t ** (1 + xi) * Math.exp(-t)) / s : 0; };
const above = (v, m, s, xi) => -Math.expm1(-reduced((v - m) / s, xi));   // 1 − F
const levelOf = (T, m, s, xi) => { const y = -Math.log1p(-1 / T); return Math.abs(xi) < 1e-6 ? m - s * Math.log(y) : m + (s / xi) * (y ** -xi - 1); };
const fits = (m, s, xi) => TOP.reduce((t, v) => t + Math.log(density(v, m, s, xi)), 0);

// ---- every day and the hottest of each year: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  let year = YEARS[TOP.indexOf(HOTTEST)], filled = true;
  const START = FIRST - 0.5, END = FIRST + COUNT + 0.5, DAY = 86400000, highs = unpack(DATA.highs, Int16Array); let f;
  const begins = (y) => Date.UTC(y, 0, 1), when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); };
  const at = Array.from(highs, (_, i) => when(begins(FIRST) + i * DAY)), june = (i) => at[i] > 1965.41 && at[i] < 1965.5;   // the month that AEMET leaves out
  const top = () => (filled ? TOP : DATA.alone), show = choose(box, [["filled", "With June 1965 from NOAA"], ["alone", "AEMET alone"]], "filled", (k) => { filled = k === "filled"; if (!filled) year = 1965; p.redraw(); go(); });
  const place = (i) => { const [y, m, d] = (top()[i] === TOP[i] ? DATA.days[i] : DATA.alone_day).split("-"); return [f.X(when(Date.UTC(y, m - 1, d))), f.Y(top()[i])]; };
  const marked = () => `<rect x="${f.X(year).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f1)" opacity="0.18"/>` + dot(...place(year - FIRST), "f1", 5.5);
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 330 : 400; f = frame(W, H, [START, END], [0, 49], { yticks: [0, 10, 20, 30, 40], xticks: decades(START, END, W), x: "year", y: "highest temperature of the day, °C" });
    let d = ""; highs.forEach((v, i) => { if (v !== -999 && (filled || !june(i))) d += `M${f.X(at[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; });
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + YEARS.map((_, i) => dot(...place(i))).join("") + `<g class="now">${marked()}</g>`];
  });
  const out = quiet(box);
  key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"]]);
  const go = () => { const now = p.svg.querySelector(".now"), i = year - FIRST, lost = top()[i] !== TOP[i]; if (now) now.innerHTML = marked(); say(out, [degrees(top()[i])], ` was the hottest day of ${year}`, lost ? `, if we take what AEMET's table has. It has no value for June, and in June it was ${degrees(TOP[i])}.` : `, on ${date(DATA.days[i])}. It's the only day of that year that the fit sees.`); };
  const move = (d) => { year = clamp(year + d, FIRST, FIRST + COUNT - 1); go(); };
  hover(p.svg, (x) => { year = clamp(Math.floor(f.back(x)), FIRST, FIRST + COUNT - 1); go(); }, () => {}); arrows(p.svg, move); show();
}

// ---- three dials
function law(box, alt) {
  const [m, s, xi] = DATA.best, LOW = 36, HIGH = 52, xs = range(LOW, HIGH, 0.05), bins = range(38, 47, 1), bars = bins.map((b) => TOP.filter((v) => v >= b && v < b + 1).length / COUNT), best = fits(m, s, xi);
  const tools = make("div", box, "tools"), a = slider(tools, "Location μ, where it sits", 38, 46, 0.05, 40.5, (v) => degrees(v)), b = slider(tools, "Scale σ, how wide", 0.6, 4, 0.02, 2.4, (v) => degrees(v)), c = slider(tools, "Shape ξ, what the tail does", -0.5, 0.5, 0.01, 0.1, (v) => num(v, 2));
  const g = make("div", tools, "group"); button(g, "Show the fit", () => { a.value = m; b.value = s; c.value = xi; go(); }); button(g, "Same, with ξ = 0.2", () => { a.value = m; b.value = s; c.value = 0.2; go(); });
  const p = plot(box, alt, (W) => {
    const H = 270, f = frame(W, H, [LOW, HIGH], [0, 0.34], { yticks: [], left: 6, xticks: range(36, 52, 4).map((v) => [v, String(v)]), x: "hottest day of the year, °C", y: "share of the years" }), v = [a.value, b.value, c.value], end = v[0] - v[1] / v[2];
    let t = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>`;
    bins.forEach((q, i) => { t += `<rect x="${(f.X(q) + 1).toFixed(1)}" y="${f.Y(bars[i]).toFixed(1)}" width="${(f.X(1) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(0) - f.Y(bars[i])).toFixed(1)}" fill="var(--muted)" opacity="0.35"/>`; });
    const ys = xs.map((x) => f.Y(Math.min(density(x, ...v), 0.34))); t += fill(area(xs.map(f.X), xs.map(() => f.Y(0)), ys), "f4") + line(path(xs.map(f.X), ys), "f4", 2.4);
    if (v[2] < 0 && end < HIGH) t += upright(f, H, f.X(end), "f1") + text(f.X(end) + (f.X(end) > W - 90 ? -6 : 6), f.T + 12, "the ceiling", f.X(end) > W - 90 ? "end" : "start", "ink");
    return [H, t];
  });
  const out = quiet(box); key(box, [["muted", "the 72 years", "band"], ["f4", "the law"]]);
  const go = () => {
    for (const d of [a, b, c]) d.put(); p.redraw(); const v = [a.value, b.value, c.value], score = fits(...v), off = best - score;
    const tail = v[2] < -0.005 ? `No day can pass ${degrees(v[0] - v[1] / v[2])}. ` : "There is no ceiling. ";
    if (!Number.isFinite(score)) say(out, tail, ["Impossible"], ": this law rules out a year that happened.");
    else say(out, tail, "The 100-year level is ", [degrees(levelOf(100, ...v))], off < 0.1 ? ", and this is the fit." : `. The fit explains the 72 years better, by ${num(off)} nats.`);
  };
  for (const d of [a, b, c]) d.input.oninput = go; go();
}

// ---- the posterior: the shape alone, and the shape against the scale
function belief(box, alt) {
  const [left, right] = halves(box, ["The shape of the tail", "Shape and level go together"]), LEVEL = MU.map((m, i) => levelOf(100, m, SIGMA[i], XI[i]));
  const W0 = -0.5, W1 = 0.2, xs = range(W0, W1, 0.005), h = 0.02, curve = xs.map((x) => XI.reduce((t, v) => t + Math.exp(-0.5 * ((x - v) / h) ** 2), 0) / DRAWS / h / 2.5066), prior = xs.map((x) => Math.exp(-0.5 * (x / DATA.prior) ** 2) / DATA.prior / 2.5066);
  const ticks = [[-0.4, "−0.4"], [-0.2, "−0.2"], [0, "0"], [0.2, "0.2"]];
  plot(left, alt, (W) => {
    const H = 250, f = frame(W, H, [W0, W1], [0, 1.12 * Math.max(...curve)], { yticks: [], left: 6, xticks: ticks, x: "shape ξ", y: "how plausible" }), px = xs.map(f.X), zero = xs.map(() => f.Y(0));
    return [H, f.s + line(path(px, prior.map(f.Y)), "muted", 1.5, 'stroke-dasharray="5 4"') + fill(area(px, zero, curve.map(f.Y)), "f4") + line(path(px, curve.map(f.Y)), "f4") + upright(f, H, f.X(0), "ink", "") + text(f.X(0) - 6, f.T + 12, "a ceiling", "end", "ink") + text(f.X(0) + 6, f.T + 12, "none", "start", "ink")];
  });
  plot(right, "Each dot is one draw: the closer the shape is to zero, the hotter the 100-year level", (W) => {
    const H = 250, f = frame(W, H, [W0, W1], [45, 51], { yticks: [46, 48, 50], xticks: ticks, x: "shape ξ", y: "100-year level, °C" }); let s = f.s;
    for (let i = 0; i < DRAWS; i += 2) if (LEVEL[i] < 51 && XI[i] > W0 && XI[i] < W1) s += `<circle cx="${f.X(XI[i]).toFixed(1)}" cy="${f.Y(LEVEL[i]).toFixed(1)}" r="1.6" fill="var(--f4)" opacity="0.35"/>`;
    return [H, s];
  });
  key(box, [["muted", "before the data (dashed)"], ["f4", "after 72 years"]]);
  const out = make("div", box, "say"), [mid, lo, hi] = DATA.shape; say(out, "The shape is ", [num(mid, 2)], ` (${num(lo, 2)} to ${num(hi, 2)}). `, [`${num(100 * DATA.limited)} %`], " of the draws have a ceiling.");
}

// ---- return levels
function levels(box, alt) {
  const tools = make("div", box, "tools"), wait = slider(tools, "Once in", Math.log10(2), 3, 0.005, 2, (v) => `${count(10 ** v)} years`), stay = slider(tools, "You look at the next", 1, 100, 1, 30, (v) => `${v} years`);
  const xs = range(Math.log10(1.5), 3, 0.03), bands = xs.map((x) => ends(MU.map((m, i) => levelOf(10 ** x, m, SIGMA[i], XI[i])))), sorted = [...TOP].sort((p, q) => q - p); let f;
  const p = plot(box, alt, (W) => {
    const H = 320; f = frame(W, H, [xs[0], 3.09], [39, 51], { yticks: [40, 42, 44, 46, 48, 50], xticks: [2, 5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => W > 480 || ![5, 20, 50, 200, 500].includes(v)).map((v) => [Math.log10(v), count(v)]), x: "return period, years", y: "hottest day of the year, °C" });
    const px = xs.map(f.X), past = f.X(Math.log10(COUNT));
    let s = `<rect x="${past.toFixed(1)}" y="${f.T}" width="${(W - f.R - past).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + text(past + 6, H - f.B - 8, "longer than the record", "start");
    s += `<clipPath id="lv"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#lv)">` + fill(area(px, bands.map((b) => f.Y(b[0])), bands.map((b) => f.Y(b[2]))), "f4") + line(path(px, bands.map((b) => f.Y(b[1]))), "f4", 2.4) + "</g>";
    sorted.forEach((v, i) => { const T = (COUNT + 1) / (i + 1); if (T > 1.5) s += dot(f.X(Math.log10(T)), f.Y(v)); });
    const [lo, mid, hi] = now(); s += `<line x1="${f.X(wait.value)}" x2="${f.X(wait.value)}" y1="${f.Y(lo)}" y2="${f.Y(Math.min(hi, 51))}" stroke="var(--f1)" stroke-width="4"/>` + dot(f.X(wait.value), f.Y(mid), "f1", 5.5);
    return [H, s];
  });
  const now = () => ends(MU.map((m, i) => levelOf(10 ** wait.value, m, SIGMA[i], XI[i]))), out = quiet(box);
  key(box, [["ink", "the 72 years", "dot"], ["f4", "median of the draws"], ["f4", "90 % of the draws", "band"]]);
  const go = () => { wait.put(); stay.put(); p.redraw(); const [lo, mid, hi] = now(), T = 10 ** wait.value; say(out, [degrees(mid)], ` (${num(lo)} to ${num(hi)}) comes once in ${count(T)} years on average. If the climate stood still, the chance to see at least one such year in the next ${stay.value} would be `, [`${num(100 * (1 - (1 - 1 / T) ** stay.value), 0)} %`], "."); };
  wait.input.oninput = stay.input.oninput = go; hover(p.svg, (x) => { wait.value = clamp(f.back(x), Math.log10(2), 3); go(); }, () => {}); go();
}

// ---- the check
function check(box, alt) {
  const { fitted, low, high } = DATA.check, seen = TOP.map((v, i) => [v, YEARS[i]]).sort((p, q) => p[0] - q[0]); let near = COUNT - 1, f;
  const p = plot(box, alt, (W) => {
    const H = Math.min(W, 380); f = frame(W, H, [37.5, 47.5], [37, 48.5], { yticks: range(38, 48, 2), xticks: range(38, 46, 2).map((v) => [v, String(v)]), x: "what the law expects at this rank, °C", y: "what came, °C" }); const px = fitted.map(f.X);
    let s = f.s + fill(area(px, low.map(f.Y), high.map(f.Y)), "f4") + line(path([f.X(fitted[0]), f.X(fitted.at(-1))], [f.Y(fitted[0]), f.Y(fitted.at(-1))]), "f4", 1.6);
    seen.forEach(([v], i) => { s += dot(px[i], f.Y(v), i === near ? "f1" : "ink", i === near ? 5.5 : 3.2); }); return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "a year", "dot"], ["f4", "what chance does, 90 %", "band"]]);
  const go = () => { p.redraw(); const [v, y] = seen[near]; say(out, `${y}, number ${COUNT - near} of ${COUNT} from the top: `, [degrees(v)], `. The law expects ${degrees(fitted[near])} there, and chance makes it anything from ${num(low[near])} to ${num(high[near])}.`); };
  hover(p.svg, (x) => { const v = f.back(x); near = fitted.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(fitted[b] - v) ? i : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { near = clamp(near + d, 0, COUNT - 1); go(); }); go();
}

// ---- the same question, asked every year
function growing(box, alt) {
  const G = DATA.growing, LAST = FIRST + COUNT - 1, tools = make("div", box, "tools"), when = slider(tools, "You stand in", G[0][0], LAST, 1, 1986, (v) => String(v)); let f;
  const p = plot(box, alt, (W) => {
    const H = 320, END = DATA.later.at(-1)[0] + 1; f = frame(W, H, [FIRST - 1, END], [38, 54], { yticks: [40, 44, 48, 52], xticks: decades(FIRST, END, W), x: "year", y: "°C" }); const G1 = G.filter((g) => g[0] <= when.value), px = G1.map((g) => f.X(g[0]));
    let s = f.s; if (G1.length > 1) s += fill(area(px, G1.map((g) => f.Y(g[2])), G1.map((g) => f.Y(g[3]))), "f4") + line(path(px, G1.map((g) => f.Y(g[1]))), "f4", 2.2);
    const g = G1.at(-1), x = f.X(g[0]); s += line(path([x, f.X(END)], [f.Y(g[1]), f.Y(g[1])]), "f4", 1.4, 'stroke-dasharray="5 4"') + `<line x1="${x}" x2="${x}" y1="${f.Y(g[2])}" y2="${f.Y(g[3])}" stroke="var(--f4)" stroke-width="4"/>` + dot(x, f.Y(g[1]), "f4", 5);
    TOP.forEach((v, i) => { const after = YEARS[i] > when.value; s += dot(f.X(YEARS[i]), f.Y(v), after ? (v > g[1] ? "f1" : "muted") : "ink", after && v > g[1] ? 5 : 3); });
    for (const [y, v] of DATA.later) s += `<circle cx="${f.X(y).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="3.4" fill="var(--paper)" stroke="var(--${v > g[1] ? "f1" : "muted"})" stroke-width="1.6"/>`;
    return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "years you have seen", "dot"], ["muted", "years to come", "dot"], ["f1", "hotter than your 100-year level", "dot"], ["f4", "100-year level, with 90 %", "band"]]);
  const go = () => { when.put(); p.redraw(); const g = G.find((q) => q[0] === when.value), later = [...YEARS.map((y, i) => [y, TOP[i]]), ...DATA.later].filter(([y]) => y > when.value), n = later.filter(([, v]) => v > g[1]).length; say(out, `At the end of ${when.value} the 100-year level is `, [degrees(g[1])], ` (${num(g[2])} to ${num(g[3])}). In the ${later.length} years after it, `, [n ? `${n} ${n === 1 ? "was" : "were"} hotter` : "none was hotter"], ", and once in a hundred years was the promise."); };
  when.input.oninput = go; hover(p.svg, (x) => { when.value = clamp(Math.round(f.back(x)), G[0][0], LAST); go(); }, () => {}); go();
}

const FIGURES = { record, law, belief, levels, check, growing };

