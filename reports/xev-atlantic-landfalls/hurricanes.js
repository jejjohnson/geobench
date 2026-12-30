// ---- hurricanes that reached the United States: the major ones are always f1, all of them f4
const F = DATA.fit, KINDS = { all: { words: "All hurricanes", colour: "f4" }, major: { words: "Major ones", colour: "f1" } };
const SEASONS = range(DATA.seasons[0], DATA.seasons[1], 1), bySeason = SEASONS.map((s) => DATA.storms.filter((h) => h.season === s));
const WAIT = F.major.longest, yearOf = (s) => +s.slice(0, 4) + (Date.parse(s) - Date.UTC(+s.slice(0, 4), 0, 1)) / 31557600000;
const poisson = (k, m) => { let p = Math.exp(-m); for (let i = 1; i <= k; i++) p *= m / i; return p; };
const span = (f, y, a, b, words, colour = "ink") => `<path d="M${f.X(a).toFixed(1)} ${y - 5}v10M${f.X(b).toFixed(1)} ${y - 5}v10M${f.X(a).toFixed(1)} ${y}H${f.X(b).toFixed(1)}" stroke="var(--${colour})" stroke-width="1.6" fill="none"/>` + text((f.X(a) + f.X(b)) / 2, y - 8, words, "middle", "ink");

// ---- every season, a block for each hurricane
function record(box, alt) {
  let i = SEASONS.indexOf(DATA.shown), f; const W0 = yearOf(WAIT.first), W1 = yearOf(WAIT.last);
  const p = plot(box, alt, (W) => {
    const H = 250; f = frame(W, H, [SEASONS[0] - 1, SEASONS.at(-1) + 1], [0, 8.4], { yticks: [2, 4, 6], left: 20, xticks: decades(SEASONS[0], SEASONS.at(-1), W), x: "season", y: "hurricanes that reached the United States" }); let s = f.s; const w = 0.72 * (f.X(1) - f.X(0));
    bySeason.forEach((list, n) => { [...list].sort((a, b) => b.wind - a.wind).forEach((h, k) => { s += `<rect x="${(f.X(SEASONS[n]) - w / 2).toFixed(1)}" y="${(f.Y(k + 1) + 1).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(k) - f.Y(k + 1) - 1.5).toFixed(1)}" fill="var(--${h.wind >= DATA.major ? "f1" : "f4"})"/>`; }); });
    return [H, s + upright(f, H, f.X(SEASONS[i])) + span(f, f.Y(7.1), W0, W1, `${num(WAIT.years)} years`)];
  });
  const out = quiet(box); key(box, [["f4", "a hurricane"], ["f1", "a major one"]]);
  const go = () => { p.redraw(); const list = bySeason[i], names = list.map((h) => (h.name || "no name yet") + (h.wind >= DATA.major ? " (major)" : "")); say(out, `${SEASONS[i]}: `, [list.length === 0 ? "none" : String(list.length)], list.length ? `. ${names.join(", ")}.` : "."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - SEASONS[0], 0, SEASONS.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, SEASONS.length - 1); go(); }); go();
}

// ---- how many seasons have none, one, two ..., and what a rate expects
function counts(box, alt) {
  let kind = "all"; const show = choose(box, Object.entries(KINDS).map(([k, v]) => [k, v.words]), kind, (k) => { kind = k; rate.value = F[k].events / F[k].years; go(); }), rate = slider(make("div", box, "tools"), "Rate, hurricanes a season", 0.2, 3, 0.01, 1.63, (v) => num(v, 2));
  const p = plot(box, alt, (W) => {
    const H = 270, D = F[kind], n = D.seasons_with, top = 5 * Math.ceil((1.25 * Math.max(...n)) / 5), f = frame(W, H, [-0.6, n.length - 0.4], [0, top], { yticks: range(0, top, 20), xticks: n.map((_, k) => [k, String(k)]), x: "hurricanes in a season", y: `seasons, of ${D.years}` }), w = f.X(0.76) - f.X(0); let s = f.s;
    n.forEach((v, k) => { s += `<rect x="${(f.X(k) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="3" fill="var(--${KINDS[kind].colour})" opacity="0.6"/>`; });
    const e = n.map((_, k) => D.years * poisson(k, rate.value)); return [H, s + inBox("ct", f, W, H, line(path(n.map((_, k) => f.X(k)), e.map(f.Y)), "ink", 1.4, 'stroke-dasharray="3 3"') + e.map((v, k) => dot(f.X(k), f.Y(v), "ink", 4)).join(""))];
  });
  const out = quiet(box); key(box, [["f4", "seasons, all hurricanes", "band"], ["f1", "seasons, major ones", "band"], ["ink", "what the rate expects", "dot"]]);
  const go = () => { rate.put(); p.redraw(); const D = F[kind], best = D.events / D.years, off = D.events * Math.log(rate.value / best) - D.years * (rate.value - best); say(out, off > -0.02 ? "This is the best rate: " : "The log-likelihood is ", [off > -0.02 ? `${D.events} in ${D.years} seasons` : `${num(-off)} below its best`], `. It expects ${num(D.years * Math.exp(-rate.value), 0)} seasons without any, and there were ${D.seasons_with[0]}.`); };
  rate.input.oninput = go; show();
}

// ---- the share of gaps that are longer than so many years, with two clocks
function gaps(box, alt) {
  const CLOCKS = { calendar: "Calendar", season: "Season clock" }; let clock = "calendar", at = 1 / 12, f; const best = F.all.events / F.all.years, show = choose(box, Object.entries(CLOCKS), clock, (k) => { clock = k; go(); });
  const longer = (x) => { const g = F.all.gaps[clock].values; return g.filter((v) => v > x).length / g.length; }, END = 3.2, FLOOR = -2.4;
  const p = plot(box, alt, (W) => {
    const H = 300, g = [...F.all.gaps[clock].values].sort((a, b) => a - b), n = g.length; f = frame(W, H, [0, END], [FLOOR, 0], { yticks: [], xticks: [0, 1, 2, 3].map((v) => [v, String(v)]), x: clock === "calendar" ? "years since the last one" : "seasons since the last one", y: "share of the gaps that are longer" });
    let s = f.s; for (const [v, w] of [[1, "100 %"], [0.3, "30 %"], [0.1, "10 %"], [0.03, "3 %"], [0.01, "1 %"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(Math.log10(v)).toFixed(1)}" y2="${f.Y(Math.log10(v)).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(Math.log10(v)) + 4, w, "end");
    let d = `M${f.X(0)} ${f.Y(0)}`; g.slice(0, -1).forEach((v, k) => { d += `H${f.X(v).toFixed(1)}V${f.Y(Math.log10((n - 1 - k) / n)).toFixed(1)}`; });
    const xs = range(0, END, 0.1); return [H, s + inBox("gp", f, W, H, line(path(xs.map(f.X), xs.map((v) => f.Y((-best * v) / Math.LN10))), "ink", 1.6, 'stroke-dasharray="5 3"') + line(d, "f4", 2.2)) + upright(f, H, f.X(at), "muted")];
  });
  const out = quiet(box); key(box, [["f4", "the gaps"], ["ink", "the exponential law"]]);
  const go = () => { p.redraw(); const unit = clock === "calendar" ? (at < 0.96 ? `${num(at * 12, 0)} ${Math.round(at * 12) === 1 ? "month" : "months"}` : `${num(at)} years`) : `${num(at, 2)} of a season`; say(out, `Shorter than ${unit}: `, [`${num(100 * (1 - longer(at)), 0)} % of the gaps`], `, and the exponential law says ${num(100 * (1 - Math.exp(-best * at)), 0)} %.`); };
  hover(p.svg, (x) => { at = clamp(f.back(x), 0.02, END - 0.1); go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + d / 12, 1 / 12, END - 0.1); go(); }); show();
}

// ---- more records of the same length, with the same rate
function again(box, alt) {
  const YEARS = F.major.years, best = F.major.events / YEARS, dates = DATA.storms.filter((h) => h.wind >= DATA.major).map((h) => yearOf(h.time) - h.season), KEPT = 14; let rows = [], made = 0, long = 0;
  const random = dice(DATA.seed);
  const longest = (t) => { let k = 1; for (let i = 1; i < t.length; i++) if (t[i] - t[i - 1] > t[k] - t[k - 1]) k = i; return [t[k - 1], t[k]]; };
  const draw = () => { const t = []; for (let y = 0; y < YEARS; y++) { let p = random(), n = 0, q = poisson(0, best); while (p > q && n < 20) { p -= q; n++; q = poisson(n, best); } for (let k = 0; k < n; k++) t.push(y + dates[Math.floor(random() * dates.length)]); } t.sort((a, b) => a - b); const [a, b] = longest(t); made++; if (b - a >= WAIT.years) long++; rows = [{ t, a, b }, ...rows].slice(0, KEPT); };
  const REAL = (() => { const t = DATA.storms.filter((h) => h.wind >= DATA.major).map((h) => yearOf(h.time) - SEASONS[0]); const [a, b] = longest(t); return { t, a, b, real: true }; })();
  const tools = spaced(box); button(tools, "Draw one record", () => { draw(); go(); }); button(tools, "Draw 100", () => { for (let i = 0; i < 100; i++) draw(); go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [0, YEARS], [0, KEPT + 1.6], { yticks: [], left: 6, xticks: range(0, 120, W < 480 ? 40 : 20).map((v) => [v, String(v)]), x: "years since the start of the record", y: "each line is a record, the real one on top" }); let s = f.s;
    [REAL, ...rows].forEach((r, i) => { const y = f.Y(KEPT + 1 - i - (i ? 0.5 : 0)), hit = r.b - r.a >= WAIT.years, c = r.real ? "f1" : "muted"; s += `<line x1="${f.X(r.a).toFixed(1)}" x2="${f.X(r.b).toFixed(1)}" y1="${y}" y2="${y}" stroke="var(--${hit ? "f1" : "rule"})" stroke-width="9" opacity="${hit ? 0.35 : 1}"/>` + r.t.map((v) => `<line x1="${f.X(v).toFixed(1)}" x2="${f.X(v).toFixed(1)}" y1="${(y - 6).toFixed(1)}" y2="${(y + 6).toFixed(1)}" stroke="var(--${c})" stroke-width="1.5"/>`).join(""); });
    return [H, s];
  });
  const out = quiet(box); key(box, [["f1", "the real landfalls of major hurricanes"], ["muted", "landfalls from a constant rate"], ["f1", `a wait of ${num(WAIT.years)} years or more`, "band"]]);
  const go = () => { p.redraw(); const b = rows[0]; say(out, `The longest wait of the last record is ${num(b.b - b.a)} years. A wait of ${num(WAIT.years)} years or more: `, [`${count(long)} of ${count(made)} records`], "."); };
  for (let i = 0; i < KEPT; i++) draw(); go();
}

const FIGURES = { record, counts, gaps, again };
