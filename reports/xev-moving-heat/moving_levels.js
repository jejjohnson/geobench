// ---- tutorial 8.5: what a return level means when the law moves, in the cell of Madrid and in all the cells of Iberia
const FIRST = DATA.first, LAST = DATA.last, [OPEN, SHUT] = DATA.window, YEARS = range(FIRST, SHUT, 1), T100 = DATA.period, RISK = Math.round(100 * DATA.chance);
const stripe = (f, xs, rows, k) => fill(area(xs.map(f.X), rows.map((q) => f.Y(q[1])), rows.map((q) => f.Y(q[2]))), k, 0.2) + line(path(xs.map(f.X), rows.map((q) => f.Y(q[0]))), k, 2.4);
const shaded = (f, W, H, from, words) => `<rect x="${f.X(from).toFixed(1)}" y="${f.T}" width="${(W - f.R - f.X(from)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + text(f.X(from) + 6, H - f.B - 8, words, "start");
const yearsOn = (W, last) => range(1960, 2080, W > 480 ? 20 : 40).filter((v) => v < last).map((v) => [v, String(v)]), share = (p) => (p < 0.1 ? `${num(100 * p, 1)} %` : `${num(100 * p, 0)} %`);

// ---- the level of each year, and one level for a whole life
function meanings(box, alt) {
  let who = "moves"; const show = choose(box, [["moves", "The location moves"], ["still", "It stands still"]], who, (k) => { who = k; go(); }), tools = make("div", box, "tools"), rows = () => DATA.lives[who], l = slider(tools, "Built to stand for", 0, rows().length - 1, 1, 9, (i) => `${rows()[i][0]} years`);
  const p = plot(box, alt, (W) => {
    const H = 320, [life, once, rarely] = rows()[l.value], end = OPEN + life - 1, f = frame(W, H, [FIRST - 1, OPEN + 76], [34, 49], { yticks: [36, 40, 44, 48], xticks: yearsOn(W, 2090), x: "year", y: "hottest day of the year, °C" }), on = YEARS.concat(range(SHUT + 1, OPEN + 74, 1));
    const flat = (z, k) => line(`M${f.X(OPEN)} ${f.Y(z)}H${f.X(end)}`, k, 4);
    return [H, shaded(f, W, H, OPEN - 0.5, "not built yet") + f.s + inBox("me", f, W, H, stripe(f, YEARS, DATA.yearly[who], "f4") + DATA.maxima.map((v, i) => dot(f.X(FIRST + i), f.Y(v), "ink", 2.6)).join("") + `<rect x="${f.X(OPEN)}" y="${f.T}" width="${f.X(end) - f.X(OPEN)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.08"/>` + flat(once, "f3") + flat(rarely, "f1"))];
  });
  const out = quiet(box); key(box, [["f4", `${T100}-year level of each year, and 90 %`, "band"], ["f3", "passed once in that life, on average"], ["f1", `passed with a chance of ${RISK} %`]]);
  const go = () => { l.put(); p.redraw(); const [life, once, rarely] = rows()[l.value]; say(out, `From ${OPEN} to ${OPEN + life - 1}, one year on average passes ${degrees(once)}. The level that holds with a chance of ${100 - RISK} % is `, [degrees(rarely)], "."); }; l.input.oninput = go; show();
}

// ---- how likely a year passes the level that was a 100-year level once
function fate(box, alt) {
  let year = LAST, f; const p = plot(box, alt, (W) => {
    const H = 290; f = frame(W, H, [FIRST - 1, SHUT + 1], [0, 1.03], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: yearsOn(W, SHUT), x: "the climate of this year", y: "chance that a year passes it" }); const q = DATA.average[year - FIRST];
    return [H, shaded(f, W, H, LAST + 0.5, "the line goes on") + f.s + inBox("fa", f, W, H, fill(area(YEARS.map(f.X), DATA.old.map((q) => f.Y(q[1])), DATA.old.map((q) => f.Y(q[2]))), "f1", 0.2) + line(path(YEARS.map(f.X), DATA.average.map(f.Y)), "f1", 2.6)) + dot(f.X(year), f.Y(q), "f1", 6)];
  });
  const out = quiet(box); key(box, [["f1", "average over the draws, and 90 % of them", "band"]]);
  const go = () => { p.redraw(); const i = year - FIRST, q = DATA.average[i]; say(out, `In the climate of ${year} a year passes it with a chance of `, [share(q)], ` (${share(DATA.old[i][1])} to ${share(DATA.old[i][2])}).`); }, move = (t) => { year = clamp(t, FIRST, SHUT); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- another slope after the last year
function slopes(box, alt) {
  const S = DATA.slopes, tools = make("div", box, "tools"), l = slider(tools, "Slope after the record", 0, S.length - 1, 1, (S.length - 1) / 2, (i) => `${num(100 * S[i][0], 0)} % of the one before`);
  const p = plot(box, alt, (W) => { const H = 280, f = frame(W, H, [-0.05, 2.05], [0, 1.03], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: [0, 0.5, 1, 1.5, 2].map((v) => [v, `${100 * v} %`]), x: "slope after the record, against the one before", y: `chance to pass it by ${SHUT}` }), q = S[l.value]; return [H, f.s + line(`M${f.L} ${f.Y(DATA.chance)}H${W - f.R}`, "ink", 1.2) + line(path(S.map((r) => f.X(r[0])), S.map((r) => f.Y(r[1]))), "f1", 2.8) + dot(f.X(q[0]), f.Y(q[1]), "f1", 6)]; });
  const out = quiet(box); key(box, [["ink", `the ${RISK} % that it was built for`], ["f1", "chance that it is passed"]]);
  const go = () => { l.put(); p.redraw(); const q = S[l.value]; say(out, `The chance to pass it is `, [share(q[1])], `. If you had known this slope, you'd have built for ${degrees(q[2])}.`); }; l.input.oninput = go; go();
}

// ---- levels from the past, and the 25 years after them
function test(box, alt) {
  let i = DATA.test.length - 1; const most = 10, show = choose(box, DATA.test.map((r, k) => [String(k), `Built after ${r.split}`]), String(i), (k) => { i = +k; go(); }), binned = (v) => v.reduce((b, n, k) => { b[Math.min(k, most)] += n; return b; }, Array(most + 1).fill(0)), total = (v) => v.reduce((a, b) => a + b, 0), mean = (v) => v.reduce((a, n, k) => a + n * k, 0) / total(v);
  const p = plot(box, alt, (W) => {
    const H = 280, r = DATA.test[i], a = binned(r.still.passed), b = binned(r.place.passed), n = total(a), f = frame(W, H, [-0.6, most + 0.6], [0, 0.75], { yticks: [0, 0.2, 0.4, 0.6], digits: 1, xticks: range(0, most, 2).map((v) => [v, v === most ? `${most}+` : String(v)]), x: `years of the next ${DATA.next} that passed the level`, y: "share of the cells" }), w = f.X(0.4) - f.X(0);
    const bar = (k, v, c, side) => `<rect x="${(f.X(k) + (side ? 0.5 : -w - 0.5)).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${c})"/>`;
    return [H, f.s + a.map((v, k) => bar(k, v / n, "f3", 0) + bar(k, b[k] / n, "f1", 1)).join("")];
  });
  const out = quiet(box); key(box, [["f3", "the law stands still", "band"], ["f1", "its location moves", "band"]]);
  const go = () => { p.redraw(); const r = DATA.test[i]; say(out, `It should be passed once on average. It was passed ${num(mean(r.still.passed))} times with a law that stands still, and `, [`${num(mean(r.place.passed))} times`], " with one that moves."); }; show();
}

// ---- the map
function map(box, alt) {
  const M = DATA.map, level = unpack(M.level, Int16Array), still = unpack(M.still, Int16Array), z = (c) => level[c] / 100, up = (c) => (level[c] - still[c]) / 100; let what = "level", pick = -1;
  const show = choose(box, [["level", "The level"], ["more", "Against a law that stands still"]], what, (k) => { what = k; go(); });
  const ends = () => (what === "level" ? [0, 1, "38 °C or less", "52 °C or more", `passed by ${SHUT} with a chance of ${RISK} %`] : [-1, 1, "−6 °C", "+6 °C", "difference, °C"]);
  const p = chart(box, alt, M, ends, (c) => (what === "level" ? clamp((z(c) - 38) / 14, 0.02, 1) : up(c) / 6), (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...DATA.place);
  const go = () => { p.redraw(); say(out, `In ${p.named(pick)}: `, [degrees(z(pick))], `, and with a law that stands still ${degrees(still[pick] / 100)}.`); }; p.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { meanings, fate, slopes, test, map };
