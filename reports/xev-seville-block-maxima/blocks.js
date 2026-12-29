// ---- what is kept of each year in Seville: temperatures in °C; days in a row are always f1, one day a spell f4
const FIRST = DATA.first, LAST = DATA.last, COUNT = LAST - FIRST + 1, HIGHS = unpack(DATA.highs, Int16Array), DAY = 86400000, NONE = -999, TOP = DATA.kept.days.values.map((v) => v[0]);
const degrees = (v, d = 1) => `${num(v, d)} °C`;
const begins = (y) => Date.UTC(y, 0, 1), dateOf = (i) => new Date(begins(FIRST) + i * DAY), when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); };
const named = (i) => { const d = dateOf(i); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`; };
const KINDS = { days: { colour: "f1", words: "hottest days", one: "hottest day" }, spells: { colour: "f4", words: "hottest spells", one: "hottest spell" } };
const PARTS = { winter: "f4", spring: "f3", summer: "f1", autumn: "f2" }, IN = { winter: "December to February", spring: "March to May", summer: "June to August", autumn: "September to November" };
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const periodTicks = (W) => [2, 5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => W > 480 || [2, 10, 100, 1000].includes(v)).map((v) => [Math.log10(v), count(v)]);
const LOGS = DATA.periods.map(Math.log10), nearest = (list, v) => list.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(list[b] - v) ? i : b), 0);
const banded = (f, xs, rows, colour, high, more = "") => { const px = xs.map(f.X), Y = (v) => f.Y(Math.min(v, high)); return fill(area(px, rows.map((b) => Y(b[1])), rows.map((b) => Y(b[2]))), colour) + line(path(px, rows.map((b) => f.Y(b[0]))), colour, 2.4, more); };
const both = (b) => `${num(b[1])} to ${num(b[2])}`;

// ---- the record: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`), with other things to keep
function record(box, alt) {
  let keep = "year", year = 1995, f; const START = FIRST - 0.5, END = LAST + 1.5, at = Array.from(HIGHS, (_, i) => when(begins(FIRST) + i * DAY)), r = DATA.shown;
  const kept = () => {   // [index of the day, value, colour, words]
    if (keep === "season") return Object.entries(DATA.seasons).flatMap(([k, s]) => s.at.map((i, n) => [i, s.maxima[n], PARTS[k], k]));
    const kind = keep === "spells" ? "spells" : "days", many = keep === "year" ? 1 : r; return DATA.kept[kind].at.flatMap((row, n) => row.slice(0, many).map((i, k) => [i, DATA.kept[kind].values[n][k], "ink", ""]));
  };
  const show = choose(box, [["year", "One a year"], ["season", "One a season"], ["days", `${r} hottest days`], ["spells", `${r} hottest spells`]], keep, (k) => { keep = k; now = kept(); p.redraw(); go(); }); let now = kept();
  const marked = () => `<rect x="${f.X(year).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f1)" opacity="0.18"/>`;
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 330 : 400; f = frame(W, H, [START, END], [0, 49], { yticks: [0, 10, 20, 30, 40], xticks: decades(START, END, W), x: "year", y: "highest temperature of the day, °C" });
    let d = ""; HIGHS.forEach((v, i) => { if (v !== NONE) d += `M${f.X(at[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; });
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/><g class="now">${marked()}</g>` + now.map(([i, v, c]) => dot(f.X(at[i]), f.Y(v), c, keep === "year" ? 3.2 : 2.6)).join("")];
  });
  const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "kept", "dot"], ...Object.entries(PARTS).map(([k, c]) => [c, k, "dot"])]);
  const go = () => {
    const g = p.svg.querySelector(".now"); if (g) g.innerHTML = marked(); const mine = now.filter(([i]) => dateOf(i).getUTCFullYear() === year).sort((a, b) => b[1] - a[1]);
    say(out, [`${count(now.length)} numbers`], ` kept of ${count(DATA.days)} days. From ${year}: `, mine.map(([i, v, , w]) => `${degrees(v)} on ${named(i)}${w ? ` (${w})` : ""}`).join(", ") + ".");
  };
  const move = (y) => { year = clamp(y, FIRST, LAST); go(); }; hover(p.svg, (x) => move(Math.floor(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

// ---- one hot season, day by day
function season(box, alt) {
  let kind = "days", f; const show = choose(box, [["days", "Hottest days"], ["spells", "Hottest spells"]], kind, (k) => { kind = k; go(); }), tools = make("div", box, "tools"), year = slider(tools, "Year", FIRST, LAST, 1, 1995, (v) => String(v)), many = slider(tools, "How many we keep", 1, 5, 1, DATA.shown, (v) => String(v));
  const p = plot(box, alt, (W) => {
    const y = year.value, zero = (begins(y) - begins(FIRST)) / DAY, from = (Date.UTC(y, 3, 1) - begins(FIRST)) / DAY, to = (Date.UTC(y, 10, 1) - begins(FIRST)) / DAY, { colour } = KINDS[kind], H = 300;
    f = frame(W, H, [from, to], [8, 50], { yticks: [10, 20, 30, 40], xticks: [3, 4, 5, 6, 7, 8, 9].map((m) => [(Date.UTC(y, m, 15) - begins(FIRST)) / DAY, MONTHS[m].slice(0, 3)]), x: String(y), y: "highest temperature of the day, °C" });
    let d = "", pen = false, s = f.s; for (let i = from; i < to; i++) { const v = HIGHS[i]; if (v === NONE) { pen = false; continue; } d += `${pen ? "L" : "M"}${f.X(i).toFixed(1)},${f.Y(v / 10).toFixed(1)}`; pen = true; }
    s += line(d, "muted", 1.4); DATA.kept[kind].at[y - FIRST].slice(0, many.value).forEach((i, k) => { const v = DATA.kept[kind].values[y - FIRST][k]; if (kind === "spells") s += `<rect x="${f.X(i - DATA.apart + 1).toFixed(1)}" y="${f.T}" width="${(f.X(2 * DATA.apart - 2) - f.X(0)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f4)" opacity="0.13"/>`; s += dot(f.X(i), f.Y(v), colour, 4.6); });
    return [H, s];
  });
  const out = quiet(box); key(box, [["muted", "each day"], ["f1", "one of the hottest days", "dot"], ["f4", "peak of a hot spell", "dot"], ["f4", "too close to that peak", "band"]]);
  const go = () => {
    year.put(); many.put(); p.redraw(); const at = DATA.kept[kind].at[year.value - FIRST].slice(0, many.value), v = DATA.kept[kind].values[year.value - FIRST], sorted = [...at].sort((a, b) => a - b), n = 1 + sorted.slice(1).filter((d, i) => d - sorted[i] >= DATA.apart).length;
    say(out, at.map((i, k) => `${degrees(v[k])} on ${named(i)}`).join(", ") + ". ", ...(at.length === 1 ? ["The two ways to keep differ from the second value on."] : kind === "days" ? ["These days belong to ", [`${n} hot ${n === 1 ? "spell" : "spells"}`], "."] : ["Each one is the peak of ", ["its own spell"], "."]));
  };
  year.input.oninput = many.input.oninput = go; show();
}

// ---- blocks of four lengths, and what each says about a year
function lengths(box, alt) {
  const NAMES = { week: "Weeks", month: "Months", season: "Seasons", year: "Years" }, LOW = 10, HIGH = 53; let name = "week";
  const show = choose(box, Object.entries(NAMES), name, (k) => { name = k; go(); });
  const p = plot(box, alt, (W) => {
    const b = DATA.blocks[name], share = b.bars.map((v) => v / b.count), xs = range(LOW, HIGH, 0.1), ys = xs.map((x) => density(x, ...b.best)), peak = 1.15 * Math.max(...share, ...ys), H = 290;
    const f = frame(W, H, [LOW, HIGH], [0, peak], { yticks: [], left: 6, xticks: [10, 20, 30, 40, 50].map((v) => [v, String(v)]), x: "largest value of the block, °C", y: "share of the blocks" }); let s = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>`;
    share.forEach((v, i) => { s += `<rect x="${(f.X(b.low + i) + 0.8).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${(f.X(1) - f.X(0) - 1.6).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--muted)" opacity="0.4"/>`; });
    return [H, s + line(path(xs.map(f.X), ys.map(f.Y)), "f4", 2.4) + upright(f, H, f.X(b.level), "f1") + text(f.X(b.level) - 6, f.T + 12, `${DATA.period}-year level`, "end", "ink")];
  });
  const out = quiet(box); key(box, [["muted", "the blocks", "band"], ["f4", "the GEV that fits them best"], ["f1", `${DATA.period}-year level it gives`]]);
  const go = () => { p.redraw(); const b = DATA.blocks[name]; say(out, [`${count(b.count)} ${NAMES[name].toLowerCase()}`], ". The law through them says that every second year passes ", [degrees(b.typical)], `, and one in ${DATA.period} years `, [degrees(b.level)], `. In the record, every second year passes ${degrees(DATA.seen, 2)}.`); };
  show();
}

// ---- a law for each season
function seasons(box, alt) {
  let i = nearest(DATA.periods, DATA.period), f; const HIGH = 51, ends = Object.entries(PARTS);
  const p = plot(box, alt, (W) => {
    const H = 350; f = frame(W, H, [LOGS[0], 3.09], [19, HIGH], { yticks: [20, 25, 30, 35, 40, 45, 50], xticks: periodTicks(W), x: "return period, years", y: "hottest day of the season, °C" }); let s = "";
    for (const [k, c] of ends) { const { maxima, curve } = DATA.seasons[k], n = maxima.length; s += banded(f, LOGS, curve, c, HIGH); [...maxima].sort((a, b) => b - a).forEach((v, j) => { const T = (n + 1) / (j + 1); if (T > 1.5) s += dot(f.X(Math.log10(T)), f.Y(v), c, 2.3); }); }
    return [H, f.s + inBox("sn", f, W, H, s) + upright(f, H, f.X(LOGS[i]))];
  });
  const out = quiet(box); key(box, ends.map(([k, c]) => [c, `${k}, ${IN[k]}`]));
  const go = () => { p.redraw(); say(out, `Once in ${count(DATA.periods[i])} years: `, ...ends.flatMap(([k], j) => [`${j ? ", " : ""}${k} `, [degrees(DATA.seasons[k].curve[i][0])]]), "."); };
  hover(p.svg, (x) => { i = nearest(LOGS, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, LOGS.length - 1); go(); }); go();
}

// ---- one to ten values a year
function more(box, alt) {
  let what = "level", r = DATA.shown, f; const show = choose(box, [["level", `${DATA.period}-year level`], ["typical", "The typical year"]], what, (k) => { what = k; go(); }), R = range(1, DATA.kept.days.fits.length, 1);
  const p = plot(box, alt, (W) => {
    const H = 310, tall = what === "level"; f = frame(W, H, [0.4, R.length + 0.6], tall ? [45, 48.6] : [41.6, 43.8], { yticks: tall ? [45, 46, 47, 48] : [42, 42.5, 43, 43.5], digits: tall ? 0 : 1, xticks: R.map((v) => [v, String(v)]), x: "values kept of each year, r", y: tall ? `${DATA.period}-year level, °C` : "level that every second year passes, °C" });
    let s = `<rect x="${f.X(r - 0.5).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)"/>` + f.s; if (!tall) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.seen)}" y2="${f.Y(DATA.seen)}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="5 4"/>`;
    for (const [side, k] of [[-0.17, "days"], [0.17, "spells"]]) for (const v of R) { const [mid, lo, hi] = DATA.kept[k].fits[v - 1][what], x = f.X(v + side), { colour } = KINDS[k]; s += `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.Y(lo).toFixed(1)}" y2="${f.Y(hi).toFixed(1)}" stroke="var(--${colour})" stroke-width="3.4" opacity="0.6"/>` + dot(x, f.Y(mid), colour, 4); }
    return [H, s];
  });
  const out = quiet(box); key(box, [["f1", "the r hottest days", "dot"], ["f4", "the r hottest spells", "dot"], ["ink", "typical year in the record (dashed)"]]);
  const go = () => { p.redraw(); const [a, b] = ["days", "spells"].map((k) => DATA.kept[k].fits[r - 1][what]); say(out, r === 1 ? "One value a year: " : `${r} values a year: `, ...(r === 1 ? [[degrees(a[0])], ` (${both(a)}), and days and spells are the same.`] : [[degrees(a[0])], ` (${both(a)}) from days, `, [degrees(b[0])], ` (${both(b)}) from spells.`]), what === "level" ? "" : ` In the record it's ${degrees(DATA.seen, 2)}.`); };
  hover(p.svg, (x) => { r = clamp(Math.round(f.back(x)), 1, R.length); go(); }, () => {}); arrows(p.svg, (d) => { r = clamp(r + d, 1, R.length); go(); }); show();
}

// ---- the law of the yearly maximum that each choice leads to, against the yearly maxima
function levels(box, alt) {
  let kind = "days", f; const HIGH = 50.5, show = choose(box, [["days", "Hottest days"], ["spells", "Hottest spells"]], kind, (k) => { kind = k; go(); }), tools = make("div", box, "tools"), many = slider(tools, "Values kept of each year", 1, DATA.kept.days.fits.length, 1, DATA.kept.days.fits.length, (v) => String(v)), sorted = [...TOP].sort((a, b) => b - a);
  const p = plot(box, alt, (W) => {
    const H = 330, { colour } = KINDS[kind], one = DATA.kept.days.fits[0].curve, px = LOGS; f = frame(W, H, [LOGS[0], 3.09], [39.5, HIGH], { yticks: [40, 42, 44, 46, 48, 50], xticks: periodTicks(W), x: "return period, years", y: "hottest day of the year, °C" });
    let s = banded(f, px, one, "muted", HIGH, 'stroke-dasharray="5 4"') + banded(f, px, DATA.kept[kind].fits[many.value - 1].curve, colour, HIGH);
    sorted.forEach((v, j) => { const T = (COUNT + 1) / (j + 1); if (T > 1.5) s += dot(f.X(Math.log10(T)), f.Y(v), "ink", 2.8); }); return [H, f.s + inBox("lv", f, W, H, s)];
  });
  const out = quiet(box); key(box, [["ink", `the ${COUNT} yearly maxima`, "dot"], ["muted", "from one value a year (dashed)"], ["f1", "from the hottest days"], ["f4", "from the hottest spells"]]);
  const go = () => { many.put(); p.redraw(); const { typical, level } = DATA.kept[kind].fits[many.value - 1]; say(out, "This law says that every second year passes ", [degrees(typical[0])], ` (${both(typical)}). In the record it's ${degrees(DATA.seen, 2)}. Its ${DATA.period}-year level is ${degrees(level[0])} (${both(level)}).`); };
  many.input.oninput = go; show();
}

// ---- days that are missing
function gaps(box, alt) {
  let how = "lengths", i = 3, f; const HOW = { lengths: { button: "Days in a row", x: "days lost in a row, once each hot season", put: (v) => String(v), words: (v) => `${v} days in a row are lost from each hot season` }, shares: { button: "Days here and there", x: "share of all days lost", put: (v) => `${Math.round(100 * v)} %`, words: (v) => `${Math.round(100 * v)} % of the days are lost, one by one` } };
  const show = choose(box, Object.entries(HOW).map(([k, h]) => [k, h.button]), how, (k) => { how = k; i = Math.min(i, DATA.gaps[k].length - 1); go(); });
  const p = plot(box, alt, (W) => {
    const rows = DATA.gaps[how], H = 260; f = frame(W, H, [-0.6, rows.length - 0.4], [0, 2], { yticks: [0, 0.5, 1, 1.5, 2], digits: 1, xticks: rows.map(([v], j) => [j, HOW[how].put(v)]), x: HOW[how].x, y: "°C that a yearly maximum comes out too low" }); let s = f.s; const wide = f.X(0.62) - f.X(0);
    rows.forEach(([, v], j) => { s += `<rect x="${(f.X(j) - wide / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${wide.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="3" fill="var(--f1)" opacity="${j === i ? 1 : 0.5}"/>`; }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const [v, off, hit] = DATA.gaps[how][i]; say(out, `If ${HOW[how].words(v)}, the yearly maximum is too low by `, [degrees(off, 2)], " on average, and it's wrong in ", [`${num(100 * hit, 0)} %`], " of the years."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, DATA.gaps[how].length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, DATA.gaps[how].length - 1); go(); }); show();
}

const FIGURES = { record, season, lengths, seasons, more, levels, gaps };
