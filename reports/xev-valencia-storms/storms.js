// ---- València's rain, mm, and nights, °C: a day above the line is f4, an event f2, the line f1
const DAY = 86400000, FIRST = DATA.years[0], LAST = DATA.years[1], BEGIN = Date.UTC(FIRST, 0, 1), KINDS = { rain: ["Rain", "mm", "rain of the day, mm", "days", "storms"], nights: ["Hot nights", "°C", "lowest temperature of the night, °C", "nights", "heatwaves"] };
const X_ = Object.fromEntries(Object.entries(DATA.records).map(([k, r]) => [k, Float64Array.from(unpack(r.values, Int16Array), (v) => (v === -999 ? NaN : v / 10))])), many = X_.rain.length;
const WHEN = Array.from({ length: many }, (_, i) => new Date(BEGIN + i * DAY)), YEAR = WHEN.map((d) => d.getUTCFullYear()), AT = WHEN.map((d, i) => YEAR[i] + (d - Date.UTC(YEAR[i], 0, 1)) / (Date.UTC(YEAR[i] + 1, 0, 1) - Date.UTC(YEAR[i], 0, 1)));
const named = (i) => `${WHEN[i].getUTCDate()} ${MONTHS[WHEN[i].getUTCMonth()]} ${YEAR[i]}`, lineOf = (k) => DATA.records[k].line, value = (k, v) => `${num(v)} ${KINDS[k][1]}`, days = (n, w = "day") => `${n} ${w}${n === 1 ? "" : "s"}`;
const ABOVE = Object.fromEntries(Object.keys(KINDS).map((k) => [k, [...X_[k].keys()].filter((i) => X_[k][i] > lineOf(k))]));
const byRuns = (k, r) => ABOVE[k].reduce((all, i) => { const last = all.at(-1); last && i - last.at(-1) - 1 < r ? last.push(i) : all.push([i]); return all; }, []);   // an event ends after r days below the line
const peakOf = (k, list) => list.reduce((b, i) => (X_[k][i] > X_[k][b] ? i : b), list[0]);
function byPeaks(k, d) {   // the highest day first, and none within d days of one that is kept; a row of equal days is one peak, at its first
  const x = X_[k], v = (i) => (i < 0 || i >= many || isNaN(x[i]) ? 0 : x[i]), tops = ABOVE[k].filter((i) => { let e = i; while (v(e + 1) === v(i)) e++; return v(i - 1) < v(i) && v(e + 1) < v(i); }), kept = [];
  for (const i of tops.sort((a, b) => x[b] - x[a] || b - a)) if (kept.every((j) => Math.abs(i - j) >= d)) kept.push(i); return kept.sort((a, b) => a - b);
}
const kinds = (box, start, act) => choose(box, Object.entries(KINDS).map(([k, w]) => [k, w[0]]), start, act);

// ---- every day, and what counts of it: after the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  let k = "rain", how = "days", f; const HOW = [["top", "One per year"], ["days", "Every day above"], ["events", "One per event"]], one = kinds(box, k, (v) => { k = v; go(); }), two = choose(box, HOW, how, (v) => { how = v; go(); });
  const seen = { rain: [...X_.rain.keys()].filter((i) => X_.rain[i] > 0), nights: [...X_.nights.keys()].filter((i) => X_.nights[i] > 15) }, tops = (k) => range(FIRST, LAST, 1).map((y) => { let b = -1; for (const i of seen[k]) if (YEAR[i] === y && (b < 0 || X_[k][i] > X_[k][b])) b = i; return b; }).filter((i) => i >= 0), TOP = { rain: tops("rain"), nights: tops("nights") };
  const kept = () => (how === "top" ? TOP[k] : how === "days" ? ABOVE[k] : byRuns(k, DATA.start[k]).map((c) => peakOf(k, c)));
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 320 : 390, rain = k === "rain"; f = frame(W, H, [FIRST - 0.5, LAST + 1.5], rain ? [0, 280] : [15, 28.5], { yticks: rain ? [0, 50, 100, 150, 200, 250] : [16, 20, 24, 28], xticks: decades(FIRST, LAST, W), x: "year", y: KINDS[k][2] }); let d = "";
    for (const i of seen[k]) d += `M${f.X(AT[i]).toFixed(1)} ${f.Y(X_[k][i]).toFixed(1)}h0`; const y = f.Y(lineOf(k));
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="1.8" stroke-linecap="round" opacity="0.4"/>` + kept().map((i) => dot(f.X(AT[i]), f.Y(X_[k][i]), how === "top" ? "ink" : how === "days" ? "f4" : "f2", 2.8)).join("") + (how === "top" ? "" : `<line x1="${f.L}" x2="${W - f.R}" y1="${y}" y2="${y}" stroke="var(--f1)" stroke-width="2"/>`)];
  });
  const out = quiet(box); key(box, [["muted", "a day", "dot"], ["ink", "largest of its year", "dot"], ["f4", "above the line", "dot"], ["f2", "largest of its event", "dot"], ["f1", "the line"]]);
  const go = () => { p.redraw(); const n = kept(), late = n.filter((i) => YEAR[i] >= DATA.halves).length; say(out, [days(n.length, how === "events" ? "event" : k === "rain" ? "day" : "night")], how === "top" ? ", one for each year." : ` above ${value(k, lineOf(k))}. ${late} of them came since ${DATA.halves}.`); }; one(); two();
}

// ---- a few weeks, day by day: which days are one event?
function scene(box, alt) {
  let k = "rain", how = "runs", which = DATA.begin.rain; const HOW = [["runs", "By runs"], ["peaks", "By separation"]], one = kinds(box, k, (v) => { k = v; which = DATA.begin[k]; names(); r.value = DATA.start[k]; go(); });
  const holder = make("div", box), names = () => { holder.replaceChildren(); choose(holder, Object.keys(DATA.scenes[k]).map((y) => [y, y]), which, (y) => { which = y; go(); })(); }, two = choose(box, HOW, how, (v) => { how = v; go(); }), r = slider(make("div", box, "tools"), "Days between two events", 1, 14, 1, DATA.start.rain, (v) => days(v));
  const p = plot(box, alt, (W) => {
    const [from, n] = DATA.scenes[k][which], a = Math.round((Date.parse(from) - BEGIN) / DAY), here = range(a, a + n - 1, 1), x = X_[k], low = k === "rain" ? 0 : 18, high = k === "rain" ? 190 : 28.5, H = 300, w = W < 480 ? 7 : 4;
    const f = frame(W, H, [a - 0.6, a + n - 0.4], [low, high], { top: 34, yticks: k === "rain" ? [0, 50, 100, 150] : [18, 20, 22, 24, 26, 28], xticks: here.filter((i) => (i - a) % w === 0).map((i) => [i, `${WHEN[i].getUTCDate()} ${MONTHS[WHEN[i].getUTCMonth()].slice(0, 3)}`]), x: which, y: KINDS[k][2] }), wide = 0.72 * (f.X(1) - f.X(0)); let s = f.s;
    here.forEach((i) => { const v = x[i]; if (isNaN(v)) { s += text(f.X(i), H - f.B - 5, "?"); return; } s += `<rect x="${(f.X(i) - wide / 2).toFixed(1)}" width="${wide.toFixed(1)}" y="${f.Y(Math.max(v, low)).toFixed(1)}" height="${(f.Y(low) - f.Y(Math.max(v, low))).toFixed(1)}" rx="2" fill="var(--${v > lineOf(k) ? "f4" : "muted"})" opacity="${v > lineOf(k) ? 0.9 : 0.4}"/>`; });
    s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lineOf(k))}" y2="${f.Y(lineOf(k))}" stroke="var(--f1)" stroke-width="2"/>`;
    const mark = (i) => { const q = f.Y(x[i]) - 6; s += `<path d="M${f.X(i)} ${q}l-6 -9h12z" fill="var(--f2)"/>`; };
    if (how === "peaks") byPeaks(k, r.value).filter((i) => here.includes(i)).forEach(mark);
    else byRuns(k, r.value).filter((c) => here.includes(c[0]) || here.includes(c.at(-1))).forEach((c) => { const l = Math.max(f.X(c[0]) - wide / 2, f.L), q = Math.min(f.X(c.at(-1)) + wide / 2, W - f.R); s += `<path d="M${l} 26v-5H${q}v5" fill="none" stroke="var(--f2)" stroke-width="2.5"/>`; const t = peakOf(k, c); if (here.includes(t)) mark(t); });
    return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "above the line", "dot"], ["f1", "the line"], ["f2", "an event and its peak"]]);
  const go = () => { r.put(); p.redraw(); const n = how === "runs" ? byRuns(k, r.value) : byPeaks(k, r.value), [from, long] = DATA.scenes[k][which], a = Math.round((Date.parse(from) - BEGIN) / DAY), inside = (how === "runs" ? n.map((c) => peakOf(k, c)) : n).filter((i) => i >= a && i < a + long).length; say(out, "Here: ", [days(inside, "event")], `. In the whole record: ${ABOVE[k].length} ${KINDS[k][3]} above the line, `, [days(DATA.records[k][how][r.value - 1], "event")], "."); };
  r.input.oninput = go; one(); names(); two();
}

// ---- how many events, for every choice
function counts(box, alt) {
  let k = "rain", q = 3, f; const one = kinds(box, k, (v) => { k = v; go(); }), RS = range(1, 30, 1), N = Object.fromEntries(Object.keys(KINDS).map((k) => [k, [DATA.records[k].runs, DATA.records[k].peaks]]));
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [0.4, 30.6], [0, 340], { yticks: [0, 100, 200, 300], xticks: [1, 5, 10, 15, 20, 25, 30].map((v) => [v, String(v)]), x: "days between two events", y: "events in 88 years" }); const y = f.Y(ABOVE[k].length), px = RS.map(f.X); let s = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${y}" y2="${y}" stroke="var(--f4)" stroke-width="2" stroke-dasharray="5 4"/>` + upright(f, H, f.X(q)); [["f2", 0], ["f3", 1]].forEach(([c, j]) => { s += line(path(px, N[k][j].map(f.Y)), c, 2.4) + dot(f.X(q), f.Y(N[k][j][q - 1]), c, 5); }); return [H, s]; });
  const out = quiet(box); key(box, [["f4", "days above the line"], ["f2", "by runs"], ["f3", "by separation"]]);
  const go = () => { p.redraw(); say(out, `${ABOVE[k].length} ${KINDS[k][3]}, with ${days(q)} between two events: `, [String(N[k][0][q - 1])], " by runs and ", [String(N[k][1][q - 1])], " by separation."); };
  hover(p.svg, (x) => { q = clamp(Math.round(f.back(x)), 1, 30); go(); }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 1, 30); go(); }); one();
}

// ---- how far apart are two days above the line, and how far would chance put them?
function gaps(box, alt) {
  let k = "rain", q = 0, f; const one = kinds(box, k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => {
    const g = DATA.gaps[k], n = g.seen.length, H = 290, high = 1.12 * Math.max(...g.seen, ...g.high); f = frame(W, H, [0.4, n + 0.6], [0, high], { yticks: range(0, high, high > 60 ? 50 : 10), xticks: [1, 5, 10, 15, 20].map((v) => [v, String(v)]), x: "days from one day above the line to the next", y: "how many times" }); const w = 0.7 * (f.X(1) - f.X(0)), px = range(1, n, 1).map(f.X); let s = f.s;
    g.seen.forEach((v, i) => { s += `<rect x="${(px[i] - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="2" fill="var(--f4)" opacity="${i === q ? 1 : 0.6}"/>`; });
    return [H, s + fill(area(px, px.map(() => f.Y(0)), g.high.map(f.Y)), "ink", 0.13) + line(path(px, g.chance.map(f.Y)), "ink", 2, 'stroke-dasharray="5 4"')];
  });
  const out = quiet(box); key(box, [["f4", "in the record", "dot"], ["ink", "by chance, on average"], ["ink", "19 times in 20 below this", "band"]]);
  const go = () => { p.redraw(); const g = DATA.gaps[k]; say(out, `${days(q + 1)} apart: `, [`${g.seen[q]} times`], ". Chance and the season alone would do it ", [`${num(g.chance[q], g.chance[q] < 10 ? 1 : 0)} times`], "."); };
  hover(p.svg, (x) => { q = clamp(Math.round(f.back(x)), 1, DATA.gaps[k].seen.length) - 1; go(); }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 0, DATA.gaps[k].seen.length - 1); go(); }); one();
}

// ---- does a range hold the truth?
function truth(box, alt) {
  const J = DATA.judged, NAMES = Object.keys(J[0].ways); let m = 2, at = 0, f; const one = choose(box, J.map((j, i) => [String(i), j.name]), "2", (v) => { m = +v; go(); }), WORDS = (n) => (n === "all" ? "every night" : n.replace("runs ", "runs, r = ").replace("peaks ", "separation, "));
  const p = plot(box, alt, (W) => {
    const B = 30, H = 24 + NAMES.length * B + 34, X = (v) => 128 + ((v - 40) / 60) * (W - 128 - 12); let s = ""; for (const v of [50, 60, 70, 80, 90, 100]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="14" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 18, `${v} %`); f = { B };
    s += `<line x1="${X(90)}" x2="${X(90)}" y1="14" y2="${H - 34}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>` + text(X(40) + (W - 140) / 2, H - 2, "records whose 90 % range holds the truth");
    NAMES.forEach((n, i) => { const y = 24 + i * B + B / 2 - 4, v = J[m].ways[n].inside, c = n === "all" ? "f4" : n[0] === "r" ? "f2" : "f3"; s += text(120, y + 4, WORDS(n), "end") + `<line x1="${X(40)}" x2="${X(v)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="${i === at ? 5 : 3}" opacity="0.5"/>` + dot(X(v), y, c, i === at ? 7 : 5); }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const w = J[m].ways[NAMES[at]]; say(out, `${WORDS(NAMES[at])}: `, [`${count(w.events)} events`], ` in 88 summers. The range holds the truth in `, [`${num(w.inside, 0)} %`], " of the records."); };
  p.svg.addEventListener("pointermove", (e) => { const b = p.svg.getBoundingClientRect(); at = clamp(Math.floor((e.clientY - b.top - 20) / f.B), 0, NAMES.length - 1); go(); }); arrows(p.svg, (d) => { at = clamp(at + d, 0, NAMES.length - 1); go(); }); one();
}

const FIGURES = { record, scene, counts, gaps, truth };
