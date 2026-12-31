// ---- the lines over València's rain: mm; days above a line are always f4, the line f1
const RAIN = Float64Array.from(unpack(DATA.rain, Int16Array), (v) => (v === -999 ? NaN : v / 10)), DAY = 86400000, FIRST = DATA.years[0], LAST = DATA.years[1], BEGIN = Date.UTC(FIRST, 0, 1), NYEARS = LAST - FIRST + 1;
const mm = (v, d = 1) => `${num(v, d)} mm`, days = (n) => `${count(n)} ${n === 1 ? "day" : "days"}`;
const WHEN = Array.from(RAIN, (_, i) => new Date(BEGIN + i * DAY)), YEAR = WHEN.map((d) => d.getUTCFullYear()), MONTH = WHEN.map((d) => d.getUTCMonth());
const AT = WHEN.map((d, i) => YEAR[i] + (d - Date.UTC(YEAR[i], 0, 1)) / (Date.UTC(YEAR[i] + 1, 0, 1) - Date.UTC(YEAR[i], 0, 1))), named = (i) => `${WHEN[i].getUTCDate()} ${MONTHS[MONTH[i]]} ${YEAR[i]}`;
const specks = (list, X, Y, colour, w, o) => { let d = ""; for (const i of list) d += `M${X(i).toFixed(1)} ${Y(RAIN[i]).toFixed(1)}h0`; return `<path d="${d}" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="round" opacity="${o}"/>`; };
const level = (y, f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--f1)" stroke-width="2"/>`;
const WETTEST = range(FIRST, LAST, 1).map((y) => { let b = -1; RAIN.forEach((v, i) => { if (YEAR[i] === y && !isNaN(v) && (b < 0 || v > RAIN[b])) b = i; }); return b; });

// ---- every day, and the wettest of each year or all above a line: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  let how = "top", f; const wet = [...RAIN.keys()].filter((i) => RAIN[i] > 0), show = choose(box, [["top", "The wettest day of each year"], ["line", "Every day above a line"]], how, (k) => { how = k; tools.style.display = k === "top" ? "none" : ""; go(); });
  const tools = make("div", box, "tools"), u = slider(tools, "The line is at", 10, 100, 1, DATA.start, (v) => mm(v, 0));
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 330 : 400; f = frame(W, H, [FIRST - 0.5, LAST + 1.5], [0, 280], { yticks: [0, 50, 100, 150, 200, 250], xticks: decades(FIRST, LAST, W), x: "year", y: "rain of the day, mm" }); const X = (i) => f.X(AT[i]);
    const s = f.s + specks(wet, X, f.Y, "muted", W < 480 ? 1.6 : 2, 0.5); if (how === "top") return [H, s + WETTEST.map((i) => dot(X(i), f.Y(RAIN[i]), "ink", 3.2)).join("")];
    return [H, s + wet.filter((i) => RAIN[i] > u.value).map((i) => dot(X(i), f.Y(RAIN[i]), "f4", 2.7)).join("") + level(f.Y(u.value), f, W)];
  });
  const out = quiet(box); key(box, [["muted", "every day with rain", "dot"], ["ink", "wettest day of the year", "dot"], ["f4", "a day above the line", "dot"], ["f1", "the line"]]);
  const go = () => { u.put(); p.redraw(); if (how === "top") { say(out, [`${NYEARS} days`], `, one for each year. The smallest is ${mm(Math.min(...WETTEST.map((i) => RAIN[i])))}.`); return; }
    const kept = wet.filter((i) => RAIN[i] > u.value), full = new Set(kept.map((i) => YEAR[i])), new_ = kept.length - WETTEST.filter((i) => RAIN[i] > u.value).length; say(out, [days(kept.length)], `, ${num(kept.length / NYEARS)} a year. ${count(new_)} of them aren't the wettest of their year, and ${NYEARS - full.size === 0 ? "every year has at least one" : `${NYEARS - full.size} ${NYEARS - full.size === 1 ? "year has" : "years have"} none`}.`); };
  u.input.oninput = go; show();
}

// ---- the same percentile of two heaps
function heaps(box, alt) {
  const all = RAIN.filter((v) => !isNaN(v)).sort(), wet = all.filter((v) => v >= DATA.wet), HEAPS = [["f4", all, "all days"], ["f3", wet, "wet days"]], q = slider(make("div", box, "tools"), "Percentile", 90, 99.5, 0.5, 99, (v) => num(v, v % 1 ? 1 : 0)), TOPX = 130;
  const p = plot(box, alt, (W) => {
    const H = 310, f = frame(W, H, [0, TOPX], [-3, 0], { left: 48, yticks: [], xticks: range(0, 120, 20).map((v) => [v, String(v)]), x: "rain of the day, mm", y: "share of the days that pass it" }), xs = range(0, TOPX, 0.5); let s = f.s;
    [[0, "100 %"], [-1, "10 %"], [-2, "1 %"], [-3, "0.1 %"]].forEach(([v, w]) => { s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); });
    const more = (h, x) => { let a = 0, b = h.length; while (a < b) { const c = (a + b) >> 1; h[c] > x ? (b = c) : (a = c + 1); } return (h.length - a) / h.length; }, y = f.Y(Math.log10(1 - q.value / 100));
    s += inBox("hp", f, W, H, HEAPS.map(([c, h]) => line(path(xs.map(f.X), xs.map((x) => f.Y(Math.log10(Math.max(more(h, x), 1e-5))))), c, 2.4)).join("")) + `<line x1="${f.L}" x2="${W - f.R}" y1="${y}" y2="${y}" stroke="var(--ink)" stroke-dasharray="4 3"/>`;
    HEAPS.forEach(([c, h]) => { const x = quantile(h, q.value / 100); if (x < TOPX) s += `<line x1="${f.X(x)}" x2="${f.X(x)}" y1="${y}" y2="${H - f.B}" stroke="var(--${c})" stroke-width="1.5" stroke-dasharray="4 3"/>` + dot(f.X(x), y, c, 5); }); return [H, s];
  });
  const out = quiet(box); key(box, HEAPS.map(([c, h, w]) => [c, `${w} (${count(h.length)})`]));
  const go = () => { q.put(); p.redraw(); const [a, b] = HEAPS.map(([, h]) => quantile(h, q.value / 100)), over = (u) => all.filter((v) => v > u).length; say(out, "Of all days: ", [mm(a)], `, and ${days(over(a))} above it. Of the wet days: `, [mm(b)], `, and ${days(over(b))}.`); };
  q.input.oninput = go; go();
}

// ---- a line that knows the date
function season(box, alt) {
  const LINES = DATA.dates, HOW = { seasons: "Four seasons", months: "Twelve months", dates: "Each date alone", smooth: `Dates with ${DATA.around} days around` }; let how = "months", at = 291, f; const LOW = 3, L = Math.log10;
  const slot = WHEN.map((d, i) => Math.round((Date.UTC(2024, MONTH[i], d.getUTCDate()) - Date.UTC(2024, 0, 1)) / DAY)), of_year = WHEN.map((d, i) => Math.round((d - Date.UTC(YEAR[i], 0, 1)) / DAY)), shown = [...RAIN.keys()].filter((i) => RAIN[i] >= LOW);   // the place on the axis, and the day of the year as xarray counts it
  const by_month = (k) => LINES[k].length === 12, place = (i) => (by_month(how) ? slot : of_year)[i], at_day = (i) => LINES[how][by_month(how) ? MONTH[i] : of_year[i]], at_slot = (n) => LINES[how][by_month(how) ? new Date(Date.UTC(2024, 0, 1 + n)).getUTCMonth() : n];
  const show = choose(box, Object.entries(HOW), how, (k) => { how = k; p.redraw(); go(); });
  const p = plot(box, alt, (W) => {
    const H = 350, u = range(0, 365, 1).map(at_slot); f = frame(W, H, [0, 366], [L(LOW), L(320)], { yticks: [], xticks: MONTHS.map((m, i) => [30.5 * i + 15, W < 480 ? m[0] : m.slice(0, 3)]), x: "date", y: "rain of the day, mm, in steps that multiply" }); let s = f.s; const Y = (v) => f.Y(L(Math.max(v, 0.1))), X = (i) => f.X(place(i) + 0.5);
    for (const v of [5, 10, 20, 50, 100, 200]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, Y(v) + 4, String(v), "end");
    s += specks(shown.filter((i) => RAIN[i] <= at_day(i)), X, Y, "muted", 1.8, 0.4) + specks(shown.filter((i) => RAIN[i] > at_day(i)), X, Y, "f4", 4, 0.9);
    const xs = u.flatMap((_, n) => [f.X(n), f.X(n + 1)]), ys = u.flatMap((v) => [Y(v), Y(v)]); return [H, s + inBox("sn", f, W, H, line(path(xs, ys), "f1", 2.2)) + `<g class="now">${upright(f, H, f.X(at + 0.5))}</g>`];
  });
  const out = quiet(box); key(box, [["muted", "a day below the line", "dot"], ["f4", "a day above it", "dot"], ["f1", `the line: ${num(100 * DATA.share, 0)} % stay below`]]);
  const go = () => { const g = p.svg.querySelector(".now"), d = new Date(Date.UTC(by_month(how) ? 2024 : 2025, 0, 1 + (by_month(how) ? at : Math.min(at, 364)))), top = shown.reduce((b, i) => (RAIN[i] <= at_day(i) && (b < 0 || RAIN[i] > RAIN[b]) ? i : b), -1); if (g && f) g.innerHTML = upright(f, 350, f.X(at + 0.5)); say(out, `On ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} the line is at `, [mm(at_slot(at))], `. The wettest day of all that stays below its line: `, [mm(RAIN[top])], `, on ${named(top)}.`); };
  hover(p.svg, (x) => { at = clamp(Math.floor(f.back(x)), 0, 365); go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + d, 0, 365); go(); }); show();
}

// ---- a line that follows the weather
const ROLLED = new Map();
function rolled(window_) {   // the percentile of the days around each day, from a sorted window that gains one day and loses one
  if (ROLLED.has(window_)) return ROLLED.get(window_); const N = RAIN.length, out = new Float64Array(N).fill(NaN), held = new Float64Array(window_ + 1), ahead = Math.floor((window_ - 1) / 2), back = window_ - 1 - ahead, enough = Math.floor(DATA.fewest * window_); let n = 0;
  const where = (v) => { let a = 0, b = n; while (a < b) { const c = (a + b) >> 1; held[c] < v ? (a = c + 1) : (b = c); } return a; };
  const add = (v) => { if (isNaN(v)) return; const k = where(v); held.copyWithin(k + 1, k, n); held[k] = v; n++; }, drop = (v) => { if (isNaN(v)) return; held.copyWithin(where(v), where(v) + 1, n); n--; };
  for (let i = 0; i < ahead; i++) add(RAIN[i]);
  for (let i = 0; i < N; i++) { if (i + ahead < N) add(RAIN[i + ahead]); if (i - back - 1 >= 0) drop(RAIN[i - back - 1]); if (n >= enough) out[i] = quantile(held.subarray(0, n), DATA.share); }
  ROLLED.set(window_, out); return out;
}
function rolling(box, alt) {
  const SPAN = 3, nameOf = (w) => (w > 400 ? `${Math.round(w / 365)} years` : `${w} days`); let w = DATA.windows[0], f; const show = choose(box, DATA.windows.map((k) => [k, nameOf(k)]), w, (k) => { w = k; go(); });
  const from = slider(make("div", box, "tools"), "Show", FIRST, LAST - SPAN + 1, 1, DATA.view, (v) => `${v} to ${v + SPAN - 1}`);
  const p = plot(box, alt, (W) => {
    const a = from.value, list = [...RAIN.keys()].filter((i) => YEAR[i] >= a && YEAR[i] < a + SPAN), u = rolled(w), wet = list.filter((i) => RAIN[i] > 0), H = 310, high = 1.12 * Math.max(80, ...wet.map((i) => RAIN[i]));
    f = frame(W, H, [a, a + SPAN], [0, high], { yticks: range(0, high, high > 200 ? 50 : 20), xticks: range(a, a + SPAN - 1, 1).map((v) => [v + 0.5, String(v)]), x: "year", y: "rain of the day, mm" }); let s = f.s, d = "", on = false;
    for (let v = a + 1; v < a + SPAN; v++) s += `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`;
    s += wet.map((i) => `<path d="M${f.X(AT[i]).toFixed(1)} ${f.Y(0).toFixed(1)}V${f.Y(RAIN[i]).toFixed(1)}" stroke="var(--${RAIN[i] > u[i] ? "f4" : "muted"})" stroke-width="${RAIN[i] > u[i] ? 2 : 1}" opacity="${RAIN[i] > u[i] ? 1 : 0.55}"/>`).join("");
    for (const i of list) { if (isNaN(u[i])) { on = false; continue; } d += `${on ? "L" : "M"}${f.X(AT[i]).toFixed(1)} ${f.Y(u[i]).toFixed(1)}`; on = true; } return [H, s + inBox("rl", f, W, H, line(d, "f1", 2))];
  });
  const out = quiet(box); key(box, [["muted", "a day below the line"], ["f4", "a day above it"], ["f1", `the line: ${num(100 * DATA.share, 0)} % of the days around stay below`]]);
  const go = () => { from.put(); p.redraw(); const u = rolled(w), above = [...RAIN.keys()].filter((i) => RAIN[i] > u[i]), small = above.reduce((b, i) => (RAIN[i] < RAIN[b] ? i : b), above[0]), lost = RAIN.reduce((n, v, i) => n + (v > DATA.large && !(v > u[i])), 0); say(out, `Whole record: `, [days(above.length)], ` above the line. The smallest had `, [mm(RAIN[small])], `. Of the ${DATA.many_large} days with more than ${mm(DATA.large, 0)}, the line leaves out `, [String(lost)], "."); };
  from.input.oninput = go; show();
}

// ---- does each month pass its own level as often as it should?
function months(box, alt) {
  const M = DATA.months, HOW = { constant: "One line for all days", monthly: "A line for each month" }; let how = "constant", m = 9, f; const show = choose(box, Object.entries(HOW), how, (k) => { how = k; p.redraw(); go(); });
  const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [0.4, 12.6], [0, 24], { yticks: [0, 5, 10, 15, 20], xticks: MONTHS.map((q, i) => [i + 1, W < 480 ? q[0] : q.slice(0, 3)]), x: "month", y: `years of ${NYEARS} that passed the level` }); const [a, b] = M.chance, w = f.X(1) - f.X(0.3); let s = `<rect x="${f.L}" y="${f.Y(b)}" width="${W - f.L - f.R}" height="${f.Y(a) - f.Y(b)}" fill="var(--f3)" opacity="0.15"/>` + f.s;
    M[how].passed.forEach((v, i) => { s += `<rect x="${(f.X(i + 1) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="3" fill="var(--f4)" opacity="${i === m ? 1 : 0.6}"/>`; });
    return [H, s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(M.expected)}" y2="${f.Y(M.expected)}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["f4", "years that passed it", "dot"], ["ink", `expected: ${num(M.expected)}`], ["f3", "what chance allows, 9 times in 10", "band"]]);
  const go = () => { p.redraw(); say(out, `The ${MONTHS[m]} day that should come once in ${M.each} years: `, [mm(M[how].levels[m], 0)], `. It was passed in `, [`${M[how].passed[m]} of ${NYEARS}`], " years."); };
  hover(p.svg, (x) => { const k = clamp(Math.round(f.back(x)), 1, 12) - 1; if (k !== m) { m = k; go(); } }, () => {}); arrows(p.svg, (d) => { m = clamp(m + d, 0, 11); go(); }); show();
}

const FIGURES = { record, heaps, season, rolling, months };
