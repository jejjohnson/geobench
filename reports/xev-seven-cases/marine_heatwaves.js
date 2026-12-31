// ---- tutorial 24.3: heatwaves in the Mediterranean
const YEARS = DATA.years, DAY = 86400000, begins = (y) => Date.UTC(y, 0, 1), FROM = YEARS.map((y) => (begins(y) - begins(1982)) / DAY).concat([(begins(2026) - begins(1982)) / DAY]), AWAY = field(DATA.anomaly, 10000), ROOM = field(DATA.room, 10000), WEATHER = field(DATA.weather, 10000), N_DAYS = AWAY.length;
const yearOf = Int16Array.from({ length: N_DAYS }, (_, i) => FROM.findIndex((a) => a > i) - 1), dayOfYear = (i) => { const d = new Date(begins(1982) + i * DAY); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`; };
function spells(sea, shift = 0) {   // at least five days in a row above the line, and two that are close are one
  const out = []; let from = -1; for (let i = 0; i <= N_DAYS; i++) { const hot = i < N_DAYS && sea[i] + shift > ROOM[i]; if (hot && from < 0) from = i; if (!hot && from >= 0) { if (i - from >= DATA.rule.days) { if (out.length && from - out.at(-1)[1] <= DATA.rule.gap) out.at(-1)[1] = i; else out.push([from, i]); } from = -1; } } return out;
}
const daysIn = (list) => list.reduce((t, [a, b]) => t + b - a, 0), REAL = spells(AWAY);

// ---- every day and the warmest of each year: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  let i = YEARS.indexOf(2022), f; const best = YEARS.map((_, n) => { let b = FROM[n]; for (let k = FROM[n]; k < FROM[n + 1]; k++) if (AWAY[k] > AWAY[b]) b = k; return b; }), x = (k) => YEARS[yearOf[k]] + (k - FROM[yearOf[k]]) / 366, warm = (n) => DATA.line.level + DATA.line.slope * DATA.globe[n];
  const p = plot(box, alt, (W) => { const H = W < 480 ? 300 : 340; f = frame(W, H, [1981.5, 2026.3], [-2, 3.4], { yticks: [-2, -1, 0, 1, 2, 3], xticks: [1990, 2000, 2010, 2020].map((v) => [v, v]), x: "year", y: "the sea's surface, °C away from 1982 to 2011" }); let d = "", h = ""; AWAY.forEach((v, k) => { d += `M${f.X(x(k)).toFixed(1)} ${f.Y(v).toFixed(1)}h0`; }); REAL.forEach(([a, b]) => { for (let k = a; k < b; k++) h += `M${f.X(x(k)).toFixed(1)} ${f.Y(AWAY[k]).toFixed(1)}h0`; });
    return [H, f.s + `<rect x="${f.X(YEARS[i]).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.15"/><path d="${d}" stroke="var(--muted)" stroke-width="1.4" stroke-linecap="round" opacity="0.5"/><path d="${h}" stroke="var(--f1)" stroke-width="1.6" stroke-linecap="round" opacity="0.7"/>` + line(path(YEARS.map((y) => f.X(y + 0.5)), YEARS.map((_, n) => f.Y(warm(n)))), "f4", 2.4) + best.map((k, n) => dot(f.X(x(k)), f.Y(AWAY[k]), n === i ? "f1" : "ink", n === i ? 5.5 : 3)).join("")]; });
  key(box, [["muted", "every day", "dot"], ["f1", "in a heatwave", "dot"], ["ink", "largest of the year", "dot"], ["f4", "what the globe's warming explains"]]); const out = quiet(box);
  const go = () => { p.redraw(); say(out, `${YEARS[i]}: `, [`${DATA.starts[i]} heatwave${DATA.starts[i] === 1 ? "" : "s"} began`], ` and `, [`${DATA.days[i]} days`], ` lay in one. The sea was at most ${num(AWAY[best[i]], 1)} °C warmer than usual.`); };
  hover(p.svg, (px) => { i = clamp(Math.floor(f.back(px)) - 1982, 0, YEARS.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, YEARS.length - 1); go(); }); go();
}

// ---- one year, as it was and with the warming taken out
function season(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Year", 1982, 2025, 1, 2022, (v) => v); let k = "real", f; const show = choose(box, [["real", "As it was"], ["weather", "Without the warming"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const H = 260, n = s.value - 1982, a = FROM[n], b = FROM[n + 1], sea = k === "real" ? AWAY : WEATHER, xs = range(0, b - a - 1, 1), hot = (k === "real" ? REAL : spells(WEATHER, DATA.line.old)).filter(([q, r]) => r > a && q < b); f = frame(W, H, [0, 366], [-2, 3.4], { yticks: [-2, -1, 0, 1, 2, 3], xticks: [0, 90, 181, 273].map((v) => [v + 14, dayOfYear(FROM[1] + v).split(" ")[1]]), x: "date", y: "°C away from 1982 to 2011" });
    return [H, f.s + hot.map(([q, r]) => `<rect x="${f.X(Math.max(q, a) - a).toFixed(1)}" y="${f.T}" width="${(f.X(Math.min(r, b)) - f.X(Math.max(q, a))).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.18"/>`).join("") + line(path(xs.map(f.X), xs.map((d) => f.Y(ROOM[a + d]))), "ink", 1.6, 'stroke-dasharray="4 3"') + line(path(xs.map(f.X), xs.map((d) => f.Y(sea[a + d] + (k === "real" ? 0 : DATA.line.old)))), "f1", 2)]; });
  key(box, [["f1", "the sea"], ["ink", "the line: 90 % of the old days of that date are below"], ["f1", "in a heatwave", "band"]]); const out = quiet(box);
  const go = () => { s.put(); p.redraw(); const n = s.value - 1982, inside = (list) => list.reduce((t, [a, b]) => t + Math.max(0, Math.min(b, FROM[n + 1]) - Math.max(a, FROM[n])), 0); say(out, `${s.value}: `, [`${inside(REAL)} days`], " in a heatwave, and ", [`${inside(spells(WEATHER, DATA.line.old))}`], " with the same weather and no warming."); }; s.input.oninput = go; show();
}

// ---- the same weather, and a sea that is warmer all the time
function warmer(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "The sea is", 0, 3, 0.05, 0.7, (v) => `${num(v, 2)} °C warmer`), X = DATA.shifts; let f, g;
  const strip = plot(box, "The days of 44 years, a row for each fourth year, those in a heatwave in orange", (W) => { const list = spells(WEATHER, DATA.line.old + s.value), rowsOf = range(0, 40, 4), h = 12; let out = ""; rowsOf.forEach((n, r) => { const y = r * h + 14; out += text(0, y + 9, YEARS[n], "start") + `<rect x="36" y="${y}" width="${W - 42}" height="${h - 3}" fill="var(--panel)"/>`; list.forEach(([a, b]) => { const q = Math.max(a, FROM[n]) - FROM[n], e = Math.min(b, FROM[n + 1]) - FROM[n]; if (e > q) out += `<rect x="${(36 + (q / 366) * (W - 42)).toFixed(1)}" y="${y}" width="${(((e - q) / 366) * (W - 42)).toFixed(1)}" height="${h - 3}" fill="var(--f1)"/>`; }); }); return [rowsOf.length * h + 18, text(0, 9, "from January to December, every fourth year", "start") + out]; });
  const draw = (words, table, top, ticks, colour) => plot(box, words, (W) => { const H = 150; f = frame(W, H, [0, 3], [0, top], { yticks: ticks, xticks: range(0, 3, 0.5).map((v) => [v, num(v, 1)]), x: "how much warmer the sea is, °C", y: words }); return [H, f.s + band(f, X, table, colour) + middle(f, X, table, colour) + upright(f, H, f.X(s.value))]; });
  const a = draw("heatwaves that begin in a year", DATA.by_starts, 8, [0, 2, 4, 6, 8], "f4"), b = draw("days in a heatwave in a year", DATA.by_days, 370, [0, 100, 200, 300], "f1"); const out = quiet(box);
  const go = () => { s.put(); strip.redraw(); a.redraw(); b.redraw(); const list = spells(WEATHER, DATA.line.old + s.value); say(out, `The weather of 1982 to 2025 in a sea ${num(s.value, 2)} °C warmer: `, [`${num(list.length / 44, 1)} heatwaves`], " and ", [`${num(daysIn(list) / 44, 0)} days`], ` a year, ${num(daysIn(list) / Math.max(list.length, 1), 0)} days each.`); }; s.input.oninput = go; go();
}

// ---- a forecast made in 2003 for the years after it
function forecast(box, alt) {
  let k = "days", i = 18, f; const Y = YEARS.filter((y) => y > DATA.split), came = (n) => DATA[k][YEARS.indexOf(Y[n])], show = choose(box, [["days", "Days in a heatwave"], ["starts", "Heatwaves that begin"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const H = 270, top = k === "days" ? 372 : 14; f = frame(W, H, [1981.5, 2025.8], [0, top], { yticks: k === "days" ? [0, 100, 200, 300] : [0, 4, 8, 12], xticks: [1990, 2000, 2010, 2020].map((v) => [v, v]), x: "year", y: k === "days" ? "days of the year in a heatwave" : "heatwaves that began in the year" }); return [H, f.s + band(f, Y, DATA.told[k], "f4") + middle(f, Y, DATA.told[k], "f4") + upright(f, H, f.X(DATA.split + 0.5)) + YEARS.map((y, n) => dot(f.X(y), f.Y(DATA[k][n]), y === Y[i] ? "f1" : "ink", y === Y[i] ? 5.5 : 3.2)).join("")]; });
  key(box, [["ink", "what came", "dot"], ["f4", "forecast with the data up to 2003"], ["f4", "nine times in ten", "band"]]); const out = quiet(box);
  const go = () => { p.redraw(); const q = DATA.told[k][i], word = k === "days" ? "days" : "heatwaves", t = DATA.total[k], s = YEARS.reduce((a, y, n) => a + (y > DATA.split ? DATA[k][n] : 0), 0); say(out, `${Y[i]}: forecast ${num(q[0], 0)} (${num(q[1], 0)} to ${num(q[2], 0)}), came `, [`${came(i)} ${word}`], `. In all 22 years: forecast ${count(t[0])} (${count(t[1])} to ${count(t[2])}), came ${count(s)}.`); };
  hover(p.svg, (x) => { i = nearest(Y, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Y.length - 1); go(); }); show();
}

// ---- every cell
function maps(box, alt) {
  const M = Object.fromEntries(Object.entries(DATA.maps).map(([k, s]) => [k, field(s, 10)])); let k = "days", c; const show = choose(box, [["days", "2016 to 2025"], ["days_still", "Without the warming"], ["days_old", "1982 to 2011"]], k, (v) => { k = v; go(); }), shade = onLine(0, 220);
  const map = chart(box, alt, DATA.map, () => [-1, 1, "0", "220 days", "days of a year in a heatwave"], (i) => clamp(shade(M[k][i]), -1, 1), (f) => ringed(f, c));
  const out = quiet(box), go = () => { map.redraw(); say(out, `${map.named(c).replace("the cell of The", "The")}: `, [`${num(M.days[c], 0)} days a year`], ` in the last ten years, ${num(M.days_still[c], 0)} with the same weather and no warming, ${num(M.days_old[c], 0)} from 1982 to 2011.`); }; map.onCell((i) => { c = i; go(); }); c = map.near(42.6, 4.2); show();
}

const FIGURES = { record, season, warmer, forecast, maps };
