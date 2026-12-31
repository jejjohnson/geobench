// ---- tutorial 7.6: the wettest day of each autumn month in Valencia and at the gauges along the coast, and the sea of the month before
const [FIRST, LAST] = DATA.years, YEARS = range(FIRST, LAST, 1), COUNT = YEARS.length, C = DATA.city, ST = DATA.storm, NAMES = { 9: "September", 10: "October", 11: "November" };
const mm = (v) => `${num(v, 0)} mm`, pct = (v) => `${signed(v, 0)} %`, off = (v) => `${signed(v)} °C`, spanOf = (e) => both(e, 0);
const at0 = C.year.map((y, i) => [y, C.month[i], C.top[i], C.sea[i], C.top[i] / C.means[C.month[i] - 9]]);   // year, month, mm, °C, over the mean of its month
const bar = (f, y, e, c, wide = 3) => `<line x1="${f.X(e[1]).toFixed(1)}" x2="${f.X(e[2]).toFixed(1)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="${wide}" opacity="0.55"/>` + dot(f.X(e[0]), y, c, 4.5);

// ---- every day of the autumns and the wettest ones (docs/apps/plots, `block-maxima`), and the sea before
function record(box, alt) {
  const D = unpack(DATA.days, Int16Array), wide = D.length / COUNT, best = YEARS.map((_, i) => { let b = 0; for (let j = 0; j < wide; j++) if (D[i * wide + j] > D[i * wide + b]) b = j; return b; }), sea = YEARS.map((y) => { const s = at0.filter((r) => r[0] === y).map((r) => r[3]); return s.reduce((a, b) => a + b, 0) / s.length; }); let i = YEARS.indexOf(1956), f, g;
  const top = (n) => D[n * wide + best[n]] / 10, xAt = (n, j) => FIRST + n - 0.4 + (0.8 * j) / wide, colour = () => (sea[i] < 0 ? "f4" : "f1"), marked = () => `<rect x="${f.X(FIRST + i - 0.5).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${(f.Y(0) - f.T).toFixed(1)}" fill="var(--${colour()})" opacity="0.2"/>` + dot(f.X(xAt(i, best[i])), f.Y(top(i)), colour(), 5.5);
  const p = plot(box, alt, (W) => { const H = W < 480 ? 290 : 330; f = frame(W, H, [FIRST - 1, LAST + 1], [0, 280], { yticks: [0, 50, 100, 150, 200, 250], xticks: decades(FIRST, LAST, W), x: "autumn", y: "rain in a day, mm" }); let d = ""; D.forEach((v, k) => { if (v > 0) d += `M${f.X(xAt(Math.floor(k / wide), k % wide)).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; }); return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.4 : 1.6}" stroke-linecap="round" opacity="0.5"/>` + best.map((j, n) => dot(f.X(xAt(n, j)), f.Y(top(n)))).join("") + `<g class="now">${marked()}</g>`]; });
  key(box, [["muted", "every autumn day", "dot"], ["ink", "wettest day of the autumn", "dot"]]);
  const q = plot(box, "The sea off Valencia before each autumn, as bars above and below what is usual", (W) => { const H = 150; g = frame(W, H, [FIRST - 1, LAST + 1], [-2.2, 2.2], { yticks: [-2, 0, 2], xticks: decades(FIRST, LAST, W), x: "year", y: "sea, August to October, °C from the usual" }); const w = 0.7 * (g.X(1) - g.X(0)); return [H, g.s + sea.map((v, n) => `<rect x="${(g.X(FIRST + n) - w / 2).toFixed(1)}" y="${g.Y(Math.max(v, 0)).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.abs(g.Y(0) - g.Y(v)).toFixed(1)}" fill="var(--${v < 0 ? "f4" : "f1"})" opacity="${n === i ? 1 : 0.6}"/>`).join("")]; });
  key(box, [["f1", "a warm sea"], ["f4", "a cool one"]]); const out = quiet(box);
  const move = (n) => { i = clamp(n, 0, COUNT - 1); const now = p.svg.querySelector(".now"); if (now) now.innerHTML = marked(); q.redraw(); say(out, `${YEARS[i]}: `, [mm(top(i))], " on the wettest day of the autumn, after a sea of ", [off(sea[i])], "."); };
  for (const r of [p, q]) { hover(r.svg, (x) => move(Math.round((r === p ? f : g).back(x)) - FIRST), () => {}); arrows(r.svg, (d) => move(i + d)); } move(i);
}

// ---- the calendar in the sea before the storm, and the cooling after it
function calendar(box, alt) {
  const VIEWS = [["raw", "The sea as it is"], ["odd", "From the usual of the date"], ["course", "After the storm"]]; let k = "raw", i = ST.year.indexOf(2018), f; const show = choose(box, VIEWS, k, (v) => { k = v; go(); }), months = [[245, "Sep"], [275, "Oct"], [306, "Nov"]];
  const p = plot(box, alt, (W) => {
    const H = 280;
    if (k === "course") { f = frame(W, H, [ST.steps[0], ST.steps.at(-1)], [-0.6, 0.3], { yticks: [-0.6, -0.4, -0.2, 0, 0.2], digits: 1, xticks: [-20, -10, 0, 10, 20].map((v) => [v, num(v, 0)]), x: "days from the wettest day of the autumn", y: "sea, °C from the days before" }); const xs = ST.steps.map(f.X), y = (z) => ST.course.map((v, n) => f.Y(clamp(v + z * ST.error[n], -0.6, 0.3))); return [H, f.s + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "muted", 1.2) + fill(area(xs, y(-1.645), y(1.645)), "f4") + line(path(xs, ST.course.map(f.Y)), "f4", 2.4) + upright(f, H, f.X(0), "f1")]; }
    const V = ST[k], raw = k === "raw"; f = frame(W, H, [240, 338], raw ? [12, 29] : [-3, 3], { yticks: raw ? [15, 20, 25] : [-2, 0, 2], xticks: months, x: "date of the wettest day of the autumn", y: `sea in the ${ST.before} days before, °C${raw ? "" : " from the usual"}` });
    const usual = raw ? line(path(ST.calendar.map((c) => f.X(c[0])), ST.calendar.map((c) => f.Y(c[1]))), "muted", 2) : line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "muted", 2); return [H, f.s + usual + V.map((v, n) => dot(f.X(ST.date[n]), f.Y(v), n === i ? "f1" : "f4", 2 + Math.sqrt(ST.rain[n]) / 2)).join("")];
  });
  const out = quiet(box); key(box, [["f4", "an autumn since 1982, larger with more rain; or the mean of all, with its 90 %", "dot"], ["muted", "the usual"]]);
  const go = () => { p.redraw(); if (k === "course") say(out, "Ten days after the wettest day the sea is ", [`${num(ST.course[ST.steps.indexOf(10)], 1)} °C`], " from where it was before."); else say(out, `${ST.year[i]}: `, [mm(ST.rain[i])], ", after ten days with a sea of ", [`${num(ST.raw[i])} °C`], `, ${off(ST.odd[i])} from the usual of these dates.`); };
  hover(p.svg, (x, y) => { if (k === "course") return; i = ST.date.reduce((b, d, n) => (Math.hypot(f.X(d) - x, f.Y(ST[k][n]) - y) < Math.hypot(f.X(ST.date[b]) - x, f.Y(ST[k][b]) - y) ? n : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, ST.year.length - 1); go(); }); show();
}

// ---- one gauge: the months against the sea, and the laws that agree with them
function city(box, alt) {
  const lg = Math.log; let k = "alone", f; const show = choose(box, [["alone", "This gauge alone"], ["coast", "All gauges together"]], k, (v) => { k = v; go(); }), typical = levelOf(2, C.law[0], Math.exp(C.law[2]), C.law[3]), xs = range(-2, 2.6, 0.2);
  const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [-2, 2.6], [lg(DATA.low), lg(12)], { yticks: [], left: 40, xticks: [-2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]), x: "sea of the month before, °C from the usual", y: "wettest day, over the mean of its month (log scale)" }); const marks = [[DATA.low, `≤${DATA.low}`], [0.5, "0.5"], [1, "1"], [2, "2"], [5, "5"], [10, "10"]].map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lg(v))}" y2="${f.Y(lg(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(lg(v)) + 4, w, "end")).join(""); const curve = (b) => path(xs.map(f.X), xs.map((x) => f.Y(lg(typical * Math.exp(b * x))))), L = DATA.lines[k].slice(0, 80);
    return [H, f.s + marks + inBox("cs", f, W, H, L.map((b) => line(curve(b), "f4", 1, 'opacity="0.22"')).join("") + at0.map((r) => dot(f.X(r[3]), f.Y(lg(Math.max(r[4], DATA.low))), "ink", 2.4)).join("") + line(curve(Math.log(1 + DATA.effect[k][0] / 100)), "f4", 2.6) + line(curve(Math.log(1 + DATA.physics / 100)), "f1", 2.2, 'stroke-dasharray="6 4"'))]; });
  const out = quiet(box); key(box, [["ink", "a month in Valencia (the lowest row holds what is below)", "dot"], ["f4", "the median month: laws that agree with the data"], ["f1", `${num(DATA.physics, 0)} % for 1 °C (dashed)`]]);
  const go = () => { p.redraw(); const e = DATA.effect[k]; say(out, k === "alone" ? "Valencia alone: 1 °C in the sea changes the rain by " : "All gauges: 1 °C in the sea changes the rain by ", [pct(e[0])], ` (${spanOf(e)}).`); }; show();
}

// ---- made records with a known effect
function power(box, alt) {
  const M = DATA.made, xs = M.years.map(Math.log), COL = ["muted", "f1", "f3"]; let j = 0, f;
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [xs[0] - 0.1, xs.at(-1) + 0.1], [0, 106], { yticks: [0, 20, 40, 60, 80, 100], xticks: M.years.map((v, i) => [xs[i], String(v)]), x: "years of record at one gauge", y: "% of the made records that see an effect" }); return [H, f.s + upright(f, H, f.X(xs[j]), "muted") + M.effects.map((_, k) => { const ys = M.rows.map((r) => f.Y(100 * r[k].found)); return line(path(xs.map(f.X), ys), COL[k], 2.4) + ys.map((y, i) => dot(f.X(xs[i]), y, COL[k], i === j ? 5.5 : 4)).join(""); }).join("")]; });
  const out = quiet(box); key(box, M.effects.map((e, k) => [COL[k], k ? `the truth is ${num(100 * e, 0)} % for 1 °C` : "there is no effect"]));
  const move = (i) => { j = clamp(i, 0, xs.length - 1); p.redraw(); const r = M.rows[j]; say(out, `With ${M.years[j]} years, a true ${num(100 * M.effects[1], 0)} % is seen in `, [`${num(100 * r[1].found, 0)} %`], " of the records. The range is ", [`${num(r[1].width, 0)} points`], " wide."); };
  hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(j + d)); move(0);
}

// ---- rows with a middle and a range
function rows(box, alt, list, span, ticks, words, sayRow, first) {
  let i = first, f; const step = 21, p = plot(box, alt, (W) => { const L = W < 480 ? 168 : 230, H = list.length * step + 62, y = (n) => 18 + n * step; f = frame(W, H, span, [0, 1], { yticks: [], xticks: ticks.map((v) => [v, num(v, 0)]), x: words, y: " ", left: L }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="6" y2="${H - f.B}" stroke="var(--muted)"/>` + `<line x1="${f.X(DATA.physics)}" x2="${f.X(DATA.physics)}" y1="6" y2="${H - f.B}" stroke="var(--f1)" stroke-dasharray="5 4"/>`; list.forEach(([name, e, c], n) => { if (n === i) s += `<rect x="0" y="${y(n) - step / 2}" width="${W}" height="${step}" fill="var(--f1)" opacity="0.12"/>`; s += text(L - 8, y(n) + 4, name, "end") + inBox(`r${n}`, { ...f, T: 0 }, W, H, bar(f, y(n), e, c, c === "f3" ? 5 : 3)); }); return [H, s]; });
  const out = quiet(box), move = (n) => { i = clamp(n, 0, list.length - 1); p.redraw(); sayRow(out, list[i]); }; hover(p.svg, (_, y) => move(Math.round((y - 18) / step)), () => {}); arrows(p.svg, (d) => move(i + d)); move(i); return p;
}
const plain = (s) => s.toLowerCase().replace(/(^|[\s\-/(])\p{L}/gu, (c) => c.toUpperCase());
function coast(box, alt) {
  const list = [...DATA.gauges].sort((a, b) => b.at[0] - a.at[0]).map((g) => [SHORT(g.name), g.effect, "f4", g.years]); list.push(["all together", DATA.effect.coast, "f3"]);
  rows(box, alt, list, [-45, 75], [-40, -20, 0, 20, 40, 60], "change for 1 °C in the sea, %", (out, [name, e, , years]) => say(out, years ? `${name}, ${years} years: ` : "All gauges together: ", [pct(e[0])], ` for 1 °C (${spanOf(e)}).`), list.length - 1);
  key(box, [["f4", "a gauge, from north to south", "dot"], ["f3", "all of them", "dot"], ["f1", "what the physics says (dashed)"]]);
}
const SHORT = (s) => plain(s.replaceAll('"', "")).replace("Aeropuerto", "airport").replace("Estación De Tortosa (Roquetes)", "Tortosa").replace("Reus (Centre Lectura)", "Reus, town").replace("La Bisbal (D'emporda 3)", "La Bisbal").replace("La Puebla (Sa Canova)", "Sa Pobla").replace("Palma De Mallorca", "Palma").replace("Alacant/Alicante", "Alicante").replace("Alicante-Elche", "Alicante").replace("Castelló - Almassora", "Castelló");
function checks(box, alt) {
  const list = DATA.checks.map(([w, e, c]) => [w, e, c === "same" ? "f1" : "f4"]);
  rows(box, alt, list, [-15, 35], [-10, 0, 10, 20, 30], "change for 1 °C in the sea, %", (out, [w, e]) => say(out, `${w[0] === "…" ? `And ${w.slice(1)}` : w[0].toUpperCase() + w.slice(1)}: `, [pct(e[0])], ` (${spanOf(e)}).`), 0);
  key(box, [["f4", "the sea of the month before", "dot"], ["f1", "the sea of the same month; dashed, the physics", "dot"]]);
}

// ---- the 100-year day of the autumn against the sea
function levels(box, alt) {
  let i = C.axis.indexOf(1), f; if (i < 0) i = C.axis.length - 1; const xs = C.axis;
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [xs[0], xs.at(-1)], [0, 600], { yticks: [0, 100, 200, 300, 400, 500], xticks: [-1, 0, 1, 2].map((v) => [v, num(v, 0)]), x: "sea before each of the three months, °C from the usual", y: "100-year day of the autumn, mm" }); const px = xs.map(f.X), of = (k, j) => C.levels[k].map((e) => f.Y(clamp(e[j], 0, 600))); return [H, f.s + fill(area(px, of("alone", 1), of("alone", 2)), "muted", 0.2) + fill(area(px, of("coast", 1), of("coast", 2)), "f4", 0.22) + line(path(px, of("alone", 0)), "muted", 2, 'stroke-dasharray="5 4"') + line(path(px, of("coast", 0)), "f4", 2.6) + upright(f, H, px[i], "f1") + dot(px[i], of("coast", 0)[i], "f1", 5)]; });
  const out = quiet(box); key(box, [["f4", "Valencia, with the effect of the coast"], ["muted", "Valencia alone (dashed)"]]);
  const move = (n) => { i = clamp(n, 0, xs.length - 1); p.redraw(); const e = C.levels.coast[i]; say(out, `With a sea of ${off(xs[i])}: `, [mm(e[0])], ` once in 100 autumns (${spanOf(e)}).`); }; hover(p.svg, (x) => move(Math.round((f.back(x) - xs[0]) / (xs[1] - xs[0]))), () => {}); arrows(p.svg, (d) => move(i + d)); move(i);
}

const FIGURES = { record, calendar, city, power, coast, checks, levels };
