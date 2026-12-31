// ---- tutorial 24.1: the week of July 2022
const NC = unpack(DATA.map.row, Uint8Array).length, YEARS = DATA.years, warm = (v, d = 1) => `${num(v, d)} °C`, EVENT = YEARS.indexOf(2022);
const dateOf = (s) => { const [, m, d] = s.split("-"); return `${+d} ${MONTHS[m - 1]}`; };

// ---- the month, a map a day
function month(box, alt) {
  const A = field(DATA.away, 10), D = DATA.days, tools = make("div", box, "tools"), s = slider(tools, "Day", 0, D.length - 1, 1, 9, (v) => dateOf(D[v])); let c;
  const map = chart(box, alt, DATA.map, () => [-1, 1, "−12 °C", "+12 °C", "highest temperature of the day, away from usual"], (i) => clamp(A[s.value * NC + i] / 12, -1, 1), (f) => ringed(f, c));
  let f; const p = plot(box, "How far all of Iberia was from usual on each day", (W) => { const H = 130; f = frame(W, H, [-0.5, D.length - 0.5], [-2, 9], { yticks: [0, 4, 8], xticks: [0, 7, 14, 21].map((i) => [i, dateOf(D[i])]), x: " ", y: "all of Iberia, °C away from usual" }); const w = f.X(1) - f.X(0); return [H, f.s + DATA.daily.map((v, i) => bar(f, f.X(i) - w * 0.4, w * 0.8, v, "f1", i === s.value ? 1 : 0.4)).join("")]; });
  const out = quiet(box), go = () => { s.put(); map.redraw(); p.redraw(); say(out, `${dateOf(D[s.value])}: Iberia was `, [`${signed(DATA.daily[s.value])} °C`], ` from usual, and ${map.named(c)} ${signed(A[s.value * NC + c])} °C.`); };
  s.input.oninput = go; map.onCell((i) => { c = i; go(); }); hover(p.svg, (x) => { s.value = clamp(Math.round(f.back(x)), 0, D.length - 1); go(); }, () => {}); c = map.near(40.4, -3.7); go();
}

// ---- every day and the hottest week of each year: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`)
function record(box, alt) {
  const T = unpack(DATA.series, Int16Array), DAY = 86400000, begins = (y) => Date.UTC(y, 0, 1), when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); }, xs = Array.from(T, (_, i) => when(begins(1950) + i * DAY)), best = YEARS.map(() => -1), sum = []; let year = 2022, f, g;
  let run = 0; T.forEach((v, i) => { run += v - (i > 6 ? T[i - 7] : 0); sum.push(run); const n = Math.floor(xs[i]) - 1950; if (i > 5 && (best[n] < 0 || run > sum[best[n]])) best[n] = i; });
  const marked = () => `<rect x="${f.X(year).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f1)" opacity="0.18"/>` + dot(f.X(xs[best[year - 1950]]), f.Y(DATA.top[year - 1950]), "f1", 5.5);
  const p = plot(box, alt, (W) => { const H = W < 480 ? 290 : 330; f = frame(W, H, [1949.5, 2026.5], [0, 41], { yticks: [0, 10, 20, 30, 40], xticks: yearAxis(1950, 2026, W), x: "year", y: "highest temperature, mean over Iberia, °C" }); let d = ""; T.forEach((v, i) => { d += `M${f.X(xs[i]).toFixed(1)} ${f.Y(v / 100).toFixed(1)}h0`; }); return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="1.3" stroke-linecap="round" opacity="0.5"/>` + best.map((i, n) => dot(f.X(xs[i]), f.Y(DATA.top[n]))).join("") + `<g class="now">${marked()}</g>`]; });
  key(box, [["muted", "every day", "dot"], ["ink", "hottest week of the year", "dot"]]);
  const q = plot(box, "The hottest week of each year, close up, with the fitted middle of the law", (W) => { const H = 190; g = frame(W, H, [1949.5, 2026.5], [29.5, 38], { yticks: [30, 32, 34, 36, 38], xticks: yearAxis(1950, 2026, W), x: "year", y: "hottest week, °C, close up" }); const x = YEARS.map((y) => y + 0.5); return [H, g.s + band(g, x, DATA.line, "f4") + middle(g, x, DATA.line, "f4") + DATA.top.map((v, i) => dot(g.X(x[i]), g.Y(v), i === year - 1950 ? "f1" : "ink", i === year - 1950 ? 5.5 : 3)).join("")]; });
  key(box, [["f4", "the middle of the law, which follows the globe"]]); const out = quiet(box);
  const go = () => { const now = p.svg.querySelector(".now"), i = year - 1950, d = new Date(begins(1950) + best[i] * DAY), rank = DATA.top.filter((v) => v > DATA.top[i]).length + 1; if (now) now.innerHTML = marked(); q.redraw(); say(out, `${year}: the week up to ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} had `, [warm(DATA.top[i])], ` on average, number ${rank} of ${YEARS.length}. The globe was ${num(DATA.globe[i], 2)} °C warmer than in 1850 to 1900.`); };
  const move = (y) => { year = clamp(y, 1950, 2025); go(); }; for (const r of [p, q]) { hover(r.svg, (x) => move(Math.floor((r === p ? f : g).back(x))), () => {}); arrows(r.svg, (d) => move(year + d)); } go();
}

// ---- the chance of such a week against the warming of the globe
function climates(box, alt) {
  const A = DATA.ahead, G = A.globe, tools = make("div", box, "tools"), s = slider(tools, "The globe is", 0, G.length - 1, 1, nearest(G, 1.5), (i) => `${num(G[i], 2)} °C warmer`); let f;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [G[0], G.at(-1)], [0, 1], { yticks: [], xticks: [1.2, 1.4, 1.6, 1.8, 2].map((v) => [v, num(v, 1)]), x: "globe, °C above 1850 to 1900", y: "chance in a year", left: 44 }); const t = [0, 0.25, 0.5, 0.75, 1].map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, pc(v), "end")).join(""), i = s.value; return [H, f.s + t + band(f, G, A.chance, "f1") + middle(f, G, A.chance, "f1") + upright(f, H, f.X(G[i])) + dot(f.X(G[i]), f.Y(A.chance[i][0]), "f1", 5.5)]; });
  const out = quiet(box), go = () => { s.put(); p.redraw(); const q = A.chance[s.value]; say(out, `With a globe ${num(G[s.value], 2)} °C warmer, a week of ${warm(DATA.height)} comes once in `, [`${long(1 / q[0])} years`], ` (${long(1 / q[2])} to ${long(1 / q[1])}).`); };
  s.input.oninput = go; hover(p.svg, (x) => { s.value = nearest(G, f.back(x)); go(); }, () => {}); go();
}

// ---- fifty definitions of one event
function definitions(box, alt) {
  const L = DATA.lengths, A = DATA.areas, at0 = (a, l) => DATA.table[a * L.length + l]; let k = "period", [a, l] = DATA.chosen, cell;
  const show = choose(box, [["period", "Once in … years"], ["rank", "Rank"], ["degrees", "Hotter by"]], k, (v) => { k = v; go(); });
  const shade = { period: (r) => lg(r.period[0]) / 1.9, rank: (r) => 1 - (r.rank - 1) / 8, degrees: (r) => (r.degrees[0] - 2) / 3 }, word = { period: (r) => num(r.period[0], 0), rank: (r) => r.rank, degrees: (r) => num(r.degrees[0], 1) };
  const p = plot(box, alt, (W) => { const w = W / L.length, h = 38, top = 14; cell = { w, h: h + 18, top }; let s = ""; A.forEach((name, i) => { const y = top + i * (h + 18); s += text(0, y - 3, name, "start", "ink"); L.forEach((d, j) => { const r = at0(i, j), on = i === a && j === l; s += `<rect x="${(j * w + 1).toFixed(1)}" y="${y}" width="${(w - 2).toFixed(1)}" height="${h - 4}" rx="3" style="fill:${mix("f1", clamp(shade[k](r), 0.05, 0.85))}" ${on ? 'stroke="var(--ink)" stroke-width="2.5"' : ""}/>` + text((j + 0.5) * w, y + 22, word[k](r), "middle", "ink"); }); }); const y = top + A.length * (h + 18); L.forEach((d, j) => { s += text((j + 0.5) * w, y - 2, d); }); return [y + 18, s + text(W / 2, y + 14, "days in a row")]; });
  const out = quiet(box), go = () => { p.redraw(); const r = at0(a, l); say(out, `${L[l]} ${L[l] === 1 ? "day" : "days in a row"}, ${A[a]}: ${warm(r.height)}, number ${r.rank} of 76, once in `, [`${long(r.period[0])} years`], ` (${span(r.period)}) in the climate of 2022, and ${num(r.degrees[0], 1)} °C hotter than before the warming.`); };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e); l = clamp(Math.floor(x / cell.w), 0, L.length - 1); a = clamp(Math.floor((y - cell.top) / cell.h), 0, A.length - 1); go(); }); arrows(p.svg, (d) => { l = clamp(l + d, 0, L.length - 1); go(); }); show();
}

// ---- the rarest definition of every year
function picked(box, alt) {
  let k = "picked", i = EVENT, f; const show = choose(box, [["picked", "As it looks"], ["fair", "With the choice counted"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const H = 260, V = DATA[k]; f = frame(W, H, [1949.5, 2026], [0, 2.3], { yticks: [], xticks: yearAxis(1950, 2026, W), x: "year", y: "years, for the rarest of the 50 definitions", left: 34 }); const w = f.X(1) - f.X(0); return [H, f.s + powers(0, 2).map(([v, t]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, t, "end")).join("") + V.map((v, n) => bar(f, f.X(YEARS[n]) + 0.5, w - 1, lg(v), n === i ? "f1" : "f4", n === i ? 1 : 0.6)).join("") + across(f, W, 1)]; });
  key(box, [["ink", "10 years"]]); const out = quiet(box), go = () => { p.redraw(); const V = DATA[k]; say(out, `${YEARS[i]}: once in `, [`${long(V[i])} years`], `. ${V.filter((v) => v >= 10).length} of the 76 years look like once in 10 years or rarer; about 8 should.`); };
  hover(p.svg, (x) => { i = clamp(Math.floor(f.back(x)) - 1950, 0, 75); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 75); go(); }); show();
}

// ---- the same week in each cell
function cells(box, alt) {
  const P = field(DATA.period, 1000), h = field(DATA.height_here, 10), shade = onLine(0, 3); let c;
  const map = chart(box, alt, DATA.map, () => [-1, 1, "every year", "1,000 years", "the cell's hottest week of July 2022: once in"], (i) => clamp(shade(P[i]), -1, 1), (f) => ringed(f, c));
  const out = quiet(box), go = () => { map.redraw(); say(out, `In ${map.named(c)} the hottest week had ${warm(h[c])}: once in `, [`${long(10 ** P[c])} years`], `, number ${DATA.rank[c]} of 76.`); }; map.onCell((i) => { c = i; go(); }); c = map.near(40.4, -3.7); go();
}

const FIGURES = { month, record, climates, definitions, picked, cells };
