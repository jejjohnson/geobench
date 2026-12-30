// ---- hurricanes: the record in ink, a rate that never changes f1, the season's shape f4, the last ten seasons f3
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], FIRSTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], [FROM, TO] = DATA.seasons, SEASONS = TO - FROM + 1;
const dayWords = (d) => { d = ((Math.floor(d) % 365) + 365) % 365; let m = 11; while (FIRSTS[m] > d) m--; return `${d - FIRSTS[m] + 1} ${MONTH[m]}`; }, monthsOf = (a, b, every = 1) => FIRSTS.map((d, m) => [d, MONTH[m]]).filter(([d], i) => d >= a && d <= b && i % every === 0);
const pct = (v, d = 0) => `${num(100 * v, d)} %`, shareAt = (d) => DATA.share[clamp(Math.round(d), 0, 365)], dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");

// ---- every hurricane by its season and its date
function calendar(box, alt) {
  const lo = 130, hi = 350; let spot = null, f; const N = new Array(SEASONS).fill(0); for (const s of DATA.storms) N[s[0] - FROM]++;
  const p = plot(box, alt, (W) => {
    const side = 58, H = 400, w = W - side; f = frame(w, H, [lo, hi], [TO + 1, FROM - 1], { yticks: [], left: 34, xticks: monthsOf(lo, hi), x: "the day it became a hurricane" , y: "season" }); let s = f.s + text(w + 4, 11, "how many", "start"); for (const y of [1970, 1980, 1990, 2000, 2010, 2020]) s += text(28, f.Y(y) + 4, y, "end");
    N.forEach((n, i) => (s += `<rect x="${w + 4}" y="${(f.Y(FROM + i) - 2).toFixed(1)}" width="${((n / 15) * (side - 8)).toFixed(1)}" height="4" fill="var(--f4)" opacity="0.75"/>`)); for (const q of DATA.storms) if (q[1] > lo && q[1] < hi) s += dot(f.X(q[1]), f.Y(q[0]), q === spot ? "f1" : "ink", q === spot ? 5 : 2.6); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); if (spot) say(out, `${spot[2] || "No name"}, ${dayWords(spot[1])} ${spot[0]}. That season had `, [`${N[spot[0] - FROM]} hurricanes`], "."); else say(out, [`${count(DATA.storms.length)} hurricanes`], ` in ${SEASONS} seasons. Touch one.`); };
  hover(p.svg, (x, y) => { let best = 400; spot = null; for (const q of DATA.storms) { const d = (f.X(q[1]) - x) ** 2 + (f.Y(q[0]) - y) ** 2; if (d < best) { best = d; spot = q; } } go(); }, () => { spot = null; go(); }); go();
}

// ---- how many are still to come: the negative binomial laws of some draws, weighted by what the season has shown so far
const lgam = (x) => { let a = 0; while (x < 8) a -= Math.log(x++); const z = 1 / (x * x); return a + (x - 0.5) * Math.log(x) - x + 0.918938533204673 + (1 / 12 - z * (1 / 360 - z / 1260)) / x; };
const nb = (n, k, m) => Math.exp(lgam(n + k) - lgam(k) - lgam(n + 1) + k * Math.log(k / (k + m)) + (n ? n * Math.log(m / (k + m)) : 0));   // a count with mean m and shape k
const BELIEF = DATA.level.map((L, i) => [L, Math.exp(DATA.alike[i])]);
function lawOf(done, left, n, most = 16) { const law = new Array(most + 1).fill(0); let sum = 0; for (const [L, k] of BELIEF) { const w = nb(n, k, Math.max(L * done, 1e-9)); sum += w; const m = ((k + n) / (k + L * done)) * L * left; for (let j = 0; j <= most; j++) law[j] += w * nb(j, k + n, Math.max(m, 1e-9)); } return law.map((v) => v / sum); }
function rest(box, alt) {
  const tools = make("div", box, "tools"), day = slider(tools, "Today is", 151, 333, 1, 243, dayWords), so = slider(tools, "Hurricanes so far", 0, 10, 1, 2, (v) => num(v, 0)); let law;
  const p = plot(box, alt, (W) => {
    const H = 270, f = frame(W, H, [-0.6, 15.6], [0, 0.6], { yticks: [], left: 34, xticks: [0, 5, 10, 15].map((v) => [v, v]), x: "hurricanes still to come this season", y: "chance, %" }), w = (f.X(1) - f.X(0)) * 0.7; let s = f.s + rows(f, W, [0, 0.2, 0.4, 0.6].map((v) => [v, num(100 * v, 0)]));
    law.forEach((v, n) => { if (n < 16) s += `<rect x="${(f.X(n) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(Math.min(v, 0.6)).toFixed(1)}" height="${(f.Y(0) - f.Y(Math.min(v, 0.6))).toFixed(1)}" fill="var(--f4)" opacity="0.8"/>`; }); return [H, s];
  });
  const out = quiet(box), at = (q) => { let c = 0, n = 0; for (; n < law.length; n++) { c += law[n]; if (c >= q) break; } return n; };
  const go = () => { day.put(); so.put(); const done = shareAt(day.value); law = lawOf(done, 1 - done, so.value); p.redraw(); say(out, "Expect ", [`${at(0.5)} more`], `, with 90 % between ${at(0.05)} and ${at(0.95)}. By this date ${pct(done)} of the hurricanes have usually come.`); }; day.input.oninput = so.input.oninput = go; go();
}

// ---- the wait for the next one
function next(box, alt) {
  const D = Object.keys(DATA.wait), name = (d) => `${+d.slice(3)} ${MONTH[+d.slice(0, 2) - 1]}`; let which = "10-01", show = false; const pick = choose(box, D.map((d) => [d, name(d)]), which, (d) => { which = d; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const q = DATA.wait[which], long = Math.max(120, Math.min(365, q.days[2] + 30)), H = 290, start = FIRSTS[+which.slice(0, 2) - 1], step = long > 200 ? 60 : 30, f = frame(W, H, [0, long], [0, 1], { yticks: [], left: 34, xticks: range(0, Math.floor(long / step) * step, step).map((v) => [v, v]), x: "days from now", y: "the next one has come, %" }), xs = range(0, Math.floor(long), 1); let s = f.s + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]));
    const n = q.came.length; let d = `M${f.X(0)} ${f.Y(0)}`; q.came.forEach((v, i) => { if (v <= long) d += `H${f.X(v).toFixed(1)}V${f.Y((i + 1) / n).toFixed(1)}`; }); s += line(d, "ink", 1.6) + line(path(xs.map(f.X), xs.map((x) => f.Y(1 - q.left[x]))), "f4", 2.6); if (q.mean < long) s += line(`M${f.X(q.mean).toFixed(1)} ${f.Y(0)}V${f.Y(1)}`, "f1", 1.6, dashed); return [H, s];
  });
  key(box, [["f4", "the law"], ["ink", `the ${SEASONS} seasons`], ["f1", "the mean wait"]]); const out = quiet(box), go = () => { p.redraw(); const q = DATA.wait[which]; say(out, "Half of the time the next one is here within ", [`${q.days[1]} days`], `. The mean is ${num(q.mean, 0)} days. In ${pct(q.none)} of the years there's none left before New Year.`); }; show = true; pick();
}

// ---- said and came
function soon(box, alt) {
  let ahead = "14", who = "season", show = false; const pick = choose(box, Object.keys(DATA.soon).map((d) => [d, `${d} days`]), ahead, (d) => { ahead = d; if (show) go(); }), other = choose(box, [["season", "With the season"], ["constant", "Constant rate"]], who, (k) => { who = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = Math.min(360, W), f = frame(W, H, [0, 1], [0, 1], { yticks: [], left: 34, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]), x: "said, %", y: "came, % of these cases" }); let s = f.s + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)])) + line(`M${f.X(0)} ${f.Y(0)}L${f.X(1)} ${f.Y(1)}`, "muted", 1.2, dashed);
    for (const [n, a, b] of DATA.soon[ahead][who]) { const e = 1.645 * Math.sqrt((a * (1 - a)) / n); s += line(`M${f.X(a).toFixed(1)} ${f.Y(clamp(a - e, 0, 1)).toFixed(1)}V${f.Y(clamp(a + e, 0, 1)).toFixed(1)}`, "muted", 7, 'opacity="0.3"') + dot(f.X(a), f.Y(b), who === "season" ? "f4" : "f1", 3 + Math.sqrt(n) / 2.4); } return [H, s];
  });
  key(box, [["muted", "where 90 % would be by chance", "band"]]); const out = quiet(box), go = () => { p.redraw(); const G = DATA.soon[ahead][who], g = G[G.length - 1]; say(out, `In the ${g[0]} cases where it was surest, it said ${pct(g[1])}, and a hurricane came in `, [pct(g[2])], "."); }; show = true; pick(); other();
}

// ---- ten seasons ahead
function decades(box, alt) {
  const WHO = [["known", "One rate"], ["seasons", "Seasons that differ"], ["recent", "The last ten only"]], HUE = ["f1", "f4", "f3"]; let k = 0, show = false; const pick = choose(box, WHO.map((w, i) => [i, w[1]]), 0, (i) => { k = i; if (show) go(); }), missed = () => DATA.decades.filter((d) => d[1] < d[2 + k][1] || d[1] > d[2 + k][2]).length;
  const p = plot(box, alt, (W) => {
    const D = DATA.decades, H = 300, f = frame(W, H, [D[0][0] - 1, D[D.length - 1][0] + 1], [20, 120], { yticks: [40, 60, 80, 100], left: 30, xticks: [1995, 2000, 2005, 2010, 2015].map((v) => [v, v]), x: "the first of the ten seasons", y: `hurricanes in ${DATA.decade} seasons` }), w = (f.X(1) - f.X(0)) * 0.6; let s = f.s;
    for (const d of D) { const [m, a, b] = d[2 + k], x = f.X(d[0]); s += `<rect x="${(x - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(b).toFixed(1)}" height="${(f.Y(a) - f.Y(b)).toFixed(1)}" fill="var(--${HUE[k]})" opacity="0.35"/>` + line(`M${(x - w / 2).toFixed(1)} ${f.Y(m).toFixed(1)}h${w.toFixed(1)}`, HUE[k], 2) + dot(x, f.Y(d[1]), "ink", 3.4); } return [H, s];
  });
  const legend = make("div", box); const out = quiet(box), go = () => { p.redraw(); legend.replaceChildren(); key(legend, [[HUE[k], "said in advance, 90 %", "band"], ["ink", "what came", "dot"]]); say(out, `Of ${DATA.decades.length} forecasts, `, [`${missed()} missed`], ". They overlap, so they're far fewer independent tests."); }; show = true; pick();
}

const FIGURES = { calendar, rest, next, soon, decades };
