// ---- tutorial 14.3: yearly maxima as the tops of shared storms
const CLASSES = classWords(DATA.bins), SPAN = DATA.span, MODELS = { brown_resnick: ["Brown–Resnick", "f1"], gaussian: ["Gaussian copula", "f4"], schlather: ["Schlather", "f3"] };
const TOPS = { heat: ["Hottest days", "°C above the season"], rain: ["Wettest days", "mm"] };

// ---- the record: every wet day, and the wettest of each year, at two stations
function record(box, alt) {
  const D = DATA.record, days = D.map((s) => ({ t: unpack(s.day, Uint16Array), v: unpack(s.rain, Int16Array) })), when = (d) => FIRST + (d + 0.5) / 365.25; let year = D[0].best, plots, f;
  const day = (d) => { const t = new Date(Date.UTC(FIRST, 0, 1 + d)); return `${t.getUTCDate()} ${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][t.getUTCMonth()]}`; };
  const same = (t) => D[0].top[t] >= 0 && D[1].top[t] >= 0 && Math.abs(D[0].when[t] - D[1].when[t]) <= 1, high = Math.max(...D.flatMap((s) => s.top)) * 1.06;
  plots = D.map((s, n) => plot(box, n ? `The same at ${s.name}` : alt, (W) => { const H = 225, g = frame(W, H, [FIRST - 1, FIRST + SPAN + 0.5], [0, high], { yticks: range(0, 400, 100), xticks: yearAxis(FIRST, FIRST + SPAN - 1, W), x: "year", y: `rain of a day at ${s.name}, mm` }); f = g; let d = "", tops = ""; days[n].t.forEach((q, k) => { d += `M${g.X(when(q)).toFixed(1)} ${g.Y(days[n].v[k] / 10).toFixed(1)}h0`; }); s.top.forEach((v, t) => { if (v >= 0) tops += dot(g.X(when(s.when[t])), g.Y(v), same(t) ? "f1" : "ink", FIRST + t === year ? 6 : 3.2); }); return [H, g.s + `<path d="${d}" stroke="var(--muted)" stroke-width="2.2" stroke-linecap="round" opacity="0.4"/>` + tops]; }));
  const out = quiet(box); key(box, [["muted", "a wet day", "dot"], ["ink", "the wettest day of the year", "dot"], ["f1", "the same storm at both stations", "dot"]]);
  const go = () => { plots.forEach((p) => p.redraw()); const t = year - FIRST, n = D[0].top.filter((_, k) => D[0].top[k] >= 0 && D[1].top[k] >= 0).length, k = D[0].top.filter((_, q) => same(q)).length, words = (s) => (s.top[t] < 0 ? `${s.name} has no whole year` : `${num(s.top[t], 0)} mm at ${s.name} on ${day(s.when[t])}`); say(out, [`${year}: `], `${words(D[0])}, ${words(D[1])}. It was the same storm in `, [`${k} of ${n}`], " years."); };
  const move = (y) => { year = clamp(y, FIRST, FIRST + SPAN - 1); go(); }; plots.forEach((p) => { hover(p.svg, (x) => move(Math.floor(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); }); go();
}

// ---- storms along a line, and the highest of them at each place
function storms(box, alt) {
  const X = DATA.storms.x, L = X.at(-1); let y = 0, n = 1; const tools = make("div", box, "tools"), M = DATA.storms.heights[0].length;
  button(tools, "Next storm", () => { n = Math.min(n + 1, M); go(); }); button(tools, "All of the year", () => { n = M; go(); }); button(tools, "Another year", () => { y = (y + 1) % DATA.storms.heights.length; n = 1; go(); });
  const lg = (v) => Math.log(Math.max(v, 1e-6)), p = plot(box, alt, (W) => { const H = 280, st = DATA.storms.heights[y], top = Math.max(...st.flat()) * 1.5, f = frame(W, H, [0, L], [lg(0.05), lg(top)], { yticks: [], xticks: range(0, L, L / 3).map((v) => [v, num(v, 0)]), x: "place along a line, km", y: "height, in units of a middling year, log scale" }); let s = f.s; for (const v of [0.1, 1, 10, 100]) if (v < top) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lg(v))}" y2="${f.Y(lg(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(lg(v)) + 4, String(v), "end"); let g = ""; for (let k = 0; k < n; k++) g += line(path(X.map(f.X), st[k].map((v) => f.Y(lg(v)))), k === n - 1 && n < M ? "f1" : "f4", k === n - 1 && n < M ? 2 : 1.2, 'opacity="0.75"'); const best = X.map((_, i) => Math.max(...st.slice(0, n).map((q) => q[i]))); return [H, s + inBox("st", f, W, H, g + line(path(X.map(f.X), best.map((v) => f.Y(lg(v)))), "ink", 2.8))]; });
  const out = quiet(box); key(box, [["f1", "the newest storm"], ["f4", "storms before it"], ["ink", "the year's maximum"]]);
  const go = () => { p.redraw(); const st = DATA.storms.heights[y].slice(0, n), who = X.map((_, i) => st.reduce((b, q, k) => (q[i] > st[b][i] ? k : b), 0)), used = new Set(who).size, last = who.filter((k) => k === n - 1).length; say(out, n === 1 ? "One storm, so far. It makes the maximum everywhere." : n < M ? `Storm ${n} is on top along ${num((100 * last) / X.length, 0)} % of the line.` : `Of these ${M} storms, `, n === M && n > 1 ? [`${used} make the maximum somewhere`] : "", n === M && n > 1 ? "." : ""); }; go();
}

// ---- how many independent stations two are worth
function theta(box, alt) {
  let kind = "rain", h = 60, f; const xs = DATA.line.filter((v) => v <= 800), show = choose(box, KINDS.map(([k]) => [k, TOPS[k][0]]), kind, (v) => { kind = v; go(); });
  const p = plot(box, alt, (W) => { const H = 310, D = DATA[kind]; f = frame(W, H, [0, 800], [1, 2.2], { yticks: [1, 1.2, 1.4, 1.6, 1.8, 2], digits: 1, xticks: range(0, 800, 200).map((v) => [v, String(v)]), x: "distance between the two stations, km", y: "extremal coefficient θ" }); let d = ""; DATA.away.forEach((a, n) => { if (a <= 800 && D.theta[n] > 0 && D.theta[n] < 2.2) d += `M${f.X(a).toFixed(1)} ${f.Y(D.theta[n]).toFixed(1)}h0`; }); const rows = (m) => xs.map((_, i) => [D[m].theta[i], ...D[m].theta_range[i]]); return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="3" stroke-linecap="round" opacity="0.3"/>` + ["schlather", "brown_resnick"].map((m) => band(f, xs, rows(m), MODELS[m][1], 0.2) + middle(f, xs, rows(m), MODELS[m][1], 2.6)).join("") + upright(f, H, f.X(h), "muted")]; });
  const out = quiet(box); key(box, [["muted", "a pair of stations, by itself", "dot"], ["f1", "Brown–Resnick"], ["f3", "Schlather"]]);
  const go = () => { p.redraw(); const i = nearest(xs, h), v = DATA[kind].brown_resnick.theta[i]; say(out, `${num(xs[i], 0)} km apart, two stations are worth `, [num(v, 2)], ` independent ones with Brown–Resnick, and ${num(DATA[kind].schlather.theta[i], 2)} with Schlather.`); }; const move = (i) => { h = xs[clamp(i, 0, xs.length - 1)]; go(); }; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(nearest(xs, h) + d)); show(); go();
}

// ---- the test: rarer and rarer years
function rarer(box, alt) {
  let kind = "heat", c = 1; const Q = DATA.quantiles, xs = Q.map(oddsAxis), T = Q.map((q) => [oddsAxis(q), num(1 / (1 - q), q === 0.6 || q === 0.7 ? 1 : 0)]), showK = choose(box, KINDS.map(([k]) => [k, TOPS[k][0]]), kind, (v) => { kind = v; go(); }), showC = choose(box, CLASSES.map((w, i) => [i, w]), c, (v) => { c = +v; go(); });
  const p = plot(box, alt, (W) => { const H = 310, D = DATA[kind], f = board(W, H, [xs[0], xs.at(-1)], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: T.filter((_, i) => i !== 1), x: "height: passed in 1 year in …", y: "chance that the other station passes its own too, %" }); return [H, f.s + ["gaussian", "brown_resnick"].map((m) => { const rows = Q.map((_, i) => [D[`made_${m}`].share[c][i], ...D[`made_${m}`].range[c][i]]); return band(f, xs, rows, MODELS[m][1], 0.2) + middle(f, xs, rows, MODELS[m][1]); }).join("") + Q.map((_, i) => dot(f.X(xs[i]), f.Y(D.share[c][i]), "ink", 4.5)).join("")]; });
  const out = quiet(box); key(box, [["ink", "the record", "dot"], ["f1", "made-up networks, Brown–Resnick"], ["f4", "made-up networks, Gaussian"]]);
  const go = () => { p.redraw(); const D = DATA[kind], i = Q.indexOf(0.9); say(out, `${CLASSES[c]}, 1 year in 10: the record says `, [per100(D.share[c][i])], `. Networks from Brown–Resnick give ${per100(D.made_brown_resnick.share[c][i])}, and Gaussian ones ${per100(D.made_gaussian.share[c][i])}.`); }; showK(); showC(); go();
}

// ---- all of Spain in one year
function region(box, alt) {
  let kind = "rain", t = DATA.rare.indexOf(100); const showK = choose(box, KINDS.map(([k]) => [k, TOPS[k][0]]), kind, (v) => { kind = v; go(); }), showT = choose(box, DATA.rare.map((v, i) => [i, `${v}-year height`]), t, (v) => { t = +v; go(); });
  const p = plot(box, alt, (W) => { const M = DATA.crowd, D = DATA[kind], H = 40 + M.length * 46, L = 92, X = (v) => L + v * (W - L - 40); let s = text(0, 11, "share of the years, %", "start"); M.forEach((m, i) => { const y = 22 + i * 46; s += text(L - 8, y + 19, m === 1 ? "any station" : `${m} or more`, "end"); ["brown_resnick", "gaussian"].forEach((q, h) => { const v = D[`made_${q}`].most[t][i]; s += `<rect x="${L}" y="${y + h * 16}" width="${(X(v) - L).toFixed(1)}" height="14" fill="var(--${MODELS[q][1]})" opacity="0.85"/>` + text(X(v) + 4, y + h * 16 + 11, v < 0.0005 ? "less than 0.1" : 100 * v < 0.95 ? num(100 * v, 1) : num(100 * v, 0), "start"); }); }); return [H, s]; });
  const out = quiet(box); key(box, [["f1", "Brown–Resnick", "band"], ["f4", "Gaussian copula", "band"]]);
  const go = () => { p.redraw(); const D = DATA[kind], q = DATA.crowd.indexOf(10); say(out, `Ten or more of the ${S} stations above their ${DATA.rare[t]}-year height in one year: `, [`${num(100 * D.made_brown_resnick.most[t][q], 1)} % of the years`], ` with Brown–Resnick, ${num(100 * D.made_gaussian.most[t][q], 1)} % with the Gaussian copula. For the chance that nobody passes it, all stations are worth ${num(D.made_brown_resnick.worth[t], 0)} and ${num(D.made_gaussian.worth[t], 0)} independent ones.`); }; showK(); showT(); go();
}

const FIGURES = { record, storms, theta, rarer, region };
