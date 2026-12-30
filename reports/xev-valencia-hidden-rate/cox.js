const MODEL = { season: ["Season only", "f3", "the season"], hawkes: ["Rain before", "f4", "the Hawkes process"], cox: ["Hidden rate", "f1", "the hidden rate"] };

// ---- a hidden rate and its events
function toy(box, alt) {
  const N = 180, T = DATA.toy; let seed = 3; const tools = make("div", box, "tools"), out = quiet(box);
  const s = slider(tools, "spread of the log-rate, s", 0, 2, 0.1, T.spread, (v) => num(v, 1)), l = slider(tools, "memory ℓ, days", 1, 60, 1, T.memory, (v) => num(v, 0)); let g, hits;
  const draw = () => { const z = normals(seed), u = dice(seed + 99), keep = Math.exp(-1 / l.value), fresh = Math.sqrt(1 - keep * keep); g = [z()]; for (let d = 1; d < N; d++) g.push(keep * g[d - 1] + fresh * z()); hits = g.map((v) => { const r = T.rate * Math.exp(s.value * v - s.value ** 2 / 2); let k = 0, p = Math.exp(-r), c = p; const x = u(); while (x > c && k < 9) { k++; p *= r / k; c += p; } return k; }); };
  const p = plot(box, alt, (W) => {
    const H = 270, rate = g.map((v) => T.rate * Math.exp(s.value * v - s.value ** 2 / 2)), top = 1.2, f = frame(W, H, [0, N], [0, top], { yticks: [0, 0.5, 1], digits: 1, top: 26, bottom: 62, left: 30, xticks: [], x: "days", y: "events a day" }); let m = f.s; const xs = rate.map((_, d) => f.X(d));
    m += `<clipPath id="toy${W}"><rect x="${f.L}" y="${f.T - 4}" width="${W - f.L - f.R}" height="${H - f.T - f.B + 4}"/></clipPath><g clip-path="url(#toy${W})">` + fill(area(xs, xs.map(() => f.Y(0)), rate.map(f.Y)), "f1", 0.18) + line(path(xs, rate.map(f.Y)), "f1", 2.2) + line(`M${f.L} ${f.Y(T.rate).toFixed(1)}H${W - f.R}`, "f3", 1.8, 'stroke-dasharray="5 4"') + "</g>";
    hits.forEach((k, d) => { for (let i = 0; i < k; i++) m += dot(f.X(d), H - f.B + 11 + 8 * i, "ink", 3); }); for (const d of [0, 30, 60, 90, 120, 150]) m += text(f.X(d) + (d ? 0 : 4), H - 18, d); return [H, m];
  });
  key(box, [["f1", "the hidden rate"], ["f3", "its mean"], ["ink", "events", "dot"]]);
  const go = () => { draw(); p.redraw(); const D = 30; let more = 0; for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) more += T.rate * T.rate * (Math.exp(s.value ** 2 * Math.exp(-Math.abs(a - b) / l.value)) - 1); say(out, `Here are ${hits.reduce((a, b) => a + b, 0)} events in half a year. In many such records the count of a month has a variance of `, [`${num(1 + more / (T.rate * D), 1)} times`], " its mean."); };
  for (const q of [s, l]) q.input.oninput = () => { q.put(); go(); }; button(tools, "Another draw", () => { seed++; go(); }); go();
}

// ---- a measure of bunching against a time, for the record and what three models make
function against(box, alt, o) {
  let m = "season", i = o.at, show = false, f; const pick = choose(box, Object.entries(MODEL).map(([k, v]) => [k, v[0]]), m, (k) => { m = k; if (show) go(); }), lg = o.log ? Math.log10 : (v) => v;
  const p = plot(box, alt, (W) => {
    const H = 280, R = DATA.looks; f = frame(W, H, [lg(o.xs[0]), lg(o.xs.at(-1))], [o.from, o.top], { yticks: o.yticks, digits: o.digits, top: 28, left: 30, xticks: o.xticks.map((v) => [lg(v), v]), x: o.x, y: o.y }); const xs = o.xs.map((v) => f.X(lg(v))), hue = MODEL[m][1], cap = (v) => f.Y(clamp(v, o.from, o.top)); let s = f.s + line(`M${f.L} ${f.Y(1).toFixed(1)}H${W - f.R}`, "muted", 1.2, 'stroke-dasharray="4 4"');
    s += fill(area(xs, R[m][o.what].map((r) => cap(r[1])), R[m][o.what].map((r) => cap(r[2]))), hue, 0.22) + line(path(xs, R[m][o.what].map((r) => cap(r[0]))), hue, 2.2); R.record[o.what].forEach((r, n) => { s += dot(xs[n], cap(r[0]), "ink", n === i ? 5.5 : 3.6); }); return [H, s];
  });
  key(box, [["ink", "the record", "dot"], ["muted", "no bunching"]]); const out = quiet(box), go = () => { p.redraw(); const r = DATA.looks[m][o.what][i], c = DATA.looks.record[o.what][i][0]; say(out, o.words(o.xs[i]), [num(c, o.say)], `. ${MODEL[m][2][0].toUpperCase() + MODEL[m][2].slice(1)} makes ${num(r[0], o.say)} (${num(r[1], o.say)} to ${num(r[2], o.say)}).`); };
  hover(p.svg, (x) => { const v = f.back(x); i = o.xs.reduce((a, d, n) => (Math.abs(lg(d) - v) < Math.abs(lg(o.xs[a]) - v) ? n : a), 0); go(); }, () => {}); show = true; pick();
}
const spread = (box, alt) => against(box, alt, { what: "spread", xs: DATA.windows, log: true, at: 8, from: 0.8, top: 2.2, yticks: [1, 1.5, 2], digits: 1, say: 2, xticks: [1, 3, 7, 30, 91, 365], x: "length of the window, days", y: "variance of the counts over their mean", words: (d) => (d === 1 ? "On single days the record has " : `In windows of ${d} days the record has `) });
const again = (box, alt) => against(box, alt, { what: "again", xs: DATA.lags, at: 0, from: 0, top: 7, yticks: [0, 2, 4, 6], digits: 0, say: 1, xticks: [1, 3, 5, 7, 10, 14], x: "days after a wet day", y: "times the season's chance", words: (d) => `${d === 1 ? "One day" : d + " days"} after a wet day another one comes more often than the season says, by a factor of ` });

// ---- some weeks, and the chance of rain that the model sees behind them
function hidden(box, alt) {
  let i = DATA.weeks.length - 1, show = false, spot = null, f; const pick = choose(box, DATA.weeks.map((w, n) => [n, w.name]), i, (n) => { i = n; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const w = DATA.weeks[i], n = w.rain.length, H = 330, cut = 92; f = frame(W, H, [0, n], [0, 1], { yticks: [], top: cut + 24, left: 34, xticks: [], x: " ", y: "rain, mm" }); const [bars, wide] = rainBars(w, f, W, cut), xs = w.rain.map((_, d) => f.X(d) + wide / 2);
    let s = text(0, cut + 14, "chance of a wet day, %", "start") + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)])) + f.s + bars + monthTicks(w, f, W, H) + fill(area(xs, w.low.map(f.Y), w.high.map(f.Y)), "f1", 0.2) + line(path(xs, w.middle.map(f.Y)), "f1", 2.2) + line(path(xs, w.season.map(f.Y)), "f3", 2, 'stroke-dasharray="5 4"');
    if (spot !== null) s += line(`M${xs[spot].toFixed(1)} ${H - f.B}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  key(box, [["ink", "rain"], ["f1", "the hidden chance, with its 90 % range"], ["f3", "the season"]]); const out = quiet(box), go = () => { p.redraw(); const w = DATA.weeks[i]; if (spot === null) say(out, [`${w.rain.filter((v) => v >= DATA.wet).length} wet days`], " in these weeks. Touch the plot to read one."); else say(out, `${dayWords(dateOf(w.start, spot))}: ${w.rain[spot] === null ? "no data" : num(w.rain[spot], 1) + " mm"}. The hidden chance is `, [pct(w.middle[spot])], ` (${num(100 * w.low[spot], 0)} to ${num(100 * w.high[spot], 0)}), and the season says ${pct(w.season[spot])}.`); };
  hover(p.svg, (x) => { spot = clamp(Math.floor(f.back(x)), 0, DATA.weeks[i].rain.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

const FIGURES = { toy, spread, again, hidden };
