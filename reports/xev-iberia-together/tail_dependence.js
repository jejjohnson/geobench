// ---- tutorial 14.1: how often two stations are extreme on the same day
const T = { heat: unpack(DATA.ranks.heat, Int16Array), rain: unpack(DATA.ranks.rain, Int16Array) }, CLASSES = classWords(DATA.bins);
const MEASURES = [["too", "The other one too"], ["chi", "χ(q)"], ["bar", "χ̄(q)"]];

// ---- the days of two stations, by rank
function cloud(box, alt) {
  let kind = "heat", p = 0; const showKind = choose(box, KINDS, kind, (v) => { kind = v; go(); }), showPair = choose(box, DATA.shown.map((s, i) => [i, `${s.a} and ${s.b}`]), p, (v) => { p = +v; go(); }), tools = make("div", box, "tools");
  const LV = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99], l = slider(tools, "Level: hotter or wetter than", 0, LV.length - 1, 1, 5, (v) => `${num(100 * LV[v], 0)} % of the days`); let pts;
  const load = () => { const s = DATA.shown[p], M = DATA.columns.length, X = T[kind], n = X.length / M; pts = []; for (let d = 0; d < n; d++) { const a = X[d * M + s.i], b = X[d * M + s.j]; if (a > 0 && b > 0) pts.push([a / 10000, b / 10000]); } };
  const g = plot(box, alt, (W) => {
    const size = Math.min(W, 460), s = DATA.shown[p], q = LV[l.value], f = board(size, size, [0, 1], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: percentTicks.map((v) => [v, num(100 * v, 0)]), x: `${s.a}, share of its days below`, y: `${s.b}, share of its days below` }); let d = "", e = "";
    for (const [a, b] of pts) { const m = `M${f.X(a).toFixed(1)} ${f.Y(b).toFixed(1)}h0`; if (a > q && b > q) e += m; else d += m; }
    return [size, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="2" stroke-linecap="round" opacity="0.35"/><path d="${e}" stroke="var(--f1)" stroke-width="3.2" stroke-linecap="round"/>` + `<path d="M${f.X(q)} ${f.Y(0)}V${f.Y(1)}M${f.X(0)} ${f.Y(q)}H${f.X(1)}" stroke="var(--ink)" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["muted", "a day", "dot"], ["f1", "a day above the level at both", "dot"]]);
  const go = () => { load(); l.put(); g.redraw(); const q = LV[l.value], s = DATA.shown[p], one = pts.filter((v) => v[0] > q).length, two = pts.filter((v) => v[1] > q).length, both = pts.filter((v) => v[0] > q && v[1] > q).length; say(out, `${s.a} passes the level on ${count(one)} days, and on ${count(both)} of them so does ${s.b}, ${num(s.away, 0)} km away: `, [per100((2 * both) / (one + two))], `. By chance it would be ${num(100 * (1 - q), 0)} %.`); };
  l.input.oninput = go; showKind(); showPair(); go();
}

// ---- the measures against the level
function curves(box, alt) {
  let kind = "heat", m = "too", k = DATA.levels.indexOf(0.99), f; const xs = DATA.levels.map(oddsAxis), showKind = choose(box, KINDS, kind, (v) => { kind = v; go(); }), showM = choose(box, MEASURES, m, (v) => { m = v; go(); });
  const p = plot(box, alt, (W) => { const c = DATA[kind][m], H = 320; f = board(W, H, [xs[0], xs.at(-1)], [0, 1], { yticks: percentTicks, ytext: (v) => (m === "too" ? num(100 * v, 0) : num(v, 1)), xticks: levelTicks(DATA.levels[0], DATA.levels.at(-1)), x: "level: passed on 1 day in …", y: m === "too" ? "chance that the other station passes it too, %" : MEASURES.find((q) => q[0] === m)[1] });
    let s = f.s; if (m === "too") s += line(path(xs.map(f.X), DATA.levels.map((q) => f.Y(1 - q))), "ink", 1.6, 'stroke-dasharray="4 3"'); CLASSES.forEach((_, i) => { const rows = c.value[i].map((v, j) => [v, ...c.range[i][j]]); s += inBox(`tc${i}`, f, W, H, band(f, xs, rows, HUES[i], 0.16) + middle(f, xs, rows, HUES[i])); }); return [H, s + upright(f, H, f.X(xs[k]), "muted")]; });
  const out = quiet(box); key(box, [...CLASSES.map((w, i) => [HUES[i], w]), ["ink", "by chance (dashed)"]]);
  const go = () => { p.redraw(); const v = DATA[kind][m].value.map((r) => (m === "too" ? num(100 * r[k], 0) : num(r[k], 2))); say(out, `On the days that come once in ${num(1 / (1 - DATA.levels[k]), 0)}: `, [v.join(", ") + (m === "too" ? " %" : "")], ", from the closest pairs to the furthest."); };
  const move = (i) => { k = clamp(i, 0, xs.length - 1); go(); }; hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(k + d)); showKind(); showM(); go();
}

// ---- the map as one station sees it
function from(box, alt) {
  let kind = "heat", s = one(DATA.start); const show = choose(box, KINDS, kind, (v) => { kind = v; go(); }), at = (i) => (i === s ? 1 : DATA[kind].map[pairOf(i, s)]);
  const map = stationMap(box, alt, (i) => ({ colour: mix("f1", at(i) / 0.8), picked: i === s }));
  const out = quiet(box); key(box, [["f1", "80 % or more", "dot"], ["panel", "never", "dot"]]);
  const go = () => { map.redraw(); const o = NAMES.map((_, i) => i).filter((i) => i !== s).sort((a, b) => at(b) - at(a)); say(out, `When ${NAMES[s]} has one of its 5 % ${kind === "heat" ? "hottest" : "wettest"} days, so do `, [`${NAMES[o[0]]} (${per100(at(o[0]))})`], `, ${NAMES[o[1]]} (${per100(at(o[1]))}) and, at the other end, ${NAMES[o.at(-1)]} (${per100(at(o.at(-1)))}).`); };
  map.pick((i) => { s = i; go(); }); show(); go();
}
const pairOf = (i, j) => { const [a, b] = i < j ? [i, j] : [j, i]; return a * S - (a * (a + 1)) / 2 + b - a - 1; };

// ---- the trap: a season and a trend in common
function trap(box, alt) {
  let c = 5; const xs = DATA.levels.map(oddsAxis), WAYS = [["year", "all days of the year, as they are", "f1"], ["summer", "summer days, as they are", "f2"], ["clean", "summer days without season and trend", "f4"]], rows = (k) => (k === "clean" ? DATA.heat.too.value : DATA.trap[k])[c], show = choose(box, CLASSES.map((w, i) => [i, w]).filter(([i]) => i % 2), c, (v) => { c = +v; go(); });
  const p = plot(box, alt, (W) => { const H = 290, f = board(W, H, [xs[0], xs.at(-1)], [0, 1], { yticks: percentTicks, ytext: inPercent, xticks: levelTicks(DATA.levels[0], DATA.levels.at(-1)), x: "level: passed on 1 day in …", y: "chance that the other station passes it too, %" }); return [H, f.s + line(path(xs.map(f.X), DATA.levels.map((q) => f.Y(1 - q))), "ink", 1.6, 'stroke-dasharray="4 3"') + WAYS.map(([k, , h]) => line(path(xs.map(f.X), rows(k).map(f.Y)), h, 2.6)).join("")]; });
  const out = quiet(box); key(box, [...WAYS.map(([, w, h]) => [h, w]), ["ink", "by chance (dashed)"]]);
  const go = () => { p.redraw(); const k = DATA.levels.indexOf(0.9); say(out, `Two stations ${CLASSES[c]} apart, 1 day in 10: `, [per100(rows("year")[k])], ` with all days of the year, ${per100(rows("summer")[k])} with summer days, and ${per100(rows("clean")[k])} once the season and the trend are gone.`); }; show(); go();
}

const FIGURES = { cloud, curves, from, trap };
