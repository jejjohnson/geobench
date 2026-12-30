// ---- a rate that is off or on, and its events
function toy(box, alt) {
  const N = 180, T = DATA.toy; let seed = 5; const tools = make("div", box, "tools"), out = quiet(box), on = slider(tools, "days on, on average", 0.5, 15, 0.5, T.days_on, (v) => num(v, 1)), off = slider(tools, "days off, on average", 2, 60, 1, T.days_off, (v) => num(v, 0)), rate = slider(tools, "events a day when it's on", 0.1, 3, 0.1, T.rate, (v) => num(v, 1)); let spells, hits;
  const draw = () => { const u = dice(seed), wait = (m) => -m * Math.log(1 - u()); let t = 0, is = u() < on.value / (on.value + off.value); spells = []; hits = []; while (t < N) { const end = Math.min(N, t + wait(is ? on.value : off.value)); if (is) { spells.push([t, end]); for (let e = t + wait(1 / rate.value); e < end; e += wait(1 / rate.value)) hits.push(e); } t = end; is = !is; } };
  const p = plot(box, alt, (W) => {
    const H = 200, f = frame(W, H, [0, N], [0, 1.15], { yticks: [], top: 14, bottom: 58, left: 34, xticks: [], x: "days", y: " " }); let m = rows(f, W, [[0, "off"], [1, "on"]]) + f.s, d = `M${f.X(0)} ${f.Y(0)}`; spells.forEach(([a, b]) => { m += `<rect x="${f.X(a).toFixed(1)}" y="${f.Y(1).toFixed(1)}" width="${(f.X(b) - f.X(a)).toFixed(1)}" height="${(f.Y(0) - f.Y(1)).toFixed(1)}" fill="var(--f1)" opacity="0.2"/>`; d += `H${f.X(a).toFixed(1)}V${f.Y(1).toFixed(1)}H${f.X(b).toFixed(1)}V${f.Y(0).toFixed(1)}`; }); m += line(d + `H${f.X(N)}`, "f1", 2);
    hits.forEach((t) => { m += dot(f.X(t), H - 44, "ink", 3); }); for (const k of [0, 30, 60, 90, 120, 150]) m += text(f.X(k) + (k ? 0 : 4), H - 18, k); return [H, m];
  });
  key(box, [["f1", "the state"], ["ink", "events", "dot"]]); const go = () => { draw(); p.redraw(); const empty = spells.filter(([a, b]) => !hits.some((t) => t >= a && t < b)).length; say(out, `It was on ${spells.length} times, with `, [`${hits.length} events`], `. ${empty === 1 ? "One time" : empty + " times"} nothing came, and you'd never know.`); };
  for (const q of [on, off, rate]) q.input.oninput = () => { q.put(); go(); }; button(tools, "Another draw", () => { seed++; go(); }); go();
}

// ---- some weeks: the chance that it was on, and the hidden rate of 17.1
function states(box, alt) {
  let i = DATA.weeks.length - 1, show = false, spot = null, f; const pick = choose(box, DATA.weeks.map((w, n) => [n, w.name]), i, (n) => { i = n; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const w = DATA.weeks[i], n = w.rain.length, H = 310, cut = 92; f = frame(W, H, [0, n], [0, 1], { yticks: [], top: cut + 24, left: 34, xticks: [], x: " ", y: "rain, mm" }); const [bars, wide] = rainBars(w, f, W, cut), xs = w.rain.map((_, d) => f.X(d) + wide / 2);
    let s = text(0, cut + 14, "chance, %", "start") + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)])) + f.s + bars + monthTicks(w, f, W, H) + w.on.map((v, d) => `<rect x="${(xs[d] - wide / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${wide.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f1)" opacity="0.45"/>`).join("") + line(path(xs, w.gp.map(f.Y)), "f4", 1.8);
    if (spot !== null) s += line(`M${xs[spot].toFixed(1)} ${H - f.B}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  key(box, [["ink", "rain"], ["f1", "it was on"], ["f4", "a wet day, from the curve of 17.1"]]); const out = quiet(box), go = () => { p.redraw(); const w = DATA.weeks[i]; if (spot === null) say(out, [`${w.rain.filter((v) => v >= DATA.wet).length} wet days`], " in these weeks. Touch the plot to read one."); else say(out, `${dayWords(dateOf(w.start, spot))}: ${w.rain[spot] === null ? "no data" : num(w.rain[spot], 1) + " mm"}. It was on with a chance of `, [pct(w.on[spot])], "."); };
  hover(p.svg, (x) => { spot = clamp(Math.floor(f.back(x)), 0, DATA.weeks[i].rain.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- the chance of a wet day after so many dry ones: what came, and three stories
const STORY = { season: ["Season", "f3", "the season"], hawkes: ["Rain before", "f4", "the Hawkes process"], cox: ["Hidden curve", "f2", "the hidden curve"], regimes: ["Regimes", "f1", "the regimes"] };
function dry(box, alt) {
  const G = DATA.groups; let m = "regimes", spot = 0, show = false, f; const pick = choose(box, Object.entries(STORY).map(([k, v]) => [k, v[0]]), m, (k) => { m = k; if (show) go(); }), names = DATA.dry.map(([a, b]) => (a === b ? `${a}` : b > 99 ? `${a}+` : `${a}–${b}`));
  const p = plot(box, alt, (W) => {
    const H = 270, top = 0.27; f = frame(W, H, [-0.5, G.length - 0.5], [0, top], { yticks: [], top: 26, left: 34, xticks: names.map((v, k) => [k, v]), x: "days since the last wet day", y: "chance of a wet day, %" }); const xs = G.map((_, k) => f.X(k)); let s = rows(f, W, [0, 0.05, 0.1, 0.15, 0.2].map((v) => [v, num(100 * v, 0)])) + f.s + line(path(xs, G.map((g) => f.Y(g[m]))), STORY[m][1], 2.2) + G.map((g, k) => dot(xs[k], f.Y(g[m]), STORY[m][1], 3.5)).join("");
    G.forEach((g, k) => { s += line(`M${xs[k].toFixed(1)} ${f.Y(Math.max(0, g.came - 1.645 * g.error)).toFixed(1)}V${f.Y(Math.min(top, g.came + 1.645 * g.error)).toFixed(1)}`, "ink", 1.6) + dot(xs[k], f.Y(g.came), "ink", k === spot ? 6 : 4); }); return [H, s];
  });
  key(box, [["ink", "what came, 1990 to 2024", "dot"], ...Object.values(STORY).map(([w, c]) => [c, w.toLowerCase()])]); const out = quiet(box), go = () => { p.redraw(); const g = G[spot]; say(out, `${names[spot]} ${names[spot] === "1" ? "day" : "days"} after the last wet day, `, [pct(g.came, 1)], ` of the days were wet. ${STORY[m][2][0].toUpperCase() + STORY[m][2].slice(1)} said ${pct(g[m], 1)}.`); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)), 0, G.length - 1); go(); }, () => {}); show = true; pick();
}

const FIGURES = { toy, states, dry };
