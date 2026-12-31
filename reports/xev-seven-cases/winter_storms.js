// ---- tutorial 24.4: gales in the North Sea and the NAO
const ms = (v, d = 1) => `${num(v, d)} m/s`, STATES = { "-1": ["f4", "NAO −1"], "+0": ["f3", "NAO 0"], "+1": ["f1", "NAO +1"], unknown: ["ink", "NAO not known"] }, table = (k) => (k === "unknown" ? DATA.unknown : DATA.states[k]);
const stamp = (t) => { const [d, h] = t.split(" "), [y, m, a] = d.split("-"); return `${+a} ${MONTHS[m - 1]} ${y}, ${h}:00`; };

// ---- each gale, with the sign of the NAO of its month
function gales(box, alt) {
  const T = DATA.time.map((t) => +t.slice(0, 4) + (+t.slice(5, 7) - 1) / 12 + +t.slice(8, 10) / 366); let i = DATA.time.findIndex((t) => t.startsWith("1953-02-01")), f; if (i < 0) i = 0;
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [1950, 2025], [17, 28.5], { yticks: [18, 20, 22, 24, 26, 28], xticks: yearAxis(1950, 2025, W), x: "year", y: "strongest hour of the storm, m/s" }); return [H, f.s + T.map((x, n) => `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(DATA.speed[n]).toFixed(1)}" r="${n === i ? 6.5 : 3.4}" style="fill:${twoWays(clamp(DATA.nao[n] / 2, -1, 1))}" stroke="var(--${n === i ? "ink" : "muted"})" stroke-width="${n === i ? 2 : 0.7}"/>`).join("")]; });
  key(box, [["f1", "in a month with a positive NAO", "dot"], ["f4", "a negative one", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const rank = DATA.speed.filter((v) => v > DATA.speed[i]).length + 1; say(out, `${stamp(DATA.time[i])}: `, [ms(DATA.speed[i])], `, number ${rank} of ${T.length}. The NAO of the month was ${signed(DATA.nao[i])}.`); };
  hover(p.svg, (x, y) => { i = T.reduce((b, t, n) => (Math.hypot(f.X(t) - x, f.Y(DATA.speed[n]) - y) < Math.hypot(f.X(T[b]) - x, f.Y(DATA.speed[b]) - y) ? n : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, T.length - 1); go(); }); go();
}

// ---- months in groups of the NAO: gales, and lows that pass
function months(box, alt) {
  let k = "count", g = 0, f; const cuts = [-9, -1.5, -0.5, 0.5, 1.5, 9], names = ["below −1.5", "−1.5 to −0.5", "−0.5 to 0.5", "0.5 to 1.5", "above 1.5"], show = choose(box, [["count", "Gales"], ["lows", "Lows that pass"]], k, (v) => { k = v; go(); });
  const groups = () => names.map((_, i) => { const v = DATA[k].filter((_, n) => DATA.month_nao[n] >= cuts[i] && DATA.month_nao[n] < cuts[i + 1]), mean = v.reduce((a, b) => a + b, 0) / v.length; return { n: v.length, mean, se: Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1) / v.length) }; });
  const p = plot(box, alt, (W) => { const H = 240, G = groups(); f = frame(W, H, [-0.5, 4.5], [0, k === "count" ? 3.5 : 5], { yticks: k === "count" ? [0, 1, 2, 3] : [0, 1, 2, 3, 4, 5], xticks: ["< −1.5", "−1", "0", "1", "> 1.5"].map((w, i) => [i, w]), x: "NAO of the month", y: k === "count" ? "gales in a month" : "lows that pass in a month" }); const w = f.X(1) - f.X(0); return [H, f.s + G.map((q, i) => bar(f, f.X(i) - w * 0.38, w * 0.76, q.mean, k === "count" ? "f1" : "f4", i === g ? 1 : 0.55) + `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${f.Y(q.mean - 1.64 * q.se)}" y2="${f.Y(q.mean + 1.64 * q.se)}" stroke="var(--ink)" stroke-width="1.6"/>`).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const q = groups()[g]; say(out, `${q.n} months with an NAO ${names[g].includes("to") ? "of " : ""}${names[g]}: `, [`${num(q.mean, 1)} ${k === "count" ? "gales" : "lows"}`], " a month. The black lines are 90 % ranges."); }; hover(p.svg, (x) => { g = clamp(Math.round(f.back(x)), 0, 4); go(); }, () => {}); arrows(p.svg, (d) => { g = clamp(g + d, 0, 4); go(); }); show();
}

// ---- three effects, side by side
function effects(box, alt) {
  const E = DATA.effect, L = DATA.lines, o = { low: 0.9, high: 2, ticks: [1, 1.25, 1.5, 1.75, 2].map((v) => [v, `× ${num(v, 2)}`]), words: "for one unit more of the NAO", mark: () => 1 }; rows(box, alt, () => [["Lows that pass within 400 km", E.lows, "f4"], ["Gales, 17.2 m/s and more", E.number, "f1"], ["How far a gale goes above the line", E.size, "f1"], ...Object.entries(L).map(([v, q]) => [`Winds of ${v} m/s and more`, q, "muted"])], o); const out = quiet(box); say(out, "One unit of the NAO multiplies the number of gales by ", [num(E.number[0], 2)], ` (${num(E.number[1], 2)} to ${num(E.number[2], 2)}), and leaves the number of lows as it is.`);
}

// ---- return periods for a winter with a given NAO
function curves(box, alt) {
  const Z = DATA.speeds; let k = "+1", i = nearest(Z, DATA.event.speed), f; const show = choose(box, Object.entries(STATES).map(([n, [, w]]) => [n, w]), k, (v) => { k = v; go(); }), inv = (q) => q.map((v) => clamp(lg(1 / v), -1.2, 3));
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [17.5, 28], [-1.2, 3], { yticks: [], left: 42, xticks: [18, 20, 22, 24, 26, 28].map((v) => [v, v]), x: "strongest hour, m/s", y: "once in … winters" }); let s = f.s + [[-1, "0.1"], ...powers(0, 3)].map(([v, t]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, t, "end")).join(""); s += band(f, Z, table(k).curve.map(inv), STATES[k][0], 0.2); s += Object.entries(STATES).map(([n, [c]]) => middle(f, Z, table(n).curve.map(inv), c, n === k ? 2.8 : 1.3)).join("") + upright(f, H, f.X(DATA.event.speed)) + dot(f.X(Z[i]), f.Y(inv(table(k).curve[i])[0]), STATES[k][0], 5.5); return [H, s]; });
  key(box, [...Object.values(STATES), ["ink", "dashed: the flood storm of 1953"]]); const out = quiet(box), go = () => { p.redraw(); const event = i === nearest(Z, DATA.event.speed), e = table(k).event, q = event ? [e[0], e[2], e[1]] : table(k).curve[i].map((v) => 1 / v); say(out, `${STATES[k][1]}: ${ms(event ? DATA.event.speed : Z[i])} or more comes once in `, [`${long(q[0])} winters`], ` (${long(q[2])} to ${long(q[1])}).`); };
  hover(p.svg, (x) => { i = nearest(Z, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Z.length - 1); go(); }); show();
}

// ---- the ratio of a windy to a calm winter
function share(box, alt) {
  const R = DATA.ratio, Z = R.speeds; let i = nearest(Z, 24), f; const n0 = R.number[0];
  const p = plot(box, alt, (W) => { const H = 240; f = frame(W, H, [17.5, 26], [0, 16], { yticks: [0, 4, 8, 12, 16], xticks: [18, 20, 22, 24, 26].map((v) => [v, v]), x: "strongest hour, m/s", y: "times as often with NAO +1 as with −1" }); const keep = Z.map((z, n) => [z, R.both[n]]).filter(([z]) => z <= 26), x = keep.map((q) => q[0]), y = keep.map((q) => q[1].map((v) => clamp(v, 0, 16))); return [H, f.s + band(f, x, y, "f1") + middle(f, x, y, "f1") + across(f, W, n0, "f4", 'stroke-width="2.2"') + dot(f.X(Z[i]), f.Y(clamp(R.both[i][0], 0, 16)), "f1", 5.5)]; });
  key(box, [["f1", "more gales, and stronger ones"], ["f4", "more gales alone"]]); const out = quiet(box), go = () => { p.redraw(); const q = R.both[i]; say(out, `${ms(Z[i])} or more comes `, [`${num(q[0], 1)} times`], ` as often in a winter with an NAO of +1 as with −1 (${num(q[1], 1)} to ${num(q[2], 1)}). If only the number changed, it would be ${num(n0, 1)}.`); };
  hover(p.svg, (x) => { i = Math.min(nearest(Z, f.back(x)), nearest(Z, 26)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, nearest(Z, 26)); go(); }); go();
}

// ---- the worth of a forecast
function skill(box, alt) {
  const S = DATA.skill, F = DATA.forecast, tools = make("div", box, "tools"), s = slider(tools, "Correlation with the NAO of the month", 0, 1, 0.05, 0.4, (v) => num(v, 2)); let f; const most = DATA.by_skill.at(-1);
  const p = plot(box, alt, (W) => { const H = 240; f = frame(W, H, [0, 1], [0, 36], { yticks: [0, 10, 20, 30], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => [v, num(v, 1)]), x: "correlation of the forecast", y: "nats gained in 74 hidden winters" }); const i = nearest(S, s.value); return [H, f.s + line(path(S.map(f.X), DATA.by_skill.map(f.Y)), "f1", 2.4) + [[F.skill, F.gain, "a November forecast", "start", 8, 14], [F.follows, F.perfect, "the winter mean, known", "end", -8, -6]].map(([x, y, w, a, dx, dy]) => dot(f.X(x), f.Y(y), "f4", 5) + text(f.X(x) + dx, f.Y(y) + dy, w, a, "ink")).join("") + dot(f.X(S[i]), f.Y(DATA.by_skill[i]), "f1", 6)]; });
  const out = quiet(box), go = () => { s.put(); p.redraw(); const v = DATA.by_skill[nearest(S, s.value)]; say(out, `A forecast with a correlation of ${num(s.value, 2)} gains `, [`${num(v, 1)} nats`], `, ${pc(v / most)} of what the NAO itself would tell.`); }; s.input.oninput = go; hover(p.svg, (x) => { s.value = clamp(Math.round(f.back(x) * 20) / 20, 0, 1); go(); }, () => {}); go();
}

const FIGURES = { gales, months, effects, curves, share, skill };
