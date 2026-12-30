// ---- which leaks are seen: the line of the pairs f4, the line of the sizes alone f1, leaks that nobody saw hollow
const RATES = [10, 30, 100, 300, 1000, 3000].map((v) => [ln(v), count(v)]), U0 = DATA.reference;
const sees = (q, x, u) => (q.ceiling ?? 1) * phi((x - q.half - (q.power ?? 1) * ln(u / U0)) / q.blur);

// ---- does the other look see it too?
function pairs(box, alt) {
  let by = "size", show = false; const pick = choose(box, [["size", "By size"], ["wind", "By wind"]], by, (k) => { by = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.groups[by], H = 280, f = frame(W, H, [-0.5, 3.5], [0, 1], { yticks: [], left: 46, top: 28, xticks: D.map((g, i) => [i, g.name]), x: by === "size" ? "rate of the plume that one look saw, kg/h" : "wind of the other look, m/s", y: "the other look, minutes away, saw it too" }), w = Math.min(60, (f.X(1) - f.X(0)) * 0.7);
    return [H, f.s + rows(f, W, PERCENT) + D.map((g, i) => `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w}" y="${f.Y(g.seen).toFixed(1)}" height="${(f.Y(0) - f.Y(g.seen)).toFixed(1)}" rx="3" fill="var(--f4)" opacity="0.75"/>` + text(f.X(i), f.Y(g.seen) - 7, pct(g.seen), "middle", "ink") + text(f.X(i), f.Y(0) - 8, `${g.looks}`, "middle", "ink")).join("")];
  });
  const out = quiet(box), go = () => { p.redraw(); const D = DATA.groups[by]; say(out, by === "size" ? "A plume " + D[0].name + " kg/h is seen again in " : "With " + D[0].name + " m/s the other look sees it in ", [pct(D[0].seen)], `, and ${by === "size" ? "one " + D[3].name + " kg/h" : "with " + D[3].name + " m/s"} in `, [pct(D[3].seen)], ". The number in each bar is how many looks it rests on."); }; show = true; pick();
}

// ---- the line, against the wind
function line_of_sight(box, alt) {
  const tools = make("div", box, "tools"), blow = slider(tools, "Wind", lg(1.5), lg(10), 0.01, lg(3), (v) => windy(10 ** v)), xs = range(ln(8), ln(4000), 0.04);
  const p = plot(box, alt, (W) => {
    const u = 10 ** blow.value, H = 300, f = frame(W, H, [xs[0], xs[xs.length - 1]], [0, 1], { yticks: [], left: 46, top: 28, xticks: RATES, x: "rate of the leak, kg/h", y: "chance that a look sees it" }), px = xs.map(f.X), all = DATA.lines.map((q) => xs.map((x) => sees(q, x, u))), of = (s) => xs.map((_, i) => { const v = all.map((a) => a[i]).sort((a, b) => a - b); return f.Y(v[Math.round(s * (v.length - 1))]); });
    return [H, f.s + rows(f, W, PERCENT) + fill(area(px, of(0.05), of(0.95)), "f4", 0.22) + line(path(px, of(0.5)), "f4", 2.6) + line(path(px, xs.map((x) => f.Y(sees(DATA.before, x, u)))), "f1", 1.8, dashed)];
  });
  key(box, [["f4", "from pairs of looks, with the range"], ["f1", "19.2: from the sizes alone"]]); const out = quiet(box), go = () => { blow.put(); p.redraw(); const u = 10 ** blow.value; say(out, `At ${windy(u)} a leak with 100 kg/h is seen with a chance of `, [pct(sees(DATA.middle, ln(100), u))], `. The line of 19.2 said ${pct(sees(DATA.before, ln(100), u))}.`); }; blow.input.oninput = go; go();
}

// ---- the leaks of an hour of flight, and those that are kept
function thinned(box, alt) {
  const tools = make("div", box, "tools"), blow = slider(tools, "Wind", lg(1.5), lg(10), 0.01, lg(2), (v) => windy(10 ** v)); let seed = 1, leaks; button(tools, "Another hour", () => { seed++; draw(); go(); });
  const draw = () => { const u = uniform(seed * 9973), wait = () => -ln(1 - u()) / DATA.pace, z = () => Math.sqrt(-2 * ln(1 - u())) * Math.cos(2 * Math.PI * u()); leaks = []; for (let t = wait(); t < 1; t += wait()) leaks.push([60 * t, DATA.law.mu + DATA.law.sd * z(), u()]); };
  const p = plot(box, alt, (W) => {
    const u = 10 ** blow.value, H = 300, f = frame(W, H, [0, 60], [ln(5), ln(5000)], { yticks: [], left: 46, top: 28, xticks: [0, 15, 30, 45, 60].map((v) => [v, v]), x: "minutes of flight", y: "rate of the leak, kg/h" }), half = DATA.middle.half + DATA.middle.power * ln(u / U0);
    return [H, f.s + rows(f, W, RATES) + across(f.L, W - f.R, f.Y(half), "f4", 1.4) + leaks.map(([t, x, r]) => seenAt(f.X(t), f.Y(clamp(x, ln(5), ln(5000))), r < sees(DATA.middle, x, u), 4.6)).join("")];
  });
  key(box, [["f4", "seen", "dot"], ["muted", "there, but not seen (hollow)", "dot"], ["f4", "half are seen here, but for the ceiling"]]); const out = quiet(box), go = () => { blow.put(); p.redraw(); const u = 10 ** blow.value, kept = leaks.filter(([, x, r]) => r < sees(DATA.middle, x, u)), sum = (L) => L.reduce((a, [, x]) => a + Math.exp(x), 0); say(out, [`${kept.length} of ${leaks.length}`], ` leaks are seen, and they carry `, [pct(sum(kept) / sum(leaks))], ` of the methane. The middle one of those seen has ${count(Math.exp(kept.map((q) => q[1]).sort((a, b) => a - b)[Math.floor(kept.length / 2)]))} kg/h.`); }; blow.input.oninput = go; draw(); go();
}

// ---- what hiding explains of 19.2
function puzzle(box, alt) {
  const SAYS = { pace: ["Number of plumes", "fall in number"], size: ["Middle size", "grow in size"], sum: ["Sum of the rates", "change in sum"] }; let which = "pace", show = false; const pick = choose(box, Object.keys(SAYS).map((k) => [k, SAYS[k][0]]), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.puzzle[which].filter((q) => q), H = 60 + 42 * D.length, X0 = 12, f = frame(W, H, [ln(0.12), ln(3.2)], [D.length - 0.4, -0.7], { yticks: [], left: X0, xticks: [[ln(0.125), "⅛"], [ln(0.25), "¼"], [ln(0.5), "½"], [0, "same"], [ln(2), "× 2"], [ln(3), "× 3"]], x: "at 8 m/s, against 2 m/s", y: " " }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`;
    D.forEach((q, i) => { const y = f.Y(i) + 8; s += label(X0 + 2, y - 12, q.name) + across(f.X(Math.max(q.v[0], ln(0.12))), f.X(q.v[2]), y, q.colour, 3) + dot(f.X(q.v[1]), y, q.colour, 5.5); }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const [record, , hiding] = DATA.puzzle[which]; say(out, "The record: ", [`× ${num(Math.exp(record.v[1]), 2)}`], `. Hiding alone, with the line of the pairs: `, [`× ${num(Math.exp(hiding.v[1]), 2)}`], ` (${num(Math.exp(hiding.v[0]), 2)} to ${num(Math.exp(hiding.v[2]), 2)}).`); }; show = true; pick();
}

const FIGURES = { pairs, line_of_sight, thinned, puzzle };
