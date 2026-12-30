// ---- tutorial 12.2: the stations as members of a group
const YEARLY = unpack(DATA.tops, Int16Array), KEYS = { location: "Location μ", relative: "Spread σ/μ", shape: "Shape ξ" };
const value = (k, v) => (k === "shape" ? v : Math.exp(v)), said = (k, v) => (k === "location" ? mm(v, 0) : num(v, 2));
const MODELS = { alone: ["alone", "f1"], index: ["only μ differs", "f2"], shape: ["one shape", "f3"], pooled: ["one group", "f4"], two: ["two groups", "ink"] };

// ---- how much to share: the spread of the group by hand
function dial(box, alt) {
  let k = "shape", j = 0, rows, best; const show = choose(box, Object.entries(KEYS), k, (v) => { k = v; load(); l.value = best; go(); }), tools = make("div", box, "tools"), l = slider(tools, "Spread of the group", 0, DATA.dial.shape.length - 1, 1, 0, (v) => num(DATA.dial[k][v][0], DATA.dial[k][v][0] < 0.02 ? 3 : 2));
  const load = () => { rows = DATA.dial[k]; best = rows.reduce((b, r, i) => (r[2] > rows[b][2] ? i : b), 0); };
  const p = plot(box, alt, (W) => {
    const A = DATA.alone[k], now = rows[j][3], all = [...A, ...rows.at(-1)[3]], lo = Math.min(...all), hi = Math.max(...all), marks = { location: [20, 30, 50, 80].map(Math.log), relative: [0.2, 0.3, 0.5].map(Math.log), shape: [-0.2, 0, 0.2, 0.4] }[k].filter((m) => m > lo && m < hi), H = 270, f = frame(W, H, [lo, hi], [0, 1], { yticks: [], left: 8, top: 24, xticks: marks.map((m) => [m, k === "location" ? num(value(k, m), 0) : num(value(k, m), 1)]), x: `${KEYS[k]}${k === "location" ? ", mm" : ""}`, y: "each station alone" });
    let s = f.s; A.forEach((a, i) => { const q = now[i]; s += `<line x1="${f.X(a).toFixed(1)}" y1="${f.Y(0.94).toFixed(1)}" x2="${f.X(q).toFixed(1)}" y2="${f.Y(0.1).toFixed(1)}" stroke="var(--${DATA.coastal[i] ? "f1" : "f4"})" stroke-width="1" opacity="0.4"/>`; });
    A.forEach((a, i) => { const c = DATA.coastal[i] ? "f1" : "f4"; s += dot(f.X(a), f.Y(0.94), c, 3.2) + dot(f.X(now[i]), f.Y(0.1), c, 3.2); }); return [H, s + text(f.L, f.Y(0.1) + 17, "in the group", "start")];
  });
  const q = plot(box, "How likely all records are together, against the spread of the group", (W) => { const xs = rows.map((r) => Math.log(r[0])), top = rows[best][2], floor = -20, H = 170, f = frame(W, H, [xs[0], xs.at(-1)], [floor, 2], { yticks: [-20, -10, 0], xticks: { location: [0.02, 0.1, 0.5, 2], relative: [0.01, 0.1, 1], shape: [0.003, 0.01, 0.03, 0.1, 0.3] }[k].map((v) => [Math.log(v), String(v)]), x: "spread of the group", y: "how well it explains all records, nats" }); return [H, f.s + inBox("dl", f, W, H, line(path(xs.map(f.X), rows.map((r) => f.Y(Math.max(r[2] - top, floor - 9)))), "ink")) + upright(f, H, f.X(xs[j]), "f1") + (rows[j][2] - top > floor ? dot(f.X(xs[j]), f.Y(rows[j][2] - top), "f1", 6) : "")]; });
  const out = quiet(box); key(box, [["f1", "near the Mediterranean", "dot"], ["f4", "elsewhere", "dot"]]);
  const go = () => { j = l.value; l.put(); p.redraw(); q.redraw(); const off = rows[best][2] - rows[j][2], sd = (v) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); }, kept = sd(rows[j][3]) / sd(DATA.alone[k]); say(out, "The stations keep ", [`${num(100 * kept, 0)} %`], " of the differences they have alone. ", off < 0.05 ? "This is the best spread of the row." : `The best spread of the row explains the records better, by ${num(off)} nats.`); };
  l.input.oninput = go; show();
}

// ---- why the top of everything is the wrong place to look
function spike(box, alt) {
  const R = DATA.dial.shape, xs = R.map((r) => Math.log(r[0])), top = Math.max(...R.map((r) => r[2])), base = R.at(-1)[4]; let j = 8, f; const TICKS = [0.003, 0.01, 0.03, 0.1, 0.3].map((v) => [Math.log(v), String(v)]);
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [xs[0], xs.at(-1)], [-100, 600], { yticks: [0, 200, 400, 600], xticks: TICKS, x: "spread of the shapes in the group", y: "log density, nats" }); return [H, f.s + inBox("sp", f, W, H, line(path(xs.map(f.X), R.map((r) => f.Y(r[4] - base))), "f1", 2.6) + line(path(xs.map(f.X), R.map((r) => f.Y(r[2] - top))), "f4", 2.6)) + upright(f, H, f.X(xs[j]), "muted") + dot(f.X(xs[j]), f.Y(clamp(R[j][4] - base, -100, 600)), "f1", 5) + dot(f.X(xs[j]), f.Y(R[j][2] - top), "f4", 5)]; });
  const out = quiet(box); key(box, [["f1", "at the top, all numbers at once"], ["f4", "with the stations averaged out"]]);
  const go = () => { p.redraw(); say(out, `Spread ${num(R[j][0], R[j][0] < 0.02 ? 3 : 2)}: the top is at `, [`${num(R[j][4] - base, 0)} nats`], `, and the average is ${num(top - R[j][2])} nats below its best.`); };
  const move = (i) => { j = clamp(i, 0, R.length - 1); go(); }; hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(j + d)); go();
}

// ---- a station alone, in one group, and in two
function moved(box, alt) {
  let s = one(DATA.start), m = "pooled", far; const J = DATA.periods.indexOf(DATA.period), lv = (k, i) => DATA.curves[k][i][J], ratio = (i) => Math.log(lv(m, i)[0] / lv("alone", i)[0]), show = choose(box, [["pooled", "One group"], ["two", "Coast and rest apart"]], m, (v) => { m = v; go(); });
  const map = stationMap(box, alt, (i) => ({ colour: twoWays(ratio(i) / far), picked: i === s }), () => [-1, 1, `${num(100 * Math.exp(-far) - 100, 0)} %`, `+${num(100 * Math.exp(far) - 100, 0)} %`, `what the group does to the ${DATA.period}-year level`]);
  const p = levels(box, "Return levels of the picked station, alone and in the group, with their 90 percent ranges", () => [[DATA.curves.alone[s], "f1", 0.18], [DATA.curves[m][s], "f4", 0.28]], () => topsOf(s)), out = quiet(box); key(box, [["f1", "alone"], ["f4", "in the group"], ["ink", "years", "dot"]]);
  const go = () => { far = Math.max(...DATA.names.map((_, i) => Math.max(...["pooled", "two"].map((q) => Math.abs(Math.log(lv(q, i)[0] / lv("alone", i)[0])))))); map.redraw(); p.redraw(); const a = lv("alone", s), b = lv(m, s); say(out, `${NAMES[s]}, ${DATA.count[s]} years. Alone: ${mm(a[0])} (${both(a, 0)}). In the group: `, [mm(b[0])], ` (${both(b, 0)}).`); };
  map.pick((i) => { s = i; go(); }); show();
}

// ---- hidden years: the score
function hidden(box, alt) {
  let where = "all", f; const T = DATA.tests, NS = [...new Set(T.map((r) => r.seen))], show = choose(box, [["all", "All stations"], ["coast", "Near the Mediterranean"], ["rest", "Elsewhere"]], where, (v) => { where = v; go(); }), mean = (a) => a.reduce((x, y) => x + y, 0) / a.length, MANY = ["index", "shape", "pooled", "two"];
  const per = (r) => (100 * mean(r[where].gain)) / r[where].hidden;   // nats per 100 hidden years
  const p = plot(box, alt, (W) => { const all = ["all", "coast", "rest"].flatMap((w) => T.map((r) => (100 * mean(r[w].gain)) / r[w].hidden)), lo = Math.floor(Math.min(...all)), hi = Math.ceil(Math.max(...all)), H = 280; f = frame(W, H, [NS[0] - 1, NS.at(-1) + 1], [lo, hi], { yticks: range(lo, hi, 2), xticks: NS.map((n) => [n, String(n)]), x: "years of record that a station has", y: "ahead of a station alone, nats in 100 hidden years" }); return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--${MODELS.alone[1]})" stroke-width="2"/>` + MANY.map((m) => { const q = T.filter((r) => r.model === m); return line(path(q.map((r) => f.X(r.seen)), q.map((r) => f.Y(per(r)))), MODELS[m][1], 2.4) + q.map((r) => dot(f.X(r.seen), f.Y(per(r)), MODELS[m][1], 4.5)).join(""); }).join("")]; });
  const out = quiet(box); key(box, [["f1", "alone"], ...MANY.map((m) => [MODELS[m][1], MODELS[m][0]])]);
  const go = () => { p.redraw(); const r = (m) => T.find((q) => q.seen === NS[0] && q.model === m); say(out, `With ${NS[0]} years: one group leads by `, [`${num(per(r("pooled")))} nats`], ` in 100 hidden years, and two groups by ${num(per(r("two")))}.`); }; show();
}

// ---- hidden years: how many pass the height that one in 100 should
function passed(box, alt) {
  let k = 1; const T = DATA.tests.filter((r) => r.seen === DATA.shown), show = choose(box, DATA.rare.map((r, i) => [i, `1 in ${num(1 / r, 0)}`]), k, (v) => { k = +v; go(); }), ORDER = ["alone", "index", "shape", "pooled", "two"];
  const p = plot(box, alt, (W) => { const L = 104, H = ORDER.length * 40 + 46, should = 100 * DATA.rare[k], most = Math.max(...T.flatMap((r) => ["coast", "rest"].map((w) => 100 * r[w].passed[k]))) * 1.12, X = (v) => L + (v / most) * (W - L - 34); let s = text(0, 11, "hidden years above their height, %", "start");
    ORDER.forEach((m, i) => { const r = T.find((q) => q.model === m), y = 24 + i * 40; s += text(L - 8, y + 18, MODELS[m][0], "end"); [["coast", "f1"], ["rest", "f4"]].forEach(([w, c], h) => { const v = 100 * r[w].passed[k]; s += `<rect x="${L}" y="${y + h * 15}" width="${(X(v) - L).toFixed(1)}" height="13" fill="var(--${c})" opacity="0.85"/>` + text(v < should && X(v) + 28 > X(should) ? X(should) + 5 : X(v) + 4, y + h * 15 + 11, num(v), "start"); }); });
    return [H, s + `<line x1="${X(should)}" x2="${X(should)}" y1="18" y2="${H - 20}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>` + text(X(should), H - 6, `${num(should, 0)} % is right`)]; });
  const out = quiet(box); key(box, [["f1", "near the Mediterranean", "band"], ["f4", "elsewhere", "band"]]); const go = () => { p.redraw(); const v = (m, w) => 100 * T.find((q) => q.model === m)[w].passed[k]; say(out, `Near the Mediterranean, `, [`${num(v("pooled", "coast"))} %`], ` of the hidden years pass their height with one group, and ${num(v("two", "coast"))} % with two. It should be ${num(100 * DATA.rare[k], 0)} %.`); }; show();
}

const FIGURES = { dial, spike, moved, hidden, passed };
