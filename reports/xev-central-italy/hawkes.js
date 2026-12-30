// ---- a staircase: one step for each quake
function year(box, alt) {
  const SETS = { record: TIMES, constant: timesOf(DATA.made.constant), exponential: timesOf(DATA.made.exponential) }, HUE = { record: "ink", constant: "f1", exponential: "f4" }; let which = "record", show = false; const pick = choose(box, [["record", "The record"], ["constant", "Constant rate"], ["exponential", "Quakes that bring quakes"]], which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, B = 62, f = frame(W, H, [0, DATA.days], [0, 1200], { yticks: [0, 400, 800], left: 34, bottom: B, xticks: [], x: " ", y: "quakes so far" }), T = SETS[which], xs = [f.X(0)], ys = [f.Y(0)]; T.forEach((t, i) => { xs.push(f.X(t), f.X(t)); ys.push(f.Y(i), f.Y(i + 1)); }); xs.push(f.X(DATA.days)); ys.push(f.Y(T.length));
    let s = f.s + sticks(T.map(f.X), H - B + 8, H - B + 28, HUE[which], 1, 0.7); for (const [t, w] of everyMonths(W > 560 ? 1 : 2)) s += text(f.X(t), H - 14, w); return [H, s + line(`M${f.X(0)} ${f.Y(0)}L${f.X(DATA.days)} ${f.Y(TIMES.length)}`, "muted", 1.2, 'stroke-dasharray="4 4"') + line(path(xs, ys), HUE[which], 2.4)];
  });
  const out = quiet(box); const go = () => { p.redraw(); const T = SETS[which], n = new Array(DATA.days).fill(0); for (const t of T) n[Math.floor(t)]++; say(out, `${count(T.length)} quakes. `, [`${Math.max(...n)} on the busiest day`], `, and none on ${n.filter((v) => !v).length} of the ${DATA.days} days.`); }; show = true; pick();
}

// ---- press to add a quake
function jumps(box, alt) {
  const Q = DATA.toy; let at = [...Q.start]; const tools = make("div", box, "tools"), kids = slider(tools, "Children", 0, 0.95, 0.05, Q.children, (v) => num(v, 2)), delay = slider(tools, "Mean delay", 0.1, 3, 0.1, Q.delay, (v) => `${num(v)} days`);
  const lift = (t) => at.reduce((s, q) => s + (t > q ? (kids.value / delay.value) * Math.exp((q - t) / delay.value) : 0), Q.base); let f;
  const p = plot(box, alt, (W) => {
    const H = 280, ts = range(0, Q.days, Q.days / 400).concat(at, at.map((t) => t + 1e-6)).filter((t) => t <= Q.days).sort((a, b) => a - b), v = ts.map(lift), top = Math.max(2, Math.ceil(Math.max(...v) * 1.05)); f = frame(W, H, [0, Q.days], [0, top], { yticks: [0, top / 2, top], digits: top % 2 ? 1 : 0, left: 28, xticks: range(0, Q.days, 2).map((d) => [d, d]), x: "days", y: "rate, quakes a day" });
    const xs = ts.map(f.X); return [H, f.s + fill(area(xs, v.map(() => f.Y(Q.base)), v.map(f.Y)), "f4", 0.2) + line(`M${f.L} ${f.Y(Q.base)}H${f.X(Q.days)}`, "f1", 2) + line(path(xs, v.map(f.Y)), "f4", 2.4) + at.map((t) => dot(f.X(t), f.Y(0), "ink", 5)).join("")];
  });
  const tray = spaced(box); button(tray, "Add a quake", () => { const last = Math.max(0, ...at); at.push(last + 0.4 < Q.days ? last + 0.4 : (at.length * 0.37) % Q.days); go(); }); button(tray, "Remove all", () => { at = []; go(); });
  const out = quiet(box); key(box, [["f1", "the background"], ["f4", "lifted by quakes", "band"], ["ink", "a quake", "dot"]]);
  const go = () => { kids.put(); delay.put(); p.redraw(); const n = kids.value; say(out, `A quake lifts the rate by ${num(n / delay.value)} a day at once. It brings `, [`${num(n, 2)} children`], `, and a whole family has ${num(1 / (1 - n), 1)} quakes on average, with the first one.`); }; p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const t = f.back(e.clientX - p.svg.getBoundingClientRect().left); if (t > 0 && t < Q.days) { at.push(t); go(); } }); kids.input.oninput = delay.input.oninput = go; go();
}

// ---- the rate of the record, from Ozaki's recursion
const [BASE, KIDS, WAIT] = DATA.whole.exponential, LIFT = (() => { let r = 0; return TIMES.map((t, i) => (r = i ? 1 + r * Math.exp((TIMES[i - 1] - t) / WAIT) : 1)); })();   // Σ e^(−(t_i − t_j)/w) over j ≤ i
const before = (t) => { let a = 0, b = TIMES.length; while (a < b) { const m = (a + b) >> 1; TIMES[m] < t ? (a = m + 1) : (b = m); } return a - 1; }, rateAt = (t) => { const i = before(t); return BASE + (i < 0 ? 0 : (KIDS / WAIT) * LIFT[i] * Math.exp((TIMES[i] - t) / WAIT)); };
function rate(box, alt) {
  const VIEWS = [{ name: "The year", ends: [0, DATA.days] }, ...DATA.windows.rate]; let k = 0, show = false, f, spot = null; const pick = choose(box, VIEWS.map((v, i) => [i, v.name]), 0, (i) => { k = i; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 300, [a, b] = VIEWS[k].ends, days = b - a, B = 50; f = frame(W, H, [a, b], [-0.4, 3.5], { yticks: [], left: 38, bottom: B, xticks: [], x: " ", y: "rate, quakes a day" }); const ts = range(a, b, days / 1500).concat(TIMES.filter((t) => t >= a && t < b).flatMap((t) => [t, t + 1e-7])).sort((u, v) => u - v);
    let s = f.s + upright(f, [a, b], [1, 10, 100, 1000]); const step = days > 100 ? 0 : days > 4 ? 2 : 1; if (step) for (let d = Math.ceil(a); d < b; d += step) s += text(f.X(d), H - 6, dayWords(d)); else for (const [t, w] of everyMonths(W > 560 ? 1 : 2)) s += text(f.X(t), H - 6, w);
    s += sticks(TIMES.filter((t) => t >= a && t < b).map(f.X), H - B + 6, H - B + 22, "ink", 1, 0.6) + line(`M${f.L} ${f.Y(Math.log10(DATA.whole.constant[0]))}H${f.X(b)}`, "f1", 2) + line(path(ts.map(f.X), ts.map((t) => f.Y(Math.log10(rateAt(t))))), "f4", 1.8); if (spot !== null) s += line(`M${f.X(spot)} ${H - B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"') + dot(f.X(spot), f.Y(Math.log10(rateAt(spot))), "f4", 5); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "self-exciting"], ["f1", "constant"], ["ink", "a quake"]]); const go = () => { p.redraw(); if (spot === null) { const [a, b] = VIEWS[k].ends; say(out, [`${count(TIMES.filter((t) => t >= a && t < b).length)} quakes`], ". Touch the curve to read the rate."); } else say(out, `${dayWords(spot)}, ${hourWords(spot)}: `, [`${num(rateAt(spot), rateAt(spot) < 10 ? 1 : 0)} quakes a day`], `. A quake in the next hour: ${num(100 * (1 - Math.exp(-BASE / 24 - KIDS * (rateAt(spot) - BASE) / (KIDS / WAIT) * (1 - Math.exp(-1 / 24 / WAIT)))), 0)} %.`); };
  hover(p.svg, (x) => { spot = clamp(f.back(x), ...VIEWS[k].ends); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- one guess at who set off whom
function family(box, alt) {
  let k = 0, show = false, seed = 1, tree; const V = DATA.windows.family, pick = choose(box, V.map((v, i) => [i, v.name]), 0, (i) => { k = i; if (show) go(); });
  const guess = () => { let s = seed * 7919; const dice = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; }; const from = [], deep = [], root = []; TIMES.forEach((t, i) => { let u = dice() * rateAt(t) - BASE, j = i - 1; if (u < 0) j = -1; else for (; j > 0; j--) { u -= (KIDS / WAIT) * Math.exp((TIMES[j] - t) / WAIT); if (u < 0) break; } from.push(j); deep.push(j < 0 ? 0 : deep[j] + 1); root.push(j < 0 ? i : root[j]); }); return { from, deep, root }; };
  const p = plot(box, alt, (W) => {
    const [a, b] = V[k].ends, ids = TIMES.map((_, i) => i).filter((i) => TIMES[i] >= a && TIMES[i] < b), most = Math.max(...ids.map((i) => tree.deep[i])), H = 300, X = (i) => 10 + ((i - ids[0]) / (ids.length - 1)) * (W - 20), Y = (i) => 28 + (tree.deep[i] / Math.max(most, 1)) * (H - 70); let s = text(0, 11, "came by itself", "start") + text(W / 2, H - 4, "quakes, in their order");
    for (const i of ids) { const j = tree.from[i]; if (j >= 0) s += line(j < ids[0] ? `M0 ${Y(i)}L${X(i)} ${Y(i)}` : `M${X(j).toFixed(1)} ${Y(j).toFixed(1)}L${X(i).toFixed(1)} ${Y(i).toFixed(1)}`, "muted", 0.8, 'opacity="0.7"'); } for (const i of ids) s += dot(X(i), Y(i), tree.from[i] < 0 ? "f1" : "f4", 4.2); return [H, s];
  });
  button(spaced(box), "Another guess", () => { seed++; go(); }); const out = quiet(box); key(box, [["f1", "came by itself", "dot"], ["f4", "was set off by another one", "dot"]]);
  const go = () => { tree = guess(); p.redraw(); const [a, b] = V[k].ends, ids = TIMES.map((_, i) => i).filter((i) => TIMES[i] >= a && TIMES[i] < b), own = ids.filter((i) => tree.from[i] < 0).length, size = {}; for (const i of ids) size[tree.root[i]] = (size[tree.root[i]] ?? 0) + 1; say(out, `From ${hourWords(a)} to ${hourWords(b)}: ${ids.length} quakes, `, [`${own} came by ${own === 1 ? "itself" : "themselves"}`], `. The largest family here has ${Math.max(...Object.values(size))}.`); }; tree = guess(); show = true; pick();
}

// ---- said and came
function hours(box, alt) {
  const NAMES = { constant: "Constant", yesterday: "Like yesterday", exponential: "Self-exciting" }, HUE = { constant: "f1", yesterday: "f3", exponential: "f4" }; let which = "exponential", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); }), pct = (v) => [v, num(100 * v, 0)];
  const p = plot(box, alt, (W) => {
    const H = Math.min(360, W), f = frame(W, H, [0, 1], [0, 1], { yticks: [], top: 28, left: 32, xticks: [0, 0.25, 0.5, 0.75, 1].map(pct), x: "said, %", y: "came, % of these hours" }); let s = f.s; for (const v of [0, 0.25, 0.5, 0.75, 1]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, num(100 * v, 0), "end");
    s += line(`M${f.X(0)} ${f.Y(0)}L${f.X(1)} ${f.Y(1)}`, "muted", 1.2, 'stroke-dasharray="4 4"'); for (const g of DATA.hours[which]) s += dot(f.X(g.said), f.Y(g.came), HUE[which], 4 + Math.log10(g.hours) * 2); return [H, s];
  });
  const out = quiet(box); const go = () => { p.redraw(); const G = DATA.hours[which], g = G[G.length - 1], n = G.reduce((s, q) => s + q.hours, 0); if (which === "constant") say(out, `It says ${num(100 * g.said, 0)} % for each of the ${count(n)} hours, and a quake came in `, [`${num(100 * g.came, 0)} %`], " of them."); else say(out, `In its ${g.hours} surest hours it said ${num(100 * g.said, 0)} % on average, and a quake came in `, [`${num(100 * g.came, 0)} %`], " of them."); }; show = true; pick();
}

const FIGURES = { year, jumps, rate, family, hours };
