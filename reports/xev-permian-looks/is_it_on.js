// ---- is it on now? the chance f4, seen f4, empty looks hollow
const DATES = [[0, "30 Apr"], [6, "6 May"], [12, "12 May"], [17, "17 May"]];

// ---- four sources, followed from look to look
function now(box, alt) {
  let i = 0, spot = null, show = false, f; const D = DATA.shown, pick = choose(box, D.map((q, k) => [k, `${"ABCD"[k]}: ${q.seen.reduce((a, b) => a + b, 0)} of ${q.seen.length}`]), 0, (k) => { i = k; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 300, q = D[i]; f = frame(W, H, [-0.4, 20.4], [-0.25, 1], { yticks: [], left: 46, top: 28, xticks: DATES, x: "2024", y: "chance that the source is on" }); return [H, f.s + rows(f, W, PERCENT) + line(path(q.curve.map((c) => f.X(c[0])), q.curve.map((c) => f.Y(c[1]))), "f4", 2) + q.days.map((d, k) => seenAt(f.X(d), f.Y(-0.13) + ((k % 2) * 9 - 4.5), q.seen[k], k === spot ? 6 : 4.4)).join("")]; });
  key(box, [["f4", "a look that saw a plume", "dot"], ["muted", "a look that saw nothing (hollow)", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = D[i]; if (spot !== null) say(out, `Look ${spot + 1}, wind ${windy(q.wind[spot])}: ${q.seen[spot] ? "a plume" : "nothing"}. After it, the source is on for `, [pct(q.duty[spot])], " of its time, says the model."); else say(out, "At the end of the record the chance that it's on is ", [pct(q.curve[q.curve.length - 1][1])], ". Touch a look."); };
  hover(p.svg, (x) => { const q = D[i]; let best = 18; spot = null; q.days.forEach((d, k) => { const e = Math.abs(f.X(d) - x); if (e < best) { best = e; spot = k; } }); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- how many empty looks until we believe that it's off?
function empties(box, alt) {
  let who = "once", show = false; const E = DATA.empties, pick = choose(box, [["once", "Seen once"], ["often", `Seen ${E.n} times in a row`]], who, (k) => { who = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, E.n], [0, 1], { yticks: [], left: 46, top: 28, xticks: [0, 2, 4, 6, 8].map((v) => [v, v]), x: "looks in a row that saw nothing, an hour apart", y: "chance that the source is on an hour later" }); return [H, f.s + rows(f, W, PERCENT) + E[who].map((v, k) => line(path(v.map((_, j) => f.X(j)), v.map(f.Y)), ["f4", "f1"][k], 2.4) + v.map((q, j) => dot(f.X(j), f.Y(q), ["f4", "f1"][k], 4)).join("")).join("")]; });
  key(box, E.winds.map((w, k) => [["f4", "f1"][k], `wind ${windy(w)}`, "dot"])); const out = quiet(box), go = () => { p.redraw(); const v = E[who]; say(out, "An hour after the third empty look the source is on with a chance of ", [pct(v[0][3])], ` in calm air, and `, [pct(v[1][3])], ` in ${windy(E.winds[1])}.`); }; show = true; pick();
}

// ---- who forecasts the next look best?
function rules(box, alt) {
  const p = plot(box, alt, (W) => { const D = DATA.rules, H = 50 + 36 * D.length, f = frame(W, H, [0.15, 0.255], [D.length - 0.4, -0.7], { yticks: [], left: 12, xticks: [0.16, 0.18, 0.2, 0.22, 0.24].map((v) => [v, num(v, 2)]), x: "Brier score of the next look (small is good)", y: " " }); let s = f.s; D.forEach((q, i) => { const y = f.Y(i) + 7, c = q.ours ? "f4" : "muted"; s += label(14, y - 10, q.name) + across(f.X(Math.min(...q.parts)), f.X(Math.max(...q.parts)), y, c, 1.6) + dot(f.X(q.square), y, c, 5.5); }); return [H, s]; });
  key(box, [["f4", "chains", "dot"], ["muted", "simple rules", "dot"]]); const many = DATA.rules.find((q) => q.key === "many"), last = DATA.rules.find((q) => q.key === "last"); say(quiet(box), "Many kinds of chain are ", [`${num(100 * last.less[0], 1)} % better`], ` than "as in the last look" (${num(100 * last.less[1], 0)} to ${num(100 * last.less[2], 0)}). Thin lines: the four parts of the basin.`);
}

// ---- does a chance of 70 % come true in 70 % of the cases?
function honest(box, alt) {
  let spot = null, f; const p = plot(box, alt, (W) => { const H = Math.min(W, 340); f = frame(W, H, [0, 1], [0, 1], { yticks: [], left: 46, top: 28, xticks: PERCENT, x: "chance that was forecast", y: "share of these looks that saw a plume" }); return [H, f.s + rows(f, W, PERCENT) + line(`M${f.X(0)} ${f.Y(0)}L${f.X(1)} ${f.Y(1)}`, "muted", 1.2, dashed) + DATA.honest.map(([a, b, n], i) => { const e = 1.645 * Math.sqrt((b * (1 - b)) / n); return span(f.X(a), f.Y(Math.max(0, b - e)), f.Y(Math.min(1, b + e)), "f4", 2) + dot(f.X(a), f.Y(b), i === spot ? "f1" : "f4", 5.5); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const i = spot ?? DATA.honest.length - 1, [a, b, n] = DATA.honest[i]; say(out, `${n} looks had a chance of about `, [pct(a)], ", and ", [pct(b)], " of them saw a plume."); }; hover(p.svg, (x) => { const v = f.back(x); spot = DATA.honest.reduce((q, r, i, all) => (Math.abs(r[0] - v) < Math.abs(all[q][0] - v) ? i : q), 0); go(); }, () => { spot = null; go(); }); go();
}

const FIGURES = { now, empties, rules, honest };
