// ---- tutorial 24.5: the first hours after a strong quake
const NAMES = Object.keys(DATA.shocks), WAYS = { free: ["muted", "Fit the list"], neither: ["ink", "+ families end"], alone: ["f3", "+ missed quakes"], both: ["f1", "All three"], blind: ["f4", "Borrow, trust the list"], borrowed: ["f4", "Borrowed, as it is"], law: ["f2", "The simple law"], year: ["ink", "The year's numbers"] };
const hoursWord = (h) => (h < 48 ? `${num(h, 0)} hour${h === 1 ? "" : "s"}` : `${num(h / 24, 0)} days`), edgeAt = (m, h) => m - DATA.missed.seen - DATA.missed.slope * Math.log10(Math.max(h / 24, DATA.missed.soonest));
const START = Date.parse(DATA.start.slice(0, 10)), dayName = (d) => { const t = new Date(START + d * 86400000); return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]}`; };
const CHANCES = [[-3, "0.1 %"], [-2, "1 %"], [-1, "10 %"], [0, "100 %"]], levels = (f, W, ticks) => ticks.map(([v, w]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end")).join("");
const shocks = (box, go, all = NAMES) => choose(box, all.map((n) => [n, n]), all[0], go);

// ---- each quake after a shock, and the edge below which a network misses them
function record(box, alt) {
  let k = NAMES[0], i = 0, f; const show = shocks(box, (v) => { k = v; i = 0; go(); }), X = () => DATA.after[k][0], Y = () => DATA.after[k][1], first = Math.log10(1 / 60);
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [first, Math.log10(240)], [2.3, 6.7], { yticks: [3, 4, 5, 6], xticks: [[1 / 60, "1 min"], [1 / 6, "10 min"], [1, "1 h"], [10, "10 h"], [100, "100 h"]].map(([v, w]) => [Math.log10(v), w]), x: `time after ${k}`, y: "magnitude" });
    const main = Y()[0], xs = range(0, 60, 1).map((n) => first + (n / 60) * (Math.log10(240) - first)), edge = xs.map((x) => edgeAt(main, 10 ** x)).map((v) => clamp(v, 2.3, 6.7)); const area = `M${f.X(xs[0])} ${f.Y(2.3)}` + xs.map((x, n) => `L${f.X(x).toFixed(1)} ${f.Y(edge[n]).toFixed(1)}`).join("") + `L${f.X(xs.at(-1))} ${f.Y(2.3)}Z`;
    return [H, f.s + `<path d="${area}" fill="var(--f4)" opacity="0.18"/>` + line(path(xs.map(f.X), edge.map(f.Y)), "f4", 2) + X().map((h, n) => (n && Math.log10(h) > first ? dot(f.X(Math.log10(h)), f.Y(Y()[n]), n === i ? "f1" : "muted", n === i ? 5.5 : 2.2) : "")).join("")]; });
  key(box, [["muted", "a quake", "dot"], ["f4", "most quakes in here are missed", "band"]]); const out = quiet(box);
  const go = () => { p.redraw(); if (!i) { const n = X().filter((h, j) => j && h < 1).length; say(out, `${k}, magnitude ${num(Y()[0], 1)}: `, [`${n} quakes`], " of 2.5 or more are listed in the first hour. Point at one."); return; } const h = X()[i]; say(out, `${h < 1 ? `${num(h * 60, 0)} minutes` : hoursWord(h)} after ${k}: `, [`magnitude ${num(Y()[i], 1)}`], `. At that time about half of the quakes of ${num(edgeAt(Y()[0], h), 1)} were seen.`); };
  hover(p.svg, (x, y) => { let b = 1, best = 1e9; X().forEach((h, n) => { if (!n) return; const q = Math.hypot(f.X(Math.log10(h)) - x, f.Y(Y()[n]) - y); if (q < best) { best = q; b = n; } }); i = b; go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 1, X().length - 1); go(); }); show();
}

// ---- the published law by itself
function borrow(box, alt) {
  const L = DATA.larger, x = L.days.map((d) => Math.log10(d)), C = ["f4", "f3", "f1", "ink"]; let i = nearest(L.days, 1), f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [x[0], x.at(-1)], [-3, 0], { yticks: [], left: 46, xticks: [[1 / 24, "1 hour"], [1, "1 day"], [7, "a week"], [30, "a month"]].map(([v, w]) => [Math.log10(v), w]), x: "time after a shock of 6.1", y: "chance in the next seven days" });
    return [H, f.s + levels(f, W, CHANCES) + L.chance.map((q, n) => line(path(x.map(f.X), q.map((v) => f.Y(clamp(lg(v), -3, 0)))), C[n], 2.3)).join("") + upright(f, H, f.X(x[i])) + L.chance.map((q, n) => dot(f.X(x[i]), f.Y(clamp(lg(q[i]), -3, 0)), C[n], 4.5)).join("")]; });
  key(box, L.above.map((m, n) => [C[n], `${num(m, 1)} or more`])); const out = quiet(box);
  const go = () => { p.redraw(); const d = L.days[i]; say(out, `${d < 2 ? hoursWord(Math.max(Math.round(d * 24), 1)) : `${num(d, 0)} days`} after the shock: `, [`${pc(L.chance[0][i])}`], ` for a quake of 5 or more in the next seven days, `, [`${pc(L.chance[2][i], 1)}`], " for one of 6 or more."); };
  hover(p.svg, (px) => { i = nearest(x, f.back(px)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, x.length - 1); go(); }); go();
}

// ---- how many quakes the first hours hide
function missed(box, alt) {
  const M = DATA.missing, names = M.map(({ hours: [a, b] }) => (b <= 1 ? `${num(a * 60, 0)}–${num(b * 60, 0)} min` : `${num(a, 0)}–${num(b, 0)} h`)); let i = 0, f;
  const p = plot(box, alt, (W) => { const H = 250, top = 10 * Math.ceil(Math.max(...M.map((r) => r.expected)) / 10); f = frame(W, H, [-0.5, M.length - 0.5], [0, top], { yticks: range(0, top, 20), xticks: names.map((w, n) => [n, W < 480 ? w.replace(" min", "′").replace(" h", " h") : w]), x: "time after Amatrice", y: "quakes of 2.5 or more" }); const w = f.X(1) - f.X(0); return [H, f.s + M.map((r, n) => bar(f, f.X(n) - 0.4 * w, 0.8 * w, r.expected, "f4", n === i ? 0.45 : 0.25) + bar(f, f.X(n) - 0.4 * w, 0.8 * w, r.expected_seen, "f4", n === i ? 1 : 0.75) + dot(f.X(n), f.Y(r.seen), "ink", 5)).join("")]; });
  key(box, [["f4", "expected, and seen", "band"], ["muted", "pale: expected, but missed"], ["ink", "listed", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const r = M[i]; say(out, `${names[i]}: the model expects `, [`${num(r.expected, 0)} quakes`], `, ${num(r.expected_seen, 0)} of them in the list. The list has `, [`${r.seen}`], "."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, M.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, M.length - 1); go(); }); go();
}

// ---- forecasts and what came
function told(box, alt) {
  let k = NAMES[0], way = "free", i = 2, f; const a = shocks(box, (v) => { k = v; i = Math.min(i, rowsOf().length - 1); go(); }), b = choose(box, Object.entries(WAYS).map(([n, [, w]]) => [n, w]), way, (v) => { const h = rowsOf()[i]?.hours; way = v; i = Math.max(0, rowsOf().findIndex((r) => r.hours === h)); go(); }), rowsOf = () => DATA.moments.filter((r) => r.shock === k && r[way]), z = (v) => Math.log10(Math.max(v, 0.5));
  const p = plot(box, alt, (W) => { const R = rowsOf(), H = 280, c = WAYS[way][0]; f = frame(W, H, [-0.5, R.length - 0.5], [-0.3, 4], { yticks: [], left: 46, xticks: R.map((r, n) => [n, r.hours < 72 ? `${r.hours} h` : `${r.hours / 24} d`]), x: `time after ${k}`, y: "quakes of 3 or more in seven days" }); return [H, f.s + levels(f, W, powers(0, 4)) + R.map((r, n) => { const [lo, mid, hi] = r[way]; return `<line x1="${f.X(n)}" x2="${f.X(n)}" y1="${f.Y(z(lo))}" y2="${f.Y(z(hi))}" stroke="var(--${c})" stroke-width="${n === i ? 16 : 11}" opacity="0.4"/><line x1="${f.X(n) - 9}" x2="${f.X(n) + 9}" y1="${f.Y(z(mid))}" y2="${f.Y(z(mid))}" stroke="var(--${c})" stroke-width="3"/>` + dot(f.X(n), f.Y(z(r.came)), "ink", 5); }).join("")]; });
  key(box, [["ink", "what came", "dot"], ["muted", "nine times in ten, with the middle", "band"]]); const out = quiet(box), many = (v) => (v >= DATA.most ? `more than ${count(DATA.most)}` : count(v));
  const go = () => { p.redraw(); const r = rowsOf()[i], q = r[way]; say(out, `${hoursWord(r.hours)} after ${k}: `, [`${many(q[0])} to ${many(q[2])}`], ` quakes, with a middle of ${many(q[1])}. ${count(r.came)} came. A 5 or more had a chance of `, [pc(q[4])], `, a 6 or more ${pc(q[5], 1)}. The strongest was a ${num(r.largest, 1)}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, rowsOf().length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rowsOf().length - 1); go(); }); b(); a();
}

// ---- every midnight: the chance of a strong quake
function daily(box, alt) {
  const D = DATA.daily, x = D.map((r) => r[0]); let i = nearest(x, 76), f;
  const p = plot(box, alt, (W) => { const H = 280, top = lg(1); f = frame(W, H, [x[0] - 1.5, x.at(-1) + 1], [-3, top], { yticks: [], left: 46, xticks: [17, 47, 78].map((d) => [d, dayName(d)]), x: "midnight at which it was made", y: "chance in the next seven days" }); return [H, f.s + levels(f, W, CHANCES) + DATA.strong.filter(([t]) => t > x[0]).map(([t, m]) => `<line x1="${f.X(t).toFixed(1)}" x2="${f.X(t).toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="${m >= 6 ? 2.4 : 1}" opacity="${m >= 6 ? 0.8 : 0.4}"/>`).join("") + line(path(x.map(f.X), D.map((r) => f.Y(clamp(lg(r[2]), -3, 0)))), "f4", 2.3) + line(path(x.map(f.X), D.map((r) => f.Y(clamp(lg(r[3]), -3, 0)))), "f1", 2.3) + dot(f.X(x[i]), f.Y(clamp(lg(D[i][2]), -3, 0)), "f4", 5) + dot(f.X(x[i]), f.Y(clamp(lg(D[i][3]), -3, 0)), "f1", 5)]; });
  key(box, [["f4", "5 or more"], ["f1", "6 or more"], ["ink", "a quake of 5 or more, thick: 6.5"]]); const out = quiet(box);
  const go = () => { p.redraw(); const [d, , five, six] = D[i], came = DATA.strong.filter(([t]) => t >= d && t < d + 7).map((q) => q[1]); say(out, `${dayName(d)}, midnight: `, [pc(five, five < 0.1 ? 1 : 0)], " for a 5 or more in the next seven days, ", [pc(six, 1)], ` for a 6 or more. ${came.length ? `The strongest that came was a ${num(Math.max(...came), 1)}.` : "None of 5 or more came."}`); };
  hover(p.svg, (px) => { i = nearest(x, f.back(px)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, x.length - 1); go(); }); go();
}

// ---- made sequences: where what came fell in the forecast
function made(box, alt) {
  let way = "both", i = 9, f; const show = choose(box, ["free", "neither", "alone", "both", "law"].map((n) => [n, WAYS[n][1]]), way, (v) => { way = v; go(); }), all = DATA.below.both.reduce((a, b) => a + b, 0), top = 5 * Math.ceil(Math.max(...Object.values(DATA.below).flat()) / 5);
  const p = plot(box, alt, (W) => { const H = 240; f = frame(W, H, [0, 10], [0, top], { yticks: range(0, top, top > 40 ? 20 : 10), xticks: [0, 2, 4, 6, 8, 10].map((v) => [v, `${v * 10} %`]), x: "share of the made futures with fewer quakes than came", y: "sequences" }); const w = f.X(1) - f.X(0); return [H, f.s + DATA.below[way].map((v, n) => bar(f, f.X(n) + 0.06 * w, 0.88 * w, v, WAYS[way][0], n === i ? 1 : 0.6)).join("") + across(f, W, all / 10)]; });
  key(box, [["ink", "dashed: an honest forecast"]]); const out = quiet(box), go = () => { p.redraw(); const v = DATA.below[way]; say(out, `In `, [`${v[i]} of ${all}`], ` sequences, what came lay above ${i * 10} to ${i * 10 + 10} % of the futures. An honest forecast puts ${num(all / 10, 0)} in each bar.`); };
  hover(p.svg, (x) => { i = clamp(Math.floor(f.back(x)), 0, 9); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 9); go(); }); show();
}

const FIGURES = { record, borrow, missed, told, daily, made };
