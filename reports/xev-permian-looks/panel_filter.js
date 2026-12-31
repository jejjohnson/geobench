// ---- many sources in one table: the steady kind f4, the flickering kind f1
// ---- the table that the filter runs over
function table(box, alt) {
  let how = "real", show = false; const pick = choose(box, [["real", "As they come"], ["kind", "The steady ones first"]], how, (k) => { how = k; if (show) go(); }), S = DATA.table, order = S.map((_, i) => i);
  const p = plot(box, alt, (W) => {
    const by = how === "real" ? order : [...order].sort((a, b) => DATA.kinds[b][2] - DATA.kinds[a][2] || S[b].length - S[a].length), K = Math.max(...S.map((r) => r.length)), L = 40, w = (W - L - 6) / K, h = 0.72, H = S.length * h + 44; let on = "", off = "", none = "";
    by.forEach((i, r) => { const y = (18 + r * h).toFixed(1); for (let k = 0; k < K; k++) { const c = `M${(L + k * w).toFixed(1)} ${y}h${(w - 1).toFixed(1)}`; k >= S[i].length ? (none += c) : S[i][k] === "1" ? (on += c) : (off += c); } });
    const lay = (d, c, o) => `<path d="${d}" stroke="var(--${c})" stroke-width="${h}" opacity="${o}"/>`; return [H, lay(none, "rule", 0.45) + lay(off, "muted", 0.55) + lay(on, "f4", 1) + text(0, 11, "source", "start") + [1, 250, 497].map((v) => text(L - 6, 18 + v * h + 4, v, "end")).join("") + [1, 5, 10, 15].filter((v) => v <= K).map((v) => text(L + (v - 0.5) * w, H - 14, v)).join("") + text(L + (W - L) / 2, H - 1, "number of the look")];
  });
  key(box, [["f4", "saw a plume", "band"], ["muted", "saw nothing", "band"], ["rule", "no look: masked", "band"]]); const out = quiet(box), go = () => { p.redraw(); say(out, [`${count(DATA.looks)} looks`], ` at ${count(S.length)} sources, in a table with ${count(DATA.places)} places. The filter runs down all rows at once.`); }; show = true; pick();
}

// ---- which kind is each source?
function kinds(box, alt) {
  let spot = null, f; const cell = new Map(); DATA.kinds.forEach(([n, s, k]) => { const key = `${n},${s}`, q = cell.get(key) || { n, s, k: 0, m: 0 }; q.k += k; q.m++; cell.set(key, q); }); const D = [...cell.values()];
  const p = plot(box, alt, (W) => { const H = 330, top = Math.max(...D.map((q) => q.n)); f = frame(W, H, [0, top + 1], [0, top + 1], { yticks: [5, 10, 15], left: 30, xticks: [1, 5, 10, 15].map((v) => [v, v]), x: "looks at the source", y: "looks that saw a plume" }); return [H, f.s + D.map((q, i) => { const r = 2.2 + 1.5 * Math.sqrt(q.m), x = f.X(q.n), y = f.Y(q.s), v = q.k / q.m; return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" fill="var(--f1)"/><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" fill="var(--f4)" opacity="${v.toFixed(2)}" stroke="var(--${i === spot ? "ink" : "paper"})" stroke-width="${i === spot ? 2.5 : 0.8}"/>`; }).join("")]; });
  key(box, [["f4", "steady", "dot"], ["f1", "flickering", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = D[spot]; q ? say(out, `${q.m} source${q.m > 1 ? "s" : ""} with ${q.s} of ${q.n} looks: steady with a chance of `, [pct(q.k / q.m)], q.m > 1 ? " on average." : ".") : say(out, "Colours in between are sources that could be either: only ", [pct(DATA.sure)], " are placed with more than 95 %. Touch a dot."); };
  hover(p.svg, (x, y) => { let best = 900; spot = null; D.forEach((q, i) => { const d = (f.X(q.n) - x) ** 2 + (f.Y(q.s) - y) ** 2; if (d < best) { best = d; spot = i; } }); go(); }, () => { spot = null; go(); }); go();
}

// ---- how many kinds? scored on parts of the basin that the fit never saw
function how_many(box, alt) {
  const p = plot(box, alt, (W) => { const D = DATA.gains, H = 210, f = frame(W, H, [-20, 135], [D.length - 0.4, -0.7], { yticks: [], left: 12, xticks: [0, 50, 100].map((v) => [v, v]), x: "nats gained on sources that the fit never saw", y: " " }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`; D.forEach((q, i) => { const y = f.Y(i) + 8; s += label(14, y - 12, q.name) + across(f.X(q.all[1]), f.X(q.all[2]), y, "f4", 3) + q.parts.map((v) => span(f.X(4 * v), y - 5, y + 5, "muted", 1.5)).join("") + dot(f.X(q.all[0]), y, "f4", 5.5); }); return [H, s]; });
  key(box, [["f4", "all four parts of the basin", "dot"], ["muted", "each part, times four"]]); say(quiet(box), "A second kind of source gains ", [`${num(DATA.gains[0].all[0], 0)} nats`], ` over one kind. A third gains ${num(DATA.gains[1].all[0], 0)} more, and not in every part. A whole grid of kinds gains `, [num(DATA.gains[2].all[0], 0)], ` over two.`);
}

// ---- how often a source is seen again, by the time between
const gaps = (box, alt) => byGap(box, alt, DATA.again, { one: ["One kind", "f4", DATA.models.one], two: ["Two kinds", "f4", DATA.models.two], many: ["Many kinds", "f4", DATA.models.many] }, "the model, 90 % of made records");

const FIGURES = { table, kinds, how_many, gaps };
