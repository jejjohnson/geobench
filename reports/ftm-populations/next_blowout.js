// ---- tutorial 28.4: the largest leak that is still to come
const D = DATA, C = D.campaigns, YEARS = { "2019": "2019", "2020_2021": "2020 and 2021", "2024": "2024", "2019_even": "half of 2019", "2019_odd": "the other half" }, K = ["2019", "2020_2021", "2024"], COL = ["f1", "f2", "f4"];
const tons = (v) => `${num(v / 1000, v < 1e4 ? 1 : 0)} t/h`, T3 = [500, 1000, 2000, 5000, 10000, 20000, 50000, 1e5].map((v) => [lg(v), v < 1000 ? "0.5" : short(v / 1000)]);

// how large is the reading that comes once in so many hours?
function level(box, alt) {
  const tools = make("div", box, "tools"); let k = "2019", go; pick(tools, ["2019", "2020–21", "2024"], 0, (i) => { k = K[i]; go && go(); }); const H = D.hours, x = [lg(1), lg(1e4)], cap = (v) => clamp(lg(v), lg(500), lg(2e5));
  let i = nearest(H, 1000), f; const p = plot(box, alt, (W) => { const c = C[k], h = 300, col = "f1", at = range(0, H.length - 1, 1).filter((j) => H[j] <= 1e4 * 1.01 && Number.isFinite(c.level[j][0])); f = frame(W, h, x, [lg(500), lg(2e5)], { yticks: [], left: 40, xticks: [[1], [10], [100], [1000], [10000, "10,000"]].map(([v, w]) => [lg(v), w || short(v)]), x: "hours in the air", y: "t/h, passed once in that time" });
    return [h, f.s + rules(f, W, T3) + fill(area(at.map((j) => f.X(lg(H[j]))), at.map((j) => f.Y(cap(c.level[j][0]))), at.map((j) => f.Y(cap(c.level[j][2])))), col, 0.2) + line(path(at.map((j) => f.X(lg(H[j]))), at.map((j) => f.Y(cap(c.level[j][1])))), col, 2.3) + c.largest.map((v, j) => [c.hours / (j + 0.5), v]).filter(([t, v]) => t >= 1 && v > 500).map(([t, v]) => dot(f.X(lg(t)), f.Y(lg(v)), "ink", 2.6)).join("") + line(path([f.X(lg(H[i])), f.X(lg(H[i]))], [f.T, h - f.B]), "muted", 1.2, 'stroke-dasharray="4 3"')]; });
  key(box, [["ink", "readings that came", "dot"], ["f1", "the tail, and its range"]]); const out = quiet(box); go = () => { p.redraw(); const c = C[k], q = c.level[i]; say(out, `From ${YEARS[k]} (${num(c.hours, 0)} hours in the air, the largest reading ${tons(c.largest[0])}): once in ${short(H[i])} hours a reading above `, [tons(q[1])], ` (${num(q[0] / 1000, 1)} to ${num(q[2] / 1000, q[2] > 1e4 ? 0 : 1)}).`); };
  const last = H.findLastIndex((v) => v <= 1e4 * 1.01); hover(p.svg, (v) => { i = clamp(nearest(H, 10 ** f.back(v)), 2, last); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 2, last); go(); }); go();
}

// the shape of the tail, for each place to start it
function shapes(box, alt) {
  const rows = K.flatMap((k, j) => C[k].thresholds.map((t) => ({ k, t, colour: COL[j] }))), at = [...new Set(rows.map((r) => r.t.threshold))]; let i = 2, f; const off = (r) => (K.indexOf(r.k) - 1) * 9, p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-0.5, at.length - 0.5], [-0.48, 1], { yticks: [], left: 40, xticks: at.map((v, j) => [j, short(v)]), x: "the tail starts at, kg/h", y: "shape ξ of the tail" }); const X = (r) => f.X(at.indexOf(r.t.threshold)) + off(r);
    return [H, f.s + rules(f, W, [-0.25, 0, 0.25, 0.5, 0.75].map((v) => [v, num(v, 2)])) + line(path([f.X(-0.5), f.X(at.length - 0.5)], [f.Y(0), f.Y(0)]), "muted", 1.5) + rows.map((r, j) => `<line x1="${X(r)}" x2="${X(r)}" y1="${f.Y(r.t.shape[0])}" y2="${f.Y(r.t.shape[2])}" stroke="var(--${r.colour})" stroke-width="5" opacity="0.3"/>` + dot(X(r), f.Y(r.t.shape[1]), r.colour, j === i ? 7 : 5)).join("")]; });
  key(box, K.map((k, j) => [COL[j], YEARS[k], "dot"])); const out = quiet(box), go = () => { p.redraw(); const r = rows[i]; say(out, `${YEARS[r.k]}, ${some(r.t.over, "reading")} above ${kgh(r.t.threshold)}: shape `, [num(r.t.shape[1], 2)], ` (${num(r.t.shape[0], 2)} to ${num(r.t.shape[2], 2)}).`); };
  hover(p.svg, (x) => { i = nearest(rows.map((r) => f.X(at.indexOf(r.t.threshold)) + off(r)), x); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}

// one campaign foretells the largest reading of another
function carried(box, alt) {
  const rows = D.forecasts.map((q) => ({ words: `${YEARS[q.learn]} → ${YEARS[q.test]}`, r: q.range.map(lg), mark: lg(q.came), q, colour: q.came >= q.range[0] && q.came <= q.range[2] ? "f4" : "f1" }));
  spans(box, alt, rows, { x: [lg(2000), lg(50000)], ticks: [[2000, "2"], [5000, "5"], [10000, "10"], [20000, "20"], [50000, "50"]].map(([v, w]) => [lg(v), w]), xlab: "largest reading of the campaign, t/h", first: 2, keys: [["f4", "forecast that holds", "dot"], ["f1", "forecast that fails", "dot"], ["ink", "what came"]], tell: (r) => [`From ${YEARS[r.q.learn]}, the largest reading in the ${num(r.q.hours, 0)} hours of ${YEARS[r.q.test]} should be `, [tons(r.q.range[1])], ` (${num(r.q.range[0] / 1000, 1)} to ${num(r.q.range[2] / 1000, 0)}). `, [`${tons(r.q.came)} came`], "."] });
}

// what the second look says, minutes later
function again(box, alt) {
  const A = [...D.looks.groups, D.looks.top], B = [...D.made_looks.groups, D.made_looks.top], names = ["< 100", "–200", "–400", "–800", "> 800", "top tenth"]; let i = 5, f; const y = (v) => f.Y(clamp(lg(v), lg(0.25), lg(4)));
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-0.5, 5.5], [lg(0.25), lg(4)], { yticks: [], left: 40, xticks: names.map((n, j) => [j, n]), x: "first reading, kg/h", y: "second reading over the first" }); return [H, f.s + rules(f, W, [[0.25, "¼"], [0.5, "½"], [1, "1"], [2, "2"], [4, "4"]].map(([v, w]) => [lg(v), w])) + line(path([f.X(-0.5), f.X(5.5)], [y(1), y(1)]), "muted", 1.5) + [[A, "f4", -6], [B, "f1", 6]].flatMap(([q, c, d]) => q.map((g, j) => `<line x1="${f.X(j) + d}" x2="${f.X(j) + d}" y1="${y(g.middle[0])}" y2="${y(g.middle[1])}" stroke="var(--${c})" stroke-width="5" opacity="0.3"/>` + dot(f.X(j) + d, y(g.ratio), c, j === i ? 7 : 5))).join("")]; });
  key(box, [["f4", "the real second look", "dot"], ["f1", "what our law expects", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const a = A[i], b = B[i]; say(out, `First reading ${i === 5 ? `in the top tenth (above ${kgh(a.line)})` : ["below 100", "100 to 200", "200 to 400", "400 to 800", "above 800"][i] + " kg/h"}, ${a.looks} looks: the second one is `, [num(a.ratio, 2)], ` of the first in the middle, and lower in `, [pc(a.lower, 0)], ` of them. Our law expects ${num(b.ratio, 2)} and ${pc(b.lower, 0)}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, 5); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 5); go(); }); go();
}

// the largest number of the table, and the leak behind it
function record(box, alt) {
  const B = D.behind, rows = [{ words: "the largest reading", r: B.reading, mark: C["2024"].largest[0], colour: "f4", t: "the largest reading of a campaign like ours" }, { words: "the leak behind it", r: B.leak, colour: "f1", t: "the leak behind that reading" }, { words: "the largest leak below the plane", r: B.largest, colour: "f1", t: "the largest leak that the plane flew over" }];
  spans(box, alt, rows.map((r) => ({ ...r, r: r.r.map(lg), mark: r.mark && lg(r.mark), q: r.r })), { x: [lg(300), lg(10000)], ticks: [[300, "0.3"], [1000, "1"], [3000, "3"], [10000, "10"]].map(([v, w]) => [lg(v), w]), xlab: "t/h, in campaigns that our law makes", first: 1, keys: [["ink", "what came in 2024"], ["f4", "a reading", "dot"], ["f1", "a leak", "dot"]], tell: (r) => [`Under our law, ${r.t} has `, [tons(r.q[1])], ` (${num(r.q[0] / 1000, 1)} to ${num(r.q[2] / 1000, 1)}).`] });
}

const FIGURES = { level, shapes, carried, again, record };
