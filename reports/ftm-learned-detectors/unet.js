// ---- tutorial 16.2: a U-Net on simulated plumes
const D = DATA, FULL = 6;
const shade = (v) => { const a = clamp(v, 0, 1), c = rgb("panel"), o = rgb("f1"); return c.map((x, k) => x + (o[k] - x) * a); }; // from nothing to sure

// ---- what it learns from
function tiles(box, alt) {
  const tools = make("div", box, "tools"), rows = [make("div", box, "row keep"), make("div", box, "row keep")], words = ["the filter's map", "how strange a pixel is", "how bright", "the answer"]; let k = 0;
  const T = D.tiles.map((t) => t.map(opened)), { rows: R, columns: C } = D.tiles[0][0];
  const draws = words.map((w, j) => { const cell = make("div", rows[j >> 1]); make("p", cell, "line", w).style.margin = "0 0 0.2rem"; const label = `${alt}. ${w}`; return j === 2 ? picture(cell, label, R, C, (i) => grey(50 + 20 * T[k][j][i]), () => {}) : j === 3 ? picture(cell, label, R, C, (i) => shade(T[k][j][i]), () => {}) : scene(cell, label, R, C, (i) => T[k][j][i], () => (j ? 3 : FULL), () => [], () => {}); });
  const out = quiet(box); pick(tools, T.map((_, i) => `tile ${i + 1}`), 0, (i) => { k = i; draws.forEach((d) => d()); const on = T[k][3].reduce((a, v) => a + (v > 0.5), 0); say(out, "In the answer of this tile ", [`${count(on)} of ${count(R * C)} pixels`], " are plume. We know it because we put the gas in."); });
}

// ---- the desert
function says(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), { rows, columns } = D.maps.filter, M = Object.fromEntries(Object.entries(D.maps).map(([n, m]) => [n, opened(m)])), names = ["filter", "network", "mask", "light"]; let hit = null, w = 1;
  const hosts = names.map(() => make("div", host)), on = (i) => { hit = i; tell(); }, label = (n) => `${alt}. Shown: ${n}`, marks = () => D.sources;
  const go = [scene(hosts[0], label("the filter's map"), rows, columns, (i) => M.filter[i], () => FULL, marks, (r, c) => on(r * columns + c)), scene(hosts[1], label("the network's probability"), rows, columns, (i) => M.network[i], () => 1, marks, (r, c) => on(r * columns + c)), scene(hosts[2], label("the published outlines"), rows, columns, (i) => M.mask[i], () => 1, marks, (r, c) => on(r * columns + c)), picture(hosts[3], label("the light"), rows, columns, (i) => grey(M.light[i]), on)];
  const out = quiet(box), tell = () => say(out, ...[["The filter: orange looks like methane, full colour at 6 noises."], ["The network: full colour where it's ", ["sure"], "."], ["The published outlines."], ["The light itself."]][w], ...(hit == null ? [] : [" This pixel reads ", [`${num(M.filter[hit], 1)} noises`], ", and the network says ", [pc(M.network[hit], 0)], "."]));
  pick(tools, ["the filter", "the network", "published", "the light"], 1, (j) => { w = j; hosts.forEach((h, i) => (h.style.display = i === j ? "" : "none")); go[j](); tell(); });
}

// ---- its probabilities
function trust(box, alt) {
  const T = D.trust.all, E = D.trust.empty; let i = T.length - 3, f; const curve = (S, c) => line(path(S.map((t) => f.X(t.said)), S.map((t) => f.Y(t.was))), c, 2.3) + S.map((t) => dot(f.X(t.said), f.Y(t.was), c, 4)).join("");
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [0, 1.02], [0, 1.02], { yticks: [], left: 48, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), x: "what the network says", y: "share of these pixels with our gas" }); return [H, f.s + rules(f, W, shareRows) + upright(f, H, f.X(T[i].said), "muted") + line(path([f.X(0), f.X(1)], [f.Y(0), f.Y(1)]), "muted", 1.5, 'stroke-dasharray="5 4"') + curve(T, "f4") + curve(E, "f1")]; });
  key(box, [["f4", "everywhere in the clean ground"], ["f1", "where it marks nothing without our leaks"], ["muted", "an honest forecast"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `Where the network says about ${pc(T[i].said, 0)}, `, [pc(T[i].was, 0)], " of the pixels have our gas. Away from what it marks anyway, it's ", [pc(E[i].was, 0)], "."); };
  hover(p.svg, (x) => { i = nearest(T.map((t) => t.said), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, T.length - 1); go(); }); go();
}

// ---- what it needs
function needs(box, alt) { views(box, D.falses.map((k) => `${k} false finds`), 1, D.falses.map((k) => (h) => rowsOf(h, alt, D.rows[k].map((r, i) => ({ ...r, colour: i === 0 ? "f4" : i === 1 ? "f1" : "f3" })), { x: NEEDS, first: 1, ticks: range(NEEDS[0], NEEDS[1], NEEDS[1] > 450 ? 200 : 100).filter((v) => v <= NEEDS[1]).map((v) => [v, count(v)]), xlab: "leak that is found half of the time, kg/h", none: "above 2,200", tell: leaks }))); }
const all = D.falses.flatMap((k) => D.rows[k].flatMap((r) => [r.half, ...r.likely].filter((v) => v != null))), NEEDS = [0, Math.ceil(Math.max(...all) / 100) * 106];

// ---- upside down
function turned(box, alt) {
  views(box, ["the network", "the filter"], 0, ["desert", "filter"].map((n) => (h) => { const t = D.turned[n], net = n === "desert", x = net ? t.lines.map((v) => 1 / (1 + Math.exp(-v))) : t.lines, keep = x.map((v, i) => (net ? t.lines[i] >= -4 && t.lines[i] <= 6 : v >= 2 && v <= 5)), at = (a) => a.filter((_, i) => keep[i]), X = at(t.lines), up = at(t.counts), down = at(t.under), top = Math.max(...up, ...down);
    curves(h, `${alt}. Shown: ${n}`, { x: X, first: nearest(X, net ? 0 : 2.6), ticks: net ? [-4, -2, 0, 2, 4, 6].map((v) => [v, pc(1 / (1 + Math.exp(-v)), Math.abs(v) > 3 ? 1 : 0)]) : [2, 3, 4, 5].map((v) => [v, String(v)]), xlab: net ? "the line, as a probability" : "the line, in noises", ylab: "finds in clean ground", y: [0, top * 1.05], rows: [0, 0.25, 0.5, 0.75, 1].map((s) => Math.round(s * top)).map((v) => [v, count(v)]), lines: () => [{ y: up, colour: "f1" }, { y: down, colour: "f4" }], keys: [["f1", "the ground as it is"], ["f4", "the ground upside down, where nothing is gas"]], tell: (i) => [`With the line at ${net ? pc(1 / (1 + Math.exp(-X[i])), 1) : `${num(X[i], 1)} noises`}: `, [`${up[i]} finds`], ` as it is, ${down[i]} upside down.`] }); }));
}

const FIGURES = { tiles, says, trust, needs, turned };
