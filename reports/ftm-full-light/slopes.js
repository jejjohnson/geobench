// ---- tutorial 9.5: slopes, and a copy of the model
const D = DATA;

// ---- what a kilogram does, layer by layer
function kernels(box, alt) {
  const names = Object.keys(D.kernels); let i = 0, f;
  const inks = { "Sentinel-2 B12": "muted", EMIT: "f4", "Tanager-1": "f5", TROPOMI: "f1", "a colour between the lines": "f3", "Sentinel-2 B11": "muted", GHGSat: "f2" }, shown = ["Sentinel-2 B12", "EMIT", "TROPOMI", "GHGSat", "a colour between the lines"].filter((n) => names.includes(n));
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [0, 1.65], [0, 30], { yticks: [0, 5, 10, 15, 20, 25, 30], left: 28, xticks: [0, 0.5, 1, 1.5].map((v) => [v, num(v, 1)]), x: "1 kg here, against 1 kg spread over the whole column", y: "altitude, km" }); const Y = D.z.map(f.Y); return [H, f.s + upright(f, H, f.X(1), "muted") + boxed("ke", f, W, H, shown.map((n) => line(path(D.kernels[n].ratio.map(f.X), Y), inks[n], 2.6)).join("")) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(D.z[i])}" y2="${f.Y(D.z[i])}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>`]; });
  key(box, shown.map((n) => [inks[n], n])); const out = quiet(box);
  const go = () => { p.redraw(); const r = (n) => [num(D.kernels[n].ratio[i], 2)]; say(out, `At ${num(D.z[i], 1)} km a kilogram of methane counts `, r("EMIT"), " times the average for EMIT, ", r("TROPOMI"), " for TROPOMI, and ", r("a colour between the lines"), " for a colour between the lines."); };
  hover(p.svg, (x, y) => { i = nearest(D.z, f.up(y)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, D.z.length - 1); go(); }); go();
}

// ---- the copy itself: 6 numbers in, 11 channels out, tanh between
const layerOf = (l, x) => l.w.map((row, k) => row.reduce((a, w, j) => a + w * x[j], l.b[k]));
function copy(x) {
  let h = x.map((v, k) => (2 * (v - D.low[k])) / (D.high[k] - D.low[k]) - 1);
  D.net.layers.forEach((l, k) => { h = layerOf(l, h); if (k < D.net.layers.length - 1) h = h.map(Math.tanh); });
  return h.map((v, k) => D.net.mean[k] + D.net.spread[k] * v);
}
function network(box, alt) {
  const tools = make("div", box, "tools"), start = { plume: 0, methane: 1, water: 1, warmer: 0, pressure: 1, sun: 35 }, words = { plume: "Plume at the ground", methane: "Methane of the air", water: "Water vapour", warmer: "Air warmer by", pressure: "Pressure at the ground", sun: "Sun, from straight up" }, steps = { plume: 100, methane: 0.01, water: 0.05, warmer: 1, pressure: 0.01, sun: 1 };
  const show = { plume: (v) => `${count(v)} ppm m`, methane: (v) => `${num(1.9 * v, 2)} ppm`, water: (v) => `${num(v, 2)} times normal`, warmer: (v) => `${num(v, 0)} °C`, pressure: (v) => `${num(v, 2)} atm`, sun: (v) => `${num(v, 0)}°` };
  const S = D.names.map((n, k) => slider(tools, words[n], D.low[k], D.high[k], steps[n], start[n], show[n])), base = copy(D.names.map((n) => start[n])).map((v) => 1 - Math.exp(-v)), X = D.centres, b = D.strongest; let now;
  const p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [X[0] - 4, X.at(-1) + 4], [0, 0.65], { yticks: [], left: 40, xticks: [2280, 2300, 2320, 2340].map((v) => [v, count(v)]), x: "wavelength, nm", y: "light that the air takes" }), px = X.map(f.X); return [H, f.s + rules(f, W, [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)])) + line(path(px, base.map(f.Y)), "muted", 1.6, 'stroke-dasharray="4 3"') + boxed("ne", f, W, H, line(path(px, now.map(f.Y)), "f4", 2.4) + px.map((x, k) => dot(x, f.Y(now[k]), "f4", 4)).join(""))]; });
  key(box, [["f4", "now"], ["muted", "an ordinary day, no plume"]]); const out = quiet(box);
  const go = () => { S.forEach((s) => s.put()); const x = S.map((s) => +s.value), y = copy(x); now = y.map((v) => 1 - Math.exp(-v)); const at = D.names.indexOf("plume"), h = x[at] + 500 > D.high[at] ? -1000 : 1000, more = [...x]; more[at] += h / 10; const slope = ((copy(more)[b] - y[b]) / (h / 10)) * 1000; p.redraw(); say(out, `At ${count(Math.round(X[b]))} nm the air takes `, [pc(now[b])], " of the light, and 1,000 ppm m more methane would take ", [pc(1 - Math.exp(-slope), 2)], " of what's left. Your browser just worked that out."); };
  S.forEach((s) => (s.input.oninput = go)); now = base; go();
}

// ---- errors against the number of runs
function learn(box, alt) {
  const tools = make("div", box, "tools"), where = make("div", box, "tools"), ways = [["quadratic", "muted", "a quadratic"], ["values", "f1", "network, values only"], ["values and slopes", "f4", "network, values and slopes"]], what = [["light", "the light"], ["whole", "the plume's slope"]], runs = [...new Set(D.rows.map((r) => r.runs))]; let w = 0, part = "test", i = 1, f;
  const of = (way) => runs.map((n) => D.rows.find((r) => r.runs === n && r.way === way)[part][what[w][0]][0]);
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [lg(runs[0]) - 0.08, lg(runs.at(-1)) + 0.08], [-4.3, 0.1], { yticks: [], left: 52, xticks: runs.map((n) => [lg(n), count(n)]), x: "runs of the full model to learn from", y: "typical error" }); const px = runs.map((n) => f.X(lg(n))); return [H, f.s + rules(f, W, [[-4, "0.01 %"], [-3, "0.1 %"], [-2, "1 %"], [-1, "10 %"], [0, "100 %"]]) + upright(f, H, px[i], "ink") + ways.map(([n, c]) => { const y = of(n).map((v) => f.Y(lg(v))); return line(path(px, y), c, 2.4) + px.map((x, k) => dot(x, y[k], c, 4)).join(""); }).join("")]; });
  key(box, ways.map(([, c, t]) => [c, t])); const out = quiet(box), pr = (v) => [v < 0.00095 ? pc(v, 3) : v < 0.095 ? pc(v, 2) : pc(v, 0)];
  const go = () => { p.redraw(); const [a, b, c] = ways.map(([n]) => of(n)[i]); say(out, `With ${count(runs[i])} runs ${what[w][1]} is typically off by `, pr(a), " with a quadratic, ", pr(b), " with a network that saw values only, and ", pr(c), " with one that saw the slopes too."); };
  pick(tools, what.map(([, t]) => t), 0, (n) => { w = n; go(); }); pick(where, ["inside the box", "15 to 30 °C too warm"], 0, (n) => { part = ["test", "outside"][n]; go(); });
  hover(p.svg, (x) => { i = nearest(runs.map(lg), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, runs.length - 1); go(); });
}

// ---- true slope against said slope
function said(box, alt) {
  const T = D.truth, inks = [["values", "f1", "saw values only"], ["slopes", "f4", "saw the slopes too"]], miss = (n) => T.map((t, i) => D.said[n][i] / t - 1), mid = (v) => { const s = v.map(Math.abs).sort((a, b) => a - b); return s[s.length >> 1]; };
  plot(box, alt, (W) => { const H = 260, f = frame(W, H, [1.2, Math.max(...T) * 1.02], [-0.055, 0.055], { yticks: [], left: 44, xticks: [1.25, 1.5, 1.75, 2, 2.25].filter((v) => v < Math.max(...T)).map((v) => [v, num(v, 2)]), x: "true slope: % of light taken by 1,000 ppm m", y: "slope of the copy, too strong or too weak by" }); return [H, f.s + rules(f, W, [-0.05, -0.025, 0, 0.025, 0.05].map((v) => [v, `${v > 0 ? "+" : ""}${num(100 * v, 1)} %`])) + boxed("sa", f, W, H, inks.map(([n, c]) => miss(n).map((m, i) => `<circle cx="${f.X(T[i]).toFixed(1)}" cy="${f.Y(m).toFixed(1)}" r="2.6" fill="var(--${c})" opacity="0.7"/>`).join("")).join(""))]; });
  key(box, inks.map(([, c, t]) => [c, t, "dot"])); say(quiet(box), "Half of the slopes are off by less than ", [pc(mid(miss("values")), 2)], " for the first network, and by less than ", [pc(mid(miss("slopes")), 2)], " for the second.");
}

const FIGURES = { kernels, network, learn, said };
