// ---- tutorial 14.5: simulated pixels first, real ones after
const WAYS = { nothing: ["real pixels alone", "f4"], simulated: ["simulated first", "f3"], "simulated, shifted": ["simulated, then only the mean error", "muted"], "another place": ["another place first", "f1"], "another place, shifted": ["another place, then only the mean error", "ink"], line: ["a straight line on real pixels", "f2"] }, NS = [...new Set(D.rows.map((r) => r.n))], FROM = ["everywhere", "one corner"];
const pool = (from, n) => D.rows.filter((r) => r.where === FROM[from] && r.n === n), middle = (from, n, w) => { const v = pool(from, n).map((r) => r[w]); return v.reduce((a, b) => a + b, 0) / v.length; };

// ---- a pixel that never was
function mixer(box, alt) {
  const tools = make("div", box, "tools"), names = Object.keys(D.surfaces), WIN = D.nm.map((_, i) => i).filter((i) => D.nm[i] > 2000), X = WIN.map((i) => D.nm[i]); let a = names[0], b = names[3];
  const share = slider(tools, "Share of the first surface", 0, 1, 0.05, 0.6, (v) => pc(v, 0)), shade = slider(tools, "Brightness", D.shade[0], D.shade[1], 0.05, 1, (v) => `${num(v, 2)} times`), wet = slider(tools, "Water vapour", 0, D.water.length - 1, 1, 2, (v) => `${num(D.water[v], 1)} times the standard`);
  const y = () => WIN.map((i) => D.sun[i] * shade.value * (share.value * D.surfaces[a][i] + (1 - share.value) * D.surfaces[b][i]) * D.air[wet.value][i]);
  const p = plot(box, alt, (W) => { const H = 270, top = 14, f = frame(W, H, [X[0], X.at(-1)], [0, top], { yticks: [0, 4, 8, 12], left: 30, xticks: [2100, 2200, 2300].map((v) => [v, count(v)]), x: "wavelength, nm", y: "light, mW m⁻² nm⁻¹ sr⁻¹" }), px = X.map(f.X), q = (k) => WIN.map((i) => f.Y(D.real[k][i])); return [H, f.s + boxed("mx", f, W, H, fill(area(px, q(0), q(2)), "ink", 0.13) + line(path(px, y().map(f.Y)), "f3", 2.8))]; });
  key(box, [["f3", "the pixel you made"], ["ink", "nine tenths of the real pixels", "band"]]); const out = quiet(box);
  const go = () => { [share, shade, wet].forEach((s) => s.put()); p.redraw(); const v = y(), n = WIN.filter((i, k) => v[k] >= D.real[0][i] && v[k] <= D.real[2][i]).length / WIN.length; say(out, n === 1 ? "This pixel could be in the city." : n > 0 ? "Partly outside of what the city shows." : "The city has hardly a pixel like this.", " The network has seen ", [count(D.made)], " of these before it sees a real one."); };
  const t1 = make("div", box, "tools"), t2 = make("div", box, "tools"); make("span", t1, "", "First surface"); choose(t1, names.map((n) => [n, n]), a, (n) => { a = n; go(); })(); make("span", t2, "", "Second surface"); choose(t2, names.map((n) => [n, n]), b, (n) => { b = n; go(); })();
  [share, shade, wet].forEach((s) => { s.input.oninput = go; });
}

// ---- the error against the number of real pixels
function curves(box, alt) {
  const tools = make("div", box, "tools"); let i = 1, from = 0, f; const have = () => NS.filter((n) => pool(from, n).length), X = NS.map(lg);
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [X[0] - 0.05, X.at(-1) + 0.05], [0.2, 1.25], { yticks: [], left: 44, xticks: [10, 100, 1000, 10000].map((v) => [lg(v), count(v)]), x: "real pixels of the city that the network may learn from", y: "the miss, % of the light" }); const y = (v) => f.Y(lg(100 * v)); return [H, f.s + rules(f, W, [2, 3, 5, 10, 15].map((v) => [lg(v), `${v} %`])) + boxed("cu", f, W, H, Object.entries(WAYS).map(([k, [, c]]) => line(path(have().map((n) => f.X(lg(n))), have().map((n) => y(middle(from, n, k)))), c, 2.6) + D.rows.filter((r) => r.where === FROM[from]).map((r) => `<circle cx="${f.X(lg(r.n)).toFixed(1)}" cy="${y(r[k]).toFixed(1)}" r="2" fill="var(--${c})"/>`).join("")).join("")) + upright(f, H, f.X(X[i]), "ink")]; });
  key(box, Object.values(WAYS).map(([w, c]) => [c, w])); const out = quiet(box);
  const go = () => { i = Math.min(i, have().length - 1); p.redraw(); const n = NS[i], v = (w) => [`${num(100 * middle(from, n, w), 1)} %`]; say(out, `With ${count(n)} real pixels: `, v("nothing"), " from real pixels alone, ", v("simulated"), " after simulated ones, ", v("another place"), " after another place, and ", v("simulated, shifted"), " if the simulated network learns only the mean error."); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); });
  pick(tools, ["pixels from all over the city", "all from one corner"], 0, (n) => { from = n; go(); });
}

// ---- before and after
function starts(box, alt) {
  const tools = make("div", box, "tools"); let after = 0; const K = () => (after ? ["simulated, shifted", "another place, shifted", "simulated", "another place", "nothing", "line"] : ["simulated", "another place"]), v = (k) => (after ? middle(1, 100, k) : D.untouched[k]);
  const rows = () => K().map((k) => [WAYS[k][0], v(k), WAYS[k][1], `${num(100 * v(k), 1)} %`]);
  const p = lying(box, alt, rows, () => Math.max(D.untouched.simulated, middle(1, 100, "line")), "the miss, % of the light"), out = quiet(box);
  pick(tools, ["before any real pixel", "after 100 real pixels from one corner"], 0, (n) => { after = n; p.redraw(); say(out, n ? "A hundred pixels are nine hectares, a park or a few blocks." : "Never shown the city, both are far off."); });
}

const FIGURES = { mixer, curves, starts };
