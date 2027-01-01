// ---- tutorial 12.3: the covariance
const D = DATA, B = D.values.length, WAYS = [["plain", "muted", "as it is"], ["shrunk", "f1", "shrunk, Ledoit and Wolf's pull"], ["low rank", "f4", "ten patterns and the instrument's noise"], ["noise added", "f3", "the instrument's noise added"]];

// ---- how much light each pattern moves, and how much of the filter's hearing it brings
function values(box, alt) {
  const L = D.values.map(lg), all = D.values.reduce((a, b) => a + b, 0), F = lg(D.floor); let i = 0, f;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [0, B + 1], [-6.2, 0.6], { yticks: [], left: 48, xticks: [1, 10, 20, 30, 40, 50].map((v) => [v, count(v)]), x: "pattern, from the strongest", y: "how much ln(light) varies along it (variance)" }); const px = L.map((_, k) => f.X(k + 1)); return [H, f.s + rules(f, W, [[-6, "10⁻⁶"], [-4, "10⁻⁴"], [-2, "0.01"], [0, "1"]]) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(F)}" y2="${f.Y(F)}" stroke="var(--f3)" stroke-width="1.6" stroke-dasharray="5 4"/>` + upright(f, H, px[i], "ink") + px.map((x, k) => dot(x, f.Y(L[k]), "f4", 1.8 + 14 * Math.sqrt(D.speaks[k]) * 0.6)).join("")]; });
  key(box, [["f4", "a pattern; the larger the dot, the more it helps to hear methane", "dot"], ["f3", "the instrument's own noise"]]); const out = quiet(box), go = () => { p.redraw(); const share = D.values[i] / all; say(out, `Pattern ${i + 1} holds `, [pc(share, share < 0.0095 ? 3 : 1)], " of the variance and brings ", [pc(D.speaks[i])], ` of what the filter hears. The first ${D.rank} together bring ${pc(D.speaks.slice(0, D.rank).reduce((a, b) => a + b, 0), 0)}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - 1, 0, B - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B - 1); go(); }); go();
}

// ---- few pixels
function few(box, alt) {
  const tools = make("div", box, "tools"), N = D.pixels, L = N.map(lg), worlds = ["desert", "bell"]; let w = "desert", i = N.indexOf(120), f;
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [L[0] - 0.05, L.at(-1) + 0.05], [0.98, 3.6], { yticks: [], left: 40, xticks: [30, 100, 300, 1000, 5000, 20000].map((v) => [lg(v), count(v)]), x: "pixels that the covariance is learned from", y: "noise, against knowing the ground perfectly" }); const px = L.map(f.X), dots = D.theory.map((t, k) => [px[k], t]).filter(([, t]) => t);
    return [H, f.s + rules(f, W, [1, 1.5, 2, 2.5, 3, 3.5].map((v) => [v, num(v, 1)])) + upright(f, H, px[i], "ink") + boxed("fe", f, W, H, WAYS.map(([n, c]) => { const at = N.map((_, k) => k).filter((k) => D.few[w][k][n]), x = at.map((k) => px[k]), q = (j) => at.map((k) => f.Y(D.few[w][k][n][0][j])); return fill(area(x, q(1), q(2)), c, 0.13) + line(path(x, q(0)), c, 2.2); }).join("") + line(path(dots.map(([x]) => x), dots.map(([, t]) => f.Y(t))), "ink", 1.5, 'stroke-dasharray="4 3"'))]; });
  key(box, [...WAYS.map(([, c, t]) => [c, t]), ["ink", "Reed, Mallett and Brennan's rule, for the plain one"]]); const out = quiet(box);
  const go = () => { p.redraw(); const R = D.few[w][i]; say(out, `${count(N[i])} pixels: `, ...WAYS.flatMap(([n], k) => (R[n] ? [k ? ", " : "", n + " ", [`${num(R[n][0][0], 2)} times`]] : ["the plain one can't be inverted"])), " the least noise."); };
  pick(tools, ["the real desert", "a desert made of bell curves"], 0, (k) => { w = worlds[k]; go(); }); hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, N.length - 1); go(); });
}

// ---- how hard to pull
function pull(box, alt) {
  const tools = make("div", box, "tools"), counts = Object.keys(D.sweep), L = D.pulls.map(lg); let n = "120", i = 16, f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-6, 0], [0.98, 3.15], { yticks: [], left: 40, xticks: [[-6, "10⁻⁶"], [-4, "10⁻⁴"], [-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"]], x: "pull towards the simple shape", y: "noise, against knowing the ground perfectly" }); const y = D.sweep[n], px = L.map(f.X), a = lg(D.picked[n]); return [H, f.s + rules(f, W, [1, 1.5, 2, 2.5, 3].map((v) => [v, num(v, 1)])) + boxed("pu", f, W, H, line(path(px, y.map(f.Y)), "f4", 2.4) + dot(px[i], f.Y(y[i]), "f4", 5)) + dot(f.X(a), f.Y(between(L, y, a)), "f1", 6.5)]; });
  key(box, [["f4", "every pull"], ["f1", "the one that Ledoit and Wolf's formula picks", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const y = D.sweep[n], b = y.indexOf(Math.min(...y)), t = D.picked[n]; say(out, `A pull of ${D.pulls[i].toPrecision(1)} gives `, [`${num(y[i], 2)} times`], ` the least noise. The best is ${num(y[b], 2)}, at about ${D.pulls[b].toPrecision(1)}. The formula picks ${num(t, 3)} and gets `, [num(between(L, y, lg(t)), 2)], "."); };
  pick(tools, counts.map((c) => `${count(+c)} pixels`), counts.indexOf("120"), (k) => { n = counts[k]; i = D.sweep[n].indexOf(Math.min(...D.sweep[n])); go(); }); hover(p.svg, (x) => { i = nearest(L, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, L.length - 1); go(); });
}

// ---- the maps
function maps(box, alt) {
  const tools = make("div", box, "tools"), C = D.crop, names = ["plain", "shrunk", "low rank", "noise added", "all pixels"], V = Object.fromEntries(names.map((w) => [w, signed(C.maps[w].values, C.maps[w].scale)])); let w = "plain", hit = null;
  const go = scene(box, alt, C.rows, C.columns, (i) => V[w][i], () => 3000, () => C.marks, (r, c) => { hit = [r, c]; tell(); }); key(box, [["f1", "gas, full colour at 3,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { const [real, says] = D.says[w].map((v) => v * D.best); say(out, `Learned from ${w === "all pixels" ? count(D.clean) : D.few_pixels} pixels. Its noise is `, [`${about(real)} ppm m`], ", and it believes ", [about(says)], "."); if (hit) out.append(` This pixel reads ${count(V[w][hit[0] * C.columns + hit[1]])} ppm m.`); };
  pick(tools, ["plain", "shrunk", "low rank", "noise added", "all pixels"], 0, (k) => { w = names[k]; go(); tell(); });
}

const FIGURES = { values, few, pull, maps };
