// ---- tutorial 14.6: from the background's error to the kilograms
const [NX, NY] = D.size, NONE = -32768, two = (v) => Number(v.toPrecision(2)), kg = (v) => `${count(v)} kg`;

// ---- the two errors in each band, and how they go together
function bands(box, alt) {
  const X = D.nm; let i = nearest(X, 2320), f;
  const p = plot(box, alt, (W) => { const H = 230; f = frame(W, H, [X[0], X.at(-1)], [0, 4.3], { yticks: [0, 1, 2, 3, 4], left: 30, xticks: [2200, 2250, 2300, 2350].map((v) => [v, count(v)]), x: "wavelength, nm", y: "typical error, % of the light" }); const px = X.map(f.X); return [H, f.s + boxed("ba", f, W, H, line(path(px, D.noise.map((v) => f.Y(100 * v))), "f4", 2.4) + line(path(px, D.miss.map((v) => f.Y(100 * v))), "f1", 2.8)) + upright(f, H, px[i], "ink")]; });
  key(box, [["f1", "all that the background misses"], ["f4", "the camera's noise alone"]]);
  const q = plot(box, alt, (W) => { const H = 170, f2 = frame(W, H, [X[0], X.at(-1)], [-0.6, 1.05], { yticks: [-0.5, 0, 0.5, 1], digits: 1, left: 30, xticks: [2200, 2250, 2300, 2350].map((v) => [v, count(v)]), x: "the other band, nm", y: "how the errors go together with the chosen band's" }), w = (W - f2.L - f2.R) / X.length; return [H, f2.s + D.together[i].map((v, k) => `<rect x="${(f2.X(X[k]) - w * 0.4).toFixed(1)}" width="${(w * 0.8).toFixed(1)}" y="${Math.min(f2.Y(v), f2.Y(0)).toFixed(1)}" height="${Math.abs(f2.Y(v) - f2.Y(0)).toFixed(1)}" fill="var(--${k === i ? "ink" : v > 0 ? "f1" : "f4"})"/>`).join("") + zero(f2, W)]; }), out = quiet(box);
  const go = () => { p.redraw(); q.redraw(); say(out, `At ${count(X[i])} nm the camera's noise is `, [`${num(100 * D.noise[i], 1)} %`], " and the background misses ", [`${num(100 * D.miss[i], 1)} %`], "."); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go();
}

// ---- one pixel
function bar(box, alt) {
  const tools = make("div", box, "tools"), K = { noise: "the noise alone", both: "one error bar for the scene", each: "an error bar for each pixel" }; let k = "noise";
  const p = plot(box, alt, (W) => { const B = D.pixels[k].groups, H = 300, most = Math.max(...B.map((b) => b[1])), top = most > 1600 ? 3200 : 1600, t = [0, 1, 2, 3, 4].map((v) => (v * top) / 4), f = frame(W, H, [0, top], [0, top], { yticks: t, left: 42, xticks: t.map((v) => [v, count(v)]), x: "the error bar says, ppm·m", y: "the false gas is, ppm·m" }); return [H, f.s + line(path([f.X(0), f.X(top)], [f.Y(0), f.Y(top)]), "ink", 1.2, 'stroke-dasharray="4 3"') + boxed("br", f, W, H, B.map((b) => dot(f.X(b[0]), f.Y(b[1]), "f1", 5)).join(""))]; });
  key(box, [["f1", "a tenth of the pixels, from sure to unsure", "dot"], ["ink", "honest"]]); const out = quiet(box);
  choose(tools, Object.entries(K), "noise", (n) => { k = n; p.redraw(); const v = D.pixels[k]; say(out, "Of the ranges that should hold 95 % of the pixels, ", [`${num(100 * v.inside, 0)} %`], " do. Above three error bars, where a normal law has 1 pixel in 740, we find ", [`1 in ${count(two(1 / v.three))}`], "."); })();
}

// ---- how far the errors reach
function reach(box, alt) {
  const tools = make("div", box, "tools"), G = unpack(D.gas, Int16Array); let day = "here";
  const m = scene(box, alt, NX, NY, (i, c) => (G[i] === NONE ? c.out : gasInk(c, G[i] * 10, 2000)), () => {});
  const p = plot(box, alt, (W) => { const H = 210, f = frame(W, H, [0, 1200], [-0.1, 1], { yticks: [0, 0.5, 1], digits: 1, left: 30, xticks: [0, 300, 600, 900, 1200].map((v) => [v, count(v)]), x: "distance between two pixels, m", y: "how their false gas goes together" }), d = D[day].across.map((_, i) => f.X(30 * i)); return [H, f.s + zero(f, W) + boxed("re", f, W, H, line(path(d, D[day].across.map(f.Y)), "f1", 2.6) + line(path(d, D[day].along.map(f.Y)), "f4", 2.6))]; });
  key(box, [["f1", "side by side"], ["f4", "one above the other"]]); const out = quiet(box);
  choose(tools, [["here", "26 April"], ["away", "3 May, the same fields"]], "here", (k) => { day = k; m.go(); p.redraw(); say(out, "Two pixels next to each other share ", [pc(D[k].across[1], 0)], " and ", [pc(D[k].along[1], 0)], " of their error; 300 m apart ", [pc(D[k].across[10], 0)], " and ", [pc(D[k].along[10], 0)], ". The map is the false gas of 26 April."); })();
}

// ---- squares
function squares(box, alt) {
  const S = D.squares, X = S.map((r) => lg(r[0])); let i = 4, f;
  const p = plot(box, alt, (W) => { const H = 280; f = frame(W, H, [-0.04, X.at(-1) + 0.04], [1.3, 3.1], { yticks: [], left: 56, xticks: [1, 2, 4, 8, 20].map((v) => [lg(v), `${count(30 * v)} m`]), x: "side of the square", y: "false gas in the mean of the square, ppm·m" }); const px = X.map(f.X), y = (k) => S.map((r) => f.Y(lg(r[k]))); return [H, f.s + rules(f, W, [30, 100, 300, 1000].map((v) => [lg(v), count(v)])) + boxed("sq", f, W, H, line(path(px, y(2)), "f4", 2.2) + line(path(px, y(3)), "f3", 2.2) + line(path(px, y(1)), "f1", 2.8)) + S.map((r, k) => dot(px[k], f.Y(lg(r[1])), "f1", k === i ? 6 : 3.4)).join("")]; });
  key(box, [["f1", "what it is"], ["f3", "what the errors' reach says"], ["f4", "if every pixel erred on its own"]]); const out = quiet(box);
  const go = () => { p.redraw(); const r = S[i]; say(out, `The mean of ${r[0]} × ${r[0]} pixels is off by `, [gasWords(two(r[1]))], ". If pixels erred on their own it would be ", [gasWords(two(r[2]))], "; the reach of the errors says ", [gasWords(two(r[3]))], "."); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, S.length - 1); go(); }); go();
}

// ---- totals
function total(box, alt) {
  const T = D.totals, v = D.places.map((r) => r[0] - T.mean), top = Math.max(...v.map(Math.abs)), step = [10, 20, 25, 50, 100, 200, 250, 500, 1000].find((s) => top / s < 13) || 2000, n = Math.ceil(top / step), tick = [1000, 500, 200, 100, 50, 20, 10].find((t) => 2 * t <= n * step), bins = range(-n, n - 1, 1).map((k) => v.filter((x) => x >= k * step && x < (k + 1) * step).length), law = (x, sd) => (v.length * step * Math.exp(-0.5 * (x / sd) ** 2)) / sd / Math.sqrt(2 * Math.PI);
  const p = plot(box, alt, (W) => { const H = 280, hi = Math.max(...bins, law(0, T.together), law(0, T.alone)) * 1.05, f = frame(W, H, [-n * step, n * step], [0, hi], { yticks: [], left: 6, xticks: [-2, -1, 0, 1, 2].map((q) => [q * tick, count(q * tick)]), x: "false gas summed over a plume's outline, kg", y: "places" }), xs = range(0, 200, 1).map((k) => -n * step + (k * 2 * n * step) / 200); return [H, f.s + boxed("to", f, W, H, bins.map((b, k) => { const x = f.X((k - n) * step); return `<rect x="${(x + 1).toFixed(1)}" width="${(f.X((k - n + 1) * step) - x - 2).toFixed(1)}" y="${f.Y(b).toFixed(1)}" height="${(f.Y(0) - f.Y(b)).toFixed(1)}" fill="var(--f1)" opacity="0.45"/>`; }).join("") + line(path(xs.map(f.X), xs.map((x) => f.Y(law(x, T.alone)))), "f4", 2.2) + line(path(xs.map(f.X), xs.map((x) => f.Y(law(x, T.together)))), "f3", 2.4))]; });
  key(box, [["f1", `${count(v.length)} places without a leak`, "band"], ["f4", "if every pixel erred on its own"], ["f3", "with the reach of the errors"]]); const out = quiet(box);
  say(out, "The sum is off by ", [`± ${kg(two(T.is_))}`], ". The sum of single pixels promises ", [`± ${kg(two(T.alone))}`], ", and with the reach of the errors it's ", [`± ${kg(two(T.together))}`], `. The leak itself would have ${kg(two(T.true))} in this outline.`);
}

const FIGURES = { bands, bar, reach, squares, total };
