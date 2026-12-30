// ---- tutorial 7.2: the wettest five days of the winter in the cell of Seville, mm, and the North Atlantic Oscillation
const [FIRST, LAST] = DATA.years, YEARS = range(FIRST, LAST, 1), COUNT = YEARS.length, TOP = DATA.maxima, UNIT = DATA.unit, T100 = DATA.period, FITS = DATA.fits, DRIVE = DATA.drivers, NAO = DRIVE.nao;
const mm = (v) => `${num(v, 0)} mm`, winter = (y) => `${y - 1}/${String(y).slice(2)}`;
const levelsOf = (draws, T, x) => rangeOf(draws.map((v) => UNIT * levelOf(T, v[0] + x.reduce((s, c, j) => s + c * v[1 + j], 0), Math.exp(v.at(-2)), v.at(-1))));
const tint = (v) => (v < 0 ? "f4" : "f1");   // blue for a negative index, orange for a positive one

// ---- every five days of every winter and the wettest ones: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`), and the index below it
function record(box, alt) {
  const sums = unpack(DATA.sums, Int16Array), wide = sums.length / COUNT, best = YEARS.map((_, i) => { let b = 0; for (let j = 0; j < wide; j++) if (sums[i * wide + j] > sums[i * wide + b]) b = j; return b; }); let i = YEARS.indexOf(2010), f, g;
  const xAt = (n, j) => FIRST + n + 0.1 + (0.8 * j) / wide, marked = () => `<rect x="${f.X(FIRST + i).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--${tint(NAO[i])})" opacity="0.2"/>` + dot(f.X(xAt(i, best[i])), f.Y(TOP[i]), tint(NAO[i]), 5.5);
  const p = plot(box, alt, (W) => { const H = W < 480 ? 290 : 330; f = frame(W, H, [FIRST - 0.5, LAST + 1.5], [0, 212], { yticks: [0, 50, 100, 150, 200], xticks: decades(FIRST, LAST, W), x: "winter, by the year of its January", y: "rain in five days, mm" }); let d = ""; sums.forEach((v, k) => { if (v > 0) d += `M${f.X(xAt(Math.floor(k / wide), k % wide)).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; }); return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + best.map((j, n) => dot(f.X(xAt(n, j)), f.Y(TOP[n]))).join("") + `<g class="now">${marked()}</g>`]; });
  key(box, [["muted", "every five days in a row", "dot"], ["ink", "wettest five days of the winter", "dot"]]);
  const q = plot(box, "The North Atlantic Oscillation of each winter, as bars above and below zero", (W) => { const H = 150; g = frame(W, H, [FIRST - 0.5, LAST + 1.5], [-2.5, 2.5], { yticks: [-2, 0, 2], xticks: decades(FIRST, LAST, W), x: "winter", y: "NAO, mean of December to February" }); const w = 0.7 * (g.X(1) - g.X(0)); return [H, g.s + NAO.map((v, n) => `<rect x="${(g.X(FIRST + n + 0.5) - w / 2).toFixed(1)}" y="${g.Y(Math.max(v, 0)).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.abs(g.Y(0) - g.Y(v)).toFixed(1)}" fill="var(--${tint(v)})" opacity="${n === i ? 1 : 0.6}"/>`).join("")]; });
  key(box, [["f4", "low index: storms come to Iberia"], ["f1", "high index: they pass in the north"]]); const out = quiet(box);
  const go = () => { const now = p.svg.querySelector(".now"); if (now) now.innerHTML = marked(); q.redraw(); say(out, `Winter ${winter(YEARS[i])}: `, [mm(TOP[i])], ` in the wettest five days, with an index of `, [signed(NAO[i])], "."); };
  const move = (n) => { i = clamp(n, 0, COUNT - 1); go(); }; for (const r of [p, q]) { hover(r.svg, (x) => move(Math.floor((r === p ? f : g).back(x)) - FIRST), () => {}); arrows(r.svg, (d) => move(i + d)); } go();
}

// ---- the maxima against the index
function against(box, alt) {
  const D = FITS.nao.kept, xs = range(-2.4, 1.8, 0.1), lines = [2, T100].map((T) => xs.map((x) => levelsOf(D, T, [x]))), w = slider(make("div", box, "tools"), "The index of the winter", -2.4, 1.8, 0.1, -1.5, (v) => signed(v)); let f;
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [-2.5, 1.9], [0, 260], { yticks: [0, 50, 100, 150, 200, 250], xticks: [-2, -1, 0, 1].map((v) => [v, num(v, 0)]), x: "NAO of the winter", y: "wettest five days, mm" }); const px = xs.map(f.X);
    const band = (c, k) => fill(area(px, c.map((r) => f.Y(r[1])), c.map((r) => f.Y(r[2]))), k, 0.2) + line(path(px, c.map((r) => f.Y(r[0]))), k, 2.4);
    return [H, f.s + inBox("ax", f, W, H, band(lines[1], "f1") + band(lines[0], "f4") + TOP.map((v, i) => dot(f.X(NAO[i]), f.Y(v))).join("") + upright(f, H, f.X(w.value)))];
  });
  const out = quiet(box); key(box, [["ink", "a winter", "dot"], ["f4", "the typical winter, with 90 %"], ["f1", "100-year level, with 90 %"]]);
  const go = () => { w.put(); p.redraw(); const a = levelsOf(D, 2, [w.value]), b = levelsOf(D, T100, [w.value]); say(out, `With an index of ${signed(w.value)}, every second winter passes `, [mm(a[0])], ", and one in a hundred ", [mm(b[0])], ` (${both(b, 0)}).`); }; w.input.oninput = go; hover(p.svg, (x) => { w.value = clamp(f.back(x), -2.4, 1.8); go(); }, () => {}); go();
}

// ---- X times β: the columns of the design matrix as strips, and the location that they give
function columns(box, alt) {
  const NAMES = { nao: "the NAO", ea: "the East Atlantic pattern", globe: "the globe" }, SETS = { still: [], nao: ["nao"], nao_ea: ["nao", "ea"], globe: ["globe"], nao_globe: ["nao", "globe"] }, LABEL = { still: "Ones only", nao: "+ NAO", nao_ea: "+ NAO and EA", globe: "+ globe", nao_globe: "+ NAO and globe" }, UNITS = { nao: "per unit", ea: "per unit", globe: "per °C" }, FULL = { nao: 2.2, ea: 2.2, globe: 0.6 };
  let who = "nao"; const show = choose(box, Object.entries(LABEL), who, (k) => { who = k; go(); });
  const p = plot(box, alt, (W) => {
    const set = SETS[who], strips = ["ones", ...set], S = 38, top = strips.length * S + 24, H = top + 210, f = frame(W, H, [FIRST - 1, LAST + 1], [0, 190], { yticks: [0, 50, 100, 150], xticks: decades(FIRST, LAST, W), x: "winter", y: " ", top }), w = f.X(1) - f.X(0), m = FITS[who].middle;
    let s = f.s + text(0, top - 8, "wettest five days, mm", "start"); strips.forEach((c, k) => { const y = k * S + 16, b = c === "ones" ? null : FITS[who].effects[k - 1]; s += text(f.L, y - 4, c === "ones" ? `a column of ones × ${num(UNIT * m[0], 0)} mm` : `${NAMES[c]} × ${signed(UNIT * b[0], 0)} mm ${UNITS[c]} (${num(UNIT * b[1], 0)} to ${num(UNIT * b[2], 0)})`, "start"); YEARS.forEach((t, i) => { s += `<rect x="${(f.X(t) - w / 2).toFixed(1)}" y="${y}" width="${(w + 0.4).toFixed(1)}" height="14" shape-rendering="crispEdges" style="fill:${c === "ones" ? "var(--muted)" : twoWays(DRIVE[c][i] / FULL[c])}"/>`; }); });
    const loc = YEARS.map((_, i) => UNIT * (m[0] + set.reduce((a, c, j) => a + m[1 + j] * DRIVE[c][i], 0))); s += line(path(YEARS.map(f.X), loc.map(f.Y)), "f2", 2.2) + TOP.map((v, i) => dot(f.X(YEARS[i]), f.Y(v), "ink", 2.8)).join(""); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "below its mean, or below zero"], ["f1", "above"], ["f2", "the sum: the location of the winter"], ["ink", "what came", "dot"]]);
  const go = () => { p.redraw(); const d = FITS[who].hidden - FITS.still.hidden; say(out, who === "still" ? "With a column of ones only, every winter has the same location." : "Hidden winters, against ones only: ", who === "still" ? "" : [`${signed(d)} nats`], who === "still" ? "" : "."); }; show();
}

// ---- the return level of a winter whose index is known, and of any winter
function levels(box, alt) {
  const D = FITS.nao.kept, Ts = DATA.periods, w = slider(make("div", box, "tools"), "The index is known to be", -2, 1.4, 0.1, -1.5, (v) => signed(v)); let T = T100, f;
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [Math.log10(2), Math.log10(200)], [0, 280], { yticks: [0, 50, 100, 150, 200, 250], xticks: [2, 5, 10, 20, 50, 100, 200].map((v) => [Math.log10(v), String(v)]), x: "return period, winters", y: "five days of rain, mm" }); const px = Ts.map((t) => f.X(Math.log10(t))), k = Ts.map((t) => levelsOf(D, t, [w.value]));
    return [H, f.s + inBox("lv", f, W, H, fill(area(px, DATA.any.map((r) => f.Y(r[1])), DATA.any.map((r) => f.Y(r[2]))), "f2", 0.18) + line(path(px, DATA.still.map((r) => f.Y(r[0]))), "muted", 1.8, 'stroke-dasharray="5 4"') + line(path(px, DATA.any.map((r) => f.Y(r[0]))), "f2", 2.6) + line(path(px, k.map((r) => f.Y(r[0]))), tint(w.value), 2.6) + upright(f, H, f.X(Math.log10(T))))];
  });
  const out = quiet(box); key(box, [["f2", "any winter, with 90 %"], ["muted", "the law that stands still (dashed)"], ["f4", "the index is known, and low"], ["f1", "known, and high"]]);
  const go = () => { w.put(); p.redraw(); const i = Ts.reduce((b, t, j) => (Math.abs(Math.log(t / T)) < Math.abs(Math.log(Ts[b] / T)) ? j : b), 0), a = levelsOf(D, Ts[i], [w.value]); say(out, `One in ${num(Ts[i], 0)}: `, [mm(DATA.any[i][0])], " for any winter, ", [mm(a[0])], ` for a winter with an index of ${signed(w.value)}, and ${mm(DATA.still[i][0])} if the law stands still.`); };
  w.input.oninput = go; hover(p.svg, (x) => { T = clamp(10 ** f.back(x), 2, 200); go(); }, () => {}); go();
}

// ---- what a forecast of the index is worth
function forecast(box, alt) {
  const R = DATA.forecast.skills, G = DATA.forecast.gain; let k = R.indexOf(0.6), f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-0.02, 1.03], [-3, 13], { yticks: [0, 4, 8, 12], xticks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => [v, num(v, 1)]), x: "correlation of the forecast with the index that comes", y: "gain on hidden winters, nats" }); const px = R.map(f.X); return [H, f.s + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "rule", 1.4) + fill(area(px, G.map((r) => f.Y(r[1])), G.map((r) => f.Y(r[2]))), "f3", 0.22) + line(path(px, G.map((r) => f.Y(r[0]))), "f3", 2.4) + G.map((r, i) => dot(px[i], f.Y(r[0]), i === k ? "f1" : "f3", i === k ? 5.5 : 3.2)).join("")]; });
  const out = quiet(box); key(box, [["f3", "gain of a made-up forecast, with the range of 90 % of them"]]);
  const go = () => { p.redraw(); say(out, `A forecast with a correlation of ${num(R[k], 1)}: `, [`${signed(G[k][0])} nats`], ` (${both(G[k])}). The index itself: ${signed(G.at(-1)[0])}.`); }; const move = (i) => { k = clamp(i, 0, R.length - 1); go(); };
  hover(p.svg, (x) => { const v = f.back(x); move(R.reduce((b, r, i) => (Math.abs(r - v) < Math.abs(R[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(k + d)); go();
}

// ---- the map
function map(box, alt) {
  const M = DATA.map, E = { five: unpack(M.five, Int16Array), day: unpack(M.day, Int16Array) }, mean = unpack(M.mean, Int16Array), e = (c, k) => E[what][3 * c + k] / 10; let what = "five", pick = -1;
  const show = choose(box, [["five", "Wettest five days"], ["day", "Wettest day"]], what, (k) => { what = k; go(); });
  const p = chart(box, alt, M, () => [-1, 1, "−40 %", "+40 %", "change for one unit more of the NAO"], (c) => e(c, 0) / 40, (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...M.places[DATA.place]);
  const go = () => { p.redraw(); say(out, `In ${p.named(pick)}, one unit more of the index changes the location by `, [`${signed(e(pick, 0), 0)} %`], ` (${num(e(pick, 1), 0)} to ${num(e(pick, 2), 0)}) of the mean${what === "five" ? `, which is ${num(mean[pick] / 10, 0)} mm` : ""}. Tap another cell.`); }; p.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { record, against, columns, levels, forecast, map };
