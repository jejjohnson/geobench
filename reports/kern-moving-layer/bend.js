// ---- temperature profiles of the upper 300 m, at eight moorings on the equator
const DEPTH = DATA.depth, sea = (W, o = {}) => frame(W, 330, [8, 32], [-308, 8], { yticks: [0, 100, 200, 300].map((v) => -v), xticks: [10, 15, 20, 25, 30].map((v) => [v, `${v}`]), x: "temperature, °C", y: "depth, m", ...o });
const down = (f, v, colour, w = 2.4, more = "") => line(path(v.map((t) => f.X(t)), DEPTH.map((z) => f.Y(-z))), colour, w, more), lon = (e) => (e < 180 ? `${e}° E` : e > 180 ? `${360 - e}° W` : "180°");

// ---- slide along the first component
function moves(box, alt) {
  const M = DATA.moves, n = M.at.length, tools = make("div", box, "tools"), t = slider(tools, "First component", 0, n - 1, 1, 16, (i) => `${num(M.at[i], 0)} °C`);
  const p = plot(box, alt, (W) => { const f = sea(W), i = t.value; return [330, f.s + inside(f, W, 330, M.real[i].map((v) => down(f, v, "muted", 1, 'opacity="0.55"')).join("") + down(f, M.straight[i], "f2", 2.8) + down(f, M.curved[i], "f4", 2.8))]; });
  key(box, [["muted", "real days with this number"], ["f2", "straight way back (PCA)"], ["f4", "curved way back"]]);
  const out = quiet(box), go = () => { const s = M.straight[t.value], c = M.curved[t.value], warm = Math.max(...s), z = DEPTH[s.indexOf(warm)]; p.redraw(); say(out, "Straight: ", [`${num(s[0], 1)} °C`], " at the surface", ...(z > 0 && warm - s[0] > 0.1 ? [", and ", [`${num(warm, 1)} °C`], ` at ${z} m, warmer than above it`] : []), ". Curved: ", [`${num(c[0], 1)} °C`], " at the surface."); };
  t.input.oninput = () => { t.put(); go(); }; go();
}

// ---- the plane of the first two components, for a few kernels
function plane(box, alt) {
  const tools = make("div", box, "tools"), colour = (v) => mix(rgb("f4"), rgb("f1"), v / 200); let id = "0";
  const p = plot(box, alt, (W) => { const Z = DATA.plane[id], a = Z.map((z) => z[0]), b = Z.map((z) => z[1]), pad = (v) => { const l = Math.min(...v), h = Math.max(...v), e = 0.05 * (h - l); return [l - e, h + e]; }, f = frame(W, 340, pad(a), pad(b), { yticks: [-0.5, 0, 0.5], digits: 1, xticks: [-2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]).filter(([v]) => v > pad(a)[0] && v < pad(a)[1]), x: "first component", y: "second component" });
    return [340, f.s + inside(f, W, 340, Z.map((z, i) => `<circle cx="${f.X(z[0]).toFixed(1)}" cy="${f.Y(z[1]).toFixed(1)}" r="3" fill="rgb(${colour(DATA.layer[i])})" fill-opacity="0.8"/>`).join(""))]; });
  onTheme(() => p.redraw()); scale(box, "warm layer 0 m deep", "200 m", (t) => colour(200 * t)); const out = quiet(box), TELL = { 0: "PCA: the days lie on a bent band.", 45: "A long length: nearly the same picture as PCA.", 15: "A middle length: the band is bent more.", 7.5: "A short length: the days with a shallow and with a deep layer get arms of their own." };
  choose(tools, [["0", "PCA"], ["45", "RBF, 45 °C"], ["15", "RBF, 15 °C"], ["7.5", "RBF, 7.5 °C"]], id, (k) => { id = k; p.redraw(); say(out, TELL[k]); })();
}

// ---- the error against the number of components
function numbers(box, alt) {
  const WAYS = { "plain straight": ["f2", "PCA, straight back"], "plain curved": ["f4", "PCA, curved back"], "kernel straight": ["f1", "kernel PCA, straight back"], "kernel curved": ["f3", "kernel PCA, curved back"] }, tools = make("div", box, "tools"), M = [1, 2, 3, 4, 6, 8]; let id = "0";
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [0.7, 8.3], [0, 1.6], { yticks: [0, 0.5, 1, 1.5], digits: 1, xticks: M.map((m) => [m, `${m}`]), x: "numbers that we keep", y: "error of the profile, °C" }); return [300, f.s + Object.entries(WAYS).map(([k, [c]]) => line(path(M.map((m) => f.X(m)), M.map((m) => f.Y(DATA.errors[id][k][m]))), c, 2.2, k === "kernel curved" ? 'stroke-dasharray="6 4"' : "") + M.map((m) => dot(f.X(m), f.Y(DATA.errors[id][k][m]), c, 3)).join("")).join("")]; });
  key(box, Object.values(WAYS)); const out = quiet(box);
  choose(tools, [["0", "Good thermometers"], ["2", "Noise of 2 °C added"]], id, (k) => { id = k; const e = DATA.errors[k], best = (w) => M.reduce((a, m) => (e[w][m] < e[w][a] ? m : a), 1); p.redraw(); say(out, "Two numbers: ", [`${num(e["plain straight"][2], 2)} °C`], " with the straight way back, ", [`${num(e["plain curved"][2], 2)} °C`], ` with the curved one. ${k === "0" ? "Every further number helps" : `The best is ${best("plain curved")} numbers, and more bring the noise back`}.`); })();
}

// ---- single days
function days(box, alt) {
  const D = DATA.days, tools = make("div", box, "tools"), t = slider(tools, "Day", 0, D.day.length - 1, 1, 10, (i) => `${new Date(D.day[i] * 864e5).toISOString().slice(0, 10)}, ${lon(D.east[i])}`); let many = "1";
  const off = (v) => Math.sqrt(v.reduce((a, x, j) => a + (x - D.truth[t.value][j]) ** 2, 0) / v.length);
  const p = plot(box, alt, (W) => { const f = sea(W), i = t.value; return [330, f.s + inside(f, W, 330, down(f, D[many].straight[i], "f2") + down(f, D[many].curved[i], "f4") + D.truth[i].map((v, j) => dot(f.X(v), f.Y(-DEPTH[j]), "ink", 3.2)).join(""))]; });
  key(box, [["ink", "the thermometers", "dot"], ["f2", "straight way back"], ["f4", "curved way back"]]);
  const out = quiet(box), go = () => { p.redraw(); say(out, `From ${many} number${many === "1" ? "" : "s"}: `, [`${num(off(D[many].straight[t.value]), 2)} °C`], " off with the straight way back, ", [`${num(off(D[many].curved[t.value]), 2)} °C`], " with the curved one."); };
  t.input.oninput = () => { t.put(); go(); }; choose(tools, ["1", "2", "3", "4"].map((k) => [k, k]), many, (k) => { many = k; go(); })();
}

const FIGURES = { moves, plane, numbers, days };
