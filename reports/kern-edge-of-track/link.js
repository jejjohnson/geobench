// ---- page 8.1: is a channel related to the angle?
const NAMES = { 1: "Channel 1", 3: "Channel 3", 10: "Channel 10", 16: "Channel 16", 18: "Channel 18", water: "Water vapour" }, ANGLE = Array.from(unpack(DATA.looks.angle, Int16Array), (v) => v / 1e4);
const HEAT = Object.fromEntries(Object.entries(DATA.looks.heat).map(([k, v]) => [k, Array.from(unpack(v, Int16Array), (q) => 100 + q / 100)])); HEAT.water = Array.from(unpack(DATA.looks.water, Int16Array), (v) => v / 100);
const unit = (k) => (k === "water" ? "mm" : "K"), bare = (k) => (k === "water" ? "water vapour, mm" : "brightness temperature, K");

function views(parent, alt) {
  const MAPS = { 3: ["Channel 3", 215, 275, "K"], water: ["Water vapour", 5, 60, "mm"] };
  const two = halves(parent, ["Channel 3, what the satellite measures", "Water vapour, from a weather model"]);
  ["3", "water"].forEach((k, j) => { const v = unpack(DATA.maps[k], Int16Array), [, low, high, u] = MAPS[k]; box(two[j], alt, (i) => (v[i] < 0 ? null : ramp((v[i] / 100 - low) / (high - low)))); scale(two[j], `${low}`, `${high} ${u}`, ramp); });
}

// ---- the channel against the angle
function curve(parent, alt) {
  const tools = make("div", parent, "tools"); let id = "3";
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), v = HEAT[id], w = DATA.values[id], lo = Math.floor(Math.min(...v) / 10) * 10, hi = Math.ceil(Math.max(...v) / 10) * 10, step = hi - lo > 90 ? 40 : hi - lo > 45 ? 20 : hi - lo > 20 ? 10 : 5, f = frame(W, 330, [-1.03, 1.03], [lo, hi], { left: 40, yticks: range(Math.ceil(lo / step) * step, hi, step), xticks: angles, x: "angle at the satellite, 0° is straight down", y: bare(id) });
    const xs = w.mean.map((_, j) => -1 + (2 * (j + 0.5)) / w.mean.length); return [330, f.s + v.map((q, i) => `<circle cx="${f.X(ANGLE[i]).toFixed(1)}" cy="${f.Y(q).toFixed(1)}" r="2.2" fill="var(--muted)" fill-opacity="0.45"/>`).join("") + line(path(xs.map(f.X), w.mean.map(f.Y)), "f1", 3)]; });
  key(parent, [["muted", "one look", "dot"], ["f1", "mean at this angle"]]); const out = quiet(parent);
  choose(tools, Object.entries(NAMES), id, (a) => { id = a; p.redraw(); const w = DATA.values[id]; say(out, "Correlation: ", [num(w.correlation, 2)], ". HSIC as a number between 0 and 1 (CKA): ", [num(w.cka, 3)], `. Shuffled looks give ${num(w.shuffled, 3)}.`); })();
}

// ---- two centred kernel tables and their product
function tables(parent, alt) {
  const tools = make("div", parent, "tools"), M = 60, rows = range(0, M - 1, 1).map((i) => i * 16); let id = "3", way = "angle";
  const standard = (v) => { const m = average(v), s = Math.sqrt(average(v.map((q) => (q - m) ** 2))); return v.map((q) => (q - m) / s); };
  const centre = (K) => { const r = K.map(average), all = average(r); return K.map((q, i) => q.map((v, j) => v - r[i] - r[j] + all)); };
  const board = (host) => { const c = make("canvas", host); c.width = c.height = M; c.style.cssText = "width:100%;aspect-ratio:1;image-rendering:pixelated;display:block;border:1px solid var(--rule)"; c.setAttribute("role", "img"); return c; };
  const row = make("div", parent, "row"), hosts = ["the channel", "the angle", "their product"].map((w) => { const h = make("div", row); h.style.flex = "1 1 0"; h.style.minWidth = "0"; make("b", h, "", w); return h; }), sheets = hosts.map(board); sheets.forEach((c, j) => c.setAttribute("aria-label", `${alt}: ${["the channel", "the angle", "their product"][j]}`)); row.style.cssText = "display:flex;flex-wrap:nowrap;gap:0.6rem";
  scale(parent, "negative", "positive", (t) => both(2 * t - 1)); const out = quiet(parent);
  const go = () => {
    const order = rows.slice().sort((a, b) => ANGLE[a] - ANGLE[b]), turn = normals(3), mixed = order.map((i) => [turn(), i]).sort((a, b) => a[0] - b[0]).map((q) => q[1]), x = standard((way === "angle" ? order : mixed).map((i) => HEAT[id][i])), s = standard(order.map((i) => ANGLE[i]));
    const [A, B] = [x, s].map((v) => centre(table(v, v, (a, b) => Math.exp(-((a - b) ** 2) / 2)))), P = A.map((q, i) => q.map((v, j) => v * B[i][j]));
    [[A, 0.6], [B, 0.6], [P, 0.2]].forEach(([K, top], j) => { const g = sheets[j].getContext("2d"), m = g.createImageData(M, M); K.forEach((q, r) => q.forEach((v, c) => m.data.set([...both(clamp(v / top, -1, 1)), 255], 4 * (r * M + c)))); g.putImageData(m, 0, 0); });
    say(out, "The mean of the product is HSIC: ", [num(average(P.map(average)), 4)], way === "angle" ? "." : ". The looks of the channel are shuffled, so there is no link left.");
  };
  choose(tools, [["3", "Channel 3"], ["16", "Channel 16"], ["water", "Water vapour"]], id, (a) => { id = a; go(); })(); choose(tools, [["angle", "Real pairs"], ["shuffled", "Shuffled pairs"]], way, (a) => { way = a; go(); })(); onTheme(go);
}

// ---- how often a test finds the link
function tests(parent, alt) {
  const tools = make("div", parent, "tools"), RULES = { line: ["Correlation, squared", "muted"], distance: ["Distance correlation", "f3"], 0.1: ["RBF, length 0.1", "f1"], "1.0": ["RBF, length 1", "f4"], "3.0": ["RBF, length 3", "f2"] }; let id = "3";
  const X = DATA.counts.map((c) => Math.log10(c)), p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 300, [X[0] - 0.05, X.at(-1) + 0.05], [0, 1], { left: 46, yticks: [], xticks: DATA.counts.map((c, i) => [X[i], count(c)]), x: "number of looks", y: "share of tests that find the link" }); return [300, f.s + shares(f, W) + level(f, W, 0.05) + Object.entries(RULES).map(([k, [, c]]) => { const v = DATA.found[id][k]; return line(path(X.map(f.X), v.map(f.Y)), c, 2) + v.map((q, i) => dot(f.X(X[i]), f.Y(q), c, 4)).join(""); }).join("")]; });
  key(parent, Object.values(RULES).map(([w, c]) => [c, w])); const out = quiet(parent);
  choose(tools, [["3", "Channel 3"], ["16", "Channel 16"], ["18", "Channel 18"], ["3 shuffled", "Channel 3, shuffled"]], id, (a) => { id = a; p.redraw(); const v = DATA.found[id]; if (id.endsWith("shuffled")) say(out, "There is no link here, so each find is a false alarm. The dashed line at 5 % is what we asked for."); else say(out, "With 100 looks, the RBF of length 1 finds the link in ", [percent(v["1.0"][2])], " of the tests, and the correlation in ", [percent(v.line[2])], "."); })();
}

const FIGURES = { views, curve, tables, tests };
