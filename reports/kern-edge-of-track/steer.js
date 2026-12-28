// ---- page 8.3: kernel PCA that hides the angle, or seeks it
const STEERED = { 0: "Plain", "-100": "Hide the angle", 100: "Seek the angle" }, AT = Array.from(unpack(DATA.angle, Int16Array), (v) => v / 1e4), WET = Array.from(unpack(DATA.water, Int16Array), (v) => v / 100);
const signed = (v) => (v < 0 ? `−${count(-v)}` : count(v));

function parts(parent, alt) {
  const tools = make("div", parent, "tools"), V = Object.fromEntries(Object.entries(DATA.views).map(([k, v]) => [k, v.maps.map((m) => unpack(m, Int16Array))])); let id = "0";
  const two = halves(parent, ["Component 1", "Component 2"]), redraw = [0, 1].map((j) => { const r = box(two[j], `${alt}: component ${j + 1}`, (i) => (V[id][j][i] < 0 ? null : both(clamp((V[id][j][i] / 100 - 5) / 2.5, -1, 1)))); scale(two[j], "−2.5", "2.5 standard deviations", (t) => both(2 * t - 1)); return r; });
  choose(tools, Object.entries(STEERED).sort((a, b) => Object.keys(STEERED).indexOf(a[0]) - Object.keys(STEERED).indexOf(b[0])), id, (a) => { id = a; redraw.forEach((r) => r()); })();
}

// ---- component 2 against component 1, with the angle or the water vapour as colour
function dots(parent, alt) {
  const tools = make("div", parent, "tools"); let id = "0", by = "angle"; const V = Object.fromEntries(Object.entries(DATA.views).map(([k, v]) => [k, v.dots.map((m) => Array.from(unpack(m, Int16Array), (q) => q / 100))]));
  const share = { angle: AT.map(Math.abs), water: WET.map((v) => clamp((v - 5) / 55, 0, 1)) }, shade = (t) => `color-mix(in srgb, var(--f1) ${Math.round(100 * t)}%, var(--f4))`;
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 560), f = frame(W, 380, [-3.4, 3.4], [-3.4, 3.4], { left: 34, yticks: [-2, 0, 2], xticks: [-2, 0, 2].map((v) => [v, signed(v)]), x: "component 1", y: "component 2" }), [a, b] = V[id]; return [380, f.s + a.map((v, i) => (Math.abs(v) < 3.4 && Math.abs(b[i]) < 3.4 ? `<circle cx="${f.X(v).toFixed(1)}" cy="${f.Y(b[i]).toFixed(1)}" r="2.6" fill="${shade(share[by][i])}" fill-opacity="0.75"/>` : "")).join("")]; });
  const names = { angle: [["f4", "straight down", "dot"], ["f1", "edge of the track", "dot"]], water: [["f4", "dry", "dot"], ["f1", "wet", "dot"]] }, foot = make("div", parent);
  const go = () => { p.redraw(); foot.replaceChildren(); key(foot, names[by]); };
  choose(tools, Object.entries(STEERED), id, (a) => { id = a; go(); })(); choose(tools, [["angle", "Colour: angle"], ["water", "Colour: water vapour"]], by, (a) => { by = a; go(); })();
}

// ---- what a regression still finds, for each steering
function dial(parent, alt) {
  const tools = make("div", parent, "tools"), G = DATA.weights.angle, place = (g) => Math.sign(g) * Math.log10(1 + Math.abs(g)), X = G.map(place); let id = "all";
  const ROWS = { "water, line": ["Water vapour, found by a line", "f4"], "angle, line": ["Angle, found by a line", "f1"], "angle, rbf": ["Angle, found by kernel ridge", "f2"] }, at = (g, k) => Math.max(0, DATA.scores[`${id} | angle | ${g} | 3`][k][0]);
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 320, [X[0] - 0.1, X.at(-1) + 0.1], [0, 1], { left: 46, yticks: [], xticks: [-1000, -100, -10, 0, 10, 100, 1000].map((g) => [place(g), signed(g)]), x: "steering, hide on the left and seek on the right", y: "share of the variance found" }); return [320, f.s + shares(f, W) + Object.entries(ROWS).map(([k, [, c]]) => line(path(X.map(f.X), G.map((g) => f.Y(at(g, k)))), c, 2.5) + G.map((g, i) => dot(f.X(X[i]), f.Y(at(g, k)), c, 4)).join("")).join("")]; });
  key(parent, Object.values(ROWS).map(([w, c]) => [c, w])); const out = quiet(parent);
  choose(tools, [["all", "From all 22 channels"], ["four", "From four channels"]], id, (a) => { id = a; p.redraw(); say(out, "Steering −100: a line finds ", [percent(at(-100, "angle, line"))], " of the angle, kernel ridge ", [percent(at(-100, "angle, rbf"))], ". Plain: ", [percent(at(0, "angle, line"))], " and ", [percent(at(0, "angle, rbf"))], "."); })();
}

// ---- the water vapour in the first components
function seek(parent, alt) {
  const many = [1, 2, 3], C = { 0: "muted", 10: "f3", 100: "f1", 1000: "f2" }, at = (g, q) => Math.max(0, DATA.scores[`all | water | ${g} | ${q}`]["water, line"][0]);
  plot(parent, alt, (W0) => { const W = Math.min(W0, 560), f = frame(W, 300, [0.9, 3.1], [0, 1], { left: 46, yticks: [], xticks: many.map((q) => [q, String(q)]), x: "components we keep", y: "share of the water vapour that a line finds" }); return [300, f.s + shares(f, W) + DATA.weights.water.map((g) => line(path(many.map(f.X), many.map((q) => f.Y(at(g, q)))), C[g], 2.5) + many.map((q) => dot(f.X(q), f.Y(at(g, q)), C[g], 4)).join("")).join("")]; });
  key(parent, DATA.weights.water.map((g) => [C[g], g ? `steering ${count(g)}` : "plain"]));
}

const FIGURES = { parts, dots, dial, seek };
