// ---- page 8.2: predictions that don't depend on the angle
const PRICES = DATA.prices, WAYS = { ...Object.fromEntries(PRICES.map((p) => [`price ${p}`, p === 0 ? "No penalty" : `Price ${num(p, p < 1 ? 1 : 0)}`])), "angle as input": "Angle as an input", "angle taken out first": "Angle taken out first" };
const BINS = DATA.test["price 0"].mean[0].length, MIDDLES = range(0, BINS - 1, 1).map((j) => -1 + (2 * (j + 0.5)) / BINS), mean = (k, what, set = "test") => average(DATA[set][k][what]);

function maps(parent, alt) {
  const tools = make("div", parent, "tools"), truth = unpack(DATA.truth, Int16Array), all = Object.fromEntries(Object.entries(DATA.maps).map(([k, v]) => [k, unpack(v, Int16Array)])); let id = "0";
  const two = halves(parent, ["Water vapour, our estimate", "Our estimate minus the weather model"]);
  const left = box(two[0], `${alt}: the estimate`, (i) => (truth[i] < 0 ? null : ramp((all[id][i] / 100 - 5) / 55))); scale(two[0], "5", "60 mm", ramp);
  const right = box(two[1], `${alt}: the error`, (i) => (truth[i] < 0 ? null : both(clamp((all[id][i] - truth[i]) / 1000, -1, 1)))); scale(two[1], "−10", "10 mm", (t) => both(2 * t - 1));
  choose(tools, Object.keys(DATA.maps).map((k) => [k, WAYS[`price ${k}`]]), id, (a) => { id = a; left(); right(); })();
}

// ---- the mean error at each angle
function stripes(parent, alt) {
  const tools = make("div", parent, "tools"); let id = "price 0";
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 300, [-1.03, 1.03], [-4, 4], { left: 40, yticks: [-4, -2, 0, 2, 4], xticks: angles, x: "angle at the satellite", y: "mean error, mm" }); return [300, f.s + level(f, W, 0) + DATA.test[id].mean.map((v) => line(path(MIDDLES.map(f.X), v.map(f.Y)), "muted", 1)).join("") + line(path(MIDDLES.map(f.X), MIDDLES.map((_, j) => f.Y(average(DATA.test[id].mean.map((v) => v[j]))))), "f1", 3)]; });
  key(parent, [["muted", "one draw of the looks"], ["f1", "mean of ten draws"]]); const out = quiet(parent);
  choose(tools, ["price 0", "price 10", "price 100", "angle as input"].map((k) => [k, WAYS[k]]), id, (a) => { id = a; p.redraw(); say(out, "Stripes: ", [`${num(mean(id, "stripes"), 2)} mm`], ". Typical error of one look: ", [`${num(mean(id, "error"), 2)} mm`], "."); })();
}

// ---- what a smaller stripe costs
function price(parent, alt) {
  const shown = PRICES.filter((p) => p <= 1000), keys = shown.map((p) => `price ${p}`), others = [["angle as input", "f2"], ["angle taken out first", "f3"]];
  plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 340, [0, 1.4], [1.8, 4.2], { left: 40, yticks: [2, 3, 4], xticks: [0, 0.4, 0.8, 1.2].map((v) => [v, num(v, 1)]), x: "stripes, mm", y: "typical error, mm" }), at = (k) => [f.X(mean(k, "stripes")), f.Y(mean(k, "error"))], P = keys.map(at); return [340, f.s + line(path(P.map((q) => q[0]), P.map((q) => q[1])), "f1", 2) + keys.map((k, i) => dot(...P[i], "f1", 5) + text(P[i][0] + (shown[i] > 30 ? 9 : 0), P[i][1] + (shown[i] > 30 ? 4 : shown[i] > 10 ? 18 : shown[i] === 0.3 ? 18 : -10), num(shown[i], shown[i] % 1 ? 1 : 0), shown[i] > 30 ? "start" : "middle")).join("") + others.map(([k, c]) => dot(...at(k), c, 6)).join("")]; });
  key(parent, [["f1", "penalty, with its price", "dot"], ...others.map(([k, c]) => [c, WAYS[k].toLowerCase(), "dot"])]);
}

// ---- learned from one pass, where weather and angle go together
function single(parent, alt) {
  const lx = PRICES.map((p) => (p ? Math.log10(p) : -1)), many = PRICES.map((_, i) => average(DATA.few["six passes"].map((v) => v[i])));
  plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 320, [-1.1, 4.1], [2, 8.5], { left: 40, yticks: [2, 4, 6, 8], xticks: [[-1, "0"], ...[0, 1, 2, 3, 4].map((v) => [v, count(10 ** v)])], x: "price", y: "typical error on later days, mm" }); return [320, f.s + DATA.few["one pass"].map((v) => line(path(lx.map(f.X), v.map(f.Y)), "f4", 1.5)).join("") + line(path(lx.map(f.X), many.map(f.Y)), "f1", 3)]; });
  key(parent, [["f4", "500 looks of one pass"], ["f1", "500 looks of six passes"]]);
}

const FIGURES = { maps, stripes, price, single };
