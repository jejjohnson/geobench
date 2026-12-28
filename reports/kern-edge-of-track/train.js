// ---- page 8.4: a network that must not know the angle
const KINDS = { product: ["HSIC, product on the three numbers", "f3"], HSIC: ["HSIC, RBF on the three numbers", "f4"], CKA: ["CKA, RBF on the three numbers", "f1"] };
const about = (name, k) => average(DATA.cases[name].map((g) => g[k])), PLAIN = "none | 0 | 256 | unbiased", trained = (kind, price) => `${kind} | ${price} | 256 | unbiased`;

function maps(parent, alt) {
  const two = halves(parent, ["No penalty", "CKA with a price of 10"]);
  DATA.maps.forEach((m, j) => { const v = unpack(m, Int16Array); box(two[j], `${alt}: ${["no penalty", "with the penalty"][j]}`, (i) => (v[i] < 0 ? null : ramp(v[i] / 100))); scale(two[j], "straight down", "edge of the track", ramp); });
}

// ---- the two losses during the training
function race(parent, alt) {
  const tools = make("div", parent, "tools"), names = [["none", PLAIN, "No penalty"], ["10", trained("CKA", 10), "CKA, price 10"], ["100", trained("CKA", 100), "CKA, price 100"]]; let id = "10";
  const board = (host, at, y, top, color, words) => { make("b", host, "", words); return plot(host, `${alt}: ${words}`, (W) => { const v = DATA.steps[names.find((q) => q[0] === id)[1]][at], f = frame(W, 220, [0, 1000], [0, top], { left: 34, yticks: [], xticks: [0, 500, 1000].map((s) => [s, count(s)]), x: "step", y }); return [220, f.s + shares(f, W, [0, top / 2, top], (q) => num(q, 1)) + line(path(v.map((_, i) => f.X((i + 0.5) * DATA.every)), v.map((q) => f.Y(clamp(q, 0, top)))), color, 2.5)]; }); };
  const two = halves(parent, ["", ""]), both2 = [board(two[0], 0, "share of the variance", 0.2, "f4", "The error of the water vapour"), board(two[1], 1, "CKA", 0.2, "f1", "The link with the angle")];
  choose(tools, names.map(([k, , w]) => [k, w]), id, (a) => { id = a; both2.forEach((p) => p.redraw()); })();
}

// ---- what hiding costs
function cost(parent, alt) {
  plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 340, [0, 0.8], [2.4, 3.5], { left: 40, yticks: [], xticks: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, percent(v)]), x: "share of the angle that kernel ridge finds", y: "typical error of the water vapour, mm" }), at = (n) => [f.X(about(n, "rbf")), f.Y(about(n, "error"))];
    return [340, f.s + shares(f, W, [2.5, 3, 3.5], (q) => num(q, 1)) + Object.entries(DATA.prices).map(([kind, prices]) => { const names = [PLAIN, ...prices.map((p) => trained(kind, p))], P = names.map(at), c = KINDS[kind][1]; return line(path(P.map((q) => q[0]), P.map((q) => q[1])), c, 2) + P.slice(1).map((q, i) => dot(...q, c, 5) + text(q[0] + 8, q[1] - 7, count(prices[i]))).join(""); }).join("") + dot(...at(PLAIN), "muted", 6) + text(at(PLAIN)[0], at(PLAIN)[1] - 11, "no penalty", "middle")]; });
  key(parent, Object.values(KINDS).map(([w, c]) => [c, w]));
}

// ---- small batches see links that aren't there
function bias(parent, alt) {
  const tools = make("div", parent, "tools"), many = Object.keys(DATA.estimates).map(Number), X = many.map(Math.log2); let id = "shuffled";
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 300, [X[0] - 0.2, X.at(-1) + 0.2], [-0.05, 0.6], { left: 40, yticks: [], xticks: many.map((n, i) => [X[i], count(n)]), x: "looks in a batch", y: "CKA, mean of 400 batches" }); return [300, f.s + shares(f, W, [0, 0.2, 0.4, 0.6], (q) => num(q, 1)) + level(f, W, 0) + [["biased", "f1"], ["unbiased", "f4"]].map(([w, c]) => { const v = many.map((n) => DATA.estimates[n][`${id}, ${w}`]); return line(path(X.map(f.X), v.map(f.Y)), c, 2.5) + v.map((q, i) => dot(f.X(X[i]), f.Y(q), c, 4)).join(""); }).join("")]; });
  key(parent, [["f1", "the plain mean (biased)"], ["f4", "without the diagonal (unbiased)"]]);
  choose(tools, [["shuffled", "Shuffled pairs"], ["real", "Real pairs"]], id, (a) => { id = a; p.redraw(); })();
}

const FIGURES = { maps, race, cost, bias };
