// ---- tutorial 14.5: a normalising flow that learns which maxima come together
const CLASSES = classWords(DATA.bins), LAWS = { flow: ["the flow", "f1"], gaussian: ["Gaussian copula", "f4"], husler_reiss: ["Hüsler–Reiss", "f3"] }, WHICH = [["heat", "Hottest days"], ["rain", "Wettest days"]];
const E = DATA.edge, far = (n) => `${DATA.shown[n]} km`;

// ---- how the layers bend a net
function bend(box, alt) {
  let kind = "rain", h = 0; const showK = choose(box, WHICH, kind, (v) => { kind = v; go(); }), showH = choose(box, DATA.shown.map((v, i) => [i, `${v} km apart`]), h, (v) => { h = +v; go(); }), tools = make("div", box, "tools"), L = DATA.heat.look.net[0].length - 1, l = slider(tools, "Layers", 0, L, 1, L, (v) => `${v} of ${L}`);
  const p = plot(box, alt, (W) => { const size = Math.min(W, 420), f = frame(size, size, [-E, E], [-E, E], { yticks: range(-3, 3, 1), xticks: range(-3, 3, 1).map((v) => [v, num(v, 0)]), x: "first station, normal score", y: "second station, normal score" }), pts = DATA[kind].look.net[h][l.value]; let s = ""; for (let k = 0; k < 18; k++) { const q = pts.slice(25 * k, 25 * k + 25); s += line(path(q.map((v) => f.X(v[0])), q.map((v) => f.Y(v[1]))), k < 9 ? "f1" : "f4", 1.6); } return [size, f.s + inBox("bn", f, size, size, s)]; });
  const out = quiet(box); key(box, [["f1", "lines that were upright"], ["f4", "lines that were level"]]);
  const go = () => { l.put(); p.redraw(); say(out, l.value === 0 ? "Before the first layer: two independent normal values." : l.value < L ? `After ${l.value} of ${L} layers. Each one moves one station's value, by a curve that the other station's value picks.` : `After all layers, for stations ${far(h)} apart. Where the net is squeezed, there are many years.`); }; l.input.oninput = go; showK(); showH(); go();
}

// ---- what was learned, beside a formula
function learned(box, alt) {
  let kind = "rain", h = 0; const showK = choose(box, WHICH, kind, (v) => { kind = v; go(); }), showH = choose(box, DATA.shown.map((v, i) => [i, `${v} km apart`]), h, (v) => { h = +v; go(); }), A = DATA.axis, n = A.length;
  const one = (parent, words, get) => { const p = plot(parent, words, (W) => { const T = 16, w = W / n, G = get(); let s = text(0, 11, words, "start"); for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const v = G[r * n + c]; if (Math.abs(v) > 0.05) s += `<rect x="${(c * w).toFixed(1)}" y="${(T + (n - 1 - r) * w).toFixed(1)}" width="${(w + 0.3).toFixed(1)}" height="${(w + 0.3).toFixed(1)}" shape-rendering="crispEdges" style="fill:${twoWays(clamp(v / 2, -1, 1))}"/>`; } return [T + W, s + `<rect x="0.5" y="${T}" width="${W - 1}" height="${W - 1}" fill="none" stroke="var(--rule)"/>`]; }); p.svg.style.touchAction = "manipulation"; return p; };
  const grid = make("div", box); grid.style.cssText = "display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;max-width:520px"; const a = one(make("div", grid), "The flow", () => DATA[kind].look.density[h]), b = one(make("div", grid), "Gaussian copula", () => DATA.formula[kind][h]);
  const out = quiet(box); key(box, [["f1", "pairs of values that come more often than by chance", "dot"], ["f4", "less often", "dot"]]);
  const go = () => { a.redraw(); b.redraw(); const q = DATA.levels.indexOf(0.95); say(out, `${far(h)} apart: when one station has a 1-in-20 year, the flow says that the other one has it too in `, [per100(DATA[kind].look.too[h][q])], ` of the cases. The Gaussian copula says ${per100(DATA.formula[`${kind}_too`][h][q])}.`); }; showK(); showH(); go();
}

// ---- how many years it takes
function years(box, alt) {
  let truth = "gaussian", k = 1, f; const R = () => DATA.made.filter((r) => r.truth === truth), xs = R().map((r) => Math.log(r.years)), show = choose(box, [["gaussian", "Years from a Gaussian copula"], ["husler_reiss", "Years from a Hüsler–Reiss one"]], truth, (v) => { truth = v; go(); }), lo = Math.log(0.00004), hi = Math.log(1);
  const p = plot(box, alt, (W) => { const H = 320, r = R(), y = (v) => Math.max(Math.log(Math.max(v, 1e-9)), lo); f = board(W, H, [xs[0], xs.at(-1)], [lo, hi], { left: 48, yticks: [0.0001, 0.001, 0.01, 0.1, 1].map(Math.log), ytext: (v) => String(+Math.exp(v).toPrecision(1)), xticks: r.filter((_, i) => W > 480 || i % 2).map((q) => [Math.log(q.years), count(q.years)]), x: "years in the record", y: "lost against the truth, nats a year" }); return [H, f.s + inBox("yr", f, W, H, `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(Math.log(r[0].alone))}" y2="${f.Y(Math.log(r[0].alone))}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + Object.entries(LAWS).map(([m, [, h]]) => band(f, xs, r.map((q) => [0, y(q[m][1]), y(q[m][2])]), h, 0.14) + line(path(xs.map(f.X), r.map((q) => f.Y(y(q[m][0])))), h, 2.6) + dot(f.X(xs[k]), f.Y(y(r[k][m][0])), h, 5)).join("")) + upright(f, H, f.X(xs[k]), "muted")]; });
  const out = quiet(box); key(box, [...Object.values(LAWS).map(([w, h]) => [h, w]), ["ink", "two independent stations (dashed)"]]);
  const go = () => { p.redraw(); const r = R()[k], s = (v) => num(v, v < 0.01 ? 4 : 3), wrong = truth === "gaussian" ? "husler_reiss" : "gaussian"; say(out, `With ${count(r.years)} years, the flow loses `, [`${s(r.flow[0])} nats a year`], `, the right formula ${s(r[truth][0])}, and the wrong formula ${s(r[wrong][0])}.`); }; const move = (i) => { k = clamp(i, 0, xs.length - 1); go(); }; sweep(p, () => f, xs, move); arrows(p.svg, (d) => move(k + d)); show(); go();
}

// ---- hidden years: all pairs at once
function hidden(box, alt) {
  let kind = "rain"; const show = choose(box, WHICH, kind, (v) => { kind = v; go(); }), ORDER = ["flow", "gaussian", "husler_reiss"], NAMESOF = [...CLASSES, "all pairs"];
  const p = plot(box, alt, (W) => { const R = DATA[kind].shared, most = Math.max(...R.flatMap((r) => ORDER.map((m) => r[m]))) * 1.02, L = 98, H = 24 + R.length * 50, X = (v) => L + (Math.max(v, 0) / most) * (W - L - 36); let s = text(0, 11, "gain over independent stations, nats a year", "start"); R.forEach((r, i) => { const y = 22 + i * 50; s += text(L - 8, y + 25, NAMESOF[i], "end"); ORDER.forEach((m, k) => { s += `<rect x="${L}" y="${y + k * 13}" width="${(X(r[m]) - L).toFixed(1)}" height="11.5" fill="var(--${LAWS[m][1]})" opacity="0.85"/>` + text(X(r[m]) + 4, y + k * 13 + 10, num(r[m], 2), "start"); }); }); return [H, s]; });
  const out = quiet(box); key(box, ORDER.map((m) => [LAWS[m][1], LAWS[m][0], "band"])); const go = () => { p.redraw(); const r = DATA[kind].shared.at(-1), a = r.flow - r.gaussian; say(out, `All pairs, hidden years: the flow is `, [`${num(Math.abs(a), 3)} nats a year ${a < 0 ? "behind" : "ahead of"}`], ` the Gaussian copulas (90 % range of the lead: ${num(r.flow_ahead[0], 3)} to ${num(r.flow_ahead[1], 3)}).`); }; show(); go();
}

// ---- one pair at a time
function alone(box, alt) {
  let kind = "rain"; const show = choose(box, WHICH, kind, (v) => { kind = v; go(); });
  const p = plot(box, alt, (W) => { const R = DATA[kind].single, all = R.flatMap((r) => [r.flow, r.gaussian]), lo = Math.min(-0.1, ...all), hi = Math.max(...all), L = 4, H = 30 + R.length * 34, X = (v) => L + 6 + ((v - lo) / (hi - lo)) * (W - L - 18); let s = text(0, 11, "gain over independent stations, nats a year", "start") + `<line x1="${X(0)}" x2="${X(0)}" y1="18" y2="${H - 6}" stroke="var(--ink)" stroke-dasharray="4 3"/>`; R.forEach((r, i) => { const y = 44 + i * 34; s += `<line x1="${X(r.flow)}" x2="${X(r.gaussian)}" y1="${y}" y2="${y}" stroke="var(--muted)" stroke-width="1.5"/>` + dot(X(r.gaussian), y, "f4", 5) + dot(X(r.flow), y, "f1", 5) + text(0, y - 10, `${r.a} and ${r.b}`, "start"); }); return [H, s]; });
  const out = quiet(box); key(box, [["f1", "a flow for this pair", "dot"], ["f4", "a Gaussian copula for this pair", "dot"]]); const go = () => { p.redraw(); const R = DATA[kind].single, worse = R.filter((r) => r.flow < 0).length, behind = R.filter((r) => r.flow < r.gaussian).length; say(out, `On hidden years, the flow is behind the formula at `, [`${behind} of ${R.length}`], ` pairs. At ${worse} it's worse than saying that the two stations have nothing to do with each other.`); }; show(); go();
}

const FIGURES = { bend, learned, years, hidden, alone };
