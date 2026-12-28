// ---- page 9.2: the frequencies of a kernel, found by a gradient
const A_DAY = DATA.day, WHOLE = Array.from(unpack(DATA.height, Int16Array), (v) => v / 10 - 100 * DATA.mean), LEARNED = DATA.learn * A_DAY, average = (v) => v.reduce((a, b) => a + b, 0) / v.length;   // cm
const GUESS = Object.fromEntries(Object.entries(DATA.guesses).map(([k, v]) => [k, Array.from(unpack(v, Int16Array), (q) => q / 10)]));
const WAY = { bell: ["one RBF", "muted"], start: ["starting values", "f2"], weights: ["only the weights learned", "f3"], all: ["everything learned", "f1"], short: ["learned with blocks of ten days", "ink"], known: ["known tides", "f4"] };
const hours = (f) => 24 / f, half = (v) => Math.sqrt(average(v.map((q) => q * q)));

function ahead(parent, alt) {
  const tools = make("div", parent, "tools"); let id = "all", from = 0;
  const p = plot(parent, alt, (W) => { const a = LEARNED + from * A_DAY, n = DATA.shown * A_DAY, k = range(0, n, 1), f = frame(W, 270, [from, from + DATA.shown], [-160, 130], { left: 40, yticks: [-100, -50, 0, 50, 100], xticks: range(from, from + DATA.shown, W < 500 ? 7 : 2).map((d) => [d, count(d)]), x: "days after the last reading", y: "sea level, cm" }), X = k.map((i) => f.X(from + i / A_DAY)).filter((_, i) => a + i < WHOLE.length);
    return [270, f.s + inside(f, W, 270, X.map((x, i) => dot(x, f.Y(WHOLE[a + i]), "muted", 2.4)).join("") + line(path(X, X.map((_, i) => f.Y(GUESS[id][from * A_DAY + i] ?? 0))), WAY[id][1], 2.2))]; });
  const s = slider(parent, "From day", 0, DATA.test - DATA.shown, 1, 0, (v) => String(v)), out = quiet(parent);
  const go = () => { from = s.value; p.redraw(); const e = range(0, DATA.shown * A_DAY - 1, 1).map((i) => GUESS[id][from * A_DAY + i] - WHOLE[LEARNED + from * A_DAY + i]); say(out, `Error in these ${DATA.shown} days: `, [`${num(half(e), 1)} cm`], "."); };
  s.input.oninput = () => { s.put(); go(); }; key(parent, [["muted", "the tide gauge", "dot"], ["ink", "the forecast (in the colour of the method)"]]);
  choose(tools, [["bell", "One RBF"], ["all", "Nine learned frequencies"], ["known", "Known tides"]], id, (a) => { id = a; go(); })();
}

// ---- the spectrum
function spectrum(parent, alt) {
  const S = DATA.spectrum, SPANS = { all: ["All", 0, 4], once: ["Once a day", 0.85, 1.12], twice: ["Twice a day", 1.8, 2.05] }, tools = make("div", parent, "tools"); let id = "all";
  const p = plot(parent, alt, (W) => { const [, a, b] = SPANS[id], i0 = Math.floor(a / S.step), i1 = Math.min(S.size.length - 1, Math.ceil(b / S.step)), xs = range(i0, i1, 1), T = id === "all" ? [0, 1, 2, 3, 4] : id === "once" ? [0.9, 0.95, 1, 1.05, 1.1] : [1.8, 1.85, 1.9, 1.95, 2, 2.05], f = frame(W, 300, [a, b], [0, 0.6], { left: 34, top: 34, yticks: [], xticks: T.map((v) => [v, num(v, id === "all" ? 0 : 2)]), x: "cycles a day", y: "size, cm" });
    const words = [0, 0.2, 0.4, 0.6].map((v) => text(f.L - 5, f.Y(v) + 4, count(100 * v), "end")), side = { K1: "start", K2: "start", P1: "end", S2: "end", N2: "end", M2: "start" };
    let s = [0, 0.2, 0.4, 0.6].map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>`).join("");
    for (const [k, v] of Object.entries(DATA.tides)) if (v > a && v < b) { s += plumb(f.X(v), f.T, 300 - f.B, "f4"); if (id !== "all" || ["M2", "K1", "O1", "M4"].includes(k)) words.push(text(f.X(v), f.T - 6, k, id === "all" ? { K1: "start", O1: "end", M4: "end" }[k] || "middle" : side[k] || "middle")); }
    s += line(path(xs.map((i) => f.X(i * S.step)), xs.map((i) => f.Y(S.size[i]))), "muted", 2);
    for (const [m] of DATA.bumps) if (m > a && m < b) s += `<path d="M${f.X(m)},${290 - f.B}l-6,10h12z" fill="var(--f1)"/>`;
    return [300, f.s + inside(f, W, 300, s) + words.join("")]; });
  key(parent, [["muted", `${DATA.learn} days of the tide gauge`], ["f1", "a learned frequency", "dot"], ["f4", "a tide known from astronomy"]]);
  choose(tools, Object.entries(SPANS).map(([k, v]) => [k, v[0]]), id, (a) => { id = a; p.redraw(); })();
}

// ---- the error along one frequency
function needle(parent, alt) {
  const F = DATA.needle.frequency, E = DATA.needle.error, top = 75; let at = 0;
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 640), f = frame(W, 280, [F[0], F.at(-1)], [0, top], { left: 34, yticks: [0, 20, 40, 60], xticks: [1.8, 1.9, 2, 2.1].map((v) => [v, num(v, 1)]), x: "frequency of the bump, cycles a day", y: "held-out error, cm" }); return [280, f.s + line(path(F.map(f.X), E.map((v) => f.Y(100 * v))), "f1", 2) + dot(f.X(F[at]), f.Y(100 * E[at]), "ink", 6)]; });
  const s = slider(parent, "Period", 0, F.length - 1, 1, 60, (i) => `${num(hours(F[i]), 2)} hours`), out = quiet(parent);
  const go = () => { at = s.value; p.redraw(); const up = Math.sign((E[at + 1] ?? E[at]) - (E[at - 1] ?? E[at])); say(out, "Error ", [`${num(100 * E[at], 0)} cm`], ". Here the gradient says: ", [up > 0 ? "a longer period" : "a shorter period"], "."); };
  s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- six windows
function windows(parent, alt) {
  const tools = make("div", parent, "tools"), names = ["start", "weights", "all", "short", "known"]; let id = "all";
  const whole = (way, j) => 100 * Math.sqrt(average(DATA.errors[way][j].map((v) => v * v)));
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 300, [0.7, 4.3], [0, 45], { left: 34, yticks: [0, 10, 20, 30, 40], xticks: [1, 2, 3, 4].map((v) => [v, `${v}`]), x: "two weeks after the last reading, number", y: "error, cm" });
    const lines = (way, c, w, o) => DATA.errors[way].map((v) => `<g opacity="${o}">${line(path([1, 2, 3, 4].map(f.X), v.map((q) => f.Y(Math.min(45, 100 * q)))), c, w)}</g>`).join(""), mean = (way) => [0, 1, 2, 3].map((k) => 100 * average(DATA.errors[way].map((v) => v[k])));
    return [300, f.s + inside(f, W, 300, lines(id, WAY[id][1], 1.4, 0.55) + line(path([1, 2, 3, 4].map(f.X), mean(id).map(f.Y)), WAY[id][1], 4) + (id === "known" ? "" : line(path([1, 2, 3, 4].map(f.X), mean("known").map(f.Y)), "f4", 2, 'stroke-dasharray="5 4"')))]; });
  const out = quiet(parent); key(parent, [["muted", "thin: one of six windows; thick: their mean"], ["f4", "dashed: the known tides"]]);
  choose(tools, names.map((k) => [k, WAY[k][0][0].toUpperCase() + WAY[k][0].slice(1)]), id, (a) => { id = a; p.redraw(); say(out, "Mean of the six windows, over all eight weeks: ", [`${num(average(DATA.windows.map((_, j) => whole(id, j))), 1)} cm`], "."); })();
}

const FIGURES = { ahead, spectrum, needle, windows };
