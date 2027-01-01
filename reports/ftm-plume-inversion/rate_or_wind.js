// ---- tutorial 20.2: what a picture can tell apart
const D = DATA, { rows, columns } = D.reading, READ = opened(D.reading), AT = D.source, FULL = 4000;
const windOf = (u) => D.effective[0] * u + D.effective[1], ms = (v) => `${num(v, 1)} m/s`, LINE = D.best.line;   // the wind that carries the gas, for a wind at 10 m

// ---- the same picture
function swap(box, alt) {
  const tools = make("div", box, "tools"), rate = slider(tools, "Leak", 300, 6000, 5, 1800, kgh), wind = slider(tools, "Wind at 10 m", 1, 8, 0.05, 6, ms);
  let m = READ; const a = sheet(make("div", box), alt, rows, columns, (i) => READ[i], FULL, () => leak(AT[0] - 0.5, AT[1] - 0.5) + ruler(rows) + label(columns - 4, 8, "what we see", "end")), b = sheet(make("div", box), "The picture that the leak and the wind of the sliders predict", rows, columns, (i) => m[i], FULL, () => label(columns - 4, 8, "what the plume predicts", "end"));
  key(box, [["f1", "gas, full colour at 4,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const go = () => { rate.put(); wind.put(); const line = rate.value / kgHour / windOf(wind.value); m = chainOf({ ...D.best, line }, rows, columns, AT, D.rule); b(); const off = Math.sqrt(READ.reduce((t, v, i) => t + (v - m[i]) ** 2, 0) / READ.length); say(out, "A typical pixel is off by ", [`${count(off)} ppm m`], `. The gas lies as densely as `, [`${Math.round(1000 * line)} g in each metre`], ` of way; the best fit has ${Math.round(1000 * LINE)}.`); };
  const g = make("div", tools, "group"), set = (u) => button(g, `Best leak for ${u} m/s`, () => { wind.value = u; rate.value = LINE * windOf(u) * kgHour; go(); }); [2, 3, 6].forEach(set); rate.input.oninput = wind.input.oninput = go; a(); go();
}

// ---- the ridge
function ridge(box, alt) {
  const tools = make("div", box, "tools"), told = slider(tools, "Wind that we are told", 1, 7, 0.1, 3, ms), error = slider(tools, "How wrong it may be", 5, 100, 1, 30, (v) => `${v} %`), us = range(0.5, 8, 0.05), best = (u) => LINE * windOf(u) * kgHour; let f;
  const p = plot(box, alt, (W) => { const H = 310, s = error.value / 100, mine = us.map((u) => Math.exp(-0.5 * (Math.log(u / told.value) / s) ** 2)); f = frame(W, H, [0.5, 8], [0, 6000], { yticks: [], left: 50, xticks: range(1, 7, 1).map((v) => [v, String(v)]), x: "wind at 10 m, m/s", y: "leak, kg/h" }); const X = us.map(f.X), z = 1.28;
    const lo = f.X(told.value * Math.exp(-z * s)), hi = f.X(told.value * Math.exp(z * s));
    return [H, f.s + rules(f, W, range(0, 5000, 1000).map((v) => [v, count(v)])) + boxed("ridge", f, W, H, `<rect x="${lo}" y="${f.T}" width="${hi - lo}" height="${H - f.T - f.B}" fill="var(--f4)" opacity="0.13"/>` + fill(area(X, us.map((u) => f.Y(best(u) * Math.exp(-2 * D.bar))), us.map((u) => f.Y(best(u) * Math.exp(2 * D.bar)))), "f1", 0.25) + us.slice(1).map((u, k) => `<line x1="${X[k]}" x2="${X[k + 1]}" y1="${f.Y(best(us[k]))}" y2="${f.Y(best(u))}" stroke="var(--f1)" stroke-width="5" opacity="${(0.12 + 0.88 * mine[k]).toFixed(2)}"/>`).join("") + dot(f.X(D.wind), f.Y(D.rate), "ink", 6))]; });
  key(box, [["f1", "pairs that fit the picture, strong where the wind agrees"], ["f4", "the wind we are told, 8 of 10", "band"], ["ink", "the truth", "dot"]]); const out = quiet(box);
  const go = () => { told.put(); error.put(); p.redraw(); const s = error.value / 100, a = best(told.value * Math.exp(-1.28 * s)), b = best(told.value * Math.exp(1.28 * s)); say(out, "The picture fits every wind. With this one, the leak is ", [kgh(best(told.value))], `, 8 of 10 between ${about(a)} and ${about(b)}. Change the error to change the width of the answer.`); }; told.input.oninput = error.input.oninput = go; go();
}

// ---- one by one
const PART = { rate: "leak", wind: "wind", turn: "direction", along: "place, along the wind", aside: "place, across the wind", width: "width at 1 km" };
function bars(box, alt) {
  const S = D.split, left = S.after.map((v, i) => v / S.before[i]); let i = 0, f; const high = 34;
  const p = plot(box, alt, (W) => { const H = left.length * high + 46; f = frame(W, H, [0, 1.02], [0, left.length], { yticks: [], left: 8, top: 6, xticks: [0, 0.5, 1].map((v) => [v, v ? pc(v, 0) : "0"]), x: "doubt that is left after the picture", y: " " }); return [H, f.s + left.map((v, k) => { const y = 6 + k * high, free = S.alone[k] == null; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 13, PART[S.names[k]], "start", "ink") + `<rect x="${f.X(0)}" y="${y + 18}" width="${f.X(1) - f.X(0)}" height="9" rx="3" fill="var(--rule)"/><rect x="${f.X(0)}" y="${y + 18}" width="${Math.max(2, f.X(v) - f.X(0))}" height="9" rx="3" fill="var(--${free ? "f1" : "f4"})"/>`; }).join("")]; });
  key(box, [["f4", "the picture tells us something"], ["f1", "the picture alone says nothing"]]); const out = quiet(box), go = () => { p.redraw(); const n = S.names[i], w = PART[n][0].toUpperCase() + PART[n].slice(1); say(out, `${w}: `, [pc(left[i], left[i] < 0.1 ? 1 : 0)], " of the doubt is left. ", S.alone[i] == null ? "Without a wind from elsewhere, the picture says nothing at all about it." : "The picture settles it."); };
  const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, left.length - 1); go(); }; p.svg.style.touchAction = "pan-y"; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, left.length - 1); go(); }); go();
}

// ---- the look
function look(box, alt) {
  const L = D.look, t = [1, 2, 4, 8].map((v) => [v, String(v)]);
  dots(box, alt, { points: () => L.true.map((x, i) => ({ x, y: L.guess[i], colour: L.strong[i] ? "f1" : "f4" })), logx: true, logy: true, x: [1.3, 9], y: [1.3, 9], xticks: t.slice(1), yticks: t.slice(1), xlab: "true wind at 10 m, m/s", ylab: "wind guessed from the look, m/s", opacity: 0.8, lines: () => [[[1.3, 9], [1.3, 9], "muted", true]], keys: [["f1", "strong eddies", "dot"], ["f4", "weak eddies", "dot"], ["muted", "right (dashed)"]], tell: (p) => ["True wind ", [ms(p.x)], ", guessed ", [ms(p.y)], `. All 200 guesses are off by ${pc(L.off, 0)}; a guess that ignores the picture is off by ${pc(L.nothing, 0)}.`] });
}

// ---- many days
function days(box, alt) {
  const T = D.days, W = [["0.0", "every day a new error", "f3"], ["0.5", "half of it stays", "f2"], ["1.0", "the same error every day", "f1"]];
  curves(box, alt, { x: T.counts, first: 7, ticks: [1, 6, 12, 18, 24].map((v) => [v, String(v)]), xlab: "pictures of the same leak", ylab: "error of their mean", y: [0, 0.45], rows: [0, 0.1, 0.2, 0.3, 0.4].map((v) => [v, pc(v, 0)]), lines: () => W.map(([k, , colour]) => ({ y: T.of[k], colour })), keys: W.map(([, w, c]) => [c, w]), tell: (i) => [`With ${T.counts[i]} picture${i ? "s" : ""}, the mean is off by `, ...W.flatMap(([k, w], j) => [j ? ", " : "", [pc(T.of[k][i], 0)], ` (${w})`]), "."] });
}

const FIGURES = { swap, ridge, bars, look, days };
