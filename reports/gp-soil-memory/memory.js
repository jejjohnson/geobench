// ---- soil moisture in Oklahoma: colours by form, orange walk, purple precision, blue white noise
const L10 = Math.log10, WAYS = { walk: ["f3", "f integrated out, by a filter"], centred: ["f2", "f as a parameter, sparse precision"], white: ["f4", "f from white noise, FFT"] }, MONTHS = [[0, "Apr"], [30, "May"], [61, "Jun"], [91, "Jul"], [122, "Aug"], [153, "Sep"]], DEPTHS = Object.keys(DATA.season);
const broken = (F, ys) => { let s = "", pen = false; ys.forEach((v, i) => { if (v === null) { pen = false; return; } s += `${pen ? "L" : "M"}${F.X(i).toFixed(1)},${F.Y(v).toFixed(1)}`; pen = true; }); return s; };
const levels = (F, W, at, words) => at.map((v, i) => `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(L10(v))}" y2="${F.Y(L10(v))}" stroke="var(--rule)"/>` + text(F.L - 6, F.Y(L10(v)) + 4, words ? words[i] : `${v}`, "end")).join("");

// ---- the record (real)
function data(box, alt) {
  let k = "10", out = null; const rain = DATA.rain;
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 340, [0, 182], [0, 70], { left: 30, yticks: [0, 15, 30, 45], xticks: MONTHS, x: "2013", y: "water, % of the volume (rain hangs from the top)" }); let s = F.s; rain.forEach((v, i) => { if (v > 0) s += `<rect x="${(F.X(i) - 1.5).toFixed(1)}" y="${F.T}" width="3" height="${(v * 0.95).toFixed(1)}" fill="var(--f4)" opacity="0.55"/>`; }); return [340, s + line(broken(F, DATA.season[k]), "f1", 2.4)]; });
  key(box, [["f1", "water in the soil"], ["f4", "rain of the day, 100 mm would reach a third of the way down", "band"]]);
  const go = choose(box, DEPTHS.map((d) => [d, `${d} cm`]), "10", (d) => { k = d; p.redraw(); if (!out) return; const y = DATA.season[k], c = y.slice(1).map((v, i) => (v === null || y[i] === null ? null : v - y[i])).filter((v) => v !== null), up = c.filter((v) => v > 0).length; say(out, `${k} cm deep: the largest rise in a day is `, [`${num(Math.max(...c), 1)} %`], ", the largest fall ", [`${num(-Math.min(...c), 1)} %`], `. It rises on ${up} of ${c.length} days, and falls or stays on all others.`); }); out = quiet(box); go();
}

// ---- the same white noise with another memory (computed here)
function noise(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Memory", 0, 2, 0.02, 1, (v) => `${num(10 ** v, 10 ** v < 10 ? 1 : 0)} days`), b = slider(tools, "Size", 1, 12, 0.5, 8, (v) => `${num(v, 1)} %`), n = 183; let seed = 3, u = [];
  const deal = () => { const g = normals(seed); u = range(0, n - 1, 1).map(g); }; deal();
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 300, [0, 182], [0, 60], { left: 30, yticks: [0, 15, 30, 45, 60], xticks: MONTHS, x: " ", y: "water, % of the volume" }), r = Math.exp(-1 / 10 ** a.value), q = Math.sqrt(1 - r * r); let x = 0; const f = u.map((v, i) => (x = i ? r * x + q * v : v)).map((v) => 30 + b.value * v); return [300, F.s + u.map((v, i) => `<circle cx="${F.X(i).toFixed(1)}" cy="${F.Y(8 + 2.2 * v).toFixed(1)}" r="1.6" fill="var(--muted)"/>`).join("") + text(W - 8, F.Y(0) - 4, "u, the white noise (moved down)", "end") + line(path(f.map((_, i) => F.X(i)), f.map(F.Y)), "f4", 2.2)]; });
  const row = spaced(box), out = quiet(box), go = () => { p.redraw(); const l = 10 ** a.value; say(out, "After ten days ", [`${num(100 * Math.exp(-10 / l), 0)} %`], " of a wet day is left. The season holds about ", [`${num(183 / (2 * l), l > 10 ? 0 : 0)}`], " independent pieces."); };
  button(row, "New noise", () => { seed++; deal(); go(); }); for (const q of [a, b]) q.input.oninput = () => { q.put(); go(); }; go();
}

// ---- what a gradient costs (measured)
function price(box, alt) {
  const P = DATA.price, names = { dense: ["ink", "dense covariance"], ...WAYS };
  const days = [183, 365, 732, 1281], k = slider(make("div", box, "tools"), "Length of the record", 0, 3, 1, 2, (v) => `${count(days[v])} days`);
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 310, [L10(165), L10(1420)], [L10(0.05), L10(200)], { left: 38, yticks: [], xticks: days.map((v) => [L10(v), count(v)]), x: "days", y: "one gradient, milliseconds" }); let s = F.s + levels(F, W, [0.1, 1, 10, 100]); const at = F.X(L10(days[k.value])); s += `<line x1="${at}" x2="${at}" y1="${F.T}" y2="${310 - F.B}" stroke="var(--muted)" stroke-dasharray="3 4"/>`; for (const w in names) { s += line(path(P[w].map((q) => F.X(L10(q[0]))), P[w].map((q) => F.Y(L10(q[1])))), names[w][0], 2.4); P[w].forEach((q) => (s += dot(F.X(L10(q[0])), F.Y(L10(q[1])), names[w][0], 4))); } return [310, s]; });
  key(box, Object.values(names)); const out = quiet(box), go = () => { p.redraw(); const n = days[k.value], q = (w) => (P[w].find((r) => r[0] === n) || [0, null])[1]; say(out, `${count(n)} days: `, [`${q("dense") ? num(q("dense"), q("dense") < 10 ? 1 : 0) + " ms" : "not tried"}`], " for the dense covariance, ", [`${num(q("walk"), 2)} ms`], " for the filter, ", [`${num(q("centred"), 1)} ms`], " for the precision, ", [`${num(q("white"), 2)} ms`], " for the FFT."); }; k.input.oninput = () => { k.put(); go(); }; go();
}

// ---- the settings from three forms (computed)
function settings(box, alt) {
  const P = { mean: ["mean, %", (v) => v, [20, 25, 30, 35]], size: ["size, %", L10, [5, 7, 10, 15, 25].map((v) => v)], memory: ["memory, days", L10, [3, 5, 10, 20, 50, 100]] }, row = make("div", box, "row"); row.style.setProperty("--n", 3);
  for (const [name, [words, f, ticks]] of Object.entries(P)) plot(make("div", row), `${alt} (${name})`, (W) => { const H = DATA.settings[name], x = H.at, F = frame(W, 220, [x[0], x[x.length - 1]], [0, H.top * 1.05], { left: 8, yticks: [], xticks: ticks.map((v) => [f(v), `${v}`]), x: words, y: " " }), X = x.map(F.X); let s = F.s + `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(0)}" y2="${F.Y(0)}" stroke="var(--rule)"/>` + fill(area(X, X.map(() => F.Y(0)), H.prior.map(F.Y)), "muted", 0.18); for (const w in WAYS) s += line(path(X, H[w].map(F.Y)), WAYS[w][0], w === "walk" ? 3 : 1.8); return [220, s]; });
  key(box, [...Object.values(WAYS), ["muted", "prior", "band"]]);
}

// ---- the four chains, with a noise that nobody told them (computed)
function chains(box, alt) {
  const C = DATA.chains, S = { walk: "f integrated out", centred: "f as a parameter" }; let k = "centred", out = null;
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 290, [0, C.draws - 1], [L10(0.02), L10(2)], { left: 38, yticks: [], xticks: [[0, "0"], [50, "50"], [100, "100"], [150, "150"], [C.draws - 1, `${C.draws}`]], x: "draw", y: "noise, %" }); let s = F.s + levels(F, W, [0.03, 0.1, 0.3, 1]); C[k].forEach((c, i) => (s += line(path(c.map((_, j) => F.X(j)), c.map((v) => F.Y(clamp(v, -1.7, 0.3)))), ["f1", "f2", "f3", "f4"][i], 1.5))); return [290, s]; });
  key(box, [1, 2, 3, 4].map((i) => [`f${i}`, `chain ${i}`])); const go = choose(box, Object.entries(S), "centred", (w) => { k = w; p.redraw(); if (!out) return; say(out, w === "centred" ? "The chains creep, and each one is somewhere else. " : "All chains walk over the same range. ", ["R̂ is " + num(C.r_hat[w], 2)], ", and the four chains are worth ", [`${num(C.ess[w], 0)} independent draws`], "."); }); out = quiet(box); go();
}

// ---- what is left of today after h days: the model of 2013 against six later seasons
function left(box, alt) {
  let k = "10", out = null; const A = DATA.ahead, h = slider(make("div", box, "tools"), "Look ahead", 0, A["10"].length - 1, 1, 5, (v) => `${A["10"][v].h} days`), [l, r] = halves(box, ["How much of today is left", "Typical error of the forecast, %"]);
  const X = (F, q) => q.map((v) => F.X(v.h)), mark = (F) => { const at = F.X(A[k][h.value].h); return `<line x1="${at}" x2="${at}" y1="${F.T}" y2="${280 - F.B}" stroke="var(--muted)" stroke-dasharray="3 4"/>`; }, o = { left: 34, xticks: [1, 10, 20, 30].map((v) => [v, `${v}`]), x: "days ahead", y: " " };
  const a = plot(l, alt, (W) => { const q = A[k], F = frame(W, 280, [0, 31], [0, 1], { ...o, yticks: [0, 0.5, 1], digits: 1 }), m = X(F, q); return [280, F.s + mark(F) + line(path(m, q.map((v) => F.Y(v.left))), "f3", 2.6) + q.map((v, i) => dot(m[i], F.Y(Math.max(0, v.measured)), "ink", 4)).join("")]; });
  const b = plot(r, alt, (W) => { const q = A[k], F = frame(W, 280, [0, 31], [0, 14], { ...o, yticks: [0, 5, 10] }), m = X(F, q); let s = F.s + mark(F); for (const [n, c, d] of [["same", "f1", 1.8], ["never", "muted", 1.8], ["error", "f3", 2.8]]) s += line(path(m, q.map((v) => F.Y(v[n]))), c, d); return [280, s]; });
  key(box, [["f3", "our model, fitted to 2013"], ["ink", "2014 to 2019, measured", "dot"], ["f1", "\"it stays as it is\""], ["muted", "\"it is the mean of 2013\""]]);
  const tell = () => { a.redraw(); b.redraw(); if (!out) return; const q = A[k][h.value]; say(out, `${q.h} days ahead at ${k} cm: the model is off by `, [`${num(q.error, 1)} %`], `, "it stays" by ${num(q.same, 1)} and the mean by ${num(q.never, 1)}. `, [`${num(100 * q.inside, 0)} %`], ` of ${count(q.days)} forecasts are inside of two standard deviations.`); }, go = choose(box, DEPTHS.map((d) => [d, `${d} cm`]), "10", (d) => { k = d; tell(); }); out = quiet(box); h.input.oninput = () => { h.put(); tell(); }; go();
}

const FIGURES = { data, noise, price, settings, chains, left };
