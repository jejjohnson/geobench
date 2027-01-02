// ---- tutorial 6.5: a network that copies the grid model
const D = DATA, N = ["plain", "values", "slopes", "walls", "shares"], tint = { plain: "ink", values: "f4", slopes: "f3", walls: "f1", shares: "f2", teacher: "muted" };
const WORDS = { teacher: "the fine grid", plain: "the same scheme on boxes", values: "copy of the gas", slopes: "copy of gas and slopes", walls: "copy by walls", shares: "copy by shares" };
const Say = (n) => WORDS[n][0].toUpperCase() + WORDS[n].slice(1), sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const off = (a, b) => { let s = 0, t = 0; a.forEach((v, i) => { s += (v - b[i]) ** 2; t += b[i] ** 2; }); return Math.sqrt(s / t); };

// ---- the gas after half an hour
function copies(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "wind", 0, D.leaks.length - 1, 1, 0, (v) => `${v + 1}`), t2 = make("div", tools), host = make("div", box), A = Object.fromEntries(["teacher", ...N].map((n) => [n, D.gas[n].map(opened)])), { rows, columns } = D.gas.teacher[0]; let n = "teacher", hit = null;
  const at = (r, c) => (rows - 1 - r) * columns + c, go = scene(host, alt, rows, columns, (i) => A[n][S.value][at(Math.floor(i / columns), i % columns)], () => 500, () => [{ row: rows - 1 - D.leaks[S.value][0], column: D.leaks[S.value][1], size: 0.9 }], (r, c) => { hit = [r, c]; tell(); });
  key(host, [["f1", "gas after half an hour, full colour at 500 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(host);
  const tell = () => { const o = off(A[n][S.value], A.teacher[S.value]); if (n === "teacher") say(out, "This is what the fine grid says, in boxes of 200 m. The ring is the leak."); else say(out, `${Say(n)} is off by `, [pc(o, 0)], " of the gas, box by box."); if (hit) out.append(` Under your finger: ${num(A[n][S.value][at(...hit)], 0).replace("-", "−")} ppm m.`); };
  const act = () => { go(); tell(); }; pick(t2, ["teacher", ...N].map((k) => WORDS[k]), 0, (k) => { n = ["teacher", ...N][k]; act(); }); sliding([S], act);
}

// ---- minute by minute
function minutes(box, alt) {
  const x = D.score.plain.gas.map((_, i) => i + 1), top = Math.max(...N.map((n) => Math.max(...D.score[n].gas))) * 110;
  curves(box, alt, { x, first: 29, ticks: [1, 10, 20, 30].map((v) => [v, `${v}`]), xlab: "minutes", ylab: "off from the fine grid, %", y: [0, top], rows: range(0, top, 10).map((v) => [v, `${v}`]), lines: () => N.map((n) => ({ y: D.score[n].gas.map((v) => 100 * v), colour: tint[n] })), keys: N.map((n) => [tint[n], WORDS[n]]), tell: (i) => [`After ${x[i]} minute${i ? "s" : ""} the copies are off by `, [`${num(100 * D.score.values.gas[i], 0)} % (gas)`], `, ${num(100 * D.score.slopes.gas[i], 0)} % (gas and slopes), ${num(100 * D.score.walls.gas[i], 0)} % (walls) and ${num(100 * D.score.shares.gas[i], 0)} % (shares). The same scheme on boxes is off by ${num(100 * D.score.plain.gas[i], 0)} %.`] });
}

// ---- footprints
function prints(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "sensor", 0, 3 * D.leaks.length - 1, 1, 1, (v) => `${v + 1}`), t2 = make("div", tools), host = make("div", box), A = Object.fromEntries(["teacher", ...N].map((n) => [n, D.feet[n].map((r) => r.map(opened))])), { rows, columns } = D.feet.teacher[0][0]; let n = "teacher";
  const now = (k) => A[k][Math.floor(S.value / 3)][S.value % 3], at = (i) => (rows - 1 - Math.floor(i / columns)) * columns + (i % columns), go = scene(host, alt, rows, columns, (i) => now(n)[at(i)], () => 1000, () => { const [r, c] = D.sensors[Math.floor(S.value / 3)][S.value % 3]; return [{ row: rows - 1 - r, column: c, size: 0.9 }]; }, () => {});
  key(host, [["f1", "a leak here raises the reading", "dot"], ["f4", "a leak here lowers it", "dot"]]); const out = quiet(host);
  const act = () => { go(); if (n === "teacher") say(out, "The ring is the sensor. The darker a box, the more a leak there would raise the reading after half an hour."); else { const o = off(now(n), now("teacher")); say(out, `${Say(n)}: this map is off by `, [pc(o, 0)], " from the fine grid's."); } };
  pick(t2, ["teacher", ...N].map((k) => WORDS[k]), 0, (k) => { n = ["teacher", ...N][k]; act(); }); sliding([S], act);
}

// ---- both errors, a dot for each wind
function both(box, alt) {
  const P = N.flatMap((n) => D.score[n].each.map((v, i) => ({ n, v, i, g: D.score[n].one[i] }))), lo = 7, hi = 90;
  const p = sheet(box, alt, { x: [lo, hi], y: [lo, hi], xlog: true, ylog: true, xticks: [10, 20, 50], yticks: [10, 20, 50], xlab: "gas: off after half an hour, %", ylab: "slopes: off, %", draw: (X, Y) => line(path([X(lo), X(hi)], [Y(lo), Y(hi)]), "muted", 1, 'stroke-dasharray="3 4"') + P.map((q) => dot(X(100 * q.g), Y(100 * q.v), tint[q.n], 3.5)).join("") });
  key(box, N.map((n) => [tint[n], WORDS[n], "dot"])); const out = quiet(box); pointing(p, () => P.map((q) => [100 * q.g, 100 * q.v]), (i) => { const q = P[i]; say(out, `${Say(q.n)}, wind ${q.i + 1}: the gas is off by ${num(100 * q.g, 0)} % and the slopes by `, [`${num(100 * q.v, 0)} %`], "."); });
  say(out, "Each dot is a wind that no copy has seen. Above the dashed line the slopes are worse than the gas.");
}

// ---- nine sites
function sites(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "wind", 0, D.real.length - 1, 1, 0, (v) => `${v + 1}`), t2 = make("div", tools), host = make("div", box), names = ["teacher", ...N]; let n = "teacher", f; const kg = D.rate, top = 6000;
  const p = plot(host, alt, (W) => { const H = 270; f = frame(W, H, [0, 9], [-1500, top], { yticks: [], left: 52, xticks: range(1, 9, 1).map((v) => [v - 0.5, `${v}`]), x: "site", y: "leak, kg/h" }); const w = (f.X(1) - f.X(0)) * 0.34, bar = (i, v, c, s) => { const y = clamp(v * kg, -1500, top); return `<rect x="${f.X(i + 0.5) + (s ? 1 : -w - 1)}" width="${w}" y="${f.Y(Math.max(y, 0))}" height="${Math.abs(f.Y(0) - f.Y(y))}" fill="var(--${c})"/>`; };
    return [H, f.s + rules(f, W, [-1500, 0, 1500, 3000, 4500].map((v) => [v, count(v).replace("-", "−")])) + D.real[S.value].map((v, i) => bar(i, v, "ink", 0) + bar(i, D.nine[n].found[S.value][i], tint[n], 1)).join("")]; });
  key(host, [["ink", "what the site lets go", "dot"], ["f1", "what the model finds (coloured bar)", "dot"]]); const out = quiet(host), sum = (r) => r.reduce((a, b) => a + b, 0) * kg;
  const go = () => { p.redraw(); say(out, `All sites together let go ${count(Math.round(sum(D.real[S.value]) / 10) * 10)} kg/h. ${Say(n)} finds `, [`${count(Math.round(sum(D.nine[n].found[S.value]) / 10) * 10)} kg/h`], `. In half of all winds and sites it's off by less than ${count(Math.round((D.nine[n].half * kg) / 10) * 10)} kg/h.`); };
  pick(t2, names.map((k) => WORDS[k]), 0, (k) => { n = names[k]; go(); }); sliding([S], go);
}

const FIGURES = { copies, minutes, prints, both, sites };
