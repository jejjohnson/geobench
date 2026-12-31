// ---- tutorial 6.4: what an L-moment adds up, how little one year moves it, the diagram of two ratios, and short records
const SORTED = [...TOP].sort((a, b) => a - b), YEARS = TOP.length;

// ---- the weight of each rank in each L-moment, from the unbiased estimates
const POWER = SORTED.map((_, i) => [1, i / (YEARS - 1), (i * (i - 1)) / ((YEARS - 1) * (YEARS - 2)), (i * (i - 1) * (i - 2)) / ((YEARS - 1) * (YEARS - 2) * (YEARS - 3))]);
const MIX = [[1], [-1, 2], [1, -6, 6], [-1, 12, -30, 20]], WEIGHT = MIX.map((c) => POWER.map((b) => c.reduce((s, v, k) => s + v * b[k], 0)));
function weights(box, alt) {
  let k = 1; const NAMES = [["0", "ℓ₁, the centre"], ["1", "ℓ₂, the spread"], ["2", "ℓ₃, the lean"], ["3", "ℓ₄, the ends"]], show = choose(box, NAMES, "1", (v) => { k = +v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [0, YEARS + 1], [-1.25, 1.25], { yticks: [-1, 0, 1], xticks: [1, 18, 36, 54, 72].map((v) => [v, String(v)]), x: "rank of the year, from the coolest to the hottest", y: "its weight in the sum" });
    return [H, f.s + rule(f, f.L, W - f.R, 0, "muted") + WEIGHT[k].map((w, i) => `<line x1="${f.X(i + 1).toFixed(1)}" x2="${f.X(i + 1).toFixed(1)}" y1="${f.Y(0)}" y2="${f.Y(w).toFixed(1)}" stroke="var(--${w < 0 ? "f2" : "f1"})" stroke-width="${W < 480 ? 2.6 : 4}" opacity="0.75"/>`).join("")];
  });
  const out = quiet(box); key(box, [["f1", "added", "band"], ["f2", "taken away", "band"]]);
  const go = () => { p.redraw(); const sum = SORTED.reduce((s, v, i) => s + v * WEIGHT[k][i], 0) / YEARS; say(out, ["Each year times its weight, added up and divided by 72, is ", "The hot years minus the cool years: half the gap that you expect between two of them is ", "Both ends minus the middle is ", "The hot end minus the cool end, corrected in between, is "][k], [`ℓ${"₁₂₃₄"[k]} = ${num(sum, k ? 3 : 1)} °C`], [".", ".", ". Close to zero: neither end sticks out more than the other.", "."][k]); };
  show();
}

// ---- the hottest year somewhere else
function drag(box, alt) {
  const D = DATA.drag, own = Math.max(...TOP), at = D.at.map((v, i) => [Math.abs(v - own), i]).sort((a, b) => a[0] - b[0])[0][1];
  const SHOW = { spread: ["Spread", "sd", "l2", "times the spread at 46.6 °C"], lean: ["Lean", "skew", "t3", "skewness, or L-skewness"], shape: ["Shape", "likely_shape", "shape", "shape ξ of the GEV"], level: [`${DATA.period}-year level`, "likely_level", "level", `${DATA.period}-year level, °C`] };
  let what = "lean"; const show = choose(box, Object.entries(SHOW).map(([k, v]) => [k, v[0]]), what, (v) => { what = v; go(); }), tools = make("div", box, "tools"), hot = slider(tools, "The hottest year", 0, D.at.length - 1, 1, at, (v) => degrees(D.at[v]));
  const pair = () => SHOW[what].slice(1, 3).map((k) => what === "spread" ? D[k].map((v) => v / D[k][at]) : D[k]);
  const p = plot(box, alt, (W) => {
    const [a, b] = pair(), all = [...a, ...b], lo = Math.min(...all), hi = Math.max(...all), H = 300, room = 0.08 * (hi - lo), f = frame(W, H, [D.at[0], D.at.at(-1)], [lo - room, hi + room], { yticks: { spread: [1, 1.2, 1.4, 1.6], lean: [0, 1, 2, 3], shape: [-0.3, -0.2, -0.1, 0], level: [46, 47, 48, 49, 50] }[what], digits: what === "level" || what === "lean" ? 0 : 1, xticks: range(44, 60, 4).map((v) => [v, String(v)]), x: "where the hottest year is, °C", y: SHOW[what][3] }), xs = D.at.map(f.X), i = hot.value;
    return [H, f.s + upright(f, H, f.X(own), "muted") + line(path(xs, a.map(f.Y)), "f1", 2.4) + line(path(xs, b.map(f.Y)), "f4", 2.4) + dot(xs[i], f.Y(a[i]), "f1", 6) + dot(xs[i], f.Y(b[i]), "f4", 6)];
  });
  const out = quiet(box), names = key(box, [["f1", "standard deviation, skewness, or the likelihood's fit"], ["f4", "ℓ₂, τ₃, or the L-moment fit"], ["muted", "the real record (dashed)"]]);
  const go = () => { hot.put(); p.redraw(); const [a, b] = pair(), i = hot.value, d = what === "level" ? 1 : 2, unit = what === "level" ? " °C" : ""; const w = { spread: ["the standard deviation is", "ℓ₂"], lean: ["the skewness is", "τ₃"], shape: ["the likelihood's shape is", "the L-moments' shape"], level: ["the likelihood says", "the L-moments"] }[what]; say(out, `With a hottest year of ${degrees(D.at[i])} ${w[0]} `, [num(a[i], d) + (what === "spread" ? " times as large" : unit)], ` and ${w[1]} `, [num(b[i], d) + (what === "spread" ? " times" : unit)], "."); };
  hot.input.oninput = go; show();
}

// ---- the diagram of L-skewness and L-kurtosis
function diagram(box, alt) {
  const D = DATA.diagram, SHOW = [["iberia", "Cells of Iberia"], ["72", "One law, 72 years"], ["15", "One law, 15 years"]]; let who = "iberia"; const show = choose(box, SHOW, who, (v) => { who = v; go(); });
  const near = (xi) => D.line[D.shapes.map((v, i) => [Math.abs(v - xi), i]).sort((a, b) => a[0] - b[0])[0][1]];
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 340 : 400, f = frame(W, H, D.across, D.up, { digits: 1, yticks: [-0.1, 0, 0.1, 0.2, 0.3, 0.4], xticks: [-0.2, 0, 0.2, 0.4].map((v) => [v, num(v, v ? 1 : 0)]), x: "L-skewness τ₃", y: "L-kurtosis τ₄" }), cloud = who === "iberia" ? D.iberia : D.cloud[who];
    return [H, f.s + inBox("dia", f, W, H, cloud.map((q) => `<circle cx="${f.X(q[0]).toFixed(1)}" cy="${f.Y(q[1]).toFixed(1)}" r="2.2" fill="var(--f4)" opacity="0.35"/>`).join("") + line(path(D.line.map((q) => f.X(q[0])), D.line.map((q) => f.Y(q[1]))), "ink", 2.2)) + [-0.4, 0.2, 0.4].map((xi) => { const q = near(xi); return `<circle cx="${f.X(q[0]).toFixed(1)}" cy="${f.Y(q[1]).toFixed(1)}" r="3.4" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.5"/>` + text(f.X(q[0]) - (xi < 0 ? 26 : 4), f.Y(q[1]) - (xi < 0 ? 12 : 9), `ξ = ${num(xi, 1)}`, "end"); }).join("") + dot(f.X(D.seville[0]), f.Y(D.seville[1]), "f1", 6) + dot(f.X(D.valencia[0]), f.Y(D.valencia[1]), "f2", 6)];
  });
  const out = quiet(box); key(box, [["ink", "every GEV: a line"], ["f4", "the chosen records", "dot"], ["f1", "Seville", "dot"], ["f2", "València's rain", "dot"]]);
  const sd = (v) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); };
  const go = () => { p.redraw(); const c = who === "iberia" ? D.iberia : D.cloud[who], s = num(sd(c.map((q) => q[0])), 2); who === "iberia" ? say(out, `The heat of ${count(c.length)} cells of Iberia: they scatter around the line with `, [`±${s}`], " in L-skewness.") : say(out, `Records of ${who} years from one and the same law, ξ = −0.22, scatter by `, [`±${s}`], " in L-skewness."); };
  show();
}

// ---- three ways to fit, by the length of the record
function short(box, alt) {
  const LAWS = [["heat", "Heat, ξ = −0.22"], ["light", "Gumbel, ξ = 0"], ["rain", "Heavy, ξ = 0.18"]], HOW = [["0", "Typical error"], ["1", "One in ten is worse"]], WAY = { likelihood: ["f1", "maximum likelihood"], l_moments: ["f4", "L-moments"], posterior: ["f2", "posterior, mild prior"] }; let law = "heat", how = 0;
  const a = choose(box, LAWS, law, (v) => { law = v; go(); }), b = choose(box, HOW, "0", (v) => { how = +v; go(); }), bend = Math.log;
  const p = plot(box, alt, (W) => {
    const r = DATA.judge[law].rows, high = 1.15 * Math.max(...r.flatMap((q) => [q.l_moments[how], q.posterior[how]])), H = 300, f = frame(W, H, [bend(9.4), bend(76)], [0, high], { ...ticks(high), xticks: r.map((q) => [bend(q.years), String(q.years)]), x: "years in the record", y: `error of the ${DATA.period}-year level, °C` });
    return [H, f.s + inBox("sh", f, W, H, Object.entries(WAY).map(([k, [c]]) => line(path(r.map((q) => f.X(bend(q.years))), r.map((q) => f.Y(Math.min(q[k][how], 3 * high)))), c, 2.4) + r.map((q) => q[k][how] <= high ? dot(f.X(bend(q.years)), f.Y(q[k][how]), c, 4) : "").join("")).join(""))];
  });
  const out = quiet(box); key(box, Object.values(WAY));
  const go = () => { p.redraw(); const r = DATA.judge[law].rows, q = r.find((v) => v.years === 15), last = r.at(-1), say1 = (v) => v[how] > 50 ? "more than 50" : num(v[how], 1); say(out, `With 15 years: likelihood `, [say1(q.likelihood)], ", L-moments ", [say1(q.l_moments)], ", posterior ", [say1(q.posterior)], ` °C. With ${last.years} years: ${say1(last.likelihood)}, ${say1(last.l_moments)} and ${say1(last.posterior)} °C.`); };
  a(); b();
}
const ticks = (high) => { const step = [0.5, 1, 2, 5, 10, 20].find((s) => high / s <= 6); return { yticks: range(0, high, step), digits: step < 1 ? 1 : 0 }; };

const FIGURES = { weights, drag, diagram, short };
