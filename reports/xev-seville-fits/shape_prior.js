// ---- tutorial 6.2: what a prior on the shape believes alone, with the record, where it comes from, and what it does when it's wrong
const PRIOR = { flat: "Flat, −1 to 1", series: "Mild, 0 ± 0.2", rivers: "Rivers, 0.1 ± 0.12", heat: "Iberia's heat, −0.24 ± 0.08" }, WHO = Object.entries(PRIOR), spot = (k) => DATA.names.indexOf(k), STEP_XI = DATA.shapes[1] - DATA.shapes[0];

// ---- the return levels that a prior allows before it has seen any extreme
function alone(box, alt) {
  let who = "flat"; const show = choose(box, WHO, who, (v) => { who = v; go(); }), T = DATA.periods, xs = T.map(flat);
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [xs[0], xs.at(-1) + 0.1], [40, 80], { yticks: range(40, 80, 10), xticks: yearTicks(W), x: "return period, years", y: "level, °C" }), L = DATA.alone[who].levels, dry = rule(f, f.L, W - f.R, DATA.hottest, "ink");
    return [H, f.s + inBox("al", f, W, H, fill(area(xs.map(f.X), L.map((q) => f.Y(Math.max(q[1], 0))), L.map((q) => f.Y(Math.min(q[2], 400)))), "f2", 0.3) + line(path(xs.map(f.X), L.map((q) => f.Y(q[0]))), "f2", 2.4)) + dry + text(W - f.R - 4, f.Y(DATA.hottest) + 15, "hottest day ever in Europe", "end")];
  });
  const out = quiet(box); key(box, [["f2", "the middle of what it believes"], ["f2", "90 % of its belief", "band"]]);
  const go = () => { p.redraw(); const a = DATA.alone[who], q = a.levels[T.indexOf(DATA.period)], c = 100 * a.above["60"]; say(out, `It believes in a ${DATA.period}-year level of `, [`${num(q[1], 0)} to ${num(q[2], 0)} °C`], `, and gives a ${DATA.period}-year level above 60 °C a chance of `, [c < 0.05 ? "nearly 0" : `${num(c, c < 10 ? 1 : 0)} %`], "."); };
  show();
}

// ---- prior times record
function update(box, alt) {
  let who = "series"; const years = Object.keys(DATA.seville).map(Number), show = choose(box, WHO, who, (v) => { who = v; go(); }), tools = make("div", box, "tools"), long = slider(tools, "Years of the record", 0, years.length - 1, 1, 1, (v) => `the last ${years[v]}`), S = DATA.shapes, tidy = (w) => { const all = w.reduce((a, b) => a + b, 0) * STEP_XI; return w.map((v) => v / all); };
  const p = plot(box, alt, (W) => {
    const { said } = DATA.seville[years[long.value]], prior = tidy(DATA.priors[spot(who)]), record = tidy(said), after = tidy(said.map((v, i) => v * prior[i])), H = 300, f = frame(W, H, [-1, 0.8], [0, 1.08 * Math.max(...after, ...record, ...prior)], { yticks: [], left: 6, xticks: [-0.8, -0.4, 0, 0.4, 0.8].map((v) => [v, num(v, v ? 1 : 0)]), x: "shape ξ", y: "how much belief" }), d = (w) => path(S.map(f.X), w.map(f.Y));
    return [H, f.s + inBox("up", f, W, H, fill(area(S.map(f.X), S.map(() => f.Y(0)), after.map(f.Y)), "f4", 0.3) + line(d(after), "f4", 2.4) + line(d(prior), "f2", 2) + line(d(record), "ink", 2, 'stroke-dasharray="5 4"'))];
  });
  const out = quiet(box); key(box, [["f2", "the prior"], ["ink", "the record alone (dashed)"], ["f4", "both: the posterior", "band"]]);
  const go = () => { long.put(); p.redraw(); const r = DATA.seville[years[long.value]], i = spot(who), a = r.shape[i], b = r.level[i]; say(out, `With ${years[long.value]} years the shape is `, [num(a[0], 2)], ` (${both(a, 2)}), and the ${DATA.period}-year level `, [degrees(b[0])], ` (${both(b)}).`); };
  long.input.oninput = go; show();
}

// ---- the shapes of other places
function elsewhere(box, alt) {
  const A = DATA.away, [lo, hi, n] = A.bins, wide = (hi - lo) / n, bell = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) * (wide / s / 2.5066);
  plot(box, alt, (W) => {
    const H = 290, f = frame(W, H, [lo, hi], [0, 1.12 * Math.max(...A.shares, bell(0, 0, A.parts.own))], { yticks: [], left: 6, xticks: [-0.6, -0.4, -0.2, 0, 0.2].map((v) => [v, num(v, v ? 1 : 0)]), x: "most likely shape ξ of a cell", y: "share of the cells" }), xs = range(lo, hi, 0.005);
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>` + A.shares.map((b, i) => `<rect x="${(f.X(lo + i * wide) + 0.5).toFixed(1)}" y="${f.Y(b).toFixed(1)}" width="${(f.X(wide) - f.X(0) - 1).toFixed(1)}" height="${(f.Y(0) - f.Y(b)).toFixed(1)}" fill="var(--f4)" opacity="0.45"/>`).join("") + line(path(xs.map(f.X), xs.map((x) => f.Y(bell(x, DATA.heat.centre, A.parts.own)))), "f2", 2.2) + upright(f, H, f.X(DATA.seville[72].shape[0][0]), "ink")];
  });
  const out = quiet(box); say(out, `The shapes of ${count(A.cells)} cells scatter by `, [`±${num(DATA.heat.sd, 3)}`], `. If all of them had the same true shape, records of ${A.years} years would still scatter them by `, [`±${num(A.parts.own, 3)}`], ".");
  key(box, [["f4", "cells of Iberia, far from Seville", "band"], ["f2", "one true shape for all, and only noise"], ["ink", "Seville's own, with a flat prior (dashed)"]]);
}

// ---- made-up records: the right prior and the wrong one
function judge(box, alt) {
  const LAWS = [["heat", "Heat, ξ = −0.22"], ["light", "Gumbel, ξ = 0"], ["rain", "Rain, ξ = 0.18"]]; let law = "heat"; const show = choose(box, LAWS, law, (v) => { law = v; go(); }), years = Object.keys(DATA.judge.heat.rows).map(Number), tools = make("div", box, "tools"), long = slider(tools, "Length of the record", 0, years.length - 1, 1, 1, (v) => `${years[v]} years`);
  const p = plot(box, alt, (W) => {
    const H = 264, J = DATA.judge[law], r = J.rows[years[long.value]], f = frame(W, H, [44, 72], [0, 4], { yticks: [], left: 6, xticks: range(45, 70, 5).map((v) => [v, String(v)]), x: `${DATA.period}-year level, °C`, y: "prior" });
    return [H, f.s + upright(f, H, f.X(J.level), "ink") + inBox("ju", f, W, H, WHO.map(([k, words], i) => { const q = r[spot(k)], y = f.Y(3.35 - i), miss = q.low + q.high > 0.2, c = miss ? "f1" : "f4"; return `<line x1="${f.X(q.ends[0]).toFixed(1)}" x2="${f.X(Math.min(q.ends[1], 80)).toFixed(1)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="9" opacity="0.4"/>` + dot(f.X(q.middle), y, c, 5) + text(W - f.R - 4, y - 10, `${words.split(",")[0]}: misses ${num(100 * (q.low + q.high), 0)} %`, "end"); }).join(""))];
  });
  const out = quiet(box); key(box, [["f4", "a typical 90 % range, and its middle", "band"], ["f1", "misses the truth in more than 20 % of the records", "band"], ["ink", "the true level (dashed)"]]);
  const go = () => { long.put(); p.redraw(); const J = DATA.judge[law], r = J.rows[years[long.value]], best = WHO.map(([k, w]) => [r[spot(k)].typical, w]).sort((a, b) => a[0] - b[0]), poor = best.at(-1); say(out, `The true level is ${degrees(J.level)}. Typical error with ${years[long.value]} years: `, [`${num(best[0][0], 1)} °C`], ` with the prior “${best[0][1].split(",")[0]}”, and ${num(poor[0], 1)} °C with “${poor[1].split(",")[0]}”.`); };
  long.input.oninput = go; show();
}

const FIGURES = { alone, update, elsewhere, judge };
