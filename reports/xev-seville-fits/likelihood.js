// ---- tutorial 6.1: every year votes, the way up, who pulls on the shape, and what short records do
const BEST = DATA.best;

function record(box, alt) {
  yearly(box, alt, (i) => { const each = logDensity(TOP[i], ...BEST), all = TOP.map((v) => logDensity(v, ...BEST)), mean = all.reduce((a, b) => a + b, 0) / all.length, rank = all.filter((q) => q < each).length + 1; return [`${FIRST + i}: `, [degrees(TOP[i])], ". Under the best law this year adds ", [`${num(each, 2)} nats`], ` to the total of ${num(mean * all.length, 1)}. The average year adds ${num(mean, 2)}`, rank === 1 ? ", and no year adds less." : "."]; });
}

// ---- the likelihood over scale and shape, and the ways up
const WAY = { slope: ["Down the slope", "f3"], blunt: ["Newton as it is", "f1"], newton: ["Newton with care", "f4"], bfgs: ["BFGS", "f2"] };
function climb(box, alt) {
  let from = "wide", who = "newton"; const S = DATA.surface, lost = unpack(S.lost, Int16Array), nx = S.scale[2], ny = S.shape[2], dx = (S.scale[1] - S.scale[0]) / (nx - 1), dy = (S.shape[1] - S.shape[0]) / (ny - 1), CUTS = [1, 3, 10, 30, 100], band = (i) => (lost[i] < 0 ? 0 : CUTS.filter((q) => lost[i] <= q * 100).length);
  const a = choose(box, [["gumbel", "Start close"], ["wide", "Start too wide"], ["tight", "Start too tight"]], from, (v) => { from = v; fresh(); }), b = choose(box, Object.entries(WAY).map(([k, [w]]) => [k, w]), who, (v) => { who = v; fresh(); });
  const tools = make("div", box, "tools"), step = slider(tools, "Steps taken", 0, 1, 1, 0, (v) => count(DATA.ways[from][who].index[v] ?? 0));
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [S.scale[0], S.scale[1]], [S.shape[0], S.shape[1]], { yticks: [-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6], digits: 1, xticks: range(1, 7, 1).map((v) => [v, String(v)]), x: "scale σ, °C", y: "shape ξ" }); let s = "";
    for (let j = 0; j < ny; j++) for (let i = 0, k; i < nx; i = k) { const c = band(j * nx + i); for (k = i + 1; k < nx && band(j * nx + k) === c; k++); if (c) s += `<rect x="${f.X(S.scale[0] + (i - 0.5) * dx).toFixed(1)}" y="${f.Y(S.shape[0] + (j + 0.5) * dy).toFixed(1)}" width="${((k - i) * (f.X(dx) - f.X(0)) + 0.4).toFixed(1)}" height="${(f.Y(0) - f.Y(dy) + 0.4).toFixed(1)}" fill="var(--f4)" opacity="${[0, 0.08, 0.16, 0.26, 0.4, 0.6][c]}"/>`; }
    const w = DATA.ways[from][who], at = w.at.slice(0, step.value + 1), xy = at.map((v) => [f.X(clamp(v[1], -1, 12)), f.Y(clamp(v[2], -2, 2))]), c = WAY[who][1];
    return [H, inBox("cl", f, W, H, s) + f.s + inBox("cp", f, W, H, line(path(xy.map((q) => q[0]), xy.map((q) => q[1])), "ink", 1.8) + (at.length < 40 ? xy.map((q) => dot(...q, "ink", 3)).join("") : "") + `<circle cx="${f.X(BEST[1])}" cy="${f.Y(BEST[2])}" r="8" fill="none" stroke="var(--ink)" stroke-width="1.6"/>` + dot(...xy.at(-1), "f1", 5.5))];
  });
  const out = quiet(box); key(box, [["f4", "darker is more likely: within 1, 3, 10, 30 and 100 nats", "band"], ["ink", "the steps", "dot"], ["f1", "where it is now (the top has a ring)", "dot"]]);
  const go = () => { step.put(); p.redraw(); const w = DATA.ways[from][who], i = step.value, end = i === w.at.length - 1; say(out, `${WAY[who][0]}, after ${count(w.index[i])} steps: `, [`σ = ${num(w.at[i][1], 2)} °C, ξ = ${num(w.at[i][2], 2)}`], `, ${w.lost[i] < 0.005 ? "at the top" : `${num(w.lost[i], w.lost[i] < 1 ? 2 : 1)} nats below the top`}.`, end && w.broke ? " The next step lands where the record is impossible, and it's over." : end && w.steps !== null ? ` It was close enough after ${count(w.steps)}.` : ""); };
  const fresh = () => { const w = DATA.ways[from][who]; step.input.max = w.at.length - 1; step.value = w.at.length - 1; go(); };
  step.input.oninput = go; b(); a();
}

// ---- how hard a year pulls on the shape, as a function of its temperature
function votes(box, alt) {
  const V = DATA.votes, [m, s, xi] = BEST, h = 1e-4, pull = (y) => (logDensity(y, m, s, xi + h) - logDensity(y, m, s, xi - h)) / (2 * h), xs = range(38, 47.4, 0.05), end = m - s / xi; let n = HOT, f;
  const p = plot(box, alt, (W) => {
    const H = 310; f = frame(W, H, [38, 47.8], [-5, 15], { yticks: [-5, 0, 5, 10, 15], xticks: range(38, 47, W < 480 ? 2 : 1).map((v) => [v, String(v)]), x: "hottest day of the year, °C", y: "pull on the shape" });
    const near = [...V.pull.map((q, i) => [q, i])]; return [H, f.s + rule(f, f.L, W - f.R, 0, "ink", "") + text(f.L + 6, f.Y(14), "towards a heavy tail", "start") + text(W - f.R - 6, f.Y(-4.4), "towards a ceiling", "end") + inBox("vo", f, W, H, line(path(xs.map(f.X), xs.map((x) => f.Y(pull(x)))), "f4", 2.2)) + near.map(([q, i]) => dot(f.X(TOP[i]), f.Y(q), i === n ? "f1" : "ink", i === n ? 6 : 3)).join("")];
  });
  const out = quiet(box); key(box, [["f4", "pull of a year with this temperature"], ["ink", `the ${TOP.length} years`, "dot"]]);
  const go = () => { p.redraw(); say(out, `${FIRST + n}, ${degrees(TOP[n])}. Without it the shape is `, [num(V.shape[n], 2)], ` instead of ${num(xi, 2)}, and the ${DATA.period}-year level `, [degrees(V.level[n])], ` instead of ${num(DATA.level, 1)}.`); };
  const order = TOP.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).map((q) => q[1]);
  hover(p.svg, (x) => { const v = f.back(x); n = TOP.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(TOP[b] - v) ? i : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { n = order[clamp(order.indexOf(n) + d, 0, order.length - 1)]; go(); }); go();
}

// ---- made-up records: the shapes that come out
function errors(box, alt) {
  const J = DATA.judge, NAMES = { heat: "Heat, ξ = −0.22", light: "Gumbel, ξ = 0", rain: "Rain, ξ = 0.18" }; let who = "heat"; const [lo, hi, n] = DATA.bins, wide = (hi - lo) / n, show = choose(box, Object.entries(NAMES), who, (v) => { who = v; go(); }), years = J.heat.rows.map((r) => r.years), tools = make("div", box, "tools"), long = slider(tools, "Length of the record", 0, years.length - 1, 1, 2, (v) => `${years[v]} years`);
  const p = plot(box, alt, (W) => {
    const H = 280, { shape, rows } = J[who], r = rows[long.value], f = frame(W, H, [lo, hi], [0, 1.1 * Math.max(...r.bins, wide / r.error / 2.5066)], { yticks: [], left: 6, xticks: [-0.8, -0.4, 0, 0.4, 0.8].map((v) => [v, num(v, v ? 1 : 0)]), x: "most likely shape ξ", y: "share of the records" }), xs = range(lo, hi, 0.01), bell = xs.map((x) => (wide / r.error / 2.5066) * Math.exp(-0.5 * ((x - shape) / r.error) ** 2));
    return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>` + r.bins.map((b, i) => `<rect x="${(f.X(lo + i * wide) + 0.5).toFixed(1)}" y="${f.Y(b).toFixed(1)}" width="${(f.X(wide) - f.X(0) - 1).toFixed(1)}" height="${(f.Y(0) - f.Y(b)).toFixed(1)}" fill="var(--f4)" opacity="0.45"/>`).join("") + line(path(xs.map(f.X), bell.map(f.Y)), "f2", 2.2) + upright(f, H, f.X(shape), "ink")];
  });
  const out = quiet(box); key(box, [["f4", `${count(DATA.records)} made-up records`, "band"], ["f2", "what the curvature promises"], ["ink", "the true shape (dashed)"]]);
  const go = () => { long.put(); p.redraw(); const r = J[who].rows[long.value]; say(out, `With ${r.years} years the shapes scatter by `, [`±${num(r.spread, 2)}`], `, and the typical error bar says ±${num(r.error, 2)}. The 90 % range holds the truth in `, [`${num(100 * r.inside, 0)} %`], r.top < 0.9995 ? ` of the records with a top. The other ${num(100 * (1 - r.top), r.top > 0.99 ? 1 : 0)} % have none.` : "."); };
  long.input.oninput = go; show();
}

const FIGURES = { record, climb, votes, errors };
