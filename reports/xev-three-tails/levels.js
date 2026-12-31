// ---- tutorial 4.5: four ways to an error bar on a return level, and a level for a building
const TOP = DATA.maxima, pts = ranked(TOP), WAYS = { delta: ["Delta method", "f2"], profile: ["Profile", "f3"], bootstrap: ["Bootstrap", "f1"], posterior: ["Posterior", "f4"] };

// ---- the band of each way
function ways(box, alt) {
  let who = "delta", i = flat(DATA.period), f; const C = DATA.curves, xs = C.paper, show = choose(box, Object.entries(WAYS).map(([k, [w]]) => [k, w]), who, (v) => { who = v; go(); });
  const at = (j) => { const k = clamp((i - xs[0]) / (xs[1] - xs[0]), 0, xs.length - 1.001), a = Math.floor(k); return C[who][a][j] + (k - a) * (C[who][a + 1][j] - C[who][a][j]); };
  const p = plot(box, alt, (W) => {
    const H = 330, B = C[who], c = WAYS[who][1]; f = frame(W, H, [-1, xs.at(-1)], [40, 53], { yticks: [40, 42, 44, 46, 48, 50, 52], xticks: yearTicks(W, 10000).filter(([, t]) => W > 480 || t !== "10,000").concat(W > 480 ? [] : [[flat(8000), "10,000"]]), x: "return period, years", y: "hottest day of the year, °C" }); const px = xs.map(f.X), Y = (v) => f.Y(clamp(v, 30, 70)), hot = Math.max(...TOP);
    return [H, f.s + inBox("wy", f, W, H, fill(area(px, B.map((b) => Y(b[1])), B.map((b) => Y(b[2]))), c, 0.24) + line(path(px, B.map((b) => Y(b[0]))), c, 2.6)) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(hot)}" y2="${f.Y(hot)}" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="2 4"/>` + text(f.L + 4, f.Y(hot) - 5, `1995, ${degrees(hot)}`, "start") + pts.filter(([x]) => x > -1).map(([x, y]) => dot(f.X(x), f.Y(y), "ink", 2.6)).join("") + `<line x1="${f.X(i)}" x2="${f.X(i)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [["ink", `the ${TOP.length} years`, "dot"], ...Object.values(WAYS).map(([w, c]) => [c, w])]);
  const go = () => { p.redraw(); const T = 1 / -Math.expm1(-Math.exp(-i)), a = at(0), down = a - at(1), up = at(2) - a; say(out, `${WAYS[who][0]}, once in ${T < 10 ? num(T, 1) : count(+T.toPrecision(2))} years: `, [degrees(a)], ", minus ", [num(down, 1)], " and plus ", [num(up, 1)], ", so ", `${num(at(1), 1)} to ${num(at(2), 1)}.`); };
  hover(p.svg, (x) => { i = clamp(f.back(x), 0.4, xs.at(-1)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 0.1 * d, 0.4, xs.at(-1)); go(); }); show();
}

// ---- three pictures of one level: the profile, the parabola and the posterior
function pictures(box, alt) {
  let t = String(DATA.period); const P = DATA.pictures, show = choose(box, Object.keys(P).map((k) => [k, `${count(+k)} years`]), t, (v) => { t = v; go(); });
  const p = plot(box, alt, (W) => {
    const { z, profile, delta, posterior } = P[t], H = 320, f = frame(W, H, [z[0], z.at(-1)], [0, 1.08], { yticks: [], left: 6, xticks: range(44, 50, 1).map((v) => [v, num(v, 0)]), x: `${count(+t)}-year level, °C`, y: "how well each level goes with the record" }), px = z.map(f.X), cut = f.Y(Math.exp(-DATA.drop));
    return [H, f.s + fill(area(px, z.map(() => f.Y(0)), posterior.map(f.Y)), "f4", 0.25) + `<line x1="${f.L}" x2="${W - f.R}" y1="${cut}" y2="${cut}" stroke="var(--ink)" stroke-width="1" stroke-dasharray="4 3"/>` + line(path(px, delta.map((v) => f.Y(Math.exp(v)))), "f2", 2.4) + line(path(px, profile.map((v) => f.Y(Math.exp(v)))), "f3", 2.4)];
  });
  const out = quiet(box); key(box, [["f2", "delta method, a normal curve"], ["f3", "profile likelihood"], ["f4", "posterior", "band"], ["ink", "cut for 90 % (dashed)"]]);
  const go = () => { p.redraw(); const w = (k) => both(DATA.ways[k][t]); say(out, `${count(+t)} years. Delta method `, [w("delta")], ", profile ", [w("profile")], ", posterior ", [`${w("posterior")} °C`], "."); }; show();
}

// ---- where the ranges miss the truth
function misses(box, alt) {
  const J = DATA.judge, KEYS = { "seville 30": "Heat, 30 years", "seville 72": "Heat, 72 years", "valencia 30": "Rain, 30 years", "valencia 72": "Rain, 72 years" }; let who = "seville 72"; const show = choose(box, Object.entries(KEYS), who, (v) => { who = v; go(); }), row = () => { const [a, n] = who.split(" "); return J[a].rows.find((r) => r.years === +n); };
  const p = plot(box, alt, (W) => {
    const H = 230, r = row(), left = 92, f = frame(W, H, [-12, 25], [0, 3], { left, y: " ", yticks: [], xticks: [[-10, "10 %"], [0, "0"], [10, "10 %"], [20, "20 %"]], x: "too high   ←   records missed   →   too low" }); let s = f.s;
    for (const v of [-5, 5]) s += `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1" stroke-dasharray="4 3"/>`;
    ["delta", "profile", "posterior"].forEach((k, j) => { const [low, high] = r.misses[k], y = f.Y(2.8 - j), h = f.Y(0) - f.Y(0.6), c = WAYS[k][1]; s += text(left - 8, y + h / 2 + 4, WAYS[k][0], "end", "ink") + `<rect x="${f.X(0)}" y="${y}" width="${f.X(100 * low) - f.X(0)}" height="${h}" fill="var(--${c})" opacity="0.8"/><rect x="${f.X(-100 * high)}" y="${y}" width="${f.X(0) - f.X(-100 * high)}" height="${h}" fill="var(--${c})" opacity="0.4"/>`; });
    return [H, s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.4"/>`];
  });
  const out = quiet(box); key(box, [["ink", "what a 90 % range should miss on each side (dashed)"]]);
  const go = () => { p.redraw(); const r = row(), all = (k) => `${num(100 * (1 - r.misses[k][0] - r.misses[k][1]), 0)} %`; say(out, `${KEYS[who]}. The truth is inside for the delta method in `, [all("delta")], ", for the profile in ", [all("profile")], ", for the posterior in ", [all("posterior")], " of the records."); }; show();
}

// ---- a level for a building
function design(box, alt) {
  const D = DATA.design, lives = [...new Set(D.map((d) => d.life))], chances = [...new Set(D.map((d) => d.chance))], tools = make("div", box, "tools"), life = slider(tools, "It has to stand for", 0, lives.length - 1, 1, lives.indexOf(50), (v) => (lives[v] === 1 ? "1 year" : `${lives[v]} years`)), chance = slider(tools, "Accepted chance to be passed in that time", 0, chances.length - 1, 1, chances.indexOf(0.1), (v) => `${num(100 * chances[v], 0)} %`), of = (l, c) => D.find((d) => d.life === l && d.chance === c);
  const p = plot(box, alt, (W) => {
    const c = chances[chance.value], H = 300, f = frame(W, H, [-0.5, lives.length - 0.5], [41, 54], { yticks: [42, 44, 46, 48, 50, 52, 54], xticks: lives.map((l, i) => [i, String(l)]), x: "years it has to stand", y: "level to design for, °C" });
    return [H, `<rect x="${f.X(life.value - 0.5)}" y="${f.T}" width="${f.X(1) - f.X(0)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.14"/>` + f.s + lives.map((l, i) => { const d = of(l, c), x = f.X(i); return `<line x1="${x}" x2="${x}" y1="${f.Y(d.level[1])}" y2="${f.Y(d.level[2])}" stroke="var(--f4)" stroke-width="4" stroke-linecap="round" opacity="0.6"/>` + dot(x, f.Y(d.level[0]), "f4", 5) + dot(x + 11, f.Y(d.predictive), "f1", 5); }).join("")];
  });
  const out = quiet(box); key(box, [["f4", "level for that chance: median and 90 %", "dot"], ["f1", "one number with the doubt inside", "dot"]]);
  const go = () => { life.put(); chance.put(); p.redraw(); const d = of(lives[life.value], chances[chance.value]); say(out, `That's the ${count(+d.period.toPrecision(3))}-year level: `, [degrees(d.level[0])], ` (${both(d.level)}). With the doubt inside: `, [degrees(d.predictive)], "."); };
  life.input.oninput = chance.input.oninput = go; go();
}

const FIGURES = { ways, pictures, misses, design };
