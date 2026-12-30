// ---- tutorial 10.1: the location is a random walk
const STEP = (v) => `${num(v, v < 0.1 ? 2 : 1)} °C a year`;

// ---- draws from the prior, for one step size at a time
function walks(box, alt) {
  const D = DATA.prior, S = DATA.dial.map((d) => d.step), tools = make("div", box, "tools"), l = slider(tools, "Step size s", 0, S.length - 1, 1, 2, (v) => STEP(S[v]));
  const p = plot(box, alt, (W) => { const H = 290, f = frame(W, H, SPAN, [-7, 7], { yticks: [-6, -4, -2, 0, 2, 4, 6], xticks: yearAxis(...SPAN, W), x: "year", y: `distance from ${FIRST}, °C` }), s = S[l.value], fan = YEARS.map((_, i) => 1.645 * s * Math.sqrt(i)); return [H, f.s + inBox("wa", f, W, H, fill(area(YEARS.map(f.X), fan.map((v) => f.Y(-v)), fan.map(f.Y)), "f4", 0.14) + rule(f, f.L, W - f.R, 0, "ink", "") + D.map((d, i) => line(path(YEARS.map(f.X), d.map((v) => f.Y(s * v))), ["f4", "f1", "f3", "f2", "muted"][i % 5], 2)).join(""))]; });
  const out = quiet(box); key(box, [["f4", "where 90 % of all walks are", "band"]]);
  const go = () => { l.put(); p.redraw(); const s = S[l.value]; say(out, `After one year the walk is `, [`± ${num(s, 2)} °C`], ` from where it was, after 25 years ± ${num(5 * s, 2)} °C, and after 71 years ± ${num(s * Math.sqrt(71), 1)} °C.`); };
  l.input.oninput = go; go();
}

// ---- the record with one step size at a time
function steps(box, alt) {
  const D = DATA.dial, tools = make("div", box, "tools"), l = slider(tools, "Step size s", 0, D.length - 1, 1, 1, (v) => STEP(D[v].step));
  const p = plot(box, alt, (W) => { const H = 310, f = axisOf(W, H), q = D[l.value].location; return [H, f.s + inBox("st", f, W, H, band(f, YEARS, q, "f4") + dots(f) + middle(f, YEARS, q, "f4", 2.6))]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of each year", "dot"], ["f4", "the location, and 90 %", "band"]]);
  const go = () => { l.put(); p.redraw(); const q = D[l.value].location, a = q[0], b = q.at(-1); say(out, `The location goes from ${degrees(a[0])} in ${FIRST} to `, [degrees(b[0])], ` in ${LAST} (${both(b)}).`); };
  l.input.oninput = go; go();
}

// ---- the step size before and after the data
function known(box, alt) {
  const K = DATA.known, n = K.steps.length, name = (k) => (k ? num(K.steps[k], 2) : "0"); let i = 0, f;
  const p = plot(box, alt, (W) => {
    const H = 260; f = frame(W, H, [-0.6, n - 0.4], [0, 1.15 * Math.max(...K.before, ...K.after)], { yticks: [], left: 6, xticks: K.steps.map((_, k) => [k, name(k)]).filter((_, k) => k % (W > 480 ? 2 : 3) === 0), x: "step size s, °C a year", y: "share of the belief" }); const w = (f.X(1) - f.X(0)) * 0.36, bar = (k, v, c, side) => `<rect x="${(f.X(k) + (side ? 0 : -w)).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${c})" opacity="${k === i ? 1 : 0.6}"/>`;
    return [H, f.s + K.before.map((v, k) => bar(k, v, "f2", 0) + bar(k, K.after[k], "f4", 1)).join("")];
  });
  const out = quiet(box); key(box, [["f2", "before the data", "band"], ["f4", "after the data", "band"]]);
  const go = () => { p.redraw(); say(out, i ? `A step near ${name(i)} °C a year` : `Hardly any step, below ${num(K.least, 2)} °C a year,`, ` had ${num(100 * K.before[i], 0)} % of the belief, and after 72 summers it has `, [`${num(100 * K.after[i], 0)} %`], "."); }, move = (v) => { i = clamp(v, 0, n - 1); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(i + d)); go();
}

// ---- after the last year: four opinions
const KIND = [["walk", "Walk"], ["gp", "GP, flat mean"], ["line", "Line"], ["leaning", "Walk around a line"]];
function future(box, alt) {
  let who = "walk", what = "location", year = 2060, f; const a = choose(box, KIND, who, (v) => { who = v; go(); }), b = choose(box, [["location", "Location"], ["level", `${DATA.period}-year level`]], what, (v) => { what = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, xs = DATA.years, rows = DATA.curves[who][what]; f = axisOf(W, H, [xs[0] - 1, xs.at(-1) + 1], [37, 52]); const q = rows[year - xs[0]];
    return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("fu", f, W, H, band(f, xs, rows, "f4") + dots(f) + middle(f, xs, rows, "f4") + rings(f, DATA.later)) + marked(f, year, q)];
  });
  const out = quiet(box); key(box, [["ink", "years that the fit has seen", "dot"], ["f4", "median and 90 %", "band"], ["ink", "2023 to 2026, not in the fit (rings)"]]);
  const go = () => { p.redraw(); const q = DATA.curves[who][what][year - DATA.years[0]]; say(out, `${year}: `, [degrees(q[0])], ` (${both(q)}).`); };
  const move = (v) => { year = clamp(v, DATA.years[0], DATA.years.at(-1)); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); a(); b();
}

// ---- a made-up station that was moved
function jump(box, alt) {
  const J = DATA.jump, at = J.true.findIndex((v, i) => i && v !== J.true[i - 1]); let who = "walk", f, i = at; const a = choose(box, [["walk", "Walk"], ["line", "Line"]], who, (v) => { who = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, q = J[who]; f = axisOf(W, H);
    return [H, f.s + inBox("ju", f, W, H, band(f, YEARS, q, "f4") + J.y.map((v, k) => dot(f.X(FIRST + k), f.Y(v), "muted", 2.8)).join("") + line(path(YEARS.map(f.X), J.true.map(f.Y)), "ink", 2, 'stroke-dasharray="6 4"') + middle(f, YEARS, q, "f4", 2.6)) + marked(f, FIRST + i, q[i])];
  });
  const out = quiet(box); key(box, [["muted", "a made-up record", "dot"], ["ink", "its true location (dashed)"], ["f4", "what the model says, and 90 %", "band"]]);
  const go = () => { p.redraw(); const q = J[who][i]; say(out, `Year ${i + 1}: the model says `, [degrees(q[0])], ` (${both(q)}), and the truth is ${degrees(J.true[i])}.`); }, move = (v) => { i = clamp(v, 0, J.y.length - 1); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x)) - FIRST), () => {}); arrows(p.svg, (d) => move(i + d)); a();
}

const FIGURES = { walks, steps, known, future, jump };
