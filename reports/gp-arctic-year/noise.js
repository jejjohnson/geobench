// ---- a year with uneven noise: blue two GPs, orange one noise, purple a window, black what was measured
const G = DATA.grid, MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"].map((m, i) => [15 + 30.44 * i, m]), deg = (v, d = 1) => `${num(v, d)} °C`;
const WAY = { one: ["One noise", "f1"], window: ["A window of 31 days", "f2"], two: ["Two GPs", "f4"] };
const temps = (W, H, more = {}) => frame(W, H, [1, 366], [-40, 20], { left: 32, yticks: [-40, -30, -20, -10, 0, 10, 20], xticks: MONTHS, x: " ", y: "daily mean temperature, °C", ...more });
const strip = (F, low, high, c, o = 0.2) => fill(area(G.map(F.X), low.map(F.Y), high.map(F.Y)), c, o), curve = (F, v, c, w = 2.4, more = "") => line(path(G.map(F.X), v.map(F.Y)), c, w, more);
const both = (v, s, k) => v.map((m, i) => m + k * s[i]), ranges = (F, f, c) => strip(F, both(f.mean, f.spread, -1.645), both(f.mean, f.spread, 1.645), c) + curve(F, f.mean, c);

// ---- the record (real)
function data(box, alt) {
  const D = DATA.all, day = unpack(D.day, Int16Array), t = unpack(D.celsius, Int16Array); let cloud = null;
  plot(box, alt, (W) => { const F = temps(W, 340); let d = ""; for (let i = 0; i < day.length; i++) d += `M${F.X(day[i]).toFixed(1)},${F.Y(t[i] / 10).toFixed(1)}h0`; let s = F.s + `<path d="${d}" fill="none" stroke="var(--muted)" stroke-width="2" stroke-linecap="round" opacity="0.35"/>`; DATA.x.forEach((x, i) => { s += dot(F.X(x), F.Y(DATA.y[i]), "f4", 3.4); }); DATA.strange.forEach((q) => { const X = F.X(q.day), Y = F.Y(q.celsius); s += `<circle cx="${X}" cy="${Y}" r="6" fill="var(--f1)" stroke="var(--paper)" stroke-width="1.5"/>` + text(X + 10, Y + (q.day > 100 ? 4 : -6), q.short, "start"); }); return [340, s]; });
  key(box, [["muted", `${count(day.length)} days, 1981 to 2005`, "dot"], ["f4", `the ${DATA.x.length} readings that we learn from`, "dot"], ["f1", "two strange days", "dot"]]);
}

// ---- how well do some readings know a noise? (live)
function few(box, alt) {
  const tools = make("div", box, "tools"), many = slider(tools, "Readings", 1, 100, 1, 5, (v) => `${v}`), us = range(-4, 12, 0.005), ss = range(0.02, 3, 0.02); let out = null;
  // the logarithm u of the noise has a flat prior, so the ends come from a wide grid of u; the drawn density of s = e^u has the factor 1 / s
  const law = (n) => { const w = us.map((u) => Math.exp(n / 2 - n * u - (n / 2) * Math.exp(-2 * u))), t = w.reduce((a, b) => a + b, 0), end = (q) => { let c = 0; return Math.exp(us.find((u, i) => (c += w[i] / t) >= q)); }, l = ss.map((s) => -(n + 1) * Math.log(s) - n / (2 * s * s)), m = Math.max(...l); return { p: l.map((v) => Math.exp(v - m)), low: end(0.05), high: end(0.95) }; };
  const a = plot(make("div", box), alt, (W) => { const F = frame(W, 250, [0, 3], [0, 1.08], { left: 8, yticks: [], xticks: [0, 0.5, 1, 1.5, 2, 2.5, 3].map((v) => [v, num(v, 1)]), x: "size of the noise, in units of the scatter that we saw", y: " " }), q = law(many.value), X = ss.map(F.X); return [250, F.s + fill(area(X, X.map(() => F.Y(0)), q.p.map(F.Y)), "f4", 0.25) + line(path(X, q.p.map(F.Y)), "f4", 2.4) + `<line x1="${F.X(1)}" x2="${F.X(1)}" y1="${F.Y(1.05)}" y2="${F.Y(0)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`]; });
  out = quiet(box); const go = () => { many.put(); a.redraw(); const q = law(many.value), n = many.value; say(out, `With ${n} reading${n > 1 ? "s" : ""}, the noise is `, [`between ${num(q.low, 2)} and ${num(q.high, q.high > 9.5 ? 0 : 2)}`], " times the scatter (90 %)."); }; many.input.oninput = go; go();
}

// ---- the three ways (computed), against all 25 years (real)
function ways(box, alt) {
  let w = "one", out = null; const two = halves(box, ["The temperature, with 90 % ranges", "The spread of a day"]);
  const a = plot(two[0], alt, (W) => { const F = temps(W, 300), q = DATA.fits[w]; let s = F.s + ranges(F, q, WAY[w][1]); DATA.x.forEach((x, i) => { s += dot(F.X(x), F.Y(DATA.y[i]), "ink", 2.4); }); return [300, s]; });
  const b = plot(two[1], alt, (W) => { const F = frame(W, 300, [1, 366], [0, 13], { left: 26, yticks: [0, 4, 8, 12], xticks: MONTHS, x: " ", y: "standard deviation, °C" }), q = DATA.fits[w], c = WAY[w][1]; return [300, F.s + (w === "one" ? "" : strip(F, q.low, q.high.map((v) => Math.min(v, 13)), c, w === "two" ? 0.2 : 0)) + curve(F, DATA.s, "ink", 2, 'stroke-dasharray="5 4"') + curve(F, q.spread, c)]; });
  key(box, [["ink", "a reading", "dot"], ["ink", "dashed: all 25 years"]]);
  const go = choose(box, Object.entries(WAY).map(([k, v]) => [k, v[0]]), "one", (v) => { w = v; a.redraw(); b.redraw(); if (!out) return; const s = DATA.fits[w].spread, i = 5, j = 40; say(out, `The spread of a day: `, [deg(s[i])], " at the end of January and ", [deg(s[j])], ` in the middle of July. All 25 years say ${deg(DATA.s[i])} and ${deg(DATA.s[j])}.`); }); out = quiet(box); go();
}

// ---- one year, with every day or one day in eight (computed)
function alone(box, alt) {
  let e = "1", out = null; const p = plot(make("div", box), alt, (W) => { const q = DATA.alone[e], F = temps(W, 310); let s = F.s + ranges(F, q, "f4") + curve(F, DATA.f, "ink", 1.8, 'stroke-dasharray="5 4"'); q.x.forEach((x, i) => { s += dot(F.X(x), F.Y(q.y[i]), "ink", e === "1" ? 1.8 : 3); }); return [310, s]; });
  key(box, [["ink", "a reading", "dot"], ["f4", "two GPs, with 90 % ranges", "band"], ["ink", "dashed: mean of 25 years"]]);
  const go = choose(box, [["1", "Every day"], ["8", "One day in eight"]], "1", (v) => { e = v; p.redraw(); if (out) say(out, `The curve has a length of `, [`${num(DATA.alone[e].length, 0)} days`], e === "1" ? ": it follows the weather, and calls it the season." : ": what is left is a season."); }); out = quiet(box); go();
}

// ---- two days, both 11 °C too warm (computed)
function strange(box, alt) {
  let w = "one", out = null; const ts = range(-36, 26, 0.2), two = halves(box, DATA.strange.map((q) => q.long)), top = 0.23;
  const P = two.map((c, i) => plot(c, alt, (W) => { const q = DATA.strange[i], F = frame(W, 230, [-36, 26], [0, top], { left: 8, yticks: [], xticks: [-30, -20, -10, 0, 10, 20].map((v) => [v, num(v, 0)]), x: "temperature of this day, °C", y: " " }), X = ts.map(F.X), g = ts.map((t) => F.Y(Math.exp(-0.5 * ((t - q[w].mean) / q[w].spread) ** 2) / q[w].spread / Math.sqrt(2 * Math.PI))), x = F.X(q.celsius); return [230, F.s + fill(area(X, X.map(() => F.Y(0)), g), WAY[w][1], 0.25) + line(path(X, g), WAY[w][1], 2.2) + `<line x1="${x}" x2="${x}" y1="${F.Y(top)}" y2="${F.Y(0)}" stroke="var(--ink)" stroke-width="2.4"/>`]; }));
  key(box, [["ink", "what it was"], ["muted", "what the model expects", "band"]]);
  const go = choose(box, Object.entries(WAY).map(([k, v]) => [k, v[0]]), "one", (v) => { w = v; P.forEach((p) => p.redraw()); if (!out) return; const [a, b] = DATA.strange; say(out, "Away from the mean, in standard deviations: ", [num(a[w].away, 1)], " in July and ", [num(b[w].away, 1)], " in January."); }); out = quiet(box); go();
}

// ---- month by month, on days of other years (computed)
function score(box, alt) {
  let n = "3", out = null; const p = plot(make("div", box), alt, (W) => { const F = frame(W, 290, [0.5, 12.5], [55, 102], { left: 30, yticks: [60, 70, 80, 90, 100], xticks: MONTHS.map(([, m], i) => [i + 1, m]), x: " ", y: "90 % ranges that hold, %" }); let s = F.s + `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(90)}" y2="${F.Y(90)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`; for (const [w, [, c]] of Object.entries(WAY)) { const v = DATA.score[w][n].months, X = v.map((_, i) => F.X(i + 1)), Y = v.map((u) => F.Y(100 * u)); s += line(path(X, Y), c, 2.4) + X.map((x, i) => `<circle cx="${x}" cy="${Y[i]}" r="3.6" fill="var(--${c})"/>`).join(""); } return [290, s]; });
  key(box, Object.values(WAY).map(([a, c]) => [c, a]));
  const go = choose(box, [["1", "One year"], ["3", "Three years"], ["5", "Five years"]], n, (v) => { n = v; p.redraw(); if (out) say(out, "Over the whole year: ", ...Object.entries(WAY).flatMap(([w, [a]], i) => [`${i ? ", " : ""}${a.toLowerCase().replace("gps", "GPs")} `, [`${num(100 * DATA.score[w][n].inside, 0)} %`]]), "."); }); out = quiet(box); go();
}

const FIGURES = { data, few, ways, alone, strange, score };
