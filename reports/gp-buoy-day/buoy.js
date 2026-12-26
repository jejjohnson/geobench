const C = (v, d = 2) => `${num(v, d)} °C`, pieces = (xs, ys) => { let s = "", pen = false; ys.forEach((y, i) => { if (y == null || Number.isNaN(y)) { pen = false; return; } s += (pen ? "L" : "M") + xs[i].toFixed(1) + "," + y.toFixed(1); pen = true; }); return s; };
const fallback = (v, f) => (v == null ? null : f(v));
const JUNE = (W) => range(0, 13, 1).filter((d) => W > 520 || d % 2 === 0).map((d) => [d + 0.5, `${d + 5}`]);
const bar = (f, x, w, v, floor, colour, o = 1) => `<rect x="${f.X(x)}" y="${f.Y(v)}" width="${f.X(x + w) - f.X(x)}" height="${Math.max(0, f.Y(floor) - f.Y(v))}" fill="var(--${colour})" opacity="${o}"/>`;

// ---- the readings (real)
function data(box, alt) {
  let view = "year"; const names = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"], starts = [0, 59, 120, 181, 243, 304];
  const p = plot(make("div", box), alt, (W) => {
    if (view === "year") { const f = frame(W, 280, [0, 365], [22, 33], { yticks: [24, 26, 28, 30, 32], xticks: starts.map((d, i) => [d + 15, names[i]]), x: "2023", y: "water temperature, °C" }); return [280, f.s + `<rect x="${f.X(155)}" y="${f.T}" width="${f.X(169) - f.X(155)}" height="${280 - f.T - f.B}" fill="var(--f1)" opacity="0.2"/>` + line(pieces(DATA.year.map((_, i) => f.X(i / 12)), DATA.year.map((v) => fallback(v, f.Y))), "f4", 1.1)]; }
    const H = 330, f = frame(W, 240, [0, 14], [27.8, 30.2], { yticks: [28, 28.5, 29, 29.5, 30], digits: 1, xticks: JUNE(W), x: "\u00a0", y: "water temperature, °C" }); let s = f.s + line(pieces(DATA.two.map((_, i) => f.X(i / 144)), DATA.two.map((v) => fallback(v, f.Y))), "f4", 1.5);
    const Y = (v) => 312 - v * 5; DATA.wind.forEach((v, d) => { s += `<rect x="${f.X(d + 0.12)}" y="${Y(v)}" width="${f.X(0.76) - f.X(0)}" height="${v * 5}" fill="var(--f2)" opacity="0.55"/>` + (W > 520 || d % 2 === 0 ? text(f.X(d + 0.5), Y(v) - 4, num(v, W > 520 ? 1 : 0)) : ""); });
    return [H, s + text(0, 256, "wind, m/s, mean of the day", "start") + text((f.L + W) / 2, H - 2, "June 2023, UTC")];
  });
  const go = choose(box, [["year", "The whole year"], ["two", "Two weeks in June"]], "year", (k) => { view = k; p.redraw(); tell(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = () => (view === "year" ? say(out, "Between the lowest and the highest reading of the year there are ", ["9.3 °C"], ". The orange stripe is the two weeks of the other view.") : say(out, "On 11 June, with 2.1 m/s of wind, the water warmed by ", ["1.7 °C"], ". Three days later, with 7.7 m/s, there is hardly a day to see."));
  go();
}

// ---- a day from cosines (mean summer day real, sunlight from a formula)
const SUN = range(0, 71, 1).map((i) => Math.max(0, Math.cos((2 * Math.PI * ((i + 0.5) / 72 - 0.5)))));
function waves(day) { const n = day.length; return range(0, 12, 1).map((j) => { let a = 0, b = 0; day.forEach((v, i) => { const t = (2 * Math.PI * j * (i + 0.5)) / n; a += v * Math.cos(t); b += v * Math.sin(t); }); const c = (j ? 2 : 1) / n; return [a * c, b * c]; }); }
function cosines(box, alt) {
  const SETS = { sea: { day: DATA.mean, y: [-0.3, 0.35], ticks: [-0.2, 0, 0.2], unit: "°C from the mean of the day", d: 1 }, sun: { day: SUN, y: [-0.2, 1.15], ticks: [0, 0.5, 1], unit: "sunlight, share of noon", d: 1 } }; for (const s of Object.values(SETS)) s.w = waves(s.day);
  let k = "sea"; const tools = make("div", box, "tools"), J = slider(tools, "Cosines", 0, 8, 1, 1, (v) => `${v}`);
  const sum = (s, J) => s.day.map((_, i) => { let v = 0; for (let j = 0; j <= J; j++) { const t = (2 * Math.PI * j * (i + 0.5)) / 72; v += s.w[j][0] * Math.cos(t) + s.w[j][1] * Math.sin(t); } return v; });
  const row = make("div", box, "row"), p = plot(make("div", row), alt, (W) => { const s = SETS[k], f = frame(W, 250, [0, 24], s.y, { yticks: s.ticks, digits: s.d, xticks: [0, 6, 12, 18, 24].map((h) => [h === 24 ? 23.4 : h, `${h}`]), x: "solar time, hours", y: s.unit }), xs = s.day.map((_, i) => f.X((i + 0.5) / 3)); return [250, f.s + line(path(xs, s.day.map(f.Y)), "ink", 1.6, 'stroke-dasharray="5 4"') + line(path(xs, sum(s, J.value).map(f.Y)), "f1", 2.4)]; });
  const q = plot(make("div", row), "Size of each harmonic", (W) => { const s = SETS[k], a = s.w.slice(1, 9).map((c) => Math.hypot(...c)), top = k === "sea" ? 0.25 : 0.55, f = frame(W, 250, [0.5, 8.5], [0, top], { yticks: k === "sea" ? [0, 0.1, 0.2] : [0, 0.2, 0.4], digits: 1, xticks: range(1, 8, 1).map((j) => [j, `${j}`]), x: "turns per day", y: "size of each cosine" }); return [250, f.s + a.map((v, i) => bar(f, i + 0.65, 0.7, v, 0, i < J.value ? "f1" : "muted", i < J.value ? 1 : 0.45)).join("")]; });
  const go = choose(box, [["sea", "The water, mean summer day"], ["sun", "The sunlight"]], "sea", (v) => { k = v; draw(); }); key(box, [["ink", "the day"], ["f1", "the sum of the cosines"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); q.redraw(); const s = SETS[k], g = sum(s, J.value), e = Math.max(...s.day.map((v, i) => Math.abs(v - g[i]))); say(out, J.value ? `With ${J.value} cosine${J.value > 1 ? "s" : ""}, the largest error is ` : "With the mean only, the largest error is ", [k === "sea" ? C(e, 3) : `${num(100 * e, 1)} %`], k === "sea" ? "." : " of the light at noon."); };
  J.input.oninput = () => { J.put(); draw(); }; go();
}

// ---- the periodic kernel, cut (exact)
function shares(ell) { const x = 1 / ell ** 2, n = 400, q = range(0, 24, 1).map((j) => { let s = 0; for (let i = 0; i < n; i++) { const t = (Math.PI * (i + 0.5)) / n; s += Math.exp(x * (Math.cos(t) - 1)) * Math.cos(j * t); } return ((j ? 2 : 1) * s) / n; }); return q; }
function harmonics(box, alt) {
  const tools = make("div", box, "tools"), L = slider(tools, "Shape ℓ_d", 0.25, 1.5, 0.05, 0.5, (v) => num(v, 2)), J = slider(tools, "Harmonics J", 0, 12, 1, 2, (v) => `${v}`), row = make("div", box, "row"), T = range(0, 100, 1).map((i) => i / 100); let q = shares(0.5);
  const p = plot(make("div", row), alt, (W) => { const f = frame(W, 250, [0, 1], [-0.3, 1.08], { yticks: [0, 0.5, 1], digits: 1, xticks: [0, 6, 12, 18, 24].map((h) => [h === 24 ? 0.97 : h / 24, `${h}`]), x: "time between two readings, hours", y: "kernel" }), xs = T.map(f.X); return [250, f.s + line(path(xs, T.map((t) => f.Y(Math.exp((-2 * Math.sin(Math.PI * t) ** 2) / L.value ** 2)))), "ink", 1.6, 'stroke-dasharray="5 4"') + line(path(xs, T.map((t) => f.Y(q.slice(0, J.value + 1).reduce((s, c, j) => s + c * Math.cos(2 * Math.PI * j * t), 0)))), "f1", 2.4)]; });
  const b = plot(make("div", row), "Share of each harmonic", (W) => { const f = frame(W, 250, [-0.5, 12.5], [0, 0.9], { yticks: [0, 0.2, 0.4, 0.6, 0.8], digits: 1, xticks: [0, 2, 4, 6, 8, 10, 12].map((j) => [j, `${j}`]), x: "harmonic j", y: "share of the variance" }); return [250, f.s + q.slice(0, 13).map((v, j) => bar(f, j - 0.35, 0.7, v, 0, j <= J.value ? "f1" : "muted", j <= J.value ? 1 : 0.45)).join("")]; });
  key(box, [["ink", "the kernel we meant"], ["f1", "the harmonics we keep"], ["muted", "left out", "band"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { q = shares(L.value); p.redraw(); b.redraw(); const left = Math.max(0, 1 - q.slice(0, J.value + 1).reduce((a, v) => a + v, 0)), need = range(0, 24, 1).find((j) => 1 - q.slice(0, j + 1).reduce((a, v) => a + v, 0) < 0.001); say(out, "Left out: ", [left < 5e-5 ? "less than 0.01 %" : `${num(100 * left, left < 0.01 ? 2 : 1)} %`], " of the variance. To leave out less than 0.1 % you need ", [`J = ${need}`], "."); };
  for (const s of [L, J]) s.input.oninput = () => { s.put(); draw(); }; draw();
}

// ---- the RBF as a fraction (exact)
const EXP = (P, x) => { let s = 1, t = 1; for (let n = 1; n <= P; n++) { t *= x / n; s += t; } return s; };
function rational(box, alt) {
  let view = "S"; const tools = make("div", box, "tools"), P = slider(tools, "Numbers in the state P", 1, 8, 1, 2, (v) => `${v}`), WS = range(0, 120, 1).map((i) => i / 20), TS = range(0, 60, 1).map((i) => i / 20);
  const p = plot(make("div", box), alt, (W) => {
    const k = DATA.k[P.value - 1], xt = [0, 1, 2, 3].map((v) => [v === 3 ? 2.97 : v, `${v}`]), dash = 'stroke-dasharray="5 4"';
    if (view === "S") { const f = frame(W, 290, [0, 6], [-8, 0.6], { yticks: [], xticks: [0, 1, 2, 3, 4, 5, 6].map((v) => [v === 6 ? 5.92 : v, `${v}`]), x: "frequency × memory, ω ℓ_s", y: "spectrum, 1 at frequency zero", left: 52 }), log = (v) => f.Y(Math.max(-8, Math.log10(v))); let s = f.s; for (const e of [0, -2, -4, -6, -8]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(e)}" y2="${f.Y(e)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(e) + 4, e ? `10<tspan dy="-5" font-size="80%">${num(e, 0)}</tspan>` : "1", "end"); return [290, s + line(path(WS.map(f.X), WS.map((w) => log(Math.exp((-w * w) / 2)))), "ink", 1.6, dash) + line(path(WS.map(f.X), WS.map((w) => log(1 / EXP(P.value, (w * w) / 2)))), "f1", 2.4)]; }
    const gap = view === "gap", f = frame(W, 290, [0, 3], gap ? [-0.05, 0.16] : [-0.05, 1.8], { yticks: gap ? [-0.05, 0, 0.05, 0.1, 0.15] : [0, 0.5, 1, 1.5], digits: gap ? 2 : 1, xticks: xt, x: "time between two readings, in memories ℓ_s", y: gap ? "simpler kernel minus the RBF" : "kernel" }), xs = TS.map(f.X), rbf = TS.map((t) => Math.exp((-t * t) / 2));
    return [290, f.s + (gap ? line(path(xs, k.map((v, i) => f.Y(Math.min(0.16, v - rbf[i])))), "f1", 2.4) : line(path(xs, rbf.map(f.Y)), "ink", 1.6, dash) + line(path(xs, k.map(f.Y)), "f1", 2.4))];
  });
  const go = choose(box, [["S", "Spectrum"], ["k", "Kernel"], ["gap", "Gap"]], "S", (v) => { view = v; draw(); }); key(box, [["ink", "the RBF"], ["f1", "one over a polynomial"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const over = DATA.k[P.value - 1][0] - 1; say(out, "Too much variance: ", [`${num(100 * over, over < 0.01 ? 2 : 1)} %`], P.value === 1 ? ". With one number this is an exponential kernel, and its draws are rough." : `. A draw from this prior has ${P.value - 1} derivative${P.value > 2 ? "s" : ""}, and one from the RBF has infinitely many.`, view === "gap" && P.value === 1 ? " The curve is cut at the top." : ""); };
  P.input.oninput = () => { P.put(); draw(); }; go();
}

// ---- nats lost on two weeks (computed)
function nats(box, alt) {
  let view = "J", legend; const show = (v) => (v >= 10 ? num(v, 0) : v >= 1 ? num(v, 1) : v >= 0.01 ? num(v, 2) : v >= 0.001 ? num(v, 3) : num(v, 4));
  const p = plot(make("div", box), alt, (W) => {
    const J = view === "J", vals = J ? DATA.nats.J.slice(0, 4) : DATA.nats.P, x0 = J ? 0 : 1, f = frame(W, 300, [x0 - 0.5, x0 + vals.length - 0.5], [-4.3, 3.5], { yticks: [], xticks: vals.map((_, i) => [i + x0, `${i + x0}`]), x: J ? "harmonics J" : "numbers in the state P", y: "nats lost", left: 50 }), log = (v) => f.Y(Math.max(-4.3, Math.log10(v))); let s = f.s;
    for (const e of [-4, -2, 0, 2]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(e)}" y2="${f.Y(e)}" stroke="var(--${e ? "rule" : "ink"})"/>` + text(f.L - 6, f.Y(e) + 4, e < 0 ? num(10 ** e, -e) : `${10 ** e}`, "end");
    const points = (v, first, colour, side) => line(path(v.map((_, i) => f.X(i + first)), v.map(log)), colour, 2) + v.map((n, i) => dot(f.X(i + first), log(n), colour, 5) + (side(i) === 0 ? "" : text(f.X(i + first) + (side(i) === "right" ? 9 : side(i) === "left" ? -9 : 0), log(n) + (side(i) === "below" ? 18 : -5), show(n), side(i) === "right" ? "start" : side(i) === "left" ? "end" : "middle", "ink"))).join("");
    return [300, s + points(vals, x0, "f1", (i) => (J ? "right" : i ? "below" : "right")) + (J ? "" : points(DATA.nats.matern, 1, "f4", (i) => ["left", 0, "right"][i]))];
  });
  const go = choose(box, [["J", "Fewer harmonics"], ["P", "A rational RBF"]], "J", (v) => { view = v; p.redraw(); legend?.remove(); legend = v === "J" ? key(box, [["f1", "the day with J harmonics", "dot"]]) : key(box, [["f1", "one over a polynomial", "dot"], ["f4", "a Matérn 1/2, 3/2 or 5/2 in its place", "dot"]]); out.before(legend); say(out, ...(v === "J" ? ["With two harmonics we lose ", [`${show(DATA.nats.J[2])} nats`], ", far below the black line at 1."] : ["With two numbers the fraction (", show(DATA.nats.P[1]), ") and the Matérn-3/2 (", show(DATA.nats.matern[1]), ") are ", ["equally good"], ". With three the fraction wins."])); }), out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- the three parts (computed)
function split(box, alt) {
  let bars = true; const n = DATA.day.length, H = 470;
  const p = plot(make("div", box), alt, (W) => { const X = (i) => 42 + (i / n) * (W - 48), xs = DATA.day.map((_, i) => X(i)); let s = ""; const pane = (top, h, lo, hi, ticks, name) => { const Y = (v) => top + ((hi - v) / (hi - lo)) * h; for (const t of ticks) s += `<line x1="42" x2="${W - 6}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--rule)"/>` + text(36, Y(t) + 4, num(t, 1), "end"); s += text(0, top - 7, name, "start"); return Y; };
    let Y = pane(18, 170, 27.8, 30.2, [28, 28.5, 29, 29.5, 30], "the slow sea and the readings, °C"); DATA.two.forEach((v, i) => { if (v != null && i % 3 === 0) s += `<circle cx="${X(i / 3).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="1.1" fill="var(--muted)"/>`; }); const band = (m, sd, c) => (bars ? fill(area(xs, m.map((v, i) => Y(v - 2 * sd[i])), m.map((v, i) => Y(v + 2 * sd[i]))), c, 0.2) : ""); s += band(DATA.slow, DATA.slow_bar, "f4") + line(path(xs, DATA.slow.map(Y)), "f4", 2.2);
    Y = pane(216, 110, -0.8, 0.8, [-0.5, 0, 0.5], "the day, °C"); s += band(DATA.day, DATA.day_bar, "f1") + line(path(xs, DATA.day.map(Y)), "f1", 2.2); Y = pane(352, 84, -0.6, 0.6, [-0.5, 0, 0.5], "the rest, °C"); s += line(path(xs, DATA.rest.map(Y)), "f2", 1.6);
    for (const [d, w] of JUNE(W)) s += text(X((d * n) / 14), H - 16, w); return [H, s + text((42 + W) / 2, H - 1, "June 2023, UTC")]; });
  const g = spaced(box), b = button(g, "Error bars", () => { bars = !bars; b.setAttribute("aria-pressed", bars); p.redraw(); }); b.setAttribute("aria-pressed", true);
  key(box, [["f4", "slow"], ["f1", "day"], ["f2", "rest"], ["muted", "readings", "dot"]]); const sd = DATA.day_bar.reduce((a, v) => a + 2 * v, 0) / n; say(make("div", box, "say"), "The band of the day is ", [`± ${C(sd)}`], " on average. The constant part of the day (hand 0) is drawn with the slow sea.");
}

// ---- two looks a day don't say when the water is warmest (exact)
function phase(box, alt) {
  const LOOKS = [1.5, 13.5], RISE = 0.3, tools = make("div", box, "tools"), top = slider(tools, "Warmest at", 9.5, 17.5, 0.5, 16.5, (v) => `${Math.floor(v)}:${v % 1 ? "30" : "00"}`), T = range(0, 48, 0.25);
  const size = (h) => RISE / 2 / Math.cos((2 * Math.PI * (13.5 - h)) / 24), day = (h) => (t) => size(h) * Math.cos((2 * Math.PI * (t - h)) / 24);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 250, [0, 48], [-0.36, 0.36], { yticks: [-0.3, -0.15, 0, 0.15, 0.3], digits: 2, xticks: [0, 12, 24, 36, 48].map((h) => [h === 48 ? 46.8 : h || 0.6, `${h % 24}`]), x: "solar time, hours, two days", y: "°C from the mean of the day", left: 42 }), xs = T.map(f.X); let s = f.s; for (const h of range(9.5, 17.5, 1)) s += line(path(xs, T.map((t) => f.Y(day(h)(t)))), "muted", 1, 'opacity="0.35"'); s += line(path(xs, T.map((t) => f.Y(day(top.value)(t)))), "f1", 2.6); for (const d of [0, 24]) for (const h of LOOKS) s += dot(f.X(d + h), f.Y(day(top.value)(h)), "ink", 5); return [250, s]; });
  key(box, [["ink", "two looks a day", "dot"], ["f1", "a day with this maximum"], ["muted", "others that fit as well"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, "This day warms by ", [C(2 * size(top.value))], " from its minimum to its maximum, and it goes through all looks. So do the grey ones."); }; top.input.oninput = () => { top.put(); draw(); }; draw();
}

// ---- the hidden half of the year (computed)
function looks(box, alt) {
  let way = "page"; const n = DATA.hidden.water.length, days = Math.round(n / 48);
  const p = plot(make("div", box), alt, (W) => {
    const f = frame(W, 300, [0, days], DATA.hidden.range, { yticks: range(29, 33, 0.5), digits: 1, xticks: range(0, days - 1, 1).filter((d) => W > 520 || d % 2 === 0).map((d) => [d + 0.5, `${d + DATA.hidden.first}`]), x: "August 2023, UTC", y: "water temperature, °C" }), xs = range(0, n - 1, 1).map((i) => f.X(i / 48)); let s = f.s; const m = DATA.hidden[way];
    if (way === "page") s += fill(area(xs, m.map((v, i) => f.Y(v - 2 * DATA.hidden.bar[i])), m.map((v, i) => f.Y(v + 2 * DATA.hidden.bar[i]))), "f1", 0.2);
    s += line(pieces(xs, DATA.hidden.water.map((v) => fallback(v, f.Y))), "muted", 1.4) + line(path(xs, m.map(f.Y)), "f1", 2.3); for (const [t, v] of DATA.hidden.looks) s += dot(f.X(t), f.Y(v), "ink", 4.5); return [300, s];
  });
  const WORDS = { page: "The hands know from the first half when the water is warmest", alone: "The same model, but it never saw a whole day", line: "No model at all" };
  const go = choose(box, [["page", "This page"], ["alone", "Without the first half"], ["line", "Straight lines"]], "page", (k) => { way = k; p.redraw(); say(out, WORDS[k], ". Typical error from 06:30 to 16:30, over the whole second half: ", [C(DATA.errors[k])], "."); });
  key(box, [["ink", "what the model sees", "dot"], ["f1", "its guess"], ["muted", "hidden readings"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

const FIGURES = { data, cosines, harmonics, rational, nats, split, phase, looks };
