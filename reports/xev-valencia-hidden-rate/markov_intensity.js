const bell = (x, m, v) => Math.exp((-0.5 * (x - m) ** 2) / v) / Math.sqrt(2 * Math.PI * v);
const sumOver = (xs, ys) => { let s = 0; for (let i = 1; i < xs.length; i++) s += 0.5 * (ys[i] + ys[i - 1]) * (xs[i] - xs[i - 1]); return s; };

// ---- one count: the law of the log-rate before it, after it, and two Gaussians in its place
function update(box, alt) {
  const U = DATA.update; let kind = "month", show = false, f; const pick = choose(box, [["month", "A month"], ["wet", "A wet day"], ["dry", "A dry day"]], kind, (k) => { if ((k === "month") !== (kind === "month")) { s.input.value = k === "month" ? U.spread : U.day_spread; s.put(); } kind = k; if (show) go(); }), tools = make("div", box, "tools");
  const y = slider(tools, "days with rain", 0, 20, 1, U.count, (v) => num(v, 0)), s = slider(tools, "spread before, s", 0.1, 5, 0.1, U.spread, (v) => num(v, 1)); let L;
  // the log-chance of what came for a log-rate x, and its first two slopes
  const says = (x) => { const r = Math.exp(x); if (kind === "month") return [y.value * x - r, y.value - r, -r]; if (kind === "dry") return [-r, -r, -r]; const o = Math.expm1(r), a = r > 500 ? 0 : r / o; return [r > 1e-9 ? Math.log(-Math.expm1(-r)) : x, a, a * (1 - (r * (o + 1)) / o)]; };
  const work = () => {
    const m = kind === "month" ? U.mean : U.day, v = s.value ** 2, c = kind === "month" ? Array.from({ length: y.value }, (_, i) => Math.log(i + 1)).reduce((a, b) => a + b, 0) : 0; let x = kind === "month" ? Math.log(y.value + 0.5) : m; for (let i = 0; i < 200; i++) { const [, g, h] = says(x); x += clamp((g - (x - m) / v) / (1 / v - h), -0.5, 0.5); }
    const w = 1 / (1 / v - says(x)[2]), lo = m - 5 * s.value - 2, hi = m + 5 * s.value + 2, xs = range(0, 4000, 1).map((i) => lo + ((hi - lo) * i) / 4000), post = xs.map((t) => bell(t, m, v) * Math.exp(says(t)[0] - c)), Z = sumOver(xs, post), law = post.map((p) => p / Z), mean = sumOver(xs, xs.map((t, i) => t * law[i])), vr = sumOver(xs, xs.map((t, i) => (t - mean) ** 2 * law[i]));
    L = { m, v, x, w, xs, law, mean, vr, Z, lap: Math.exp(says(x)[0] - c) * bell(x, m, v) * Math.sqrt(2 * Math.PI * w) };
  };
  const p = plot(box, alt, (W) => {
    const H = 260, big = 3.2 * Math.max(s.value, 0.35), a = Math.min(L.m, L.mean) - big, b = Math.max(L.m, L.mean) + big, xs = range(0, 300, 1).map((i) => a + ((b - a) * i) / 300), at = (t) => { const i = ((t - L.xs[0]) / (L.xs.at(-1) - L.xs[0])) * 4000; return i < 0 || i > 4000 ? 0 : L.law[Math.round(i)]; }, top = 1.08 * Math.max(...xs.map(at), bell(0, 0, L.w), bell(0, 0, L.vr), 0.01), tick = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 1e5, 1e6].filter((v) => Math.log(v) > a && Math.log(v) < b); let ts = tick; if (ts.length < 3) ts = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50].filter((v) => Math.log(v) > a && Math.log(v) < b); while (ts.length > 6) ts = ts.filter((_, i) => i % 2 === 0);
    f = frame(W, H, [a, b], [0, top], { yticks: [], top: 12, left: 8, xticks: ts.map((v) => [Math.log(v), v >= 1e4 ? `10${v === 1e4 ? "⁴" : v === 1e5 ? "⁵" : "⁶"}` : v]), x: kind === "month" ? "rate, days with rain a month" : "rate, events a day", y: " " }); const X = xs.map(f.X);
    return [H, f.s + fill(area(X, X.map(() => f.Y(0)), xs.map((t) => f.Y(bell(t, L.m, L.v)))), "muted", 0.25) + fill(area(X, X.map(() => f.Y(0)), xs.map((t) => f.Y(at(t)))), "f1", 0.22) + line(path(X, xs.map((t) => f.Y(at(t)))), "f1", 2.4) + line(path(X, xs.map((t) => f.Y(bell(t, L.mean, L.vr)))), "f4", 2) + line(path(X, xs.map((t) => f.Y(bell(t, L.x, L.w)))), "f3", 2, 'stroke-dasharray="5 4"')];
  });
  key(box, [["muted", "before"], ["f1", "after, exact"], ["f4", "same mean and variance"], ["f3", "at the peak"]]); const out = quiet(box);
  const go = () => { y.input.disabled = kind !== "month"; y.input.parentElement.style.opacity = kind === "month" ? 1 : 0.35; work(); p.redraw(); const off = Math.log(L.lap / L.Z); say(out, "The Gaussian at the peak has the chance of what came wrong by a factor of ", [num(Math.exp(off), 2)], `. Its middle is ${num(Math.abs(L.x - L.mean) / Math.sqrt(L.vr), 2)} standard deviations off.`); };
  for (const q of [y, s]) q.input.oninput = () => { q.put(); go(); }; show = true; pick();
}

// ---- the filter, month after month
function walk(box, alt) {
  const D = DATA.walk, N = D.m.length, z = DATA.z; let back = false, show = false, f; const pick = choose(box, [["on", "As it goes"], ["back", "Looking back"]], "on", (k) => { back = k === "back"; if (show) go(); }), tools = make("div", box, "tools"), i = slider(tools, "month", 1, N, 1, N - 8, (v) => monthOf(D.first, v - 1)), next = () => { i.input.value = Math.min(N, i.value + 1); i.put(); go(); };
  const at = (k, m, v) => [Math.exp(D.base[k] + D[m][k]), Math.exp(D.base[k] + D[m][k] - z * Math.sqrt(D[v][k])), Math.exp(D.base[k] + D[m][k] + z * Math.sqrt(D[v][k]))];
  const p = plot(box, alt, (W) => {
    const H = 290, n = i.value, top = 14; f = frame(W, H, [-0.7, N - 0.3], [0, top], { yticks: [0, 5, 10], digits: 0, top: 26, left: 26, xticks: range(0, N - 1, 1).filter((k) => new Date(dateMonth(D.first, k)).getUTCMonth() === 0).map((k) => [k, new Date(dateMonth(D.first, k)).getUTCFullYear()]), x: " ", y: "days with rain" }); const cap = (v) => f.Y(Math.min(v, top)), ks = range(0, (back ? N : n) - 1, 1), rows3 = ks.map((k) => (back ? [D.middle[k], D.low[k], D.high[k]] : at(k, "m", "v"))), xs = ks.map(f.X);
    let s = f.s + fill(area(xs, rows3.map((r) => cap(r[1])), rows3.map((r) => cap(r[2]))), "f1", 0.2) + line(path(xs, rows3.map((r) => cap(r[0]))), "f1", 2.2) + line(path(range(0, N - 1, 1).map(f.X), D.season.map(cap)), "f3", 1.8, 'stroke-dasharray="5 4"'); if (!back) { const r = at(n - 1, "M", "V"), x = f.X(n - 1); s += line(`M${x.toFixed(1)} ${cap(r[1]).toFixed(1)}V${cap(r[2]).toFixed(1)}`, "f4", 5) + dot(x, cap(r[0]), "f4", 5); }
    range(0, (back ? N : n) - 1, 1).forEach((k) => { s += dot(f.X(k), cap(D.count[k]), "ink", k === n - 1 ? 5 : 3); }); return [H, s];
  });
  key(box, [["ink", "days that came", "dot"], ["f1", "the rate, 90 % range"], ["f4", "after this month"], ["f3", "the season"]]); const out = quiet(box);
  const go = () => { p.redraw(); const k = i.value - 1, a = at(k, "m", "v"), b = at(k, "M", "V"); if (back) say(out, `${monthOf(D.first, k)} had ${D.count[k]} days with rain. With all months, before and after it, its rate is `, [num(D.middle[k], 1)], ` (${num(D.low[k], 1)} to ${num(D.high[k], 1)}).`); else say(out, `Before ${monthOf(D.first, k)} the filter expects a rate of `, [num(a[0], 1)], ` (${num(a[1], 1)} to ${num(a[2], 1)}). ${D.count[k]} days come, and it moves to `, [num(b[0], 1)], ` (${num(b[1], 1)} to ${num(b[2], 1)}).`); };
  i.input.oninput = () => { i.put(); go(); }; button(tools, "Next month", next); show = true; pick();
}
const dateMonth = (first, k) => Date.UTC(+first.slice(0, 4), +first.slice(5, 7) - 1 + k, 1);
const monthOf = (first, k) => { const d = new Date(dateMonth(first, k)); return `${MONTH[d.getUTCMonth()]} ${d.getUTCFullYear()}`; };

// ---- the two curves over the whole record
function curves(box, alt) {
  const C = DATA.curves, N = C.slow[0].length, y0 = C.year; let which = "slow", show = false, spot = null, f; const pick = choose(box, [["slow", "Slow curve"], ["fast", "Fast curve"]], which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 280, [mid, low, high] = C[which], top = 2.5, lg = Math.log2; f = frame(W, H, [y0, y0 + N / 12], [-1.4, 1.4], { yticks: [], top: 26, left: 34, xticks: [1950, 1970, 1990, 2010].map((v) => [v, v]), x: " ", y: "times the season" }); const cap = (v) => f.Y(clamp(lg(v), -1.4, 1.4)), xs = range(0, N - 1, 1).map((k) => f.X(y0 + (k + 0.5) / 12));
    let s = rows(f, W, [[-1, "½"], [0, "1"], [1, "2"]]) + f.s; C.years.forEach((v, k) => { s += dot(f.X(y0 + k + 0.5), cap(v), "ink", k === spot ? 5 : 2.6); }); s += fill(area(xs, low.map(cap), high.map(cap)), "f1", 0.24) + line(path(xs, mid.map(cap)), "f1", which === "slow" ? 2.4 : 1.1); return [H, s];
  });
  key(box, [["ink", "a year's days with rain", "dot"], ["f1", "the curve, 90 % range"]]); const out = quiet(box);
  const go = () => { p.redraw(); if (spot === null) { const m = C.slow[0], a = m.indexOf(Math.max(...m)), b = m.indexOf(Math.min(...m)); say(out, which === "slow" ? `The slow curve is highest in ${y0 + Math.floor(a / 12)}, at ${num(m[a], 2)} times the season, and lowest in ${y0 + Math.floor(b / 12)}, at ${num(m[b], 2)}. Touch a year.` : "The fast curve is new nearly every month. Touch a year."); } else { const k = 12 * spot + 6; say(out, `${y0 + spot} had `, [`${num(C.totals[spot], 0)} days with rain`], `, ${num(C.years[spot], 2)} times what the season expects. The slow curve says ${num(C.slow[0][k], 2)} (${num(C.slow[1][k], 2)} to ${num(C.slow[2][k], 2)}).`); } };
  hover(p.svg, (x) => { spot = clamp(Math.floor(f.back(x) - y0), 0, C.years.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

const FIGURES = { curves, update, walk };
