// ---- the flat map: 6,600 by 4,200 km around 32° N, 145° W, areas are true, north at the top
const SX = 3300, SY = 2100, NX = 66, NY = 42, L10 = Math.log10, HOUR0 = 17 * 24;
const wetness = (v) => { const t = clamp((v - 4) / 46, 0, 1); return t < 0.6 ? mix(rgb("paper"), rgb("f4"), 0.06 + 1.5 * t) : mix(rgb("f4"), rgb("ink"), 1.5 * (t - 0.6)); };   // kg m⁻²
const wetScale = (box) => scale(box, "4 kg/m²", "50 kg/m²", (t) => wetness(4 + 46 * t));
const when = (h) => { const t = HOUR0 + h; return `${Math.floor(t / 24)} December, ${String(Math.round(t % 24)).padStart(2, "0")}:00`; };
const halves = (box, words) => { const two = make("div", box, "row"); return words.map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); };
// `colour(i)` gives the colour of a cell, or null. P turns km into pixels
function sheet(parent, alt, colour, over) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%"; let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), H = (W * SY) / SX, s = W / (2 * SX), P = (x, y) => [(x + SX) * s, (SY - y) * s]; c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); g.fillStyle = ink("panel"); g.fillRect(0, 0, W, H);
    for (let i = 0; i < NX * NY; i++) { const q = colour(i); if (!q) continue; g.fillStyle = Array.isArray(q) ? `rgb(${q})` : q; const [x, y] = P(-SX + 100 * (i % NX), -SY + 100 * Math.floor(i / NX) + 100); g.fillRect(x, y, 100 * s + 0.6, 100 * s + 0.6); }
    const trace = (r) => { g.beginPath(); for (let i = 0; i < r.length; i += 2) g.lineTo(...P(r[i], r[i + 1])); g.stroke(); };
    g.strokeStyle = ink("muted"); g.lineWidth = 0.8; g.globalAlpha = 0.45; DATA.net.forEach((n) => trace(n.line)); g.globalAlpha = 1; g.fillStyle = ink("ink"); g.font = "11px ui-sans-serif, system-ui, sans-serif"; for (const n of DATA.net) { const [x, y] = P(...n.at); g.fillText(n.words, x + 3, y - 3); }
    g.strokeStyle = ink("ink"); g.lineWidth = 1.3; DATA.land.forEach(trace); if (over) over(g, P, s); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw, c };
}
const logs = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const words = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };

// ---- what we have (real readings)
function data(box, alt) {
  const D = DATA.seen, all = D.maps.map((m) => unpack(m, Uint8Array)), tools = make("div", box, "tools"), t = slider(tools, "Twelve hours from", 0, 9, 1, 3, (v) => when(12 * v));
  const m = sheet(make("div", box), alt, (i) => { const v = all[t.value][i]; return v === 255 ? null : v === 254 ? ink("f1") : wetness(v / 4); }); wetScale(box); key(box, [["f1", "it rained too hard for most readings", "band"]]).firstChild.style.setProperty("--o", "1"); const out = words(box);
  const draw = () => { m.redraw(); say(out, [count(D.count[t.value])], ` readings in these twelve hours, from ${D.passes[t.value]} passes of five satellites, averaged here in cells of 100 km. Another `, [count(D.rain[t.value])], " were thrown away because of the rain."); };
  t.input.oninput = () => { t.put(); draw(); }; draw();
}

// ---- how the errors of the inducing variables go together (computed on the patch)
function together(box, alt) {
  const C = DATA.together, R = unpack(C.corr, Int8Array), n = C.side, [l, r] = halves(box, ["Tap one of the boxes", "The error bar of the mean over a square"]); let at0 = 27, kind = "full"; const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), 0.05 + 0.95 * Math.abs(t));
  const p = plot(make("div", l), alt, (W) => { const s = Math.min(W, 300) / n, x0 = (W - n * s) / 2; let o = ""; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const k = i * n + j, v = k === at0 ? 1 : kind === "full" ? R[at0 * n * n + k] / 100 : 0, x = x0 + i * s, y = (n - 1 - j) * s; o += `<rect data-k="${k}" x="${x}" y="${y}" width="${s - 2}" height="${s - 2}" fill="${k === at0 ? "var(--ink)" : `rgb(${both(clamp(v / 0.15, -1, 1))})`}"/>` + (k === at0 || Math.abs(v) < 0.015 ? "" : `<text x="${x + s / 2 - 1}" y="${y + s / 2 + 3}" text-anchor="middle" style="fill:var(--ink);pointer-events:none">${num(v, 2)}</text>`); } return [n * s, o]; });
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const k = e.target.dataset?.k; if (k !== undefined) { at0 = +k; draw(); } }); onTheme(() => p.redraw());
  const curves = [["exact", "ink"], ["white", "f1"], ["each", "f2"], ["full", "f3"]], f1 = plot(make("div", r), alt, (W) => { const top = 0.5, f = frame(W, 290, [100, 1600], [0, top], { left: 34, digits: 1, yticks: [0, 0.1, 0.2, 0.3, 0.4], xticks: [[200, "200"], [800, "800"], [1500, "1,500"]], x: "side of the square, km", y: "kg/m²" }); let s = f.s; for (const [k, c] of curves) s += line(path(C.sides.map(f.X), C.means[k].map((v) => f.Y(Math.min(v, top)))), c, 2.6, k === "exact" ? 'stroke-dasharray="5 4"' : ""); return [290, s]; });
  key(r, [["ink", "the exact GP"], ["f3", "the full table"], ["f2", "one error bar per box"], ["f1", "one per whitened value"]]);
  const go = choose(l, [["full", "The best full table"], ["each", "One error bar per box"]], "full", (k) => { kind = k; draw(); }), out = words(box);
  const draw = () => { p.redraw(); f1.redraw(); const v = Array.from({ length: n * n }, (_, k) => R[at0 * n * n + k] / 100).filter((_, k) => k !== at0); if (kind === "full") say(out, "If the summary is wrong about the black box, it is a little wrong about its neighbours too. The correlations go from ", [num(Math.min(...v), 2)], " to ", [num(Math.max(...v), 2)], "."); else say(out, "Now every box is wrong on its own, by definition. On the right, this makes the mean over a large square look more certain than it is."); }; go();
}

// ---- the race (one family, three coordinates)
function race(box, alt) {
  const R = DATA.race, ways = [["values", "f1", "the values, Adam"], ["whitened", "f2", "the whitened values, Adam"], ["natural", "f3", "natural parameters, natural steps"]], parts = halves(box, ["Against the steps", "Against the time"]);
  const pic = (parent, X, x0, x1, ticks, say) => plot(make("div", parent), alt, (W) => { const f = frame(W, 270, [x0, x1], [0, 5.6], { left: 52, yticks: [], xticks: ticks, x: say, y: "nats below the best of this family" }); let s = f.s + logs(f, W, [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"], [4, "10,000"], [5, "100,000"]]); for (const [k, c] of ways) { const q = R.runs[k].curve.filter((v) => X(v, R.runs[k]) >= x0); s += line(path(q.map((v) => f.X(clamp(X(v, R.runs[k]), x0, x1))), q.map((v) => f.Y(clamp(L10(Math.max(v[1], 1)), 0, 5.6)))), c, 2.6); } return [270, s]; });
  pic(parts[0], (v) => L10(Math.max(v[0], 0.5)), -0.05, L10(R.turns) + 0.2, [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"]], "steps, 512 readings each"); pic(parts[1], (v, r) => L10(Math.max((v[0] * r.milliseconds) / 1e3, 1e-3)), -1.3, 2.2, [[-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]], "seconds");
  key(box, ways.map(([, c, w]) => [c, w]));
}

// ---- few for the error bars, many for the mean (computed on the patch, timed on four cores)
function split(box, alt) {
  const S = DATA.split, tools = make("div", box, "tools"), a = slider(tools, "Averages for the error bars", 0, 2, 1, 1, (v) => String(S.few[v])), parts = halves(box, ["How far the map is from the exact one", "One step on 512 readings"]), Ms = [48, 144, 320, 700, 1521], xt = [[L10(48), "48"], [L10(144), "144"], [L10(320), "320"], [L10(700), "700"], [L10(1521), "1,521"]], X = [L10(42), L10(1800)];
  const p = plot(make("div", parts[0]), alt, (W) => { const f = frame(W, 260, X, [0, 2.4], { left: 32, yticks: [0, 1, 2], xticks: xt, x: "averages behind the map", y: "kg/m²" }), q = S.rows.filter((r) => r.few === S.few[a.value]).map((r) => [f.X(L10(r.few + r.more)), f.Y(r.off), f.Y(r.bar)]), full = S.full.map((r) => [f.X(L10(r.M)), f.Y(r.off), f.Y(r.bar)]), put = (z, k, c, more) => line(path(z.map((v) => v[0]), z.map((v) => v[k])), c, 2.4, more) + z.map((v) => dot(v[0], v[k], c)).join(""); return [260, f.s + put(full, 2, "f3", 'stroke-dasharray="4 4"') + put(q, 2, "f1", 'stroke-dasharray="4 4"') + put(full, 1, "f3") + put(q, 1, "f1")]; });
  const top = L10(Math.max(...S.steps.map((s) => s.milliseconds))) + 0.3, low = L10(Math.min(...S.steps.map((s) => s.milliseconds))) - 0.3; plot(make("div", parts[1]), alt, (W) => { const f = frame(W, 260, [L10(130), X[1]], [low, top], { left: 48, yticks: [], xticks: xt.slice(1), x: "averages behind the map", y: "milliseconds" }); let s = f.s + logs(f, W, [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"]].filter(([v]) => v > low && v < top)); for (const [k, c] of [["full", "f3"], ["decoupled", "f1"]]) { const q = S.steps.filter((r) => r.name === k), x = q.map((r) => f.X(L10(r.M))), y = q.map((r) => f.Y(L10(r.milliseconds))); s += line(path(x, y), c, 2.4) + x.map((v, i) => dot(v, y[i], c)).join(""); } return [260, s]; });
  key(box, [["f3", "full: all of them for both"], ["f1", "decoupled: a few for the error bars"]]); make("div", box, "line", "On the left, solid is the typical distance to the exact map, and dashed is the summary's own error bar. On the right, 144 averages carry the error bars."); const out = words(box);
  const draw = () => { p.redraw(); const q = S.rows.filter((r) => r.few === S.few[a.value]), z = q[q.length - 1]; say(out, `${z.few} averages carry the error bars and ${count(z.more)} more help the mean: the map is off by `, [`${num(z.off, 2)} kg/m²`], ", its error bar says ", [num(z.bar, 2)], ", and the gap is ", [`${count(z.gap)} nats`], "."); };
  a.input.oninput = () => { a.put(); draw(); }; draw();
}

// ---- values against averages, along one line (computed here)
function lost(box, alt) {
  const L = 12, tools = make("div", box, "tools"), m = slider(tools, "Inducing variables", 3, 24, 1, 8, (v) => String(v)), w = slider(tools, "Width of an average, in spacings", 0.2, 2, 0.1, 1, (v) => num(v, 1)), XS = range(0, L, 0.04), k = (d) => (1 + Math.sqrt(3) * Math.abs(d)) * Math.exp(-Math.sqrt(3) * Math.abs(d)), GL = [[-0.7745966692, 5 / 18], [0, 8 / 18], [0.7745966692, 5 / 18]]; let curves;
  const seen = (centres, width) => { const nodes = (c) => (width ? GL.map(([t, v]) => [c + (t * width) / 2, v]) : [[c, 1]]), Z = centres.map(nodes), cov = (a, b) => a.reduce((s, [x, u]) => s + b.reduce((z, [y, v]) => z + u * v * k(x - y), 0), 0), R = cholesky(Z.map((a, i) => Z.map((b, j) => cov(a, b) + (i === j ? 1e-8 : 0)))); return XS.map((x) => { const u = []; let s = 1; for (let i = 0; i < Z.length; i++) { let v = cov([[x, 1]], Z[i]); for (let j = 0; j < i; j++) v -= R[i][j] * u[j]; u[i] = v / R[i][i]; s -= u[i] ** 2; } return Math.max(100 * s, 0); }); };
  const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
  const p = plot(make("div", box), alt, (W) => { const top = Math.max(12, Math.ceil(Math.max(...curves.flat()) / 10) * 10), f = frame(W, 280, [0, L], [0, top], { left: 34, yticks: range(0, top, top > 40 ? 20 : 10), xticks: range(0, L, 3).map((v) => [v || 0.1, String(v)]), x: "distance, in units of the reach ℓ", y: "variance that is lost, %" }), h = L / m.value; let s = f.s; for (let i = 0; i < m.value; i++) { const c = (i + 0.5) * h, r = (h * w.value) / 2; s += `<rect x="${f.X(c - r)}" width="${f.X(c + r) - f.X(c - r)}" y="${f.Y(0) - 7 - 5 * (i % 2)}" height="4" fill="var(--f3)" opacity="0.6"/>` + dot(f.X(c), f.Y(0), "f1", 3.5); } return [280, s + line(path(XS.map(f.X), curves[0].map(f.Y)), "f1", 2.2) + line(path(XS.map(f.X), curves[1].map(f.Y)), "f3", 2.8)]; });
  key(box, [["f1", "u is the value at a place (dots)"], ["f3", "u is an average (bars)"]]); const out = words(box);
  const draw = () => { const h = L / m.value, c = Array.from({ length: m.value }, (_, i) => (i + 0.5) * h); curves = [seen(c, 0), seen(c, h * w.value)]; p.redraw(); say(out, "Averaged over the line, the places lose ", [`${num(mean(curves[0]), 1)} %`], " of the variance and the averages ", [`${num(mean(curves[1]), 1)} %`], `. ${m.value} numbers in both cases.`); };
  for (const s of [m, w]) s.input.oninput = () => { s.put(); draw(); }; draw();
}

// ---- every family against the exact GP on the patch
function compare(box, alt) {
  const F = DATA.families, Ms = [48, 144, 320, 700, 1521], ways = [["full", "f3", "the full table"], ["each", "f2", "one error bar per box"], ["white", "f1", "one per whitened value"]]; let kind = "average"; const parts = halves(box, ["Nats below the exact score", "The error bar of the mean over 1,600 km"]), xt = [[L10(48), "48"], [L10(144), "144"], [L10(320), "320"], [L10(700), "700"], [L10(1521), "1,521"]], X = [L10(42), L10(1800)];
  const pic = (parent, what, lo, hi, ticks, words, exact) => plot(make("div", parent), alt, (W) => { const f = frame(W, 270, X, [lo, hi], { left: 50, yticks: [], xticks: xt, x: "inducing variables", y: words }); let s = f.s + logs(f, W, ticks); if (exact) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(L10(exact))}" y2="${f.Y(L10(exact))}" stroke="var(--ink)" stroke-width="2" stroke-dasharray="5 4"/>` + text(W - f.R - 4, f.Y(L10(exact)) + 15, "exact", "end", "ink"); for (const [k, c] of ways) { const q = F[kind][k], x = Ms.map((v) => f.X(L10(v))), y = q.map((r) => f.Y(clamp(L10(r[what]), lo, hi))); s += line(path(x, y), c, 2.6) + x.map((v, i) => dot(v, y[i], c)).join(""); } return [270, s]; });
  const a = pic(parts[0], "gap", 2.5, 4.7, [[3, "1,000"], [L10(3000), "3,000"], [4, "10,000"], [L10(30000), "30,000"]], "nats"), b = pic(parts[1], "whole", L10(0.013), L10(0.4), [[L10(0.02), "0.02"], [L10(0.05), "0.05"], [-1, "0.1"], [L10(0.2), "0.2"]], "kg/m²", F.exact);
  key(box, ways.map(([, c, w]) => [c, w])); const go = choose(box, [["average", "Averages over boxes"], ["place", "Values at places"]], "average", (k) => { kind = k; draw(); }), out = words(box);
  const draw = () => { a.redraw(); b.redraw(); const q = F[kind], z = (k) => [`${count(q[k][4].gap)}`]; say(out, "With 1,521 ", kind === "average" ? "averages" : "places", ", the full table is ", z("full"), " nats below the exact score, one error bar per box ", z("each"), ", and one per whitened value ", z("white"), "."); }; go();
}

// ---- all five days
function result(box, alt) {
  const R = DATA.result, M = R.mean.map((m) => unpack(m, Uint8Array)), S = R.sd.map((m) => unpack(m, Uint8Array)), tools = make("div", box, "tools"), t = slider(tools, "Time (UTC)", 0, M.length - 1, 1, 12, (v) => when(6 * v)), [l, r] = halves(box, ["The best guess", "The error bar"]), bar = (v) => mix(rgb("paper"), rgb("f2"), 0.05 + 0.95 * clamp(v, 0, 1));
  const p = sheet(l, alt, (i) => (M[t.value][i] === 255 ? null : wetness(M[t.value][i] / 4)), (g, P) => { g.strokeStyle = ink("f1"); g.lineWidth = 2; g.beginPath(); for (let i = 0; i < R.off.length; i += 2) g.lineTo(...P(R.off[i], R.off[i + 1])); g.closePath(); g.stroke(); }), q = sheet(r, alt, (i) => (S[t.value][i] === 255 ? null : bar(S[t.value][i] / 30 / 3)));
  wetScale(l); scale(r, "0", "3 kg/m²", bar); const box2 = make("div", box); make("b", box2, "", "The water above the sea inside the orange line"); let kind = "full"; const W0 = DATA.water, colour = { full: "f3", each: "f2", white: "f1" };
  const f1 = plot(make("div", box2), alt, (W) => { const f = frame(W, 210, [0, 120], [W0.low, W0.high], { left: 34, yticks: range(W0.low, W0.high, 10), xticks: [0, 1, 2, 3, 4].map((d) => [24 * d + 12, W < 460 ? String(17 + d) : `${17 + d} December`]), x: "2010, UTC", y: "billion tonnes" }); let s = f.s; for (let d = 1; d < 5; d++) s += `<line x1="${f.X(24 * d)}" x2="${f.X(24 * d)}" y1="18" y2="176" stroke="var(--rule)"/>`; const x = W0.hours.map(f.X), sd = W0[kind]; s += fill(area(x, W0.mean.map((v, i) => f.Y(v - 2 * sd[i])), W0.mean.map((v, i) => f.Y(v + 2 * sd[i]))), colour[kind], 0.35) + line(path(x, W0.mean.map(f.Y)), colour[kind], 2.2); return [210, s + `<line x1="${f.X(6 * t.value)}" x2="${f.X(6 * t.value)}" y1="18" y2="176" stroke="var(--ink)" stroke-dasharray="3 4"/>`]; });
  const go = choose(box, [["full", "The full table"], ["each", "One error bar per box"], ["white", "One per whitened value"]], "full", (k) => { kind = k; draw(); }), out = words(box);
  const draw = () => { p.redraw(); q.redraw(); f1.redraw(); const i = 3 * t.value; say(out, `${when(6 * t.value)}: `, [`${num(W0.mean[i], 1)} ± ${num(W0[kind][i], 2)}`], " billion tonnes of water vapour above ", [`${num(W0.area / 1e6, 2)} million km²`], " of sea."); }; t.input.oninput = () => { t.put(); draw(); }; go();
}

// ---- the mean of every hidden pass
function hidden(box, alt) {
  const H = DATA.hidden, col = ["f1", "f2", "f3", "f4", "ink"]; let who = -1; const p = plot(make("div", box), alt, (W) => { const top = 2, f = frame(W, 280, [0, 120], [-top, top], { left: 30, yticks: [-2, -1, 0, 1, 2], xticks: [0, 1, 2, 3, 4].map((d) => [24 * d + 12, W < 460 ? String(17 + d) : `${17 + d} December`]), x: "2010, UTC", y: "mean of the hidden pass minus the forecast, kg/m²" }); let s = f.s; for (const q of H.passes) { const on = who < 0 || q.s === who, x = f.X(q.h), y = f.Y(clamp(q.m, -top, top)); s += `<g opacity="${on ? 1 : 0.12}"><line x1="${x}" x2="${x}" y1="${f.Y(clamp(q.m - 2 * q.b, -top, top))}" y2="${f.Y(clamp(q.m + 2 * q.b, -top, top))}" stroke="var(--${col[q.s]})" stroke-width="1.6"/>${dot(x, y, col[q.s], 3.4)}</g>`; } return [280, s]; });
  key(box, H.names.map((n, i) => [col[i], n, "dot"])); const go = choose(box, [["-1", "All"], ...H.names.map((n, i) => [String(i), n])], "-1", (k) => { who = +k; draw(); }), out = words(box);
  const draw = () => { p.redraw(); const q = H.passes.filter((v) => who < 0 || v.s === who), inside = q.filter((v) => Math.abs(v.m) < 2 * v.b).length, m = q.reduce((a, v) => a + v.m, 0) / q.length; say(out, "Each dot is a whole pass that the summary had not seen. ", [`${inside} of ${q.length}`], " are inside two error bars. On average they are ", [`${num(m, 2)} kg/m²`], " away from the forecast."); }; go();
}
const FIGURES = { data, together, race, split, lost, compare, result, hidden };
