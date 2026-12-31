// ---- tutorial 21.4: fires ink, the largest f1, the model f4
const FIRES = places(DATA.fires), HA = unpack(DATA.area, Uint16Array), WHEN = unpack(DATA.when, Uint16Array), ALL = DATA.record.area, RATE = Array.from(unpack(DATA.rate, Uint16Array), (v) => v / 100), HECTARES = Array.from(unpack(DATA.hectares, Uint16Array), (v) => v / 10);
const SHARE = []; HA.reduce((s, v) => (SHARE.push((s + v) / ALL), s + v), 0); const inHa = (v) => `${count(v)} ha`;

// ---- every large fire, from the largest down
function record(box, alt) {
  const tools = make("div", box, "tools"), top = slider(tools, "The largest", 0, lg(HA.length), 0.02, lg(DATA.record.half), (v) => `${count(10 ** v)} fires`), size = (v, k) => Math.max(1.1, Math.sqrt((v * 0.01) / Math.PI) * k);
  const map = country(box, alt, () => [{ over: (g) => { const n = Math.round(10 ** top.value); return specks(FIRES.slice(n).map((p) => [g.X(p[0]), g.Y(p[1])]), "muted", 1.2, 0.5) + FIRES.slice(0, n).map((p, i) => `<circle cx="${g.X(p[0]).toFixed(1)}" cy="${g.Y(p[1]).toFixed(1)}" r="${size(HA[i], g.k).toFixed(1)}" fill="var(--f1)" fill-opacity="0.75"/>`).join(""); } }], 500);
  key(box, [["f1", "the largest, drawn as large as they burned", "dot"], ["muted", `the others above ${DATA.line} ha`, "dot"]]); const out = quiet(box), go = () => { top.put(); map.redraw(); const n = Math.round(10 ** top.value); say(out, `They're ${pct(n / DATA.record.fires, n < DATA.record.fires / 100 ? 2 : 1)} of all ${count(DATA.record.fires)} fires, and carry `, [pct(SHARE[n - 1])], ` of the burned area. The smallest of them has ${inHa(HA[n - 1])}.`); }; top.input.oninput = go; go();
}

// ---- how many fires are larger than so many hectares
function laws(box, alt) {
  const NAMES = { exponential: "Exponential", lognormal: "Lognormal", pareto: "Pareto", tapered: "Tapered" }; let which = "lognormal", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); }), TICKS = [[1, "10"], [2, "100"], [3, "1,000"], [4, "10,000"]];
  const p = plot(box, alt, (W) => { const H = 320, N = DATA.record.fires, f = frame(W, H, [1, 4.7], [-0.4, 4], { yticks: [], left: 48, xticks: TICKS, x: "burned area, ha", y: "fires that are larger" }), L = DATA.curves[which]; const pts = L.m.map((m, i) => [lg(m), lg(L.tail[i] * N)]).filter(([x, y]) => x <= 4.7 && y >= -0.4); return [H, f.s + rows(f, W, [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"], [4, "10,000"]]) + specks(Array.from(HA, (v, i) => [f.X(lg(v)), f.Y(lg(i + 1))]), "ink", 4) + line(path(pts.map((q) => f.X(q[0])), pts.map((q) => f.Y(q[1]))), "f4", 2.6)]; });
  key(box, [["ink", "the fires", "dot"], ["f4", "the law, fitted to 2001 to 2010"]]); const out = quiet(box), go = () => { p.redraw(); const e = DATA.scores[which].expected.one, g = DATA.passing.found; say(out, `In the five hidden summers it expects ${num(e["1000"], 0)} fires above 1,000 ha and `, [num(e["10000"], 1)], ` above 10,000 ha. ${g["1000"]} and ${g["10000"]} came.`); }; show = true; pick();
}

// ---- the share of large fires along a feature
function ways(box, alt) {
  let which = "people", show = false; const pick = choose(box, Object.entries(SAY), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 280, D = DATA.ways[which], n = D.at.length, f = frame(W, H, [-0.6, n - 0.4], [0, 0.34], { yticks: [], left: 40, xticks: [0, 3, 6, 9].map((i) => [i, count(D.at[i] * (which === "crops" ? 100 : 1))]), x: UNIT[which] + ", each bar has the same number of fires", y: `fires that pass ${DATA.line} ha` }), w = ((W - 46) / n) * 0.72; return [H, f.s + rows(f, W, [0, 0.1, 0.2, 0.3].map((v) => [v, pct(v)])) + D.large.map((v, i) => `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--muted)" opacity="0.45"/>`).join("") + line(path(D.fitted.map((_, i) => f.X(i)), D.fitted.map(f.Y)), "f4", 2.6) + D.fitted.map((v, i) => dot(f.X(i), f.Y(v), "f4", 4)).join("")]; });
  key(box, [["muted", "the fires", "band"], ["f4", "the fit"]]); const out = quiet(box), go = () => { p.redraw(); const D = DATA.ways[which], n = D.at.length - 1; say(out, "From the lowest tenth of the fires to the highest: ", [`${pct(D.large[0])} to ${pct(D.large[n])}`], ` pass ${DATA.line} ha. The mean fire burns ${num(D.mean[0], 0)} ha at one end and ${num(D.mean[n], 0)} ha at the other.`); }; show = true; pick();
}

// ---- two maps
function two(box, alt) {
  let c = cellAt(159.9, 464.6); const map = country(box, alt, () => [{ title: "fires", ends: ["0.2", "60"], shade: (i) => logs(RATE[i], 0.2, 60), over: (g) => ringAt(g, COUNTRY.x[c], COUNTRY.y[c], 6) }, { title: "hectares", ends: ["20", "600"], tint: hot, shade: (i) => logs(HECTARES[i], 20, 600), over: (g) => ringAt(g, COUNTRY.x[c], COUNTRY.y[c], 6) }], 400);
  const out = quiet(box), go = () => { map.redraw(); say(out, `At the ring (${townOf(COUNTRY.x[c], COUNTRY.y[c])}), in 100 km² and summer: ${num(RATE[c], 1)} fires of `, [`${num(HECTARES[c] / RATE[c], 0)} ha`], ` on average make ${num(HECTARES[c], 0)} ha.`); }; map.onPlace((x, y) => { c = cellAt(x, y); go(); }); go();
}

// ---- watch a tenth of the land
function watch(box, alt) {
  const ROWS = [["fires", "model: fires"], ["area", "model: hectares"], ["past fires", "past fires"], ["past fires, sizes", "past fires × size"], ["past area", "past hectares"], ["past area, wide", "past hectares, wide"]];
  const p = plot(box, alt, (W) => { const H = 50 + ROWS.length * 40, f = frame(W, H, [0, 0.6], [ROWS.length - 0.5, -0.5], { yticks: [], left: 128, xticks: [0, 0.2, 0.4, 0.6].map((v) => [v, pct(v)]), x: "share that falls on the watched land", y: "the tenth of the land with the highest" }); return [H, f.s + `<line x1="${f.X(0.1)}" x2="${f.X(0.1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" ${dashed}/>` + ROWS.map(([k, w], i) => text(122, f.Y(i) + 4, w, "end", "ink") + [["fires", "f4", -15], ["area", "f1", 1]].map(([q, c, d]) => { const v = DATA.guard[k][q]; return `<rect x="${f.X(0)}" y="${f.Y(i) + d}" width="${(f.X(v) - f.X(0)).toFixed(1)}" height="14" fill="var(--${c})" opacity="0.8"/>` + text(f.X(v) + 4, f.Y(i) + d + 11, pct(v), "start"); }).join("")).join("")]; }); p.redraw();
  key(box, [["f4", "share of the fires", "band"], ["f1", "share of the burned area", "band"], ["ink", "by chance"]]); const g = DATA.guard; say(quiet(box), "In the five hidden summers no map catches more than ", [pct(Math.max(...Object.values(g).map((v) => v.area)))], ` of the hectares on a tenth of the land. The map of past fires catches ${pct(g["past fires"].fires)} of the fires.`);
}

// ---- each summer from the others
function sums(box, alt) {
  const NAMES = [["one", "One law"], ["places", "Law by place"], ["summers", "Law by summer"]], Y = Object.keys(DATA.sums); let which = "one", show = false; const pick = choose(box, NAMES, which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 320, f = frame(W, H, [-0.6, Y.length - 0.4], [3.3, 6.1], { yticks: [], left: 58, xticks: [0, 4, 9, 14].map((i) => [i, Y[i]]), x: "summer", y: "burned area, ha" }); let s = f.s + rows(f, W, [[4, "10,000"], [5, "100,000"], [6, "1 million"]]); Y.forEach((y, i) => { const [a, , b] = DATA.sums[y][which], v = DATA.bySummer[y].area, ok = a <= v && v <= b; s += line(`M${f.X(i).toFixed(1)} ${f.Y(clamp(lg(a), 3.3, 6.1)).toFixed(1)}V${f.Y(clamp(lg(b), 3.3, 6.1)).toFixed(1)}`, "f4", 8, 'opacity="0.45"') + dot(f.X(i), f.Y(lg(v)), ok ? "ink" : "f1", 4.4); }); return [H, s]; });
  key(box, [["f4", "90 % range, from the 14 other summers", "band"], ["ink", "inside", "dot"], ["f1", "outside", "dot"]]); const out = quiet(box), go = () => { p.redraw(); say(out, [`${DATA.inside[which]} of ${Y.length} summers`], ` are inside. For a right model it'd be about ${num(0.9 * Y.length, 0)}. We're told how many fires came, so only the sizes are on trial.`); }; show = true; pick();
}

// ---- neighbours
function alike(box, alt) {
  const E = DATA.alike.edges, names = E.slice(1).map((b, i) => (i ? `${E[i]}–${b}` : `< ${b}`)), p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [-0.5, names.length - 0.5], [-0.03, 0.21], { yticks: [], left: 40, xticks: names.map((n, i) => [i, n]), x: "distance between two fires, km", y: "correlation of the logarithms of their areas" }); return [H, f.s + rows(f, W, [0, 0.1, 0.2].map((v) => [v, num(v, 1)])) + [["soon", "f1"], ["later", "f4"]].map(([k, c]) => line(path(names.map((_, i) => f.X(i)), DATA.alike[k].seen.map(f.Y)), c, 2.4) + DATA.alike[k].seen.map((v, i) => dot(f.X(i), f.Y(v), c, 4.5)).join("")).join("")]; }); p.redraw();
  key(box, [["f1", `within ${DATA.days} days`, "dot"], ["f4", "later in the same summer", "dot"]]); const D = DATA.alike; say(quiet(box), "Less than 2 km and 2 days apart the correlation is ", [num(D.soon.seen[0], 2)], `. Shuffled sizes give ${num(D.soon.chance[0][0], 2)} to ${num(D.soon.chance[1][0], 2)}.`);
}

const FIGURES = { record, laws, ways, two, watch, sums, alike };
