// ---- tutorial 24.2: the rain of 29 October 2024
const mm = (v, d = 0) => `${num(v, d)} mm`, title = (s) => s.toLowerCase().replace(/(^|[\s(/'-])(\p{L})/gu, (_, a, b) => a + b.toUpperCase());

// ---- the gauges
function gauges(box, alt) {
  let k = "event", i = 0, spots = []; const G = DATA.gauges, show = choose(box, [["event", "October 2024"], ["top", "Highest on record"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const w = Math.min(W, 460), km = w / 210, H = w * 0.98, X = (x) => (x + 105) * km, Y = (y) => H / 2 - y * km; spots = G.map((g) => [X(g.x), Y(g.y)]); const order = G.map((_, n) => n).sort((a, b) => (G[b][k] ?? 0) - (G[a][k] ?? 0)); let s = `<circle cx="${X(0)}" cy="${Y(0)}" r="${100 * km}" fill="var(--panel)" opacity="0.5" stroke="var(--rule)"/>` + text(X(0), Y(-96), "100 km round the city", "middle"); for (const n of order) { const v = G[n][k]; s += v == null ? `<circle cx="${spots[n][0].toFixed(1)}" cy="${spots[n][1].toFixed(1)}" r="3.5" fill="none" stroke="var(--muted)" stroke-width="1.4"/>` : `<circle cx="${spots[n][0].toFixed(1)}" cy="${spots[n][1].toFixed(1)}" r="${(1.15 * Math.sqrt(v) + 1).toFixed(1)}" fill="var(--${n === i ? "f1" : "f4"})" opacity="${n === i ? 0.85 : 0.5}" stroke="var(--paper)"/>`; } return [H, s]; });
  key(box, [["f4", "the area of a circle is the rain of the wettest day", "dot"], ["muted", "no reading that month", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const g = G[i]; say(out, [title(g.name)], g.event == null ? ": no reading in October 2024. " : `: ${mm(g.event, 1)} on the wettest day of October 2024. `, `Highest in its ${num(g.months / 12, 0)} years: ${mm(g.top, 1)}.`); };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e); i = spots.reduce((b, q, n) => (Math.hypot(q[0] - x, q[1] - y) < Math.hypot(spots[b][0] - x, spots[b][1] - y) ? n : b), 0); go(); }); i = G.reduce((b, g, n) => ((g.event ?? 0) > (G[b].event ?? 0) ? n : b), 0); show();
}

// ---- the record of one gauge
function record(box, alt) {
  const R = DATA.own; let i = R.reduce((b, r, n) => (r[1] > R[b][1] ? n : b), 0), f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [2007.8, 2026.2], [0, 750], { yticks: [0, 200, 400, 600], xticks: [2010, 2015, 2020, 2025].map((v) => [v, v]), x: "year", y: "wettest day of the month, mm" }); return [H, f.s + R.map(([x, v], n) => `<path d="M${f.X(x).toFixed(1)} ${f.Y(0)}V${f.Y(v).toFixed(1)}" stroke="var(--${n === i ? "f1" : "muted"})" stroke-width="${n === i ? 2 : 1}" opacity="${n === i ? 1 : 0.6}"/>` + dot(f.X(x), f.Y(v), n === i ? "f1" : "ink", n === i ? 5 : 2)).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const [x, v] = R[i], m = Math.floor((x % 1) * 12); say(out, `${MONTHS[m]} ${Math.floor(x)}: `, [mm(v, 1)], ` on the wettest day. The highest of the other ${R.length - 1} months is ${mm(R.map((r) => r[1]).sort((a, b) => b - a)[1], 1)}.`); };
  hover(p.svg, (x) => { i = nearest(R.map((r) => r[0]), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

// ---- the return period of each height, for three fits
function curves(box, alt) {
  const Z = DATA.heights.filter((z) => z <= 800), C = { before: ["f4", "record until 2023"], left_out: ["f3", "until 2025, event left out"], inside: ["f1", "until 2025, event in"] }; let i = nearest(Z, 200), k = "inside", f; const logs = (q) => q.map(lg), show = choose(box, Object.entries(C).map(([n, [, w]]) => [n, w[0].toUpperCase() + w.slice(1)]), k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [50, 800], [0, 8], { yticks: [], left: 62, xticks: [100, 300, 500, 700].map((v) => [v, v]), x: "wettest day, mm", y: "once in … years" }); let s = f.s + powers(0, 8, 2).map(([v, t]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, t.replace(" million", " mill."), "end")).join(""); const E = (q) => q.slice(0, Z.length).map((r) => logs(r).map((v) => clamp(v, 0, 8))); s += band(f, Z, E(DATA.curves[k]), C[k][0]) + Object.entries(C).map(([n, [colour]]) => middle(f, Z, E(DATA.curves[n]), colour, n === k ? 2.6 : 1.4)).join("") + upright(f, H, f.X(DATA.event.height)) + text(f.X(DATA.event.height) - 5, f.T + 12, "Turís", "end", "ink") + dot(f.X(Z[i]), f.Y(clamp(lg(DATA.curves[k][i][0]), 0, 8)), C[k][0], 5.5); return [H, s]; });
  key(box, Object.values(C)); const out = quiet(box), go = () => { p.redraw(); const q = DATA.curves[k][i]; say(out, `${mm(Z[i])} in a day at the gauge of Turís: once in `, [`${long(q[0])} years`], ` (${span(q)}).`); };
  hover(p.svg, (x) => { i = nearest(Z, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Z.length - 1); go(); }); show();
}

// ---- two questions, and the answers of fifteen fits
function answers(box, alt) {
  let k = "period"; const A = DATA.answers, o = {}, show = choose(box, [["period", "Return period of the 710.8 mm"], ["level", "100-year height"]], k, (v) => { k = v; Object.assign(o, k === "period" ? { scale: Math.log10, low: 100, high: 1e8, ticks: [2, 4, 6, 8].map((e) => [10 ** e, POWER[e]]), words: "years" } : { scale: Math.log10, low: 100, high: 800, ticks: [100, 200, 400, 800].map((v) => [v, v]), words: "mm" }); p?.redraw(); go(); }); let p = null, out;
  const go = () => { if (!out) return; const m = A.map((a) => a[k][0]), lo = Math.min(...m), hi = Math.max(...m); say(out, "The middle answers run from ", [k === "period" ? `${long(lo)} to ${long(hi)} years` : `${mm(lo)} to ${mm(hi)}`], `: a factor of ${short(hi / lo) < 3 ? num(hi / lo, 1) : short(hi / lo)}.`); };
  show(); p = rows(box, alt, () => A.map((a) => [a.name, a[k].map((v) => v ?? 1e9), /^Event|event in/.test(a.name) ? "f1" : "f4"]), o); out = quiet(box); go();
}

// ---- made records with a storm that makes the news
function chosen(box, alt) {
  const M = DATA.made, W3 = { inside: "The storm is in, nothing else said", left_out: "The storm is left out", reason: "In, and the law is told why" }; let k = "times"; const show = choose(box, [["times", "Chance of such a storm"], ["held", "Truth in the 90 % range"]], k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const high = k === "times" ? 3.6 : 1, right = k === "times" ? 1 : 0.9, X = (v) => 6 + (v / high) * (W - 60), h = 46; let s = Object.entries(W3).map(([n, w], i) => text(6, i * h + 13, w, "start", "ink") + `<rect x="6" y="${i * h + 19}" width="${(X(M[n][k]) - 6).toFixed(1)}" height="15" fill="var(--${i ? "f4" : "f1"})" opacity="0.85"/><line x1="${X(right)}" x2="${X(right)}" y1="${i * h + 16}" y2="${i * h + 38}" stroke="var(--ink)" stroke-width="1.6"/>` + text(X(M[n][k]) + 6, i * h + 31, k === "times" ? `× ${num(M[n][k], 1)}` : pc(M[n][k]), "start", "ink")).join(""); return [3 * h + 22, s + text(X(right), 3 * h + 12, "the truth is here".replace("the truth", k === "times" ? "the truth" : "90 %"), "middle")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, k === "times" ? "The fitted chance of the storm over the true one, in the middle of 400 made records. " : "How often the true chance lies in the range that should hold it nine times in ten. ", ...(k === "times" ? ["With the storm in the data it's ", [`${num(M.inside.times, 1)} times too high`], "."] : [["Only " + pc(M.inside.held)], " when the storm is in and nobody says why."])); }; show();
}

// ---- somewhere in the network
function network(box, alt) {
  const N = DATA.network; let i = N.years.indexOf(2024), f; const p = plot(box, alt, (W) => { const H = 240; f = frame(W, H, [N.years[0] - 0.6, N.years.at(-1) + 0.6], [0, 4], { yticks: [], left: 48, xticks: [2010, 2015, 2020, 2025].map((v) => [v, v]), x: "year", y: "rarest rain at any of the gauges, once in … years" }); const w = f.X(1) - f.X(0); return [H, f.s + powers(0, 4).map(([v, t]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, t, "end")).join("") + N.least.map((v, n) => bar(f, f.X(N.years[n]) - w * 0.4, w * 0.8, -lg(v), n === i ? "f1" : "f4", n === i ? 1 : 0.6)).join("") + across(f, W, 2)]; });
  key(box, [["ink", "100 years"]]); const out = quiet(box), go = () => { p.redraw(); const h = N.passed.find((q) => q.period === 100); say(out, `${N.years[i]}: some gauge had a day that comes to it once in `, [`${long(1 / N.least[i])} years`], `. In ${h.years} of ${h.of} years a gauge passed its own 100-year height. Turís's 710.8 mm isn't counted.`); };
  hover(p.svg, (x) => { i = nearest(N.years, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, N.years.length - 1); go(); }); go();
}

const FIGURES = { gauges, record, curves, answers, chosen, network };
