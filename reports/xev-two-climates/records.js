// ---- tutorial 9.3: how often a record should fall
const [FIRST, LAST] = DATA.years, SPAN = LAST - FIRST + 1, share = (p) => `${num(100 * p, p < 0.0995 ? 1 : 0)} %`;

// ---- the records of the yearly maxima, among all days
function years(box, alt) {
  let year = DATA.fell.at(-1), p; const over = (f, W) => { if (!p) return ""; const t = [...DATA.fell, LAST + 1.5].map((y) => (y > LAST ? W - f.R : p.at(y)[0])), h = DATA.fell.map((y) => p.at(y)[1]); return line(DATA.fell.map((_, i) => `M${t[i]} ${h[i]}H${t[i + 1]}` + (i ? `M${t[i]} ${h[i - 1]}V${h[i]}` : "")).join(""), "f1", 2) + `<circle cx="${p.at(year)[0]}" cy="${p.at(year)[1]}" r="8" fill="none" stroke="var(--ink)" stroke-width="2"/>`; };
  p = yearly(box, alt, unpack(DATA.highs, Int16Array), FIRST, LAST, { range: [0, 50], yticks: [0, 10, 20, 30, 40, 50], colour: (y) => (DATA.fell.includes(y) ? "f1" : "ink"), over }); const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"], ["f1", "a record, and the line to beat"]]);
  const go = () => { p.mark(); const k = year - FIRST + 1, is = DATA.fell.includes(year); say(out, `${year}: `, [degrees(p.top(year))], is ? ", a record. " : ", no record. ", k === 1 ? "The first year always is one." : `In a climate that stands still, year ${k} is one with a chance of ${share(1 / k)}.`); }, move = (y) => { year = clamp(y, FIRST, LAST); go(); };
  hover(p.svg, (x) => move(Math.floor(p.f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- how many records in 75 years
function counting(box, alt) {
  let n = DATA.many, f; const N = range(1, 12, 1), p = plot(box, alt, (W) => {
    const H = 280; f = frame(W, H, [0.4, 12.6], [0, 25], { yticks: [0, 5, 10, 15, 20, 25], xticks: N.map((v) => [v, String(v)]), x: `records in ${SPAN} years`, y: "chance, %" }); const w = f.X(1) - f.X(0), bar = (k, v, c, at) => `<rect x="${(f.X(k) + at * w).toFixed(1)}" y="${f.Y(100 * v).toFixed(1)}" width="${(0.4 * w).toFixed(1)}" height="${(f.Y(0) - f.Y(100 * v)).toFixed(1)}" fill="var(--${c})"/>`;
    return [H, `<rect x="${f.X(n - 0.5)}" y="${f.T}" width="${w}" height="${H - f.T - f.B}" fill="var(--panel)"/>` + f.s + N.map((k) => bar(k, DATA.still[k], "f4", -0.42) + bar(k, DATA.moving[k], "f1", 0.02)).join("") + upright(f, H, f.X(DATA.many))];
  });
  const out = quiet(box); key(box, [["f4", "the climate stands still", "band"], ["f1", "it warms like Seville's", "band"], ["ink", "Seville"]]);
  const go = () => { p.redraw(); say(out, `${n} record${n > 1 ? "s" : ""}: `, [share(DATA.still[n])], " if the climate stands still, and ", [share(DATA.moving[n])], " if it warms like Seville's."); }, move = (k) => { n = clamp(k, 1, 12); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(n + d)); go();
}

// ---- a dot for every record of every date
function dates(box, alt) {
  let year = LAST, f; const D = Object.fromEntries(["hot", "cold"].map((k) => [k, [unpack(DATA.dates[k].year, Uint8Array), unpack(DATA.dates[k].date, Int16Array)]])), STARTS = [0, 59, 120, 181, 243, 304], LABELS = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"];
  const p = plot(box, alt, (W) => {
    const H = 400; f = frame(W, H, [FIRST - 1, LAST + 1], [366, -1], { yticks: [], left: 34, xticks: decades(FIRST, LAST, W), x: "year", y: "date" }); const x = f.X(year), cloud = (k, c) => D[k][0].reduce((s, t, i) => s + dot(f.X(FIRST + t), f.Y(D[k][1][i]), c, W < 480 ? 1.9 : 2.4).replace('stroke-width="1"', 'stroke-width="0"'), "");
    return [H, `<rect x="${x - 5}" y="${f.T}" width="10" height="${H - f.T - f.B}" fill="var(--panel)"/>` + f.s + STARTS.map((d, i) => text(f.L - 6, f.Y(d + 15) + 4, LABELS[i], "end")).join("") + cloud("cold", "f4") + cloud("hot", "f1")];
  });
  const out = quiet(box); key(box, [["f1", "warmest afternoon so far on this date", "dot"], ["f4", "coolest so far", "dot"]]); const of = (k) => D[k][0].filter((t) => t === year - FIRST).length;
  const go = () => { p.redraw(); const k = year - FIRST + 1; say(out, `${year}: `, [String(of("hot"))], " hot records and ", [String(of("cold"))], ` cold ones. ${num(365 / k, 0)} of each are due in a climate that stands still.`); }, move = (y) => { year = clamp(y, FIRST + 1, LAST); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- the same, counted
function pieces(box, alt) {
  const P = DATA.pieces, N = P.years.length, due = (i) => P.due[i]; let i = N - 1, f; const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [-0.5, N - 0.5], [0, 3.5], { yticks: [0, 1, 2, 3], xticks: P.years.map(([a, b], j) => [j, W < 480 ? `${a}–${String(b).slice(2)}` : `${a} to ${b}`]), x: "years", y: "times as many records as are due" }); const w = f.X(1) - f.X(0);
    const one = (k, c, at) => P.years.map((_, j) => { const x = f.X(j) + at * w, v = P[k].came[j] / due(j), [, a, b] = P[k].still[j].map((q) => q / due(j)); return `<rect x="${x - 0.17 * w}" y="${f.Y(b)}" width="${0.34 * w}" height="${f.Y(a) - f.Y(b)}" fill="var(--muted)" opacity="0.3"/>` + line(`M${x} ${f.Y(1)}V${f.Y(v)}`, c, 3) + dot(x, f.Y(v), c, 6); }).join("");
    return [H, `<rect x="${f.X(i - 0.5)}" y="${f.T}" width="${w}" height="${H - f.T - f.B}" fill="var(--panel)"/>` + f.s + line(`M${f.L} ${f.Y(1)}H${W - f.R}`, "ink", 1.4) + one("hot", "f1", -0.2) + one("cold", "f4", 0.2)];
  });
  const out = quiet(box); key(box, [["f1", "hot records", "dot"], ["f4", "cold records", "dot"], ["muted", "years in a random order, 90 %", "band"]]);
  const go = () => { p.redraw(); say(out, `${P.years[i].join(" to ")}: `, [`${P.hot.came[i]} hot`], " and ", [`${P.cold.came[i]} cold`], ` records, and ${num(due(i), 0)} of each are due.`); }, move = (j) => { i = clamp(j, 0, N - 1); go(); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(i + d)); go();
}

// ---- the formula with a drift
function drift(box, alt) {
  const ts = range(1, 150, 1), log = Math.log10, chanceIn = (q, t) => (q < 1e-9 ? 1 / t : Math.expm1(-q) / Math.expm1(-q * t)), d = slider(make("div", box, "tools"), "Drift in a year, in scales", 0, 0.3, 0.001, Math.round(1000 * DATA.drift.seville) / 1000, (v) => num(v, 3)), YT = [[0.005, "0.5"], [0.01, "1"], [0.03, "3"], [0.1, "10"], [0.3, "30"], [1, "100"]];
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [0, 150], [log(0.005), 0], { yticks: [], left: 40, xticks: [0, 25, 50, 75, 100, 125, 150].map((v) => [v, String(v)]), x: "years since the record began", y: "chance that this year is a record, %" }), px = ts.map(f.X), curve = (q, c, w) => line(path(px, ts.map((t) => f.Y(log(chanceIn(q, t))))), c, w);
    return [H, YT.map(([v, s]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(log(v))}" y2="${f.Y(log(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(log(v)) + 4, s, "end")).join("") + f.s + curve(0, "f4", 2.6) + curve(d.value, "f1", 3) + upright(f, H, f.X(75), "muted")];
  });
  const g = spaced(box), out = quiet(box), set = (v) => { d.input.value = v; go(); }; key(box, [["f4", "no drift: 1 in t"], ["f1", "with the drift"]]);
  const go = () => { d.put(); p.redraw(); const a = chanceIn(d.value, 75); say(out, "In year 75 a record falls with a chance of ", [share(a)], `, and of ${share(1 / 75)} without the drift. In the end it falls `, [d.value < 5e-4 ? "less and less often" : `once in ${num(-1 / Math.expm1(-d.value), 0)} years`], "."); }; button(g, "Seville's hottest day", () => set(DATA.drift.seville)); button(g, "The mean of the globe", () => set(DATA.drift.globe)); d.input.oninput = go; go();
}

// ---- when each cell had its hottest day
function map(box, alt) {
  const M = DATA.map, year = unpack(M.year, Uint8Array), many = unpack(M.many, Uint8Array); let pick = -1; const p = chart(box, alt, M, () => [0, 1, "1950", "2025", "year of the hottest day since 1950"], (c) => (year[c] - 50) / 75, (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box); pick = p.near(...M.places.seville);
  const go = () => { p.redraw(); say(out, `In ${p.named(pick)} it was in `, [String(1900 + year[pick])], `, the last of ${many[pick]} records. In a climate that stands still there would be about 5.`); }; p.onCell((c) => { pick = c; go(); }); go();
}

const FIGURES = { years, counting, dates, pieces, drift, map };
