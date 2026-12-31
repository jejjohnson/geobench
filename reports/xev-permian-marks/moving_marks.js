// ---- sizes that follow the wind: the flights in ink, the wind's line f4, all leaks muted, a misleading trend f1
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const lg = Math.log10, ln = Math.log, WINDS = [1.5, 2, 3, 4, 6, 8].map((v) => [lg(v), num(v, v === 1.5 ? 1 : 0)]), windy = (v) => `${num(v, 1)} m/s`;
const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989422804 * Math.exp((-z * z) / 2), p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };

// ---- the median of each flight, by its date or by its wind
function wind(box, alt) {
  let by = "date", spot = null, f, show = false; const F = DATA.flights, pick = choose(box, [["date", "By date"], ["wind", "By wind"]], by, (k) => { by = k; spot = null; if (show) go(); }), at = (q) => (by === "date" ? q.day : lg(q.wind));
  const p = plot(box, alt, (W) => {
    const H = 310, date = by === "date"; f = frame(W, H, date ? [-1, 18] : [lg(1.4), lg(9)], [1.95, 2.85], { yticks: [], left: 40, xticks: date ? [[0, "30 Apr"], [6, "6 May"], [12, "12 May"], [17, "17"]] : WINDS, x: date ? "2024" : "wind of the flight, m/s", y: "median rate of the flight, kg/h" }); let s = f.s + rows(f, W, [100, 200, 300, 500].map((v) => [lg(v), v]));
    if (!date) { const xs = range(lg(1.5), lg(8.5), 0.02); s += line(path(xs.map(f.X), xs.map((x) => f.Y(lg(Math.exp(DATA.line[0] + DATA.line[1] * (x * Math.LN10 - DATA.line[2])))))), "f4", 2.4); } else s += line(path(F.map((q) => f.X(q.day)), F.map((q) => f.Y(lg(q.median)))), "muted", 1.2, dashed);
    F.forEach((q, i) => (s += dot(f.X(at(q)), f.Y(lg(q.median)), i === spot ? "f1" : "ink", 3 + Math.sqrt(q.plumes) / 4))); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const q = F[spot]; if (q) say(out, `${q.date}: ${q.plumes} plumes, median `, [`${count(q.median)} kg/h`], `, wind ${windy(q.wind)}.`); else if (by === "date") say(out, "From 1 to 6 May the median goes from 124 to ", ["506 kg/h"], ". Touch a flight."); else say(out, "With twice the wind the plumes are ", [`${num(2 ** DATA.line[1], 1)} times`], " as large."); };
  hover(p.svg, (x, y) => { let best = 1600; spot = null; F.forEach((q, i) => { const d = (f.X(at(q)) - x) ** 2 + (f.Y(lg(q.median)) - y) ** 2; if (d < best) { best = d; spot = i; } }); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- how often plumes of a size come, against the wind
function paces(box, alt) {
  const KINDS = [["small", "Up to 150 kg/h"], ["middle", "150 to 500"], ["large", "Above 500"]]; let which = "small", show = false; const pick = choose(box, KINDS, which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 280, f = frame(W, H, [lg(1.4), lg(9)], [0, 28], { yticks: [0, 10, 20], left: 34, xticks: WINDS, x: "wind of the flight, m/s", y: "plumes in an hour" }); return [H, f.s + DATA.flights.map((q) => line(`M${f.X(lg(q.wind)).toFixed(1)} ${f.Y(0)}V${f.Y(q[which]).toFixed(1)}`, "f4", 1.5, 'opacity="0.5"') + dot(f.X(lg(q.wind)), f.Y(q[which]), "f4", 5)).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const calm = DATA.flights.filter((q) => q.wind < DATA.halves[0]), strong = DATA.flights.filter((q) => q.wind > DATA.halves[1]), mean = (L) => L.reduce((a, q) => a + q[which] * q.hours, 0) / L.reduce((a, q) => a + q.hours, 0); say(out, `Below ${num(DATA.halves[0], 1)} m/s there are `, [`${num(mean(calm), 1)} an hour`], `, above ${num(DATA.halves[1], 0)} m/s `, [num(mean(strong), 1)], "."); }; show = true; pick();
}

// ---- one law of leaks, seen through the wind
function through(box, alt) {
  const tools = make("div", box, "tools"), blow = slider(tools, "Wind", lg(1.5), lg(8), 0.01, lg(2), (v) => windy(10 ** v)), Q = DATA.seen, step = 0.25, lo = 2.5, hi = 9, xs = range(lo, hi, 0.05), bell = (x) => Math.exp(-0.5 * ((x - Q.mu) / Q.sd) ** 2) / (Q.sd * 2.50662827); let near, share;
  const chance = (x, w) => phi((x - Q.half - ln(w)) / Q.blur);
  const p = plot(box, alt, (W) => {
    const w = 10 ** blow.value, H = 300, f = frame(W, H, [lo, hi], [0, 0.62], { yticks: [], left: 8, xticks: [30, 100, 300, 1000, 3000].map((v) => [ln(v), count(v)]), x: "rate, kg/h", y: "share of the plumes" }), bins = new Array((hi - lo) / step).fill(0); for (const r of near) { const b = Math.floor((r - lo) / step); if (b >= 0 && b < bins.length) bins[b]++; } const wide = f.X(lo + step) - f.X(lo) - 1.2;
    return [H, f.s + bins.map((n, i) => { const v = n / near.length / step; return `<rect x="${(f.X(lo + i * step) + 0.6).toFixed(1)}" width="${wide.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--muted)" opacity="0.35"/>`; }).join("") + line(path(xs.map(f.X), xs.map((x) => f.Y(bell(x) * chance(x, w) / share))), "f4", 2.6) + line(path(xs.map(f.X), xs.map((x) => f.Y(chance(x, w) * 0.6))), "f1", 1.8, dashed)];
  });
  key(box, [["muted", "plumes seen in such a wind", "band"], ["f4", "one law, seen through the wind"], ["f1", "chance that a leak is seen (0 to 1)"]]); const out = quiet(box), go = () => { blow.put(); const w = 10 ** blow.value; share = phi((Q.mu - Q.half - ln(w)) / Math.hypot(Q.sd, Q.blur)); near = DATA.plumes.filter(([v]) => Math.abs(v - ln(w)) < 0.25).map((q) => q[1]); p.redraw(); const half = Math.exp(Q.half) * w; say(out, `At ${windy(w)} half of the leaks with `, [`${count(half)} kg/h`], ` are seen. The bars are ${count(near.length)} plumes with nearly this wind.`); }; blow.input.oninput = go; go();
}

// ---- the flights of 2019, and a trend through them
function season(box, alt) {
  const S = DATA.season; let which = "alone", show = false; const pick = choose(box, [["alone", "One line"], ["aircraft", "A line for each aircraft"]], which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 310, two = which === "aircraft", f = frame(W, H, [-1, 44], [4, 7.9], { yticks: [], left: 44, xticks: [[0, "22 Sep"], [18, "10 Oct"], [30, "22 Oct"], [42, "3 Nov"]], x: "2019", y: "usual rate of the flight, kg/h" }); let s = f.s + rows(f, W, [100, 300, 1000].map((v) => [ln(v), count(v)]));
    const L = S.lines[which]; for (const [g, a, b, c] of two ? [[0, L[0], 0, 30.5], [1, L[0] + L[2], 18, 43]] : [[2, L[0], 0, 43]]) s += line(`M${f.X(b).toFixed(1)} ${f.Y(a + (L[1] * b) / 30).toFixed(1)}L${f.X(c).toFixed(1)} ${f.Y(a + (L[1] * c) / 30).toFixed(1)}`, ["f4", "f2", "f1"][g], 2.4);
    S.flights.forEach(([d, v, n, g]) => (s += dot(f.X(d), f.Y(v), g ? "f2" : "f4", 2 + Math.sqrt(n) / 3))); return [H, s];
  });
  key(box, [["f4", "AVIRIS-NG", "dot"], ["f2", "GAO", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const T = S[which], w = (v) => num(100 * v, 0); say(out, [`${w(T.change)} % a month`], `. Plumes counted one by one: ${w(T.plumes[0])} to ${w(T.plumes[1])} %. Whole flights: ${w(T.flights[0])} to ${w(T.flights[1])} %.`); }; show = true; pick();
}

const FIGURES = { wind, paces, through, season };
