// ---- tutorial 2.3: which wind?
const D = DATA, NAME = { era: "ERA5", fine: "HRRR, now", ahead: `HRRR, ${D.ahead[0]} to ${D.ahead.at(-1)} hours ahead` }, HUE = { era: "f4", fine: "f1", ahead: "f2" };
const TOWN = { carlsbad: "Carlsbad", hobbs: "Hobbs", midland: "Midland", wink: "Wink", artesia: "Artesia", roswell: "Roswell", pecos: "Pecos", fort_stockton: "Fort Stockton", odessa: "Odessa", gaines: "Seminole" };
const speed = (v) => Math.hypot(...v);

// ---- one hour on a map
function map(box, alt) {
  views(box, D.maps.map((m) => new Date(m.when + ":00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })), 1, D.maps.map((m) => (h) => { const P = m.rows, lat = P.map((p) => p.at[0]), lon = P.map((p) => p.at[1]), c = Math.cos((32 * Math.PI) / 180), a = [Math.min(...lon) - 0.45, Math.max(...lon) + 0.7], b = [Math.min(...lat) - 0.35, Math.max(...lat) + 0.35]; let i = 2, W0;
    const spot = (p) => { const w = W0 / (a[1] - a[0]); return [(p.at[1] - a[0]) * w, ((b[1] - p.at[0]) * w) / c]; };
    const arrow = (x, y, v, colour, w) => { const k = W0 / 60, [dx, dy] = [v[0] * k, -v[1] * k], q = speed([dx, dy]); if (q < 2) return dot(x, y, colour, 3); const [ux, uy] = [dx / q, dy / q], X = x + dx, Y = y + dy; return line(`M${x.toFixed(1)},${y.toFixed(1)}L${X.toFixed(1)},${Y.toFixed(1)}M${(X - 6 * ux + 3.5 * uy).toFixed(1)},${(Y - 6 * uy - 3.5 * ux).toFixed(1)}L${X.toFixed(1)},${Y.toFixed(1)}L${(X - 6 * ux - 3.5 * uy).toFixed(1)},${(Y - 6 * uy + 3.5 * ux).toFixed(1)}`, colour, w); };
    const label = (q, x, y) => { const [dx, anchor] = { odessa: [-10, "end"], midland: [12, "start"] }[q.place] || [0, "middle"]; return `<text x="${x + dx}" y="${y + (dx ? 4 : -8)}" text-anchor="${anchor}" style="paint-order:stroke;stroke:var(--paper);stroke-width:3px">${TOWN[q.place]}</text>`; };
    const p = plot(h, alt, (W) => { W0 = W; const H = (((b[1] - b[0]) / (a[1] - a[0])) * W) / c, k = W / 60; return [H, `<rect width="${W}" height="${H}" fill="var(--panel)" opacity="0.5"/>` + P.map((q, n) => { const [x, y] = spot(q); return (n === i ? `<circle cx="${x}" cy="${y}" r="9" fill="none" stroke="var(--muted)"/>` : "") + arrow(x, y, q.era, "f4", 2.2) + arrow(x, y, q.fine, "f1", 2.2) + (q.seen ? arrow(x, y, q.seen, "ink", 2.2) : "") + label(q, x, y); }).join("") + line(`M8,${H - 10}h${10 * k}`, "ink", 2) + text(8, H - 16, "10 m/s", "start")]; });
    key(h, [["ink", "measured"], ["f4", "ERA5"], ["f1", "HRRR"]]); const out = quiet(h), go = () => { p.redraw(); const q = P[i]; say(out, `${TOWN[q.place]}: `, q.seen ? "measured " : "no direction given", ...(q.seen ? [[ms(speed(q.seen))]] : []), `, ERA5 ${ms(speed(q.era))}, HRRR ${ms(speed(q.fine))}.`); };
    hover(p.svg, (x, y) => { let best = Infinity; P.forEach((q, k) => { const [X, Y] = spot(q), d = Math.hypot(X - x, Y - y); if (d < best) { best = d; i = k; } }); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go(); }));
}

// ---- what was measured when the model says so much
function off(box, alt) {
  views(box, ["ERA5", "HRRR"], 0, ["era", "fine"].map((n) => (h) => { const M = D.models[n], B = M.bins, x = B.map((b) => b.model), q = (k) => B.map((b) => b.seen[k]); curves(h, alt, { x, first: 1, height: 290, ticks: [0, 2, 4, 6, 8, 10, 12].map((v) => [v, String(v)]), xlab: `the model's wind at 10 m, m/s`, ylab: "the airport's wind, m/s", y: [0, 18], rows: [0, 5, 10, 15].map((v) => [v, String(v)]), lines: () => [{ y: q(2), lo: q(0), hi: q(4), colour: HUE[n], dots: true }, { y: x, colour: "ink", dash: true }], keys: [[HUE[n], "the middle one of the measured winds"], [HUE[n], "8 of 10", "band"], ["ink", "the same as the model"]], tell: (i) => [`When ${n === "era" ? "ERA5" : "HRRR"} says about ${num(x[i])} m/s, 8 of 10 airports have `, [`${num(B[i].seen[0])} to ${num(B[i].seen[4])} m/s`], ` (${count(B[i].count)} hours).`] }); }));
}

// ---- judges that the model has and hasn't read
function follow(box, alt) {
  views(box, ["ten airports", "eight masts"], 0, ["airports", "masts"].map((k) => (h) => { const F = D.follow[k], rows = ["era", "fine", "ahead"].map((n) => ({ n, words: NAME[n], half: F.means[n], likely: [Math.min(...F[n]), Math.max(...F[n])], colour: HUE[n] })); rowsOf(h, alt, rows, { first: 1, x: [0.55, 1], ticks: [0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, num(v)]), xlab: "correlation with the measured wind, and the range of the places", tell: (r) => [`${r.words}: `, [num(r.half, 2)], ` on average, ${num(r.likely[0], 2)} to ${num(r.likely[1], 2)} from place to place.`, ...(r.n === "era" ? [] : [` That's ${num(Math.abs(F.leads[r.n].half), 3)} ${F.leads[r.n].half < 0 ? "below" : "above"} ERA5 (8 of 10 redraws: ${num(F.leads[r.n].likely[0], 3)} to ${num(F.leads[r.n].likely[1], 3)}).`])] }); }));
}

// ---- how old may a wind be?
function gap(box, alt) {
  const G = D.gaps, x = G.minutes, all = x.map((m) => { const k = G.airports.minutes.indexOf(m); return k < 0 ? null : G.airports.mean[k]; }), flat = (n) => x.map(() => D.models[n].scatter), q = (f) => x.map((_, i) => f(...G.places.map((p) => p[i])));
  curves(box, alt, { x, log: true, first: 6, ticks: [[5, "5 min"], [15, "15"], [30, "30"], [60, "1 h"], [120, "2 h"], [360, "6 h"]], xlab: "age of the measured wind", ylab: "error, as a share of the mean wind", y: [0, 0.78], rows: [0, 0.25, 0.5, 0.75].map((v) => [v, pc(v, 0)]), lines: () => [{ y: G.mean, colour: "f3", dots: true, lo: q(Math.min), hi: q(Math.max) }, { y: all, colour: "ink", dots: true }, { y: flat("era"), colour: "f4", dash: true }, { y: flat("fine"), colour: "f1", dash: true }], keys: [["f3", "a mast's wind from a while ago, at 1.5 m"], ["f3", "the eight masts", "band"], ["ink", "an airport's, at 10 m"], ["f4", "ERA5 at the airports"], ["f1", "HRRR at the airports"]], tell: (i) => [`A wind that's ${x[i] < 60 ? `${x[i]} minutes` : `${num(x[i] / 60, x[i] % 60 ? 1 : 0)} h`} old is off by `, [pc(G.mean[i], 0)], ` at the masts${all[i] ? ` and by ${pc(all[i], 0)} at the airports` : ""}. ERA5 is off by ${pc(D.models.era.scatter, 0)}, HRRR by ${pc(D.models.fine.scatter, 0)}.`] });
}

// ---- do the bars hold?
function bar(box, alt) {
  const parts = [["all", "all hours"], ["weak", `model below ${D.weak} m/s`], ["strong", "above"]];
  views(box, ["ERA5", "HRRR", "HRRR's forecast"], 0, ["era", "fine", "ahead"].map((n) => (h) => views(h, parts.map((p) => p[1]), 1, parts.map(([k]) => (g) => { const B = D.bars[n], x = B.levels; curves(g, alt, { x, first: 2, ticks: x.map((v) => [v, pc(v, 0)]), xlab: "what the bar promises", ylab: "how often the wind is in it", y: [0.2, 1.06], rows: [0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), lines: () => [{ y: x, colour: "ink", dash: true }, { y: B[k].flat, colour: "f2", dots: true }, { y: B[k].learned, colour: "f3", dots: true }], keys: [["ink", "as promised"], ["f2", `${pc(D.flat, 0)} for every wind`], ["f3", "an unknown arrow"]], tell: (i) => [`A bar that promises ${pc(x[i], 0)}: with ${pc(D.flat, 0)} for every wind it holds `, [pc(B[k].flat[i], 0)], " of the measured winds, with the arrow ", [pc(B[k].learned[i], 0)], "."] }); }))));
}

// ---- a leak
function leak(box, alt) {
  const L = D.leaks, x = L.era.map((r) => r.wind), get = (n, k) => L[n].map((r) => r.rates[k]);
  views(box, ["ERA5", "HRRR"], 0, ["era", "fine"].map((n) => (h) => curves(h, alt, { x, first: 3, ticks: [1, 2, 3, 4, 6, 8].map((v) => [v, String(v)]), xlab: "the model's wind at 10 m, m/s", ylab: "the leak, kg/h", y: [0, 3600], rows: [0, 1000, 2000, 3000].map((v) => [v, count(v)]), lines: () => [{ y: get(n, 1), lo: get(n, 0), hi: get(n, 2), colour: HUE[n], dots: true }, { y: x.map(() => D.rate), colour: "ink", dash: true }], keys: [[HUE[n], "the middle"], [HUE[n], "8 of 10 chances", "band"], ["ink", "the leak with the model's own wind"]], tell: (i) => [`Model wind ${num(x[i])} m/s: the leak that we'd call ${count(D.rate)} kg/h is likely `, [`${about(Number(get(n, 0)[i].toPrecision(2)))} to ${about(Number(get(n, 2)[i].toPrecision(2)))} kg/h`], "."] })));
}

// ---- what helps
function helps(box, alt) {
  const H = D.helps.ways, W = { nothing: ["the mean wind of the year", "muted"], near: ["the nearest other airport", "f3"], era: ["ERA5", "f4"], fine: ["HRRR", "f1"], models: ["ERA5 and HRRR together", "f2"], all: ["both, and the nearest airport", "ink"] }, rows = Object.entries(W).map(([k, [words, colour]]) => ({ words, colour, half: H[k], likely: [H[k], H[k]] }));
  rowsOf(box, alt, rows, { first: 4, x: [0, 0.7], ticks: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), xlab: "error, as a share of the mean wind", tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: off by `, [pc(r.half)], " at an airport that had no say in the line."] });
}

// ---- many days
function many(box, alt) {
  const x = D.many.era.days, y = (n) => D.many[n].off;
  curves(box, alt, { x, log: true, first: 4, ticks: [1, 2, 4, 8, 16, 32, 64].map((v) => [v, String(v)]), xlab: "days in the mean", ylab: "error of a place's mean wind", y: [0, 1.15], rows: shareRows, lines: () => [{ y: y("era"), colour: "f4", dots: true }, { y: y("fine"), colour: "f1", dots: true }, { y: x.map((n) => y("era")[2] * Math.sqrt(4 / n)).map((v, i) => (i < 2 ? null : v)), colour: "muted", dash: true }], keys: [["f4", "ERA5"], ["f1", "HRRR"], ["muted", "if the errors were new every day"]], tell: (i) => [`The mean of ${x[i]} ${x[i] > 1 ? "days" : "day"} is off by `, [pc(y("era")[i], 0)], ` with ERA5 and by ${pc(y("fine")[i], 0)} with HRRR.`] });
}

const FIGURES = { map, off, follow, gap, bar, leak, helps, many };
