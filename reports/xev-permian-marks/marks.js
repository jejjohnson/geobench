// ---- plumes on the clock of the flights: what came in ink, the largest f1, a model f4, chance muted
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const specks = (list, colour, w) => `<path d="${list.map(([x, y]) => `M${x.toFixed(1)} ${y.toFixed(1)}h0`).join("")}" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="round" fill="none"/>`;   // many dots in one path
const lg = Math.log10, RATE = DATA.rate, N = RATE.length, ORDER = [...RATE.keys()].sort((a, b) => RATE[b] - RATE[a]), ALL = RATE.reduce((a, v) => a + v, 0), CARRIED = []; ORDER.reduce((s, i) => (CARRIED.push(s + RATE[i]), s + RATE[i]), 0);
const SIZES = [[10, "10"], [100, "100"], [1000, "1,000"], [10000, "10,000"]].map(([v, w]) => [lg(v), w]);

// ---- every plume, by the hours in the air and its rate
function record(box, alt) {
  const tools = make("div", box, "tools"), top = slider(tools, "The largest", 0, 3, 0.05, lg(154), (v) => { const n = Math.min(N, Math.round(10 ** v)); return `${count(n)} plume${n > 1 ? "s" : ""}`; }), most = () => Math.min(N, Math.round(10 ** top.value));
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [0, DATA.hours], [1, 4.35], { yticks: [], left: 44, xticks: range(0, 150, 30).map((v) => [v, v]), x: "hours in the air", y: "rate of the plume, kg/h" }), at = (i) => [f.X(DATA.hour[i]), f.Y(lg(RATE[i]))], n = most();
    return [H, f.s + rows(f, W, SIZES) + specks(ORDER.slice(n).map(at), "muted", 2.2) + specks(ORDER.slice(0, n).map(at), "f1", 4)];
  });
  key(box, [["f1", "the largest plumes", "dot"], ["muted", "all others", "dot"]]); const out = quiet(box), go = () => { top.put(); p.redraw(); const n = most(); say(out, `They're ${pct(n / N, n < 154 ? 1 : 0)} of the plumes, and carry `, [pct(CARRIED[n - 1] / ALL)], " of the sum."); }; top.input.oninput = go; go();
}

// ---- how sure is a mean from a few plumes?
function few(box, alt) {
  const tools = make("div", box, "tools"), size = slider(tools, "You've seen", 0.7, 3, 0.05, lg(30), (v) => `${count(10 ** v)} plumes`), MEAN = ALL / N, COPIES = 2000, top = 1500, step = 50; let means;
  const p = plot(box, alt, (W) => {
    const H = 270, bins = new Array(top / step).fill(0); for (const m of means) if (m < top) bins[Math.floor(m / step)]++; const hi = Math.max(...bins) * 1.12, f = frame(W, H, [0, top], [0, hi], { yticks: [], left: 10, xticks: range(0, top, 500).map((v) => [v, count(v)]), x: "their mean rate, kg/h", y: "how often" }), w = f.X(step) - f.X(0) - 1.5;
    return [H, f.s + bins.map((n, i) => `<rect x="${(f.X(i * step) + 0.75).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(n).toFixed(1)}" height="${(f.Y(0) - f.Y(n)).toFixed(1)}" fill="var(--f4)" opacity="0.8"/>`).join("") + line(`M${f.X(MEAN).toFixed(1)} ${f.Y(0)}V${f.Y(hi)}`, "f1", 2, dashed)];
  });
  key(box, [["f4", "2,000 samples", "band"], ["f1", "the mean of all 3,067"]]); const out = quiet(box), go = () => { size.put(); const n = Math.round(10 ** size.value); let a = 7; const u = () => { a = (Math.imul(a, 1664525) + 1013904223) >>> 0; return a / 4294967296; }; means = Array.from({ length: COPIES }, () => { let s = 0; for (let i = 0; i < n; i++) s += RATE[Math.floor(u() * N)]; return s / n; }).sort((x, y) => x - y); p.redraw(); say(out, "Nine in ten means are between ", [`${count(means[COPIES * 0.05])} and ${count(means[COPIES * 0.95])} kg/h`], `. ${pct(means.filter((m) => m < MEAN).length / COPIES)} are too low.`); }; size.input.oninput = go; go();
}

// ---- four laws for the sizes: how many plumes are larger than x
function laws(box, alt) {
  const NAMES = { exponential: "Exponential", gamma: "Gamma", pareto: "Pareto", lognormal: "Lognormal" }; let which = "lognormal", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [1.3, 4.4], [-0.35, 3.6], { yticks: [], left: 44, xticks: SIZES.slice(1), x: "rate, kg/h", y: "plumes that are larger" }); let s = f.s + rows(f, W, [[0, "1"], [1, "10"], [2, "100"], [3, "1,000"]]);
    s += specks(ORDER.map((i, k) => [f.X(lg(RATE[i])), f.Y(lg(k + 1))]), "ink", 4.5); const L = DATA.laws[which].filter(([, y]) => y > 10 ** -0.35); return [H, s + line(path(L.map(([x]) => f.X(x)), L.map(([, y]) => f.Y(lg(y)))), "f4", 2.6)];
  });
  key(box, [["ink", "the plumes", "dot"], ["f4", "the law"]]); const out = quiet(box), go = () => { p.redraw(); const a = DATA.above[which]; say(out, "Above 5,000 kg/h it expects ", [num(a[1], 1)], ` of 3,067 plumes, and ${DATA.found[1]} came. Above 10,000 it's ${a[2] < 0.05 ? "none" : num(a[2], 1)}, and ${DATA.found[2]} came.`); }; show = true; pick();
}

// ---- the mean size of each flight, and what chance would allow
function flights(box, alt) {
  let spot = null, f; const F = DATA.flights, outside = F.filter((q) => q.mean < q.chance[0] || q.mean > q.chance[1]).length, y = [100, 300, 1000, 3000].map((v) => [lg(v), count(v)]);
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [-0.7, F.length - 0.3], [1.9, 3.7], { yticks: [], left: 44, xticks: [], x: "the 43 flights, one after the other", y: "mean rate of the flight, kg/h" }); let s = f.s + rows(f, W, y); F.forEach((q, i) => { s += line(`M${f.X(i).toFixed(1)} ${f.Y(lg(q.chance[0])).toFixed(1)}V${f.Y(clamp(lg(q.chance[1]), 1.9, 3.7)).toFixed(1)}`, "muted", Math.min(6, (W - 50) / F.length - 1.5), 'opacity="0.35"') + dot(f.X(i), f.Y(lg(q.mean)), i === spot ? "f1" : "ink", i === spot ? 5 : 3.2); }); return [H, s]; });
  key(box, [["ink", "the flight", "dot"], ["muted", "90 % when sizes are shuffled", "band"]]); const out = quiet(box), go = () => { p.redraw(); if (spot === null) say(out, [`${outside} of ${F.length} flights`], " are outside, where about 4 would be usual. Touch one."); else { const q = F[spot]; say(out, `${q.day}, ${q.who}: ${q.plumes} plume${q.plumes > 1 ? "s" : ""}, mean `, [`${count(q.mean)} kg/h`], `. By chance it'd be ${count(q.chance[0])} to ${count(q.chance[1])}.`); } };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)), 0, F.length - 1); go(); }, () => { spot = null; go(); }); go();
}

// ---- the sum of a flight, against what a model of the other flights expects
function sums(box, alt) {
  const NAMES = [["one", "One pace, one law"], ["paces", "Paces differ"], ["both", "Sizes differ too"]]; let which = "one", show = false; const order = [...DATA.real.keys()].sort((a, b) => DATA.real[a] - DATA.real[b]), pick = choose(box, NAMES, which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, f = frame(W, H, [-0.7, order.length - 0.3], [2.95, 4.65], { yticks: [], left: 44, xticks: [], x: "flights, from the smallest sum to the largest", y: "sum of the rates, kg/h for each hour" }); let s = f.s + rows(f, W, [[3, "1,000"], [lg(3000), "3,000"], [4, "10,000"], [lg(30000), "30,000"]]);
    order.forEach((j, i) => { const [a, , b] = DATA.expected[which][j], r = DATA.real[j], ok = a <= r && r <= b; s += line(`M${f.X(i).toFixed(1)} ${f.Y(clamp(lg(a), 2.95, 4.65)).toFixed(1)}V${f.Y(clamp(lg(b), 2.95, 4.65)).toFixed(1)}`, "f4", Math.min(6, (W - 50) / order.length - 1.5), 'opacity="0.45"') + dot(f.X(i), f.Y(lg(r)), ok ? "ink" : "f1", 3.6); }); return [H, s];
  });
  key(box, [["f4", "90 % range, from the other flights", "band"], ["ink", "inside", "dot"], ["f1", "outside", "dot"]]); const out = quiet(box), go = () => { p.redraw(); say(out, [`${DATA.inside[which]} of ${order.length} flights`], ` are inside. For a right model it'd be about ${num(0.9 * order.length, 0)}.`); }; show = true; pick();
}

const FIGURES = { record, few, laws, flights, sums };
