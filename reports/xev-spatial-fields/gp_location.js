// ---- tutorial 13.1: a Gaussian process under the location
const HERE = NAMES.map((_, i) => ball(DATA.lat[i], DATA.lon[i])), CELLS = cellPlaces(DATA.map), KM = (v) => `${num(v, 0)}\u00a0km`;
const [VOTE, SURE] = DATA.vote, N1 = VOTE.length, AWAY = HERE.map((p) => HERE.map((q) => gap(p, q)));
// a lengthscale fixed by hand; the other dials are the best ones for it
function fitted(d) { const K = AWAY.map((r, i) => Float64Array.from(r, (v, j) => d.size ** 2 * smooth(v, d.length) + 1 + (i === j ? d.own ** 2 + SURE[i] ** 2 : 0))), L = root(K); return { d, L, w: solveWith(L, VOTE.map((v) => v - DATA.centre)) }; }
const reachOf = (m, p) => HERE.map((q) => m.d.size ** 2 * smooth(gap(p, q), m.d.length) + 1);
const guess = (m, p) => { const k = reachOf(m, p); let s = DATA.centre; for (let i = 0; i < N1; i++) s += k[i] * m.w[i]; return Math.exp(s); };
const FITS = []; const fitOf = (j) => (FITS[j] ??= fitted(DATA.dial[j]));
const BEST13 = DATA.dial.reduce((b, r, i) => (r.evidence > DATA.dial[b].evidence ? i : b), 0);
const LOW = 25, HIGH = 90, tint = inLogs(LOW, HIGH), ENDS13 = () => [-1, 1, mm(LOW), mm(HIGH), "location μ of the wettest day"];

// ---- the stations that teach, and the gauges that test
function places(box, alt) {
  let who = "teach"; const show = choose(box, [["teach", `${N1} stations that teach`], ["test", `${DATA.gauges.lat.length} gauges that test`]], who, (v) => { who = v; go(); }), G = DATA.gauges;
  const map = chart(box, alt, DATA.map, () => [-1, 1, mm(LOW), mm(HIGH), "middle of the wettest days of its years"], () => 0, (f) => { const [la, lo, v] = who === "teach" ? [DATA.lat, DATA.lon, DATA.middles] : [G.lat, G.lon, G.middles]; return la.map((a, i) => bead(...spot(f, DATA.map, a, lo[i]), who === "teach" ? 4.2 : 2.6, `style="fill:${twoWays(tint(v[i]))}" stroke="var(--ink)" stroke-width="${who === "teach" ? 0.7 : 0.3}"`)).join(""); });
  const out = quiet(box), go = () => { map.redraw(); who === "teach" ? say(out, [`${N1} stations`], ` with 20 to 76 whole years. A typical one has its nearest neighbour ${KM(DATA.nearest.stations)} away.`) : say(out, [`${G.lat.length} gauges`], ` with 5 years or more, ${count(DATA.gaugeYears)} years in all. No fit sees them. A typical one is ${KM(DATA.nearest.gauges)} from the nearest station.`); }; show();
}

// ---- what a lengthscale means: random fields
function wiggles(box, alt) {
  const tools = make("div", box, "tools"), l = slider(tools, "Lengthscale", 0, 100, 1, 50, (v) => KM(20 * 100 ** (v / 100))), M = 160; let seed, field;
  button(tools, "Another field", () => { roll(); go(); });
  const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  // waves with the spectrum of a Matérn-3/2 in space: a normal vector over the root of a gamma number
  const roll = () => { seed = Array.from({ length: M }, () => { const chi = gauss() ** 2 + gauss() ** 2 + gauss() ** 2, k = Math.sqrt(3 / chi); return [gauss() * k, gauss() * k, gauss() * k, 2 * Math.PI * Math.random()]; }); };
  const map = chart(box, alt, DATA.map, () => [-1, 1, "÷ 2", "× 2", "one field of the prior, size 0.33"], (c) => field[c] / Math.log(2));
  const go = () => { l.put(); const length = 20 * 100 ** (l.value / 100), a = 0.33 * Math.sqrt(2 / M); field = CELLS.map((p) => { let s = 0; for (const [x, y, z, h] of seed) s += Math.cos((x * p[0] + y * p[1] + z * p[2]) / length + h); return a * s; }); map.redraw(); say(out, `Two places ${KM(length)} apart have a correlation of `, [num(smooth(1, 1), 2)], `, and ${KM(3 * length)} apart ${num(smooth(3, 1), 2)}.`); };
  const out = quiet(box); l.input.oninput = go; roll(); go();
}

// ---- where a guess comes from
function weights(box, alt) {
  let c, w, m; const tools = make("div", box, "tools"), l = slider(tools, "Lengthscale", 0, DATA.dial.length - 1, 1, BEST13, (v) => KM(DATA.dial[v].length));
  const map = chart(box, alt, DATA.map, ENDS13, () => 0, (f) => { const far = Math.max(...w.map(Math.abs)); return w.map((v, i) => { const [x, y] = spot(f, DATA.map, DATA.lat[i], DATA.lon[i]); return bead(x, y, 2 + 11 * Math.sqrt(Math.abs(v) / far), `style="fill:${twoWays(tint(Math.exp(VOTE[i])))}" stroke="var(--ink)" stroke-width="0.6" ${v < 0 ? 'stroke-dasharray="2 2"' : ""}`); }).join("") + ringed(f, c); });
  const out = quiet(box); key(box, [["muted", "size of a dot: its weight in the guess", "dot"], ["ink", "the place that you ask about (ring)", "dot"]]);
  const go = () => { l.put(); m = fitOf(l.value); const k = reachOf(m, CELLS[c]); w = Array.from(solveWith(m.L, k)); map.redraw(); const order = w.map((v, i) => i).sort((a, b) => w[b] - w[a]), all = w.reduce((a, b) => a + b, 0); say(out, `At ${map.named(c)}: `, [mm(guess(m, CELLS[c]))], `. The three heaviest of ${N1} stations: ${order.slice(0, 3).map((i) => `${NAMES[i]} (${num((100 * w[i]) / all, 0)}\u00a0%)`).join(", ")}.`); };
  map.onCell((k) => { c = k; go(); }); l.input.oninput = go; c = map.near(...DATA.ask); go();
}

// ---- the map, and how sure it is
function field(box, alt) {
  let k = "middle", c; const show = choose(box, [["middle", "Best guess"], ["wide", "How unsure"]], k, (v) => { k = v; go(); }), T = DATA.cells, wide = (i) => T.place[i][2] / T.place[i][1], top = Math.max(...T.place.map((_, i) => wide(i))), low = Math.min(...T.place.map((_, i) => wide(i)));
  const map = chart(box, alt, DATA.map, () => (k === "middle" ? ENDS13() : [-1, 1, `× ${num(low, 1)}`, `× ${num(top, 1)}`, "upper end of the 90 % range over the lower end"]), (i) => (k === "middle" ? tint(T.smooth[i][0]) : inLogs(low, top)(wide(i))), (f) => (k === "wide" ? NAMES.map((_, i) => bead(...spot(f, DATA.map, DATA.lat[i], DATA.lon[i]), 2, 'fill="var(--ink)"')).join("") : "") + ringed(f, c));
  const out = quiet(box), go = () => { map.redraw(); const s = T.smooth[c], p = T.place[c]; say(out, `At ${map.named(c)}: `, [mm(s[0])], `. The smooth field lies in ${both(s, 0)} mm, and a gauge put there in ${both(p, 0)} mm.`); }; map.onCell((i) => { c = i; go(); }); c = map.near(...DATA.ask); show();
}

// ---- one lengthscale at a time
function lengths(box, alt) {
  let j = BEST13, f; const D = DATA.dial, xs = D.map((r) => Math.log(r.length)), top = D[BEST13].evidence, best = Math.max(...D.map((r) => r.nats)), TICKS = [20, 50, 100, 200, 500, 1000, 2000].map((v) => [Math.log(v), String(v)]);
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [xs[0] - 0.1, xs.at(-1) + 0.1], [-20, 1.5], { yticks: [-20, -10, 0], xticks: TICKS, x: "lengthscale, km", y: "nats below the best" }); const [a, b] = DATA.length.slice(1).map(Math.log), y2 = (r) => (100 * (r.nats - best)); return [H, f.s + `<rect x="${f.X(a)}" y="${f.T}" width="${f.X(b) - f.X(a)}" height="${H - f.T - f.B}" fill="var(--panel)"/>` + line(path(xs.map(f.X), D.map((r) => f.Y(r.evidence - top))), "f4", 2.6) + line(path(xs.map(f.X), D.map((r) => f.Y(y2(r)))), "f1", 2.6) + dot(f.X(xs[j]), f.Y(D[j].evidence - top), "f4", 5.5) + dot(f.X(xs[j]), f.Y(y2(D[j])), "f1", 5.5)]; });
  const map = chart(box, "The map of the location for the lengthscale that is picked", DATA.map, ENDS13, (c) => tint(shades[c])); let shades = [];
  const out = quiet(box); key(box, [["f4", "how well it explains the 110 stations"], ["f1", "how well it guesses 100 years at the unseen gauges"], ["panel", "90 % range of the fit", "band"]]);
  const go = () => { const m = fitOf(j); shades = CELLS.map((q) => guess(m, q)); p.redraw(); map.redraw(); say(out, `Lengthscale `, [KM(D[j].length)], `: the field has a size of ${num(D[j].size, 2)}, and each place ${num(D[j].own, 2)} of its own. ${num(top - D[j].evidence)} nats below the best for the stations, and ${num(100 * (best - D[j].nats))} per 100 years at the gauges.`); };
  const move = (i) => { i = clamp(i, 0, D.length - 1); if (i !== j || !shades.length) { j = i; go(); } }; hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(j + d)); go();
}

// ---- the gauges that nobody has seen
function tests(box, alt) {
  let k = "far"; const show = choose(box, [["far", "By distance"], ["high", "By height"]], k, (v) => { k = v; go(); }), T = DATA.tests, cuts = () => DATA[k], per = (m, n) => 100 * (T[m][n].nats - T.group[n].nats), WAYS = { field: ["the field", "f4"], nearest: ["the nearest station", "f2"] };
  const labels = () => cuts().slice(0, -1).map((a, i) => { const b = cuts()[i + 1], last = i === cuts().length - 2, u = k === "far" ? "km" : "m"; return last ? `over ${a} ${u}` : i ? `${a}–${b} ${u}` : `under ${b} ${u}`; });
  const p = plot(box, alt, (W) => { const names = cuts().slice(0, -1).map((a) => `${k} ${a}`), L = 96, H = names.length * 44 + 44, all = names.flatMap((n) => Object.keys(WAYS).map((m) => per(m, n))), hi = Math.max(...all) * 1.18, lo = Math.min(0, ...all) * 1.25, X = (v) => L + ((v - lo) / (hi - lo)) * (W - L - 8); let s = text(0, 11, "ahead of a group without a map, nats in 100 years", "start"); names.forEach((n, i) => { const y = 24 + i * 44; s += text(L - 8, y + 20, labels()[i], "end"); Object.entries(WAYS).forEach(([m, [, c]], h) => { const v = per(m, n), a = Math.min(X(0), X(v)); s += `<rect x="${a.toFixed(1)}" y="${y + h * 17}" width="${Math.abs(X(v) - X(0)).toFixed(1)}" height="15" fill="var(--${c})" opacity="0.85"/>` + text(v < 0 ? X(0) + 4 : X(v) + 4, y + h * 17 + 12, num(v, 0), "start"); }); }); return [H, s + `<line x1="${X(0)}" x2="${X(0)}" y1="18" y2="${H - 16}" stroke="var(--ink)" stroke-width="1.4"/>`]; });
  const out = quiet(box); key(box, Object.values(WAYS).map(([w, c]) => [c, w, "band"])); const go = () => { p.redraw(); const a = T.field.all; say(out, `All ${count(a.years)} years: the field leads by `, [`${num(per("field", "all"), 0)} nats`], ` in 100 years, and the nearest station by ${num(per("nearest", "all"), 0)}. ${num(a.passed[0])} % of the years pass their 1-in-100 height.`); }; show();
}

// ---- which gauges it gets wrong
function wrong(box, alt) {
  const G = DATA.gauges, H1 = DATA.high, T = DATA.tests.field; let i = null, f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [0, 2000], [0, 1], { yticks: [0, 0.5, 1], digits: 1, xticks: [[0, "0"], [500, "500"], [1000, "1,000"], [1500, "1,500"], [2000, "2,000"]], x: "height of the gauge, m", y: "mean chance of a wetter day: 0.5 if the field is right" }); let s = f.s; for (let j = 0; j < G.high.length; j++) s += `<circle cx="${f.X(G.high[j]).toFixed(1)}" cy="${f.Y(G.off[j]).toFixed(1)}" r="${j === i ? 6 : 2.6}" fill="var(--${j === i ? "f1" : "f4"})" opacity="${j === i ? 1 : 0.45}"/>`; const means = DATA.means; s += line(path(means.map((q) => f.X(q[0])), means.map((q) => f.Y(q[1]))), "f1", 3); return [H, s]; });
  const out = quiet(box); key(box, [["f4", "a gauge", "dot"], ["f1", "mean of the gauges near that height"]]);
  const go = () => { p.redraw(); const n = `high ${H1.at(-2)}`; i === null ? say(out, `Above ${H1.at(-2)} m, `, [`${num(T[n].passed[1], 0)} %`], ` of the years pass a height that 10 % should. Point at a gauge.`) : say(out, [G.names[i]], `, ${G.high[i]} m: the middle of its wettest days is ${mm(G.middles[i])}.`); };
  hover(p.svg, (x, y) => { let b = 1e9; for (let j = 0; j < G.high.length; j++) { const d = Math.hypot(f.X(G.high[j]) - x, f.Y(G.off[j]) - y); if (d < b) { b = d; i = j; } } go(); }, () => {}); go();
}

const FIGURES = { places, wiggles, weights, field, lengths, tests, wrong };
