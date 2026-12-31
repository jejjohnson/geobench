// ---- tutorial 23.1: yearly maxima and thresholds on a cube
const DAYS = 27759, KINDS = { rain: { words: "Rain", unit: (v) => mm(v, 1), y: "rain of the day, mm" }, heat: { words: "Heat", unit: (v) => `${num(v, 1)} °C`, y: "highest temperature of the day, °C" } };
const yearOfDay = (n) => new Date(Date.UTC(1950, 0, 1) + n * 86400000).getUTCFullYear();

// ---- every day of a cell and the highest of each year: the standard plot of yearly maxima
function record(box, alt) {
  let i = 0, kind = "rain", f, year = 2000; const memo = {}; const a = choose(box, DATA.names.map((n, k) => [k, n]), 0, (k) => { i = +k; go(); }), b = choose(box, Object.entries(KINDS).map(([k, v]) => [k, v.words]), kind, (k) => { kind = k; go(); });
  const get = () => (memo[kind + i] ??= (() => { const v = kind === "rain" ? field(DATA.rain[i], 10, Uint16Array) : field(DATA.heat[i], 10), top = []; let y = 1950, best = 0; for (let n = 0; n < DAYS; n++) { const q = yearOfDay(n); if (q !== y) { top.push(best); y = q; best = n; } if (v[n] > v[best]) best = n; } top.push(best); return { v, top, peaks: unpack(DATA.peaks[i], Uint16Array) }; })());
  const p = plot(box, alt, (W) => {
    const { v, top, peaks } = get(), rain = kind === "rain", H = W < 480 ? 310 : 360, high = Math.max(...top.map((n) => v[n])), step = rain ? (high > 110 ? 50 : 20) : 10; f = frame(W, H, [1950, 2026], [0, high * 1.06], { yticks: range(0, Math.floor((high * 1.06) / step) * step, step), xticks: yearAxis(1950, 2026, W), x: "year", y: KINDS[kind].y });
    const x = (n) => f.X(1950 + n / 365.25); let d = ""; for (let n = 0; n < DAYS; n++) if (!rain || v[n] >= 1) d += `M${x(n).toFixed(1)} ${f.Y(v[n]).toFixed(1)}h0`; const now = top[year - 1950];
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="1.5" stroke-linecap="round" opacity="0.5"/>` + (rain ? `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.lines[i])}" y2="${f.Y(DATA.lines[i])}" stroke="var(--f1)" stroke-width="1.6" stroke-dasharray="5 3"/>` + Array.from(peaks, (n) => dot(x(n), f.Y(v[n]), "f1", 1.9)).join("") : "") + top.map((n) => dot(x(n), f.Y(v[n]), "ink", 3)).join("") + dot(x(now), f.Y(v[now]), "f4", 5.5)];
  });
  const keys = key(box, [["muted", "every day", "dot"], ["ink", "highest of the year", "dot"], ["f1", "peaks above the cell's threshold (rain)", "dot"]]), out = quiet(box);
  const go = () => { p.redraw(); const { v, top, peaks } = get(), n = top[year - 1950]; say(out, `${DATA.names[i]}, ${year}: `, [KINDS[kind].unit(v[n])], ` on ${dayOf(n)}.`, kind === "rain" ? ` ${count(peaks.length)} peaks above ${mm(DATA.lines[i], 1)} in 76 years.` : ""); };
  hover(p.svg, (x) => { year = clamp(Math.floor(f.back(x)), 1950, 2025); go(); }, () => {}); arrows(p.svg, (d) => { year = clamp(year + d, 1950, 2025); go(); }); a(); b();
}

// ---- the same numbers in two orders on the disk
function pieces(box, alt) {
  let way = "maps", ask = "place"; const P = DATA.pieces, [T, R, C] = P.whole;
  const touched = (spans, size) => new Set(spans.flatMap(([a, b]) => range(Math.floor(a / size), Math.floor(b / size), 1))).size;
  const count1 = (w, a) => { const [t, r, c] = P[w]; return a === "map" ? Math.ceil(R / r) * Math.ceil(C / c) : Math.ceil(T / t) * (a === "place" ? 1 : touched(P.rows, r) * touched(P.columns, c)); };
  const one = choose(box, [["maps", "A piece is a map"], ["years", "A piece is a year of a few cells"]], way, (k) => { way = k; go(); }), two = choose(box, [["map", "One map"], ["place", "One place, 50 years"], ["iberia", "Iberia, 50 years"]], ask, (k) => { ask = k; go(); });
  const p = plot(box, alt, (W) => {
    // a cube in perspective: time to the right, the map on the left face
    const H = 230, w = Math.min(W - 40, 470), ox = 14, oy = 62, h = 150, dx = 62, dy = -46, X = (t, d) => ox + t * (w - dx) + d * dx, Y = (r, d) => oy + r * h + d * dy, poly = (pts, colour, o, line = "rule") => `<path d="M${pts.map(([a, b]) => a.toFixed(1) + "," + b.toFixed(1)).join("L")}Z" fill="var(--${colour})" fill-opacity="${o}" stroke="var(--${line})" stroke-width="0.8"/>`;
    const slab = (t0, t1, r0, r1, d0, d1, colour, o) => poly([[X(t0, d0), Y(r0, d0)], [X(t1, d0), Y(r0, d0)], [X(t1, d0), Y(r1, d0)], [X(t0, d0), Y(r1, d0)]], colour, o) + poly([[X(t0, d0), Y(r0, d0)], [X(t1, d0), Y(r0, d0)], [X(t1, d1), Y(r0, d1)], [X(t0, d1), Y(r0, d1)]], colour, o) + poly([[X(t1, d0), Y(r0, d0)], [X(t1, d1), Y(r0, d1)], [X(t1, d1), Y(r1, d1)], [X(t1, d0), Y(r1, d0)]], colour, o);
    const nt = way === "maps" ? 26 : 4, nr = way === "maps" ? 1 : 6, nd = way === "maps" ? 1 : 4; let s = "";
    for (let d = nd - 1; d >= 0; d--) for (let r = nr - 1; r >= 0; r--) for (let t = 0; t < nt; t++) { const hit = (ask === "map" ? t === 0 : true) && (way === "maps" || ask === "map" || (ask === "place" ? r === 2 && d === 0 : r > 0 && r < 3 && d < 2)); s += slab(t / nt, (t + 1) / nt, r / nr, (r + 1) / nr, d / nd, (d + 1) / nd, hit ? "f1" : "panel", hit ? 0.75 : 0.9); }
    if (way === "maps" && ask !== "map") { const [a, b, c] = ask === "place" ? [2.3 / 6, 2.7 / 6, 0] : [1 / 6, 3 / 6, 0]; s += poly([[X(0, c), Y(a, c)], [X(1, c), Y(a, c)], [X(1, c), Y(b, c)], [X(0, c), Y(b, c)]], "f4", 0.55, "f4"); }
    return [H, s + text(ox, H - 2, "time: 50 years of hours →", "start") + text(ox, 11, "latitude and longitude ↗", "start")];
  });
  const out = quiet(box); key(box, [["f1", "pieces that must be read", "band"], ["f4", "the numbers that we want", "band"]]);
  const go = () => { p.redraw(); const [t, r, c] = P[way], n = count1(way, ask); say(out, [count(n)], ` ${n === 1 ? "piece" : "pieces"} must be read, each with ${count(t)} × ${r} × ${count(c)} numbers. `, `That's ${n * t * r * c * 4 > 1e12 ? num((n * t * r * c * 4) / 1e12, 1) + " TB" : count((n * t * r * c * 4) / 1e6) + " MB"} before compression.`); }; one(); two();
}

// ---- a storm, and the hour at which a day starts
function clock(box, alt) {
  let f; const R = DATA.storm.rain, best = (() => { let b = [0, 0]; for (let i = 0; i + 24 <= R.length; i++) { const s = R.slice(i, i + 24).reduce((a, v) => a + v, 0); if (s > b[1]) b = [i, s]; } return b; })();
  const tools = make("div", box, "tools"), l = slider(tools, "The day starts at", 0, 23, 1, 0, (v) => `${v} h`), sums = (h) => range(0, 4, 1).map((d) => [h + 24 * d, R.slice(h + 24 * d, h + 24 * d + 24)]).filter(([, q]) => q.length === 24).map(([a, q]) => [a, q.reduce((x, v) => x + v, 0)]);
  const p = plot(box, alt, (W) => { const H = 250, all = sums(l.value), top = all.reduce((a, b) => (b[1] > a[1] ? b : a)); f = frame(W, H, [0, R.length], [0, 14], { yticks: [0, 5, 10], xticks: range(0, 4, 1).map((d) => [24 * d + 12, `${18 + d} Oct`]), x: "October 1982, UTC", y: "rain of the hour, mm", top: 38 }); const w = f.X(1) - f.X(0);
    return [H, f.s + all.map(([a, s]) => `<rect x="${f.X(a).toFixed(1)}" y="${f.T}" width="${(24 * w - 1.5).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--${a === top[0] ? "f4" : "panel"})" opacity="${a === top[0] ? 0.2 : 0.8}"/>` + text(f.X(a + 12), f.T - 6, num(s, 0), "middle", a === top[0] ? "ink" : "")).join("") + R.map((v, i) => bars(f, f.X(i), Math.max(w - 0.6, 0.8), v, "f4")).join("") + `<path d="M${f.X(best[0])},${f.Y(13)}H${f.X(best[0] + 24)}" stroke="var(--f1)" stroke-width="3"/>`]; });
  key(box, [["f4", "the wettest day", "band"], ["f1", "the wettest 24 hours"]]); const out = quiet(box), go = () => { l.put(); p.redraw(); const top = Math.max(...sums(l.value).map((q) => q[1])); say(out, "The wettest day has ", [mm(top)], `, and the wettest 24 hours have ${mm(best[1])}. That's ${num(best[1] / top, 2)} times as much.`); }; l.input.oninput = go; go();
}

// ---- a value for each cell and year
function tops(box, alt) {
  let what = "rain", c, f; const T = { rain: field(DATA.tops.rain, 10, Uint16Array), heat: field(DATA.tops.heat, 10) }, S = unpack(DATA.season, Uint8Array), mean = (k) => (memo[k] ??= Float32Array.from({ length: NC }, (_, i) => { let s = 0; for (let n = 0; n < 76; n++) s += T[k][n * NC + i]; return s / 76; })), memo = {};
  const SCALE = { rain: ["15 mm", "90 mm", "wettest day of the year, mean of 76 years", inLogs(15, 90)], heat: ["24 °C", "44 °C", "hottest day of the year, mean of 76 years", onLine(24, 44)] }, autumn = (m) => Math.cos(((m - 9) * Math.PI) / 6);
  const show = choose(box, [["rain", "Wettest day"], ["heat", "Hottest day"], ["month", "Month of the wettest day"]], what, (k) => { what = k; go(); });
  const map = chart(box, alt, DATA.map, () => (what === "month" ? [-1, 1, "April", "October", "month in which the wettest day falls most often"] : [-1, 1, ...SCALE[what].slice(0, 3)]), (i) => (what === "month" ? autumn(S[i]) : SCALE[what][3](mean(what)[i])), (g) => ringed(g, c));
  const series = () => { const k = what === "heat" ? "heat" : "rain"; return [k, range(0, 75, 1).map((n) => T[k][n * NC + c])]; };
  const p = plot(box, "The 76 yearly maxima of the picked cell", (W) => { const [k, v] = series(), H = 190, low = k === "heat" ? Math.min(...v) - 1 : 0, high = Math.max(...v) * 1.04, step = k === "heat" ? 2 : high > 110 ? 50 : 20; f = frame(W, H, [1949, 2026], [low, high], { yticks: range(Math.ceil(low / step) * step, Math.floor(high / step) * step, step), xticks: yearAxis(1950, 2026, W), x: "year", y: KINDS[k].y }); return [H, f.s + line(path(v.map((_, n) => f.X(1950 + n)), v.map((q) => f.Y(q))), "rule", 1.2) + v.map((q, n) => dot(f.X(1950 + n), f.Y(q), "ink", 2.8)).join("")]; });
  const out = quiet(box), go = () => { map.redraw(); p.redraw(); const [k, v] = series(), n = v.indexOf(Math.max(...v)); say(out, `In ${map.named(c)} the mean of the 76 maxima is `, [KINDS[k].unit(mean(k)[c])], `, and the highest is ${KINDS[k].unit(v[n])}, in ${1950 + n}. The wettest day falls most often in ${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][S[c]]}.`); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.5, -0.5); show();
}

// ---- first the mean of a block and then its yearly maximum, or the other way round
function order(box, alt) {
  let i = 2, f; const B = DATA.blocks, km = (n) => `${n} × ${n}`;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-0.4, B.length - 0.6], [0.5, 1.02], { yticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], digits: 1, xticks: B.map((b, k) => [k, km(b.side)]), x: "cells in the block", y: "maximum of the mean / mean of the maxima" }); return [H, f.s + line(path(B.map((_, k) => f.X(k)), B.map((b) => f.Y(b.ratio[0]))), "f4", 2) + B.map((b, k) => `<path d="M${f.X(k).toFixed(1)},${f.Y(b.ratio[1]).toFixed(1)}V${f.Y(b.ratio[2]).toFixed(1)}" stroke="var(--f4)" stroke-width="${k === i ? 9 : 6}" opacity="0.35" stroke-linecap="round"/>` + dot(f.X(k), f.Y(b.ratio[0]), k === i ? "f1" : "f4", k === i ? 6 : 4.5)).join("")]; });
  key(box, [["f4", "the block in the middle, and 90 % of the blocks", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const b = B[i]; say(out, b.side === 1 ? "A block of one cell has nothing to average, so the order doesn't matter: " : `Blocks of ${km(b.side)} cells, about ${num(27.8 * b.side, 0)} km from south to north. If you average the map first, you keep `, [pc(b.ratio[0])], b.side === 1 ? "." : ` of the maximum that a cell has (${num(100 * b.ratio[1], 0)} to ${num(100 * b.ratio[2], 0)} %).`); }; hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, B.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B.length - 1); go(); }); go();
}

// ---- one line for all, or one for each cell
function lines(box, alt) {
  let k = "height", c; const D = Object.fromEntries(Object.entries(DATA.days).map(([q, v]) => [q, field(v, 100)])), L = { all: field(DATA.line.all, 10), wet: field(DATA.line.wet, 10) }, at = (i) => (k === "height" ? DATA.height : L[k === "wet" ? "wet" : "all"][i]);
  const show = choose(box, [["height", `${DATA.height} mm everywhere`], ["wet", "1 in 20 wet days"], ["all", "1 in 100 days"], ["events", "The same, as events"]], k, (v) => { k = v; go(); });
  const map = chart(box, alt, DATA.map, () => [-1, 1, "0.5 or fewer", "10 or more", k === "events" ? "events in a year" : "days above the line in a year"], (i) => clamp(inLogs(0.5, 10)(Math.max(D[k][i], 0.05)), -1, 1), (f) => ringed(f, c));
  const out = quiet(box), go = () => { map.redraw(); const all = Array.from(D[k]); say(out, `In ${map.named(c)}, `, [`${num(D[k][c], 1)} ${k === "events" ? "events" : "days"}`], ` a year are above ${mm(at(c), at(c) % 1 ? 1 : 0)}. Over the map it goes from ${num(Math.min(...all), 1)} to ${num(Math.max(...all), 1)}.`); }; map.onCell((i) => { c = i; go(); }); c = map.near(39.5, -0.5); show();
}

const FIGURES = { record, pieces, clock, tops, lines, order };
