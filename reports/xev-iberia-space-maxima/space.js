// ---- yearly maxima on a map of Iberia: temperatures in °C, cells of 0.25°, rows from south to north
const FIRST = DATA.first, LAST = DATA.last, YEARS = LAST - FIRST + 1, ROW = unpack(DATA.row, Uint8Array), COL = unpack(DATA.column, Uint8Array), CELLS = ROW.length, TOPS = unpack(DATA.maxima, Int16Array), LAWS = unpack(DATA.laws, Float32Array);
const ROWS = Math.max(...ROW) + 1, COLS = Math.max(...COL) + 1, [SOUTH, WEST] = DATA.corner, top = (n, c) => TOPS[n * CELLS + c] / 100, INDEX = new Int16Array(ROWS * COLS).fill(-1); ROW.forEach((r, c) => { INDEX[r * COLS + COL[c]] = c; });
const latOf = (c) => SOUTH + ROW[c] / 4, lonOf = (c) => WEST + COL[c] / 4, KM = 111.2, cellAt = (lat, lon) => INDEX[Math.round((lat - SOUTH) * 4) * COLS + Math.round((lon - WEST) * 4)];
const PLACES = { seville: ["Seville", "f1"], granada: ["Granada", "f2"], madrid: ["Madrid", "f4"], bilbao: ["Bilbao", "f3"] }, NEAR = Object.fromEntries(Object.entries(DATA.places).map(([k, p]) => [k, cellAt(...p)]));
const apart = (a, b) => Math.hypot(KM * (latOf(a) - latOf(b)), KM * Math.cos((Math.PI * (latOf(a) + latOf(b))) / 360) * (lonOf(a) - lonOf(b)));
const whereIs = (c) => { const [k, d] = Object.keys(PLACES).map((k) => [k, apart(c, NEAR[k])]).sort((a, b) => a[1] - b[1])[0]; return d < 1 ? `the cell of ${PLACES[k][0]}` : `${num(latOf(c), 1)}° N, ${num(Math.abs(lonOf(c)), 1)}° ${lonOf(c) < 0 ? "W" : "E"}`; };
const median = (list) => { const s = Float64Array.from(list).sort(), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
const tint = (t) => `color-mix(in oklab, var(--f1) ${Math.round(100 * clamp(t, 0, 1))}%, var(--panel))`;
// a map: `shade(c)` is a cell's colour from 0 to 1, `over(f)` what is drawn on top; the scale has its two ends and a name
function atlas(parent, alt, [low, high, name], shade, over) {
  const f = {}, p = plot(parent, alt, (W) => {
    const wide = Math.min(W, 520), w = wide / COLS, h = w / Math.cos((40 * Math.PI) / 180), T = 40, H = T + ROWS * h + 4; Object.assign(f, { w, h, X: (col) => col * w, Y: (row) => T + (ROWS - row) * h });
    let s = text(0, 11, name, "start"); for (let i = 0; i < 40; i++) s += `<rect x="${(i * wide) / 80}" y="17" width="${wide / 80 + 0.5}" height="7" style="fill:${tint(i / 39)}"/>`; s += text(0, 36, low, "start") + text(wide / 2, 36, high, "end");
    for (let c = 0; c < CELLS; c++) s += `<rect x="${f.X(COL[c]).toFixed(1)}" y="${f.Y(ROW[c] + 1).toFixed(1)}" width="${(w + 0.4).toFixed(1)}" height="${(h + 0.4).toFixed(1)}" shape-rendering="crispEdges" style="fill:${tint(shade(c))}"/>`;
    return [H, s + over(f)];
  });
  const cell = (x, y) => { const col = Math.floor(x / f.w), row = ROWS - 1 - Math.floor((y - f.Y(ROWS)) / f.h); return col >= 0 && col < COLS && row >= 0 && row < ROWS ? INDEX[row * COLS + col] : -1; };
  p.svg.style.cursor = "crosshair"; return { ...p, f, onCell: (act) => { p.svg.style.touchAction = "manipulation"; p.svg.addEventListener("click", (e) => { const c = cell(...at(p.svg, e)); if (c >= 0) act(c); }); } };
}
const ring = (f, c, colour = "ink", r = 6) => `<circle cx="${(f.X(COL[c]) + f.w / 2).toFixed(1)}" cy="${(f.Y(ROW[c]) - f.h / 2).toFixed(1)}" r="${r}" fill="none" stroke="var(--paper)" stroke-width="4.5"/><circle cx="${(f.X(COL[c]) + f.w / 2).toFixed(1)}" cy="${(f.Y(ROW[c]) - f.h / 2).toFixed(1)}" r="${r}" fill="none" stroke="var(--${colour})" stroke-width="2.2"/>`;
const square = (f, r0, c0, side, colour = "ink") => { const a = clamp(c0, 0, COLS), b = clamp(c0 + side, 0, COLS), d = clamp(r0, 0, ROWS), e = clamp(r0 + side, 0, ROWS); return `<rect x="${f.X(a).toFixed(1)}" y="${f.Y(e).toFixed(1)}" width="${(f.X(b) - f.X(a)).toFixed(1)}" height="${(f.Y(d) - f.Y(e)).toFixed(1)}" fill="none" stroke="var(--${colour})" stroke-width="2"/>`; };
const RANGE = [30, 46], warm = (v) => (v - RANGE[0]) / (RANGE[1] - RANGE[0]), WARM = (words) => [`${RANGE[0]} °C or less`, `${RANGE[1]} °C`, words];

// ---- the record: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`) for the hottest cell, and the map of a year
function record(box, alt) {
  const HIGHS = unpack(DATA.everywhere, Int16Array), DAY = 86400000, begins = (y) => Date.UTC(y, 0, 1), when = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); };
  const at = Array.from(HIGHS, (_, i) => when(begins(FIRST) + i * DAY)), dayOf = Array(YEARS).fill(-1), best = Array.from({ length: YEARS }, (_, n) => { let c = 0; for (let k = 1; k < CELLS; k++) if (top(n, k) > top(n, c)) c = k; return c; });
  HIGHS.forEach((v, i) => { const n = Math.floor(at[i]) - FIRST; if (dayOf[n] < 0 || v > HIGHS[dayOf[n]]) dayOf[n] = i; }); let year = 2003, f; const START = FIRST - 0.5, END = LAST + 1.5;
  const marked = () => `<rect x="${f.X(year).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f1)" opacity="0.2"/>` + dot(f.X(at[dayOf[year - FIRST]]), f.Y(top(year - FIRST, best[year - FIRST])), "f1", 5);
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 280 : 320; f = frame(W, H, [START, END], [0, 50], { yticks: [0, 10, 20, 30, 40], xticks: decades(START, END, W), x: "year", y: "hottest cell of the day, °C" }); let d = "";
    HIGHS.forEach((v, i) => { d += `M${f.X(at[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; });
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + dayOf.map((i, n) => dot(f.X(at[i]), f.Y(top(n, best[n])))).join("") + `<g class="now">${marked()}</g>`];
  });
  key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year, anywhere", "dot"]]); const map = atlas(box, "The highest temperature of the chosen year in each cell", WARM("highest of the year in each cell"), (c) => warm(top(year - FIRST, c)), (g) => ring(g, best[year - FIRST])), out = quiet(box);
  const go = () => { const g = p.svg.querySelector(".now"), n = year - FIRST, c = best[n], d = new Date(begins(FIRST) + dayOf[n] * DAY); if (g) g.innerHTML = marked(); map.redraw(); say(out, `${year}: `, [degrees(top(n, c))], ` at ${whereIs(c)} (the ring), on ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}. The coolest cell had ${degrees(Math.min(...range(0, CELLS - 1, 1).map((k) => top(n, k))))} as its highest of the year.`); };
  const move = (y) => { const next = clamp(y, FIRST, LAST); if (next !== year) { year = next; go(); } }; hover(p.svg, (x) => move(Math.floor(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- blocks of cells: the typical year of a block, with borders or with a window that slides
function blocks(box, alt) {
  let how = "fixed", pick = NEAR.granada, values, lay = () => [0, 0]; const show = choose(box, [["fixed", "Blocks with borders"], ["slide", "Sliding window"]], how, (k) => { how = k; go(); }), tools = make("div", box, "tools"), side = slider(tools, "Side of a block", 1, 13, 2, 5, (v) => `${v} ${v === 1 ? "cell" : "cells"}, about ${count((v * KM) / 4)} km`), shift = slider(tools, "Move the borders by", 0, 4, 1, 0, (v) => `${v} ${v === 1 ? "cell" : "cells"}`);
  const typical = (r0, c0, s) => { const mine = []; for (let r = Math.max(0, r0); r < Math.min(ROWS, r0 + s); r++) for (let c = Math.max(0, c0); c < Math.min(COLS, c0 + s); c++) if (INDEX[r * COLS + c] >= 0) mine.push(INDEX[r * COLS + c]); const tops = new Float64Array(YEARS); for (let n = 0; n < YEARS; n++) for (const c of mine) if (top(n, c) > tops[n]) tops[n] = top(n, c); return median(tops); };
  const work = () => { const s = side.value, by = shift.value, start = (v) => Math.floor((v - by) / s) * s + by, done = new Map(); lay = how === "fixed" ? (c) => [start(ROW[c]), start(COL[c])] : (c) => [ROW[c] - (s >> 1), COL[c] - (s >> 1)]; values = Float32Array.from(ROW, (_, c) => { const [a, b] = lay(c), k = a * 100 + b; if (!done.has(k)) done.set(k, typical(a, b, s)); return done.get(k); }); };
  work(); const map = atlas(box, alt, WARM("typical year of the block: every second year is hotter"), (c) => warm(values[c]), (f) => square(f, ...lay(pick), side.value) + ring(f, pick, "ink", 4)), out = quiet(box);
  const go = () => { shift.input.max = side.value - 1; if (shift.value >= side.value) shift.value = side.value - 1; shift.input.disabled = how !== "fixed" || side.value === 1; side.put(); shift.put(); work(); map.redraw(); say(out, `For ${whereIs(pick)}, the hottest day in its ${how === "fixed" ? "block" : "window"} passes `, [degrees(values[pick])], ` in every second year. In the cell alone it's ${degrees(typical(ROW[pick], COL[pick], 1))}. Tap another cell to read it.`); };
  side.input.oninput = shift.input.oninput = go; map.onCell((c) => { pick = c; go(); }); show();
}

// ---- the level against the size of the block
function size(box, alt) {
  let what = "level", i = 2, f; const SIDES = DATA.sides, show = choose(box, [["level", `${DATA.period}-year level`], ["typical", "The typical year"]], what, (k) => { what = k; go(); }), NAMES = Object.entries(PLACES);
  const p = plot(box, alt, (W) => {
    const H = 330, tall = what === "level"; f = frame(W, H, [-0.5, SIDES.length - 0.5], tall ? [40, 49.2] : [35, 43.5], { yticks: tall ? [40, 42, 44, 46, 48] : [36, 38, 40, 42], xticks: SIDES.map((v, j) => [j, count((v * KM) / 4)]), x: "side of the block, km", y: "hottest day of the year in the block, °C" });
    let s = `<rect x="${f.X(i - 0.5).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)"/>` + f.s;
    NAMES.forEach(([k, [, c]], j) => { const rows = DATA.sizes[k].map((r) => r[what]), x = (n) => f.X(n + 0.13 * (j - 1.5)); s += line(path(rows.map((_, n) => x(n)), rows.map((r) => f.Y(r[0]))), c, 1.4, 'opacity="0.6"') + rows.map((r, n) => `<line x1="${x(n).toFixed(1)}" x2="${x(n).toFixed(1)}" y1="${f.Y(r[1]).toFixed(1)}" y2="${f.Y(r[2]).toFixed(1)}" stroke="var(--${c})" stroke-width="3" opacity="0.5"/>` + dot(x(n), f.Y(r[0]), c, 3.8)).join(""); });
    return [H, s];
  });
  const out = quiet(box); key(box, NAMES.map(([, [name, c]]) => [c, `round ${name}`, "dot"]));
  const go = () => { p.redraw(); say(out, `${SIDES[i] === 1 ? "One cell" : `${SIDES[i]} × ${SIDES[i]} cells`}: `, ...NAMES.flatMap(([k, [name]], j) => [`${j ? ", " : ""}${name} `, [degrees(DATA.sizes[k][i][what][0])]]), "."); };
  hover(p.svg, (x) => { const j = clamp(Math.round(f.back(x)), 0, SIDES.length - 1); if (j !== i) { i = j; go(); } }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, SIDES.length - 1); go(); }); show();
}

// ---- which places have their extreme years together: χ = 2 − θ of two cells, from the ranks of the years
function neighbours(box, alt) {
  const RARE = new Float32Array(YEARS * CELLS); for (let c = 0; c < CELLS; c++) { const order = Array.from({ length: YEARS }, (_, n) => n).sort((a, b) => TOPS[a * CELLS + c] - TOPS[b * CELLS + c] || a - b); let mean = 0; order.forEach((n, r) => { const e = -Math.log((r + 0.5) / YEARS); RARE[n * CELLS + c] = e; mean += e / YEARS; }); for (let n = 0; n < YEARS; n++) RARE[n * CELLS + c] /= mean; }
  let from = NEAR.seville, chi; const work = () => { chi = Float32Array.from({ length: CELLS }, (_, c) => { let s = 0; for (let n = 0; n < YEARS; n++) s += Math.min(RARE[n * CELLS + c], RARE[n * CELLS + from]); return clamp(2 - YEARS / s, 0, 1); }); }; work();
  const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; const all = Object.entries(PLACES).map(([k, [name]]) => [k, button(g, name, () => { from = NEAR[k]; go(); })]);
  const map = atlas(box, alt, ["0, never", "1, always", "extreme in the same years as the ring"], (c) => chi[c], (f) => ring(f, from)), p = plot(box, "The same number against the distance: it falls from 1 to about 0.4 over a few hundred kilometres", (W) => {
    const H = 210, f = frame(W, H, [0, 1000], [0, 1.02], { yticks: [0, 0.5, 1], digits: 1, xticks: [0, 200, 400, 600, 800].map((v) => [v, String(v)]), x: "distance, km", y: "extreme in the same years" }); let s = f.s; const bins = Array.from({ length: 20 }, () => []);
    for (let c = 0; c < CELLS; c++) { const d = apart(from, c); bins[Math.min(19, Math.floor(d / 50))].push(chi[c]); if (d < 1000) s += `<circle cx="${f.X(d).toFixed(1)}" cy="${f.Y(chi[c]).toFixed(1)}" r="1.5" fill="var(--muted)" opacity="0.5"/>`; }
    const kept = bins.map((b, j) => [50 * j + 25, b]).filter(([, b]) => b.length > 3); return [H, s + line(path(kept.map(([d]) => f.X(d)), kept.map(([, b]) => f.Y(median(b)))), "f1", 2.4)];
  }), out = quiet(box); key(box, [["muted", "each cell", "dot"], ["f1", "the middle one at that distance"]]);
  const go = () => { all.forEach(([k, b]) => b.setAttribute("aria-pressed", NEAR[k] === from)); work(); map.redraw(); p.redraw(); const near = (a, b) => median(Array.from(chi).filter((_, c) => { const d = apart(from, c); return d >= a && d < b; })); say(out, `From ${whereIs(from)}: `, [num(near(75, 125), 2)], " at 100 km, ", [num(near(275, 325), 2)], " at 300 km, ", [num(near(475, 525), 2)], " at 500 km. Tap the map to start somewhere else."); };
  map.onCell((c) => { from = c; go(); }); go();
}

// ---- how much of Iberia passes its own level, year by year
function somewhere(box, alt) {
  let i = YEARS - 4, f; const tools = make("div", box, "tools"), wait = slider(tools, "Each cell's own level, once in", 2, 100, 1, 10, (v) => `${v} years`); let share;
  const work = () => { const L = Array.from({ length: CELLS }, (_, c) => levelOf(wait.value, LAWS[3 * c], LAWS[3 * c + 1], LAWS[3 * c + 2])); share = Array.from({ length: YEARS }, (_, n) => { let k = 0; for (let c = 0; c < CELLS; c++) k += top(n, c) > L[c]; return k / CELLS; }); }; work();
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [FIRST - 0.5, LAST + 0.5], [0, 1.06], { yticks: [0, 0.5, 1], digits: 1, xticks: decades(FIRST, LAST, W), x: "year", y: "share of Iberia above its own level" }); let s = f.s; const w = f.X(0.8) - f.X(0); share.forEach((v, n) => { const y = Math.min(f.Y(v), f.Y(0) - (v ? 2.5 : 0)); s += `<rect x="${(f.X(FIRST + n) - w / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - y).toFixed(1)}" fill="var(--f1)" opacity="${n === i ? 1 : 0.6}"/>`; }); return [H, s]; });
  const out = quiet(box), go = () => { wait.put(); work(); p.redraw(); const hit = share.filter((v) => v > 0).length; say(out, "Somewhere in Iberia it happened in ", [`${hit} of ${YEARS} years`], `. For one cell we expect ${num(YEARS / wait.value, YEARS / wait.value < 10 ? 1 : 0)}. In ${FIRST + i} it was `, [`${num(100 * share[i], share[i] && share[i] < 0.01 ? 1 : 0)} %`], " of the cells."); };
  wait.input.oninput = go; const move = (n) => { n = clamp(n, 0, YEARS - 1); if (n !== i) { i = n; go(); } }; hover(p.svg, (x) => move(Math.round(f.back(x)) - FIRST), () => {}); arrows(p.svg, (d) => move(i + d)); go();
}

// ---- a window of a year that slides over the days of one cell
function windows(box, alt) {
  const { start, window: SPAN, days } = DATA.slide, V = unpack(days, Int16Array), N = V.length, T0 = Date.parse(start), DAY = 86400000, name = (i) => { const d = new Date(T0 + i * DAY); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; };
  const best = Array.from({ length: N - SPAN + 1 }, (_, s) => { let b = s; for (let i = s; i < s + SPAN; i++) if (V[i] > V[b]) b = i; return b; }), tools = make("div", box, "tools"), from = slider(tools, "The window starts on", 0, N - SPAN, 1, 900, (v) => name(v)), januaries = []; for (let i = 0; i < N; i++) { const d = new Date(T0 + i * DAY); if (d.getUTCMonth() === 0 && d.getUTCDate() === 1) januaries.push([i, d.getUTCFullYear()]); }
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [0, N], [5, 49], { yticks: [10, 20, 30, 40], xticks: januaries.map(([i, y]) => [i + 182, String(y)]), x: "year", y: "highest temperature of the day, °C" }), s = from.value; let d = ""; V.forEach((v, i) => { d += `M${f.X(i).toFixed(1)} ${f.Y(v / 100).toFixed(1)}h0`; });
    const seen = [...new Set(best.slice(0, s + 1))];
    return [H, `<rect x="${f.X(s).toFixed(1)}" y="${f.T}" width="${(f.X(SPAN) - f.X(0)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f4)" opacity="0.15"/>` + f.s + januaries.map(([i]) => `<line x1="${f.X(i).toFixed(1)}" x2="${f.X(i).toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`).join("") + `<path d="${d}" stroke="var(--muted)" stroke-width="1.8" stroke-linecap="round" opacity="0.55"/>` + line(path(range(0, s, 1).map((k) => f.X(k + SPAN)), best.slice(0, s + 1).map((b) => f.Y(V[b] / 100))), "f4", 2.2) + seen.map((b) => dot(f.X(b), f.Y(V[b] / 100), "ink", 3.4)).join("") + dot(f.X(best[s]), f.Y(V[best[s]] / 100), "f1", 5)];
  });
  const out = quiet(box); key(box, [["muted", "every day", "dot"], ["f4", "the window", "band"], ["f4", "its maximum, at its last day"], ["f1", "the day it comes from", "dot"], ["ink", "days found so far", "dot"]]);
  const go = () => { from.put(); p.redraw(); const s = from.value, b = best[s], found = new Set(best.slice(0, s + 1)).size; say(out, "This window's maximum is ", [degrees(V[b] / 100)], `, on ${name(b)}. So far: ${count(s + 1)} ${s ? "windows" : "window"}, `, [`${found} ${found === 1 ? "day" : "different days"}`], "."); };
  from.input.oninput = go; go();
}

const FIGURES = { record, blocks, size, neighbours, somewhere, windows };
