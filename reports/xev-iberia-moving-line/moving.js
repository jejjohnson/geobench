// ---- a line that moves: a summer day above the line is f4, the line f1, the truth f2; the record has a row of days for each year
const FIRST = DATA.first, DAYS = DATA.days, NYEARS = DATA.nyears, HEAT = unpack(DATA.summers, Int16Array), heat = (n, d) => HEAT[n * DAYS + d] / 100, T0 = FIRST + 0.2, dayAt = (n, d) => T0 + n + (0.6 * d) / DAYS;
const ROW = unpack(DATA.row, Uint8Array), COL = unpack(DATA.column, Uint8Array), CELLS = ROW.length, ROWS = Math.max(...ROW) + 1, COLS = Math.max(...COL) + 1, [SOUTH, WEST] = DATA.corner, INDEX = new Int16Array(ROWS * COLS).fill(-1); ROW.forEach((r, c) => { INDEX[r * COLS + COL[c]] = c; });
const LINES = { constant: "One value", year: "The year", warmth: "The warmth" }, DECADES = Object.keys(DATA.lines.year.a_year), two = (v) => num(v, 2), signed = (v, d = 2) => (v < 0 ? "−" : "+") + num(Math.abs(v), d);
// the days of all summers as dots, those above a line in another colour
function cloud(f, lineOf) {
  let low = "", high = ""; for (let n = 0; n < NYEARS; n++) { const u = lineOf(n); for (let d = 0; d < DAYS; d++) { const v = heat(n, d); if (v < 27) continue; const at = `M${f.X(dayAt(n, d)).toFixed(1)} ${f.Y(v).toFixed(1)}h0`; if (v > u) high += at; else low += at; } }
  return `<path d="${low}" stroke="var(--muted)" stroke-width="1.6" stroke-linecap="round" opacity="0.3"/><path d="${high}" stroke="var(--f4)" stroke-width="2.8" stroke-linecap="round"/>`;
}
const summersFrame = (W, H) => frame(W, H, [FIRST, FIRST + NYEARS], [27, 47.5], { yticks: [30, 35, 40, 45], xticks: [1960, 1980, 2000, 2020].map((v) => [v, String(v)]), x: "year", y: "highest temperature of each summer day, °C" });

// ---- the record with a line, and how many days pass it in each decade
function record(box, alt) {
  let k = "constant", at = DECADES.length - 1, f; const show = choose(box, Object.entries(LINES), k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const H = 280, g = summersFrame(W, H), u = DATA.lines[k].line; return [H, g.s + cloud(g, (n) => u[n]) + line(path(u.map((_, n) => g.X(FIRST + n + 0.5)), u.map(g.Y)), "f1", 2.6)]; });
  const bars = plot(box, "Days above the line in a summer, for each decade", (W) => {
    const H = 170; f = frame(W, H, [-0.5, DECADES.length - 0.5], [0, 14], { yticks: [0, 5, 10], xticks: DECADES.map((d, i) => [i, W < 480 ? `’${d.slice(2)}s` : `${d}s`]), x: "decade", y: "days above the line in a summer" }); const w = 0.62 * (f.X(1) - f.X(0)); let s = f.s;
    DECADES.forEach((d, i) => { const v = DATA.lines[k].a_year[d]; s += `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="2" fill="var(--f4)" opacity="${i === at ? 1 : 0.6}"/>`; });
    return [H, s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.expected)}" y2="${f.Y(DATA.expected)}" stroke="var(--ink)" stroke-width="1.4" stroke-dasharray="4 4"/>`];
  });
  const out = quiet(box); key(box, [["f4", "above the line", "dot"], ["f1", "the line"], ["ink", `${num(DATA.expected, 1)} days, one in twenty`]]);
  const go = () => { p.redraw(); bars.redraw(); const u = DATA.lines[k].line; say(out, `The line knows ${k === "constant" ? "nothing" : k === "year" ? "the year" : "how warm the peninsula is"}. It goes from `, [`${num(u[0], 1)} °C`], ` in ${FIRST} to `, [`${num(u.at(-1), 1)} °C`], ` in ${FIRST + NYEARS - 1}. In the ${DECADES[at]}s a summer has `, [`${num(DATA.lines[k].a_year[DECADES[at]], 1)} days`], " above it."); };
  hover(bars.svg, (x) => { at = clamp(Math.round(f.back(x)), 0, DECADES.length - 1); go(); }, () => {}); arrows(bars.svg, (d) => { at = clamp(at + d, 0, DECADES.length - 1); go(); }); show();
}

// ---- find the line by hand: the pinball loss of a height and a rise
function tilt(box, alt) {
  const tools = make("div", box, "tools"), share = slider(tools, "Share of days below", 0.5, 0.99, 0.01, DATA.start, two), high = slider(tools, "The line in the middle year, °C", 32, 44, 0.05, 38, two), rise = slider(tools, "Its rise in ten years, °C", -0.5, 1, 0.01, 0, two), mid = (NYEARS - 1) / 2; let u;
  const score = (a, b, t) => { let loss = 0, below = 0; for (let n = 0; n < NYEARS; n++) { const v = a + (b * (n - mid)) / 10; for (let d = 0; d < DAYS; d++) { const r = heat(n, d) - v; loss += r > 0 ? t * r : (t - 1) * r; if (r <= 0) below++; } } return [loss / (NYEARS * DAYS), below / (NYEARS * DAYS)]; };
  const height = (b, t) => { const r = new Float64Array(NYEARS * DAYS); for (let n = 0, i = 0; n < NYEARS; n++) for (let d = 0; d < DAYS; d++) r[i++] = heat(n, d) - (b * (n - mid)) / 10; r.sort(); return r[Math.ceil(t * r.length) - 1]; };
  const best = (t) => { let lo = -1, hi = 1.5; const of = (b) => score(height(b, t), b, t)[0]; for (let i = 0; i < 14; i++) { const a = lo + 0.382 * (hi - lo), c = lo + 0.618 * (hi - lo); if (of(a) < of(c)) hi = c; else lo = a; } const b = (lo + hi) / 2; return [height(b, t), b]; };
  button(spaced(box), "Find the best line", () => { const [a, b] = best(share.value); high.value = a; rise.value = b; go(); });
  const p = plot(box, alt, (W) => { const H = 280, g = summersFrame(W, H); return [H, g.s + cloud(g, u) + line(path(range(0, NYEARS - 1, 1).map((n) => g.X(FIRST + n + 0.5)), range(0, NYEARS - 1, 1).map((n) => g.Y(u(n)))), "f1", 2.6)]; });
  const out = quiet(box); key(box, [["f4", "above the line", "dot"], ["f1", "your line"]]); let known = {};
  const go = () => { [share, high, rise].forEach((s) => s.put()); const t = share.value, a = high.value, b = rise.value; u = (n) => a + (b * (n - mid)) / 10; p.redraw(); const [loss, below] = score(a, b, t); known[t] ??= score(...best(t), t)[0]; say(out, "The mean loss is ", [num(loss, 3)], `; the best line has ${num(known[t], 3)}. `, [`${num(100 * below, 0)} %`], " of the days are below your line."); };
  [share, high, rise].forEach((s) => { s.input.oninput = go; }); go();
}

// ---- which months have the days above the line
function season(box, alt) {
  const FORMS = { constant: "One value", year: "The year", season: "Date and warmth" }; let k = "constant", at = 6, f; const show = choose(box, Object.entries(FORMS), k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 240, m = DATA.months[k]; f = frame(W, H, [-0.5, 11.5], [0, 650], { yticks: [0, 200, 400, 600], xticks: MONTHS.map((q, i) => [i, W < 480 ? q[0] : q.slice(0, 3)]), x: "month", y: `days above the line in ${NYEARS} years` }); const w = 0.66 * (f.X(1) - f.X(0)); let s = f.s;
    m.forEach((v, i) => { s += `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" rx="2" fill="var(--f4)" opacity="${i === at ? 1 : 0.6}"/>`; }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); say(out, `${MONTHS[at]}: `, [`${DATA.months[k][at]} days`], " above the line."); };
  hover(p.svg, (x) => { at = clamp(Math.round(f.back(x)), 0, 11); go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + d, 0, 11); go(); }); show();
}

// ---- the rise of the line in every cell of Iberia
function map(box, alt) {
  const NAMES = { line: "Hot days", middle: "Ordinary days", more: "The difference" }, V = { line: unpack(DATA.map.line, Int16Array), middle: unpack(DATA.map.middle, Int16Array) }, of = (c, w) => (w === "more" ? V.line[c] - V.middle[c] : V[w][c]) / 1000; let k = "line", pick = INDEX[Math.round((DATA.cell[0] - SOUTH) * 4) * COLS + Math.round((DATA.cell[1] - WEST) * 4)];
  const mixed = (c, t) => `color-mix(in oklab, var(--${c}) ${Math.round(100 * clamp(t, 0, 1))}%, var(--panel))`, HIGH = { line: 0.9, middle: 0.9, more: 0.3 }, colour = (v) => mixed(v < 0 ? "f4" : "f1", Math.abs(v) / HIGH[k]), show = choose(box, Object.entries(NAMES), k, (v) => { k = v; go(); }), f = {};
  // drawn like the maps of the page on maxima in space
  const p = plot(box, alt, (W) => {
    const wide = Math.min(W, 520), w = wide / COLS, h = w / Math.cos((40 * Math.PI) / 180), T = 40, H = T + ROWS * h + 4; Object.assign(f, { w, h, T }); let s = text(0, 11, "rise in ten years, °C", "start");
    for (let i = 0; i < 40; i++) s += `<rect x="${(i * wide) / 80}" y="17" width="${wide / 80 + 0.5}" height="7" style="fill:${colour(((i - 19.5) / 19.5) * HIGH[k])}"/>`;
    s += text(0, 36, signed(-HIGH[k], 1), "start") + text(wide / 4, 36, "0") + text(wide / 2, 36, signed(HIGH[k], 1), "end");
    for (let c = 0; c < CELLS; c++) s += `<rect x="${(COL[c] * w).toFixed(1)}" y="${(T + (ROWS - ROW[c] - 1) * h).toFixed(1)}" width="${(w + 0.4).toFixed(1)}" height="${(h + 0.4).toFixed(1)}" shape-rendering="crispEdges" style="fill:${colour(of(c, k))}"/>`;
    const at = `cx="${((COL[pick] + 0.5) * w).toFixed(1)}" cy="${(T + (ROWS - ROW[pick] - 0.5) * h).toFixed(1)}" r="6" fill="none"`; return [H, s + `<circle ${at} stroke="var(--paper)" stroke-width="4.5"/><circle ${at} stroke="var(--ink)" stroke-width="2.2"/>`];
  });
  const out = quiet(box), go = () => { p.redraw(); say(out, `At ${num(SOUTH + ROW[pick] / 4, 1)}° N, ${num(Math.abs(WEST + COL[pick] / 4), 1)}° ${WEST + COL[pick] / 4 < 0 ? "W" : "E"} the line of the hot days rises by `, [`${signed(of(pick, "line"))} °C`], " in ten years, and the middle of the days by ", [`${signed(of(pick, "middle"))} °C`], ". Tap another cell."); };
  p.svg.style.cursor = "crosshair"; p.svg.style.touchAction = "manipulation";
  p.svg.addEventListener("click", (e) => { const r = p.svg.getBoundingClientRect(), col = Math.floor((e.clientX - r.left) / f.w), row = ROWS - 1 - Math.floor((e.clientY - r.top - f.T) / f.h), c = col >= 0 && col < COLS && row >= 0 && row < ROWS ? INDEX[row * COLS + col] : -1; if (c >= 0) { pick = c; go(); } }); show();
}

// ---- simulated climates whose level is known
function known(box, alt) {
  const CASES = { straight: "Warming all the time", late: "Warming since 1975", none: "No warming" }, WAYS = { constant: "one value", year: "the year", warmth: "the warmth" }; let k = "straight", at = 0, f, names = []; const show = choose(box, Object.entries(CASES), k, (v) => { k = v; at = 0; go(); });
  const p = plot(box, alt, (W) => {
    names = Object.keys(WAYS).filter((w) => DATA.known[`${k}, ${w}`]); const B = 44, H = 24 + 3 * B + 34, X = (v) => 112 + ((v - 45) / 3) * (W - 112 - 14); f = { B }; let s = ""; for (const v of [45, 46, 47, 48]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="16" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 18, String(v)); s += text(X(46.5), H - 2, "100-year level of today, °C") + `<line x1="${X(DATA.truth)}" x2="${X(DATA.truth)}" y1="16" y2="${H - 34}" stroke="var(--f2)" stroke-width="2" stroke-dasharray="4 4"/>`;
    names.forEach((n, i) => { const o = DATA.known[`${k}, ${n}`], y = 24 + i * B + B / 2 - 6; s += text(104, y + 4, WAYS[n], "end") + `<line x1="${X(o.spread[0])}" x2="${X(o.spread[1])}" y1="${y}" y2="${y}" stroke="var(--f4)" stroke-width="${i === at ? 9 : 6}" stroke-linecap="round" opacity="0.35"/>` + dot(X(o.mean), y, "f4", 6); }); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "mean estimate, and nine of ten records", "dot"], ["f2", "the truth"]]);
  const go = () => { p.redraw(); const o = DATA.known[`${k}, ${names[at]}`]; say(out, `A line that knows ${names[at] === "constant" ? "nothing" : WAYS[names[at]]}: `, [`${num(o.mean, 1)} °C`], ` on average, and the truth is ${num(DATA.truth, 1)} °C. Its 90 % range holds the truth in `, [`${num(100 * o.inside, 0)} %`], " of the records."); };
  p.svg.addEventListener("pointermove", (e) => { at = clamp(Math.floor((e.clientY - p.svg.getBoundingClientRect().top - 24) / f.B), 0, names.length - 1); go(); }); arrows(p.svg, (d) => { at = clamp(at + d, 0, names.length - 1); go(); }); show();
}

const FIGURES = { record, tilt, season, map, known };
