// ---- tutorial 10.4: a climate that all stations share, and what each one does by itself
const Y = DATA.y, NAMES = DATA.names, FIRST = DATA.first, YEARS = range(FIRST, FIRST + Y[0].length - 1, 1), LAST = YEARS.at(-1), S = NAMES.length, HIDE = DATA.hidden_from, one = (name) => Math.max(0, NAMES.indexOf(name));
const BASE = Y.map((r) => { const v = r.filter((x) => x !== null); return v.reduce((a, b) => a + b, 0) / v.length; });
const axes = (W, H, y, words, step = 2) => frame(W, H, [FIRST - 1, LAST + 1], y, { yticks: range(Math.ceil(y[0] / step) * step, y[1], step), xticks: yearAxis(FIRST, LAST, W), x: "year", y: words });
const tops = (f, s, open = () => false) => YEARS.map((t, i) => (Y[s][i] === null ? "" : open(t) ? `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(Y[s][i]).toFixed(1)}" r="3.4" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>` : dot(f.X(t), f.Y(Y[s][i]), "ink", 3))).join("");
const reach = (s, ...rows) => { const all = [...Y[s].filter((v) => v !== null), ...rows.flat(2)]; return [Math.floor(Math.min(...all)) - 1, Math.ceil(Math.max(...all)) + 1]; };
const PICKS = ["Seville", "Tortosa", "Barcelona", "Madrid", "Alicante", "Burgos"];

// ---- all stations on top of each other
function together(box, alt) {
  let what = "climate", year = 2003, f; const show = choose(box, [["climate", "The climate"], ["summers", "and the weather of each summer"]], what, (v) => { what = v; go(); }), sum = (i) => DATA.region[i][0] + DATA.summers[i][0];
  const p = plot(box, alt, (W) => {
    const H = 360; f = axes(W, H, [-7, 7], "°C from each station's own mean");
    const rows = Y.map((r, s) => { let d = "", pen = false; r.forEach((v, i) => { if (v === null) { pen = false; return; } d += `${pen ? "L" : "M"}${f.X(YEARS[i]).toFixed(1)},${f.Y(v - BASE[s]).toFixed(1)}`; pen = true; }); return `<path d="${d}" fill="none" stroke="var(--muted)" stroke-width="0.7" opacity="0.45"/>`; }).join("");
    return [H, f.s + inBox("to", f, W, H, rows + (what === "summers" ? line(path(YEARS.map(f.X), YEARS.map((_, i) => f.Y(sum(i)))), "f1", 2) : "") + band(f, YEARS, DATA.region, "f4", 0.35) + middle(f, YEARS, DATA.region, "f4", 2.6)) + upright(f, H, f.X(year), "muted")];
  });
  const out = quiet(box); key(box, [["muted", `${S} stations`], ["f4", "the climate they share, 90 %", "band"], ["f1", "climate and weather of the summer"]]);
  const go = () => { p.redraw(); const i = year - FIRST, r = DATA.region[i], w = DATA.summers[i], n = Y.map((q, s) => (q[i] === null ? null : q[i] - BASE[s])).filter((v) => v !== null); say(out, `${year}: ${n.filter((v) => v > 0).length} of ${n.length} stations had a hottest day above their mean. The climate was at `, [`${signed(r[0])} °C`], `, and the summer added `, [`${signed(w[0])} °C`], ` (${both(w)}).`); };
  const move = (v) => { year = clamp(v, FIRST, LAST); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

// ---- one maximum, taken apart
function parts(box, alt) {
  let s = 0; const show = choose(box, PICKS.map((n) => [n, n]), "Seville", (n) => { s = one(n); go(); }), tools = make("div", box, "tools"), l = slider(tools, "Year", FIRST, LAST, 1, 1995, (v) => String(v));
  const steps = () => { const i = l.value - FIRST, mean = DATA.both.place[s].reduce((a, q) => a + q[0], 0) / YEARS.length, own = DATA.both.place[s][i][0] - mean - DATA.region[i][0], y = Y[s][i], a = [["climate", DATA.region[i][0], "f4"], ["own drift", own, "f3"], ["weather", DATA.summers[i][0], "f1"]]; const now = mean + a.reduce((q, v) => q + v[1], 0); if (y !== null) a.push(["luck", y - now, "f2"]); return { mean, a, y }; };
  const p = plot(box, alt, (W) => {
    const H = 300, { mean, a, y } = steps(), f = frame(W, H, [0, 5], [BASE[s] - 6, BASE[s] + 7], { yticks: range(Math.ceil((BASE[s] - 6) / 2) * 2, BASE[s] + 7, 2), xticks: [], x: " ", y: "°C" }), w = (f.X(1) - f.X(0)) * 0.62; let at = mean, d = `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(mean)}" y2="${f.Y(mean)}" stroke="var(--ink)" stroke-dasharray="4 3"/>`;
    a.forEach(([words, v, colour], k) => { const x = f.X(k + 0.55), to = at + v, top = Math.min(f.Y(at), f.Y(to)), high = Math.max(2, Math.abs(f.Y(at) - f.Y(to))); d += `<rect x="${(x - w / 2).toFixed(1)}" y="${top.toFixed(1)}" width="${w.toFixed(1)}" height="${high.toFixed(1)}" fill="var(--${colour})" opacity="0.8"/><line x1="${(x - w / 2).toFixed(1)}" x2="${(f.X(k + 1.55) + w / 2).toFixed(1)}" y1="${f.Y(to).toFixed(1)}" y2="${f.Y(to).toFixed(1)}" stroke="var(--muted)" stroke-width="1"/>` + text(x, v < 0 ? top + high + 14 : top - 6, signed(v)); d += text(x, H - 22, words); at = to; });
    if (y !== null) d += dot(f.X(4.55), f.Y(y), "ink", 6) + text(f.X(4.55), f.Y(y) - 11, num(y)); return [H + 6, f.s.replace(/<text[^>]*> <\/text>/, "") + d];
  });
  const out = quiet(box); key(box, [["ink", "the station's location, mean of all years (dashed)"], ["ink", "hottest day of that year", "dot"]]); const go = () => { l.put(); p.redraw(); const { mean, a, y } = steps(); y === null ? say(out, `${NAMES[s]} has no complete summer in ${l.value}. The others still say where its location was: `, [degrees(mean + a[0][1] + a[1][1])], ".") : say(out, `${NAMES[s]} had ${degrees(y)} in ${l.value}. Without the weather and the luck, its location is `, [degrees(mean + a[0][1] + a[1][1])], "."); };
  l.input.oninput = go; show();
}

// ---- how many stations are hotter than expected?
function hot(box, alt) {
  const R = DATA.hot, C = [["climate", "f4"], ["weather of the summer", "f1"], ["their own drift", "f3"]], tools = make("div", box, "tools"), l = slider(tools, "Stations that are hotter", 1, S, 1, 1, (v) => `${v} of ${S}`);
  const p = plot(box, alt, (W) => {
    const H = 290, f = frame(W, H, [0.5, S + 0.5], [0, DATA.hotter + 0.2], { yticks: [0, 1, 2, 3], xticks: [1, 10, 20, 30, 40].map((v) => [v, String(v)]), x: `stations that are ${num(DATA.hotter, 0)} °C hotter than expected`, y: "°C that the model believes" }), w = (f.X(2) - f.X(1)) * 0.82; let d = "";
    R.forEach((q, k) => { let at = 0; C.forEach(([, colour], j) => { const v = Math.max(0, q[j]); d += `<rect x="${(f.X(k + 1) - w / 2).toFixed(1)}" y="${f.Y(at + v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(at) - f.Y(at + v)).toFixed(1)}" fill="var(--${colour})" opacity="${k + 1 === l.value ? 1 : 0.42}"/>`; at += v; }); });
    return [H, f.s + d + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.hotter)}" y2="${f.Y(DATA.hotter)}" stroke="var(--ink)" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box); key(box, [...C.map(([w, c]) => [c, w, "band"]), ["ink", "what came (dashed)"]]);
  const go = () => { l.put(); p.redraw(); const q = R[l.value - 1]; say(out, l.value === 1 ? "One station" : `${l.value} stations`, `: the climate moves by `, [`${num(q[0], 2)} °C`], `, the weather takes ${num(q[1], 2)} °C, and ${num(q[2], 2)} °C stay with the station${l.value > 1 ? "s" : ""}. The rest is luck.`); };
  l.input.oninput = go; go();
}

// ---- the map, and the station below it
function map(box, alt) {
  let s = one("Tortosa"), what = "place", f; const M = DATA.map, G = DATA.gone, most = Math.max(...G.map((q) => Math.abs(q[0]))), corner = unpack(M.row, Uint8Array)[0] / 4 + M.corner[0], spot = (g, i) => [(((DATA.lon[i] - M.corner[1]) * 4 + 0.5) * g.w), g.y(0) - (DATA.lat[i] - corner) * 4 * g.h];
  const sure = (i) => G[i][1] > 0 || G[i][2] < 0;
  const p = chart(box, alt, M, () => [-1, 1, `${num(-most)} °C`, `+${num(most)} °C`, `more or less than the others since ${FIRST}`], () => 0, (g) => NAMES.map((_, i) => { const [x, y] = spot(g, i); return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${i === s ? 9 : 6}" style="fill:${twoWays(G[i][0] / most)}" stroke="var(--ink)" stroke-width="${i === s ? 2.6 : sure(i) ? 1.6 : 0.4}"/>`; }).join(""));
  const show = choose(box, [["place", "Location"], ["level", `${DATA.period}-year level`]], what, (v) => { what = v; go(); });
  const q = plot(box, `The hottest days of the station that is picked on the map, with two bands: with the other stations and alone`, (W) => { const a = DATA.alone[what][s], b = DATA.both[what][s], H = 290; f = axes(W, H, reach(s, a, b), "°C"); return [H, f.s + inBox("ma", f, W, H, band(f, YEARS, a, "f1", 0.22) + band(f, YEARS, b, "f4", 0.32) + tops(f, s) + middle(f, YEARS, a, "f1", 1.8) + middle(f, YEARS, b, "f4"))]; });
  const out = quiet(box); key(box, [["f4", "with the other stations, 90 %", "band"], ["f1", "alone, 90 %", "band"], ["ink", "hottest day of the year", "dot"]]);
  const go = () => { p.redraw(); q.redraw(); const a = DATA.alone[what][s].at(-1), b = DATA.both[what][s].at(-1); say(out, `${NAMES[s]}: `, [`${signed(G[s][0])} °C`], ` beside the others since ${FIRST} (${both(G[s])}). ${what === "place" ? "Location" : `${DATA.period}-year level`} in ${LAST}: ${degrees(b[0])} (${both(b)}), and alone ${degrees(a[0])} (${both(a)}).`); };
  p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e); s = NAMES.map((_, i) => { const [a, b] = spot(p.f, i); return Math.hypot(a - x, b - y); }).reduce((b, d, i, all) => (d < all[b] ? i : b), 0); go(); }); show();
}

// ---- a station that stopped
function hidden(box, alt) {
  let s = 0, what = "both"; const A = DATA.hidden, SAYS = { both: ["Shared and own", "f4"], shared: ["Shared only", "f3"], alone: ["Alone", "f1"] }, show = choose(box, PICKS.map((n) => [n, n]), "Barcelona", (n) => { s = one(n); go(); }), models = choose(box, Object.entries(SAYS).map(([k, v]) => [k, v[0]]), what, (v) => { what = v; go(); });
  const rows = (m) => { const [mean, sd] = A[m][s]; return mean.map((v, i) => [v, v - 1.645 * sd[i], v + 1.645 * sd[i]]); };
  const p = plot(box, alt, (W) => { const r = rows(what), H = 320, f = axes(W, H, reach(s, r), "°C"); return [H, `<rect x="${f.X(HIDE - 0.5).toFixed(1)}" y="${f.T}" width="${(W - f.R - f.X(HIDE - 0.5)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + inBox("hd", f, W, H, band(f, YEARS, r, SAYS[what][1], 0.28) + tops(f, s, (t) => t >= HIDE) + middle(f, YEARS, r, SAYS[what][1])) + text(f.X(HIDE) + 4, H - f.B - 8, "hidden", "start")]; });
  const out = quiet(box); key(box, [["ink", "hottest days that the fit saw", "dot"], ["muted", "hidden ones (rings)", "dot"], ["f4", "the maximum we expect, 90 % for its mean", "band"]]);
  const go = () => { p.redraw(); const r = rows(what), at = YEARS.map((_, i) => i).filter((i) => YEARS[i] >= HIDE && Y[s][i] !== null), off = at.reduce((a, i) => a + r[i][0] - Y[s][i], 0) / at.length; say(out, `${NAMES[s]}, ${SAYS[what][0].toLowerCase()}: over the ${at.length} hidden years the model is `, [`${num(Math.abs(off))} °C too ${off < 0 ? "low" : "high"}`], " in the mean."); };
  what = "both"; show(); models();
}

const FIGURES = { together, parts, hot, map, hidden };
