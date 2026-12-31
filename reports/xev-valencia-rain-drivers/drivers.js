// ---- rain and what drives it: the season f3, a low f1, the rain before f4; the record in ink
const HUE = { constant: "f2", season: "f3", low: "f1" }, GROUND = { constant: "Constant", season: "Season", low: "Season and lows" }, pct = (v, d = 0) => `${num(100 * v, d)} %`;
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], dateOf = (start, i) => new Date(Date.parse(start + "T00:00Z") + i * 864e5), dayWords = (d) => `${d.getUTCDate()} ${MONTH[d.getUTCMonth()]}`;
const rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");

// ---- the map: the chance of a wet day if there's a low in the box
function map(box, alt) {
  const S = DATA.sea, B = DATA.boxes, squash = Math.cos((((S.south + S.north) / 2) * Math.PI) / 180); let spot = null, k;
  const p = plot(box, alt, (W) => {
    k = W / ((S.east - S.west) * squash); const H = Math.round((S.north - S.south) * k), X = (lon) => (lon - S.west) * squash * k, Y = (lat) => (S.north - lat) * k; let s = `<clipPath id="sea${W}"><rect width="${W}" height="${H}"/></clipPath><g clip-path="url(#sea${W})">`;
    for (const [lat, lon, , v] of DATA.map) s += `<rect x="${X(lon).toFixed(1)}" y="${Y(lat + B.lat).toFixed(1)}" width="${(B.lon * squash * k + 0.3).toFixed(1)}" height="${(B.lat * k + 0.3).toFixed(1)}" fill="var(--f1)" opacity="${Math.min(0.9, v * 2.8).toFixed(2)}"/>`;
    for (const r of DATA.land) { let d = "M"; for (let i = 0; i < r.length; i += 2) d += (i ? "L" : "") + X(r[i]).toFixed(1) + "," + Y(r[i + 1]).toFixed(1); s += `<path d="${d}Z" fill="none" stroke="var(--ink)" stroke-width="0.9" opacity="0.7"/>`; }
    if (spot) s += `<rect x="${X(spot[1]).toFixed(1)}" y="${Y(spot[0] + B.lat).toFixed(1)}" width="${(B.lon * squash * k).toFixed(1)}" height="${(B.lat * k).toFixed(1)}" fill="none" stroke="var(--ink)" stroke-width="2"/>`;
    for (const [lat, lon, , v] of DATA.map) if (lon >= S.west && lon + B.lon <= S.east && lat >= S.south && lat + B.lat <= S.north) s += text(X(lon + B.lon / 2), Y(lat + B.lat / 2) + 4, num(100 * v, 0));
    const vx = X(-0.4), vy = Y(39.5); return [H, s + dot(vx, vy, "f4", 6) + "</g>"];
  });
  key(box, [["f4", "València", "dot"], ["f1", "chance of a wet day, %", "band"]]); const out = quiet(box), go = () => { p.redraw(); if (spot) say(out, `With a low in this box: `, [`${pct(spot[3])} wet days`], `, out of ${count(spot[2])}.`); else say(out, `On any day it's ${pct(DATA.usual, 1)}. Touch a box to read it.`); };
  hover(p.svg, (x, y) => { const lon = S.west + x / squash / k, lat = S.north - y / k; spot = DATA.map.find((m) => lat >= m[0] && lat < m[0] + B.lat && lon >= m[1] && lon < m[1] + B.lon) ?? null; go(); }, () => { spot = null; go(); }); go();
}

// ---- some weeks, and the parts of each day's rate
function parts(box, alt) {
  let i = DATA.windows.length - 1, show = false, spot = null, f; const pick = choose(box, DATA.windows.map((w, n) => [n, w.name]), i, (n) => { i = n; spot = null; if (show) go(); }), PART = [["season", "f3"], ["low", "f1"], ["children", "f4"]];
  const p = plot(box, alt, (W) => {
    const w = DATA.windows[i], n = w.rain.length, H = 330, cut = 92, top = Math.max(0.4, 1.08 * Math.max(...w.season.map((v, d) => v + w.low[d] + w.children[d]))); f = frame(W, H, [0, n], [0, top], { yticks: [], top: cut + 24, left: 34, xticks: [], x: " ", y: "rain, mm" }); let s = text(0, cut + 14, "expected wet days, a day", "start") + rows(f, W, range(0, Math.floor(top / 0.2) * 0.2, 0.2).map((v) => [v, num(v, 1)])) + f.s, wide = Math.max(1, f.X(1) - f.X(0) - 0.6);
    const big = Math.max(40, ...w.rain.map((v) => v ?? 0)), up = (v) => cut - 4 - (v / big) * (cut - 24); s += `<line x1="${f.L}" x2="${W - f.R}" y1="${up(DATA.wet).toFixed(1)}" y2="${up(DATA.wet).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + text(f.L - 6, up(DATA.wet) + 4, String(DATA.wet), "end") + text(f.L - 6, up(big) + 6, num(big, 0), "end");
    w.rain.forEach((v, d) => { const x = f.X(d); if (v) s += `<rect x="${x.toFixed(1)}" y="${up(v).toFixed(1)}" width="${wide.toFixed(1)}" height="${(cut - 4 - up(v)).toFixed(1)}" fill="var(--ink)" opacity="${v >= DATA.wet ? 1 : 0.35}"/>`; let y = 0; for (const [k, hue] of PART) { s += `<rect x="${x.toFixed(1)}" y="${f.Y(y + w[k][d]).toFixed(1)}" width="${wide.toFixed(1)}" height="${(f.Y(y) - f.Y(y + w[k][d])).toFixed(1)}" fill="var(--${hue})" opacity="0.85"/>`; y += w[k][d]; } const t = dateOf(w.start, d); if (t.getUTCDate() === 1) s += text(Math.min(x, W - 14), H - 16, MONTH[t.getUTCMonth()]); });
    if (spot !== null) s += line(`M${(f.X(spot) + wide / 2).toFixed(1)} ${H - f.B}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  const out = quiet(box); key(box, [["f3", "the season", "band"], ["f1", "a low", "band"], ["f4", "the rain before", "band"], ["ink", "rain"]]); const go = () => { p.redraw(); const w = DATA.windows[i]; if (spot === null) { const wet = w.rain.filter((v) => v >= DATA.wet).length; say(out, [`${wet} wet days`], " in these weeks. Touch the plot to read one."); } else { const r = w.season[spot] + w.low[spot] + w.children[spot]; say(out, `${dayWords(dateOf(w.start, spot))}: ${w.rain[spot] === null ? "no data" : num(w.rain[spot], 1) + " mm"}. The chance of a wet day was `, [pct(1 - Math.exp(-r))], `. Of the rate, ${pct(w.low[spot] / r)} is the low and ${pct(w.children[spot] / r)} the rain before.`); } };
  hover(p.svg, (x) => { spot = clamp(Math.floor(f.back(x)), 0, DATA.windows[i].rain.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- four kinds of days: what came, and what each model says
function kinds(box, alt) {
  const NAMES = [["season", "Season"], ["season+children", "+ rain before"], ["low", "+ lows"], ["low+children", "+ both"]], K = Object.keys(DATA.kinds), WORDS = { "none, dry": ["no low,", "dry before"], "none, wet": ["no low,", "wet before"], "low, dry": ["a low,", "dry before"], "low, wet": ["a low,", "wet before"] }; let m = "season+children", show = false; const pick = choose(box, NAMES, m, (k) => { m = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [0, 4], [0, 0.45], { yticks: [], top: 28, bottom: 42, left: 34, xticks: [], x: " ", y: "wet days, %" }); let s = f.s + rows(f, W, [0, 0.1, 0.2, 0.3, 0.4].map((v) => [v, num(100 * v, 0)])); const w = f.X(1) - f.X(0);
    K.forEach((k, i) => { const c = DATA.kinds[k].came, v = DATA.said[m][k]; [[c, "ink", 0.14], [v, "f4", 0.5]].forEach(([h, hue, at]) => { s += `<rect x="${(f.X(i) + at * w).toFixed(1)}" y="${f.Y(h).toFixed(1)}" width="${(0.34 * w).toFixed(1)}" height="${(f.Y(0) - f.Y(h)).toFixed(1)}" fill="var(--${hue})" opacity="0.85"/>` + text(f.X(i) + (at + 0.17) * w, f.Y(h) - 4, num(100 * h, h < 0.1 ? 1 : 0)); }); WORDS[k].forEach((t, n) => { s += text(f.X(i + 0.5), H - 26 + 14 * n, t); }); }); return [H, s];
  });
  key(box, [["ink", "what came", "band"], ["f4", "what the model says", "band"]]); const out = quiet(box), go = () => { p.redraw(); const worst = K.reduce((a, k) => (Math.abs(DATA.said[m][k] - DATA.kinds[k].came) > Math.abs(DATA.said[m][a] - DATA.kinds[a].came) ? k : a), K[0]); say(out, `Its largest miss: with ${WORDS[worst].join(" ").replace("no low", "no low")}, it says `, [pct(DATA.said[m][worst])], ` where ${pct(DATA.kinds[worst].came)} came.`); }; show = true; pick();
}

// ---- children against the length of the memory
function memory(box, alt) {
  const M = DATA.memory, D = M.constant.map((r) => r[0]), lg = Math.log10; let i = D.length - 3, f;
  const p = plot(box, alt, (W) => {
    const H = 290; f = frame(W, H, [lg(D[0]), lg(D.at(-1))], [0, 0.6], { yticks: [0, 0.2, 0.4, 0.6], digits: 1, top: 28, left: 30, xticks: D.filter((d) => W > 420 || d !== 60).map((d) => [lg(d), d]), x: "mean delay of a child, days", y: "children of a wet day" }); let s = f.s; const xs = D.map((d) => f.X(lg(d)));
    for (const k of Object.keys(M)) s += fill(area(xs, M[k].map((r) => f.Y(r[2])), M[k].map((r) => f.Y(r[3]))), HUE[k], 0.16) + line(path(xs, M[k].map((r) => f.Y(r[1]))), HUE[k], 2.4) + dot(xs[i], f.Y(M[k][i][1]), HUE[k], 5); return [H, s + line(`M${xs[i].toFixed(1)} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"')];
  });
  key(box, Object.keys(M).map((k) => [HUE[k], GROUND[k].toLowerCase()])); const out = quiet(box), go = () => { p.redraw(); say(out, `A memory of ${D[i]} days: `, [`${num(M.constant[i][1], 2)} children`], ` with a constant background, ${num(M.season[i][1], 2)} with the season, `, [num(M.low[i][1], 2)], " with the season and the lows."); };
  hover(p.svg, (x) => { const v = f.back(x); i = D.reduce((a, d, n) => (Math.abs(lg(d) - v) < Math.abs(lg(D[a]) - v) ? n : a), 0); go(); }, () => {}); go();
}

// ---- made records: the children that each background finds
function found(box, alt) {
  let truth = "driver", show = false; const pick = choose(box, [["driver", "No children at all"], ["both", "Children too"]], truth, (k) => { truth = k; if (show) go(); }), of = () => DATA.found.filter((r) => r.truth === truth);
  const p = plot(box, alt, (W) => {
    const H = 270, R = of(), f = frame(W, H, [0, 3], [0, 0.35], { yticks: [0, 0.1, 0.2, 0.3], digits: 1, top: 28, left: 30, bottom: 40, xticks: [], x: "what the background knows", y: "children found" }); let s = f.s + line(`M${f.L} ${f.Y(R[0].true).toFixed(1)}H${W - f.R}`, "ink", 1.6, 'stroke-dasharray="4 4"');
    R.forEach((r, i) => { const n = r.middles.length; r.middles.forEach((v, j) => { s += `<circle cx="${f.X(i + 0.15 + (0.7 * ((j * 37) % n)) / n).toFixed(1)}" cy="${f.Y(Math.min(v, 0.35)).toFixed(1)}" r="2.6" fill="var(--${HUE[r.background]})" opacity="0.6"/>`; }); s += text(f.X(i + 0.5), H - 22, GROUND[r.background]); }); return [H, s];
  });
  key(box, [["ink", "the truth"], ["f2", "one made record", "dot"]]); const out = quiet(box), mid = (a) => [...a].sort((x, y) => x - y)[a.length >> 1], go = () => { p.redraw(); const R = of(); say(out, `The truth is ${num(R[0].true, 2)}. With a constant background we find `, [num(mid(R[0].middles), 2)], `, with the season ${num(mid(R[1].middles), 2)}, with the lows too ${num(mid(R[2].middles), 2)}.`); }; show = true; pick();
}

const FIGURES = { map, parts, kinds, memory, found };
