// ---- tutorial 13.2: a Gaussian process under each of the three numbers
const KINDS = { location: "Location μ", relative: "Spread σ/μ", shape: "Shape ξ" }, ORDER3 = Object.keys(KINDS), COLOUR3 = { location: "f4", relative: "f3", shape: "f1" };
const SHADES = { location: inLogs(25, 90), relative: inLogs(0.2, 0.52), shape: (v) => (v - 0.1) / 0.2 }, SCALES = { location: ["25 mm", "90 mm"], relative: ["0.20", "0.52"], shape: ["−0.1", "0.3"] };
const worded = (k, v) => (k === "location" ? mm(v) : num(v, 2)), between3 = (k, r) => (k === "location" ? both(r, 0) : both(r, 2));

// ---- the three maps
function maps(box, alt) {
  let k = "location", view = "field", c; const T = DATA.maps, one = choose(box, Object.entries(KINDS), k, (v) => { k = v; go(); }), two = choose(box, [["alone", "Stations alone"], ["field", "The field"], ["wide", "How unsure"]], view, (v) => { view = v; go(); });
  const wide = (i) => { const r = T[k][i]; return k === "shape" ? r[2] - r[1] : r[2] / r[1]; }, ends = () => { const all = T[k].map((_, i) => wide(i)); return [Math.min(...all), Math.max(...all)]; };
  const map = chart(box, alt, DATA.map, () => { if (view !== "wide") return [-1, 1, ...SCALES[k], KINDS[k]]; const [a, b] = ends(); return k === "shape" ? [-1, 1, num(a, 2), num(b, 2), "width of the 90 % range"] : [-1, 1, `× ${num(a, 1)}`, `× ${num(b, 1)}`, "upper end of the 90 % range over the lower end"]; }, (i) => { if (view === "alone") return 0; if (view === "field") return SHADES[k](T[k][i][0]); const [a, b] = ends(); return (2 * (wide(i) - a)) / (b - a) - 1; }, (f) => (view === "alone" ? NAMES.map((_, i) => bead(...spot(f, DATA.map, DATA.lat[i], DATA.lon[i]), 4.2, `style="fill:${twoWays(clamp(SHADES[k](DATA.alone[k][i]), -1, 1))}" stroke="var(--ink)" stroke-width="0.6"`)).join("") : ringed(f, c)));
  const out = quiet(box), go = () => { map.redraw(); if (view === "alone") { const v = [...DATA.alone[k]].sort((a, b) => a - b), at = (q) => v[Math.round(q * (v.length - 1))]; say(out, "Each station by itself: the middle 80 % lie between ", [`${worded(k, at(0.1))} and ${worded(k, at(0.9))}`], "."); } else say(out, `At ${map.named(c)}: `, [worded(k, T[k][c][0])], ` (${between3(k, T[k][c])}).`); };
  map.onCell((i) => { c = i; if (view === "alone") return; go(); }); c = map.near(...DATA.ask); one(); two();
}

// ---- one station and its neighbours: two opinions on σ/μ and ξ
function opinions(box, alt) {
  const WAYS = { record: ["its own record", "f1"], others: ["the other stations", "f2"], both: ["both", "f4"] }; let s = one(DATA.start), f;
  const map = stationMap(box, "Map of the stations, one is picked", (i) => ({ colour: twoWays(clamp(SHADES.shape(DATA.alone.shape[i]), -1, 1)), picked: i === s }), () => [-1, 1, ...SCALES.shape, "shape of each station alone"], true);
  const oval = ([a, b, sa, sb, r], by) => range(0, 360, 6).map((d) => { const x = Math.cos(d * RAD) * by, y = Math.sin(d * RAD) * by; return [a + sa * x, b + sb * (r * x + Math.sqrt(1 - r * r) * y)]; });
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [Math.log(0.15), Math.log(0.8)], [-0.3, 0.5], { yticks: [-0.2, 0, 0.2, 0.4], digits: 1, xticks: [0.2, 0.3, 0.4, 0.6].map((v) => [Math.log(v), num(v, 1)]), x: "relative spread σ/μ", y: "shape ξ" }); const draw = Object.entries(WAYS).map(([k, [, c]]) => { const o = oval(DATA.ovals[k][s], 2.146), xs = o.map((q) => f.X(q[0])), ys = o.map((q) => f.Y(q[1])); return `<path d="${path(xs, ys)}Z" fill="var(--${c})" fill-opacity="0.16" stroke="var(--${c})" stroke-width="2.2"/>` + dot(f.X(DATA.ovals[k][s][0]), f.Y(DATA.ovals[k][s][1]), c, 4); }).join(""); return [H, f.s + inBox("ov", f, W, H, draw)]; });
  const out = quiet(box); key(box, Object.values(WAYS).map(([w, c]) => [c, w, "band"]));
  const go = () => { map.redraw(); p.redraw(); const v = (k) => DATA.ovals[k][s]; say(out, `${NAMES[s]}, ${DATA.count[s]} years. Shape alone ${num(v("record")[1], 2)}, the others say ${num(v("others")[1], 2)}, together `, [num(v("both")[1], 2)], `. Spread ${num(Math.exp(v("record")[0]), 2)}, ${num(Math.exp(v("others")[0]), 2)} and ${num(Math.exp(v("both")[0]), 2)}.`); };
  map.pick((i) => { s = i; go(); }); go();
}

// ---- unseen gauges: how many years pass their height
function exam(box, alt) {
  let k = 1; const T = DATA.tests, show = choose(box, DATA.rare.map((r, i) => [i, `1 in ${num(1 / r, 0)}`]), k, (v) => { k = +v; go(); }), ROWS3 = { group: "one group", two: "two groups", location: "a map of μ", scale: "maps of μ, σ/μ", shape: "all three maps" };
  const p = plot(box, alt, (W) => { const L = 108, H = Object.keys(ROWS3).length * 40 + 46, should = 100 * DATA.rare[k], most = Math.max(...Object.values(T).flatMap((r) => ["sea", "rest"].map((w) => r[w].passed[k]))) * 1.12, X = (v) => L + (v / most) * (W - L - 34); let s = text(0, 11, "years above their height, %", "start");
    Object.entries(ROWS3).forEach(([m, words], i) => { const y = 24 + i * 40; s += text(L - 8, y + 18, words, "end"); [["sea", "f1"], ["rest", "f4"]].forEach(([w, c], h) => { const v = T[m][w].passed[k]; s += `<rect x="${L}" y="${y + h * 15}" width="${(X(v) - L).toFixed(1)}" height="13" fill="var(--${c})" opacity="0.85"/>` + text(v < should && X(v) + 28 > X(should) ? X(should) + 5 : X(v) + 4, y + h * 15 + 11, num(v), "start"); }); });
    return [H, s + `<line x1="${X(should)}" x2="${X(should)}" y1="18" y2="${H - 20}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>` + text(X(should), H - 6, `${num(should, 0)} % is right`)]; });
  const out = quiet(box); key(box, [["f1", "near the Mediterranean", "band"], ["f4", "elsewhere", "band"]]); const go = () => { p.redraw(); say(out, "Near the Mediterranean, a map of μ alone lets ", [`${num(T.location.sea.passed[k])} %`], ` of the years pass their height, and a map of σ/μ on top ${num(T.scale.sea.passed[k])} %.`); }; show();
}

// ---- what would pin a map down: more years, or more stations?
function pins(box, alt) {
  let j = DATA.pins.years.indexOf(50), f; const P = DATA.pins, xs = P.years.map(Math.log);
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [xs[0] - 0.1, xs.at(-1) + 0.1], [0, 100], { yticks: [0, 25, 50, 75, 100], xticks: P.years.map((v) => [Math.log(v), num(v, 0)]), x: "years at each station", y: "how much of the map the stations pin down, %" }); let s = f.s + upright(f, H, f.X(xs[j]), "muted"); ORDER3.forEach((k, i) => { for (const [who, dash] of [["stations", ""], ["both", "6 4"]]) s += `<path d="${path(xs.map(f.X), P[who].map((r) => f.Y(100 * r[i])))}" fill="none" stroke="var(--${COLOUR3[k]})" stroke-width="2.5" stroke-dasharray="${dash}"/>` + dot(f.X(xs[j]), f.Y(100 * P[who][j][i]), COLOUR3[k], 4.5); }); return [H, s]; });
  const out = quiet(box); key(box, [...ORDER3.map((k) => [COLOUR3[k], KINDS[k]]), ["muted", `solid: ${P.places[0]} stations, dashed: ${P.places[1]}`]]);
  const go = () => { p.redraw(); const a = (who, i) => `${num(100 * P[who][j][i], 0)} %`; say(out, `With ${num(P.years[j], 0)} years at each of ${P.places[0]} stations: `, [`${a("stations", 2)} of the shape's map`], ` and ${a("stations", 0)} of the location's. With ${P.places[1]} stations: ${a("both", 2)} and ${a("both", 0)}.`); };
  const move = (i) => { j = clamp(i, 0, xs.length - 1); go(); }; hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(j + d)); go();
}

const FIGURES = { maps, opinions, exam, pins };
