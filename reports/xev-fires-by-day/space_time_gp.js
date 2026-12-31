// ---- tutorial 22.6: the fires ink, the rate without the field f4, with the field f1, and its parts
const PART = { days: ["days", "f1"], weeks: ["weeks", "f3"], years: ["years", "f2"] }, SER = DATA.series, YEARS = [2011, 2012, 2013, 2014, 2015], from = (y) => Math.round((y - 2011) * 365.25 - (y > 2012 ? 0.3 : 0.5));

// ---- a made field: how long it remembers and how far it reaches
function made(box, alt) {
  const g = make("div", box, "group"), far = slider(g, "Reach:", 20, 300, 20, 120, (v) => `${v} km`), long = slider(g, "Memory:", 1, 40, 1, 5, (v) => `${v} ${v === 1 ? "day" : "days"}`), day = slider(g, "Day:", 0, 40, 1, 0, (v) => `${v}`); const u = dice(5), WAVES = 60, normal = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  // waves drawn from the spectrum of the Matern-3/2 covariance; their numbers walk from day to day and forget
  const w = Array.from({ length: WAVES }, () => { const a = 2 * Math.PI * u(), g = normal() ** 2 - 2 * Math.log(1 - u()); return [Math.cos(a), Math.sin(a), Math.sqrt((-2 * Math.log(1 - u()) * 3) / g)]; }), push = Array.from({ length: 41 }, () => Array.from({ length: 2 * WAVES }, normal));
  const now = () => { const keep = Math.exp(-1 / long.value), z = [...push[0]]; for (let d = 1; d <= day.value; d++) for (let i = 0; i < z.length; i++) z[i] = keep * z[i] + Math.sqrt(1 - keep * keep) * push[d][i]; return z; };
  const map = country(box, alt, () => { const z = now(), E = COUNTRY.x.map((x, c) => { let s = 0; w.forEach(([a, b, k], i) => { const p = ((a * x + b * COUNTRY.y[c]) * k) / far.value; s += z[2 * i] * Math.cos(p) + z[2 * i + 1] * Math.sin(p); }); return s / Math.sqrt(WAVES); }); return [{ title: "times the usual rate", ends: ["⅛", "× 8"], tint: twoSides, shade: (c) => (E[c] / 2.1 + 1) / 2 }]; }, 380);
  const out = quiet(box), go = () => { map.redraw(); say(out, "After ", [`${day.value} days`], ` the map still has a correlation of ${num(Math.exp(-day.value / long.value), 2)} with the one of day 0.`); }; for (const s of [far, long, day]) s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- how alike two boxes are, by distance, from one day to the next
function left(box, alt) {
  const L = DATA.left, names = DATA.far.map(([a, b]) => (a < 0 ? "same box" : `${Math.max(a, 0) || 21}–${b}`)); let lag = "1", show = false; const pick = choose(box, [["1", "Next day"], ["7", "A week later"]], lag, (v) => { lag = v; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 260, a = L.level[lag], b = L.field[lag], top = Math.max(...a, ...b, 0.5) * 1.1, low = Math.min(0, ...b, ...a) - 0.05, f = frame(W, H, [-0.3, names.length - 0.7], [low, top], { yticks: [], left: 36, xticks: names.map((v, i) => [i, v]), x: "distance between two boxes, km", y: "what they share, beyond the rate" }); return [H, f.s + rows(f, W, range(0, Math.floor(top * 4) / 4, 0.25).map((v) => [v, num(v, 2)])) + [[a, "f4"], [b, "f1"]].map(([v, c]) => line(path(v.map((_, i) => f.X(i)), v.map(f.Y)), c, 2.4) + v.map((q, i) => dot(f.X(i), f.Y(q), c, 3.6)).join("")).join("")]; });
  key(box, [["f4", "without the field, but told the sum of the five years"], ["f1", "with the field, one day ahead"]]); const out = quiet(box), go = () => { p.redraw(); say(out, "In the same box: ", [`${num(L.level[lag][0], 2)} without the field and ${num(L.field[lag][0], 2)} with it`], ". Zero means that nothing is left to learn."); }; show = true; pick();
}

// ---- the parts of the field over the hidden years
function parts(box, alt) {
  const n = SER.came.length, p = plot(box, alt, (W) => { const K = Object.keys(SER.parts), H = 40 + K.length * 105, X = (d) => 40 + (d / n) * (W - 46); let out = ""; K.forEach((k, i) => { const v = SER.parts[k], T = 20 + i * 105, Y = (q) => T + 34 - clamp(q, -3.6, 2) * 15; out += text(0, T - 6, `the part that lives for ${PART[k][0]}`, "start", "ink"); for (const [q, s] of [[-Math.log(16), "× 1/16"], [-Math.log(4), "× ¼"], [0, "× 1"], [Math.log(4), "× 4"]]) out += `<line x1="40" x2="${W - 6}" y1="${Y(q).toFixed(1)}" y2="${Y(q).toFixed(1)}" stroke="var(--rule)"/>` + text(34, Y(q) + 4, s, "end"); out += line(path(v.map((_, d) => X(d)), v.map(Y)), PART[k][1], 1.3); }); YEARS.forEach((y, i) => { out += text(X(i * 365.25 + 182), H - 6, y); }); return [H, out]; });
  p.redraw(); say(quiet(box), "The mean over the country of what was known on each day (the middle value, and not the mean factor). The shift of the level is in the part of the years. That one stands at ", [`× ${num(DATA.slow.seasons.winter, 2)} in winter and × ${num(DATA.slow.seasons.summer, 2)} in summer`], ".");
}

// ---- the forecast for tomorrow
function tomorrow(box, alt) {
  let y = 2012, show = false; const pick = choose(box, YEARS.map((v) => [v, `${v}`]), y, (v) => { y = v; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 280, i = Math.max(0, from(y)), cut = (v) => v.slice(i, i + 365), c = cut(SER.came), a = cut(SER.none), b = cut(SER.field), lo = cut(SER.range[0]), hi = cut(SER.range[1]), sq = Math.sqrt, f = frame(W, H, [0, 364], [0, sq(260)], { yticks: [], left: 34, xticks: [15, 74, 135, 196, 258, 319].map((d, k) => [d, MONTHS[2 * k]]), x: `${y}`, y: "fires a day" }), px = c.map((_, d) => f.X(d)), Y = (v) => f.Y(sq(Math.min(v, 260))); return [H, f.s + rows(f, W, [0, 10, 50, 100, 200].map((v) => [sq(v), v])) + fill(area(px, lo.map(Y), hi.map(Y)), "f1", 0.22) + line(path(px, a.map(Y)), "f4", 1.2) + line(path(px, b.map(Y)), "f1", 1.6) + c.map((v, d) => (v ? `<circle cx="${px[d].toFixed(1)}" cy="${Y(v).toFixed(1)}" r="1.5" fill="var(--ink)" opacity="0.75"/>` : "")).join("")]; });
  key(box, [["ink", "came", "dot"], ["f4", "without the field"], ["f1", "with it, one day ahead"], ["f1", "90 % range", "band"]]); const out = quiet(box), go = () => { p.redraw(); const v = DATA.years[y]; say(out, `${y}: ${count(v.came)} fires came. Without the field ${count(v.none)} were expected, `, [`with it ${count(v.field)}`], `. Over all five years ${pct(DATA.inside.field)} of the days are inside the range, and ${pct(DATA.inside.none)} without the field.`); }; show = true; pick();
}

// ---- the field on the map
function field(box, alt) {
  const D = DATA.shown.map((d) => ({ ...d, field: floats(d.field), none: floats(d.none), ahead: floats(d.ahead), at: places(d.at) })); let n = DATA.shown.findIndex((d) => d.day === "2014-07-10"); const top = make("div", box, "group"), s = slider(top, "Day:", 0, D.length - 1, 1, n, (v) => inWords(D[v].day)), over = (g) => specks(D[n].at.map((q) => [g.X(q[0]), g.Y(q[1])]), "ink", 3.2, 0.8);
  const map = country(box, alt, () => { const d = D[n]; return [{ title: "the field, on the eve", ends: ["⅛", "× 8"], tint: twoSides, shade: (c) => (d.field[BOX[c]] / 2.1 + 1) / 2 }, { title: "fires in 1,000 km²", ends: ["0.05", "5"], shade: (c) => logs(d.ahead[BOX[c]], 0.05, 5), over }]; }, 430);
  const out = quiet(box), go = () => { map.redraw(); const d = D[n]; say(out, `${inWords(d.day)}: ${d.came} fires came. Without the field ${num(d.sums[0], 0)} were expected, `, [`with it ${num(d.sums[1], 0)}`], "."); }; s.input.oninput = () => { n = s.value; s.put(); go(); }; go();
}

// ---- how long it helps
function ladder(box, alt) {
  let which = "total", show = false; const pick = choose(box, [["total", "Both"], ["when", "When"], ["where", "Where"]], which, (v) => { which = v; if (show) go(); }), G = DATA.leads;
  const p = plot(box, alt, (W) => { const H = 270, K = [["hand", "f3", -6], ["three", "f1", 6]], all = K.flatMap(([k]) => G.flatMap((d) => DATA.more[`${k} ${d}`][which])), a = Math.min(0, ...all) * 1.1, b = Math.max(...all) * 1.1, f = frame(W, H, [-0.5, G.length - 0.5], [a, b], { yticks: [], left: 40, xticks: G.map((d, i) => [i, `${d} ${d === 1 ? "day" : "days"}`]), x: "from the last known day to the forecast", y: "gain over 22.5, nats a fire" }); return [H, f.s + rows(f, W, range(Math.ceil(a * 5) / 5, Math.floor(b * 5) / 5, 0.2).map((v) => [v, num(v, 1)])) + K.map(([k, c, o]) => G.map((d, i) => { const [m, l, h] = DATA.more[`${k} ${d}`][which], x = f.X(i) + o; return line(`M${x.toFixed(1)} ${f.Y(l).toFixed(1)}V${f.Y(h).toFixed(1)}`, c, 3, 'opacity="0.5"') + dot(x, f.Y(m), c, 4.5); }).join("")).join("")]; });
  key(box, [["f3", "a running mean by hand", "dot"], ["f1", "the field", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const m = DATA.more["three 1"][which], h = DATA.against[1][which]; say(out, "One day ahead the field adds ", [`${num(m[0], 2)} nats a fire`], `, and ${num(h[0], 2)} (${both([h[1], h[2]])}) more than the running mean.`); }; show = true; pick();
}

const FIGURES = { made, left, parts, tomorrow, field, ladder };
