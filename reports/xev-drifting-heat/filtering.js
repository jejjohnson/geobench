// ---- tutorial 10.3: what we knew in each year
const THEN = DATA.then, NOW = DATA.now, AHEAD = DATA.ahead, SAID = [["level", `${DATA.period}-year level`], ["location", "Location"]], sure = (v) => `${num(100 * v, v < 0.1 ? 1 : 0)} %`;

// ---- the years arrive, one at a time
function arrive(box, alt) {
  let what = "level", timer = 0; const tools = make("div", box, "tools"), l = slider(tools, "Stand at the end of", FIRST + 9, LAST, 1, 1994, (v) => String(v)), g = make("div", tools, "group"), stop = () => { clearInterval(timer); timer = 0; b.textContent = "Let the years arrive"; }, b = button(g, "Let the years arrive", () => { if (timer) return stop(); if (l.value >= LAST) l.value = FIRST + 9; b.textContent = "Stop"; timer = setInterval(() => { if (!box.isConnected || l.value >= LAST) return stop(); l.value++; go(); }, still() ? 900 : 350); }), show = choose(box, SAID, what, (v) => { what = v; go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, f = axisOf(W, H, [FIRST - 1, LAST + 2], [37, 54]), n = l.value - FIRST + 1, xs = YEARS.slice(0, n), rows = THEN[what].slice(0, n), next = AHEAD.ranges[n - 1];
    return [H, `<rect x="${f.X(l.value + 0.5).toFixed(1)}" y="${f.T}" width="${(W - f.R - f.X(l.value + 0.5)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + f.s + inBox("ar", f, W, H, band(f, xs, rows, "f4") + TOP.slice(0, n).map((v, i) => dot(f.X(FIRST + i), f.Y(v), "ink", 3)).join("") + middle(f, xs, rows, "f4")) + (next ? marked(f, l.value + 1, next) : "")];
  });
  const out = quiet(box); key(box, [["ink", "years that have come", "dot"], ["f4", "what we believed at the end of each year, 90 %", "band"], ["f1", "forecast of the next year, 90 %"]]);
  const go = () => { l.put(); p.redraw(); const q = THEN[what][l.value - FIRST], k = l.value - FIRST, more = AHEAD.ranges[k]; say(out, `At the end of ${l.value} the ${what === "level" ? `${DATA.period}-year level` : "location"} was `, [degrees(q[0])], ` (${both(q)}).`, more ? ` We expected ${both(more)} °C for ${l.value + 1}, and ${degrees(TOP[k + 1])} came.` : ""); };
  l.input.oninput = () => { stop(); go(); }; show();
}

// ---- one round of the filter
function step(box, alt) {
  const B = DATA.belief, L = DATA.law, tools = make("div", box, "tools"), l = slider(tools, "Year", FIRST + 1, LAST, 1, 1995, (v) => String(v)), mid = (d) => { let s = 0; const all = d.reduce((a, v) => a + v, 0); for (let i = 0; i < d.length; i++) { s += d[i]; if (s >= all / 2) return B.places[i] + (0.5 - (s - all / 2) / d[i]) * (B.places[1] - B.places[0]); } };
  const p = plot(box, alt, (W) => {
    const H = 280, t = l.value - FIRST, f = frame(W, H, [37, 48], [0, 1.25], { yticks: [], left: 6, xticks: range(38, 48, 2).map((v) => [v, num(v, 0)]), x: "location, °C", y: "how much belief" }), like = B.places.map((x) => logDensity(TOP[t], x, L.scale, L.shape)), top = Math.max(...like), a = B.before[t], c = B.after[t];
    return [H, f.s + inBox("ro", f, W, H, line(path(B.places.map(f.X), like.map((v) => f.Y(0.45 * Math.exp(v - top)))), "f1", 2, 'stroke-dasharray="5 4"') + fill(area(B.places.map(f.X), a.map(() => f.Y(0)), c.map(f.Y)), "f4", 0.3) + line(path(B.places.map(f.X), c.map(f.Y)), "f4", 2.4) + line(path(B.places.map(f.X), a.map(f.Y)), "ink", 1.8)) + `<path d="M${f.X(TOP[t]).toFixed(1)},${(H - f.B).toFixed(1)}l-5,9h10z" fill="var(--f1)"/>`];
  });
  const out = quiet(box); key(box, [["ink", "before the year"], ["f1", "what the year says (dashed), and its maximum"], ["f4", "after the year", "band"]]);
  const go = () => { l.put(); p.redraw(); const t = l.value - FIRST, a = mid(B.before[t]), c = mid(B.after[t]); say(out, `${l.value} had ${degrees(TOP[t])}, ${num(Math.abs(TOP[t] - a), 1)} °C ${TOP[t] < a ? "below" : "above"} the location that we believed in. The belief moves by `, [`${signed(c - a, 2)} °C`], "."); };
  l.input.oninput = go; go();
}

// ---- turn the maximum of one year
function turned(box, alt) {
  const T = DATA.turned, R = Object.fromEntries(T.years.map((r) => [r.year, r])); let year = T.years[1].year, i = 0; const show = choose(box, T.years.map((r) => [r.year, String(r.year)]), year, (v) => { year = v; i = T.y.indexOf([...T.y].sort((a, b) => Math.abs(a - R[v].true) - Math.abs(b - R[v].true))[0]); go(); }), tools = make("div", box, "tools"), l = slider(tools, "Hottest day of that year", 0, T.y.length - 1, 1, 0, (v) => degrees(T.y[v]));
  const p = plot(box, alt, (W) => {
    const H = 300, q = R[year], f = frame(W, H, [T.y[0] - 0.3, T.y.at(-1) + 0.3], [44, 54], { yticks: range(44, 54, 2), xticks: range(38, 48, 2).map((v) => [v, num(v, 0)]), x: "hottest day of that year, °C", y: `${DATA.period}-year level after it, °C` });
    return [H, f.s + inBox("tu", f, W, H, band(f, T.y, q.level, "f4") + rule(f, f.L, W - f.R, q.without[1][0], "muted") + middle(f, T.y, q.level, "f4", 2.6)) + marked(f, T.y[i], q.level[i])];
  });
  const out = quiet(box); key(box, [["f4", "the level after that year, 90 %", "band"], ["muted", "the level before it (dashed)"]]);
  const go = () => { l.value = i; l.put(); p.redraw(); const q = R[year]; say(out, `With ${degrees(T.y[i])} in ${year}, the level would go from ${degrees(q.without[1][0])} to `, [degrees(q.level[i][0])], `. The real ${year} had ${degrees(q.true)}.`); };
  l.input.oninput = () => { i = +l.value; go(); }; show();
}

// ---- then and now
function hindsight(box, alt) {
  let what = "location", year = 1980, f; const show = choose(box, [...SAID].reverse(), what, (v) => { what = v; go(); });
  const p = plot(box, alt, (W) => { const H = 330, a = THEN[what], b = NOW[what]; f = axisOf(W, H, [FIRST - 1, LAST + 1], what === "level" ? [38, 54] : [37, 48]); return [H, f.s + inBox("hi", f, W, H, band(f, YEARS, a, "f1", 0.2) + band(f, YEARS, b, "f4", 0.3) + dots(f) + middle(f, YEARS, a, "f1") + middle(f, YEARS, b, "f4")) + upright(f, H, f.X(year), "muted")]; });
  const out = quiet(box); key(box, [["f1", "what we knew then (filter), 90 %", "band"], ["f4", "what we know now (smoother), 90 %", "band"]]);
  const go = () => { p.redraw(); const a = THEN[what][year - FIRST], b = NOW[what][year - FIRST]; say(out, `${year}: we said `, [degrees(a[0])], ` (${both(a)}). With all years until ${LAST}, it's `, [degrees(b[0])], ` (${both(b)}).`); };
  const move = (v) => { year = clamp(v, FIRST, LAST); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

// ---- the forecast of each year, before it came
function forecast(box, alt) {
  let year = 1995, f; const from = AHEAD.years.indexOf(1960), xs = AHEAD.years.slice(from), at = (y) => y - AHEAD.years[0], hits = xs.filter((y) => TOP[y - FIRST] > AHEAD.tenth[at(y)][0]);
  const p = plot(box, alt, (W) => { const H = 330; f = axisOf(W, H, [1959, LAST + 1], [37, 51]); return [H, f.s + inBox("fo", f, W, H, band(f, xs, xs.map((y) => AHEAD.ranges[at(y)]), "f4") + line(path(xs.map(f.X), xs.map((y) => f.Y(AHEAD.tenth[at(y)][0]))), "f4", 2) + line(path(xs.map(f.X), xs.map((y) => f.Y(AHEAD.tenth[at(y)][1]))), "f2", 2) + xs.map((y) => dot(f.X(y), f.Y(TOP[y - FIRST]), hits.includes(y) ? "f1" : "ink", y === year ? 6 : 3.2)).join(""))]; });
  const out = quiet(box); key(box, [["f4", "where we expected 90 % of the maxima", "band"], ["f4", "one year in 10 should pass this"], ["f2", "one in 100 should pass this"], ["f1", "years that passed the first line", "dot"]]);
  const go = () => { p.redraw(); const k = at(year); say(out, `At the end of ${year - 1}, a year above ${DATA.line} °C had a chance of `, [sure(AHEAD.line[k])], `. ${year} had ${degrees(TOP[year - FIRST])}, and ${sure(AHEAD.above[k])} of the years should be hotter than that.`); };
  const move = (v) => { year = clamp(v, 1960, LAST); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

const FIGURES = { arrive, step, turned, hindsight, forecast };
