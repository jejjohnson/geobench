// ---- tutorial 13.4: maps of return levels, and what to do with their ranges
const PER = DATA.periods, NC = unpack(DATA.map.row, Uint8Array).length, CUR = unpack(DATA.curves, Int16Array), STEPS = unpack(DATA.steps, Int16Array), SOME = unpack(DATA.some, Int16Array), SMOOTH = unpack(DATA.smooth, Int16Array), Q = DATA.quantiles, P100 = PER.indexOf(DATA.period);
const curve = (c) => PER.map((_, t) => [0, 1, 2].map((q) => CUR[(c * PER.length + t) * 3 + q] / 10)), levelAt = (c, t, q = 0) => CUR[(c * PER.length + t) * 3 + q] / 10;
const rainy = inLogs(50, 250), yearsOf = (T) => `${num(T, 0)}-year level`;

// ---- the map, and the curve of a place
function levelmap(box, alt) {
  let t = P100, view = 0, c; const one = choose(box, [10, 100, 500].map((T) => [PER.indexOf(T), `${T} years`]), t, (v) => { t = +v; go(); }), two = choose(box, [[1, "Low end"], [0, "Middle"], [2, "High end"], [3, "How unsure"]], view, (v) => { view = +v; go(); });
  const wide = (i) => levelAt(i, t, 2) / levelAt(i, t, 1), all = () => range(0, NC - 1, 1).map(wide);
  const map = chart(box, alt, DATA.map, () => { if (view < 3) return [-1, 1, "50 mm", "250 mm", yearsOf(PER[t])]; const w = all(); return [-1, 1, `× ${num(Math.min(...w), 1)}`, `× ${num(Math.max(...w), 1)}`, "high end over low end"]; }, (i) => { if (view < 3) return rainy(levelAt(i, t, view)); const w = MEMO(t); return inLogs(...w)(wide(i)); }, (f) => ringed(f, c)), memo = {}, MEMO = (k) => (memo[k] ??= ((w) => [Math.min(...w), Math.max(...w)])(all()));
  const p = plot(box, "Return levels of the picked place with their 90 percent range", (W) => { const C = curve(c), H = 230, high = C.at(-1)[2] * 1.05, step = high > 300 ? 100 : 50, xs = PER.map(flat), f = frame(W, H, [flat(2), flat(500) + 0.1], [0, high], { yticks: range(0, Math.floor(high / step) * step, step), xticks: yearTicks(W, 500), x: "return period, years", y: "wettest day of the year, mm" }); return [H, f.s + inBox("lm", f, W, H, band(f, xs, C, "f4", 0.25) + middle(f, xs, C, "f4") + upright(f, H, f.X(xs[t]), "muted"))]; });
  const out = quiet(box), go = () => { map.redraw(); p.redraw(); const r = [0, 1, 2].map((q) => levelAt(c, t, q)); say(out, `At ${map.named(c)}, the ${yearsOf(PER[t])} is `, [mm(r[0])], ` (${both(r, 0)}).`); }; map.onCell((i) => { c = i; go(); }); c = map.near(...DATA.ask); one(); two();
}

// ---- the middle of all maps is not one of them
function possible(box, alt) {
  let k = -1; const tools = make("div", box, "tools"), a = button(tools, "The middle map", () => { k = -1; go(); }), b = button(tools, "A possible map", () => { k = (k + 1) % DATA.shown; go(); }), at = (c) => (k < 0 ? SMOOTH[c] : SOME[k * NC + c]) / 10;
  const map = chart(box, alt, DATA.map, () => [-1, 1, "50 mm", "250 mm", yearsOf(DATA.period)], (c) => rainy(at(c)));
  const out = quiet(box), go = () => { a.setAttribute("aria-pressed", k < 0); b.setAttribute("aria-pressed", k >= 0); map.redraw(); const v = range(0, NC - 1, 1).map(at), top = Math.max(...v), over = v.filter((x) => x > DATA.over).length / NC; say(out, k < 0 ? "The middle map" : `Possible map ${k + 1}`, ": its highest cell has ", [mm(top)], `, and ${num(100 * over, 0)} % of the land have more than ${DATA.over} mm.`); }; go();
}

// ---- how much land is above a height
function land(box, alt) {
  let j = DATA.ladder.indexOf(DATA.over), f; const xs = DATA.ladder.map(Math.log), M = DATA.share.middle, D = DATA.share.draws;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [xs[0], xs.at(-1)], [0, 100], { yticks: [0, 25, 50, 75, 100], xticks: [50, 70, 100, 150, 200, 300].map((v) => [Math.log(v), String(v)]), x: "height, mm", y: `share of the land whose ${DATA.period}-year level is above, %` }); const X = xs.map(f.X); return [H, f.s + `<path d="${path(X, D.map((r) => f.Y(100 * r[2])))}L${path([...X].reverse(), [...D].reverse().map((r) => f.Y(100 * r[1]))).slice(1)}Z" fill="var(--f4)" opacity="0.22"/>` + line(path(X, D.map((r) => f.Y(100 * r[0]))), "f4", 2.6) + line(path(X, M.map((v) => f.Y(100 * v))), "f1", 2.6) + dot(X[j], f.Y(100 * M[j]), "f1", 5) + dot(X[j], f.Y(100 * D[j][0]), "f4", 5)]; });
  const out = quiet(box); key(box, [["f1", "read off the middle map"], ["f4", "over all possible maps"]]); const pc = (v) => num(100 * v, v < 0.095 ? 1 : 0), go = () => { p.redraw(); say(out, `Above ${DATA.ladder[j]} mm: the middle map says ${pc(M[j])} % of the land, all maps together `, [`${pc(D[j][0])} %`], ` (${pc(D[j][1])} to ${pc(D[j][2])}).`); };
  const move = (i) => { j = clamp(i, 0, xs.length - 1); go(); }; hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, i) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? i : b), 0)); }, () => {}); arrows(p.svg, (d) => move(j + d)); go();
}

// ---- the chance that the level is above a height that you choose
function pipe(box, alt) {
  let c; const tools = make("div", box, "tools"), l = slider(tools, "A pipe for", 50, 250, 5, 120, (v) => mm(+v)), chance = (i) => { const h = l.value, a = (q) => STEPS[i * Q.length + q] / 10; if (h <= a(0)) return 1; if (h >= a(Q.length - 1)) return 0; let q = 1; while (a(q) < h) q++; return 1 - (Q[q - 1] + ((Q[q] - Q[q - 1]) * (h - a(q - 1))) / Math.max(1e-9, a(q) - a(q - 1))); };
  const map = chart(box, alt, DATA.map, () => [-1, 1, "0 %", "100 %", `chance that the ${DATA.period}-year level is higher`], (i) => 2 * chance(i) - 1, (f) => ringed(f, c));
  const out = quiet(box), go = () => { l.put(); map.redraw(); const all = range(0, NC - 1, 1).map(chance), sure = (t) => num((100 * all.filter(t).length) / NC, 0); say(out, `At ${map.named(c)}: `, [`${num(100 * chance(c), 0)} %`], `. On ${sure((v) => v < 0.05)} % of the land the pipe is large enough for sure, on ${sure((v) => v > 0.95)} % surely not, and on the rest we can't say. (Sure means 95 %.)`); }; map.onCell((i) => { c = i; go(); }); l.input.oninput = go; c = map.near(...DATA.ask); go();
}

// ---- unseen gauges, up to one year in a thousand
function rare(box, alt) {
  let m = "land"; const WORDS = { none: "Without the land", land: "With the land" }, show = choose(box, Object.entries(WORDS), m, (v) => { m = v; go(); }), KEYS4 = Object.keys(DATA.tests.land.all.passed);
  const p = plot(box, alt, (W) => { const T = DATA.tests[m].all, L = 92, H = KEYS4.length * 58 + 26, most = 2.2, X = (v) => L + (Math.min(v, most) / most) * (W - L - 60); let s = text(0, 11, "years above their height, seen over expected", "start"); KEYS4.forEach((k, i) => { const y = 26 + i * 58, want = T.years * +k, got = T.passed[k], v = got / want, w = 1.645 / Math.sqrt(want); s += text(L - 8, y + 20, `1 in ${num(1 / +k, 0)}`, "end") + `<rect x="${X(Math.max(0, 1 - w))}" y="${y - 2}" width="${X(1 + w) - X(Math.max(0, 1 - w))}" height="38" fill="var(--panel)"/>` + `<rect x="${L}" y="${y + 6}" width="${X(v) - L}" height="20" fill="var(--f4)" opacity="0.85"/>` + text(X(v) + 5, y + 21, `${count(got)} of ${num(want, 0)}`, "start"); }); return [H, s + `<line x1="${X(1)}" x2="${X(1)}" y1="20" y2="${H - 8}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4 3"/>`]; });
  const out = quiet(box); key(box, [["panel", "what luck alone does, if all years were independent", "band"]]); const go = () => { p.redraw(); const T = DATA.tests[m].all, k = KEYS4.at(-1); say(out, `Of ${count(T.years)} years, `, [String(T.passed[k])], ` pass their 1-in-${num(1 / +k, 0)} height, and ${num(T.years * +k, 0)} should.`); }; show();
}

const FIGURES = { levelmap, possible, land, pipe, rare };
