// ---- tutorial 21.1: the fires ink, what an even map does muted, what the map of the other summers does f4
const FIRES = places(DATA.fires), R = DATA.r, MAPS = { even: unpack(DATA.even, Uint16Array), past: unpack(DATA.past, Uint16Array) }, kmOf = (v) => `${num(v, v < 10 ? 1 : 0)} km`;
const near = (list, x, y, r) => list.filter(([a, b]) => Math.hypot(a - x, b - y) <= r).length;

// ---- one summer, and the neighbours of one fire
function record(box, alt) {
  const tools = make("div", box, "tools"), reach = slider(tools, "Distance", 1, 50, 1, 10, (v) => `${v} km`); let who = 0; { const mean = (DATA.n / DATA.area) * DATA.k[R.findIndex((v) => v >= 10)], off = FIRES.map(([x, y]) => Math.abs(near(FIRES, x, y, 10) - 1 - mean)); who = off.indexOf(Math.min(...off)); }   // a fire with about as many as the mean
  const map = country(box, alt, () => [{ over: (g) => { const [x, y] = FIRES[who], r = reach.value, inside = FIRES.filter((p, i) => i !== who && Math.hypot(p[0] - x, p[1] - y) <= r); return specks(FIRES.map((p) => [g.X(p[0]), g.Y(p[1])]), "ink", 2.2, 0.55) + specks(inside.map((p) => [g.X(p[0]), g.Y(p[1])]), "f1", 3.4) + `<circle cx="${g.X(x)}" cy="${g.Y(y)}" r="${r * g.k}" fill="var(--f1)" fill-opacity="0.12" stroke="var(--f1)" stroke-width="1.8"/>` + dot(g.X(x), g.Y(y), "f1", 4.5); } }], 520);
  const out = quiet(box), go = () => { reach.put(); map.redraw(); const r = reach.value, [x, y] = FIRES[who], i = R.findIndex((v) => v >= r), rate = DATA.n / DATA.area; say(out, `This fire (${townOf(x, y)}) has `, [`${near(FIRES, x, y, r) - 1} others`], ` within ${r} km. The mean over all fires is ${num(rate * DATA.k[i], 1)}, and with an even rain of fires it'd be ${num(rate * Math.PI * r * r, 1)}.`); };
  map.onPlace((x, y) => { who = FIRES.reduce((b, p, i) => (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(FIRES[b][0] - x, FIRES[b][1] - y) ? i : b), 0); go(); }); reach.input.oninput = go; go();
}

// ---- the real summer beside two that were drawn
function guess(box, alt) {
  let seed = 1, show = false, order, made; const NAMES = { fires: `summer ${DATA.year}`, even: "even map", past: "map of other summers" }, tools = make("div", box, "group"); tools.style.margin = "0.5rem 0";
  button(tools, "Show which is which", () => { show = true; go(); }); button(tools, "Draw again", () => { seed++; show = false; deal(); go(); });
  const deal = () => { const u = dice(seed * 77); made = { fires: FIRES, even: thrown(MAPS.even, DATA.n, u), past: thrown(MAPS.past, DATA.n, u) }; order = ["fires", "even", "past"].map((k) => [u(), k]).sort((a, b) => a[0] - b[0]).map((q) => q[1]); };
  const map = country(box, alt, () => order.map((k, i) => ({ title: show ? NAMES[k] : "ABC"[i], over: (g) => specks(made[k].map((p) => [g.X(p[0]), g.Y(p[1])]), show && k === "fires" ? "f1" : "ink", 1.9, 0.75) })), 330);
  const out = quiet(box), go = () => { map.redraw(); show ? say(out, "The even one is easy to spot. ", ["The other two are the hard case"], `: one is ${DATA.year}, and one is drawn from ${count(DATA.others)} fires of the other summers.`) : say(out, `One is the summer of ${DATA.year}. Each has ${count(DATA.n)} fires. `, ["Which one?"]); }; deal(); go();
}

// ---- the same pattern as K, L and g
function curves(box, alt) {
  const FORMS = { k: ["K", "K(r), km²"], l: ["L − r", "L(r) − r, km"], g: ["g", "g(r)"] }; let which = "l", j = 20, f, show = false; const pick = choose(box, Object.entries(FORMS).map(([k, v]) => [k, v[0]]), which, (k) => { which = k; if (show) go(); });
  const area = (l) => l.map((v, i) => Math.PI * (v + R[i + 1]) ** 2), D = {
    k: { x: R.slice(1), seen: DATA.k.slice(1), of: (n) => DATA.nulls[n].band.map(area), hi: 9000, ticks: [0, 2000, 4000, 6000, 8000].map((v) => [v, count(v)]) },
    l: { x: R.slice(1), seen: DATA.lifted.slice(1), of: (n) => DATA.nulls[n].band, hi: 38, ticks: [0, 10, 20, 30].map((v) => [v, v]) },
    g: { x: R.slice(1).map((v) => v - R[1] / 2), seen: DATA.g, of: (n) => [DATA.nulls[n].g[0], DATA.nulls[n].g[2]], hi: 9, ticks: [0, 2, 4, 6, 8].map((v) => [v, v]) } };
  const p = plot(box, alt, (W) => { const H = 300, d = D[which], low = which === "l" ? -2 : 0; f = frame(W, H, [0, 50], [low, d.hi], { yticks: [], left: 46, xticks: [0, 10, 20, 30, 40, 50].map((v) => [v, v]), x: "distance r, km", y: FORMS[which][1] }); const cut = (v) => f.Y(clamp(v, low, d.hi)), px = d.x.map(f.X), band = (n, c) => { const [a, b] = d.of(n); return fill(`${path([...px, ...[...px].reverse()], [...b.map(cut), ...[...a].reverse().map(cut)])}Z`, c, 0.45) + line(path(px, a.map((v, i) => cut((v + b[i]) / 2))), c, 1.4); }; return [H, f.s + rows(f, W, d.ticks) + band("even", "muted") + band("past", "f4") + line(path(px, d.seen.map(cut)), "ink", 2.6) + dot(px[j], cut(d.seen[j]), "ink", 5)]; });
  key(box, [["ink", `the fires of ${DATA.year}`], ["muted", "drawn from an even map", "band"], ["f4", "drawn from the map of the other summers", "band"]]);
  const out = quiet(box), go = () => { p.redraw(); const d = D[which], mid = (n) => { const [a, b] = d.of(n); return (a[j] + b[j]) / 2; }, u = (v) => (which === "k" ? `${count(v)} km²` : which === "l" ? `${num(v, 1)} km` : num(v, 1)); say(out, `At ${kmOf(d.x[j])}: `, [u(d.seen[j])], ` for the fires, ${u(mid("even"))} for an even map, and ${u(mid("past"))} for the map of the other summers.`); }; const move = (i) => { j = clamp(i, 0, R.length - 2); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x) / R[1]) - 1), () => {}); show = true; pick();
}

// ---- patterns whose recipe we know
function recipes(box, alt) {
  const KINDS = { random: ["Even", "An even map, and no clumps."], country: ["Uneven map", "The map of the other summers, and no clumps."], clumps: ["Clumps", "An even map, and fires that come in clumps."], both: ["Both", "The map of the other summers, and clumps on top."] }; let which = "country", show = false; const pick = choose(box, Object.entries(KINDS).map(([k, v]) => [k, v[0]]), which, (k) => { which = k; if (show) go(); });
  const row = make("div", box, "row"), left = make("div", row), right = make("div", row), E = Object.fromEntries(Object.entries(DATA.examples).map(([k, v]) => [k, places(v.places)]));
  const map = country(left, alt, () => [{ over: (g) => specks(E[which].map((p) => [g.X(p[0]), g.Y(p[1])]), "ink", 1.9, 0.7) }], 300);
  const p = plot(right, "L(r) − r of the pattern, with the bands of the two null maps", (W) => { const H = 300, f = frame(W, H, [0, 50], [-3, 38], { yticks: [], left: 32, xticks: [0, 25, 50].map((v) => [v, v]), x: "distance r, km", y: "L(r) − r, km" }), px = R.slice(1).map(f.X), Y = (v) => f.Y(clamp(v, -3, 38)), band = (n, c) => { const [a, b] = DATA.nulls[n].band; return fill(`${path([...px, ...[...px].reverse()], [...b.map(Y), ...[...a].reverse().map(Y)])}Z`, c, 0.45); }; return [H, f.s + rows(f, W, [0, 10, 20, 30].map((v) => [v, v])) + band("even", "muted") + band("past", "f4") + line(path(px, DATA.examples[which].lifted.slice(1).map(Y)), "ink", 2.6)]; });
  key(box, [["ink", "this pattern"], ["muted", "even map", "band"], ["f4", "map of the other summers", "band"]]);
  const out = quiet(box), go = () => { map.redraw(); p.redraw(); const a = DATA.alarms[which]; say(out, `${KINDS[which][1]} In ${DATA.tests} made patterns the test against the even map gives `, [`${a.even} alarms`], `, and the one against the uneven map `, [`${a.past}`], "."); }; show = true; pick();
}

// ---- every summer against the map of the others
function summers(box, alt) {
  const Y = Object.keys(DATA.bySummer), E = DATA.edges; let y = DATA.year; const tools = make("div", box, "tools"), when = slider(tools, "Summer", 0, Y.length - 1, 1, Y.indexOf(y), (v) => Y[v]), names = E.slice(1).map((b, i) => (i ? `${E[i]}–${b}` : `< ${b}`));
  const p = plot(box, alt, (W) => { const H = 280, f = frame(W, H, [-0.6, names.length - 0.4], [lg(0.5), lg(2.4)], { yticks: [], left: 44, xticks: names.map((n, i) => [i, n]), x: "distance between two fires, km", y: "pairs, against the map of the other summers" }); let s = f.s + rows(f, W, [[lg(0.5), "½"], [0, "same"], [lg(1.5), "× 1.5"], [lg(2), "× 2"]]); const curve = (k, c, w, o = 1) => line(path(names.map((_, i) => f.X(i)), DATA.bySummer[k].past.map((v) => f.Y(lg(v)))), c, w, `opacity="${o}"`); s += Y.filter((k) => k !== y).map((k) => curve(k, "muted", 1.2, 0.55)).join("") + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "f4", 1.6, dashed) + curve(y, "ink", 2.8); DATA.bySummer[y].past.forEach((v, i) => { s += dot(f.X(i), f.Y(lg(v)), "ink", 4.5); }); return [H, s]; });
  key(box, [["ink", "this summer"], ["muted", "the other summers"], ["f4", "no clumps of its own"]]); const out = quiet(box), go = () => { y = Y[when.value]; when.put(); p.redraw(); const d = DATA.bySummer[y]; say(out, `${y}, ${count(d.fires)} fires: pairs at two places less than 1 km apart are `, [`${num(d.past[0], 2)} times`], ` as common as the map of the other summers says, and pairs 20 to 40 km apart ${num(d.past[5], 2)} times.`); }; when.input.oninput = go; go();
}

const FIGURES = { record, guess, curves, recipes, summers };
