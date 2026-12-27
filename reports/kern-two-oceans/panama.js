// ---- both sides of Panama: a quarter of a degree a cell
const { nx: NX, ny: NY, west: WEST_, south: SOUTH } = DATA.grid, CELL = unpack(DATA.grid.cells, Int16Array), WARM = Array.from(unpack(DATA.grid.warm, Int16Array), (v) => v / 100), WHERE = new Int16Array(NX * NY).fill(-1), READ = DATA.first; CELL.forEach((c, n) => (WHERE[c] = n));
const PLACE = Array.from(CELL, (c) => [WEST_ + 0.25 * (c % NX), SOUTH + 0.25 * Math.floor(c / NX)]), rad = (v) => (v * Math.PI) / 180, EARTH = 6371, comma = (v) => count(v);
const round = (a, b) => { const u = Math.sin(rad(a[1] - b[1]) / 2), v = Math.sin(rad(a[0] - b[0]) / 2); return 2 * EARTH * Math.asin(Math.min(1, Math.sqrt(u * u + Math.cos(rad(a[1])) * Math.cos(rad(b[1])) * v * v))); };
const LINKS = (() => { const all = PLACE.map(() => []); const F = unpack(DATA.links[0], Int16Array), G = unpack(DATA.links[1], Int16Array); F.forEach((a, i) => { const b = G[i], km = round(PLACE[a], PLACE[b]); all[a].push([b, km]); all[b].push([a, km]); }); return all; })();
// Dijkstra: always go on from the nearest place that is not finished
function bySea(from) { const n = PLACE.length, d = new Float64Array(n).fill(Infinity), last = new Int32Array(n).fill(-1), heap = [[0, from]]; d[from] = 0; const up = (i) => { while (i) { const p = (i - 1) >> 1; if (heap[p][0] <= heap[i][0]) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; } }, down = () => { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++; if (heap[i][0] <= heap[c][0]) break; [heap[c], heap[i]] = [heap[i], heap[c]]; i = c; } };
  while (heap.length) { const [v, a] = heap[0], tail = heap.pop(); if (heap.length) { heap[0] = tail; down(); } if (v > d[a]) continue; for (const [b, km] of LINKS[a]) if (v + km < d[b]) { d[b] = v + km; last[b] = a; heap.push([v + km, b]); up(heap.length - 1); } } return { d, last }; }
const OCEAN = (() => { const { d } = bySea(0); return Array.from(d, (v) => (v < Infinity ? 0 : 1)); })();
const MAP = { nx: NX, ny: NY, x: [WEST_ - 0.125, WEST_ + 0.25 * NX - 0.125], y: [SOUTH - 0.125, SOUTH + 0.25 * NY - 0.125], high: (w) => (w * NY) / NX, xticks: [-88, -84, -80, -76].map((v) => [v, `${-v}° W`]), yticks: [4, 8, 12].map((v) => [v, `${v}° N`]), left: 42 };
const land = () => mix(rgb("paper"), rgb("muted"), 0.4), warmColour = () => { const a = rgb("f4"), m = rgb("panel"), b = rgb("f1"); return (v) => mix(m, v < 27 ? a : b, Math.min(1, Math.abs(v - 27) / 4)); };
const onMap = (parent, alt, get, colours, over, tap) => sheet(parent, alt, MAP, (i, j) => WHERE[j * NX + i], () => { const c = colours(), l = land(); return (n) => (n < 0 ? l : c(get(n))); }, over, tap);
const speck = (g, x, y, r = 1.8, c = "ink") => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = ink(c); g.fill(); g.strokeStyle = ink("paper"); g.lineWidth = 0.7; g.stroke(); };
const readings = (g, X, Y) => READ.forEach((n) => speck(g, X(PLACE[n][0]), Y(PLACE[n][1])));
const nearestCell = ([x, y]) => { let best = 0, least = Infinity; PLACE.forEach((p, n) => { const d = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (d < least) { least = d; best = n; } }); return best; };
const BELL = (d, l) => { const a = (Math.sqrt(3) * d) / l; return d === Infinity ? 0 : (1 + a) * Math.exp(-a); };

function map(box, alt) { let hide = false; const m = onMap(box, alt, (n) => WARM[n], () => { const c = warmColour(), e = mix(rgb("paper"), rgb("muted"), 0.12); return (v) => (hide ? e : c(v)); }, (g, X, Y) => { const c = warmColour(); if (!hide) return readings(g, X, Y); READ.forEach((n) => { speck(g, X(PLACE[n][0]), Y(PLACE[n][1]), 5); g.fillStyle = `rgb(${c(WARM[n])})`; g.fill(); }); }); scale(box, "23 °C", "31 °C", (t) => warmColour()(23 + 8 * t)); choose(make("div", box, "tools"), [["all", "The whole sea"], ["read", "What we read"]], "all", (k) => { hide = k === "read"; m.redraw(); })(); }

// ---- the reach of one place, over land and by sea
function reach(box, alt) {
  const tools = make("div", box, "tools"), L = slider(tools, "Length", 100, 800, 20, 300, (v) => `${v} km`), [a, b] = halves(box, ["Straight, over land", "By sea"]); let from = nearestCell([-80.375, 8.125]), to = nearestCell([-81.375, 7.625]), sea = bySea(from), over = PLACE.map((p) => round(p, PLACE[from]));
  const blue = () => { const l = rgb("panel"), h = rgb("f4"); return (v) => mix(l, h, v); }, line_ = (g, X, Y, way) => { g.strokeStyle = ink("f1"); g.lineWidth = 2; g.beginPath(); way.forEach((n, i) => (i ? g.lineTo(X(PLACE[n][0]), Y(PLACE[n][1])) : g.moveTo(X(PLACE[n][0]), Y(PLACE[n][1])))); g.stroke(); }, ends = (g, X, Y) => { speck(g, X(PLACE[from][0]), Y(PLACE[from][1]), 5, "ink"); speck(g, X(PLACE[to][0]), Y(PLACE[to][1]), 4, "f1"); }, route = () => { const w = [to]; while (sea.last[w[w.length - 1]] >= 0) w.push(sea.last[w[w.length - 1]]); return w; };
  const out = quiet(box), tap = (p, press) => { const n = nearestCell(p); if (press) { from = n; sea = bySea(from); over = PLACE.map((q) => round(q, PLACE[from])); } else if (n === to) return; else to = n; go(); };
  const one = onMap(a, alt, (n) => BELL(over[n], L.value), blue, (g, X, Y) => { line_(g, X, Y, [from, to]); ends(g, X, Y); }, tap), two = onMap(b, "The same place, but the likeness only spreads over the sea and stops at the land bridge", (n) => BELL(sea.d[n], L.value), blue, (g, X, Y) => { if (sea.d[to] < Infinity) line_(g, X, Y, route()); ends(g, X, Y); }, tap);
  const go = () => { one.redraw(); two.redraw(); say(out, "From the black dot to the orange one: straight ", [`${comma(over[to])} km`], ", by sea ", [sea.d[to] < Infinity ? `${comma(sea.d[to])} km` : "no way on this map"], `. The kernel says ${num(BELL(over[to], L.value), 2)} and ${num(BELL(sea.d[to], L.value), 2)}.`); };
  scale(box, "0, nothing in common", "1, the same", (t) => blue()(t)); L.input.oninput = () => { L.put(); go(); }; go();
}

// ---- degrees, a flat map and the globe
function globe(box, alt) {
  const tools = make("div", box, "tools"); let step = 60; const F = range(0, 88, 1), one = 111.195, KIND = { degrees: ["muted", "degrees, as if they were all equal", () => one * step], flat: ["f3", "flat map", (l) => one * step * Math.cos(rad(l))], round: ["f4", "along the surface", (l) => round([0, l], [step, l])], chord: ["f2", "through the Earth", (l) => 2 * EARTH * Math.sin(round([0, l], [step, l]) / (2 * EARTH))] };
  const p = plot(box, alt, (W) => { const top = one * step * 1.08, unit = [20, 50, 200, 500, 2000, 5000, 10000].find((u) => top / u <= 6), f = frame(W, 280, [0, 90], [0, top], { left: 52, yticks: range(0, Math.floor(top / unit), 1).map((k) => k * unit), xticks: [[0, "0°"], [30, "30° N"], [60, "60° N"], [89, "90° N"]], x: "latitude of both places", y: "distance, km" }); return [280, f.s + Object.values(KIND).map(([c, , get]) => line(path(F.map(f.X), F.map((l) => f.Y(get(l)))), c, 2.2)).join("")]; }); key(box, Object.values(KIND)); const out = quiet(box);
  choose(tools, [["1", "1° apart"], ["10", "10°"], ["60", "60°"], ["180", "180°"]], "60", (k) => { step = +k; p.redraw(); say(out, `Two places at 60° N, ${k}° apart in longitude: `, [Object.entries(KIND).map(([, [, w, get]], i) => `${comma(get(60))} km ${["in degrees", "on a flat map", "along the surface", "through the Earth"][i]}`).join(", ")], "."); })();
}

// ---- the same readings and the same kernel, with three distances
function guess(box, alt) {
  const tools = make("div", box, "tools"), G = DATA.guesses, WORD = { round: "Straight, over land", apart: "Straight, but no land crossing", sea: "By sea" }; let id = "round", what = "map"; const value = Object.fromEntries(Object.entries(G).map(([k, v]) => [k, Array.from(unpack(v.guess, Int16Array), (q) => q / 100)])), errors = () => { const a = rgb("f4"), m = rgb("panel"), b = rgb("f1"); return (v) => mix(m, v < 0 ? a : b, Math.min(1, Math.abs(v) / 3)); };
  const m = onMap(box, alt, (n) => (what === "map" ? value[id][n] : value[id][n] - WARM[n]), () => (what === "map" ? warmColour() : errors()), readings), out = quiet(box), go = () => { m.redraw(); say(out, `${WORD[id]}, 2018: error `, [`${num(G[id].error, 2)} °C`], what === "map" ? ". Blue is 23 °C and orange 31 °C." : ". Orange: the guess is too warm, up to 3 °C. Blue: too cold."); };
  choose(tools, Object.entries(WORD), id, (k) => { id = k; go(); })(); choose(tools, [["map", "The guess"], ["error", "Guess minus truth"]], what, (k) => { what = k; go(); })();
}

const FIGURES = { map, globe, reach, guess };
