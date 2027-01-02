// ---- tutorial 5.2: gusts that change with height
const D = DATA, X = D.arcs, WHO = { day: `${D.releases.day} releases by day`, night: `${D.releases.night} at night` }, TINT = { plumax: "f4", flexpart: "f2", law: "f1", walk: "f3", letters: "ink" };
const SAID = { plumax: "plumax's recipe", flexpart: "FLEXPART's memory", law: "the gradient's recipe", walk: "the same, as a walk", letters: "Briggs' curves" };

// ---- how strong the gusts are, and how long they last
function recipes(box, alt) {
  const M = D.mixed, kinds = ["plumax", "flexpart", "law"], rows = [0.1, 1, 10, 100].map((v) => [v, short(v)]), first = nearest(M.z.map(lg), lg(2));
  views(box, ["how long a gust lasts", "how strong it is"], 0, [
    (h) => tower(h, alt, { z: M.z, log: true, first, zrows: rows, x: [-1.5, 2.6], xticks: [0.1, 1, 10, 100].map((v) => [lg(v), short(v)]), xlab: "memory of the gusts up and down, s", height: 290, lines: () => kinds.map((k) => ({ v: M.curves[k].memory.map(lg), colour: TINT[k] })), keys: kinds.map((k) => [TINT[k], SAID[k]]), tell: (i) => [`At ${short(M.z[i])} m a gust up or down lasts `, [`${times(M.curves.plumax.memory[i])} s in plumax`], `, ${times(M.curves.flexpart.memory[i])} s in FLEXPART and ${times(M.curves.law.memory[i])} s by the gradient.`] }),
    (h) => tower(h, alt, { z: M.z, log: true, first, zrows: rows, x: [0, 1.25], xticks: [0, 0.5, 1].map((v) => [v, num(v, 1)]), xlab: "gusts up and down, m/s (σ)", height: 290, lines: () => [{ v: M.curves.plumax.size, colour: "ink" }], keys: [["ink", "Hanna, the same in all three"]], tell: (i) => [`At ${short(M.z[i])} m the gusts up and down are `, [`${num(M.curves.plumax.size[i], 2)} m/s`], "."] }),
  ]);
}

// ---- air that is mixed must stay so
function mixed(box, alt) {
  const M = D.mixed, tools = make("div", box, "tools"), host = make("div", box), plans = { memory: "gusts with a memory", walk: "a walk" }; let who = "memory", help = 1, when = M.times.length - 2, go;
  const now = () => M.runs[who + (help ? "" : ", blind")][when], mid = M.edges.slice(1).map((v, i) => (v + M.edges[i]) / 2);
  const bars = (f) => now().map((v, i) => `<rect x="${f.X(0)}" y="${f.Y(M.edges[i + 1])}" width="${(f.X(Math.min(v, 2.4)) - f.X(0)).toFixed(1)}" height="${Math.max(f.Y(M.edges[i]) - f.Y(M.edges[i + 1]) - 1, 1).toFixed(1)}" fill="var(--f1)" opacity="0.6"/>`).join("");
  go = tower(host, alt, { z: mid, first: 0, y: [0, 1], zrows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(v * M.top, 0)]), x: [0, 2.5], xticks: [0, 1, 2].map((v) => [v, String(v)]), xlab: "gas in the layer, over an even mixture", height: 290, lines: () => [{ v: mid.map(() => 1), colour: "ink", dash: true }], more: bars, keys: [["f1", "the gas in each layer"], ["ink", "evenly mixed"]], tell: (i) => [`Layer from ${num(M.edges[i] * M.top, 0)} to ${num(M.edges[i + 1] * M.top, 0)} m: `, [`${num(now()[i], 2)} times`], ` the gas of an even mixture, after ${M.times[when + 1] / 60} minutes.`] });
  pick(tools, Object.values(plans), 0, (k) => { who = Object.keys(plans)[k]; go(); }); pick(tools, ["with the push", "without it"], 0, (k) => { help = 1 - k; go(); }); pick(tools, M.times.slice(1).map((v) => `${v / 60} min`), when, (k) => { when = k; go(); });
}

// ---- the plain: gas at the samplers, said over measured
function plain(box, alt) {
  const sides = [0.25, 0.5, 1, 2, 4].map((v) => [lg(v), v < 1 ? `÷ ${1 / v}` : v === 1 ? "1" : `× ${v}`]), named = { plumax: "plumax", flexpart: "flexpart", law: D.law, walk: D.walk, letters: "letters" };
  views(box, Object.values(WHO), 0, Object.keys(WHO).map((g) => (h) => { const tools = make("div", h, "tools"), host = make("div", h), G = D.groups[g]; let who = "plumax", go; const R = () => G[named[who]];
    go = curves(host, alt, { x: X, log: true, first: 2, ticks: X.map((v) => [v, String(v)]), xlab: "metres downwind", ylab: "gas at 1.5 m: said over measured", y: [lg(0.17), lg(6)], rows: sides, lines: () => [{ y: X.map(() => lg(2)), colour: "muted", dash: true }, { y: X.map(() => lg(0.5)), colour: "muted", dash: true }, { y: R().by_arc.map(lg), lo: R().likely[0].map(lg), hi: R().likely[1].map(lg), colour: TINT[who] }], keys: [["ink", "the middle release, and 8 of 10 of them", "band"], ["muted", "a factor of two"]], tell: (i) => [`${SAID[who][0].toUpperCase() + SAID[who].slice(1)} at ${X[i]} m: `, [`${num(R().by_arc[i], 2)} times`], ` the measured gas. Over all arcs ${pc(R().twofold, 0)} are within a factor of two.`] });
    pick(tools, Object.values(SAID), 0, (k) => { who = Object.keys(SAID)[k]; go(); }); }));
}

// ---- the towers at 100 m
function towers(box, alt) {
  const T = D.towers, E = T.edges, mid = E.slice(1).map((v, i) => Math.sqrt(v * E[i])), lines = ["plumax", "law"];
  views(box, T.rows.map((r) => r.words), 0, T.rows.map((r) => (h) => { const at = (k) => r[k].map((v) => 1000 * v), most = Math.max(...at("seen"), ...lines.flatMap(at)), step = most > 120 ? 50 : most > 50 ? 20 : 10;
    tower(h, alt, { z: mid, first: 1, y: [0, 20], zrows: [0, 5, 10, 15, 20].map((v) => [v, String(v)]), x: [0, most * 1.05], xticks: range(0, most, step).map((v) => [v, num(v, 0)]), xlab: "gas over the leak, 0.001 s/m²", height: 280, lines: () => lines.map((k) => ({ v: at(k).map((v, i) => (mid[i] <= 20 ? v : null)), colour: TINT[k] })), more: (f) => T.heights.map((z, i) => dot(f.X(1000 * r.seen[i]), f.Y(z), "ink", 4)).join(""), keys: [["ink", "the samplers on the towers", "dot"], ...lines.map((k) => [TINT[k], SAID[k]])], tell: (i) => [`Release ${r.run}, ${num(mid[i], 1)} m up: `, [`${num(at("plumax")[i], 0)} by plumax's recipe`], `, ${num(at("law")[i], 0)} by the gradient's, and ${num(1000 * between(T.heights, r.seen, mid[i]), 0)} on the towers.`] }); }));
}

const FIGURES = { recipes, mixed, plain, towers };
