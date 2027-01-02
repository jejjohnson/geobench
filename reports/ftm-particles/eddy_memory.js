// ---- tutorial 5.1: a walk, or a gust with a memory
const D = DATA, X = D.arcs, WHO = { day: `${D.groups.day.count} releases by day`, night: `${D.groups.night.count} at night` };

// ---- twelve particles, with the same gusts in both kinds of run
function paths(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), dt = 4, t = range(0, 400, dt); let seed = 1, kind = 1, now;
  const S = slider(tools, "a gust", 0.1, 1.5, 0.1, D.example.size, (v) => `${num(v, 1)} m/s`), M = slider(tools, "lasts for", 10, 300, 10, D.example.memory, (v) => `${v} s`);
  const wide = (v) => (kind ? spread(v, S.value, M.value) : Math.sqrt(2 * S.value ** 2 * M.value * v));
  const all = () => { const r = normals(seed * 7919), a = Math.exp(-dt / M.value); return range(1, 12, 1).map(() => { let g = S.value * r(), y = 0; return t.map((_, i) => { if (i) { const n = r(), h = a * g + Math.sqrt(1 - a * a) * S.value * n; y += kind ? ((g + h) / 2) * dt : Math.sqrt(2 * S.value ** 2 * M.value * dt) * n; g = h; } return y; }); }); };
  now = all(); const go = curves(host, alt, { x: t, first: nearest(t, 12), ticks: metres(0, 400, 100), xlab: "seconds since it left", ylab: "metres beside the wind's line", y: [-260, 260], rows: metres(-200, 200, 100), lines: () => [{ y: t.map(() => 0), lo: t.map((v) => -1.2816 * wide(v)), hi: t.map((v) => 1.2816 * wide(v)), colour: "f4", width: 0.01 }, ...now.map((y) => ({ y, colour: "f1", width: 1.3 }))], keys: [["f1", "twelve particles"], ["f4", "where 8 of 10 are", "band"]], tell: (i) => { const a = spread(t[i], S.value, M.value), b = Math.sqrt(2 * S.value ** 2 * M.value * t[i]); return [`After ${t[i]} s the cloud is `, [`${times(a)} m wide with a memory`], ` and ${times(b)} m as a walk${t[i] ? `, ${num(b / a, 1)} times as wide` : ""}.`]; } });
  const redo = () => { now = all(); go(); }; sliding([S, M], redo); pick(tools, ["tossing a coin", "gusts with a memory"], 1, (k) => { kind = k; redo(); }); pick(tools, ["these twelve", "twelve others"], 0, (k) => { seed = k ? seed + 1 : 1; redo(); });
}

// ---- early and late
function early(box, alt) {
  const s = D.example.size, m = D.example.memory, t = range(0, 90, 1).map((k) => 10 ** (0.5 + k / 30)), walk = t.map((v) => Math.sqrt(2 * s * s * m * v)), true_ = t.map((v) => spread(v, s, m));
  curves(box, alt, { x: t, log: true, first: nearest(t, 10), ticks: [[10], [100], [1000]], xlab: "seconds since it left", ylab: "width of the cloud, m (σ)", y: [0, 2.9], rows: [1, 10, 100].map((v) => [lg(v), short(v)]), lines: () => [{ y: t.map((v) => lg(s * v)), colour: "ink", dash: true }, { y: walk.map(lg), colour: "f4" }, { y: true_.map(lg), colour: "f1" }], keys: [["f1", "gusts with a memory"], ["f4", "a walk"], ["ink", "one gust for ever"]], tell: (i) => [`After ${about(t[i])} s: `, [`${times(true_[i])} m with a memory`], `, ${times(walk[i])} m as a walk. The walk is ${num(walk[i] / true_[i], 2)} times as wide.`] });
}

// ---- the plain: how wide the plume is, over what the vane alone would make of it
function vane(box, alt) {
  const x = range(0, 60, 1).map((k) => 40 * 25 ** (k / 60)), law = (L) => x.map((v) => spread(v, 1, L) / v);
  views(box, Object.values(WHO), 0, Object.keys(WHO).map((g) => (h) => { const G = D.groups[g], a = G.walk; curves(h, alt, { x, log: true, first: nearest(x, 400), ticks: [[50], [100], [200], [400], [800]], xlab: "metres downwind", ylab: "width over (gusts × distance)", y: [0, 1.5], rows: [0, 0.5, 1, 1.5].map((v) => [v, num(v, 1)]), lines: () => [{ y: x.map(() => 1), colour: "ink", dash: true }, { y: x.map((v) => a / Math.sqrt(v)), colour: "f4" }, { y: law(G.metres), lo: law(G.range[0]), hi: law(G.range[1]), colour: "f1" }], more: (f) => X.map((v, k) => `<line x1="${f.X(lg(v))}" x2="${f.X(lg(v))}" y1="${f.Y(G.likely[0][k])}" y2="${f.Y(G.likely[1][k])}" stroke="var(--ink)" stroke-width="5" opacity="0.25"/>` + dot(f.X(lg(v)), f.Y(G.share[k]), "ink", 4)).join(""), keys: [["ink", "measured, and 8 of 10 releases", "dot"], ["f1", `a gust that lasts for ${num(G.metres, 0)} m`], ["f4", "a walk"], ["ink", "one gust for ever"]], tell: (i) => { const k = nearest(X, x[i]); return [`At ${X[k]} m the middle plume is `, [`${num(G.share[k], 2)} of gusts × distance`], ` wide. The gust with a memory says ${num(spread(X[k], 1, G.metres) / X[k], 2)}, the walk ${num(a / Math.sqrt(X[k]), 2)}.`]; } }); }));
}

// ---- every rule against releases that it has not seen
function judged(box, alt) {
  const words = { metres: "vane, and a gust that lasts so many metres", seconds: "vane, and a gust that lasts so many seconds", vane_power: "vane × a power of the distance", walk: "vane, and a walk", straight: "vane × distance: one gust for ever", power: "a power of the distance, no vane", letters: "Briggs' curves by the letter, no vane" }, tint = { metres: "f1", seconds: "f1", vane_power: "f3", walk: "f4", straight: "ink", power: "f2", letters: "f2" };
  views(box, Object.values(WHO), 0, Object.keys(WHO).map((g) => (h) => { const G = D.groups[g]; rowsOf(h, alt, Object.keys(words).map((k) => ({ words: words[k], half: G.factor[k], likely: G.spread[k], colour: tint[k], k })), { first: 0, x: [1, 2.3], ticks: [1, 1.2, 1.4, 1.6, 1.8, 2, 2.2].map((v) => [v, short(v)]), xlab: "typical factor between said and measured width", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": off by a factor of ", [num(r.half, 2)], `. 8 of 10 redraws of the releases: ${num(r.likely[0], 2)} to ${num(r.likely[1], 2)}.`] }); }));
}

const FIGURES = { paths, early, vane, judged };
