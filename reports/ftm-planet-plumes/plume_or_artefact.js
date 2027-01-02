// ---- tutorial 34.2: real gas, or a trick of the ground?
const D = DATA, S = D.shown, half = S.length / 2, where = (s) => `${num(Math.abs(s.latitude), 1)}° ${s.latitude < 0 ? "S" : "N"}, ${num(Math.abs(s.longitude), 1)}° ${s.longitude < 0 ? "W" : "E"}`;
const labels = S.map((_, k) => (k < half ? `plume ${k + 1}` : `artefact ${k - half + 1}`));
function tileOf(parent, alt, map, full, act) { const V = opened(map); return picture(parent, alt, map.rows, map.columns, (i) => { const v = V[i]; if (v < -8 * (full > 9 ? 15 : 1)) return rgb("panel"); const t = clamp(v / full, -1, 1), a = rgb("paper"), b = rgb(t > 0 ? "f1" : "f4"); return a.map((c, j) => c + (b[j] - c) * Math.abs(t)); }, act); }

// ---- the methane beside what lies under it
function pair(box, alt) {
  const names = { gas: "methane", misfit: "misfit", ground: "bright ground" };
  views(box, labels, 0, S.map((s) => (h) => { const g = make("div", h); Object.assign(g.style, { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.5rem" }); Object.entries(names).forEach(([k, w]) => { const cell = make("div", g); make("div", cell, "say", w); const held = make("div", cell), ring = make("div", held); held.style.position = "relative"; tileOf(held, `${alt}. ${w}`, s.maps[k], k === "gas" ? 50 : 1.5, () => {})(); Object.assign(ring.style, { position: "absolute", pointerEvents: "none", border: "2px solid var(--ink)", borderRadius: "3px", top: pc(s.patch[0], 1).replace(" ", ""), left: pc(s.patch[1], 1).replace(" ", ""), height: pc(s.patch[2], 1).replace(" ", ""), width: pc(s.patch[3], 1).replace(" ", "") }); }); key(h, [["f1", "more", "dot"], ["f4", "less", "dot"], ["panel", "no reading", "dot"]]); say(make("div", h, "say"), `The box holds the patch of the find, at ${where(s)}. `, [`The model gives it a chance of ${pc(s.said, 0)} to be a plume.`]); }));
}

// ---- the models, on tiles dealt at random and on squares of the globe never seen
function models(box, alt) {
  const words = { forest: "forest of questions", line: "weighted sum of clues", "only the misfit": "forest, only the misfit", "without the misfit": "forest, without the misfit", "only the gas itself": "forest, only the gas", place: "forest, only latitude and longitude" }, tint = { forest: "f1", line: "f3", place: "f4" };
  const of = (how) => (h) => rowsOf(h, alt, [...Object.keys(words).map((k) => ({ words: words[k], half: D.scores[k][how][0], likely: [-1.645, 1.645].map((z) => D.scores[k][how][0] + z * D.spread[k][how][0]), colour: tint[k] || "ink" })), { words: "the first network", half: D.eye[0], likely: [D.eye[0], D.eye[0]], colour: "f2" }], { first: 0, x: [0.47, 1.03], ticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, pc(v, 0)]), xlab: "pairs in the right order", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": of a real plume and a false one, it gives the real one the higher score in ", [pc(r.half, 1)], " of all pairs."] });
  views(box, ["places it has never seen", "tiles dealt at random"], 0, [of("apart"), of("shuffled")]);
}

// ---- how much each kind of clue moved the answer
function reasons(box, alt) {
  views(box, labels, half, S.map((s) => (h) => { const W = Object.entries(s.why), out = quiet(h); let i = W.reduce((b, w, k) => (Math.abs(w[1]) > Math.abs(W[b][1]) ? k : b), 0), f; const high = 38;
    const p = plot(h, alt, (w) => { const H = W.length * high + 46; f = frame(w, H, [-0.65, 0.65], [0, W.length], { yticks: [], left: 8, top: 6, xticks: [-0.6, -0.3, 0, 0.3, 0.6].map((v) => [v, (v > 0 ? "+" : "") + num(100 * v, 0)]), x: "points that it adds to the chance of a plume", y: " " }); return [H, f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)"/>` + W.map(([k, v], j) => { const y = 6 + j * high; return text(8, y + 13, k, "start", "ink") + `<rect x="${Math.min(f.X(0), f.X(v))}" y="${y + 18}" width="${Math.abs(f.X(v) - f.X(0))}" height="11" fill="var(--${v > 0 ? "f1" : "f4"})"/>`; }).join("")]; });
    h.append(out); const go = () => { const [k, v] = W[i]; say(out, `The usual tile starts at ${pc(D.usual, 0)}, and this one ends at ${pc(s.said, 0)}. `, [`${k[0].toUpperCase() + k.slice(1)}: ${v > 0 ? "+" : "−"}${num(Math.abs(100 * v), 0)} points.`]); }; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, W.length - 1); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); go(); }));
}

const FIGURES = { pair, models, reasons };
