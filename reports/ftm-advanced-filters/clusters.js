// ---- tutorial 13.1: clusters
const D = DATA, INKS = ["f1", "f4", "f3", "f2"], KINDS = ["very bright", "bright", "dark", "darkest"];

// ---- where the kinds are
function kinds(box, alt) {
  const tools = make("div", box, "tools"), P = opened(D.photo), K = opened(D.names), { rows, columns } = D.photo; let mode = 1, hit = null;
  const go = picture(box, alt, rows, columns, (i) => { const g = grey(P[i]); if (!mode) return g; const c = rgb(INKS[K[i]]); return g.map((v, k) => 0.35 * v + 0.65 * c[k]); }, (i) => { hit = K[i]; tell(); }); key(box, INKS.map((c, k) => [c, KINDS[k], "dot"])); const out = quiet(box);
  const tell = () => { if (hit == null) return say(out, "Point at the map. Each colour is a kind of ground, and nobody told the computer what they are."); const k = D.kinds[hit]; say(out, `Kind ${hit + 1}, ${KINDS[hit]}: `, [`${count(k.pixels)} pixels`], ` in clean ground, ${num(k.light, 1)} mW per m², nm and sr on average.`); };
  pick(tools, ["photo", "kinds"], 1, (k) => { mode = k; go(); tell(); });
}

// ---- the noise of each kind
function noises(box, alt) {
  let i = 3, f; const top = 2000, p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-0.5, 3.5], [0, top], { yticks: [], left: 48, xticks: KINDS.map((w, k) => [k, w]), x: " ", y: "noise of a clean pixel, ppm m" }); const w = (f.X(1) - f.X(0)) * 0.3;
    return [H, f.s + rules(f, W, [0, 500, 1000, 1500, 2000].map((v) => [v, count(v)])) + D.kinds.map((k, j) => `<rect x="${f.X(j) - w}" width="${w - 2}" y="${f.Y(k.one)}" height="${f.Y(0) - f.Y(k.one)}" fill="var(--muted)" opacity="${j === i ? 0.9 : 0.5}"/><rect x="${f.X(j) + 2}" width="${w - 2}" y="${f.Y(k.own)}" height="${f.Y(0) - f.Y(k.own)}" fill="var(--${INKS[j]})" opacity="${j === i ? 1 : 0.65}"/>`).join("") + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(D.expected)}" y2="${f.Y(D.expected)}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="5 4"/>`]; });
  key(box, [["muted", "with the one filter of the whole city", "dot"], ["f4", "with a filter of its own (in the kind's colour)", "dot"], ["ink", "what the one filter says its noise is"]]); const out = quiet(box), go = () => { p.redraw(); const k = D.kinds[i]; say(out, `${KINDS[i][0].toUpperCase() + KINDS[i].slice(1)} ground: `, [`${about(k.one)} ppm m`], ` with the one filter, ${about(k.own)} with its own. The one filter says ${about(D.expected)} everywhere. The instrument alone makes ${about(k.instrument)}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, 3); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 3); go(); }); go();
}

// ---- a piece of the map
function maps(box, alt) {
  const K = opened(D.piece.names); mapsOf(box, alt, D.maps, [["one", "one filter"], ["own", "a filter for each kind"]], { full: 5, fullWords: "5 noises", tell: (w) => [w === "one" ? "Every reading over the one noise of the city." : "Every reading over the noise of its own kind. The dark strip calms down."], pixel: (v, i) => `This pixel is ${KINDS[K[i]]} ground and reads ${num(v, 1)} noises.` });
}

// ---- leaks put into the city
function chance(box, alt) {
  const names = Object.keys(D.share), C = ["muted", "f3", "f4"];
  curves(box, alt, { x: D.rates, log: true, first: 4, ticks: [[100], [300], [1000], [3000]], xlab: "leak, kg/h", ylab: "share of the leaks that are found", y: [0, 1.02], rows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), lines: () => names.map((n, k) => ({ y: D.share[n], colour: C[k], dots: true })), keys: names.map((n, k) => [C[k], D.halves[k].words]), tell: (i) => [`A leak of ${about(D.rates[i])} kg/h is found `, [pc(D.share[names[0]][i], 0)], " of the time with one filter, ", [pc(D.share[names[1]][i], 0)], " with its noise corrected, ", [pc(D.share[names[2]][i], 0)], " with a filter for each kind."] });
}

const FIGURES = { kinds, noises, maps, chance };
