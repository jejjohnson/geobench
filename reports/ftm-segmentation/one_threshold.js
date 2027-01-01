// ---- tutorial 17.2: one line for a whole map
const D = DATA, F = Object.entries(D.field).map(([k, f]) => { const truth = opened(f.truth); return { rows: f.map.rows, columns: f.map.columns, map: blur(opened(f.map), f.map.rows, f.map.columns, 1.25), truth, on: Uint8Array.from(truth, (v) => (v > 0 ? 1 : 0)) }; }), TOLD = ["Leaks of 311 kg/h", "Leaks of 548 kg/h", "Leaks of 1,700 kg/h"];

// ---- a piece of desert with many leaks
function field(box, alt) {
  const top = make("div", box, "tools"), tools = make("div", box, "tools"); let k = 1, mask, go; const s = slider(tools, "The line, in noises", -0.2, 3, 0.05, 1.4, (v) => num(v, 2)), host = make("div", box), f = () => F[k]; key(box, OUTLINES); const out = quiet(box);
  const calc = () => { const { map, rows, columns, truth, on } = f(); mask = large(above(map, s.value), rows, columns, 5); const g = groups(mask, rows, columns), hit = new Set(), seen = new Set(), all = new Set(); for (let i = 0; i < mask.length; i++) { if (truth[i]) all.add(truth[i]); if (mask[i] && truth[i]) { hit.add(g.names[i]); seen.add(truth[i]); } } if (go) go(); say(out, [`${seen.size} of ${all.size} leaks`], " are found, with ", [`${g.sizes.length - 1 - hit.size} pieces`], " where we put no gas. Drawn and true overlap by ", [num(iou(mask, on), 2)], "."); };
  s.input.addEventListener("input", () => { s.put(); calc(); }); calc(); go = plate(host, alt, F[0].rows, F[0].columns, () => ({ value: f().map, full: 2.5, layers: [{ on: f().on, colour: "ink", wide: 2 }, { on: mask, colour: "f2", wide: 2.5, shade: 0.25 }] }));
  pick(top, TOLD, 1, (j) => { k = j; calc(); });
}

// ---- the histogram, with the lines of the rules
function bars(box, alt) {
  const B = D.bars, mid = B.edges.slice(0, -1).map((e, i) => (e + B.edges[i + 1]) / 2), y = (a) => a.map((v) => lg(Math.max(v, 0.8))), lines = D.lines; let j = 0;
  const tools = make("div", box, "tools"), host = make("div", box), go = curves(host, alt, { x: mid, first: nearest(mid, 1.4), ticks: [-2, 0, 2, 4, 6, 8].map((v) => [v, num(v, 0)]), xlab: "the blurred map, noises", ylab: "pixels", left: 50, y: [0, 5], rows: [0, 1, 2, 3, 4].map((e) => [e, count(10 ** e)]), lines: () => [{ y: y(B.ground), colour: "muted" }, { y: y(B.plume), colour: "f1" }], keys: [["muted", "pixels without our gas"], ["f1", "pixels of plumes"]], more: (f, W, H) => `<line x1="${f.X(lines[j].line)}" x2="${f.X(lines[j].line)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--f2)" stroke-width="3"/>`, tell: () => [lines[j].words[0].toUpperCase() + lines[j].words.slice(1) + ": the line is at ", [`${num(lines[j].line, 2)} noises`], ". Without any leak it draws ", [`${count(lines[j].empty.pixels)} pixels`], ` in ${count(lines[j].empty.pieces)} pieces.`] });
  pick(tools, lines.map((l) => l.words), 3, (i) => { j = i; go(); });
}

// ---- Otsu in smaller and smaller pictures
function squares(box, alt) { const S = D.squares; curves(box, alt, { x: S.map((s) => s.side), log: true, first: 2, ticks: [[12], [30], [100], [300]], xlab: "side of the square around the plume, pixels", ylab: " ", y: [0, 1.04], rows: shareRows, lines: () => [{ y: S.map((s) => s.overlap), colour: "f4", dots: true }, { y: S.map((s) => s.same), colour: "muted", dots: true }, { y: S.map((s) => s.share), colour: "f1", dots: true, dash: true }], keys: [["f4", "overlap of Otsu's mask"], ["muted", "of a line at 0.7 noises"], ["f1", "the plume's share of the square (dashed)"]], tell: (i) => [`A square of ${S[i].side} pixels: the plume fills `, [pc(S[i].share, 0)], ", Otsu's line is at ", [`${num(S[i].line, 2)} noises`], ", and the overlap is ", [num(S[i].overlap, 2)], `. A line at 0.7 gets ${num(S[i].same, 2)}.`] }); }

// ---- the line that draws best, by size
function best(box, alt) { const B = D.best, pairs = [[2, "311 kg/h", "f4"], [4, "965 kg/h", "f3"], [6, "3,000 kg/h", "f1"]]; curves(box, alt, { x: B.coarse, first: nearest(B.coarse, 0.7), ticks: [0.5, 1, 1.5, 2, 2.5, 3, 3.5].map((v) => [v, String(v)]), xlab: "the line, in noises", ylab: "overlap with the truth", y: [0, 0.84], rows: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, String(v)]), lines: () => pairs.map(([k, , c]) => ({ y: B.overlap[k], colour: c, dots: true })), keys: pairs.map(([, w, c]) => [c, w]), more: (f, W, H) => `<line x1="${f.X(1.4)}" x2="${f.X(1.4)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--f2)" stroke-width="2"/>` + text(f.X(1.4) + 5, f.T + 12, "ten false pieces", "start"), tell: (i) => [`At ${num(B.coarse[i], 1)} noises: overlaps `, [pairs.map(([k]) => num(B.overlap[k][i], 2)).join(", ")], ", and ", [`${B.false[i]} false pieces`], " in the whole desert."] }); }

function worth(box, alt) { bySize(box, alt, D.worth); }

const FIGURES = { field, bars, squares, best, worth };
