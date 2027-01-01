// ---- tutorial 17.7: an edge that moves
const D = DATA;

function front(box, alt) {
  const top = make("div", box, "tools"), tools = make("div", box, "tools"), P = D.fronts.map((p) => ({ ...p, M: opened(p.map), T: bits(p.truth) })), prices = Object.keys(P[0].steps).sort((a, b) => a - b), rounds = Object.keys(P[0].steps[prices[0]]).map(Number).sort((a, b) => a - b); let k = 0, p = 0, on; const s = slider(tools, "After", 0, rounds.length - 1, 1, 0, (v) => `${rounds[v]} steps`), host = make("div", box); key(box, [["ink", "the true plume"], ["f2", "the edge, and what is inside"]]); const out = quiet(box); let go;
  const calc = () => { on = bits(P[k].steps[prices[p]][rounds[s.value]]); if (go) go(); say(out, `${rounds[s.value]} steps: `, [`${sum(on)} pixels`], " inside, overlap ", [num(iou(on, P[k].T), 2)], "."); }; calc(); go = plate(host, alt, P[0].map.rows, P[0].map.columns, () => ({ value: P[k].M, full: 4, layers: [{ on: P[k].T, colour: "ink", wide: 2 }, { on, colour: "f2", wide: 4, shade: 0.2 }] }));
  s.input.addEventListener("input", () => { s.put(); calc(); }); pick(top, ["an edge costs nothing", "a little", "a lot"], 0, (j) => { p = j; calc(); }); pick(top, P.map((_, i) => `leak ${i + 1}`), 0, (j) => { k = j; calc(); }); const play = button(spaced(tools), "let it move", () => { s.value = 0; calc(); const t = setInterval(() => { if (s.value >= rounds.length - 1) return clearInterval(t); s.value = s.value + 1; calc(); }, still() ? 0 : 450); }); play.style.alignSelf = "end";
}

function price(box, alt) { const P = D.price, S = [[0, "311 kg/h", "f4"], [1, "548 kg/h", "f3"], [3, "1,700 kg/h", "f1"]]; curves(box, alt, { x: P.map((p) => p.length), first: 3, ticks: [0, 0.1, 0.2, 0.3, 0.4].map((v) => [v, String(v)]), xlab: "price of the edge, with the map from 0 to 1", ylab: "overlap with the truth", y: [0, 0.74], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, String(v)]), lines: () => S.map(([k, , c]) => ({ y: P.map((p) => p.by[k]), colour: c, dots: true })), keys: S.map(([, w, c]) => [c, w]), tell: (i) => [`Price ${P[i].length}: the overlap is `, [num(P[i].overlap, 2)], ` over all four sizes. Two lines alone give ${num(D.lines, 2)}.`] }); }

function start(box, alt) { const S = D.start, own = D.price[0].overlap; curves(box, alt, { x: S.map((s) => s.side), first: 2, ticks: [16, 32, 48, 64].map((v) => [v, String(v)]), xlab: "side of the picture, pixels", ylab: "overlap with the truth", y: [0, 0.74], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, String(v)]), lines: () => [{ y: S.map((s) => s.overlap), colour: "f4", dots: true }, { y: S.map(() => own), colour: "f1" }], keys: [["f4", "starts as a chess board"], ["f1", "starts at the mask of 17.3"]], tell: (i) => [`In a picture of ${S[i].side} × ${S[i].side} pixels, a front that starts as a chess board ends at `, [num(S[i].overlap, 2)], ", one that starts at our mask at ", [num(own, 2)], "."] }); }

function worth(box, alt) { bySize(box, alt, D.worth); }

const FIGURES = { front, price, start, worth };
