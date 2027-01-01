// ---- tutorial 17.9: from a network's probabilities to masks
const D = DATA, toP = (z) => 1 / (1 + Math.exp(-z)), toZ = (p) => Math.log(p / (1 - p)), nines = (p) => (p > 0.998 ? `${num(p * 100, 2)} %` : p > 0.985 ? `${num(p * 100, 1)} %` : pc(p, 0));

function says(box, alt) {
  const L = D.leaks.map((l) => l.map((q) => ({ ...q, rows: q.map.rows, columns: q.map.columns, Z: opened(q.says), T: bits(q.truth) }))), top = make("div", box, "tools"), tools = make("div", box, "tools"); let j = 0, k = 1, on, go, n = 0; const low = slider(tools, "Draw above", -5, 9, 0.25, toZ(D.strict), (v) => nines(toP(v))), high = slider(tools, "Keep a piece if its surest pixel is above", -5, 9, 0.25, toZ(D.high), (v) => nines(toP(v))), host = make("div", box); key(box, [["ink", "the true plume"], ["f2", "drawn"], ["f1", "how sure the network is", "dot"]]); const out = quiet(box), q = () => L[j][k];
  const calc = () => { const { Z, rows, columns, T } = q(); on = large(grown(Z, rows, columns, low.value, Math.max(high.value, low.value)), rows, columns, 5); if (go) go(); const s = sum(on); if (!s) say(out, ["Nothing"], " is drawn."); else say(out, [`${s} pixels`], ` are drawn, and the plume has ${sum(T)}. The overlap is `, [num(iou(on, T), 2)], "."); };
  for (const s of [low, high]) s.input.addEventListener("input", () => { s.put(); calc(); });
  const show = () => { const c = host.querySelector("canvas"), { rows, columns, Z } = q(), p = Float32Array.from(Z, toP); if (c) c.remove(); go = null; calc(); go = plate(host, alt, rows, columns, () => ({ value: p, full: 1.3, layers: [{ on: q().T, colour: "ink", wide: 2 }, { on, colour: "f2", wide: 3 }] })); };
  pick(top, L[0].map((p) => kgs(p.rate)), 1, (i) => { k = i; if (++n > 1) show(); }); pick(top, ["straight", "bent", "split"], 0, (i) => { j = i; show(); });
}

function trust(box, alt) {
  const A = D.trust.before, B = D.trust.after; const match = () => B[nearest(B.map((t) => t.said), A[i].said)]; let i = 7, f; const curve = (S, c) => line(path(S.map((t) => f.X(t.said)), S.map((t) => f.Y(t.was))), c, 2.3) + S.map((t) => dot(f.X(t.said), f.Y(t.was), c, 4)).join("");
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [0, 1.02], [0, 1.02], { yticks: [], left: 48, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), x: "what the network says", y: "share of these pixels with our gas" }); return [H, f.s + rules(f, W, shareRows) + upright(f, H, f.X(A[i].said), "muted") + line(path([f.X(0), f.X(1)], [f.Y(0), f.Y(1)]), "muted", 1.5, 'stroke-dasharray="5 4"') + curve(A, "f4") + curve(B, "f1")]; });
  key(box, [["f4", "as it comes"], ["f1", "cooled"], ["muted", "an honest forecast"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `Where it says about ${pc(A[i].said, 0)}, `, [pc(A[i].was, 0)], " of the pixels have our gas. Cooled, it says ", [pc(match().said, 0)], ` where ${pc(match().was, 0)} have it.`); };
  hover(p.svg, (x) => { i = nearest(A.map((t) => t.said), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, A.length - 1); go(); }); go();
}

// ---- 40 pixels that are surely plume, and a rim of 400 in doubt
function toy(box, alt) {
  const tools = make("div", box, "tools"), K = 40, M = 400, s = slider(tools, "Chance of each pixel of the rim", 0.02, 0.98, 0.02, 0.3, (v) => pc(v, 0)), dice = (c, q) => (2 * (Math.min(c, K) + Math.max(c - K, 0) * q)) / (c + K + M * q), X = range(4, K + M, 4); let f;
  const p = plot(box, alt, (W) => { const H = 260, q = s.value, y = X.map((c) => dice(c, q)), a = dice(K, q), b = dice(K + M, q); f = frame(W, H, [0, K + M], [0, 1.05], { yticks: [], left: 48, xticks: [0, 100, 200, 300, 400].map((v) => [v, String(v)]), x: "pixels drawn, the surest first", y: "expected Dice" }); say(out, "Only the core gives a Dice of ", [num(a, 2)], ", and core and rim together ", [num(b, 2)], ". So ", [b > a ? "draw the rim" : "leave the rim out"], q < 0.5 && b > a ? `, though each of its pixels is more likely empty than not.` : "."); return [H, f.s + rules(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, String(v)])) + line(path(X.map(f.X), y.map(f.Y)), "f1", 2.5) + dot(f.X(K), f.Y(a), b > a ? "muted" : "f2", 6) + dot(f.X(K + M), f.Y(b), b > a ? "f2" : "muted", 6)]; }); const out = quiet(box);
  key(box, [["f1", "the expected Dice"], ["f2", "the better of the two cuts", "dot"]]); s.input.addEventListener("input", () => { s.put(); p.redraw(); }); p.redraw();
}

function sizes(box, alt) { bySize(box, alt, D.ways); }

const FIGURES = { says, trust, toy, sizes };
