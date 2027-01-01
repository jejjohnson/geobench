// ---- tutorial 17.12: neighbours that agree
const D = DATA;

// ---- the Ising model, drawn while you watch: no map, only neighbours
function ising(box, alt) {
  const n = 96, top = make("div", box, "tools"), tools = make("div", box, "tools"), b = slider(tools, "How much neighbours want to agree", 0, 1.5, 0.05, 0.5, (v) => num(v, 2)), host = make("div", box); let m = Uint8Array.from({ length: n * n }, () => (Math.random() < 0.5 ? 1 : 0)), on = false, t = 0;
  const go = plate(host, alt, n, n, () => ({ tint: (i) => (m[i] ? ["f1", 0.85] : null) })); key(box, [["f1", "plume", "dot"], ["muted", "ground", "dot"]]); const out = quiet(box);
  const sweep = () => { for (const s of [0, 1]) for (let r = 0; r < n; r++) for (let c = (r + s) % 2; c < n; c += 2) { const i = r * n + c; let d = 0; if (r) d += 2 * m[i - n] - 1; if (r < n - 1) d += 2 * m[i + n] - 1; if (c) d += 2 * m[i - 1] - 1; if (c < n - 1) d += 2 * m[i + 1] - 1; m[i] = Math.random() < 1 / (1 + Math.exp(-b.value * d)) ? 1 : 0; } t++; };
  const tell = () => { let a = 0, k = 0; for (let r = 0; r < n; r++) for (let c = 1; c < n; c++) { a += m[r * n + c] === m[r * n + c - 1]; k++; } go(); say(out, `After ${some(t, "sweep")}, `, [pc(a / k, 0)], " of the neighbours agree, and ", [pc(sum(m) / (n * n), 0)], " of the pixels are plume."); };
  const button = make("button", top); button.type = "button"; button.textContent = "run it"; const loop = () => { if (!on || !box.isConnected) return; for (let k = 0; k < 2; k++) sweep(); tell(); if (t > 1500) { on = false; button.textContent = "run it"; return; } setTimeout(loop, 60); };
  button.addEventListener("click", () => { on = !on; if (on && t > 1400) t = 0; button.textContent = on ? "stop" : "run it"; loop(); }); const again = make("button", top); again.type = "button"; again.textContent = "start from noise"; again.addEventListener("click", () => { m = m.map(() => (Math.random() < 0.5 ? 1 : 0)); t = 0; tell(); }); b.input.addEventListener("input", () => b.put()); for (let k = 0; k < 20; k++) sweep(); tell();
}

// ---- the best mask for some strengths, and draws
function agree(box, alt) {
  const S = D.shown.map((s) => ({ ...s, rows: s.map.rows, columns: s.map.columns, M: opened(s.map), T: bits(s.truth), P: opened(s.chance), K: s.masks.map((m) => bits(m.on)), G: s.draws.map(bits) })), B = D.shown[0].masks.map((m) => m.beta), top = make("div", box, "tools"), host = make("div", box); let k = 1, j = 2, n = 0, go; const looks = [...B.map((b) => `β = ${num(b, 1)}`), "a draw", "the chance"]; let g = 0;
  key(box, [["ink", "the true plume"], ["f2", "drawn"]]); const out = quiet(box), on = () => (j < B.length ? S[k].K[j] : j === B.length ? S[k].G[g] : Uint8Array.from(S[k].P, (v) => (v > 0.5 ? 1 : 0)));
  const show = () => { const s = S[k], c = host.querySelector("canvas"), m = on(), p = j === B.length + 1; if (c) c.remove(); go = plate(host, alt, s.rows, s.columns, () => ({ value: p ? s.P : s.M, full: p ? 1.3 : 6, layers: [{ on: s.T, colour: "ink", wide: 2 }, { on: m, colour: "f2", wide: 3, shade: p ? 0 : 0.2 }] })); const q = groups(m, s.rows, s.columns).sizes.length - 1; say(out, j < B.length ? `The best mask when neighbours want to agree by ${num(B[j], 1)} nats: ` : p ? "The colour is the chance of being plume, and the line where it's one half: " : "One of many masks that fit, press again for another: ", [some(q, "piece")], `, ${some(sum(m), "pixel")}. The overlap is `, [num(iou(m, s.T), 2)], "."); };
  pick(top, S.map((s) => kgs(s.rate)), 1, (i) => { k = i; if (++n > 1) show(); }); pick(top, looks, 2, (i) => { if (i === B.length) g = (g + 1) % S[k].G.length; j = i; show(); });
}

function honest(box, alt) { const H = D.honest, E = H.edges, X = E.slice(1).map((v, i) => (v + E[i]) / 2); curves(box, alt, { x: X, first: Math.floor(X.length / 2), ticks: [10, 30, 50, 70, 90].map((v) => [v, `${v} %`]), xlab: "chance that the samples give", ylab: "share of these pixels with our gas", y: [0, 1.05], rows: shareRows, lines: () => [{ y: H.weak, colour: "f4", dots: true }, { y: H.best, colour: "f1", dots: true }, { y: X.map((v) => v / 100), colour: "muted", dash: true }], keys: [["f4", "β = 1, with a high price"], ["f1", "β = 0.5, without a price"], ["muted", "an honest forecast (dashed)"]], tell: (i) => [`Where the samples say ${E[i]} to ${E[i + 1]} %, `, [pc(H.weak[i], 0)], " of the pixels have our gas with the high price, and ", [pc(H.best[i], 0)], " without one."] }); }

function sizes(box, alt) { bySize(box, alt, D.ways); }

const FIGURES = { ising, agree, honest, sizes };
