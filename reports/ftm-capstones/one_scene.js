// ---- tutorial 35.1: one picture, from light to kilograms an hour
const D = DATA, S = D.picture, LEAK = D.leak, CHAIN = D.budget, side = D.finds[0].gas.columns, kgs = (v) => `${num(v, 1)} kg`;
const gasInk = (g, t) => { const o = rgb("f1"), b = rgb("f4"), p = rgb("panel"), a = clamp(Math.abs(t), 0, 1), c = t > 0 ? o : b; return p.map((v, k) => v + (c[k] - v) * a); };
const halves2 = (box) => { const w = make("div", box); Object.assign(w.style, { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px" }); return [make("div", w), make("div", w)]; };

// every find: the picture, then the one that is picked, and how much of it is methane
function finds(box, alt) {
  const F = D.finds.map((f) => ({ ...f, g: opened(f.gas), p: opened(f.light) })), G = opened(D.map), P = opened(D.photo), { rows, columns } = D.map; let k = 0, mode = 0;
  const tools = make("div", box, "tools"), wrap = make("div", box); wrap.style.position = "relative";
  const go = picture(wrap, alt, rows, columns, (i) => (mode ? grey(P[i]) : gasInk(0, G[i] / 400)), (i) => { const r = Math.floor(i / columns), c = i % columns; k = F.reduce((b, f, j) => { const d = (q) => Math.hypot(F[q].at[0] / D.step - r, F[q].at[1] / D.step - c); return d(j) < d(b) ? j : b; }, 0); all(); });
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.setAttribute("viewBox", `0 0 ${columns} ${rows}`); Object.assign(svg.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none" }); wrap.append(svg);
  const rings = () => { svg.innerHTML = F.map((f, j) => `<circle cx="${f.at[1] / D.step}" cy="${f.at[0] / D.step}" r="${j === k ? 8 : 5}" fill="none" stroke="var(--${f.share > D.least ? "f2" : "ink"})" stroke-width="${j === k ? 2.4 : 1.1}"/>`).join(""); };
  key(box, [["f1", "gas", "dot"], ["f4", "less than none", "dot"], ["ink", "a find"], ["f2", "the one that stays"]]);
  const [a, b] = halves2(box), near = picture(a, "the gas around the find", side, side, (i) => gasInk(0, F[k].g[i] / 1200), () => {}), ground = picture(b, "the ground around the find", side, side, (i) => grey((F[k].p[i] - 50) / 1.1), () => {});
  let f; const p = plot(box, "the share of each find that methane explains", (W) => { const H = 96; f = frame(W, H, [0, 1], [0, 1], { yticks: [], left: 8, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), x: "explained by methane", y: " " }); return [H, f.s + `<line x1="${f.X(D.least)}" x2="${f.X(D.least)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + D.below.map((v) => dot(f.X(v), f.Y(0.25), "muted", 3)).join("") + F.map((q, j) => dot(f.X(q.share), f.Y(0.68), q.share > D.least ? "f2" : "f1", j === k ? 7 : 4)).join("")]; });
  key(box, [["f1", "finds", "dot"], ["muted", "finds in the upside-down map", "dot"]]); const out = quiet(box);
  const all = () => { rings(); near(); ground(); p.redraw(); const q = F[k]; say(out, `Find ${k + 1} of ${F.length}: ${q.pixels} pixels, ${num(q.score, 0)} noises high. Methane explains `, [pc(q.share, 0)], ` of what is odd about its light${q.share > D.least ? ", so it stays." : "."}`); };
  pick(tools, ["gas", "photo"], 0, (m) => { mode = m; go(); }); near(); ground(); arrows(p.svg, (d) => { k = clamp(k + d, 0, F.length - 1); all(); });
  const step = make("div", box, "tools"); button(step, "previous find", () => { k = (k + F.length - 1) % F.length; all(); }); button(step, "next find", () => { k = (k + 1) % F.length; all(); }); all();
}

// the light of the last find over that of the ground beside it
function light(box, alt) {
  const L = LEAK.light, h = (v) => v.map((x) => 100 * x);
  curves(box, alt, { x: L.nm, ticks: [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), xlab: "wavelength, nm", ylab: "light over the ground beside", y: [-3.2, 2.2], rows: [-3, -2, -1, 0, 1, 2].map((v) => [v, `${num(v, 0)} %`]), first: nearest(L.nm, 2317), lines: () => [{ y: L.nm.map(() => 0), lo: h(L.usual.map((v) => -v)), hi: h(L.usual), colour: "muted", width: 1 }, { y: h(L.made), colour: "f4", dash: true }, { y: h(L.with_pad), colour: "f2", dash: true }, { y: h(L.seen), colour: "f1" }], keys: [["f1", "seen"], ["f4", "what the gas should do"], ["f2", "the gas, over a pad"], ["muted", "usual difference", "band"]], tell: (i) => [`At ${num(L.nm[i], 0)} nm the find is `, [`${num(100 * L.seen[i], 2)} %`], ` from the ground beside it. So much gas should give ${num(100 * L.made[i], 2)} %, and over a pale pad ${num(100 * L.with_pad[i], 2)} %.`] });
}

// the outline, its kilograms and its length
function outline(box, alt) {
  const R = LEAK.lines, g = opened(D.finds[0].gas), tools = make("div", box, "tools"); let first = R.findIndex((r) => r.line === 2); const s = slider(tools, "Line of the outline", 0, R.length - 1, 1, first, (v) => `${num(R[v].line, 1)} noises`);
  const go = picture(box, alt, side, side, (i) => { const m = R[s.value].mask, on = m[i] === "1", r = Math.floor(i / side), c = i % side, rim = on && [[0, 1], [1, 0], [0, -1], [-1, 0]].some(([a, b]) => m[(r + a) * side + c + b] !== "1"); return rim ? rgb("ink") : gasInk(0, g[i] / 1500); }, () => {});
  const out = quiet(box), all = () => { s.put(); go(); const r = R[s.value]; say(out, `The outline holds `, [kgs(r.mass)], ` and is ${num(r.length, 0)} m long. In HRRR's wind of ${num(D.wind.wind, 1)} m/s that's `, [kgh(r.rate)], "."); }; s.input.addEventListener("input", all); all();
}

// a rate for each wind, and how likely each wind is
function wind(box, alt) {
  const V = D.speeds, near = V.wind.map((v, i) => i).filter((i) => V.wind[i] <= 8), X = near.map((i) => V.wind[i]), c = near.map((i) => V.chance[i]), top = Math.max(...c);
  curves(box, alt, { x: X, ticks: [0, 2, 4, 6, 8].map((v) => [v, String(v)]), xlab: "wind at 10 m, m/s", ylab: "kg/h", y: [0, 1700], rows: [0, 500, 1000, 1500].map((v) => [v, count(v)]), first: nearest(X, D.wind.wind), lines: () => [{ y: c.map((v) => (v / top) * 800), lo: c.map(() => 0), hi: c.map((v) => (v / top) * 800), colour: "f4", width: 1.4 }, { y: near.map((i) => V.rate[i]), colour: "f1" }], more: (f, W, H) => [D.wind.wind, D.wind.airports.midland.wind, D.wind.airports.odessa.wind].map((v) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${H - f.B - 10}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="2"/>`).join(""), keys: [["f1", "the rate"], ["f4", "how likely the wind is", "band"], ["ink", "two airports, and HRRR"]], tell: (i) => [`In a wind of ${num(X[i], 1)} m/s the same picture means `, [kgh(V.rate[near[i]])], "."] });
}

// the error bar with any of its links made perfect
function bar(box, alt) {
  const B = CHAIN, E = B.edges, words = { light: "light to gas", picture: "noise and outline", shape: "ragged plume", wind: "wind" }, tools = make("div", box, "tools"), on = B.names.map(() => true), top = Math.max(...B.shares.slice(0, -1).flatMap((s, k) => ([0, 1, 2, 4, 8].includes(k) ? s.bars : [0]))), note = make("div", tools); note.textContent = "Errors that count:"; note.className = "label";
  const ours = D.catalogue[0]; let f; const now = () => B.shares[on.reduce((a, v, i) => a + (v ? 0 : 2 ** i), 0)];
  const all = []; B.names.forEach((n, i) => { const b = button(tools, words[n], () => { on[i] = !on[i]; b.setAttribute("aria-pressed", on[i]); go(); }); b.setAttribute("aria-pressed", "true"); all.push(b); });
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [lg(100), lg(3200)], [0, 1.08], { yticks: [], left: 10, xticks: [100, 300, 1000, 3000].map((v) => [lg(v), count(v)]), x: "kg/h", y: " " }); const s = now(), t = Math.max(top, ...s.bars); return [H, f.s + s.bars.map((v, k) => `<rect x="${f.X(lg(E[k]))}" width="${f.X(lg(E[k + 1])) - f.X(lg(E[k])) - 0.6}" y="${f.Y(Math.min(v / t, 1))}" height="${f.Y(0) - f.Y(Math.min(v / t, 1))}" fill="var(--f1)" opacity="0.55"/>`).join("") + `<line x1="${f.X(lg(s.likely[0]))}" x2="${f.X(lg(s.likely[1]))}" y1="${f.Y(1.04)}" y2="${f.Y(1.04)}" stroke="var(--f1)" stroke-width="4"/>` + dot(f.X(lg(s.half)), f.Y(1.04), "f1", 6) + `<line x1="${f.X(lg(ours.rate - 1.645 * ours.error))}" x2="${f.X(lg(ours.rate + 1.645 * ours.error))}" y1="${f.Y(0.94)}" y2="${f.Y(0.94)}" stroke="var(--f4)" stroke-width="4"/>` + dot(f.X(lg(ours.rate)), f.Y(0.94), "f4", 6)]; });
  key(box, [["f1", "our rate, 90 %"], ["f4", "Carbon Mapper's, 90 %"]]); const out = quiet(box), go = () => { p.redraw(); const s = now(), n = on.filter((v) => v).length; say(out, n === 4 ? "With every error: " : n ? `With ${B.names.filter((_, i) => on[i]).map((v) => words[v]).join(", ")} alone: ` : "With perfect links: ", [kgh(s.half)], n ? `, 90 % between ${count(Number(s.likely[0].toPrecision(3)))} and ${count(Number(s.likely[1].toPrecision(3)))}.` : "."); }; go();
}

// leaks of a known size through the same chain
function exam(box, alt) {
  const T = D.tests, E = D.exam; let i = Math.floor(T.length / 2), f;
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [lg(85), lg(6000)], [lg(40), lg(12000)], { yticks: [], left: 48, xticks: [100, 300, 1000, 3000].map((v) => [lg(v), count(v)]), x: "the leak that was put in, kg/h", y: "our bar, kg/h" }); return [H, f.s + rules(f, W, [100, 300, 1000, 3000, 10000].map((v) => [lg(v), count(v)])) + line(path([f.X(lg(85)), f.X(lg(6000))], [f.Y(lg(85)), f.Y(lg(6000))]), "ink", 1.4, 'stroke-dasharray="5 4"') + T.map((t, k) => { const ok = t[0] >= t[1] && t[0] <= t[3], c = ok ? "f4" : "f2"; return `<line x1="${f.X(lg(t[0]))}" x2="${f.X(lg(t[0]))}" y1="${f.Y(lg(t[1]))}" y2="${f.Y(lg(t[3]))}" stroke="var(--${c})" stroke-width="${k === i ? 4 : 2}" opacity="${k === i ? 1 : 0.6}"/>` + dot(f.X(lg(t[0])), f.Y(lg(t[2])), c, k === i ? 5 : 2.5); }).join("")]; });
  key(box, [["f4", "holds the leak"], ["f2", "misses it"]]); const out = quiet(box), go = () => { p.redraw(); const t = T[i]; say(out, `A leak of ${kgh(t[0])} gave `, [kgh(t[2])], `, 90 % between ${short(t[1])} and ${short(t[3])}. Of ${count(E.count)} such tests, `, [pc(E.holds[2], 0)], ` hold the leak; ${pc(E.no_wind[2], 0)} if the wind is taken as exact.`); };
  hover(p.svg, (x) => { i = nearest(T.map((t) => lg(t[0])), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, T.length - 1); go(); }); go();
}

const FIGURES = { finds, light, outline, wind, bar, exam };
