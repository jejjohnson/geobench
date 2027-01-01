// ---- tutorial 21.3: two satellites that are both a little wrong
const D = DATA, { rows, columns } = D.picture, phi2 = (k) => 2 * bell(k) - 1, FAR = 1.96, share = (v, d = 0) => pc(v, d);

// ---- mornings
function mornings(box, alt) {
  const M = D.mornings, n = M.said[0].length, q = D.rate; let i = 9, way = "noise", f; const tools = make("div", box, "tools"), high = 11;
  const holds = (k) => Math.abs(M[way][0][k] - q) < FAR * M[way][1][k];
  const p = plot(box, alt, (W) => { const H = n * high + 52; f = frame(W, H, [0.68, 1.32], [0, n], { yticks: [], left: 8, top: 8, xticks: [0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3].map((v) => [v, v === 1 ? "true" : num(v, 1)]), x: "leak over the true one", y: " " }); const y = (k) => 8 + (k + 0.5) * high;
    return [H, f.s + `<rect x="0" width="${W}" y="${y(i) - high / 2}" height="${high}" fill="var(--panel)"/>` + `<line x1="${f.X(1)}" x2="${f.X(1)}" y1="8" y2="${8 + n * high}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + range(0, n - 1, 1).map((k) => { const m = M[way][0][k] / q, b = (FAR * M[way][1][k]) / q, c = holds(k) ? "f3" : "f1"; return `<line x1="${f.X(Math.max(m - b, 0.68))}" x2="${f.X(Math.min(m + b, 1.32))}" y1="${y(k)}" y2="${y(k)}" stroke="var(--${c})" stroke-width="5" opacity="0.45" stroke-linecap="round"/>` + dot(f.X(m), y(k), c, 3) + M.said.map((s, j) => `<path d="M${f.X(s[k] / q)},${y(k) - 4}v8" stroke="var(--${j ? "f2" : "f4"})" stroke-width="2"/>`).join(""); }).join("")]; });
  key(box, [["f4", "satellite A says"], ["f2", "satellite B says"], ["f3", "the two together, bar holds the truth", "dot"], ["f1", "bar misses the truth", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const hit = range(0, n - 1, 1).filter(holds).length; say(out, `The bar holds the true leak on `, [`${hit} of ${n} pairs`], `. Over many: ${share(D.ways[way].holds)}, and it promises 95 %. Here A says ${about(M.said[0][i])} and B ${about(M.said[1][i])} kg/h, together ${about(M[way][0][i])} ± ${about(FAR * M[way][1][i])}.`); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 8) / high), 0, n - 1); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, n - 1); go(); });
  pick(tools, ["only noise", "noise and offsets"], 0, (k) => { way = ["noise", "offset"][k]; go(); });
}

// ---- promise
function promised(box, alt) {
  const tools = make("div", box, "tools"), b = slider(tools, "Hidden offset", 0, 0.3, 0.01, D.offset, (v) => share(v)), s = slider(tools, "Noise", 0.01, 0.2, 0.01, D.noise, (v) => share(v)), N = range(1, 10, 1);
  const real = (n) => Math.hypot(s.value, b.value) / Math.sqrt(n), says = (n) => s.value / Math.sqrt(n), held = () => phi2((FAR * says(1)) / real(1));
  curves(box, alt, { x: N, first: 1, ticks: [1, 2, 4, 6, 8, 10].map((v) => [v, String(v)]), xlab: "satellites, each with an offset of its own", ylab: "error of the mean, as a share of the leak", y: [0, 0.37], rows: [0, 0.1, 0.2, 0.3].map((v) => [v, share(v)]), lines: () => [{ y: N.map(says), colour: "f1", dots: true }, { y: N.map(real), colour: "f3", dots: true }], keys: [["f1", "what the bar says"], ["f3", "how far off it is"]], tell: (i) => [`With ${N[i]} satellite${i ? "s" : ""}: the bar says ${share(says(N[i]), 1)}, the error is ${share(real(N[i]), 1)}. A 95 % bar holds the truth `, [`${share(held())} of the time`], "."] });
  const again = () => { b.put(); s.put(); box.querySelector("svg").dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft" })); box.querySelector("svg").dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" })); }; b.input.oninput = s.input.oninput = again;
}

// ---- learned
function learned(box, alt) {
  const L = D.learned, x = L.map((l) => l.count);
  curves(box, alt, { x, log: true, first: 3, ticks: x.map((v) => [v, String(v)]), xlab: "leaks that both satellites have seen", ylab: "how well we know it, share of a leak", y: [0, 0.11], rows: [0, 0.05, 0.1].map((v) => [v, share(v)]), lines: () => [{ y: L.map((l) => l.mean), colour: "f1", dots: true }, { y: L.map((l) => l.difference), colour: "f3", dots: true }], keys: [["f1", "what both have in common"], ["f3", "the difference between the two"]], tell: (i) => [`After ${x[i]} shared leak${i ? "s" : ""} we know the difference of the two offsets to `, [share(L[i].difference, 1)], ` and their mean to ${share(L[i].mean, 1)}.`] });
}

// ---- more
function more(box, alt) {
  const tools = make("div", box, "tools"), w = slider(tools, "Error that all pictures share", 0, 0.3, 0.05, 0, (v) => share(v)), N = range(1, 30, 1), one = (n, sats) => Math.sqrt(D.noise ** 2 / n + D.offset ** 2 / sats + w.value ** 2), K = [[(n) => one(n, 1), "one satellite, again and again", "f1"], [(n) => one(n, Math.min(n, 2)), "two satellites in turn", "f2"], [(n) => one(n, n), "a new satellite each time", "f3"]];
  curves(box, alt, { x: N, first: 9, ticks: [1, 5, 10, 15, 20, 25, 30].map((v) => [v, String(v)]), xlab: "pictures", ylab: "error of the mean", y: [0, 0.33], rows: [0, 0.1, 0.2, 0.3].map((v) => [v, share(v)]), lines: () => K.map(([get, , colour]) => ({ y: N.map(get), colour })), keys: K.map(([, words, colour]) => [colour, words]), tell: (i) => [`With ${N[i]} picture${i ? "s" : ""}: `, ...K.flatMap(([get, words], k) => [k ? ", " : "", [share(get(N[i]), 1)], ` (${words})`]), "."] });
  w.input.oninput = () => { w.put(); const s = box.querySelector("svg"); s.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft" })); s.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" })); };
}

// ---- wait
function wait(box, alt) {
  const W = D.waits, x = W.minutes, C3 = ["f4", "f2", "f3"], words = W.of.map((o) => `the first ${o.far / 1000} km count`), line_ = (k) => W.of.map((o, j) => ({ y: o[k], colour: C3[j] })), ticks = [0, 5, 10, 15, 20].map((v) => [v, String(v)]), keys = words.map((w, j) => [C3[j], w]);
  views(box, ["error that comes back", "error of two pictures"], 0, [(h) => curves(h, alt, { x, first: 4, ticks, xlab: "minutes between two pictures", ylab: "share of the error that comes back", y: [-0.45, 1.05], rows: [0, 0.5, 1].map((v) => [v, num(v, 1)]), lines: () => line_("again"), keys, tell: (i) => [`After ${x[i]} minutes: `, ...W.of.flatMap((o, j) => [j ? ", " : "", [num(o.again[i], 2)], ` (${o.far / 1000} km)`]), ". 1 is the same error again, 0 a new one."] }), (h) => curves(h, alt, { x, first: 4, ticks, xlab: "minutes between two pictures", ylab: "error of the mean of both", y: [0, 0.2], rows: [0, 0.05, 0.1, 0.15, 0.2].map((v) => [v, share(v)]), lines: () => line_("two"), keys, tell: (i) => [`Two pictures ${x[i]} minutes apart: off by `, ...W.of.flatMap((o, j) => [j ? ", " : "", [share(o.two[i])], ` (${o.far / 1000} km)`]), "."] })]);
}

// ---- cloud
const DOES = [["ignored", "use all pixels"], ["widened", "flagged pixels: 10 × the variance"], ["dropped", "leave flagged pixels out"], ["missed", "left out, a fifth of the cloud unflagged"]];
function cloud_(box, alt) {
  const V = opened(D.picture), F = D.flags.flat(); sheet(make("div", box), alt, rows, columns, (i) => V[i], 600, () => outline(F, rows, columns, "ink", 0.4) + `<text x="${columns - 2}" y="3.6" text-anchor="end" class="ink" style="font-size:2.9px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.6px">satellite B, and its cloud</text>`)();
  key(box, [["f1", "gas, full colour at 600 mg/m²", "dot"], ["f4", "less than none", "dot"]]); const row = (w, who) => DOES.map(([k, words], j) => { const o = D.clouds[k][who]; return { half: o.rate / D.rate, likely: [(o.rate - FAR * o.bar) / D.rate, (o.rate + FAR * o.bar) / D.rate], words, colour: ["f1", "f2", "f3", "f4"][j], rate: o.rate, bar: o.bar }; });
  views(box, ["B alone", "A and B"], 0, ["B", "both"].map((who) => (h) => rowsOf(h, "The leak that comes out, for four ways to treat the cloud", row(0, who), { x: [0.55, 1.15], ticks: [0.6, 0.8, 1].map((v) => [v, v === 1 ? "1 = true" : num(v, 1)]), xlab: "estimated leak over the true one", first: 0, tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [kgh(r.rate)], ` ± ${about(FAR * r.bar)} (true: ${about(D.rate)}).`] })));
}

const FIGURES = { mornings, promise: promised, learned, more, wait, cloud: cloud_ };
