// ---- tutorial 24.3: what the wind says, times what stands there
const D = DATA, CH = D.field.chance, KINDS3 = D.field.kinds.map((k) => k.replace(/^S/, "small").replace(/^M/, "middling").replace(/^L/, "large").replace(", tanks", ", with tanks")), n = SITES.length, siteSay = (i) => `site ${i + 1}`;
const like = (i) => CH[D.field.kind[i]], MAXC = Math.max(...CH);

// ---- kinds: how often each kind of site leaks
function kinds(box, alt) {
  let w = 5; const M = make("div", box), go = square(M, alt, { value: () => 0, over: () => pads((i) => 0.2 + 0.75 * Math.sqrt(like(i) / MAXC), (i) => (D.field.kind[i] === w ? "f1" : "ink"), 0.8) }); key(box, [["f1", "the kind of site below that you tap", "dot"], ["ink", "the others; larger leaks more often", "dot"]]);
  const h = make("div", box); bars(h, "How often each kind of site leaks", () => KINDS3.map((k, i) => ({ words: k, value: CH[i], show: num(CH[i], 0), colour: i === w ? "f1" : "f4", i })), { first: w, tell: (r) => { w = r.i; go(); return [`Of 1,000 sites of this kind (${r.words}), `, [num(r.value, 0)], ` leaked. Outside our square there are ${count(D.there[r.i])} of them, and ${D.leaking[r.i]} leaked. Inside we have ${D.field.kind.filter((k) => k === r.i).length}.`]; } });
}

// ---- product: wind alone, map alone, both
function product(box, alt) {
  const S = D.shown, V = opened(S.seen), tools = make("div", box, "tools"), t = slider(tools, "Trust in the map", -1, 3, 0.25, 1, (v) => (v < 0 ? "turned round" : v === 0 ? "none" : v === 1 ? "as counted" : `${num(v, 2)} times`)); let p;
  const mix = () => { const w = SITES.map((_, i) => like(i) ** t.value), m = w.reduce((a, b) => a + b) / n, q = [S.flat[0], ...w.map((v, i) => (S.flat[i + 1] * v) / m)], all = q.reduce((a, b) => a + b); return q.map((v) => v / all); }; p = mix();
  const go = square(box, alt, { value: (i) => V[i], over: () => pads((i) => 0.3 + 1.9 * Math.sqrt(p[i + 1]), (i) => (p[i + 1] > 0.02 ? "f3" : "ink"), 0.85) + around(SITES[S.site], "ink", 2.9) + breeze(S.told) });
  key(box, [["f3", "a site, larger for a better chance", "dot"], ["ink", "the ring is the site that leaks", "dot"]]);
  const h = make("div", box), top = S.flat.map((v, i) => [v, i - 1]).slice(1).sort((a, b) => b[0] - a[0]).slice(0, 4).map((v) => v[1]), b = bars(h, "The chances of the four best sites", () => top.map((i) => ({ words: `${siteSay(i)}: ${KINDS3[D.field.kind[i]]}`, value: p[i + 1], colour: i === S.site ? "f3" : "f4", show: p[i + 1] < 0.01 ? "under 1 %" : pc(p[i + 1], 0) })), { top: 1 }); const out = quiet(box);
  const again = () => { t.put(); p = mix(); go(); b(); const q = p.slice(1), k = q.indexOf(Math.max(...q)); say(out, "Best: ", [`${siteSay(k)}, ${pc(q[k], 0)}`], k === S.site ? ", and that is the one that leaks." : `, and that is wrong. The leak is at ${siteSay(S.site)}, which gets ${pc(q[S.site], 0)}.`, ` Nobody on the map gets ${pc(p[0], 0)}.`); }; t.input.oninput = again; again();
}

// ---- score
function score(box, alt) {
  const W = D.sweep, x = W.map((w) => w.power);
  views(box, ["who is right?", "how much to trust the map"], 0, [(h) => bars(h, alt, () => D.score, { top: 1, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: the best answer is right in `, [pc(r.value, 0)], ` of ${D.count} pictures.`] }), (h) => curves(h, "How often the right site is named, and the chance that it gets, by the trust in the map", { x, first: 6, ticks: [[-0.9, "turned round"], [0, "ignored"], [1, "as counted"], [1.9, "squared"]], xlab: "trust in the map", ylab: "share", y: [0, 1], rows: shareRows, lines: () => [{ y: W.map((w) => w.right), colour: "f3", dots: true }, { y: W.map((w) => w.said), colour: "f4", dots: true }], keys: [["f3", "how often the best site is right"], ["f4", "how sure it says it is"]], tell: (i) => [`Right in `, [pc(W[i].right, 0)], " of the pictures, and on average it says ", [pc(W[i].said, 0)], "."] })]);
}

// ---- switches: a switch and a rate for each of eight neighbours
function switches(box, alt) {
  const S = D.switches, at_ = S.sites; let i = 0;
  const go = bars(box, alt, () => at_.map((_, k) => ({ words: `neighbour ${k + 1}${S.true[k] ? ", leaks " + kgh(S.true[k]) : ""}`, value: S.on[k], colour: S.true[k] ? "f3" : "f4", k, show: S.on[k] > 0.995 ? "always on" : S.on[k] < 0.005 ? "never on" : pc(S.on[k], 0) })), { top: 1, tell: (r) => [`The switch of neighbour ${r.k + 1} is on in `, [pc(S.on[r.k], 0)], " of the draws.", S.on[r.k] > 0.5 ? ` Its rate is then about ${kgh(S.rate[r.k])}; the truth is ${kgh(S.true[r.k])}.` : " It does not leak."] });
}

const FIGURES = { kinds, product, score, switches };
