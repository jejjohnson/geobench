// ---- tutorial 24.2: which site is it, or is it none of them?
const D = DATA, n = SITES.length;
const siteSay = (i) => `site ${i + 1}`, INK2 = { nearest: "f4", linear: "f2", best: "f3", true: "ink" };

// ---- blame: turn the wind that we believe in, and see who gets the blame
function blame(box, alt) {
  const P = D.play, tools = make("div", box, "tools"), a = slider(tools, "Our wind is wrong by", -60, 60, 5, 0, (v) => `${v}°`), u = slider(tools, "We say", 1.5, 6, 0.5, P.wind, (v) => `${num(v)} m/s`); let real = P.site, seen, q;
  const rand = normals(5), dust = Float32Array.from({ length: CELLS * CELLS }, () => NOISE_MG * rand());
  const gas = () => { seen = plumeOf(SITES[real], P.toward, P.wind).map((v, i) => v * P.rate + dust[i]); }; gas();
  const go = square(box, alt, { value: (i) => seen[i], over: () => { const top = Math.max(...q); return pads((i) => 0.3 + 1.3 * Math.sqrt(Math.max(q[i], 0) / top), (i) => (q[i] > 0.12 * top ? "f2" : "ink"), 0.85) + around(SITES[real], "ink", 1.9) + around(SITES[q.indexOf(top)], "f2", 1.4) + breeze(P.toward + a.value); }, point: (p) => {} });
  key(box, [["f1", "the gas that we see", "dot"], ["f2", "a site, larger for a larger rate", "dot"], ["ink", "the ring is the site that really leaks", "dot"]]); const out = quiet(box);
  const again = () => { a.put(); u.put(); q = ratesOf(seen, P.toward + a.value, u.value, D.prior); go(); const k = q.indexOf(Math.max(...q)); say(out, k === real ? "The right site gets the most: " : "An innocent site gets the most: ", [kgh(q[k])], ` at ${siteSay(k)}. The real leak is ${kgh(P.rate)} at ${siteSay(real)}, which gets ${kgh(q[real])}. ${q.filter((v) => v < -50).length} sites get less than −50 kg/h.`); };
  const g = make("div", tools, "group"); button(g, "Let another site leak", () => { const k = P.others.indexOf(real); real = P.others[(k + 1) % P.others.length]; gas(); again(); });
  let wait = 0; a.input.oninput = u.input.oninput = () => { a.put(); u.put(); cancelAnimationFrame(wait); wait = requestAnimationFrame(again); }; again();
}

// ---- cases: torn plumes, and what each way says
function cases(box, alt) {
  const tools = make("div", box, "tools"), C = D.cases, V = C.map((c) => opened(c.seen)); let k = 0;
  const go = square(box, alt, { value: (i) => V[k][i], over: () => { const c = C[k], p = c.chance; return pads((i) => 0.3 + 1.6 * Math.sqrt(p[i + 1]), (i) => (p[i + 1] > 0.02 ? "f3" : "ink"), 0.85) + around(SITES[c.nearest], "f4", 1.5) + around(SITES[c.linear], "f2", 2.1) + around(c.place, "ink", 2.9) + breeze(c.told); } });
  key(box, [["f3", "a site, larger for a better chance", "dot"], ["f4", "nearest to the strongest gas", "dot"], ["f2", "largest rate of the inversion", "dot"], ["ink", "where the leak really is", "dot"]]); const out = quiet(box);
  pick(tools, C.map((_, i) => String(i + 1)), 0, (i) => { k = i; go(); const c = C[k], p = c.chance.slice(1), best = p.indexOf(Math.max(...p)), none = c.chance[0], winner = none > p[best]; const ok = (v) => (v === c.site ? "right" : "wrong"); say(out, c.site < 0 ? "This leak is on no map. " : "This leak is at one of our sites. ", "The chances say ", [winner ? `nobody, ${pc(none, 0)}` : `${siteSay(best)}, ${pc(p[best], 0)}`], ` (${winner ? (c.site < 0 ? "right" : "wrong") : ok(best)})`, winner ? "" : `, and nobody gets ${pc(none, 0)}`, `. Nearest: ${ok(c.nearest)}. Inversion: ${ok(c.linear)}.`); });
}

// ---- share
function share(box, alt) {
  views(box, ["all pictures", "by the error of the wind"], 0, [
    (h) => bars(h, alt, () => D.share, { top: 1, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: right for `, [`${Math.round(r.value * D.pictures)} of ${D.pictures}`], " leaks that are at one of our sites."] }),
    (h) => curves(h, alt, { x: [0, 1, 2], first: 0, ticks: [[0.08, "under 15°"], [1, "15 to 40°"], [1.9, "over 40°"]], xlab: "how far off our wind is", ylab: "right site", y: [0, 1], rows: shareRows, lines: () => D.byWind.map((w) => ({ y: w.y, colour: w.colour, dots: true })), keys: D.byWind.map((w) => [w.colour, w.words]), tell: (i) => [`${D.winds[i]} pictures with a wind that is off by ${["less than 15°", "15 to 40°", "more than 40°"][i]}: `, ...D.byWind.flatMap((w, j) => [j ? ", " : "", [pc(w.y[i], 0)], ` (${w.words})`]), "."] }),
  ]);
}

// ---- reliable
function reliable(box, alt) {
  const R = D.reliable; let w = 0, f, i = 4; const tools = make("div", box, "tools");
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [0, 1], [0, 1.02], { yticks: [], left: 46, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [clamp(v, 0.03, 0.96), pc(v, 0)]), x: "the chance that the best answer gets", y: "how often that answer is right" }); const r = R[w]; i = clamp(i, 0, r.said.length - 1); return [H, f.s + rules(f, W, shareRows) + line(path([f.X(0), f.X(1)], [f.Y(0), f.Y(1)]), "muted", 2, 'stroke-dasharray="5 4"') + line(path(r.said.map(f.X), r.held.map(f.Y)), r.colour, 2.3) + r.said.map((v, k) => dot(f.X(v), f.Y(r.held[k]), r.colour, k === i ? 7 : 4)).join("")]; });
  key(box, [["muted", "a chance that means what it says (dashed)"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[w]; say(out, `When the best answer gets about ${pc(r.said[i], 0)}, it is right in `, [pc(r.held[i], 0)], ` of the cases (${r.count[i]} pictures; leaks on no map count as one in five).`); };
  hover(p.svg, (x) => { i = nearest(R[w].said, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R[w].said.length - 1); go(); });
  pick(tools, ["the list is complete", "or it is nobody"], 0, (k) => { w = k; go(); });
}

// ---- innocent: the leak is on no map
function innocent(box, alt) {
  let w = 0; const tools = make("div", box, "tools"), rows = () => D.sure.map((s, k) => ({ words: `more than ${pc(s, 0)} sure of an innocent site`, value: D.innocent[w][k], colour: w ? "f3" : "f1" }));
  const go = bars(box, alt, rows, { top: 1, tell: (r) => [`${Math.round(r.value * D.away)} of ${D.away}`, " leaks that are on no map: ", [r.words], "."] }); pick(tools, ["the list is complete", "or it is nobody"], 0, (k) => { w = k; go(); });
}

const FIGURES = { blame, cases, share, reliable, innocent };
