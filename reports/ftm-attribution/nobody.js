// ---- tutorial 24.4: a plume that no site explains
const D = DATA, n = SITES.length;

// ---- line: how surprised must we be?
function line_(box, alt) {
  const C = D.curve; curves(box, alt, { x: D.lines, first: 19, ticks: [0.05, 0.25, 0.5, 0.75, 0.95].map((v) => [v, pc(v, 0)]), xlab: "we send the detector when nobody gets more than this", ylab: "share of the plumes", y: [0, 1], rows: shareRows, lines: () => [{ y: C.nobody, colour: "f3" }, { y: C.sites, colour: "f1" }], keys: [["f3", "leaks on no map: a good reason to look"], ["f1", "leaks at a site we have: a trip for nothing"]], tell: (i) => [`With a line at ${pc(D.lines[i], 0)} we look again after `, [pc(C.nobody[i], 0)], " of the leaks that are on no map, and after ", [pc(C.sites[i], 0)], " of the others."] });
}

// ---- again: several plumes from the same place
function again(box, alt) {
  const S = D.shown, V = S.seen.map(opened), W = S.film.map((f) => { const b = unpack(f.where, Uint8Array), o = new Uint8Array(1e4); for (let i = 0; i < 1e4; i++) o[i] = (b[i >> 3] >> (7 - (i & 7))) & 1; return o; }), tools = make("div", box, "tools"), s = slider(tools, "Plumes seen", 1, V.length, 1, 1, (v) => String(v)); let k = 0;
  const edge = () => { let d = ""; const w = W[k], on = (r, c) => r >= 0 && c >= 0 && r < 100 && c < 100 && w[r * 100 + c]; for (let r = 0; r < 100; r++) for (let c = 0; c < 100; c++) if (on(r, c)) d += `M${c / 2},${r / 2}h0.5v0.5h-0.5z`; return `<path d="${d}" fill="var(--f3)" opacity="0.75"/>`; };
  const go = square(box, alt, { value: (i) => V[k][i], over: () => edge() + pads() + around(S.place, "ink", 2.6) + breeze(S.told[k]) }); key(box, [["f1", "the newest plume", "dot"], ["f3", "where the leak is, with a chance of 90 %", "dot"], ["ink", "where it really is", "dot"]]); const out = quiet(box);
  const show = () => { s.put(); k = s.value - 1; go(); const f = S.film[k]; say(out, `After ${k + 1} plume${k ? "s" : ""}: `, [`${num(f.area, 2)} km²`], ` to search of 100. The chance that it is nobody we know: ${f.nobody > 0.995 ? "more than 99 %" : pc(f.nobody, 0)}.`); }; s.input.oninput = show; show();
}

// ---- shrink: over 24 such places
function shrink(box, alt) {
  const A = D.area; curves(box, alt, { x: range(1, A.length, 1), first: 0, ticks: range(1, A.length, 1).map((v) => [v, String(v)]), xlab: "plumes from the same place", ylab: "ground to search, km²", y: [-2, 2], rows: [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]], lines: () => [{ y: A.map(lg), lo: D.likely.map((q) => lg(q[0])), hi: D.likely.map((q) => lg(q[1])), colour: "f3", dots: true }], keys: [["f3", "half of the places need less than this"], ["f3", "8 of 10 places", "band"]], tell: (i) => [`After ${i + 1} plume${i ? "s" : ""}: `, [`${num(A[i], 2)} km²`], ` in the middle, and ${short(D.likely[i][0])} to ${short(D.likely[i][1])} for 8 of 10 places. The leak is inside for ${Math.round(D.held[i] * D.places)} of ${D.places}.`] });
}

// ---- search: what the detector's finds are worth
function search(box, alt) {
  const tools = make("div", box, "tools"), e = slider(tools, "False finds of the detector", 0.02, 2, 0.02, D.detector.extra, (v) => `${num(v, 2)} in a km²`), G = [["all 100 km²", 100], ["after one plume", D.area[0]], ["after two plumes", D.area[1]], ["after eight plumes", D.area.at(-1)]];
  const hit = (a) => D.detector.finds * (a < 100 ? D.region : 1), right = (a) => hit(a) / (hit(a) + e.value * a), go = bars(box, alt, () => G.map(([words, a]) => ({ words: `${words}${a < 100 ? `: ${num(a, 2)} km²` : ""}`, value: right(a), a, colour: a < 100 ? "f3" : "f1" })), { top: 1, tell: (r) => [`Searching ${r.a < 100 ? num(r.a, 2) : 100} km² gives about `, [`${num(e.value * r.a, e.value * r.a < 10 ? 2 : 0)} false finds`], ` and ${num(hit(r.a), 2)} of a true one: a find is the missing site with ${pc(right(r.a), 0)}.`] }); e.input.oninput = () => { e.put(); go(); };
}

// ---- real: ten real places
function real(box, alt) {
  const P = D.photos, size = P.size, px = unpack(P.values, Uint8Array), tools = make("div", box, "tools"); let k = 0, out; const wrap = make("div", box); wrap.style.position = "relative";
  const go = picture(wrap, alt, size, size, (i) => [0, 1, 2].map((b) => px[(k * size * size + i) * 3 + b]), () => {}), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); wrap.append(svg); svg.setAttribute("viewBox", "0 0 120 120"); Object.assign(svg.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none" });
  svg.innerHTML = `<circle cx="60" cy="60" r="8" fill="none" stroke="#fff" stroke-width="2"/><circle cx="60" cy="60" r="8" fill="none" stroke="#2a78d6" stroke-width="1"/><path d="M6,113h20" stroke="#fff" stroke-width="1.6"/><text x="16" y="110.5" text-anchor="middle" style="font-size:5px;font-weight:600;fill:#fff;paint-order:stroke;stroke:#000;stroke-width:1px">200 m</text>`;
  const words = quiet(box); pick(tools, P.of.map((_, i) => String(i + 1)), D.first, (i) => { k = i; go(); const o = P.of[i]; say(words, `${o.plumes} plumes on ${o.days} day${o.days > 1 ? "s" : ""}, ${o.rate ? kgh(o.rate) + " in the middle" : "no rate"}. The nearest site of our map is ${metres(o.far * 1000)} away. What we see: `, [o.see], "."); });
}

const FIGURES = { line: line_, again, shrink, search, real };
