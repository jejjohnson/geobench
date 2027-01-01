// ---- tutorial 14.1: four pictures of the ground without the plume
const [NX, NY] = D.size, EYE = photo(D.rgb), GAS = unpack(D.gas, Int16Array), CLEAN = unpack(D.clean, Int16Array), DARK = unpack(D.dark, Int16Array), NONE = -32768;
const WAYS = { neighbours: ["the neighbours", "f4"], bands: ["the other bands", "f1"], simulated: ["a simulation", "f3"], learned: ["a network", "f2"] }, MAPS = Object.fromEntries(Object.keys(WAYS).map((n) => [n, unpack(D.maps[n], Int16Array)]));
const grey = (i, v) => { const t = clamp(0.5 + v / 1200, 0, 1) * 235 + 10; return CLEAN[i] === NONE ? [120, 120, 120] : [t, t, t]; };

// ---- the scene, one band, and what the gas took from it
function hidden(box, alt) {
  const tools = make("div", box, "tools"); let show = 0;
  const looks = [(i) => EYE(i), (i) => grey(i, CLEAN[i] + DARK[i] / 10), (i) => grey(i, CLEAN[i]), (i, c) => (DARK[i] === NONE ? c.out : gasInk(c, -DARK[i], 1000))];
  const m = scene(box, alt, NX, NY, (i, c) => looks[show](i, c), (i) => { m.mark(i); tell(i); }), hint = quiet(box), out = quiet(box);
  const tell = (i) => { if (CLEAN[i] === NONE) return say(out, "A cloud, its edge, or dark water. We leave it out."); const g = GAS[i] * 10, t = -100 * Math.expm1(DARK[i] / 1e4); g < 5 ? say(out, "No gas of the leak here.") : say(out, "Over this pixel: ", [gasWords(g)], `. It takes `, [`${num(t, t < 1 ? 2 : 1)} %`], ` of the light at ${num(D.band, 0)} nm.`); };
  const words = ["The scene in red, green and blue.", `The light in the band at ${num(D.band, 0)} nm, where methane absorbs, with the leak.`, "The same band without the leak. In a real scene nobody has this picture.", "The second picture minus the third. Orange: light that the gas took, up to 10 %."];
  pick(tools, ["as the eye sees it", "a methane band", "without the gas", "the difference"], 0, (n) => { show = n; m.go(); say(hint, words[n]); }); say(out, "Point at a pixel.");
}

// ---- one pixel
function spectrum(box, alt) {
  const tools = make("div", box, "tools"), X = D.nm; let look = 1, way = "bands", f;
  const now = () => D.looks[look];
  const p = plot(box, alt, (W) => { const q = now(), H = 270, all = [...q.seen, ...q.guess[way]], lo = Math.min(-4, ...all) * 1.08, hi = Math.max(3, ...all) * 1.08, step = [1, 2, 5, 10, 20, 50, 100].find((s) => (hi - lo) / s < 7) || 200; f = frame(W, H, [X[0] - 3, X.at(-1) + 3], [lo, hi], { yticks: range(Math.ceil(lo / step) * step, Math.floor(hi / step) * step, step), left: 36, xticks: [2200, 2250, 2300, 2350].map((v) => [v, count(v)]), x: "wavelength, nm", y: "light, % from the ground without gas" }); const px = X.map(f.X); return [H, f.s + zero(f, W) + fill(area(px, q.seen.map(f.Y), q.guess[way].map(f.Y)), WAYS[way][1], 0.16) + line(path(px, q.seen.map(f.Y)), "ink", 2) + line(path(px, q.guess[way].map(f.Y)), WAYS[way][1], 2.6)]; });
  const legend = make("div", box), out = quiet(box);
  const go = () => { p.redraw(); legend.replaceChildren(); key(legend, [["ink", "what the camera sees"], [WAYS[way][1], `what ${WAYS[way][0]} say${way === "neighbours" || way === "bands" ? "" : "s"} it would be`], [WAYS[way][1], "what is read as gas", "band"]]); const q = now(), rms = Math.sqrt(q.guess[way].reduce((t, v) => t + v * v, 0) / q.guess[way].length), read = MAPS[way][q.at] * 10; say(out, "The guess is off by ", [`${num(rms, 1)} %`], ". Over this pixel are ", [gasWords(q.gas)], ", and with this background we read ", [gasWords(read)], "."); };
  choose(tools, Object.entries(WAYS).map(([k, [w]]) => [k, w]), "bands", (k) => { way = k; go(); })();
  pick(make("div", box, "tools"), D.looks.map((q) => (q.gas < 5 ? "no gas" : gasWords(Number(q.gas.toPrecision(1))))), 1, (n) => { look = n; go(); });
}

// ---- the gas with each background
function maps(box, alt) {
  const tools = make("div", box, "tools"); let way = "truth";
  const v = (i) => (way === "truth" ? GAS[i] : MAPS[way][i]), m = scene(box, alt, NX, NY, (i, c) => (way === "eye" ? EYE(i) : v(i) === NONE ? c.out : gasInk(c, v(i) * 10, 4000)), (i) => { m.mark(i); tell(i); }), out = quiet(box);
  const tell = (i) => { if (GAS[i] === NONE) return say(out, "A cloud, its edge, or dark water. We leave it out."); say(out, "Put in: ", [gasWords(GAS[i] * 10)], ...(way === "truth" || way === "eye" ? ["."] : ["; read back: ", [gasWords(MAPS[way][i] * 10)], "."])); };
  choose(tools, [["truth", "the truth"], ...Object.entries(WAYS).map(([k, [w]]) => [k, w]), ["eye", "as the eye sees it"]], "truth", (k) => { way = k; m.mark(-1); m.go(); k === "truth" ? say(out, "The leak that we put in. Orange is gas, up to 4,000 ppm·m.") : k === "eye" ? say(out, "The fields, for comparison.") : say(out, "Read with ", [WAYS[k][0]], ". Orange is gas, blue is less than none.", " Outside the plume every colour is an error."); })();
}

// ---- three scores
function scores(box, alt) {
  const tools = make("div", box, "tools"), W4 = Object.keys(WAYS); let what = 0;
  const S = [["how far the background is from the truth", (w) => 100 * w.miss, (v) => `${num(v, 1)} %`], ["false gas in a pixel without any", (w) => w.false, (v) => gasWords(Number(v.toPrecision(2)))], ["how much of the plume is found", (w) => 100 * w.found, (v) => `${num(v, 0)} %`], ["false gas, for each unit of gas that is found", (w) => w.false / w.found, (v) => gasWords(Number(v.toPrecision(2)))]];
  const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length, all = W4.map((n) => ({ ...D.ways[n], found: mean(D.places[n]) }));
  const rows = () => all.map((w, i) => [WAYS[W4[i]][0], S[what][1](w), WAYS[W4[i]][1], S[what][2](S[what][1](w))]), p = lying(box, alt, rows, () => Math.max(...all.map(S[what][1]))), out = quiet(box);
  const words = ["By this score the neighbours are hopeless and the network wins.", "Here too. But the neighbours are far less bad than their first score said.", "But look what the network has done with the plume.", "This is the score that counts, and now the network is last. The plain regression on the other bands wins."];
  pick(tools, ["the miss", "the false gas", "the plume", "all in all"], 0, (n) => { what = n; p.redraw(); say(out, [S[n][0]], `. ${words[n]}`); });
}

// ---- forty places
function places(box, alt) {
  const W4 = Object.keys(WAYS), sorted = Object.fromEntries(W4.map((n) => [n, [...D.places[n]].sort((a, b) => a - b)]));
  const p = plot(box, alt, (W) => { const H = 250, f = frame(W, H, [-0.1, 1.7], [0, 4], { yticks: [], left: 6, top: 6, y: " ", xticks: [0, 0.5, 1, 1.5].map((v) => [v, `${100 * v} %`]), x: "gas that is read back, of what was put in" }); return [H, f.s + upright(f, H, f.X(1), "ink") + W4.map((n, r) => { const y = f.Y(3.35 - r); return text(6, y - 14, WAYS[n][0], "start", "ink") + sorted[n].map((v, i) => dot(f.X(clamp(v, -0.1, 1.7)), y + 6 + ((i * 7) % 5) * 3 - 6, WAYS[n][1], 3.4)).join(""); }).join("")]; });
  const out = quiet(box), mid = (v) => v[v.length >> 1]; say(out, "A dot is a place. The middle one reads ", ...W4.flatMap((n, i) => [[`${num(100 * mid(sorted[n]), 0)} %`], ` with ${WAYS[n][0]}${i < 3 ? ", " : "."}`]));
}

const FIGURES = { hidden, spectrum, maps, scores, places };
