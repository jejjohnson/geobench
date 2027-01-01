// ---- tutorial 18.1: what fools a filter
const D = DATA;
// two curves of light over the wavelength, the methane window shaded
function lights(host, alt, get) {
  let f; const p = plot(host, alt, (W) => { const H = 210, { nm, light, ground } = get(), top = Math.max(...light, ...ground); f = frame(W, H, [400, 2470], [0, top * 1.05], { yticks: [], left: 40, xticks: [500, 1000, 1500, 2000].map((v) => [v, count(v)]), x: "wavelength, nm", y: "light, mW m⁻² nm⁻¹ sr⁻¹" });
    const step = [5, 10, 20, 50, 100].find((k) => top / k < 4) || 100, t = range(1, Math.floor(top / step), 1).map((k) => k * step), runs = (v) => { const out = []; let run = []; nm.forEach((x, i) => { if (i && x - nm[i - 1] > 60) { out.push(run); run = []; } run.push(i); }); out.push(run); return out.map((r) => path(r.map((i) => f.X(nm[i])), r.map((i) => f.Y(v[i])))).join(""); };
    return [H, f.s + `<rect x="${f.X(D.window[0])}" width="${f.X(D.window[1]) - f.X(D.window[0])}" y="${f.T}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.12"/>` + rules(f, W, [0, ...t].map((v) => [v, count(v)])) + line(runs(ground), "f4", 1.8) + line(runs(light), "f1", 2.2)]; });
  key(host, [["f1", "the candidate"], ["f4", "the ground next to it"]]); return p.redraw;
}
const ABOUT = {
  "dark water": "A strip of dark water. It sends so little light that the sensor's own noise is as large as a plume.",
  "bright roof": "A bright building, we think. It reads like a dense plume, and its shape fits methane. We can't tell.",
  "solar park": "A solar park, from the look of its light: dark below 1,100 nm, where silicon takes the light, and bright above.",
  canal: "A dark canal between fields. The same story as the water in the city.",
  "tired detector pixel": "One column of the detector has a weak channel near 2,370 nm. Three finds lie in this column.",
  "crushed stone": "A pad in the oil field with one dip near 2,345 nm. Carbonate rock has such a dip, so our guess is crushed limestone.",
  "oil pad": "Another pad in the oil field, darker than the sand around it.",
  "a published plume": "For comparison: plume D, which Carbon Mapper published. This one is gas.",
};
const at2250 = (d, k) => d[k][nearest(D.nm[d.scene], 2250)];
function gallery(box, alt) {
  const names = Object.keys(D.shown), tools = make("div", box, "tools"), host = make("div", box); let g;
  pick(tools, names, 0, (k) => { host.replaceChildren(); const d = D.shown[names[k]], { rows, columns } = d.map, M = opened(d.map), P = d.photo.map(opened), row = make("div", host, "row keep"), a = make("div", row), b = make("div", row), inside = (i) => d.outline[i] === "1";
    tiles(a, `${names[k]}: the filter's map`, rows, columns, (i) => gasOf(M[i], 8), inside)(); tiles(b, `${names[k]}: a photograph from the same light`, rows, columns, (i) => [[`rgb(${P.map((v) => Math.round(2.55 * v[i])).join(",")})`, 1]], inside)();
    const out = make("p", host, "line"); say(out, ABOUT[names[k]], ` ${d.scene[0].toUpperCase() + d.scene.slice(1)}, ${d.pixels} pixels, `, [`${about(d.reads)} ppm m`], ` on average, ${num(d.top, 1)} noises at the top. At 2,250 nm it sends ${pc(at2250(d, "light") / at2250(d, "ground"), 0)} of the light that the ground next to it sends.`); lights(host, `The light of ${names[k]} and of the ground next to it`, () => ({ nm: D.nm[d.scene], ...d }))(); });
}
function loud(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box); let s = "city", go; const P = Object.fromEntries(SCENES.map(([n]) => [n, D.kinds[n].map((r) => ({ x: lg(r.own), y: lg(r.top), colour: r.dark >= 0.5 ? "f4" : "f1", r: 4.5, d: r }))]));
  go = points(host, alt, { x: [-0.4, 1.1], y: [0.3, 1.6], xticks: [0.5, 1, 2, 5, 10].map((v) => [lg(v), short(v)]), rows: [2, 5, 10, 20, 40].map((v) => [lg(v), count(v)]), xlab: "noise of the pixel's own light, over the scene's noise", ylab: "how strongly it reads, in noises of the scene", points: () => P[s], under: (f, W, H) => upright(f, H, f.X(0), "muted"), keys: [["f4", "on the darkest 5 % of the ground", "dot"], ["f1", "elsewhere", "dot"]],
    tell: ({ d }) => [`Of ${P[s].length} false finds, `, [`${P[s].filter((q) => q.d.dark >= 0.5).length}`], " lie on the darkest 5 % of the ground. This one reads ", [`${num(d.top, 1)} noises`], ", but the noise of its own light is ", [`${num(d.own, 1)}`], ` times the scene's. If we measure each pixel in its own noise, ${D.still[s]} finds stay.`] });
  pick(tools, SCENES.map((x) => x[1]), 1, (k) => { s = SCENES[k][0]; go(); });
}
function flares(box, alt) {
  const words = D.flares.map((r, i) => (r.scene === "city" ? "city" : `desert ${i}`)), tools = make("div", box, "tools"), host = make("div", box);
  pick(tools, words.map((w, i) => (w === "city" ? "a flare in the city" : `desert, flare ${D.flares.slice(0, i + 1).filter((r) => r.scene === "desert").length}`)), D.flares.findIndex((r) => r.scene === "desert"), (k) => { host.replaceChildren(); const d = D.flares[k], M = opened(d.map), small = make("div", host); small.style.maxWidth = "220px"; tiles(small, alt, d.map.rows, d.map.columns, (i) => gasOf(M[i], 8), null)(); const out = make("p", host, "line"); say(out, "In its middle the filter reads ", [`${about(d.reads)} ppm m`], `, which is ${num(d.low, 0)} noises. Gas can't be less than nothing.`); lights(host, "The light of a flare and of the ground around it", () => ({ nm: D.nm[d.scene], ...d }))(); });
}
function library(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), K = [["city", "f1", "city"], ["ground", "f2", "soils and rocks"], ["plants", "f3", "plants"]]; let s = "city"; const xs = range(0, 6000, 100), over = (k, x) => { const q = D.library[s][k].reads; let n = q.findIndex((v) => v > x); return n < 0 ? 0 : (101 - n) / 101; };
  const go = curves(host, alt, { x: xs, first: 9, ticks: [0, 2000, 4000, 6000].map((v) => [v, count(v)]), xlab: "false gas, ppm m", ylab: "share of the surfaces that read more", y: [0, 0.6], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), lines: () => K.map(([k, c]) => ({ y: xs.map((x) => over(k, x)), colour: c })), keys: K.map(([, c, w]) => [c, w]), tell: (i) => [`With the filter of this scene, `, ...K.flatMap(([k, , w], j) => [j ? ", " : "", [pc(over(k, xs[i]), 0)], ` of the ${w === "city" ? "roofs and streets" : w}`]), ` read more than ${count(xs[i])} ppm m.`] });
  pick(tools, SCENES.map((x) => x[1]), 1, (k) => { s = SCENES[k][0]; go(); });
}
const FIGURES = { gallery, loud, flares, library };
