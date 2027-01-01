// ---- tutorial 2.2: six letters, and the height where the mixing stops
const D = DATA, AZ = [...D.letters], SHADE = ["f1", "f2", "f3", "f4", "muted", "ink"];
const ppm = (v) => (v * 1e6) / D.rule.gas, parts = (v) => (v >= 10 ? about(Number(v.toPrecision(2))) : num(v, 1));   // kg/m3 of methane, in parts per million of air

// ---- six plumes
function smell(box, alt) {
  const x = D.far, km = [100, 300, 1000, 3000, 10000].map((v) => [v, count(v)]), P = AZ.map((k) => D.plumes[k]), base = { x, log: true, first: 20, ticks: km, xlab: "metres downwind of the leak" };
  const keys = AZ.map((k, i) => [SHADE[i], k]);
  views(box, ["what a nose smells", "how tall the plume is"], 0, [
    (h) => curves(h, alt, { ...base, ylab: "methane above the background, ppm", y: [-2, 4], rows: [-2, -1, 0, 1, 2, 3, 4].map((e) => [e, short(10 ** e)]), lines: () => P.map((p, i) => ({ y: p.smell.map((v) => lg(ppm(v))), colour: SHADE[i] })), keys, tell: (i) => [`${count(x[i])} m from a leak of ${count(D.rule.rate)} kg/h in a wind of ${D.rule.wind} m/s: `, [`${parts(ppm(P[0].smell[i]))} ppm`], " with the letter A, ", [`${parts(ppm(P[5].smell[i]))} ppm`], ` with F, and ${parts(ppm(P[3].smell[i]))} with D.`] }),
    (h) => curves(h, "The height of the plume against the distance for the six letters: at one kilometre 200 metres with A and 12 with F", { ...base, ylab: "height of the plume, σ, m", y: [0, 3.5], rows: [0, 1, 2, 3].map((e) => [e, count(10 ** e)]), lines: () => P.map((p, i) => ({ y: p.tall.map(lg), colour: SHADE[i] })), keys, tell: (i) => [`At ${count(x[i])} m the plume is `, [`${count(P[0].tall[i])} m`], ` tall with A, ${count(P[3].tall[i])} m with D and `, [`${count(P[5].tall[i])} m`], " with F."] }),
  ]);
}

// ---- the letter of each hour
function hours(box, alt) {
  const draws = ["sun", "flux"].map((way) => (h) => { const S = D.share[way]; let i = 12, f;
    const p = plot(h, alt, (W) => { const H = 250; f = frame(W, H, [-0.5, 23.5], [0, 1], { yticks: [], left: 46, top: 24, xticks: hourTicks, x: "hour by the Sun", y: "share of the days" }); const w = f.X(1) - f.X(0); let s = rules(f, W, shareRows); for (let t = 0; t < 24; t++) { let low = 0; for (let k = 0; k < 6; k++) { const v = S[k][t]; if (v > 0) s += `<rect x="${(f.X(t) - w / 2 + 0.5).toFixed(1)}" width="${(w - 1).toFixed(1)}" y="${f.Y(low + v).toFixed(1)}" height="${(f.Y(low) - f.Y(low + v)).toFixed(1)}" fill="var(--${SHADE[k]})" opacity="${t === i ? 1 : 0.72}"/>`; low += v; } } return [H, f.s + s]; });
    key(h, AZ.map((k, n) => [SHADE[n], k, "dot"])); const out = quiet(h), go = () => { p.redraw(); const all = AZ.map((k, n) => [k, S[n][i]]).filter(([, v]) => v >= 0.005).sort((a, b) => b[1] - a[1]); say(out, `At ${clockOf(i)}: `, ...all.flatMap(([k, v], n) => [n ? ", " : "", n ? `${k} ${pc(v, 0)}` : [`${k} on ${pc(v, 0)} of the days`]]), "."); };
    hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, 23); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 23); go(); }); go(); });
  views(box, ["from sun and wind", "from the Obukhov length"], 0, draws);
}

// ---- one letter against the other
function table(box, alt) {
  const names = Object.keys(D.both);
  views(box, names.map((n) => `roughness ${D.both[n].roughness} m`), 1, names.map((n) => (h) => { const b = D.both[n], T = b.table, big = Math.max(...T.flat()), all = T.flat().reduce((a, v) => a + v, 0); let r = 3, c = 3, side, L = 46, top = 24;
    const p = plot(h, alt, (W) => { side = Math.min((W - L - 8) / 6, 54); let s = text(0, 11, "letter from sun and wind (down), from L (across)", "start"); for (let i = 0; i < 6; i++) { s += text(L + (i + 0.5) * side, top + 6 * side + 16, AZ[i]) + text(L - 12, top + (i + 0.5) * side + 4, AZ[i]); for (let j = 0; j < 6; j++) { const v = T[i][j], deep = Math.sqrt(v / big); s += `<rect x="${L + j * side + 1}" y="${top + i * side + 1}" width="${side - 2}" height="${side - 2}" fill="var(--f4)" opacity="${(0.06 + 0.8 * deep).toFixed(2)}"/>` + (i === j ? `<rect x="${L + j * side + 1}" y="${top + i * side + 1}" width="${side - 2}" height="${side - 2}" fill="none" stroke="var(--ink)" stroke-width="1"/>` : "") + (i === r && j === c ? `<rect x="${L + j * side}" y="${top + i * side}" width="${side}" height="${side}" fill="none" stroke="var(--f1)" stroke-width="3"/>` : "") + `<text x="${L + (j + 0.5) * side}" y="${top + (i + 0.5) * side + 4}" text-anchor="middle" style="fill:var(--${deep > 0.55 ? "paper" : "ink"})">${count(v)}</text>`; } } return [top + 6 * side + 22, s]; });
    const out = quiet(h), go = () => { p.redraw(); say(out, `${AZ[r]} from sun and wind, ${AZ[c]} from L: ${count(T[r][c])} of ${count(all)} hours. In all, the two agree in `, [pc(b.same, 0)], ` of the hours, and are at most one letter apart in ${pc(b.near, 0)}.`); };
    hover(p.svg, (x, y) => { c = clamp(Math.floor((x - L) / side), 0, 5); r = clamp(Math.floor((y - top) / side), 0, 5); go(); }, () => {}); arrows(p.svg, (d) => { const k = clamp(r * 6 + c + d, 0, 35); r = Math.floor(k / 6); c = k % 6; go(); }); go(); }));
}

// ---- the letters against measured wind
function felt(box, alt) {
  const F = D.felt;
  curves(box, alt, { x: AZ.map((_, i) => i), first: 5, ticks: AZ.map((k, i) => [i, k]), xlab: "letter", ylab: "wind at 10 m over wind at 1.5 m, measured", y: [1, 3.8], rows: [1, 2, 3].map((v) => [v, String(v)]), lines: () => [["sun", "f1"], ["flux", "f4"]].map(([k, colour]) => ({ y: F[k].map((r) => r.half), lo: F[k].map((r) => r.likely[0]), hi: F[k].map((r) => r.likely[1]), colour, dots: true })), keys: [["f1", "letter from sun and wind"], ["f4", "letter from the Obukhov length"]], tell: (i) => [`In the hours with the letter ${AZ[i]}, 10 m has `, [`${num(F.sun[i].half, 2)} times`], ` the wind of 1.5 m (sun and wind, ${count(F.sun[i].count)} hours), or `, [num(F.flux[i].half, 2)], ` (Obukhov length, ${count(F.flux[i].count)} hours).`] });
}

// ---- one balloon
function balloon(box, alt) {
  const S = D.lids.shown, days = Object.keys(S), names = days.map((n) => new Date(n + "T12:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }));
  const one = (b) => (h) => { const lo = Math.min(...b.theta), hi = Math.max(...b.theta), step = [2, 5, 10, 20].find((s) => (hi - lo) / s < 6);
    tower(h, alt, { z: b.z, first: nearest(b.z, b.lid), height: 320, zrows: [0, 1000, 2000, 3000].map((v) => [v, count(v)]), y: [0, 3000], x: [lo - 1, hi + 1], xticks: range(Math.ceil(lo / step) * step, Math.floor(hi / step) * step, step).map((v) => [v, num(v, 0)]), xlab: "potential temperature, °C", more: (f, W) => [[b.lid, "f1"], [b.era, "f4"]].map(([z, c]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(z)}" y2="${f.Y(z)}" stroke="var(--${c})" stroke-width="2.5"/>`).join(""), lines: () => [{ v: b.theta, colour: "ink" }], keys: [["ink", "the balloon"], ["f1", `mixing stops at ${count(b.lid)} m (balloon)`], ["f4", `at ${count(b.era)} m (ERA5)`]], tell: (i) => [`At ${count(b.z[i])} m: ${num(b.theta[i])} °C of potential temperature, wind ${num(b.wind[i])} m/s, Richardson number `, [b.number[i] >= 99 ? "above 99" : num(b.number[i], 2)], "."] }); };
  views(box, ["sunrise", "before sunset"], 1, ["morning", "evening"].map((w) => (h) => views(h, names, 2, days.map((d) => one(S[d][w])))));
}

// ---- a year of heights
function heights(box, alt) {
  views(box, ["before sunset", "sunrise"], 0, ["evening", "morning"].map((w, k) => (h) => { const L = D.lids[w]; cloud(h, k ? "The same at sunrise: the points spread much more, and the balloons are lower" : alt, { points: L.era.map((e, i) => [e, Math.max(L.balloon[i], 11)]), range: [10, 5000], times: 2, ticks: [[10], [30], [100], [300], [1000], [3000]], colour: k ? "f4" : "f1", xlab: "mixing height of ERA5, m", ylab: "of the balloon, m", keys: [[k ? "f4" : "f1", "a balloon", "dot"], ["ink", "the same"], ["muted", "a factor of two"]], tell: ([x, y]) => [`This one: ${about(x)} m in ERA5, ${about(y)} m from the balloon. Of ${L.count}, `, [pc(L.twofold, 0)], ` agree within a factor of two, and the middle balloon has ${num(L.over, 2)} times ERA5's height.`] }); }));
}

// ---- the lid
function lid(box, alt) {
  const s = D.lid.sorted, x = range(Math.log10(300), 5, 0.02).map((e) => 10 ** e), share = x.map((v) => s.filter((q) => q <= v).length / s.length);
  curves(box, alt, { x, log: true, first: nearest(x, D.noticed), ticks: [[300], [1000], [3000], [10000], [30000]], xlab: "metres downwind of the leak", ylab: "share of the hours in which the lid matters", y: [0, 1.06], rows: shareRows, lines: () => [{ y: share, colour: "f1" }], tell: (i) => [`${about(Number(x[i].toPrecision(2)))} m downwind, the plume has reached the lid in `, [pc(share[i], 0)], ` of the hours around noon.`] });
}

const FIGURES = { smell, hours, table, felt, balloon, heights, lid };
