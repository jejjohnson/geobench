// ---- tutorial 9.2: from the Sun to the sensor
const D = DATA, X = D.axis, SX = D.suns.map((s) => 1 / Math.cos((s * Math.PI) / 180)), sunny = (s) => 1 / Math.cos((s * Math.PI) / 180);
// a share of light at any Sun, read between the Suns that were computed, on the logarithm
const atSun = (rows, s) => { const a = sunny(s); let j = 0; while (j < SX.length - 2 && SX[j + 1] < a) j++; const w = (a - SX[j]) / (SX[j + 1] - SX[j]); return rows[0].map((_, i) => Math.exp((1 - w) * Math.log(rows[j][i]) + w * Math.log(rows[j + 1][i]))); };
const cosine = (s) => Math.cos((s * Math.PI) / 180), waves = [2100, 2200, 2300].map((v) => [v, count(v)]);

// ---- the chain
function chain(box, alt) {
  const tools = make("div", box, "tools"), sun = slider(tools, "Sun, from straight up", 0, 75, 1, D.angles[0], (v) => `${num(v, 0)}°`), g = slider(tools, "The ground reflects", 0.02, 0.8, 0.01, D.ground, (v) => pc(v, 0)); let n = 3;
  const steps = ["above the air", "off the ground, no air", "after the air", "in the bands"];
  const p = plot(box, alt, (W) => { const H = 270, top = n ? 0.018 : 0.11, f = frame(W, H, [X[0], X.at(-1)], [0, top], { yticks: [], left: 44, xticks: waves, x: "wavelength, nm", y: n ? "W per m², nm and steradian" : "W per m² and nm" }), px = X.map(f.X), b = (cosine(sun.value) / Math.PI) * g.value, T = atSun(D.air, sun.value), C = atSun(D.channels, sun.value);
    let s = f.s + rules(f, W, (n ? [0, 0.005, 0.01, 0.015] : [0, 0.03, 0.06, 0.09]).map((v) => [v, num(v, n ? 3 : 2)]));
    if (!n) s += line(path(px, D.black.map(f.Y)), "muted", 1.6, 'stroke-dasharray="4 3"') + line(path(px, D.sun.map(f.Y)), "f3", 1.8);
    else { s += boxed("ch", f, W, H, line(path(px, D.sun.map((v) => f.Y(v * b))), n === 1 ? "f3" : "muted", n === 1 ? 1.8 : 1.1) + (n === 2 ? line(path(px, D.sun.map((v, i) => f.Y(v * b * T[i]))), "f4", 1.4) : "") + (n === 3 ? line(path(px, D.sun.map((v, i) => f.Y(v * b * T[i]))), "f4", 0.8, 'opacity="0.45"') + D.centres.map((c, i) => dot(f.X(c), f.Y(D.channels_sun[i] * b * C[i]), "f1", 3)).join("") : "")); }
    return [H, s]; });
  const out = quiet(box), i = nearest(D.centres, 2320), go = () => { sun.put(); g.put(); p.redraw(); const b = (cosine(sun.value) / Math.PI) * g.value, C = atSun(D.channels, sun.value)[i], E = D.channels_sun[i], at = `At ${count(Math.round(D.centres[i]))} nm `;
    say(out, ...[[at + "the Sun sends ", [`${num(1000 * E, 0)} mW`], " per m² and nm. The dashed line is a black body at 5,772 K."], [at + "the slant and the ground leave ", [`${num(1000 * E * b, 1)} mW`], " per m², nm and steradian."], [at + "the air keeps ", [pc(C, 0)], " of it, so ", [`${num(1000 * E * b * C, 1)} mW`], " come out on top. Grey: without the air."], [at + "a band as wide as one of EMIT reports ", [`${num(1000 * E * b * C, 1)} mW`], ". The dots are all that the satellite gives you."]][n]); };
  pick(tools, steps, 3, (k) => { n = k; go(); }); sun.input.oninput = g.input.oninput = go; go();
}

// ---- the gases
function gases(box, alt) {
  const tools = make("div", box, "tools"), names = ["methane", "water vapour", "carbon dioxide", "N₂O and CO"], inks = ["f1", "f4", "f3", "f2"], on = [true, true, false, false]; let i = nearest(X, 2320), f;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [X[0], X.at(-1)], [0, 1.02], { yticks: [], left: 44, xticks: waves, x: "wavelength, nm", y: "light that gets through" }); const px = X.map(f.X), bits = on.reduce((a, o, k) => a + (o ? 1 << k : 0), 0); return [H, f.s + rules(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)])) + on.map((o, k) => (o ? fill(path(px, D.sets[1 << k].map(f.Y)) + `L${px.at(-1).toFixed(1)},${f.Y(1)}L${px[0].toFixed(1)},${f.Y(1)}Z`, inks[k], 0.35) : "")).join("") + line(path(px, D.sets[bits].map(f.Y)), "ink", 1.3) + upright(f, H, px[i], "ink")]; });
  names.forEach((n, k) => { const b = button(tools, n, () => { on[k] = !on[k]; b.setAttribute("aria-pressed", on[k]); p.redraw(); }); b.setAttribute("aria-pressed", on[k]); });
  key(box, names.map((n, k) => [inks[k], n, "dot"])); const out = quiet(box), go = () => { p.redraw(); say(out, `At ${count(X[i])} nm methane alone takes `, [pc(1 - D.sets[1][i])], ", water ", [pc(1 - D.sets[2][i])], ", carbon dioxide ", [pc(1 - D.sets[4][i])], ", N₂O and CO ", [pc(1 - D.sets[8][i])], "."); };
  hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go();
}

// ---- a plume against the noise
function noise(box, alt) {
  const tools = make("div", box, "tools"), P = Object.keys(D.plumes).map(Number), LP = P.map(lg), q = slider(tools, "Plume", 2, 4.4, 0.05, 3, (v) => `${count(Math.round(10 ** v / 10) * 10)} ppm m`), g = slider(tools, "The ground reflects", 0.02, 0.8, 0.01, D.ground, (v) => pc(v, 0));
  const near = D.centres.map((c, i) => i), [a, b, c] = D.noise, T = atSun(D.channels, D.angles[0]), rowOf = (i) => P.map((p) => Math.log(Math.max(-Math.log(D.plumes[p][i]), 1e-9))); const tables = near.map(rowOf); let z = [];
  const p = plot(box, alt, (W) => { const H = 250, top = Math.max(4, 1.1 * Math.max(...z)), f = frame(W, H, [D.centres[0] - 5, D.centres.at(-1) + 5], [0, top], { yticks: [], left: 40, xticks: waves, x: "wavelength, nm", y: "light that the plume takes, in noises" }), w = ((W - f.L - f.R) / z.length) * 0.7, step = [1, 2, 5, 10, 20, 50].find((s) => top / s < 6); return [H, f.s + rules(f, W, range(0, Math.floor(top / step) * step, step).map((v) => [v, num(v, 0)])) + z.map((v, i) => `<rect x="${(f.X(D.centres[i]) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${v > 1 ? "f1" : "muted"})" opacity="${v > 1 ? 1 : 0.5}"/>`).join("") + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(1)}" y2="${f.Y(1)}" stroke="var(--ink)" stroke-dasharray="4 3"/>`]; });
  key(box, [["f1", "more than the noise of its band", "dot"], ["muted", "less", "dot"]]); const out = quiet(box);
  const go = () => { q.put(); g.put(); z = near.map((i) => { const y = ((100 * D.channels_sun[i] * cosine(D.angles[0])) / Math.PI) * g.value * T[i], s = Math.abs(a[i] * Math.sqrt(b[i] + y) + c[i]), kept = Math.exp(-Math.exp(between(LP, tables[i], q.value))); return (y * (1 - kept)) / s; }); p.redraw(); const best = z.indexOf(Math.max(...z)); say(out, `The best band, at ${count(Math.round(D.centres[best]))} nm, sees `, [`${num(z[best], 1)} times`], " its noise. All bands together, with a ground and an air that you know: ", [`${num(Math.hypot(...z), 1)} times`], "."); };
  q.input.oninput = g.input.oninput = go; go();
}

// ---- the lines of the Sun
function narrow(box, alt) {
  const N = D.narrow; let i = N.sun.indexOf(Math.min(...N.sun)), f;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [N.nm[0], N.nm.at(-1)], [0, 1.08], { yticks: [], left: 44, xticks: [2310, 2330, 2350, 2370].map((v) => [v, count(v)]), x: "wavelength, nm", y: "share of the light, channels of 0.25 nm" }); const px = N.nm.map(f.X); return [H, f.s + rules(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)])) + line(path(px, N.air.map(f.Y)), "f4", 0.9, 'opacity="0.8"') + line(path(px, N.sun.map(f.Y)), "f3", 1.6) + upright(f, H, px[i], "ink")]; });
  key(box, [["f3", "what the Sun's own gases leave"], ["f4", "what our air leaves"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `At ${num(N.nm[i], 1)} nm the Sun is `, [pc(Math.abs(N.sun[i] - 1))], N.sun[i] < 1 ? " darker" : " brighter", " than a smooth Sun, before any air. Our air leaves ", [pc(N.air[i], 0)], "."); };
  hover(p.svg, (x) => { i = nearest(N.nm, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, N.nm.length - 1); go(); }); go();
}

// ---- the desert as a lamp
function lamp(box, alt) {
  const L = D.lamp, tools = make("div", box, "tools"); let name = "with", i = -1, f;
  const wet = [Math.min(...L.water), Math.max(...L.water)], m = () => L.models[name], said = (k = m()) => k.x.map((v, j) => k.ground[L.craft[j]] * Math.exp(v)), all = [...L.seen, ...Object.values(L.models).flatMap((k) => said(k))], span = [Math.min(...all) - 0.005, Math.max(...all) + 0.005], ticks = range(0.6, 1.1, 0.02).filter((v) => v > span[0] && v < span[1]).map((v) => [v, num(v, 2)]);
  const p = plot(box, alt, (W) => { const H = Math.min(W * 0.95, 340); f = frame(W, H, span, span, { yticks: [], left: 40, xticks: ticks, x: "brightness at 2.2 µm over 1.6 µm, computed", y: "the same, measured" }); const x = said(); return [H, f.s + rules(f, W, ticks) + `<line x1="${f.X(span[0])}" x2="${f.X(span[1])}" y1="${f.Y(span[0])}" y2="${f.Y(span[1])}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + L.seen.map((y, k) => `<circle cx="${f.X(x[k]).toFixed(1)}" cy="${f.Y(y).toFixed(1)}" r="${k === i ? 6 : 4}" fill="var(--f4)" opacity="${(0.25 + 0.75 * ((L.water[k] - wet[0]) / (wet[1] - wet[0]))).toFixed(2)}" stroke="var(--${k === i ? "ink" : "f4"})"/>`).join("")]; });
  key(box, [["f4", "a clear day: the darker, the more water in the air", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); i < 0 ? say(out, "When the model's air dims 2.2 µm by 1 % against 1.6 µm, the satellite sees ", [`${num(m().slope, 2)} %`], ".") : say(out, `${new Date(L.days[i]).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" })}: `, [`${num(L.water[i], 1)} cm`], " of water in the air, measured ", [num(L.seen[i], 3)], ", computed ", [num(said()[i], 3)], "."); };
  pick(tools, ["the whole model", "without the water between the lines"], 0, (n) => { name = ["with", "without"][n]; go(); });
  hover(p.svg, (x, y) => { const s = said(); let best = 1e9; L.seen.forEach((v, k) => { const d = Math.hypot(f.X(s[k]) - x, f.Y(v) - y); if (d < best) { best = d; i = k; } }); go(); }, () => { i = -1; go(); }); arrows(p.svg, (d) => { i = clamp(i + d, 0, L.days.length - 1); go(); });
}

const FIGURES = { chain, gases, noise, narrow, lamp };
