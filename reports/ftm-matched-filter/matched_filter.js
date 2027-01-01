// ---- tutorial 12.1: the matched filter
const D = DATA, X = D.nm, B = X.length, waves = [2150, 2200, 2250, 2300, 2350].map((v) => [v, count(v)]), ends = [X[0] - 4, X.at(-1) + 4], WAYS = ["one channel", "the fingerprint", "the matched filter"];

// ---- one pixel of the plume, and ground as bright as it
function pixel(box, alt) {
  const tools = make("div", box, "tools"), S = D.shown, amount = S.reads["the matched filter"]; let n = 0, i = nearest(X, 2370), f;
  const share = S.light.map((v, k) => v / S.like[k] - 1), gas = D.faint.map((a) => Math.exp(a * amount) - 1);
  const p = plot(box, alt, (W) => { const H = 270; f = n ? frame(W, H, ends, [-0.12, 0.03], { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: "light, against ground without a plume" }) : frame(W, H, ends, [0, 1.06 * Math.max(...S.light, ...S.like)], { yticks: [], left: 46, xticks: waves, x: "wavelength, nm", y: "light, mW per m², nm and steradian" }); const px = X.map(f.X);
    return [H, f.s + upright(f, H, px[i], "ink") + (n ? rules(f, W, [-0.12, -0.08, -0.04, 0].map((v) => [v, `${v < 0 ? "−" : ""}${pc(Math.abs(v), 0)}`])) + line(path(px, gas.map(f.Y)), "f4", 1.8, 'stroke-dasharray="5 4"') + line(path(px, share.map(f.Y)), "f1", 2.2) : rules(f, W, [0, 2, 4, 6, 8].filter((v) => v < f.up(f.T)).map((v) => [v, num(v, 0)])) + line(path(px, S.like.map(f.Y)), "muted", 2) + line(path(px, S.light.map(f.Y)), "f1", 2.2))]; });
  const keys = make("div", box), out = quiet(box), go = () => { p.redraw(); keys.replaceChildren(); key(keys, n ? [["f1", "the pixel in the plume"], ["f4", `methane's fingerprint, ${about(amount)} ppm m`]] : [["f1", "a pixel in the plume"], ["muted", `the ${D.around} clean pixels most like it`]]); say(out, `At ${count(X[i])} nm the plume's pixel sends `, [`${num(S.light[i], 2)} mW`], ", the ground like it ", [`${num(S.like[i], 2)}`], `. That's `, [`${pc(Math.abs(share[i]))} ${share[i] < 0 ? "less" : "more"}`], `, and the gas alone would take ${pc(-gas[i])}.`); };
  pick(tools, ["the light", "against the ground"], 0, (k) => { n = k; go(); }); hover(p.svg, (x) => { i = nearest(X, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B - 1); go(); });
}

// ---- two channels, before and after whitening
function two(box, alt) {
  const P = D.pair, [[a, b], [, c]] = P.covariance, l = Math.sqrt(a), m = b / l, q = Math.sqrt(c - m * m), white = ([x, y]) => [x / l, (y - (m * x) / l) / q], tools = make("div", box, "tools"), g = slider(tools, "Gas added", 0, 6500, 250, 5000, (v) => `${count(v)} ppm m`); let n = 0;
  const nm = P.channels.map((k) => count(Math.round(X[k]))), t = P.target, far = Math.hypot(...white(t));
  const p = plot(box, alt, (W) => { const H = Math.min(W * 0.95, 360), view = n ? white : (v) => v, r = n ? 9 : 2.6, f = frame(W, H, n ? [-r, r] : [-r, r], [-r, r], { yticks: n ? [-5, 0, 5] : [-2, 0, 2], left: 30, xticks: (n ? [-5, 0, 5] : [-2, 0, 2]).map((v) => [v, num(v, 0)]), x: n ? "first mixture, in noises" : `light at ${nm[0]} nm, from the average`, y: n ? "second mixture, in noises" : `light at ${nm[1]} nm, from the average` }), put = (v, colour, o) => { const [x, y] = view(v); return Math.max(Math.abs(x), Math.abs(y)) > r ? "" : `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(y).toFixed(1)}" r="2.3" fill="var(--${colour})" opacity="${o}"/>`; }, [ex, ey] = view(t.map((v) => v * g.value));
    const ring = [1, 2, 3].map((k) => { const xs = [], ys = []; for (let i = 0; i <= 72; i++) { const u = k * Math.cos((i * Math.PI) / 36), w = k * Math.sin((i * Math.PI) / 36), [x, y] = n ? [u, w] : [l * u, m * u + q * w]; xs.push(f.X(x)); ys.push(f.Y(y)); } return line(path(xs, ys), "f4", 1.2, 'opacity="0.8"'); }).join("");
    return [H, f.s + boxed("tw", f, W, H, P.dots.map((v) => put(v, "muted", 0.4)).join("") + P.rich.map((v) => put(v, "f1", 0.85)).join("") + ring + `<line x1="${f.X(0)}" y1="${f.Y(0)}" x2="${f.X(ex)}" y2="${f.Y(ey)}" stroke="var(--ink)" stroke-width="3"/>` + dot(f.X(ex), f.Y(ey), "ink", 5))]; });
  key(box, [["muted", "clean ground", "dot"], ["f1", "rich pixels of the plumes", "dot"], ["ink", "where the gas moves a pixel"]]); const out = quiet(box);
  const go = () => { g.put(); p.redraw(); n ? say(out, `After whitening the ground is a round cloud, one noise wide, and ${count(g.value)} ppm m of gas move a pixel by `, [`${num(far * g.value, 1)} noises`], ".") : say(out, `The two channels go up and down together (correlation ${num(P.correlation, 3)}). ${count(g.value)} ppm m of gas move a pixel by `, [`${num(Math.abs(t[0]) * g.value, 2)} mW`], ` at ${nm[0]} nm, against ${num(l, 2)} mW that the ground does by itself.`); };
  pick(tools, ["as measured", "whitened"], 0, (k) => { n = k; go(); }); g.input.oninput = go;
}

// ---- three sets of weights
function weights(box, alt) {
  const tools = make("div", box, "tools"); let w = WAYS[2], i = nearest(X, 2370), f;
  const p = plot(box, alt, (W) => { const H = 250, v = D.heard[w].weights, top = Math.max(...v.map(Math.abs)); f = frame(W, H, ends, [-1.08, 1.08], { yticks: [], left: 34, xticks: waves, x: "wavelength, nm", y: "weight of each channel, largest = 1" }); const wide = ((W - f.L - f.R) / B) * 0.7; return [H, f.s + rules(f, W, [-1, 0, 1].map((k) => [k, num(k, 0)])) + v.map((x, k) => { const y = f.Y(x / top), z = f.Y(0); return `<rect x="${(f.X(X[k]) - wide / 2).toFixed(1)}" width="${wide.toFixed(1)}" y="${Math.min(y, z).toFixed(1)}" height="${Math.max(Math.abs(y - z), 0.5).toFixed(1)}" fill="var(--${x < 0 ? "f1" : "f4"})"/>`; }).join("")]; });
  key(box, [["f1", "darker here speaks for gas", "dot"], ["f4", "brighter here speaks for gas", "dot"]]); const out = quiet(box);
  pick(tools, WAYS, 2, (k) => { w = WAYS[k]; const h = D.heard[w]; p.redraw(); say(out, "On clean ground this reads ", [`0 ± ${about(h.noise)} ppm m`], `. Of that, the instrument's own noise makes ± ${about(h.instrument)}, the ground the rest.`); });
}

// ---- how many channels
function channels(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Channels", 1, B, 1, 2, (v) => count(v)), low = Math.min(...D.faint);
  const top = plot(box, alt, (W) => { const H = 230, f = frame(W, H, [0, lg(B) + 0.03], [2.4, 3.85], { yticks: [], left: 48, xticks: [1, 2, 5, 10, 20, 56].map((v) => [lg(v), count(v)]), x: "channels in the filter, best ones first", y: "noise of the reading, ppm m" }), px = D.falling.map((_, k) => f.X(lg(k + 1))), y = D.falling.map((v) => f.Y(lg(v))); return [H, f.s + rules(f, W, [300, 1000, 3000].map((v) => [lg(v), count(v)])) + upright(f, H, px[s.value - 1], "ink") + line(path(px, y), "f4", 2.2) + px.map((x, k) => dot(x, y[k], k === s.value - 1 ? "f1" : "f4", k === s.value - 1 ? 5 : 2.4)).join("")]; });
  const low_ = plot(box, "Methane's fingerprint, with the channels that the filter uses in orange", (W) => { const H = 130, f = frame(W, H, ends, [low * 1000 * 1.05, 0], { yticks: [], left: 48, xticks: waves, x: "wavelength, nm", y: "methane's fingerprint, and the channels in use" }), on = new Set(D.chosen.slice(0, s.value)), wide = ((W - f.L - f.R) / B) * 0.7; return [H, f.s + D.faint.map((a, k) => `<rect x="${(f.X(X[k]) - wide / 2).toFixed(1)}" width="${wide.toFixed(1)}" y="${f.Y(0).toFixed(1)}" height="${Math.max(f.Y(1000 * a) - f.Y(0), 1).toFixed(1)}" fill="var(--${on.has(k) ? "f1" : "muted"})" opacity="${on.has(k) ? 1 : 0.35}"/>`).join("")]; });
  const out = quiet(box), go = () => { s.put(); top.redraw(); low_.redraw(); const k = s.value; say(out, `With ${k === 1 ? "one channel" : `the best ${k}`} the filter reads clean ground as `, [`0 ± ${about(D.falling[k - 1])} ppm m`], k > 1 ? `. The last one to join, at ${count(Math.round(X[D.chosen[k - 1]]))} nm, took ${pc(1 - D.falling[k - 1] / D.falling[k - 2])} off.` : `, at ${count(Math.round(X[D.chosen[0]]))} nm.`); };
  s.input.oninput = go; go();
}

// ---- the same piece of desert, scored in three ways
function map(box, alt) {
  const tools = make("div", box, "tools"), C = D.crop, V = Object.fromEntries(WAYS.map((w) => [w, signed(C.maps[w].values, C.maps[w].scale)])); let w = WAYS[2], hit = null;
  const go = scene(box, alt, C.rows, C.columns, (i) => V[w][i], () => 3000, () => C.marks, (r, c) => { hit = [r, c]; tell(); }); key(box, [["f1", "gas, full colour at 3,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(box);
  const tell = () => { if (!hit) return say(out, `Seven kilometres of desert from west to east. The circles are sources that Carbon Mapper published. Noise of this score: `, [`${about(D.heard[w].noise)} ppm m`], "."); const v = V[w][hit[0] * C.columns + hit[1]]; say(out, "This pixel reads ", [`${count(v)} ppm m`], `, or ${num(v / D.heard[w].noise, 1)} noises.`); };
  pick(tools, WAYS, 2, (k) => { w = WAYS[k]; go(); tell(); });
}

const FIGURES = { pixel, two, weights, channels, map };
