// ---- the data: 21 March 2024 off Labrador; places in km east and north of 50° W, 51.5° N
const list = (p) => Float32Array.from(unpack(p.v, Int16Array), (v) => v / p.s);
const PX = list(DATA.pixels.x), PY = list(DATA.pixels.y), PT = list(DATA.pixels.t), IX = list(DATA.infrared.x), IY = list(DATA.infrared.y), IT = list(DATA.infrared.t), GX = list(DATA.grid.x), GY = list(DATA.grid.y), GW = list(DATA.grid.w);
const saved = (name) => { const m = DATA.maps[name]; return (m.ready ??= list(m)); }, ALONG = DATA.line, warm = (v, d = 1) => `${num(v, d)} °C`, steep = (v, d = 3) => `${num(v, d)} °C per km`;
const MODELS = [["points", "1. Points"], ["averages", "2. Averages"], ["averages_edge", "3. And the edge"], ["averages_edge_measured", "4. Measured errors"]];
const BOX = { west: -440, east: 440, south: -345, north: 515 };
const WARM = { of: (v) => (v - 4) / 7, from: "−2", to: "10 °C", both: true }, SCALE = { mean: WARM, sd: { of: (v) => v / 2, from: "0", to: "2 °C" }, front: { of: (v) => v / 0.12, from: "0", to: "0.12 °C per km" }, wrong: { of: (v) => v / 2, from: "−2 or colder", to: "+2 °C or warmer", both: true } };
function bar(parent, kind) {
  const row = make("div", parent, "say"), left = make("span", row), c = make("canvas", row), right = make("span", row); c.width = 120; c.height = 8; c.style.cssText = "display:inline-block;width:120px;height:10px;vertical-align:-1px;margin:0 6px;border:1px solid var(--rule)";
  const draw = () => { const s = SCALE[kind()], g = c.getContext("2d"), p = palette(); left.textContent = s.from; right.textContent = s.to; for (let i = 0; i < 120; i++) { g.fillStyle = css(p(s === WARM ? WARM.of(-2 + (12 * i) / 119) : s.both ? (2 * i) / 119 - 1 : i / 119)); g.fillRect(i, 0, 1, 8); } };
  draw(); themed(draw); return draw;
}

// ---- a map in km; `paint(g, m)` draws on it, `m.at(x, y)` gives the place on the canvas
function chart(parent, alt, paint, tap) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;max-width:480px;margin:0 auto";
  const sizes = () => { const W = c.clientWidth, k = W / (BOX.east - BOX.west); return { W, H: (BOX.north - BOX.south) * k, k, at: (x, y) => [(x - BOX.west) * k, (BOX.north - y) * k], back: (x, y) => [x / k + BOX.west, BOX.north - y / k] }; };
  function draw() {
    const m = sizes(), q = window.devicePixelRatio || 1; if (!m.W) return;
    c.style.height = m.H + "px"; c.width = m.W * q; c.height = m.H * q; const g = c.getContext("2d"); g.setTransform(q, 0, 0, q, 0, 0);
    paint(g, m); g.fillStyle = ink("rule"); for (const [x, y] of DATA.land) { const [a, b] = m.at(x - 18, y + 18); g.fillRect(a, b, 36 * m.k, 36 * m.k); }
    g.fillStyle = ink("panel"); g.strokeStyle = ink("muted"); for (const [x, y] of DATA.ice) { const [a, b] = m.at(x - 18, y + 18); g.fillRect(a, b, 36 * m.k, 36 * m.k); }
    for (const [x, y] of DATA.edge) spot(g, ...m.at(x, y), 3.4, ink("f3"), ink("paper"), 1);
    g.font = "12px ui-sans-serif, system-ui, sans-serif"; const mark = (w, x, y) => { g.lineWidth = 3; g.strokeStyle = ink("paper"); g.strokeText(w, x, y); g.fillStyle = ink("ink"); g.fillText(w, x, y); };
    mark("ice", ...m.at(-385, 190)); const [a, b] = m.at(230, -318); g.fillStyle = ink("ink"); g.fillRect(a, b, 200 * m.k, 2); mark("200 km", a, b - 6);
    g.strokeStyle = ink("rule"); g.lineWidth = 1; g.strokeRect(0.5, 0.5, m.W - 1, m.H - 1);
  }
  new ResizeObserver(draw).observe(c); themed(draw);
  if (tap) { c.style.touchAction = "pan-y"; const go = (e) => tap(...sizes().back(...at(c, e))); c.addEventListener("pointermove", go); c.addEventListener("pointerdown", go); }
  return { draw, canvas: c };
}
const nearest = (X, Y, x, y, reach) => { let k = -1, best = reach; for (let i = 0; i < X.length; i++) { const d = Math.hypot(X[i] - x, Y[i] - y); if (d < best) { best = d; k = i; } } return k; };
const cells = (g, m, X, Y, width, colour) => { for (let i = 0; i < X.length; i++) { const [a, b] = m.at(X[i], Y[i]), w = width(i) * m.k + 0.7, h = 11.2 * m.k + 0.7; g.fillStyle = css(colour(i)); g.fillRect(a - w / 2, b - h / 2, w, h); } };
const seen = (g, m) => { const p = palette(); cells(g, m, IX, IY, () => 7, (i) => p(WARM.of(IT[i]))); };

// ---- what we have
function start(box, alt) {
  let what = "pixels"; const m = chart(make("div", box), alt, (g, s) => {
    const p = palette(); if (what === "infrared") seen(g, s);
    else for (let i = 0; i < PX.length; i++) { const [a, b] = s.at(PX[i], PY[i]); g.globalAlpha = what === "size" ? 0.2 : 1; spot(g, a, b, (what === "size" ? 25 : 10) * s.k, css(p(WARM.of(PT[i]))), what === "size" ? ink("ink") : null, 0.6); g.globalAlpha = 1; }
  }, (x, y) => { const i = what === "infrared" ? nearest(IX, IY, x, y, 12) : nearest(PX, PY, x, y, 25); if (i >= 0) say(out, what === "infrared" ? "Infrared: " : "Microwave pixel: ", [warm(what === "infrared" ? IT[i] : PT[i])], `, ${count(Math.min(...DATA.edge.map(([a, b]) => Math.hypot(a - x, b - y))))} km from the nearest edge point.`); });
  const go = choose(box, [["pixels", "Microwave pixels"], ["size", "At their true size"], ["infrared", "Infrared, hidden"]], "pixels", (k) => { what = k; m.draw(); say(out, ...{ pixels: [[count(PX.length)], " pixels. Clouds don't matter to them, but next to the ice there are none."], size: ["Each circle is ", ["50 km"], " wide, where the antenna still has half of its strength. The neighbours overlap a lot."], infrared: [[count(IX.length)], " readings through the holes in the clouds. No model sees them; they score the maps."] }[k]); });
  bar(box, () => "mean"); key(box, [["f3", "points along the edge of the ice, −1.8 °C", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- the matrix of all four kinds
function matrix(box, alt) {
  const M = DATA.matrix, n = M.places, names = ["value", "pixel", "edge", "slope"], V = list(M.values); let pick = null;
  const words = { value: "the value at a place: nothing is applied", pixel: "a pixel: the kernel is averaged", edge: "a known value: nothing is applied", slope: "a slope: the kernel is differentiated" };
  const geometry = (W) => { const L = 46, side = Math.min(W - L - 6, 420); return { L, T: 22, side, c: side / 4 }; };
  const p = plot(make("div", box), alt, (W) => {
    const { L, T, side, c } = geometry(W), gap = 3, q = (c - gap) / n; let s = "";
    for (let a = 0; a < 4; a++) { s += text(L + a * c + c / 2, T - 8, names[a], "middle", "ink") + text(L - 6, T + a * c + c / 2, names[a], "end", "ink"); }
    for (let i = 0; i < 4 * n; i++) for (let j = 0; j < 4 * n; j++) { const v = V[i * 4 * n + j]; if (Math.abs(v) > 0.015) s += `<rect x="${(L + Math.floor(j / n) * c + (j % n) * q).toFixed(1)}" y="${(T + Math.floor(i / n) * c + (i % n) * q).toFixed(1)}" width="${(q + 0.35).toFixed(1)}" height="${(q + 0.35).toFixed(1)}" fill="var(--${v > 0 ? "f1" : "f4"})" opacity="${Math.min(1, Math.abs(v)).toFixed(2)}"/>`; }
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) s += `<rect x="${L + b * c}" y="${T + a * c}" width="${c - gap}" height="${c - gap}" fill="none" stroke="var(--${pick && pick[0] === a && pick[1] === b ? "ink" : "rule"})" stroke-width="${pick && pick[0] === a && pick[1] === b ? 2.5 : 1}"/>`;
    return [T + side + 4, s];
  });
  key(box, [["f1", "vary together", "dot"], ["f4", "vary against each other", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const tell = (a, b) => { pick = [a, b]; p.redraw(); const i = a * n + Math.floor(n / 2), j = b * n + Math.floor(n / 2) + 1; say(out, "Row: ", [words[names[a]]], ". Column: ", [words[names[b]]], ". Largest correlation in this block: ", [num(M.largest[a][b], 2)], "."); };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const { L, T, c } = geometry(p.svg.clientWidth), [x, y] = at(p.svg, e), b = Math.floor((x - L) / c), a = Math.floor((y - T) / c); if (a >= 0 && a < 4 && b >= 0 && b < 4) tell(a, b); });
  tell(1, 0);
}

// ---- the footprint: what it does to a front, to the covariance, and what the data say it is
const erf = (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; };
function beam(box, alt) {
  const B = DATA.beam, xs = range(-150, 150, 2), tools = make("div", box, "tools"), size = slider(tools, "Width of a pixel", 0, 100, 5, 50, (v) => `${v} km`), b = () => size.value / 2.35482;
  const front = plot(make("div", box), alt, (W) => { const f = frame(W, 190, [-150, 150], [-0.5, 7], { yticks: [0, 3, 6], x: "distance from the front, km", y: "temperature, °C" }), Y = (x) => (b() ? 3 * (1 + erf(x / b() / Math.SQRT2)) : x < 0 ? 0 : 6); const w = xs.map((x) => (b() ? 2 * Math.exp(-(x * x) / 2 / b() ** 2) : 0) - 0.5); return [190, f.s + fill(area(xs.map(f.X), xs.map(() => f.Y(-0.5)), w.map(f.Y)), "f3", 0.3) + line(`M${f.X(-150)},${f.Y(0)}H${f.X(0)}V${f.Y(6)}H${f.X(150)}`, "ink", 2) + line(path(xs.map(f.X), xs.map((x) => f.Y(Y(x)))), "f1", 2.6)]; });
  key(box, [["ink", "a front of 6 °C"], ["f1", "what the pixels show"], ["f3", "the footprint", "band"]]);
  const cov = plot(make("div", box), "The covariance of a point, a pixel and two pixels against the distance", (W) => { const f = frame(W, 185, [0, 200], [0, 1.05], { top: 26, yticks: [0, 0.5, 1], digits: 1, x: "distance, km", y: "covariance, for a sea of width 50 km" }), i = size.value / 5, d = range(0, 200, 5); const curve = (row, c, w) => line(path(d.map(f.X), row.map(f.Y)), c, w); return [185, f.s + curve(B.one[0], "ink", 1.6) + curve(B.two[i], "f2", 2.4) + curve(B.one[i], "f1", 2.4)]; });
  key(box, [["ink", "two points"], ["f1", "a pixel and a point"], ["f2", "two pixels"]]);
  const match = plot(make("div", box), "How far the blurred infrared is from the pixels, against the width of the blur", (W) => { const f = frame(W, 185, [0, 100], [0.15, 0.8], { top: 26, yticks: [0.2, 0.4, 0.6, 0.8], digits: 1, x: "width of the blur, km", y: "pixels against the blurred infrared, °C" }); let s = f.s; for (const [d, row] of Object.entries(B.match)) s += line(path(B.full.map(f.X), row.map(f.Y)), d === "21" ? "f1" : "muted", d === "21" ? 2.6 : 1, d === "21" ? "" : 'opacity="0.6"'); return [185, s + line(`M${f.X(size.value)},${f.Y(0.8)}V${f.Y(0.15)}`, "ink", 1.2, 'stroke-dasharray="4 3"')]; });
  key(box, [["f1", "21 March"], ["muted", "seven other days"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const go = () => { size.put(); front.redraw(); cov.redraw(); match.redraw(); const i = size.value / 5; say(out, "The steepest slope that is left: ", [b() ? steep(6 / b() / Math.sqrt(2 * Math.PI), 2) : "no limit"], ". A pixel keeps ", [`${num(100 * Math.sqrt(B.two[i][0]), 0)} %`], " of the spread of a point.", i ? "" : " A pixel of 0 km is a point."); };
  size.input.oninput = go; go();
}

// ---- along a line, from the ice into the warm water
const LX = ALONG.x, near = (g, f, colour, r) => ALONG.pixels.map(([x, t]) => dot(f.X(x), f.Y(t), colour, r)).join("");
const lane = (W, H, y, ticks, digits, words) => frame(W, H, [LX[0], LX[LX.length - 1]], y, { yticks: ticks, digits, left: 40, top: 26, x: "distance from the ice, km", y: words });
const cloud = (f, rows) => rows.map(([x, v]) => `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(v).toFixed(1)}" r="1.6" fill="var(--f4)" opacity="0.55"/>`).join("");
function edge(box, alt) {
  const E = ALONG.edge, steps = E.sd.length, words = (i) => (i ? `± ${E.sd[i]} °C` : "not used"); let truth = true;
  const tools = make("div", box, "tools"), s = slider(tools, "The edge is −1.8 °C", 0, steps - 1, 1, 2, words), p = plot(make("div", box), alt, (W) => {
    const f = lane(W, 260, [-6, 11], [-5, 0, 5, 10], 0, "temperature, °C"), i = s.value, m = E.mean[i], d = E.band[i]; const lo = m.map((v, k) => Math.max(-6, v - 2 * d[k])), hi = m.map((v, k) => Math.min(11, v + 2 * d[k]));
    return [260, `<rect x="${f.L}" y="${f.T}" width="${f.X(0) - f.L}" height="${260 - f.T - f.B}" fill="var(--panel)"/>` + f.s + fill(area(LX.map(f.X), lo.map(f.Y), hi.map(f.Y)), "f1", 0.22) + (truth ? cloud(f, ALONG.infrared) : "") + line(path(LX.map(f.X), m.map(f.Y)), "f1", 2.4) + near(null, f, "ink", 3) + (i ? line(`M${f.X(0)},${f.Y(-1.8 - 2 * E.sd[i])}V${f.Y(Math.min(11, -1.8 + 2 * E.sd[i]))}`, "f3", 3) + dot(f.X(0), f.Y(-1.8), "f3", 5) : "") + text((f.L + f.X(0)) / 2, 44, "ice", "middle", "ink")];
  });
  key(box, [["f1", "the last model, with two error bars"], ["ink", "pixels near the line", "dot"], ["f4", "infrared, hidden", "dot"], ["f3", "the edge", "dot"]]);
  const row = spaced(box), b = button(row, "Infrared", () => { truth = !truth; b.setAttribute("aria-pressed", truth); p.redraw(); }); b.setAttribute("aria-pressed", true); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const go = () => { s.put(); p.redraw(); const i = s.value; say(out, "Within 100 km of the ice, the map is ", [`${num(E.error[i], 2)} °C`], " off, and ", [`${num(100 * E.inside[i], 0)} %`], " of the infrared is inside two error bars.", E.sd[i] === 0.06 ? " 0.06 °C is what the salt alone would allow." : i === 2 ? " 1 °C is close to what the infrared of other days says." : ""); };
  s.input.oninput = go; go();
}
function slope(box, alt) {
  let name = "points"; const zone = make("div", box), m = () => ALONG.models[name];
  const band = (f, v, d, c, lo, hi) => fill(area(LX.map(f.X), v.map((x, k) => f.Y(Math.max(lo, x - 2 * d[k]))), v.map((x, k) => f.Y(Math.min(hi, x + 2 * d[k])))), c, 0.22) + line(path(LX.map(f.X), v.map((x) => f.Y(clamp(x, lo, hi)))), c, 2.4);
  const a = plot(zone, alt, (W) => { const f = lane(W, 200, [-6, 11], [-5, 0, 5, 10], 0, "temperature, °C"); return [200, f.s + band(f, m().mean, m().sd, "f1", -6, 11) + cloud(f, ALONG.infrared) + near(null, f, "ink", 2.6)]; });
  const b = plot(zone, "The slope of the temperature along the same line", (W) => { const f = lane(W, 200, [-0.1, 0.2], [-0.1, 0, 0.1, 0.2], 1, "slope towards the east, °C per km"); return [200, f.s + band(f, m().slope, m().slope_sd, "f2", -0.1, 0.2) + cloud(f, ALONG.slopes.filter(([, v]) => v > -0.1 && v < 0.2))]; });
  const go = choose(box, MODELS, "points", (k) => { name = k; a.redraw(); b.redraw(); const v = m().slope, i = v.indexOf(Math.max(...v)); say(out, "The steepest place on this line: ", [`${num(v[i], 3)} ± ${num(2 * m().slope_sd[i], 3)} °C per km`], `, ${count(LX[i])} km from the ice.`); });
  key(box, [["f1", "temperature"], ["f2", "slope"], ["f4", "infrared, hidden", "dot"], ["ink", "pixels", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- the maps
function maps(box, alt) {
  let name = "averages_edge_measured", what = "mean", ready = false; const m = chart(make("div", box), alt, (g, s) => {
    const p = palette(); if (what === "infrared") return seen(g, s);
    if (what === "wrong") { const v = saved(name + "_at"); return cells(g, s, IX, IY, () => 7, (i) => p(SCALE.wrong.of(v[i] - IT[i]))); }
    const v = saved(`${name}_${what}`); cells(g, s, GX, GY, (i) => GW[i], (i) => p(SCALE[what].of(v[i])));
  }, (x, y) => { if (what === "infrared" || what === "wrong") { const i = nearest(IX, IY, x, y, 12); return i >= 0 && say(out, "Infrared ", [warm(IT[i])], ", this model ", [warm(saved(name + "_at")[i])], "."); } const i = nearest(GX, GY, x, y, 12); if (i >= 0) say(out, [`${warm(saved(name + "_mean")[i])} ± ${num(2 * saved(name + "_sd")[i], 1)}`], ", front ", [steep(saved(name + "_front")[i])], "."); });
  const paint = () => { if (!ready) return; m.draw(); legend(); const s = DATA.scores[name]; say(out, what === "infrared" ? "The answer, where the sky was clear." : "", ...(what === "infrared" ? [] : ["Against the infrared: ", [`${num(s.rms, 2)} °C`], " off, ", [`${num(100 * s.inside, 0)} %`], " inside two error bars."])); };
  const one = choose(box, MODELS, name, (k) => { name = k; paint(); }), two = choose(box, [["mean", "Temperature"], ["wrong", "Against the infrared"], ["sd", "Error bar"], ["front", "Strength of the front"], ["infrared", "Infrared"]], what, (k) => { what = k; paint(); });
  const legend = bar(box, () => (what === "infrared" ? "mean" : what)), out = make("div", box, "say"); out.style.minHeight = "2.8em"; one(); two(); ready = true; paint();
}

const FIGURES = { start, matrix, beam, edge, slope, maps };
