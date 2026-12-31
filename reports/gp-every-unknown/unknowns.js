// ---- the data: 270 profiles of 72 floats, their whole tracks, and the saved maps
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const dotted = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; };
const matern = (d, ell) => { const a = (Math.sqrt(3) * d) / ell; return (1 + a) * Math.exp(-a); };
const R = DATA.readings, N = R.temp.length, E0 = -1840, N0 = -960, STEP = 40, NX = 91, NY = 46, E1 = E0 + STEP * (NX - 1), N1 = N0 + STEP * (NY - 1);
const bits = (s) => { const b = unpack(s, Uint8Array); return (i) => (b[i >> 3] >> (7 - (i & 7))) & 1; };
const isSea = bits(DATA.sea), isLand = bits(DATA.land), SEA = [...Array(NX * NY).keys()].filter((i) => isSea(i)), WHERE = new Int32Array(NX * NY).fill(-1); SEA.forEach((i, k) => { WHERE[i] = k; });
const cellAt = (e, n) => { const i = Math.round((e - E0) / STEP), j = Math.round((n - N0) / STEP); return i < 0 || j < 0 || i >= NX || j >= NY ? -1 : WHERE[j * NX + i]; };
const RADIUS = 6371, LAT0 = (-64 * Math.PI) / 180, LON0 = -22.5;
const project = (lon, lat) => { const t = ((lon - LON0) * Math.PI) / 180, p = (lat * Math.PI) / 180, k = RADIUS * Math.sqrt(2 / (1 + Math.sin(LAT0) * Math.sin(p) + Math.cos(LAT0) * Math.cos(p) * Math.cos(t))); return [k * Math.cos(p) * Math.sin(t), k * (Math.cos(LAT0) * Math.sin(p) - Math.sin(LAT0) * Math.cos(p) * Math.cos(t))]; };
const latitude = (e, n) => { const r = Math.max(Math.hypot(e, n), 1e-9), c = 2 * Math.asin(r / (2 * RADIUS)); return Math.asin(Math.cos(c) * Math.sin(LAT0) + (n * Math.sin(c) * Math.cos(LAT0)) / r); };
const longitude = (e, n) => { const r = Math.max(Math.hypot(e, n), 1e-9), c = 2 * Math.asin(r / (2 * RADIUS)); return LON0 + (Math.atan2(e * Math.sin(c), r * Math.cos(LAT0) * Math.cos(c) - n * Math.sin(LAT0) * Math.sin(c)) * 180) / Math.PI; };
const place = (e, n) => { const l = longitude(e, n); return `${num(Math.abs((latitude(e, n) * 180) / Math.PI))}° S, ${num(Math.abs(l))}° ${l < 0 ? "W" : "E"}`; };
const up = (e, n) => RADIUS * (latitude(e, n) - LAT0) / 100;   // 100 km north of 64° S
const deg = (v, d = 2) => `${num(v, d)} °C`;

// ---- colours for a temperature: orange above 0 °C, blue below
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
function palette() { const low = rgb("f4"), mid = rgb("paper"), high = rgb("f1"), deep = rgb("ink"); return (v) => { const t = clamp(v, -1, 1), a = Math.abs(t), end = t < 0 ? low : high; return mid.map((m, i) => { const c = m + (end[i] - m) * Math.min(1, a * 1.25); return a > 0.8 ? c + (deep[i] - c) * (a - 0.8) * 1.6 : c; }); }; }
const css = (c) => `rgb(${c.map(Math.round).join(",")})`, themed = (draw) => new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
function bar(parent, from, to, words, value) {
  const row = make("div", parent, "say"), c = make("canvas", row); c.width = 120; c.height = 8; c.style.cssText = "display:inline-block;width:120px;height:10px;vertical-align:-1px;margin:0 6px;border:1px solid var(--rule)";
  const draw = () => { const g = c.getContext("2d"), p = palette(); for (let i = 0; i < 120; i++) { g.fillStyle = css(p(value(i / 119))); g.fillRect(i, 0, 1, 8); } };
  row.prepend(from); row.append(`${to}, ${words}`); draw(); themed(draw);
}
const TOP = 2, warmth = (p) => bar(p, "−2", "+2 °C", "at 300 m", (t) => 2 * t - 1), doubt = (p, top) => bar(p, "0", `${top} °C`, "the error bar", (t) => t);

const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };

// ---- a map of the Weddell Sea; `paint(g, m)` draws over the land, `m.at(east, north)` gives the place on the canvas
function chart(parent, alt, paint, tap, view) {   // `view` zooms in: { e, n, wide } in km
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt);
  const box = () => (view ? [view.e - view.wide, view.e + view.wide, view.n - 0.7 * view.wide, view.n + 0.7 * view.wide] : [E0, E1, N0, N1]);
  const sizes = () => { const W = c.clientWidth, [a, b, s, t] = box(), k = W / (b - a); return { W, H: (t - s) * k, k, at: (e, n) => [(e - a) * k, (t - n) * k], back: (x, y) => [x / k + a, t - y / k] }; };
  function draw() {
    const m = sizes(), q = window.devicePixelRatio || 1; if (!m.W) return;
    c.style.height = m.H + "px"; c.width = m.W * q; c.height = m.H * q; const g = c.getContext("2d"); g.setTransform(q, 0, 0, q, 0, 0);
    paint(g, m, "under");
    g.fillStyle = ink("rule"); for (let j = 0; j < 91; j++) for (let i = 0; i < 181; i++) if (isLand(j * 181 + i)) { const [x, y] = m.at(E0 + i * 20 - 10, N0 + j * 20 + 10); g.fillRect(x, y, 20 * m.k + 0.6, 20 * m.k + 0.6); }
    g.strokeStyle = ink("muted"); g.globalAlpha = 0.35; g.lineWidth = 1; const every = view ? 1 : 5;
    const curve = (pts) => { g.beginPath(); pts.forEach(([l, p], i) => g[i ? "lineTo" : "moveTo"](...m.at(...project(l, p)))); g.stroke(); };
    for (let p = -75; p <= -55; p += every) curve(range(-70, 25, 1).map((l) => [l, p])); for (let l = -80; l <= 40; l += view ? 5 : 20) curve(range(-76, -54, 1).map((p) => [l, p]));
    g.globalAlpha = 1; g.font = "11px ui-sans-serif, system-ui, sans-serif"; const mark = (words, l, p) => { const [x, y] = m.at(...project(l, p)); if (x < 4 || x > m.W - 30 || y < 12 || y > m.H - 4) return; g.lineWidth = 3; g.strokeStyle = ink("paper"); g.strokeText(words, x + 3, y - 3); g.fillStyle = ink("muted"); g.fillText(words, x + 3, y - 3); };
    paint(g, m, "over");
    if (!view) { mark("60° S", -53, -60); mark("65° S", -53, -65); mark("70° S", -40, -70.2); mark("40° W", -40, -57.4); mark("20° W", -20, -57.4); mark("0°", 0, -57.4); }
    g.strokeStyle = ink("rule"); g.lineWidth = 1; g.strokeRect(0.5, 0.5, m.W - 1, m.H - 1);
  }
  new ResizeObserver(draw).observe(c); themed(draw);
  if (tap) { c.style.touchAction = "pan-y"; const go = (e) => tap(...sizes().back(...at(c, e)), e.type); c.addEventListener("pointermove", go); c.addEventListener("pointerdown", go); }
  return { draw, canvas: c };
}
function field(g, m, value) {   // one number a sea cell, stretched over the map
  const small = document.createElement("canvas"); small.width = NX; small.height = NY;
  const s = small.getContext("2d"), image = s.createImageData(NX, NY), p = palette();
  SEA.forEach((i, k) => { const c = p(value(k)), o = 4 * ((NY - 1 - Math.floor(i / NX)) * NX + (i % NX)); image.data.set([c[0], c[1], c[2], 255], o); });
  s.putImageData(image, 0, 0); const step = STEP * m.k, [x, y] = m.at(E0, N1); g.imageSmoothingEnabled = false; g.drawImage(small, x - step / 2, y - step / 2, step * NX, step * NY);
}
const spot = (g, x, y, r, colour, edge, w = 1.3) => { g.beginPath(); g.arc(x, y, r, 0, 7); if (colour) { g.fillStyle = colour; g.fill(); } if (edge) { g.strokeStyle = edge; g.lineWidth = w; g.stroke(); } };
const profiles = (g, m, r = 1.6) => { for (let i = 0; i < N; i++) spot(g, ...m.at(R.east[i], R.north[i]), r, ink("ink"), ink("paper"), 0.6); };
function pair(box, alt, map, top) {   // the best guess and its error bar, next to each other
  const row = make("div", box, "row"), a = make("div", row), b = make("div", row), out = document.createElement("div"); make("b", a, "", "The best guess"); make("b", b, "", "How unsure it is");
  const read = (e, n) => { const k = cellAt(e, n); if (k < 0) out.textContent = "No map here: land, shallow water, or no profile within 300 km."; else { const { mean, sd } = map(); say(out, `${place(e, n)}: `, [deg(mean[k])], ", give or take ", [deg(sd[k])]); } };
  const left = chart(a, alt, (g, m, when) => { if (when === "under") field(g, m, (k) => map().mean[k] / TOP); else profiles(g, m); }, read), right = chart(b, "The error bar of the map", (g, m, when) => { if (when === "under") field(g, m, (k) => map().sd[k] / top); else profiles(g, m, 1.2); }, read);
  warmth(a); doubt(b, top); out.className = "say"; out.textContent = "Point at a map to read it. Dots: the profiles.";
  return { draw() { left.draw(); right.draw(); }, out };
}
const saved = (name) => { const w = DATA.maps[name]; return (w.ready ??= { mean: Float32Array.from(unpack(w.mean, Int16Array), (v) => v / 1000), sd: Float32Array.from(unpack(w.sd, Int16Array), (v) => v / 1000), slope: w.slope, settings: w.settings }); };

// ---- a year and a half of floats: filled with a fix, hollow without one
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const date = (d) => { const t = new Date(Date.UTC(2023, 7, 1) + d * 864e5); return `${t.getUTCDate()} ${MONTHS[t.getUTCMonth()]} ${t.getUTCFullYear()}`; };
function drift(box, alt) {
  const T = DATA.tracks, e = unpack(T.east, Int16Array), n = unpack(T.north, Int16Array), d = unpack(T.day, Int16Array), who = unpack(T.who, Uint8Array), fix = unpack(T.fix, Uint8Array), first = -170, last = 200; let now = 20, timer = 0;
  const m = chart(make("div", box), alt, (g, s, when) => {
    if (when === "under") return;
    for (let i = 1; i < e.length; i++) if (who[i] === who[i - 1] && d[i] <= now && d[i] > now - 120) { g.strokeStyle = ink("muted"); g.globalAlpha = 0.45; g.lineWidth = 1; g.setLineDash(fix[i] && fix[i - 1] ? [] : [2, 3]); g.beginPath(); g.moveTo(...s.at(e[i - 1], n[i - 1])); g.lineTo(...s.at(e[i], n[i])); g.stroke(); } g.setLineDash([]); g.globalAlpha = 1;
    let known = 0, lost = 0; const r = Math.max(3, s.W / 190);
    for (let i = 0; i < e.length; i++) { if (d[i] > now || d[i] < now - 12 || (who[i + 1] === who[i] && d[i + 1] <= now)) continue; const [x, y] = s.at(e[i], n[i]); if (fix[i]) { known++; spot(g, x, y, r, ink("f4"), ink("paper"), 0.8); } else { lost++; spot(g, x, y, r, ink("paper"), ink("f1"), 1.8); } }
    say(out, `${date(now)}: `, [count(known)], " floats with a fix, ", [count(lost)], " without.");
  });
  const tools = make("div", box, "tools"), play = button(tools, "Play the year", () => {
    if (timer) { cancelAnimationFrame(timer); timer = 0; play.textContent = "Play the year"; return; }
    now = still() ? now : first; play.textContent = "Pause"; let before = performance.now(); const go = (t) => { now = Math.min(last, now + (t - before) / 32); before = t; scrub.value = now; m.draw(); if (now < last && !still()) timer = requestAnimationFrame(go); else { timer = 0; play.textContent = "Play again"; } }; timer = requestAnimationFrame(go);
  });
  const scrub = slider(tools, "Day", first, last, 1, now, date); scrub.input.oninput = () => { now = scrub.value; scrub.put(); m.draw(); };
  key(box, [["f4", "surfaced, position from a satellite", "dot"], ["f1", "under the ice, position guessed", "dot"], ["muted", "the last four months"]]); const out = make("div", box, "say");
}

// ---- the joint distribution as a picture
const JOINT = `.joint { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.5rem; } .joint button { display: grid; gap: 0.25rem; text-align: center; padding: 0.7rem 0.3rem; align-content: start; }
.joint .sym { font: 1.25rem Georgia, "Times New Roman", serif; } .joint .sym sub { font-size: 0.65em; } .joint small { color: var(--muted); font-size: 0.8rem; line-height: 1.35; } .flow { margin: 0.2rem 0 0.5rem; }
@media (max-width: 560px) { .joint { grid-template-columns: repeat(2, minmax(0, 1fr)); } }`;
function joint(box, alt) {
  const parts = [["<i>p</i>(<b>X</b>)", "the places", "f1", "x"], ["<i>p</i>(<b>θ</b>)", "the settings", "f2", "t"], ["<i>p</i>(<i>f</i> ∣ <b>X</b>, <b>θ</b>)", "the sea: a mean and a kernel", "f3", "f"], ["<i>p</i>(<b>y</b> ∣ <i>f</i>)", "the readings", "f4", "y"]];
  const told = { x: ["We said: ", "each profile was taken where the file says. ", "The floats say: ", "205 of 270 had no fix. Steps 8 and 9 put a distribution on every one of these places."], t: ["We said: ", "one best size, width and noise. ", "The floats say: ", "many triples fit almost equally well. Steps 5 to 7 average over them."], f: ["We said: ", "the mean is a constant. ", "The floats say: ", "it is warmer to the north, and we are not sure by how much. Steps 2 to 4 leave that open."], y: ["We said: ", "every reading has the same noise, and a gap means nothing. ", "The floats say: ", "the noise is several times larger in the north, and gaps at the surface come with the cold. Steps 10 and 11."] };
  make("style", box, "", JOINT); let on = "x"; const holder = make("div", box, "flow");
  const p = plot(holder, alt, (W) => {
    const H = 190, w = Math.min(W, 560), o = (W - w) / 2, P = { x: [o + w * 0.14, 38], t: [o + w * 0.14, 150], f: [o + w * 0.5, 94], y: [o + w * 0.86, 94] }, r = 27, col = { x: "f1", t: "f2", f: "f3", y: "f4" }, sym = { x: "<tspan font-weight='700'>X</tspan>", t: "<tspan font-weight='700'>θ</tspan>", f: "<tspan font-style='italic'>f</tspan>", y: "<tspan font-weight='700'>y</tspan>" };
    let s = `<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L8,4L0,8Z" fill="var(--muted)"/></marker></defs>`;
    for (const [a, b] of [["x", "f"], ["t", "f"], ["f", "y"]]) { const [x0, y0] = P[a], [x1, y1] = P[b], L = Math.hypot(x1 - x0, y1 - y0), u = (x1 - x0) / L, v = (y1 - y0) / L; s += `<line x1="${x0 + u * (r + 3)}" y1="${y0 + v * (r + 3)}" x2="${x1 - u * (r + 5)}" y2="${y1 - v * (r + 5)}" stroke="var(--muted)" stroke-width="1.6" marker-end="url(#tip)"/>`; }
    for (const k of "xtfy") s += `<g data-k="${k}" style="cursor:pointer"><circle cx="${P[k][0]}" cy="${P[k][1]}" r="${r}" fill="${on === k ? `var(--${col[k]})` : k === "y" ? "var(--panel)" : "var(--paper)"}" stroke="var(--${col[k]})" stroke-width="2"/><text x="${P[k][0]}" y="${P[k][1] + 7}" text-anchor="middle" style="font:20px Georgia,serif;fill:${on === k ? "var(--paper)" : "var(--ink)"}">${sym[k]}</text></g>`;
    return [H, s];
  });
  p.svg.addEventListener("click", (e) => { const g = e.target.closest("g[data-k]"); if (g) set(g.dataset.k); });
  const row = make("div", box, "joint"), out = make("div", box, "say"), all = parts.map(([sym, words, c, k]) => { const b = button(row, "", () => set(k)); b.innerHTML = `<span class="sym">${sym}</span><small>${words}</small>`; b.style.borderTop = `3px solid var(--${c})`; return [k, b]; });
  const set = (k) => { on = k; all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); const [a, b, c, d] = told[k]; say(out, [a], b, [c], d); p.redraw(); }; out.style.minHeight = "4.2em"; set("x");
}

// ---- the usual map
function known(box, alt) { const m = pair(box, alt, () => saved("0000"), 0.8); box.append(m.out); }

// ---- the plain line against the trend with a GP next to it
function slope(box, alt) {
  const x = R.east.map((e, i) => up(e, R.north[i])), y = R.temp, mx = x.reduce((a, b) => a + b, 0) / N, my = y.reduce((a, b) => a + b, 0) / N, W = DATA.slope; let on = "both";
  const p = plot(box, alt, (w) => {
    const H = 290, f = frame(w, H, [-9, 8], [-2, 2.4], { yticks: [-2, -1, 0, 1, 2], xticks: [[-6, "−600"], [-3, "−300"], [0, "0"], [3, "300"], [6, "600"]], x: "km north of 64° S", y: "temperature at 300 m, °C" }), xs = range(-8.6, 7.6, 0.2), px = xs.map(f.X); let s = f.s;
    for (let i = 0; i < N; i++) s += `<circle cx="${f.X(x[i]).toFixed(1)}" cy="${f.Y(y[i]).toFixed(1)}" r="2.6" fill="var(--ink)" opacity="0.4"/>`;
    for (const [k, [b, e], c] of [["gp", W.gp, "f3"], ["line", W.plain, "f1"]]) { if (on !== "both" && on !== k) continue; const at0 = (v, q) => f.Y(clamp(my + (b + q * e) * (v - mx), -2, 2.4)); s += fill(area(px, xs.map((v) => Math.max(at0(v, -2), at0(v, 2))), xs.map((v) => Math.min(at0(v, -2), at0(v, 2)))), c, 0.25) + line(path(px, xs.map((v) => at0(v, 0))), c, 2.2); }
    return [H, s];
  });
  key(box, [["f1", "a plain line"], ["f3", "a line with a GP next to it"], ["muted", "two standard errors of the slope", "band"]]); const g = spaced(box);
  const all = [["both", "Both"], ["line", "Only the plain line"], ["gp", "Only with the GP"]].map(([k, w]) => { const b = button(g, w, () => { on = k; all.forEach(([q, c]) => c.setAttribute("aria-pressed", q === on)); p.redraw(); }); b.setAttribute("aria-pressed", k === on); return [k, b]; });
}

// ---- the ridge: every point is a sea, and its map is computed here
function solve(size, width, noise) {   // the trend is integrated out: 3 °C for the level, 0.5 °C per 100 km for the slope
  const x = R.east.map((e, i) => up(e, R.north[i])), s2 = size * size, C = Array.from({ length: N }, (_, i) => { const r = new Float64Array(N); for (let j = 0; j <= i; j++) r[j] = s2 * matern(Math.hypot(R.east[i] - R.east[j], R.north[i] - R.north[j]), width) + 9 + 0.25 * x[i] * x[j] + (i === j ? noise * noise : 0); return r; });
  for (let i = 0; i < N; i++) for (let j = 0; j <= i; j++) { let v = C[i][j]; for (let k = 0; k < j; k++) v -= C[i][k] * C[j][k]; C[i][j] = i === j ? Math.sqrt(v) : v / C[j][j]; }
  const fw = (b) => { const z = new Float64Array(N); for (let i = 0; i < N; i++) { let v = b[i]; const r = C[i]; for (let k = 0; k < i; k++) v -= r[k] * z[k]; z[i] = v / r[i]; } return z; }, z = fw(R.temp), mean = new Float32Array(SEA.length), sd = new Float32Array(SEA.length), b = new Float64Array(N);
  SEA.forEach((c, k) => { const e = E0 + (c % NX) * STEP, n = N0 + Math.floor(c / NX) * STEP, u = up(e, n); for (let i = 0; i < N; i++) b[i] = s2 * matern(Math.hypot(e - R.east[i], n - R.north[i]), width) + 9 + 0.25 * u * x[i]; const w = fw(b); mean[k] = dotted(w, z); sd[k] = Math.sqrt(Math.max(s2 + 9 + 0.25 * u * u - dotted(w, w), 0)); });
  return { mean, sd };
}
function ridge(box, alt) {
  const G = DATA.ridge, lg = Math.log, xs = G.width, ys = G.size, score = unpack(G.score, Int16Array), top = G.best; let size = G.at[0], width = G.at[1], map = solve(size, width, G.noise), f, timer = 0, draws = false;
  const c = make("div", box), p = plot(c, alt, (W) => {
    const H = 300; f = frame(W, H, [lg(xs[0]), lg(xs.at(-1))], [lg(ys[0]), lg(ys.at(-1))], { yticks: [], xticks: [100, 200, 400, 800].map((v) => [lg(v), v]), x: "width of a patch ℓ, km, log scale", y: "size σ, °C, log scale", left: 34 }); let s = "";
    const dx = (f.X(lg(xs[1])) - f.X(lg(xs[0]))), dy = f.Y(lg(ys[0])) - f.Y(lg(ys[1]));
    ys.forEach((v, j) => xs.forEach((w, i) => { const d = -score[j * xs.length + i] / 100; if (d < 12) s += `<rect x="${(f.X(lg(w)) - dx / 2).toFixed(1)}" y="${(f.Y(lg(v)) - dy / 2).toFixed(1)}" width="${(dx + 0.4).toFixed(1)}" height="${(dy + 0.4).toFixed(1)}" fill="var(--f2)" opacity="${(0.75 * Math.exp(-d / 4)).toFixed(2)}"/>`; }));
    s += f.s; for (const v of [0.5, 1, 2]) s += text(f.L - 5, f.Y(lg(v)) + 4, v, "end");
    if (draws) for (const [a, b] of G.draws) s += `<circle cx="${f.X(lg(b)).toFixed(1)}" cy="${f.Y(lg(a)).toFixed(1)}" r="1.8" fill="var(--ink)" opacity="0.55"/>`;
    return [H, s + `<circle cx="${f.X(lg(width))}" cy="${f.Y(lg(size))}" r="7" fill="none" stroke="var(--f1)" stroke-width="3"/>`];
  });
  p.svg.style.cursor = "crosshair"; p.svg.style.touchAction = "pan-y"; let down = false; const pick = (e) => { const [x, y] = at(p.svg, e); width = clamp(Math.exp(f.back(x)), xs[0], xs.at(-1)); size = clamp(Math.exp(f.up(y)), ys[0], ys.at(-1)); go(); };
  p.svg.addEventListener("pointerdown", (e) => { down = true; pick(e); }); p.svg.addEventListener("pointermove", (e) => { if (down) pick(e); }); addEventListener("pointerup", () => { down = false; });
  const tools = spaced(box), jump = (words, s, w) => button(tools, words, () => { size = s; width = w; go(); }); jump("The best pair", ...G.at); jump("Small and narrow", ...G.low); jump("Large and wide", ...G.high); const show = button(tools, "Show the draws of Step 7", () => { draws = !draws; show.setAttribute("aria-pressed", draws); p.redraw(); });
  const told = make("div", box, "say"), m = pair(box, "The map for the chosen pair", () => map, 0.8); box.append(m.out);
  function go() {
    p.redraw(); const i = xs.reduce((a, v, k) => (Math.abs(lg(v / width)) < Math.abs(lg(xs[a] / width)) ? k : a), 0), j = ys.reduce((a, v, k) => (Math.abs(lg(v / size)) < Math.abs(lg(ys[a] / size)) ? k : a), 0), d = -score[j * xs.length + i] / 100;
    say(told, "Size ", [deg(size)], ", width ", [`${count(width)} km`], ". The score is ", [d >= 300 ? "more than 300" : num(d)], " nats below the best."); clearTimeout(timer); timer = setTimeout(() => { map = solve(size, width, G.noise); m.draw(); }, 30);
  }
  go();
}

// ---- one lost float: where it could have been, before and after we read its thermometer
function lost(box, alt) {
  const L = DATA.lost; let k = 0, after = false; const view = { e: 0, n: 0, wide: 260 }, tools = spaced(box), g0 = make("div", tools, "group");
  button(g0, "Another float", () => { k = (k + 1) % L.length; look(); });
  const a = button(g0, "What the fixes say", () => set(false)), b = button(g0, "And its thermometer", () => set(true));
  const map = () => saved("1111"), pts = (f, s) => (f[s + "P"] ??= unpack(f[s], Int16Array));
  const m = chart(make("div", box), alt, (g, s, when) => {
    if (when === "under") { field(g, s, (q) => map().mean[q] / TOP); return; } const f = L[k], P = pts(f, after ? "after" : "before"), n = f.temp.length;
    g.strokeStyle = ink("ink"); for (let d = 0; d < P.length / (2 * n); d++) { g.globalAlpha = 0.18; g.lineWidth = 1; g.beginPath(); for (let i = 0; i < n; i++) { const [x, y] = s.at(P[2 * (d * n + i)] / 10, P[2 * (d * n + i) + 1] / 10); g[i ? "lineTo" : "moveTo"](x, y); } g.stroke(); g.globalAlpha = 0.6; const i = n - 1; spot(g, ...s.at(P[2 * (d * n + i)] / 10, P[2 * (d * n + i) + 1] / 10), 2.2, ink("ink")); } g.globalAlpha = 1;
    const p = palette(); f.file.forEach(([e, q], i) => spot(g, ...s.at(e, q), 6, css(p(f.temp[i] / TOP)), ink("f3"), 2.4));
  }, null, view);
  warmth(box); key(box, [["ink", "one possible path in the forty days"], ["f3", "the place in the file", "dot"]]); const out = make("div", box, "say");
  function look() { const f = L[k]; view.e = f.file.reduce((t, v) => t + v[0], 0) / f.file.length; view.n = f.file.reduce((t, v) => t + v[1], 0) / f.file.length; go(); }
  function go() { const f = L[k]; m.draw(); say(out, `Float ${f.name}, ${f.gap} days between two fixes, ${deg(Math.min(...f.temp))} to ${deg(Math.max(...f.temp))}. We know its place to about `, [`${count(after ? f.sdAfter : f.sdBefore)} km`], after ? `, and it was ${count(f.sdBefore)} km from the fixes alone.` : " in each direction."); }
  const set = (v) => { after = v; a.setAttribute("aria-pressed", !v); b.setAttribute("aria-pressed", v); go(); }; look(); set(false);
}

// ---- the noise from south to north
function noise(box, alt) {
  const Q = DATA.noise; let on = "file"; const g = spaced(box), names = { file: "Places from the file", open: "Places unknown too" };
  const all = Object.entries(names).map(([k, w]) => { const b = button(g, w, () => set(k)); return [k, b]; });
  const p = plot(box, alt, (W) => {
    const H = 260, lg = Math.log10, f = frame(W, H, [-900, 800], [-2.8, -0.3], { yticks: [], xticks: [[-600, "−600"], [-300, "−300"], [0, "0"], [300, "300"], [600, "600"]], x: "km north of 64° S", y: "noise of one reading, °C, log scale", left: 40 }); let s = f.s;
    for (const v of [0.003, 0.01, 0.03, 0.1, 0.3]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(lg(v))}" y2="${f.Y(lg(v))}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(lg(v)) + 4, v, "end");
    const y = (v) => f.Y(clamp(lg(v), -2.8, -0.3)), px = Q.at.map(f.X), c = Q[on]; s += `<line x1="${f.L}" x2="${W - f.R}" y1="${y(Q.even)}" y2="${y(Q.even)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`;
    s += fill(area(px, c.low.map(y), c.high.map(y)), "f4", 0.22) + line(path(px, c.mid.map(y)), "f4", 2.4); R.east.forEach((e, i) => { const x = f.X(up(e, R.north[i]) * 100); s += `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${H - f.B - 6}" y2="${H - f.B}" stroke="var(--muted)" opacity="0.6"/>`; });
    return [H, s];
  });
  key(box, [["f4", "noise that varies, with a 90 % band"], ["ink", "one noise for all (dashed)"], ["muted", "short lines: the profiles"]]);
  const set = (k) => { on = k; all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); p.redraw(); }; set("file");
}

// ---- one gap: the belief from the neighbours, times the chance that such a reading goes missing
function gap(box, alt) {
  const G = DATA.gap, tools = make("div", box, "tools"), share = slider(tools, "Share of cold readings that go missing", 0, 1, 0.01, 0.58, (v) => `${num(100 * v, 0)} %`), base = slider(tools, "Share of warm readings that go missing", 0, 1, 0.01, 0, (v) => `${num(100 * v, 0)} %`), LOW = -1.93, xs = range(-1.92, -0.9, 0.004);
  const prior = xs.map((t) => { const z = (Math.log(t - LOW) - G.mean) / G.sd; return Math.exp(-0.5 * z * z) / (t - LOW); }), all0 = prior.reduce((a, b) => a + b, 0) * 0.004; let post, miss;
  const p = plot(box, alt, (W) => {
    const H = 260, top = 1.1 * Math.max(...post, ...prior.map((v) => v / all0)), f = frame(W, H, [-1.95, -0.9], [0, top], { yticks: [], left: 6, xticks: [[-1.8, "−1.8"], [-1.6, "−1.6"], [-1.4, "−1.4"], [-1.2, "−1.2"], [-1, "−1.0"]], x: "temperature at 10 m, °C", y: "how plausible" }), px = xs.map(f.X), zero = xs.map(() => f.Y(0)); let s = f.s;
    s += line(path(px, prior.map((v) => f.Y(v / all0))), "muted", 1.8, 'stroke-dasharray="5 4"') + fill(area(px, zero, post.map(f.Y)), "f4", 0.25) + line(path(px, post.map(f.Y)), "f4", 2.2) + line(path(px, miss.map((v) => f.Y(v * top * 0.95))), "f1", 1.6);
    return [H, s + `<line x1="${f.X(G.truth)}" x2="${f.X(G.truth)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-width="1.6"/>`];
  });
  key(box, [["muted", "from the neighbours"], ["f1", "chance that it goes missing"], ["f4", "both together", "band"], ["ink", "the truth, read at 20 m"]]); const out = make("div", box, "say");
  const go = () => { share.put(); base.put(); miss = xs.map((t) => base.value + (share.value - base.value) / (1 + Math.exp((t - G.limit) / G.width))); const w = prior.map((v, i) => v * miss[i]), a = w.reduce((x, v) => x + v, 0) * 0.004; post = w.map((v) => (a > 0 ? v / a : 0)); p.redraw(); const m = dotted(xs, post) * 0.004, q = dotted(xs, prior) * 0.004 / all0; say(out, "Best guess ", [deg(m)], `. From the neighbours alone it is ${deg(q)}, and the truth is ${deg(G.truth)}.`, Math.abs(share.value - base.value) < 0.005 ? " Cold and warm go missing equally often, so the gap says nothing." : ""); };
  share.input.oninput = base.input.oninput = go; go();
}

// ---- all together: open the unknowns one by one
function switches(box, alt) {
  const on = [false, false, false, false], names = ["the mean m", "the settings θ", "the places x", "the noise in y"], g = spaced(box); make("span", g, "", "What do we admit we don't know?");
  const all = names.map((w, i) => { const b = button(g, w, () => { on[i] = !on[i]; go(); }); return b; }), name = () => on.map((v) => +v).join(""), average = (a) => a.reduce((t, v) => t + v, 0) / a.length;
  const m = pair(box, alt, () => saved(name()), 0.8), usual = average(saved("0000").sd);
  const p = plot(box, "The average error bar of the usual map and of the chosen one", (W) => {
    const now = average(saved(name()).sd), X = (v) => 120 + (v / 0.75) * (W - 190); let s = ""; [["the usual map", usual, "muted"], ["this map", now, "f1"]].forEach(([w, v, c], i) => { const y = 8 + i * 28; s += text(112, y + 14, w, "end", i ? "ink" : "") + `<rect x="120" y="${y}" width="${(X(v) - 120).toFixed(1)}" height="19" rx="2" fill="var(--${c})"/>` + text(X(v) + 6, y + 14, deg(v), "start", "ink"); }); return [66, s];
  });
  const told = make("div", box, "say"); box.append(m.out);
  function go() { all.forEach((b, i) => b.setAttribute("aria-pressed", on[i])); m.draw(); p.redraw(); const { settings: s, slope: b } = saved(name()), r = (q, d, u) => (on[1] ? [`${num(q[0], d)} to ${num(q[2], d)}${u}`] : [`${num(q[1], d)}${u}`]); say(told, "Size ", r(s.map((v) => v[0]), 2, " °C"), ", width ", r(s.map((v) => v[1]), 0, " km"), ...(on[0] ? [", trend ", [`${num(b[0], 2)} ± ${num(b[1], 2)} °C`], " per 100 km north"] : [", no trend"]), "."); }
  go();
}

const FIGURES = { drift, joint, known, slope, ridge, lost, noise, gap, switches };
