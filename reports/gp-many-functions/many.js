// ---- the data: ten days off Japan, and the saved maps (numbers by cell of the temperature map)
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const H = DATA.heights, B = DATA.buoys, ND = B.lon.length, G = DATA.grid, WEST = 141, EAST = 153, SOUTH = 30, NORTH = 42, SIDE = 48;
const hLon = Float32Array.from(unpack(H.lon, Int16Array), (v) => v / 100), hLat = Float32Array.from(unpack(H.lat, Int16Array), (v) => v / 100), hDay = Float32Array.from(unpack(H.day, Int16Array), (v) => v / 100), hCm = Float32Array.from(unpack(H.cm, Int16Array), (v) => v / 10);
const CELLS = unpack(G.cell, Int16Array), WHERE = new Int16Array(SIDE * SIDE).fill(-1); CELLS.forEach((c, k) => { WHERE[c] = k; });
const cellAt = (lon, lat) => { const i = Math.floor((lon - WEST) * 4), j = Math.floor((lat - SOUTH) * 4); return i < 0 || j < 0 || i >= SIDE || j >= SIDE ? -1 : WHERE[j * SIDE + i]; };
const saved = (name) => { const m = DATA.maps[name]; return (m.ready ??= Float32Array.from(unpack(m.values, Int16Array), (v) => v / m.scale)); };
const place = (lon, lat) => `${num(lat)}° N, ${num(lon)}° E`, warm = (v, d = 1) => `${num(v, d)} °C`, cm = (v) => `${num(v, 0)} cm`, speed = (v) => `${num(v, 2)} m/s`;
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };

// ---- colours: blue for low and cold, orange for high and warm
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
function palette() { const low = rgb("f4"), mid = rgb("paper"), high = rgb("f1"), deep = rgb("ink"); return (v) => { const t = clamp(v, -1, 1), a = Math.abs(t), end = t < 0 ? low : high; return mid.map((m, i) => { const c = m + (end[i] - m) * Math.min(1, a * 1.25); return a > 0.8 ? c + (deep[i] - c) * (a - 0.8) * 1.6 : c; }); }; }
const css = (c) => `rgb(${c.map(Math.round).join(",")})`, themed = (draw) => new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
const SCALE = { height: { of: (v) => (v - 90) / 80, from: "10", to: "170 cm", words: "sea level", both: true }, warmth: { of: (v) => (v - 11) / 11, from: "0", to: "22 °C", words: "temperature", both: true }, speed: { of: (v) => v / 1.6, from: "0", to: "1.6 m/s", words: "speed" }, sdHeight: { of: (v) => v / 25, from: "0", to: "25 cm", words: "the error bar" }, sdWarmth: { of: (v) => v / 4, from: "0", to: "4 °C", words: "the error bar" } };
function bar(parent, kind) {
  const row = make("div", parent, "say"), left = make("span", row), c = make("canvas", row), right = make("span", row); c.width = 120; c.height = 8; c.style.cssText = "display:inline-block;width:120px;height:10px;vertical-align:-1px;margin:0 6px;border:1px solid var(--rule)";
  const draw = () => { const s = SCALE[kind()], g = c.getContext("2d"), p = palette(); left.textContent = s.from; right.textContent = `${s.to}, ${s.words}`; for (let i = 0; i < 120; i++) { g.fillStyle = css(p(s.both ? (2 * i) / 119 - 1 : i / 119)); g.fillRect(i, 0, 1, 8); } };
  draw(); themed(draw); return draw;
}

// ---- a map of the box; `paint(g, m)` draws on it, `m.at(lon, lat)` gives the place on the canvas
const SQUASH = Math.cos((36 * Math.PI) / 180);
function chart(parent, alt, paint, tap) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.maxWidth = "440px"; c.style.margin = "0 auto"; c.style.display = "block";
  const sizes = () => { const W = c.clientWidth, k = W / ((EAST - WEST) * SQUASH); return { W, H: (NORTH - SOUTH) * k, k, at: (lon, lat) => [(lon - WEST) * SQUASH * k, (NORTH - lat) * k], back: (x, y) => [x / k / SQUASH + WEST, NORTH - y / k] }; };
  function draw() {
    const m = sizes(), q = window.devicePixelRatio || 1; if (!m.W) return;
    c.style.height = m.H + "px"; c.width = m.W * q; c.height = m.H * q; const g = c.getContext("2d"); g.setTransform(q, 0, 0, q, 0, 0);
    paint(g, m); g.fillStyle = ink("rule"); for (let i = 0; i < SIDE * SIDE; i++) if (WHERE[i] < 0) { const [x, y] = m.at(WEST + (i % SIDE) / 4, SOUTH + Math.floor(i / SIDE) / 4 + 0.25); g.fillRect(x, y, m.k * SQUASH / 4 + 0.6, m.k / 4 + 0.6); }
    g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.lineWidth = 3;
    const mark = (w, x, y) => { g.strokeStyle = ink("paper"); g.strokeText(w, x, y); g.fillStyle = ink("muted"); g.fillText(w, x, y); };
    for (const p of [33, 36, 39]) { const y = m.at(WEST, p)[1]; g.lineWidth = 1; g.strokeStyle = ink("muted"); g.beginPath(); g.moveTo(0, y); g.lineTo(5, y); g.stroke(); g.lineWidth = 3; mark(`${p}° N`, 8, y + 4); }
    for (const l of [144, 147, 150]) { const x = m.at(l, SOUTH)[0]; g.lineWidth = 1; g.strokeStyle = ink("muted"); g.beginPath(); g.moveTo(x, m.H); g.lineTo(x, m.H - 5); g.stroke(); g.lineWidth = 3; mark(`${l}° E`, x - 14, m.H - 8); }
    g.strokeStyle = ink("rule"); g.lineWidth = 1; g.strokeRect(0.5, 0.5, m.W - 1, m.H - 1);
  }
  new ResizeObserver(draw).observe(c); themed(draw);
  if (tap) { c.style.touchAction = "pan-y"; const go = (e) => tap(...sizes().back(...at(c, e)), e.type); c.addEventListener("pointermove", go); c.addEventListener("pointerdown", go); }
  return { draw, canvas: c };
}
function field(g, m, value) {   // one number a cell, stretched over the map
  const small = document.createElement("canvas"); small.width = small.height = SIDE;
  const s = small.getContext("2d"), image = s.createImageData(SIDE, SIDE), p = palette();
  CELLS.forEach((c, k) => { const v = p(value(k)); image.data.set([v[0], v[1], v[2], 255], 4 * ((SIDE - 1 - Math.floor(c / SIDE)) * SIDE + (c % SIDE))); });
  s.putImageData(image, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, m.W, m.H);
}
const spot = (g, x, y, r, colour, edge, w = 1.3) => { g.beginPath(); g.arc(x, y, r, 0, 7); if (colour) { g.fillStyle = colour; g.fill(); } if (edge) { g.strokeStyle = edge; g.lineWidth = w; g.stroke(); } };
function arrow(g, m, lon, lat, u, v, colour, w = 1.8, one = 1.1) {   // `one`: degrees on the map for 1 m/s
  const [x, y] = m.at(lon, lat), a = u * one * m.k, b = -v * one * m.k, L = Math.hypot(a, b), h = Math.min(5, 0.5 * L);
  if (L < 1) return; g.strokeStyle = colour; g.lineWidth = w; g.beginPath(); g.moveTo(x, y); g.lineTo(x + a, y + b); const s = a / L, t = b / L; g.moveTo(x + a - h * (s - 0.6 * t), y + b - h * (t + 0.6 * s)); g.lineTo(x + a, y + b); g.lineTo(x + a - h * (s + 0.6 * t), y + b - h * (t - 0.6 * s)); g.stroke();
}
const drifters = (g, m, r = 2) => { for (let i = 0; i < ND; i++) spot(g, ...m.at(B.lon[i], B.lat[i]), r, ink("ink"), ink("paper"), 0.7); };
function flow(g, m, name) { const u = saved("east_" + name), v = saved("north_" + name); CELLS.forEach((c, k) => { const i = c % SIDE, j = Math.floor(c / SIDE); if (i % 3 === 1 && j % 3 === 1) arrow(g, m, WEST + (i + 0.5) / 4, SOUTH + (j + 0.5) / 4, u[k], v[k], ink("ink"), 1.1, 0.8); }); }

// ---- what we have: the passes of seven satellites, and thirteen buoys
function start(box, alt) {
  let now = 10, truth = false; const m = chart(make("div", box), alt, (g, s) => {
    const p = palette(); if (truth) { const T = saved("noaa"); field(g, s, (k) => SCALE.warmth.of(T[k])); }
    else for (let i = 0; i < hLon.length; i++) if (hDay[i] <= now) spot(g, ...s.at(hLon[i], hLat[i]), Math.max(2, s.W / 170), css(p(SCALE.height.of(hCm[i]))));
    for (let i = 0; i < ND; i++) if (B.day[i] <= now) { const [x, y] = s.at(B.lon[i], B.lat[i]); if (now - B.day[i] < 1) arrow(g, s, B.lon[i], B.lat[i], B.u[i], B.v[i], ink("ink"), 2.2, 1.4); spot(g, x, y, now - B.day[i] < 1 ? 4.5 : 1.8, css(p(SCALE.warmth.of(B.temp[i]))), ink("ink"), now - B.day[i] < 1 ? 1.4 : 0.8); }
  }, (lon, lat) => { let near = 0.4, k = -1; for (let i = 0; i < ND; i++) { const d = Math.hypot((B.lon[i] - lon) * SQUASH, B.lat[i] - lat); if (B.day[i] <= now && d < near) { near = d; k = i; } } if (k >= 0) return say(out, [`Buoy ${B.name[k]}`], `, day ${num(B.day[k])}: `, [warm(B.temp[k])], ", moving at ", [speed(Math.hypot(B.u[k], B.v[k]))], B.drogue[k] ? "." : ". It has lost its drogue."); const c = cellAt(lon, lat); if (truth && c >= 0) say(out, `${place(lon, lat)}: `, [warm(saved("noaa")[c])], " on NOAA's map."); });
  const tools = make("div", box, "tools"), scrub = slider(tools, "Up to day", 0.5, 10, 0.1, 10, (v) => num(v)); scrub.input.oninput = () => { now = scrub.value; scrub.put(); m.draw(); count_(); };
  const under = [["Heights from space"], ["The answer for the temperature"]], g = spaced(box), a = button(g, under[0][0], () => set(false)), b = button(g, under[1][0], () => set(true));
  bar(box, () => "height"); bar(box, () => "warmth"); key(box, [["ink", "a buoy and its current; the colour is its temperature", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const count_ = () => { let h = 0, d = 0; for (const v of hDay) h += v <= now; for (const v of B.day) d += v <= now; say(out, [count(h)], " heights and ", [count(d)], " daily means of a buoy so far. Point at a buoy to read it."); };
  const set = (v) => { truth = v; a.setAttribute("aria-pressed", !v); b.setAttribute("aria-pressed", v); m.draw(); count_(); if (v) say(out, "NOAA's temperature map of 10 February. We keep it hidden from every model, and use it to score them."); }; set(false);
}

// ---- the covariance between any two of the four: height, current east, current north, temperature
const S = DATA.settings, GF = 9.81e-5 / (2 * 7.2921e-5 * Math.sin((36 * Math.PI) / 180)), KM = (Math.PI * 6371) / 180;
const five = (r, w) => { const s = (Math.sqrt(5) * r) / w; return (1 + s + (s * s) / 3) * Math.exp(-s); };
function heights(dx, dy) {   // k, and what its first and second slopes are made of
  const [size, w] = S.sea, s = (Math.sqrt(5) * Math.hypot(dx, dy)) / w, e = Math.exp(-s), a = size * size; return { k: a * (1 + s + (s * s) / 3) * e, one: (a * 5 * (1 + s) * e) / (3 * w * w), two: (a * 25 * e) / (3 * w ** 4) };
}
function covariance(p, q, dx, dy, mixed, physics) {
  const { k, one, two } = heights(dx, dy), r = Math.hypot(dx, dy), look = (o) => (o === 0 ? [1, 0, 0] : o === 1 ? [0, 0, physics ? -GF : 0] : o === 2 ? [0, physics ? GF : 0, 0] : [mixed ? S.ratio : 0, 0, 0]), a = look(p), b = look(q);
  let v = a[0] * b[0] * k + one * (a[0] * (b[1] * dx + b[2] * dy) - (a[1] * dx + a[2] * dy) * b[0] + a[1] * b[1] + a[2] * b[2]) - two * (a[1] * dx + a[2] * dy) * (b[1] * dx + b[2] * dy);
  if (p === q && p === 3) { const o = mixed ? S.mixed : S.alone; v += o[0] ** 2 * five(r, o[1]); } if (p === q && (p === 1 || p === 2)) { const o = physics ? S.stray : S.current; v += o[0] ** 2 * five(r, o[1]); }
  return v;
}
function matrix(box, alt) {
  const names = ["height", "current east", "current north", "temperature"], short = ["η", "u", "v", "T"], M = 22, at_ = range(0, M - 1, 1).map((i) => [(i - M / 2) * 22, (i - M / 2) * 34]), tie = [true, true]; let on = [0, 1];
  const g = spaced(box); make("span", g, "", "Ties: "); const ties = ["temperature shares the height's map", "current is the height's slope"].map((w, i) => { const b = button(g, w, () => { tie[i] = !tie[i]; go(); }); return b; });
  const c = make("canvas", make("div", box)); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;margin:0 auto;max-width:420px;cursor:pointer"; const L = 26;
  const value = (a, b) => { const p = Math.floor(a / M), q = Math.floor(b / M), [x, y] = at_[a % M], [s, t] = at_[b % M], v = (o) => covariance(o, o, 0, 0, ...tie); return covariance(p, q, x - s, y - t, ...tie) / Math.sqrt(v(p) * v(q)); };
  function draw() {
    const W = c.clientWidth, q = window.devicePixelRatio || 1; if (!W) return; c.style.height = W + "px"; c.width = c.height = W * q; const g = c.getContext("2d"), p = palette(), n = 4 * M, small = document.createElement("canvas"); small.width = small.height = n; const s = small.getContext("2d"), image = s.createImageData(n, n);
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) { const v = p(value(a, b)); image.data.set([v[0], v[1], v[2], 255], 4 * (a * n + b)); } s.putImageData(image, 0, 0); g.setTransform(q, 0, 0, q, 0, 0); g.imageSmoothingEnabled = false; const w = (W - L - 1) / 4; g.drawImage(small, L, L, 4 * w, 4 * w);
    g.strokeStyle = ink("muted"); g.lineWidth = 0.8; for (let i = 0; i <= 4; i++) { g.beginPath(); g.moveTo(L + i * w, L); g.lineTo(L + i * w, W - 1); g.moveTo(L, L + i * w); g.lineTo(W - 1, L + i * w); g.stroke(); }
    g.font = "italic 16px Georgia, serif"; g.fillStyle = ink("ink"); g.textAlign = "center"; short.forEach((t, i) => { g.fillText(t, L + (i + 0.5) * w, 17); g.fillText(t, 11, L + (i + 0.5) * w + 5); }); g.strokeStyle = ink("ink"); g.lineWidth = 2.6; g.strokeRect(L + on[1] * w, L + on[0] * w, w, w);
  }
  c.addEventListener("pointerdown", (e) => { const [x, y] = at(c, e), w = (c.clientWidth - L) / 4; on = [clamp(Math.floor((y - L) / w), 0, 3), clamp(Math.floor((x - L) / w), 0, 3)]; go(); }); new ResizeObserver(draw).observe(c); themed(draw);
  const row = make("div", box, "say"); row.textContent = "Blue: one goes up when the other goes down. White: they say nothing about each other. Orange: they go up together."; const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  function told([a, b]) {
    if (a === b) return "How this one resembles itself nearby. It fades with distance, as in every tutorial so far."; const s = [a, b].sort().join("");
    if (s === "12") return tie[1] ? "Both come from the slope of the same height, so a current to the east here goes with one to the north or south next to it." : "Two maps on their own: the block is empty.";
    if (s === "03") return tie[0] ? "Water that stands high is warm. A height reading now moves the temperature, and a thermometer moves the height." : "Two maps on their own: the block is empty.";
    if (s === "01" || s === "02") return tie[1] ? "The slope of a bump: up on one side and down on the other. So the block changes sign across its diagonal, and it is zero on it." : "Two maps on their own: the block is empty.";
    return tie[0] && tie[1] ? "Nobody tied these two directly. They meet through the height, which both of them share." : "Still empty. It fills only when both ties are on, since these two meet through the height.";
  }
  const go = () => { ties.forEach((b, i) => b.setAttribute("aria-pressed", tie[i])); draw(); say(out, [`${names[on[0]]} and ${names[on[1]]}: `.replace(/^./, (x) => x.toUpperCase())], told(on)); }; go();
}

// ---- share more, or less: the temperature map for a row of ratios
function share(box, alt) {
  const R = DATA.ratio, tools = make("div", box, "tools"), s = slider(tools, "Every cm of height is worth", 0, R.ratio.length - 1, 1, 2, (i) => `${num(R.ratio[i], 2)} °C`), row = make("div", box, "row"), a = make("div", row), b = make("div", row), T = saved("noaa"); make("b", a, "", "Our temperature map"); make("b", b, "", "NOAA's, which we did not use"); const now = () => saved("ratio_" + s.value);
  const read = (lon, lat) => { const c = cellAt(lon, lat); if (c >= 0) say(out, `${place(lon, lat)}: we say `, [warm(now()[c])], ", NOAA says ", [warm(T[c])], "."); };
  const l = chart(a, alt, (g, m) => { const v = now(); field(g, m, (k) => SCALE.warmth.of(v[k])); drifters(g, m); }, read), r = chart(b, "NOAA's temperature map of 10 February", (g, m) => { field(g, m, (k) => SCALE.warmth.of(T[k])); drifters(g, m); }, read);
  bar(box, () => "warmth"); key(box, [["ink", "the days of a buoy", "dot"]]); const told = make("div", box, "say"), out = make("div", box, "say"); out.textContent = "Point at a map to compare the two.";
  const go = () => { s.put(); l.draw(); const i = s.value, best = Math.max(...R.score); say(told, "Off by ", [warm(R.error[i])], " on average (rms). The buoys' own score is ", [i === R.score.indexOf(best) ? "the best of these" : `${num(best - R.score[i])} below the best`], `, and the temperature keeps ${warm(R.own[i])} for a map of its own.`); }; s.input.oninput = go; go();
}

// ---- one buoy pushes the height up on its right and down on its left
function push(box, alt) {
  const tools = make("div", box, "tools"), turn = slider(tools, "The buoy drifts towards", 0, 355, 5, 60, (v) => `${v}° from north`), fast = slider(tools, "at", 0, 1.5, 0.05, 1, (v) => speed(v)), c = make("canvas", box), HALF = 320, n = 81; c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;margin:0 auto;max-width:380px;cursor:crosshair;touch-action:none";
  const guess = (x, y) => { const a = (turn.value * Math.PI) / 180, u = fast.value * Math.sin(a), v = fast.value * Math.cos(a), all = GF * GF * heights(0, 0).one + S.stray[0] ** 2 + S.noise ** 2, { one } = heights(x, y); return (one * GF * (v * x - u * y) * -1 * -1) / all; };   // Cov(η(x), slope at 0) = one · (x, y) · (−1), see `covariance`
  function draw() {
    const W = c.clientWidth, q = window.devicePixelRatio || 1; if (!W) return; c.style.height = W + "px"; c.width = c.height = W * q; const g = c.getContext("2d"), p = palette(), small = document.createElement("canvas"); small.width = small.height = n; const s = small.getContext("2d"), image = s.createImageData(n, n), X = (i) => ((i + 0.5) / n) * 2 * HALF - HALF;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const v = p(guess(X(i), -X(j)) / 40); image.data.set([v[0], v[1], v[2], 255], 4 * (j * n + i)); } s.putImageData(image, 0, 0); g.setTransform(q, 0, 0, q, 0, 0); g.drawImage(small, 0, 0, W, W);
    const a = (turn.value * Math.PI) / 180, k = W / (2 * HALF), L = 110 * k * fast.value, x = W / 2 + L * Math.sin(a), y = W / 2 - L * Math.cos(a); g.strokeStyle = ink("ink"); g.lineWidth = 2.6; g.beginPath(); g.moveTo(W / 2, W / 2); g.lineTo(x, y); for (const t of [0.45, -0.45]) { g.moveTo(x, y); g.lineTo(x - 11 * Math.sin(a + t), y + 11 * Math.cos(a + t)); } if (L > 3) g.stroke(); spot(g, W / 2, W / 2, 5, ink("ink"), ink("paper"));
    g.strokeStyle = ink("muted"); g.lineWidth = 1.4; g.beginPath(); g.moveTo(12, W - 14); g.lineTo(12 + 100 * k, W - 14); g.stroke(); g.font = "11px ui-sans-serif, system-ui, sans-serif"; g.fillStyle = ink("muted"); g.fillText("100 km", 12, W - 20); g.fillText("N ↑", W - 28, 16); g.strokeStyle = ink("rule"); g.strokeRect(0.5, 0.5, W - 1, W - 1);
  }
  let down = false; const aim = (e) => { const [x, y] = at(c, e), W = c.clientWidth, a = x - W / 2, b = W / 2 - y; turn.value = (Math.round(((Math.atan2(a, b) * 180) / Math.PI + 360) / 5) * 5) % 360; fast.value = clamp((Math.hypot(a, b) * 2 * HALF) / W / 110, 0, 1.5); go(); };
  c.addEventListener("pointerdown", (e) => { down = true; aim(e); }); c.addEventListener("pointermove", (e) => { if (down) aim(e); }); addEventListener("pointerup", () => { down = false; }); new ResizeObserver(draw).observe(c); themed(draw);
  const row = make("div", box, "say"); row.textContent = "Orange: the sea stands higher than average, up to 40 cm. Blue: lower. Drag the arrow to turn it."; const out = make("div", box, "say");
  const go = () => { turn.put(); fast.put(); draw(); const a = (turn.value * Math.PI) / 180, v = guess(80 * Math.cos(a), -80 * Math.sin(a)); say(out, "From this one reading, the sea 80 km to the right of the buoy stands ", [cm(2 * v)], " higher than the sea 80 km to its left."); }; turn.input.oninput = fast.input.oninput = go; go();
}

// ---- one satellite, with and without the buoys
function back(box, alt) {
  const Q = DATA.one; let name = "with", sd = false; const row = make("div", box, "row"), a = make("div", row), b = make("div", row); make("b", a, "", "One satellite"); const head = make("b", b, "", ""); const full = saved("height_01"), I = [...hLon.keys()].filter((i) => H.sat[i] === Q.name);
  const kind = () => (sd ? "sdHeight" : "height"), value = (w) => { const v = saved((sd ? "one_sd_" : "one_") + w), s = SCALE[kind()]; return (k) => s.of(v[k]); }, dots = (g, m) => { for (const i of I) spot(g, ...m.at(hLon[i], hLat[i]), 1.4, ink("muted")); };
  const read = (lon, lat) => { const c = cellAt(lon, lat); if (c >= 0) say(out, `${place(lon, lat)}: `, [cm(saved("one_without")[c])], " from one satellite, ", [cm(saved("one_with")[c])], " with the buoys, ", [cm(full[c])], " from all seven satellites and the buoys."); };
  const l = chart(a, alt, (g, m) => { field(g, m, value("without")); dots(g, m); }, read), r = chart(b, "The same map with the currents of the buoys, or the map from all seven satellites", (g, m) => { if (name === "all") { const v = saved(sd ? "height_sd_01" : "height_01"), s = SCALE[kind()]; field(g, m, (k) => s.of(v[k])); } else { field(g, m, value("with")); dots(g, m); } drifters(g, m); }, read);
  const words = { with: "The same satellite and the buoys", all: "All seven and the buoys" }, first = choose(box, [["with", "One satellite and the buoys"], ["all", "All seven satellites"]], "with", (k) => { name = k; head.textContent = words[k]; r.draw(); }), again = bar(box, kind), g = spaced(box), t = button(g, "Show the error bar", () => { sd = !sd; t.setAttribute("aria-pressed", sd); again(); l.draw(); r.draw(); });
  key(box, [["muted", "the readings of this satellite", "dot"], ["ink", "the days of a buoy", "dot"]]); const out = make("div", box, "say"); first(); say(out, "Near a buoy, the readings of the other six satellites are off by ", [cm(Q.without)], " from this map, and by ", [cm(Q.with)], " once the buoys are in.");
}

// ---- hide a group of buoys, and predict where they went
function hidden(box, alt) {
  const F = DATA.hidden; let one = 1; const show = { alone: true, tied: true }; const colour = { alone: "f1", tied: "f3" };
  const I = () => [...B.lon.keys()].filter((i) => B.group[i] === one), m = chart(make("div", box), alt, (g, s) => {
    const v = saved("height_00"); g.globalAlpha = 0.45; field(g, s, (k) => SCALE.height.of(v[k])); g.globalAlpha = 1; for (let i = 0; i < ND; i++) if (B.group[i] !== one) spot(g, ...s.at(B.lon[i], B.lat[i]), 1.6, ink("muted"));
    for (const i of I()) if (B.day[i] % 2 < 1) { const at_ = [B.lon[i], B.lat[i]]; for (const k of ["alone", "tied"]) if (show[k]) arrow(g, s, ...at_, F[k].u[i], F[k].v[i], ink(colour[k]), 2.4, 1.7); arrow(g, s, ...at_, B.u[i], B.v[i], ink("ink"), 1.8, 1.7); spot(g, ...s.at(...at_), 3, ink("paper"), ink("ink"), 1.4); }
  });
  const g = spaced(box); make("span", g, "", "Hide "); const n = Math.max(...B.group) + 1, all = range(0, n - 1, 1).map((k) => button(g, `group ${k + 1}`, () => { one = k; go(); }));
  key(box, [["ink", "what the buoys did, every second day"], ["f1", "from the other buoys"], ["f3", "from the slope of the height"], ["muted", "buoys we kept", "dot"]]); const out = make("div", box, "say");
  const off = (k) => { const q = I(); return Math.sqrt(q.reduce((t, i) => t + (B.u[i] - F[k].u[i]) ** 2 + (B.v[i] - F[k].v[i]) ** 2, 0) / (2 * q.length)); };
  const go = () => { all.forEach((b, k) => b.setAttribute("aria-pressed", k === one)); m.draw(); const q = I(), who = new Set(q.map((i) => B.name[i])).size; say(out, `${who} ${who > 1 ? "buoys" : "buoy"}, ${q.length} days. From the other buoys we are off by `, [speed(off("alone"))], ", from the slope by ", [speed(off("tied"))], "."); }; go();
}

// ---- the curve from height to temperature: put a height in, with its error
function bend(box, alt) {
  const C = DATA.curve, tools = make("div", box, "tools"), h = slider(tools, "The height we think it is", 5, 165, 1, 45, (v) => cm(v)), e = slider(tools, "give or take", 0, 40, 1, 12, (v) => cm(v)); let how = "sigma", f;
  const f2 = (v) => { const i = clamp(v / 2, 0, C.mean.length - 1.001), k = Math.floor(i); return C.mean[k] + (i - k) * (C.mean[k + 1] - C.mean[k]); }, P = [-2.857, -1.3556, 0, 1.3556, 2.857], w = [0.01126, 0.22208, 0.53333, 0.22208, 0.01126]; let seed = 1;
  const points = () => { if (how === "plug") return [[h.value, 1]]; if (how === "sigma") return P.map((x, i) => [h.value + e.value * x, w[i]]); const z = normals(seed); return range(1, 40, 1).map(() => [h.value + e.value * z(), 1 / 40]); };
  const p = plot(box, alt, (W) => {
    const HT = 320; f = frame(W, HT, [0, 180], [0, 24], { yticks: [0, 5, 10, 15, 20], xticks: [0, 40, 80, 120, 160].map((v) => [v, v]), x: "height of the sea, cm", y: "temperature, °C" }); let s = f.s; const xs = range(0, 180, 2), px = xs.map(f.X);
    C.seenH.forEach((v, i) => { s += `<circle cx="${f.X(v).toFixed(1)}" cy="${f.Y(C.seenT[i]).toFixed(1)}" r="1.5" fill="var(--muted)" opacity="0.35"/>`; });
    s += fill(area(px, C.mean.map((v, i) => f.Y(clamp(v - 2 * C.sd[i], 0, 24))), C.mean.map((v, i) => f.Y(clamp(v + 2 * C.sd[i], 0, 24)))), "f2", 0.2) + line(path(px, C.mean.map((v) => f.Y(v))), "f2", 2.4); C.buoyH.forEach((v, i) => { s += dot(f.X(v), f.Y(B.temp[i]), "ink", 2.6); });
    const q = points(), m = q.reduce((t, [v, a]) => t + a * f2(v), 0); for (const [v, a] of q) { const o = Math.max(0.35, Math.min(1, 2.2 * a + (how === "draws" ? 0.2 : 0))), x = f.X(clamp(v, 0, 180)), y = f.Y(f2(v)); s += `<line x1="${x}" x2="${x}" y1="${HT - f.B}" y2="${y}" stroke="var(--f1)" opacity="${0.6 * o}"/><line x1="${f.L}" x2="${x}" y1="${y}" y2="${y}" stroke="var(--f1)" opacity="${0.6 * o}"/><circle cx="${x}" cy="${y}" r="${how === "draws" ? 3 : 4.5}" fill="var(--f1)" opacity="${o}"/>`; }
    return [HT, s + `<path d="M${f.L},${f.Y(m)}l-7,-5v10Z" fill="var(--f1)"/>`];
  });
  key(box, [["f2", "the curve f₂, learned from the buoys, with two error bars", "band"], ["ink", "a day of a buoy", "dot"], ["muted", "NOAA's map against our height, not used", "dot"], ["f1", "the heights we send through"]]);
  const first = choose(box, [["plug", "The best height only"], ["sigma", "Five sigma points"], ["draws", "Forty draws"]], "sigma", (k) => { how = k; go(); }), out = make("div", box, "say");
  const go = () => { h.put(); e.put(); p.redraw(); const q = points(), m = q.reduce((t, [v, a]) => t + a * f2(v), 0), s = Math.sqrt(q.reduce((t, [v, a]) => t + a * (f2(v) - m) ** 2, 0)); say(out, "The temperature comes out at ", [warm(m)], how === "plug" ? ", and it knows nothing about the error of the height." : ", give or take ", ...(how === "plug" ? [] : [[warm(s)], ` from the height alone${how === "draws" ? ", with 40 trips through the curve" : ", with 5 trips through the curve"}.`])); }; h.input.oninput = e.input.oninput = () => { go(); }; first();
}

// ---- a walk north across the front
function walk(box, alt) {
  const col = range(0, SIDE - 1, 1).map((j) => WHERE[j * SIDE + 14]).filter((k) => k >= 0), lat = col.map((k) => SOUTH + (Math.floor(CELLS[k] / SIDE) + 0.5) / 4), T = saved("noaa"); let on = "warmth_00"; const names = { warmth_00: "On its own", warmth_11: "Mixed with the height", stack: "A curve of the height" };
  const p = plot(box, alt, (W) => {
    const HT = 280, f = frame(W, HT, [32, 42], [-2, 26], { yticks: [0, 5, 10, 15, 20, 25], xticks: [32, 34, 36, 38, 40].map((v) => [v, `${v}° N`]), x: "going north along 144.6° E", y: "temperature, °C" }), I = col.map((_, i) => i).filter((i) => lat[i] >= 32), px = I.map((i) => f.X(lat[i])), v = saved(on), s = saved(on.replace(/^(warmth|stack)/, "$1_sd")), y = (t) => f.Y(clamp(t, -2, 26));
    return [HT, f.s + fill(area(px, I.map((i) => y(v[col[i]] - 2 * s[col[i]])), I.map((i) => y(v[col[i]] + 2 * s[col[i]]))), "f2", 0.2) + line(path(px, I.map((i) => y(v[col[i]]))), "f2", 2.4) + line(path(px, I.map((i) => y(T[col[i]]))), "ink", 2)];
  });
  key(box, [["ink", "NOAA's map, not used"], ["f2", "ours, with two error bars", "band"]]); const out0 = () => { const v = saved(on); return Math.sqrt(col.reduce((t, k, i) => t + (lat[i] >= 32 ? (v[k] - T[k]) ** 2 : 0), 0) / lat.filter((l) => l >= 32).length); };
  const first = choose(box, Object.entries(names), on, (k) => { on = k; p.redraw(); say(out, "Along this line we are off by ", [warm(out0())], "."); }), out = make("div", box, "say"); first();
}

// ---- all together: switch the ties on and off
function together(box, alt) {
  const on = { mixed: false, physics: false, stack: false }, g = spaced(box); make("span", g, "", "Tie them: "); let what = "warmth"; const E = DATA.errors;
  const words = { mixed: "temperature shares the map", stack: "temperature is a curve of the height", physics: "current is the slope" }, all = Object.entries(words).map(([k, w]) => [k, button(g, w, () => { on[k] = !on[k]; if (k === "stack" && on.stack) { on.mixed = false; on.physics = true; } if (k === "mixed" && on.mixed) on.stack = false; if (k === "physics" && !on.physics) on.stack = false; go(); })]);
  const name = () => `${+on.mixed}${+on.physics}`, m = chart(make("div", box), alt, (g, s) => {
    if (what === "warmth") { const v = saved(on.stack ? "stack" : "warmth_" + name()); field(g, s, (k) => SCALE.warmth.of(v[k])); drifters(g, s); } else if (what === "height") { const v = saved("height_" + name()); field(g, s, (k) => SCALE.height.of(v[k])); }
    else { const u = saved("east_" + name()), v = saved("north_" + name()); field(g, s, (k) => SCALE.speed.of(Math.hypot(u[k], v[k]))); flow(g, s, name()); drifters(g, s); }
  }, (lon, lat) => { const c = cellAt(lon, lat); if (c < 0) return; say(out, `${place(lon, lat)}: `, [cm(saved("height_" + name())[c])], ", ", [speed(Math.hypot(saved("east_" + name())[c], saved("north_" + name())[c]))], ", ", [warm(saved(on.stack ? "stack" : "warmth_" + name())[c])], "."); });
  const again = bar(box, () => what), first = choose(box, [["warmth", "Temperature"], ["speed", "Current"], ["height", "Height"]], what, (k) => { what = k; again(); m.draw(); });
  const p = plot(box, "The errors of the chosen model", (W) => { const X = (v, top) => 150 + (v / top) * (W - 215); let s = ""; [["temperature, whole map", on.stack ? E.warmth.stack : E.warmth[name()], 5, warm, "f1"], ["current, hidden buoys", E.current[name()], 0.4, speed, "f3"]].forEach(([w, v, top, show, c], i) => { const y = 8 + i * 28; s += text(142, y + 14, w, "end", "ink") + `<rect x="150" y="${y}" width="${(X(v, top) - 150).toFixed(1)}" height="19" rx="2" fill="var(--${c})"/>` + text(X(v, top) + 6, y + 14, show(v), "start", "ink"); }); return [66, s]; });
  const out = make("div", box, "say"); out.textContent = "The bars say how far off we are (rms). Point at the map to read all three."; const go = () => { all.forEach(([k, b]) => b.setAttribute("aria-pressed", on[k])); m.draw(); p.redraw(); }; first(); go();
}

const FIGURES = { start, matrix, share, push, back, hidden, bend, walk, together };
