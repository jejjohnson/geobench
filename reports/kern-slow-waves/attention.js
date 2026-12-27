// ---- the maps: cells of half a degree, 180° W to 125° W and 8° N to 36° N. Places are degrees from 152° W, 22° N
const ROW = Array.from(unpack(DATA.row, Int16Array)), COL = Array.from(unpack(DATA.col, Int16Array)), COLS = 111, ROWS = 57, AT = ROW.map((r, i) => [COL[i] / 2 - 27.875, r / 2 - 13.875]), MAPS = DATA.maps.map((m) => Array.from(unpack(m, Int8Array), (v) => v / 4));
const place = ([e, n]) => `${num(n + 22, 1)}° N, ${num(152 - e, 1)}° W`, blueOrange = (v, top) => { const t = clamp(v / top, -1, 1); return mix(rgb("panel"), rgb(t < 0 ? "f4" : "f1"), Math.abs(t)); };
const asked = ([e, n], bend = true) => [1, e, n, ...DATA.head.knots.map((k) => (bend ? Math.exp(-0.5 * ((n - k) / 4) ** 2) : 0))], times = (z, M) => M[0].map((_, j) => z.reduce((t, v, i) => t + v * M[i][j], 0)), KEYS = AT.map((p) => times(p, DATA.head.Wk));
const softmax = (s) => { const top = Math.max(...s), w = s.map((v) => Math.exp(v - top)), all = w.reduce((a, b) => a + b, 0); return w.map((v) => v / all); };
const heard = (p, learned, h = DATA.width) => { if (!learned) return softmax(AT.map((a) => -((a[0] - p[0]) ** 2 + (a[1] - p[1]) ** 2) / (2 * h * h))); const q = times(asked(p), DATA.head.Wq); return softmax(KEYS.map((k) => q[0] * k[0] + q[1] * k[1] - 0.5 * (k[0] ** 2 + k[1] ** 2))); };
// a grid of cells as a picture; `over(X, Y, g)` draws on top, in cells from the lower left corner
function picture(parent, alt, cols, rows, shade, over = () => {}, tall = 1, pick) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%"; const small = document.createElement("canvas"); small.width = cols; small.height = rows;
  const redraw = () => { const W = c.clientWidth; if (!W) return; const H = ((W * rows) / cols) * tall, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = `${H}px`; g.scale(d, d); const s = small.getContext("2d"), im = s.createImageData(cols, rows), land = mix(rgb("paper"), rgb("muted"), 0.35); for (let i = 0; i < cols * rows; i++) im.data.set([...land, 255], 4 * i); shade((x, y, v) => im.data.set([...v, 255], 4 * ((rows - 1 - y) * cols + x))); s.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, W, H); over((x) => ((x + 0.5) / cols) * W, (y) => H - ((y + 0.5) / rows) * H, g); };
  new ResizeObserver(redraw).observe(c); onTheme(redraw); if (pick) { c.style.cursor = "crosshair"; c.addEventListener("click", (e) => { const r = c.getBoundingClientRect(); pick(((e.clientX - r.left) / r.width) * cols - 0.5, (1 - (e.clientY - r.top) / r.height) * rows - 0.5); }); } return { redraw };
}
const cellsOf = (value, top) => (put) => ROW.forEach((r, i) => put(COL[i], r, blueOrange(value(i), top))), ring = (g, x, y, colour, r = 7) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.strokeStyle = `rgb(${rgb(colour)})`; g.lineWidth = 2.5; g.stroke(); };
const nearestTo = (x, y) => AT.reduce((b, p, i) => { const d = (COL[i] - x) ** 2 + (ROW[i] - y) ** 2; return d < b[0] ? [d, i] : b; }, [Infinity, 0])[1], FIRST = nearestTo(52, 24);

// ---- nine maps, one a week
function drift(box, alt) {
  const tools = make("div", box, "tools"), week = slider(tools, "Week", 0, MAPS.length - 1, 1, 0, (v) => `${v}, ${DATA.days[v]}`); let i = FIRST, to;
  const spot = () => { const s = heard(AT[i], true); to = [0, 1].map((k) => s.reduce((t, v, n) => t + v * AT[n][k], 0)); }, colOf = (e) => (e + 27.875) * 2, rowOf = (n) => (n + 13.875) * 2;
  const p = picture(box, alt, COLS, ROWS, cellsOf((n) => MAPS[week.value][n], 25), (X, Y, g) => { ring(g, X(COL[i]), Y(ROW[i]), "ink"); g.setLineDash([4, 3]); ring(g, X(colOf(to[0])), Y(rowOf(to[1])), "ink"); g.setLineDash([]); }, 1, (x, y) => { i = nearestTo(x, y); spot(); go(); });
  scale(box, "−25 cm", "+25 cm", (t) => blueOrange(2 * t - 1, 1)); const out = quiet(box), at = (e, n) => nearestTo(colOf(e), rowOf(n));
  const go = () => { p.redraw(); say(out, `The full circle is at ${place(AT[i])}. The level there is now `, [`${num(MAPS[week.value][i], 0)} cm`], `, and in week 8 it is ${num(MAPS[8][i], 0)} cm. In week 0, the level was `, [`${num(MAPS[0][at(...to)], 0)} cm`], " in the dashed circle. Click to move the circles."); }; week.input.oninput = () => { week.put(); go(); }; spot(); go();
}

// ---- longitude against time
function streaks(box, alt) {
  const S = Object.fromEntries(Object.entries(DATA.strips).map(([k, v]) => [k, Array.from(unpack(v, Int8Array))])), names = Object.keys(S), weeks = S[names[0]].length / COLS, tools = make("div", box, "tools"); let id = names[1];
  const shift = () => DATA.look.east[DATA.look.north.reduce((b, n, i) => (Math.abs(n - id) < Math.abs(DATA.look.north[b] - id) ? i : b), 0)];
  const p = picture(box, alt, COLS, weeks, (put) => S[id].forEach((v, i) => { if (v > -128) put(i % COLS, Math.floor(i / COLS), blueOrange(v / 4, 25)); }), (X, Y, g) => { const d = shift() * 2; g.strokeStyle = `rgb(${rgb("ink")})`; g.lineWidth = 2.5; g.setLineDash([7, 5]); const all = (weeks / 8) * d, x0 = Math.min(COLS - 2, COLS / 2 + all / 2); g.beginPath(); g.moveTo(X(x0), Y(0)); g.lineTo(X(x0 - all), Y(weeks)); g.stroke(); g.setLineDash([]); }, 0.62);
  scale(box, "−25 cm", "+25 cm", (t) => blueOrange(2 * t - 1, 1)); const out = quiet(box);
  choose(tools, names.map((k) => [k, `${k}° N`]), id, (k) => { id = k; p.redraw(); say(out, "From left to right: 180° W to 125° W. From below to above: January 2023 to December 2024. The dashed line moves ", [`${num(shift(), 1)}° to the west in eight weeks`], ", as the head has learned from the years before."); })();
}

// ---- the shares of one place
function listen(box, alt) {
  const tools = make("div", box, "tools"); let i = FIRST, id = "one", s;
  const p = picture(box, alt, COLS, ROWS, (put) => { const top = Math.max(...s); ROW.forEach((r, n) => put(COL[n], r, mix(rgb("panel"), rgb("f2"), Math.sqrt(s[n] / top)))); }, (X, Y, g) => ring(g, X(COL[i]), Y(ROW[i]), "ink"), 1, (x, y) => { i = nearestTo(x, y); go(); }), out = quiet(box);
  const go = () => { s = heard(AT[i], id === "one"); p.redraw(); const c = [0, 1].map((k) => s.reduce((t, v, n) => t + v * AT[n][k], 0)), half = [...s].sort((a, b) => b - a); let sum = 0, many = 0; while (sum < 0.9) sum += half[many++]; say(out, `The place at ${place(AT[i])} listens to a spot `, [`${num(Math.abs(c[0] - AT[i][0]), 1)}° to the ${c[0] < AT[i][0] ? "west" : "east"}`], ` and ${num(Math.abs(c[1] - AT[i][1]), 1)}° to the ${c[1] < AT[i][1] ? "south" : "north"}. ${count(many)} of the ${count(AT.length)} cells make 90 % of its guess. Click to ask another place.`); };
  choose(tools, [["one", "Attention, learned"], ["average", "Kernel smoother"]], id, (k) => { id = k; go(); })();
}

// ---- the shift of the head, as a speed
const NORTH = DATA.look.north, speed = (deg, n) => (deg * 111.2e5 * Math.cos((n * Math.PI) / 180)) / (56 * 86400), theory = (n) => { const a = (n * Math.PI) / 180, f = 1.4584e-4 * Math.sin(a), beta = (1.4584e-4 * Math.cos(a)) / 6.371e6; return (100 * beta * 2.7 ** 2) / f ** 2; };
function speeds(box, alt) {
  const v = NORTH.map((n, i) => speed(DATA.look.east[i], n)), l = NORTH.map((n, i) => speed(DATA.look.lagged[i], n));
  const p = plot(box, alt, (W) => { const f = frame(W, 290, [7.5, 36.8], [0, 27], { yticks: [0, 5, 10, 15, 20, 25], xticks: [10, 15, 20, 25, 30, 35].map((q) => [q, `${q}° N`]), x: "latitude", y: "speed to the west, cm/s" }), px = NORTH.map(f.X); return [290, f.s + inside(f, W, 290, line(path(px, NORTH.map((n) => f.Y(Math.min(theory(n), 60)))), "muted", 2, 'stroke-dasharray="6 4"')) + l.map((q, i) => dot(px[i], f.Y(q), "ink", 2.6)).join("") + line(path(px, v.map(f.Y)), "f2", 2.8)]; });
  key(box, [["f2", "what the head has learned"], ["ink", "the shift that correlates best", "dot"], ["muted", "theory of long Rossby waves"]]); const near = (n) => NORTH.reduce((b, q, i) => (Math.abs(q - n) < Math.abs(NORTH[b] - n) ? i : b), 0), out = quiet(box);
  const tell = (n) => { const i = near(n); say(out, `At ${num(NORTH[i], 0)}° N the head looks ${num(DATA.look.east[i], 1)}° to the east, so the waves move with `, [`${num(v[i], 1)} cm/s`], `. The best correlation gives ${num(l[i], 1)}, and the theory ${num(theory(NORTH[i]), 1)} cm/s.`); }; tell(22); hover(p.svg, (x) => { const W = p.svg.getBoundingClientRect().width; tell(7.5 + ((x - 44) / (W - 54)) * 29.3); }, () => tell(22));
}

// ---- the error in four bands
function bands(box, alt) {
  const C = { spread: ["muted", "Say the mean"], average: ["f4", "Kernel smoother"], one: ["f2", "Attention"], regress: ["f3", "Regression for each latitude"] }, B = DATA.bands; plot(box, alt, (W) => { const f = frame(W, 270, [0.4, 4.6], [0, 10.4], { yticks: [0, 2, 4, 6, 8, 10], xticks: ["8–15°", "15–22°", "22–29°", "29–36° N"].map((t, i) => [i + 1, t]), x: "latitude", y: "error, cm" }), w = Math.min(28, (f.X(1) - f.X(0)) * 0.2); return [270, f.s + Object.entries(C).map(([k, [c]], j) => B.map((b, g) => `<rect x="${(f.X(g + 1) + (j - 2) * w).toFixed(1)}" y="${f.Y(b[k]).toFixed(1)}" width="${(w - 1.5).toFixed(1)}" height="${(f.Y(0) - f.Y(b[k])).toFixed(1)}" fill="var(--${c})"/>`).join("")).join("")]; });
  key(box, Object.values(C)); say(quiet(box), "Between 15° and 22° N, the smoother has an error of ", [`${num(B[1].average, 1)} cm`], " and the attention ", [`${num(B[1].one, 1)} cm`], ".");
}

// ---- fewer numbers for the same matrix
function cheap(box, alt) {
  const K = DATA.cheap, C = { window: ["f2", "keep the largest shares"], rank: ["f4", "best matrix of low rank"], waves: ["f1", "random Fourier features"] }, pts = (k) => Object.entries(K[k]).map(([n, v]) => [Math.log10(+n), v]);
  plot(box, alt, (W) => { const f = frame(W, 280, [0.9, 4.1], [6, 9], { yticks: [6, 7, 8, 9], xticks: [10, 100, 1000, 10000].map((n) => [Math.log10(n), count(n)]), x: "numbers kept for each place", y: "error, cm" }); return [280, f.s + level(f, W, K.exact, "muted") + inside(f, W, 280, Object.entries(C).map(([k, [c]]) => line(path(pts(k).map((p) => f.X(p[0])), pts(k).map((p) => f.Y(Math.min(p[1], 30)))), c, 2.4) + pts(k).filter((p) => p[1] < 9).map((p) => dot(f.X(p[0]), f.Y(p[1]), c, 3)).join("")).join(""))]; });
  key(box, [...Object.values(C), ["muted", "all cells"]]); say(quiet(box), "With 30 numbers for each place: ", [`${num(K.window[30], 2)} cm`], ` with the largest shares, and ${num(K.rank[30], 2)} cm with the best matrix of rank 30. All cells: ${num(K.exact, 2)} cm.`);
}

const FIGURES = { drift, streaks, listen, speeds, bands, cheap };
