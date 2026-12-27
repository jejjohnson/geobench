// ---- the line near the equator: days upwards, longitude to the right
const NX = DATA.lon.length, NT = DATA.sea.days, SEA = Array.from(unpack(DATA.sea.cells, Int16Array), (v) => v / 100), MEAN = SEA.reduce((s, v) => s + v, 0) / SEA.length, B = DATA.buoys, DAYS = range(1, NT - 1, 3), WEST = (v) => `${num(Math.abs(v), 0)}° ${v < 0 ? "W" : "E"}`, SPEED = (c) => (c ? `${num(Math.abs(c), 1)}° a day to the ${c < 0 ? "west" : "east"}` : "not at all");
const READ = DAYS.flatMap((t) => B.map((j) => [DATA.lon[j], t, SEA[t * NX + j]])), CENTRE = READ.reduce((s, r) => s + r[2], 0) / READ.length;
const like = (dx, dt, [across, along, c]) => Math.exp(-0.5 * (((dx - c * dt) / across) ** 2 + (dt / along) ** 2));
const seaColour = () => { const a = rgb("f4"), m = rgb("panel"), b = rgb("f1"); return (v) => mix(m, v < MEAN ? a : b, Math.min(1, Math.abs(v - MEAN) / 3)); };
// a table of colours with axes; `value(i, j)` is the number of column i and row j, counted from below
function sheet(parent, alt, { nx, ny, x, y, H = 260, xticks, yticks, left = 34, words = "" }, value, colours, over = () => {}) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0; const T = 16, U = 20;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), X = (v) => left + ((v - x[0]) / (x[1] - x[0])) * (W - left - 4), Y = (v) => T + ((y[1] - v) / (y[1] - y[0])) * (H - T - U); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d);
    const s = document.createElement("canvas"); s.width = nx; s.height = ny; const q = s.getContext("2d"), im = q.createImageData(nx, ny), paint = colours(); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) im.data.set([...paint(value(i, j)), 255], 4 * ((ny - 1 - j) * nx + i)); q.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(s, left, T, W - left - 4, H - T - U);
    over(g, X, Y); g.strokeStyle = ink("rule"); g.strokeRect(left, T, W - left - 4, H - T - U); g.fillStyle = ink("muted"); g.font = "12px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "left"; g.fillText(words, 0, 10); g.textAlign = "right"; for (const [v, w] of yticks) g.fillText(w, left - 5, Y(v) + 4); g.textAlign = "center"; for (const [v, w] of xticks) g.fillText(w, X(v), H - 5); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw };
}
const LINE = { nx: NX, ny: NT, x: [DATA.lon[0] - 0.25, DATA.lon[NX - 1] + 0.25], y: [-0.5, NT - 0.5], xticks: [-140, -130, -120].map((v) => [v, WEST(v)]), yticks: [0, 40, 80].map((v) => [v, `${v}`]), words: "days since 20 July 2010" };
const speck = (g, x, y, r = 1.4) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = ink("ink"); g.fill(); };
const seaScale = (box) => scale(box, `${num(MEAN - 3, 0)} °C`, `${num(MEAN + 3, 0)} °C`, (t) => seaColour()(MEAN - 3 + 6 * t));

// ---- the data
function map(box, alt) {
  let id = "all"; const m = sheet(box, alt, { ...LINE, H: 340 }, (i, j) => SEA[j * NX + i], () => { const c = seaColour(), hole = mix(rgb("paper"), rgb("muted"), 0.15); return id === "all" ? c : () => hole; }, (g, X, Y) => { const c = seaColour(); for (const [x, t, v] of READ) { if (id === "all") speck(g, X(x), Y(t)); else { g.beginPath(); g.arc(X(x), Y(t), 4, 0, 7); g.fillStyle = `rgb(${c(v)})`; g.fill(); } } });
  seaScale(box); choose(make("div", box, "tools"), [["all", "The whole sea"], ["seven", "What seven buoys read"]], id, (k) => { id = k; m.redraw(); })();
}

// ---- five readings, and the two tables that we can make of them
function table2(box, alt) {
  const P = [[-140, 20], [-135, 10], [-135, 30], [-128, 20], [-122, 40]], N = P.length, tools = make("div", box, "tools"), [a, b] = halves(box, ["Five readings", "The table"]); let id = "difference", pick = [1, 0]; const f3 = (p, W) => frame(W, 270, [-145, -117], [0, 50], { left: 30, yticks: [0, 20, 40], xticks: [[-140, "140° W"], [-130, "130° W"], [-120, "120° W"]], x: " ", y: "day" });
  const arrow = (x0, y0, x1, y1, c, w = 2) => { const t = Math.atan2(y1 - y0, x1 - x0), h = (s) => `${(x1 - 7 * Math.cos(t + s)).toFixed(1)},${(y1 - 7 * Math.sin(t + s)).toFixed(1)}`; return `<line x1="${x0.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="var(--${c})" stroke-width="${w}"/><path d="M${h(0.45)}L${x1.toFixed(1)},${y1.toFixed(1)}L${h(-0.45)}" fill="none" stroke="var(--${c})" stroke-width="${w}"/>`; };
  const short = (x0, y0, x1, y1) => { const h = Math.hypot(x1 - x0, y1 - y0), a = 8 / h; return arrow(x0, y0, x1 - a * (x1 - x0), y1 - a * (y1 - y0), "f1", 2.4); };   // stops before the dot
  const far = (d) => Math.hypot(d[0] / 5, d[1] / 10), gap = ([n, m]) => [P[n][0] - P[m][0], P[n][1] - P[m][1]];
  const one = plot(a, "Five readings as dots, longitude against day", (W) => { const f = f3(P, W), [n, m] = pick, from = P[m], to = P[n]; return [270, f.s + (n !== m ? (id === "difference" ? short(f.X(from[0]), f.Y(from[1]), f.X(to[0]), f.Y(to[1])) : line(path([f.X(from[0]), f.X(to[0])], [f.Y(from[1]), f.Y(to[1])]), "f4", 2.4)) : "") + P.map((p, i) => dot(f.X(p[0]), f.Y(p[1]), "ink", 5) + text(f.X(p[0]) + 9, f.Y(p[1]) - 7, `${i + 1}`, "start", "ink")).join("")]; });
  const two = plot(b, alt, (W) => { const S = Math.min(W - 20, 260) / N, X = (m) => 20 + (m + 0.5) * S, Y = (n) => 12 + (n + 0.5) * S; let s = ""; for (let n = 0; n < N; n++) { s += text(8, Y(n) + 4, `${n + 1}`) + text(X(n), 8, `${n + 1}`); for (let m = 0; m < N; m++) { const d = gap([n, m]), k = Math.min(0.42 * S / 3.6, 7); s += `<rect data-c="${n},${m}" x="${(X(m) - S / 2).toFixed(1)}" y="${(Y(n) - S / 2).toFixed(1)}" width="${S.toFixed(1)}" height="${S.toFixed(1)}" fill="var(--panel)" stroke="var(--rule)" style="cursor:pointer"/>`; if (n !== m) s += `<g pointer-events="none">${id === "difference" ? arrow(X(m) - (d[0] / 5) * k, Y(n) + (d[1] / 10) * k, X(m) + (d[0] / 5) * k, Y(n) - (d[1] / 10) * k, "f1", 1.8) : `<circle cx="${X(m).toFixed(1)}" cy="${Y(n).toFixed(1)}" r="${(far(d) * k).toFixed(1)}" fill="var(--f4)" opacity="0.7"/>`}</g>`; } } s += `<rect x="${(X(pick[1]) - S / 2).toFixed(1)}" y="${(Y(pick[0]) - S / 2).toFixed(1)}" width="${S.toFixed(1)}" height="${S.toFixed(1)}" fill="none" stroke="var(--ink)" stroke-width="2" pointer-events="none"/>`; return [Math.max(270, N * S + 14), s]; });
  const out = quiet(box), go = () => { one.redraw(); two.redraw(); const [n, m] = pick, d = gap(pick), sign = (v, u) => `${v > 0 ? "+" : ""}${num(v, 0)} ${u}`; say(out, `Row ${n + 1}, column ${m + 1}: `, [id === "difference" ? `${sign(d[0], "degrees")}, ${sign(d[1], "days")}` : num(far(d), 2)], id === "difference" ? `. The other way round, row ${m + 1}, column ${n + 1}, every sign is turned.` : `, when 5 degrees count as much as 10 days. Row ${m + 1}, column ${n + 1} has the same number.`); };
  two.svg.addEventListener("click", (e) => { const c = e.target.getAttribute("data-c"); if (c) { pick = c.split(",").map(Number); go(); } }); choose(tools, [["difference", "Differences"], ["distance", "Distances"]], id, (k) => { id = k; go(); })();
}

// ---- how alike two readings are, for every difference
function lags(box, alt) {
  const L = DATA.lags, n = L.east.length, later = 31, both = 2 * later - 1, seen = unpack(L.corr, Int16Array), measured = (i, j) => { const t = j - later + 1; return (t < 0 ? seen[-t * n + (n - 1 - i)] : seen[t * n + i]) / 1000; };
  const O = { nx: n, ny: both, x: [-12.25, 12.25], y: [-30.5, 30.5], xticks: [[-10, "10° W"], [0, "0"], [10, "10° E"]], yticks: [-20, 0, 20].map((v) => [v, num(v, 0)]), words: "days later", H: 270 }, colours = () => { const a = rgb("f1"), m = rgb("panel"), b = rgb("f4"); return (v) => mix(m, v < 0 ? a : b, Math.min(1, Math.abs(v))); };
  const row = make("div", box, "row"); row.style.setProperty("--n", 3); const cell = (w) => { const c = make("div", row); make("b", c, "", w); return c; }, of = (s) => (i, j) => like(L.east[i], j - later + 1, s), cross = (g, X, Y) => { g.strokeStyle = ink("muted"); g.lineWidth = 0.6; g.beginPath(); g.moveTo(X(0), Y(-30.5)); g.lineTo(X(0), Y(30.5)); g.moveTo(X(-12.25), Y(0)); g.lineTo(X(12.25), Y(0)); g.stroke(); g.lineWidth = 1; };
  sheet(cell("Measured"), alt, O, measured, colours, cross); sheet(cell("A distance"), "The kernel of a distance: a round spot in the middle", O, of(DATA.round), colours, cross); sheet(cell("A distance after a tilt"), "The kernel of the difference: a narrow spot that leans to the left", O, of(DATA.tilted), colours, cross);
  scale(box, "opposite, −1", "the same, +1", (t) => colours()(2 * t - 1));
}

// ---- one fit for each speed
function speed(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "The pattern moves", -1, 1, 0.1, 0, SPEED), [a, b] = halves(box, ["The guess", "How well it fits"]); let guess = SEA; const m = sheet(a, alt, LINE, (i, j) => guess[j * NX + i], seaColour, (g, X, Y) => READ.forEach(([x, t]) => speck(g, X(x), Y(t), 1.1))), C = DATA.speeds, now = () => Math.round((S.value + 1) * 10), low = Math.min(...DATA.scan.map((s) => s.error));
  const curve = (parent, words, get, [lo, hi], ticks, c, digits) => plot(parent, words, (W) => { const f = frame(W, 128, [-1, 1], [lo, hi], { left: 42, bottom: 30, yticks: ticks, digits, xticks: [[-1, "1 west"], [-0.5, "0.5"], [0, "0"], [0.5, "0.5"], [1, "1 east"]], x: " ", y: words }); return [128, f.s + line(path(C.map(f.X), DATA.scan.map((s) => f.Y(get(s)))), c, 2.2) + dot(f.X(C[now()]), f.Y(get(DATA.scan[now()])), c, 5)]; });
  const one = curve(b, "evidence of the readings, nats", (s) => s.evidence, [-450, -320], [-440, -400, -360], "f3", 0), two = curve(b, "error between the buoys, °C", (s) => s.error, [0.4, 1.7], [0.5, 1, 1.5], "ink", 1), out = quiet(box);
  const go = () => { const { settings: [size, noise, ...shape], error, evidence } = DATA.scan[now()], s2 = size ** 2, k = (p, q) => s2 * like(p[0] - q[0], p[1] - q[1], shape), w = solveWith(cholesky(plusRidge(table(READ, READ, k), noise ** 2)), READ.map((r) => r[2] - CENTRE)); guess = SEA.map((_, c) => { const p = [DATA.lon[c % NX], Math.floor(c / NX)]; let v = CENTRE; for (let i = 0; i < READ.length; i++) if (Math.abs(READ[i][1] - p[1]) < 5 * shape[1]) v += k(p, READ[i]) * w[i]; return v; }); m.redraw(); one.redraw(); two.redraw(); say(out, `Lengths ${num(shape[0], 1)}° and ${num(shape[1], 0)} days. Error between the buoys `, [`${num(error, 2)} °C`], error === low ? ", the best of all." : "."); };
  S.input.oninput = () => { S.put(); one.redraw(); two.redraw(); }; S.input.onchange = go; go();
}

const FIGURES = { map, table: table2, lags, speed };
