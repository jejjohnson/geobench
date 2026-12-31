const PLACES = DATA.places, NAMES = DATA.names, NORTH = PLACES[11], SEA = DATA.sea;
const cm = (v, d = 1) => `${num(v, d)} cm`, DAY = 864e5;
const date = (first, n) => new Date(Date.parse(first) + n * DAY).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
// a curve with holes where a value is missing
const curve = (xs, vs, y, c, w) => { let out = "", from = 0; for (let i = 0; i <= vs.length; i++) if (i === vs.length || vs[i] === null) { if (i - from > 1) out += line(path(xs.slice(from, i), vs.slice(from, i).map(y)), c, w); from = i + 1; } return out; };

// ---- twelve curves, one above the other
function start(box, alt) {
  const FIRST = DATA.start.first, Y = DATA.start.y, N = Y.length, tools = make("div", box, "tools"), speed = slider(tools, "Speed of the line", 40, 400, 4, 104, (v) => `${v} km a day`); let day = 20;
  const H = 470, T = 16, B = 34, up = (km) => H - B - 26 - (km / NORTH) * (H - B - T - 56);
  const p = plot(make("div", box), alt, (W) => {
    const L = W < 520 ? 92 : 110, X = (t) => L + (t / (N - 1)) * (W - L - 6), unit = 1.15; let s = "";
    for (let t = 0; t < N; t += W < 520 ? 45 : 30) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${T}" y2="${H - B}" stroke="var(--rule)"/>` + text(X(t), H - B + 16, date(FIRST, t).slice(0, -5), t === 0 ? "start" : t === N - 1 ? "end" : "middle");
    const label = PLACES.map(up); for (let g = 1; g < 12; g++) label[g] = Math.min(label[g], label[g - 1] - 13);
    PLACES.forEach((km, g) => { s += text(L - 8, label[g] + 4, NAMES[g], "end", g === 10 ? "ink" : "") + curve(range(0, N - 1, 1).map(X), Y.map((r) => r[g]), (v) => up(km) - v * unit, "f4", 1.5); });
    { const last = Math.min(N - 1, day + NORTH / speed.value), km = (last - day) * speed.value; s += line(path([X(day), X(last)], [up(0), up(km)]), "f1", 2.4) + dot(X(day), up(0), "f1", 4.5); }
    const gap = (up(PLACES[10]) + up(NORTH)) / 2; s += `<line x1="${W - 12}" x2="${W - 12}" y1="${gap + 10 * unit}" y2="${gap - 10 * unit}" stroke="var(--ink)" stroke-width="2"/>` + text(W - 18, gap + 4, "20 cm", "end", "ink");
    return [H, s];
  });
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const W = p.svg.clientWidth, L = W < 520 ? 92 : 110; day = clamp(Math.round(((at(p.svg, e)[0] - L) / (W - L - 6)) * (N - 1)), 0, N - 1); draw(); });
  key(box, [["f4", "sea level at one gauge, south at the bottom"], ["f1", "somebody who walks up the coast at this speed"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, `Leaves San Diego on ${date(FIRST, day)} and needs `, [`${num(NORTH / speed.value, 1)} days`], " to Neah Bay."); };
  speed.input.oninput = () => { speed.put(); draw(); }; draw();
}

// ---- one step of the model
const SIZE = SEA.wave_size, REACH = SEA.wave_range, MEMORY = SEA.wave_memory, like = (d) => { const a = (Math.sqrt(3) * Math.abs(d)) / REACH; return (1 + a) * Math.exp(-a); };
const NODES = PLACES.flatMap((b, g) => { if (!g) return [0]; const a = PLACES[g - 1], n = Math.ceil((b - a) / 60); return range(1, n, 1).map((i) => a + ((b - a) * i) / n); }), S = NODES.length;
const INVERSE = (() => { const M = NODES.map((a, i) => [...NODES.map((b, j) => like(a - b) + (i === j ? 1e-8 : 0)), ...NODES.map((_, j) => +(i === j))]); for (let k = 0; k < S; k++) { const v = M[k][k]; for (let j = 0; j < 2 * S; j++) M[k][j] /= v; for (let i = 0; i < S; i++) if (i !== k) { const g = M[i][k]; if (g) for (let j = k; j < 2 * S; j++) M[i][j] -= g * M[k][j]; } } return M.map((r) => r.slice(S)); })();
// from a sea that we know exactly: the guess and its error bar after j days
function later(sea, speed, j) {
  const keep = Math.exp(-j / MEMORY);
  return NODES.map((s) => { const k = NODES.map((b) => like(s - j * speed - b)), w = INVERSE.map((r) => r.reduce((a, v, i) => a + v * k[i], 0)); return [keep * w.reduce((a, v, i) => a + v * sea[i], 0), SIZE * Math.sqrt(Math.max(0, 1 - keep * keep * w.reduce((a, v, i) => a + v * k[i], 0)))]; });
}
function step(box, alt) {
  const TODAY = NODES.map((s) => 7 * Math.exp(-(((s - 480) / 260) ** 2)) - 5 * Math.exp(-(((s - 1450) / 300) ** 2)));
  const tools = make("div", box, "tools"), speed = slider(tools, "Speed", 0, 400, 8, 104, (v) => (v ? `${v} km a day` : "standing still")), days = slider(tools, "Days ahead", 0, 12, 1, 3, (v) => `${v}`);
  const p = plot(make("div", box), alt, (W) => {
    const f = frame(W, 280, [0, NORTH], [-12, 12], { yticks: [-10, 0, 10], x: "distance up the coast, km (San Diego to Neah Bay)", y: "sea level of the wave, cm" }), xs = NODES.map(f.X), r = later(TODAY, speed.value, days.value), Y = (v) => f.Y(clamp(v, -12, 12));
    return [280, f.s + fill(area(xs, r.map(([m, e]) => Y(m - 2 * e)), r.map(([m, e]) => Y(m + 2 * e))), "f1", 0.18) + line(path(xs, TODAY.map(f.Y)), "f4", 1.8, 'stroke-dasharray="5 4"') + line(path(xs, r.map(([m]) => Y(m))), "f1", 2.6) + PLACES.map((k) => dot(f.X(k), f.Y(-12), "ink", 3.4)).join("")];
  });
  key(box, [["f4", "the sea today, known everywhere"], ["f1", "our guess for later"], ["f1", "two error bars", "band"], ["ink", "gauge", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const r = later(TODAY, speed.value, days.value), a = r[0][1], b = r[S - 1][1]; say(out, "Error bar in San Diego: ", [cm(a)], ", at Neah Bay: ", [cm(b)], `, and ${cm(SIZE)} if we knew nothing. `, !days.value ? "Today we know everything." : speed.value ? "In the south the water comes from outside of our coast, so it is news." : "Standing still, all places forget at the same speed."); };
  for (const t of [speed, days]) t.input.oninput = () => { t.put(); draw(); }; draw();
}

// ---- the kernel of the waves
function kernel(box, alt) {
  const tools = make("div", box, "tools"), speed = slider(tools, "Speed", 0, 400, 8, 104, (v) => (v ? `${v} km a day` : "standing still"));
  const canvas = make("canvas", box), ROWS = 81, COLS = 121; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); canvas.style.cursor = "crosshair"; let pick = [5, 520];
  const k = (t, d) => Math.exp(-Math.abs(t) / MEMORY) * like(d - speed.value * t), L = 44, B = 36, T = 16;
  const draw = () => {
    const W = canvas.clientWidth, H = 300, q = devicePixelRatio || 1; if (!W) return; canvas.width = W * q; canvas.height = H * q; canvas.style.height = H + "px"; const g = canvas.getContext("2d"), paint = palette(); g.scale(q, q); const w = (W - L - 6) / COLS, h = (H - T - B) / ROWS;
    for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) { g.fillStyle = css(paint(0.8 * k(-10 + (20 * (j + 0.5)) / COLS, 1500 - (3000 * (i + 0.5)) / ROWS))); g.fillRect(L + j * w, T + i * h, w + 0.6, h + 0.6); }
    const X = (t) => L + ((t + 10) / 20) * (W - L - 6), Y = (d) => T + ((1500 - d) / 3000) * (H - T - B);
    g.fillStyle = ink("muted"); g.font = "12px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "center"; for (const t of [-10, -5, 0, 5, 10]) g.fillText(num(t, 0), clamp(X(t), L + 8, W - 14), H - B + 16); g.fillText("days later", (L + W) / 2, H - 3); g.textAlign = "right"; for (const d of [-1000, 0, 1000]) g.fillText(num(d, 0), L - 5, Y(d) + 4); g.textAlign = "left"; g.fillText("km further north", 0, 11);
    g.strokeStyle = ink("muted"); g.lineWidth = 1; g.beginPath(); g.moveTo(L, Y(0)); g.lineTo(W - 6, Y(0)); g.moveTo(X(0), T); g.lineTo(X(0), H - B); g.stroke(); spot(g, X(pick[0]), Y(pick[1]), 6, null, ink("ink"), 2);
    const v = k(...pick), when = pick[0] ? `${num(Math.abs(pick[0]), 1)} days ${pick[0] > 0 ? "later" : "earlier"}` : "at the same time"; say(out, `A place ${count(Math.abs(pick[1]))} km further ${pick[1] < 0 ? "south" : "north"}, ${when}: correlation `, [num(v, 2)], ". The same place south and north swapped: ", [num(k(pick[0], -pick[1]), 2)], ".");
  };
  const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  canvas.addEventListener("click", (e) => { const [x, y] = at(canvas, e), W = canvas.clientWidth; pick = [clamp(Math.round(2 * (((x - L) / (W - L - 6)) * 20 - 10)) / 2, -10, 10), clamp(Math.round((1500 - ((y - T) / (300 - T - B)) * 3000) / 10) * 10, -1500, 1500)]; draw(); });
  let width = 0; new ResizeObserver(() => { if (canvas.clientWidth !== width) { width = canvas.clientWidth; draw(); } }).observe(canvas); themed(draw); speed.input.oninput = () => { speed.put(); draw(); }; draw();
}

// ---- what we would have said on an evening of the hidden years
const WAYS = [["north", "The waves travel"], ["stand", "Everything stands still"], ["alone", "Each gauge on its own"]];
function ahead(box, alt) {
  let way = "north", told = true, which = 0; const n = DATA.ahead[0].came.length, m0 = DATA.ahead[0].past.length - 1, past = range(-m0, 0, 1), next = range(1, n, 1);
  const p = plot(make("div", box), alt, (W) => {
    const A = DATA.ahead[which], all = DATA.ahead.flatMap((a) => [...a.past, ...a.came]).filter((v) => v !== null), low = Math.min(-20, ...all) - 3, high = Math.max(20, ...all) + 3;
    const f = frame(W, 270, [-m0, n], [low, high], { yticks: [-20, 0, 20], xticks: [[-20, "−20"], [-10, "−10"], [0, "0"], [5, "5"], [10, "10"]], x: `days from ${date(A.date, 0)}`, y: "sea level at South Beach, cm" }), [m, e] = A[way], xs = next.map(f.X), Y = (v) => f.Y(clamp(v, low, high));
    return [270, f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="18" y2="236" stroke="var(--muted)"/>` + fill(area(xs, m.map((v, i) => Y(v - 2 * e[i])), m.map((v, i) => Y(v + 2 * e[i]))), "f1", 0.18) + curve(past.map(f.X), A.past, Y, "f4", 2) + line(path([f.X(0), ...xs], [Y(A.past[m0]), ...m.map(Y)]), "f1", 2.6) + (told ? next.map((t, i) => (A.came[i] === null ? "" : dot(f.X(t), Y(A.came[i]), "ink", 3.4))).join("") : "")];
  });
  const go = choose(box, WAYS, way, (k) => { way = k; draw(); }), g = spaced(box), days = ["Travel helps most", "A middling evening", "Travel hurts most"].map((w, i) => button(g, w, () => { which = i; draw(); }));
  const came = button(g, "What came", () => { told = !told; draw(); });
  key(box, [["f4", "readings until this evening"], ["f1", "forecast"], ["f1", "two error bars", "band"], ["ink", "what came", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { days.forEach((b, i) => b.setAttribute("aria-pressed", i === which)); came.setAttribute("aria-pressed", told); p.redraw(); if (!out) return; const A = DATA.ahead[which], [m, e] = A[way], miss = m.slice(0, 7).map((v, i) => v - A.came[i]); say(out, "Typical miss over the next week: ", [cm(Math.sqrt(miss.reduce((a, v) => a + v * v, 0) / 7))], ". Error bar three days ahead: ", [cm(e[2])], "."); }; go();
}
function lead(box, alt) {
  const R = DATA.rmse, rows = [["today", "muted", "today's value stays"], ["alone", "f3", "each gauge on its own"], ["stand", "f4", "everything stands still"], ["north", "f1", "the waves travel"]], days = range(1, 12, 1); let at0 = 3;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 250, [1, 12], [0, 9.5], { yticks: [0, 2, 4, 6, 8], xticks: [1, 3, 5, 7, 9, 11].map((t) => [t, t]), x: "days ahead", y: "error at the six northern gauges, cm" }); return [250, f.s + line(path([f.X(at0), f.X(at0)], [18, 216]), "muted", 1) + rows.map(([k, c]) => line(path(days.map(f.X), R[k].map(f.Y)), c, k === "north" ? 2.8 : 2) + dot(f.X(at0), f.Y(R[k][at0 - 1]), c, 4)).join("")]; });
  hover(p.svg, (x) => { const W = p.svg.clientWidth; at0 = clamp(Math.round(1 + ((x - 36) / (W - 42)) * 11), 1, 12); draw(); }, () => {}); key(box, rows.map(([, c, w]) => [c, w])); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { p.redraw(); say(out, `${at0} day${at0 > 1 ? "s" : ""} ahead: `, [cm(R.north[at0 - 1], 2)], " with travelling waves, ", [cm(R.stand[at0 - 1], 2)], " standing still, ", [cm(R.alone[at0 - 1], 2)], " each on its own, ", [cm(R.today[at0 - 1], 2)], " if today's value stays."); }; draw();
}

// ---- when did the gauge jump?
const best = (rows) => { let top = [0, 0]; rows.forEach((r, g) => r.forEach((v, t) => { if (v !== null && v > rows[top[0]][top[1]]) top = [g, t]; })); return top; };
const ticks = (low, high) => { const step = [2, 5, 10, 20, 50, 100].find((v) => high / v <= 5); return range(Math.ceil(low / step) * step, high, step); };
function jump(box, alt) {
  let k = "drift"; const J = DATA.jump, N = J.y.length, days = range(0, N - 1, 1), row = make("div", box), marks = [0, 90, 180, 270].map((t) => [t, date(J.first, t).slice(0, -5)]);
  make("b", row, "title", `What the gauge at ${J.gauge} says, with ${cm(J.size, 0)} added from ${date(J.first, J.day)}`);
  plot(row, alt, (W) => { const f = frame(W, 170, [0, N - 1], [-28, 38], { yticks: [-20, 0, 20], xticks: marks, x: " ", y: "cm" }); return [156, f.s + line(path([f.X(J.day), f.X(J.day)], [18, 136]), "muted", 1, 'stroke-dasharray="4 4"') + curve(days.map(f.X), J.y, (v) => f.Y(clamp(v, -28, 38)), "f4", 1.8)]; });
  make("b", row, "title", "What a jump on this day would gain, for each of the 12 gauges");
  const p = plot(row, alt, (W) => { const G = J.gain[k], high = Math.max(...G.flat()) * 1.08, low = Math.min(-3, -high / 12), f = frame(W, 220, [0, N - 1], [low, high], { yticks: ticks(0, high), xticks: marks, x: " ", y: "gain, nats" }), xs = days.map(f.X), draw = (g, c, w) => line(path(xs, G[g].map((v) => f.Y(clamp(v, low, high)))), c, w); return [206, f.s + range(0, 11, 1).filter((g) => g !== J.g).map((g) => draw(g, "muted", 1)).join("") + draw(J.g, "f1", 2.4)]; });
  const go = choose(box, [["drift", "With the other gauges"], ["alone", "Each gauge on its own"]], k, (w) => { k = w; p.redraw(); if (out) tell(); }); key(box, [["f1", J.gauge], ["muted", "the other gauges"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = () => { const [g, t] = best(J.gain[k]); say(out, "Best guess: ", [`${NAMES[g]}, ${date(J.first, t)}`], ", a jump of ", [cm(J.said[k][g][t])], `, worth ${num(J.gain[k][g][t], 0)} nats.`); }; go(); tell();
}
function real(box, alt) {
  let k = "north"; const R = DATA.real, N = R.gain.north[0].length, xs0 = range(0, N - 1, 1), marks = [2005, 2010, 2015, 2020].map((y) => [(Date.parse(`${y}-01-01`) - Date.parse(R.first)) / DAY / R.every, y]);
  let show = NAMES.indexOf(R.best.north[0].gauge);
  const p = plot(make("div", box), alt, (W) => { const G = R.gain[k], high = Math.max(...G.flat()) * 1.08, low = Math.min(-5, -high / 12), f = frame(W, 250, [0, N - 1], [low, high], { yticks: ticks(0, high), xticks: marks, x: " ", y: "gain of a jump, nats" }), xs = xs0.map(f.X), draw = (g, c, w) => line(path(xs, G[g].map((v) => f.Y(clamp(v, low, high)))), c, w); return [236, f.s + range(0, 11, 1).filter((g) => g !== show).map((g) => draw(g, "muted", 1)).join("") + draw(show, "f1", 2.2)]; });
  const go = choose(box, [["north", "Gauges that can't drift"], ["drift", "Gauges that may drift"]], k, (w) => { k = w; show = NAMES.indexOf(R.best[k][0].gauge); draw(); }), legend = make("div", box);
  const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); if (!out) return; legend.replaceChildren(); key(legend, [["f1", NAMES[show]], ["muted", "the other gauges"]]); const b = R.best[k][0]; say(out, "Best guess: ", [`${b.gauge}, ${date(b.date, 0)}`], ", ", [cm(b.cm)], `, worth ${num(b.gain, 0)} nats. The date is known to within `, [b.days === 1 ? "a day" : `${count(b.days)} days`], "."); }; go(); draw();
}
const FIGURES = { start, step, kernel, ahead, lead, jump, real };
