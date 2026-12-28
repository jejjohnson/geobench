// ---- fields in Kansas from space: every second pixel of the box, green for plants, grey for a cloud
const N = DATA.side, S = DATA.day.length, RAW = unpack(DATA.raw, Int8Array), FULL = unpack(DATA.full, Int8Array), AT = DATA.at, MEMORY = unpack(DATA.memory, Uint8Array), HARVEST = unpack(DATA.harvests, Uint8Array), NONE = -128, KM = DATA.km;
const date = (d) => new Date(Date.UTC(2023, 0, 1 + Math.round(d))).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" }), MONTHS = [[0, "Jan"], [90, "April"], [181, "July"], [273, "Oct"]];
const PLANTS = [[250, 244, 205], [184, 214, 120], [70, 150, 70], [8, 70, 40]], stops = (R) => (u) => { const x = clamp(u, 0, 1) * (R.length - 1), k = Math.min(R.length - 2, Math.floor(x)); return mix(R[k], R[k + 1], x - k); };
const plants = (v) => stops(PLANTS)((v - 0.1) / 0.8), slow = stops([[235, 104, 52], [250, 236, 200], [42, 120, 214]]), CLOUD = () => (dark() ? [70, 74, 80] : [214, 219, 224]), often = stops([[232, 236, 240], [250, 200, 120], [235, 104, 52], [110, 30, 60]]);
const memoryColour = (m) => slow(Math.log(m / 30) / Math.log(200 / 30));

// a square map that can be tapped; `colour(p)` gives [r, g, b] of pixel p, and `spot()` the pixel with the ring
function chart(parent, alt, colour, spot, tap) {
  const p = plot(parent, alt, (W) => { const w = Math.min(W, 380), z = w / N, q = spot(); return [w + 4, picture(0, 0, w, w, N, N, (i, j) => colour(j * N + i)) + `<circle cx="${(q % N + 0.5) * z}" cy="${(Math.floor(q / N) + 0.5) * z}" r="6" fill="none" stroke="var(--paper)" stroke-width="4"/><circle cx="${(q % N + 0.5) * z}" cy="${(Math.floor(q / N) + 0.5) * z}" r="6" fill="none" stroke="var(--ink)" stroke-width="1.8"/>`]; });
  p.svg.style.cursor = "crosshair"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), w = Math.min(p.svg.clientWidth, 380), i = Math.floor((x / w) * N), j = Math.floor((y / w) * N); if (i >= 0 && i < N && j >= 0 && j < N) tap(j * N + i); }); repaint(p); return p;
}
const seen = (p) => range(0, S - 1, 1).filter((s) => RAW[s * N * N + p] !== NONE).map((s) => [DATA.day[s], RAW[s * N * N + p] / 120]);
const year = (W, H = 250) => frame(W, H, [-4, 366], [-0.02, 1.05], { left: 28, digits: 1, yticks: [0, 0.5, 1], xticks: MONTHS, x: " ", y: "how green (index)" });

// ---- what the satellite sees (real)
function data(box, alt) {
  let p = DATA.pick[0], s = 30, out = null; const s0 = slider(make("div", box, "tools"), "Pass of", 0, S - 1, 1, s, (v) => date(DATA.day[v])), two = halves(box, ["One pass, 5 × 5 km", "All looks at the ringed pixel"]);
  const map = chart(two[0], alt, (q) => { const v = RAW[s * N * N + q]; return v === NONE ? CLOUD() : plants(v / 120); }, () => p, (q) => { p = q; draw(); });
  const curve = plot(two[1], alt, (W) => { const F = year(W), X = F.X(DATA.day[s]); return [250, F.s + `<line x1="${X}" x2="${X}" y1="${F.T}" y2="${250 - F.B}" stroke="var(--muted)" stroke-dasharray="2 3"/>` + seen(p).map(([d, v]) => dot(F.X(d), F.Y(v), d === DATA.day[s] ? "f1" : "ink", d === DATA.day[s] ? 4.5 : 3)).join("")]; });
  legend(box, "bare ground", "dense plants", (u) => plants(0.1 + 0.8 * u)); out = quiet(box);
  function draw() { map.redraw(); curve.redraw(); let c = 0; for (let q = 0; q < N * N; q++) c += RAW[s * N * N + q] === NONE; say(out, "Under clouds in this pass: ", [`${num((100 * c) / (N * N), 0)} %`], " of the pixels. The ringed one has ", [`${seen(p).length} looks`], ` in ${S} passes. Tap another one.`); }
  s0.input.oninput = () => { s = s0.value; s0.put(); draw(); }; draw();
}

// ---- a rectangle for pixels with different clouds (real)
function pack(box, alt) {
  let way = "calendar", out = null; const rows = DATA.rows, most = Math.max(...rows.map((p) => seen(p).length));
  const p = plot(make("div", box), alt, (W) => { const z = Math.min(12, (W - 4) / S), h = 13; let s = ""; rows.forEach((q, r) => { let k = 0; for (let t = 0; t < S; t++) { const v = RAW[t * N * N + q], there = v !== NONE; if (way === "calendar") s += `<rect x="${t * z}" y="${r * h}" width="${z - 1}" height="${h - 2}" ${there ? `fill="${css(plants(v / 120))}" stroke="var(--muted)" stroke-width="0.4"` : 'fill="none" stroke="var(--rule)"'}/>`; else if (there) s += `<rect x="${k++ * z}" y="${r * h}" width="${z - 1}" height="${h - 2}" fill="${css(plants(v / 120))}" stroke="var(--muted)" stroke-width="0.4"/>`; } if (way === "front") for (; k < most; k++) s += `<rect x="${k * z}" y="${r * h}" width="${z - 1}" height="${h - 2}" fill="none" stroke="var(--rule)"/>`; }); return [rows.length * h + 4, s]; });
  repaint(p); const go = choose(box, [["calendar", "A column for each pass"], ["front", "Looks to the front"]], way, (v) => { way = v; p.redraw(); if (!out) return; const w = way === "calendar" ? S : most; say(out, "Each matrix is ", [`${w} × ${w}`], `, and its factor takes ${count(w ** 3 / 3)} steps.`, way === "calendar" ? "" : ` That's ${num((S / most) ** 3, 1)} times less, and the results are the same.`); }); out = quiet(box); go();
}

// ---- one pixel and its two settings (live)
function settings(box, alt) {
  let p = DATA.pick[1], out = null; const { level: LEVEL, spread: SPREAD, noise: NOISE } = DATA.model, two = halves(box, ["The memory that each pixel chose, from its own looks", "The ringed pixel"]), ts = range(0, 364, 2);
  const k = (d, size, memory) => SPREAD ** 2 + size ** 2 * Math.exp(-Math.abs(d) / memory);
  const lower = (L, b) => { const x = b.slice(); for (let i = 0; i < x.length; i++) { for (let j = 0; j < i; j++) x[i] -= L[i][j] * x[j]; x[i] /= L[i][i]; } return x; };
  const factor = (y, size, memory) => { const L = cholesky(y.map(([a], i) => y.map(([b], j) => k(a - b, size, memory) + (i === j ? NOISE ** 2 : 0)))), w = lower(L, y.map(([, v]) => v - LEVEL)); return { L, w, score: -0.5 * w.reduce((s, v) => s + v * v, 0) - L.reduce((s, r, i) => s + Math.log(r[i]), 0) - 0.5 * y.length * Math.log(2 * Math.PI) }; };
  const map = chart(two[0], alt, (q) => memoryColour(MEMORY[q] * 2), () => p, (q) => { p = q; map.redraw(); own(); });
  const curve = plot(two[1], alt, (W) => { const F = year(W), y = seen(p), a = size.value, m = 10 ** memory.value, f = factor(y, a, m), mean = [], sd = []; for (const t of ts) { const h = lower(f.L, y.map(([d]) => k(t - d, a, m))); mean.push(LEVEL + h.reduce((s, v, i) => s + v * f.w[i], 0)); sd.push(Math.sqrt(Math.max(0, SPREAD ** 2 + a * a - h.reduce((s, v) => s + v * v, 0)))); } if (out) say(out, "Evidence of this pixel: ", [`${num(f.score, 1)} nats`], `. With the settings that all pixels share it is ${num(factor(y, DATA.shared[0], DATA.shared[1]).score, 1)}.`); const cut = (v) => F.Y(clamp(v, -0.02, 1.05)); return [250, F.s + fill(area(ts.map(F.X), mean.map((v, i) => cut(v - 2 * sd[i])), mean.map((v, i) => cut(v + 2 * sd[i]))), "f4", 0.25) + line(path(ts.map(F.X), mean.map(cut)), "f4") + y.map(([d, v]) => dot(F.X(d), F.Y(v), "ink", 2.8)).join("")]; });
  const tools = make("div", two[1], "tools"), size = slider(tools, "Size", 0.04, 0.6, 0.01, DATA.shared[0], (v) => num(v, 2)), memory = slider(tools, "Memory", 0.7, 3, 0.02, 2, (v) => `${num(10 ** v, 0)} days`);
  const go = () => { size.put(); memory.put(); curve.redraw(); }, set = (a, m) => { size.value = a; memory.value = Math.log10(m); go(); };
  function own() { const y = seen(p); let best = [-1e9]; for (const a of range(0.04, 0.6, 0.04)) for (const m of range(0.7, 3, 0.1)) { const v = factor(y, a, 10 ** m).score; if (v > best[0]) best = [v, a, 10 ** m]; } set(best[1], best[2]); }
  const g = spaced(two[1]); button(g, "Its own best", own); button(g, "Shared by all", () => set(...DATA.shared)); legend(two[0], "30 days", "200 days", (u) => slow(u));
  size.input.oninput = memory.input.oninput = go; out = quiet(two[1]); own();
}

// ---- the year without clouds, and the harvests (computed)
function filled(box, alt) {
  let p = DATA.pick[0], out = null; const t = slider(make("div", box, "tools"), "Day", 0, AT.length - 1, 1, 14, (v) => date(AT[v])), two = halves(box, ["The fields on this day, without clouds", "How often each pixel was harvested"]), tap = (q) => { p = q; draw(); };
  const a = chart(two[0], alt, (q) => plants(FULL[t.value * N * N + q] / 120), () => p, tap), b = chart(two[1], alt, (q) => often(HARVEST[q] / 4), () => p, tap);
  legend(two[0], "bare ground", "dense plants", (u) => plants(0.1 + 0.8 * u)); legend(two[1], "never", "4 times or more", often); out = quiet(box);
  let timer = null; const run = button(spaced(box), "Play the year", () => { if (timer) return stop(); run.textContent = "Stop"; timer = setInterval(() => { t.value = (t.value + 1) % AT.length; draw(); }, 220); }), stop = () => { clearInterval(timer); timer = null; run.textContent = "Play the year"; };
  function draw() { t.put(); a.redraw(); b.redraw(); say(out, "The ringed pixel: ", [`${HARVEST[p]} ${HARVEST[p] === 1 ? "harvest" : "harvests"}`], `, with a memory of ${MEMORY[p] * 2} days.`); }
  t.input.oninput = () => { stop(); draw(); }; draw();
}

// ---- four ways to write the same loop (measured)
function speed(box, alt) {
  const R = [["loop", "A loop in Python", "f1"], ["compiled", "A loop around a compiled function", "f2"], ["batch", "One compiled batch", "f4"], ["patterns", "One factor for each pattern of clouds", "f3"]], p = plot(make("div", box), alt, (W) => { const X = (v) => 4 + (Math.log10(v / 0.05) / Math.log10(200 / 0.05)) * (W - 70); let s = ""; R.forEach(([k, w, c], i) => { const v = DATA.seconds[k], y = 20 + i * 46; s += text(4, y, w, "start") + `<rect x="4" y="${y + 6}" width="${X(v) - 4}" height="16" rx="2" fill="var(--${c})"/>` + text(X(v) + 6, y + 19, `${v < 1 ? num(v, 2) : v < 20 ? num(v, 1) : num(v, 0)} s`, "start", "ink"); }); return [20 + R.length * 46 - 12, s]; });
  const out = quiet(box); say(out, "The axis is logarithmic. From the first to the last way it is ", [`${count(DATA.seconds.loop / DATA.seconds.patterns)} times`], " faster, and the results are the same."); return p;
}

const FIGURES = { data, pack, settings, filled, speed };
