const cm = (v, d = 1) => `${num(v, d)} cm`, clock = (h) => { const m = Math.round(h * 60); return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`; };
const random = (seed) => { let a = seed; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); };
const band = (f, a, b, words, H) => `<rect x="${f.X(a)}" y="18" width="${f.X(b) - f.X(a)}" height="${H - 52}" fill="var(--muted)" opacity="0.13"/>` + (words ? text((f.X(a) + f.X(b)) / 2, 30, words) : "");
const every = (a, b, step, show = clock) => range(a, b, step).map((h) => [h, show(h)]);

// ---- what we have (real readings)
function data(box, alt) {
  const ALL = unpack(DATA.all, Int16Array), DAY = unpack(DATA.day, Int16Array), VIEWS = { all: [0, 456], shake: [5.5, 8], wave: [14, 18] }; let view = "all";
  const p = plot(make("div", box), alt, (W) => {
    const H = 270, [a, b] = VIEWS[view]; let ts, ys;
    if (view === "all") { ts = range(0, ALL.length - 1, 1).map((i) => i / 4); ys = [...ALL].map((v) => v / 10); }
    else { const i = Math.round((a - 5) * 240), n = Math.round((b - a) * 240); ts = range(0, n - 1, 1).map((k) => a + k / 240); ys = [...DAY.slice(i, i + n)].map((v) => v / 10); }
    const lo = Math.min(...ys.filter((v) => v > -3000)), hi = Math.max(...ys), pad = (hi - lo) * 0.08, step = [5, 10, 20, 50].find((s) => (hi - lo) / s < 6) || 50;
    const f = frame(W, H, [a, b], [lo - pad, hi + pad], { yticks: range(-200, 200, step), xticks: view === "all" ? (W < 520 ? [1, 7, 13, 18] : [1, 4, 7, 10, 13, 16, 19]).map((d) => [(d - 1) * 24 + 12, `${d} Mar`]) : every(Math.ceil(a), b - 0.1, 1), x: view === "all" ? "2011" : "11 March 2011, UTC", y: "height of the sea, cm from the mean" });
    let s = f.s, d = "", pen = false; ts.forEach((t, i) => { if (ys[i] < -3000) { pen = false; return; } d += (pen ? "L" : "M") + f.X(t).toFixed(1) + "," + f.Y(ys[i]).toFixed(1); pen = true; });
    if (view === "all") s = band(f, 240, 264, "", H) + s + text(f.X(252), 30, "11 March", "middle", "ink");
    return [H, s + line(d, "f1", view === "all" ? 1.3 : 1.7)];
  });
  const WORDS = { all: ["The tide has a range of ", ["1.8 m"], " here. Can you see the tsunami?"], shake: ["The ground shakes the recorder, up to ", ["5.6 cm"], " to each side. This is the earthquake, and not the wave."], wave: ["The crest passes at ", ["15:07"], ", about ", ["18 cm"], " above the tide."] };
  const go = choose(box, [["all", "All 19 days"], ["shake", "06:00, the shaking"], ["wave", "15:00, the wave"]], "all", (k) => { view = k; p.redraw(); say(out, ...WORDS[k]); });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- a tide is a few hands that turn (exact)
const HANDS = [[12.42, 45, 0.4, "f4", "12.4 h"], [23.93, 28, 1.9, "f1", "23.9 h"], [12, 14, 2.6, "f2", "12 h"]];
function hands(box, alt) {
  const tools = make("div", box, "tools"), now = slider(tools, "Hours", 0, 72, 0.25, 9, (v) => num(v, 1)); let timer = 0, n = 2;
  button(tools, "Play", () => { clearInterval(timer); if (still()) { now.value = 72; return draw(); } now.value = 0; timer = setInterval(() => { now.value = now.value + 0.5; draw(); if (now.value >= 72) clearInterval(timer); }, 50); });
  const sum = (t) => HANDS.slice(0, n).reduce((s, [T, a, q]) => s + a * Math.cos((2 * Math.PI * t) / T + q), 0);
  const p = plot(make("div", box), alt, (W) => {
    const R = Math.min(94, W * 0.23), H = 52 + 2 * R, cx = R + 4, f = frame(W, H, [0, 72], [-90, 90], { left: 2 * R + 48, yticks: [-50, 0, 50], xticks: every(0, 72, W < 520 ? 24 : 12, (h) => num(h, 0)), x: "hours", y: " " }), Y = f.Y, u = (Y(0) - Y(1)), t = now.value;
    let s = f.s + text(0, 11, "the hands", "start") + text(f.L, 11, "their height: the tide, cm", "start"), x = cx, y = Y(0);
    const g = Math.min(u, R / 90);
    for (const [T, a, q, c] of HANDS.slice(0, n)) { const w = (2 * Math.PI * t) / T + q, x2 = x + a * g * Math.sin(w), y2 = y - a * u * Math.cos(w); s += `<ellipse cx="${x}" cy="${y}" rx="${a * g}" ry="${a * u}" fill="none" stroke="var(--rule)"/><line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="var(--${c})" stroke-width="3.5" stroke-linecap="round"/>`; x = x2; y = y2; }
    const ts = range(0, 72, 0.25); s += line(path(ts.map(f.X), ts.map((v) => Y(sum(v)))), "muted", 1.2, 'stroke-dasharray="3 4"'); const done = ts.filter((v) => v <= t + 1e-9);
    if (done.length > 1) s += line(path(done.map(f.X), done.map((v) => Y(sum(v)))), "ink", 2.2);
    return [H, s + `<line x1="${x}" x2="${f.X(t)}" y1="${y}" y2="${y}" stroke="var(--muted)" stroke-dasharray="2 4"/>` + dot(x, y, "ink", 4) + dot(f.X(t), Y(sum(t)), "ink", 4)];
  });
  const go = choose(box, [[1, "One hand"], [2, "Two"], [3, "Three"]], 2, (k) => { n = k; if (out) draw(); }); key(box, HANDS.map(([, , , c, w]) => [c, `once in ${w}`]));
  const out = make("div", box, "say"); function draw() { p.redraw(); say(out, "Height now: ", [cm(sum(now.value), 0)], ". To know the rest of the curve, you only need to know where the ", [n === 1 ? "hand is" : "hands are"], " now."); }
  now.input.oninput = () => { clearInterval(timer); now.put(); draw(); }; go();
}

// ---- one correction (exact)
function correct(box, alt) {
  const tools = make("div", box, "tools"), sure = slider(tools, "Error bar of the forecast", 0.02, 1, 0.02, 0.4, (v) => cm(v, 2)), noise = slider(tools, "Noise of the reading", 0.02, 1, 0.02, 0.2, (v) => cm(v, 2)), miss = slider(tools, "The reading is higher by", -2, 2, 0.1, 1.2, (v) => cm(v, 1));
  const p = plot(make("div", box), alt, (W) => {
    const H = 210, f = frame(W, H, [-2.5, 2.5], [0, 1.08], { left: 6, yticks: [], xticks: [-2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]), x: "height, cm from the forecast", y: " " }), g = sure.value ** 2 / (sure.value ** 2 + noise.value ** 2), xs = range(-2.5, 2.5, 0.01);
    const bell = (m, s, c, o) => { const ys = xs.map((v) => f.Y(Math.exp(-0.5 * ((v - m) / s) ** 2))); return fill(area(xs.map(f.X), xs.map(() => f.Y(0)), ys), c, o) + line(path(xs.map(f.X), ys), c, 2.2); };
    return [H, f.s + bell(0, sure.value, "f1", 0.12) + bell(miss.value, noise.value, "f4", 0.12) + bell(g * miss.value, Math.sqrt(1 - g) * sure.value, "f3", 0.3)];
  });
  key(box, [["f1", "the forecast"], ["f4", "the reading"], ["f3", "the new note"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const g = sure.value ** 2 / (sure.value ** 2 + noise.value ** 2); say(out, "We go ", [`${num(100 * g, 0)} %`], " of the way to the reading, and the error bar shrinks from ", [cm(sure.value, 2)], " to ", [cm(Math.sqrt(1 - g) * sure.value, 2)], "."); };
  for (const q of [sure, noise, miss]) q.input.oninput = () => { q.put(); draw(); }; draw();
}

// ---- a Matérn-3/2 as (height, speed): the filter and the way back, two numbers (exact)
function matern(size, memory, dt) {
  const l = Math.sqrt(3) / memory, e = Math.exp(-l * dt), A = [e * (1 + l * dt), e * dt, -e * l * l * dt, e * (1 - l * dt)], P = [size * size, 0, l * l * size * size];
  const push = (m, S) => { const [a, b, c, d] = A, q = move(A, S), r = move(A, P); return [[a * m[0] + b * m[1], c * m[0] + d * m[1]], [q[0] + P[0] - r[0], q[1] + P[1] - r[1], q[2] + P[2] - r[2]]]; };
  return { A, P, push };
}
const move = ([a, b, c, d], [p, q, r]) => [a * a * p + 2 * a * b * q + b * b * r, a * c * p + (a * d + b * c) * q + b * d * r, c * c * p + 2 * c * d * q + d * d * r];   // A S Aᵀ of a symmetric S = [[p, q], [q, r]]
function filter(k, ys, noise, use) {
  let m = [0, 0], S = k.P; const out = [];
  ys.forEach((y, t) => { const [mp, Sp] = t ? k.push(m, S) : [m, S], v = Sp[0] + noise * noise; let e = 0; m = mp; S = Sp; if (use(t)) { const g = [Sp[0] / v, Sp[1] / v], r = y - mp[0]; e = r / Math.sqrt(v); m = [mp[0] + g[0] * r, mp[1] + g[1] * r]; S = [Sp[0] - g[0] * Sp[0], Sp[1] - g[0] * Sp[1], Sp[2] - g[1] * Sp[1]]; } out.push({ mp, Sp, m, S, e }); });
  return out;
}
function back(k, out) {
  const n = out.length, ms = Array(n), Ss = Array(n); ms[n - 1] = out[n - 1].m; Ss[n - 1] = out[n - 1].S; const [a, b, c, d] = k.A;
  for (let t = n - 2; t >= 0; t--) { const { m, S } = out[t], { mp, Sp } = out[t + 1], det = Sp[0] * Sp[2] - Sp[1] ** 2, C = [S[0] * a + S[1] * b, S[0] * c + S[1] * d, S[1] * a + S[2] * b, S[1] * c + S[2] * d], J = [(C[0] * Sp[2] - C[1] * Sp[1]) / det, (C[1] * Sp[0] - C[0] * Sp[1]) / det, (C[2] * Sp[2] - C[3] * Sp[1]) / det, (C[3] * Sp[0] - C[2] * Sp[1]) / det], r = [ms[t + 1][0] - mp[0], ms[t + 1][1] - mp[1]], D = move(J, Ss[t + 1].map((v, i) => v - Sp[i])); ms[t] = [m[0] + J[0] * r[0] + J[1] * r[1], m[1] + J[2] * r[0] + J[3] * r[1]]; Ss[t] = S.map((v, i) => v + D[i]); }
  return { ms, Ss };
}
const sd = (S) => Math.sqrt(Math.max(0, S[0]));
// a draw: the same recursion with invented kicks
function drawn(k, n, z) { let x = [Math.sqrt(k.P[0]) * z(), Math.sqrt(k.P[2]) * z()]; const Q = k.push([0, 0], [0, 0, 0])[1], a = Math.sqrt(Q[0]), b = Q[1] / a, c = Math.sqrt(Math.max(0, Q[2] - b * b)), out = []; for (let t = 0; t < n; t++) { const u = z(), v = z(); if (t) x = [k.A[0] * x[0] + k.A[1] * x[1] + a * u, k.A[2] * x[0] + k.A[3] * x[1] + b * u + c * v]; out.push(x[0]); } return out; }

// ---- step by step, a small sea with two numbers (exact, made-up readings)
function stream(box, alt) {
  const N = 72, k = matern(3, 3, 1 / 6), z = random(11), sea = drawn(k, N + 18, z), ys = sea.map((v) => v + 0.4 * z()); let cut = false, timer = 0;
  const tools = make("div", box, "tools"), now = slider(tools, "Readings so far", 1, N, 1, 30, (v) => `${v}`); button(tools, "Play", () => { clearInterval(timer); if (still()) { now.value = N; return draw(); } now.value = 1; timer = setInterval(() => { now.value = now.value + 1; draw(); if (now.value >= N) clearInterval(timer); }, 140); });
  const use = (t) => !(cut && t >= 32 && t < 47), p = plot(make("div", box), alt, (W) => {
    const n = now.value, r = filter(k, ys.slice(0, n), 0.4, use), f = frame(W, 260, [0, 15], [-9, 9], { yticks: [-5, 0, 5], xticks: every(0, 15, 3, (h) => num(h, 0)), x: "hours", y: "height, cm" }), X = (t) => f.X(t / 6), xs = range(0, n - 1, 1).map(X), Y = (v) => f.Y(clamp(v, -9, 9)); let s = (cut ? band(f, 32 / 6, 47 / 6, "no readings", 260) : "") + f.s;
    let { m, S } = r[n - 1]; const T = [n - 1], M = [m[0]], E = [sd(S)]; for (let j = 1; j <= 18; j++) { [m, S] = k.push(m, S); T.push(n - 1 + j); M.push(m[0]); E.push(sd(S)); }
    s += fill(area(T.map(X), M.map((v, i) => Y(v - 2 * E[i])), M.map((v, i) => Y(v + 2 * E[i]))), "f1", 0.16) + line(path(T.map(X), M.map(Y)), "f1", 2, 'stroke-dasharray="6 4"');
    if (n > 1) s += fill(area(xs, r.map((q) => Y(q.m[0] - 2 * sd(q.S))), r.map((q) => Y(q.m[0] + 2 * sd(q.S)))), "f3", 0.3) + line(path(xs, r.map((q) => Y(q.m[0]))), "f3", 2.2);
    for (let t = 0; t < n; t++) if (use(t)) s += dot(X(t), Y(ys[t]), "f4", t === n - 1 ? 5 : 2.8); return [260, s];
  });
  key(box, [["f4", "readings", "dot"], ["f3", "the note after each reading"], ["f1", "what the last note says about the next 3 hours"]]);
  const g = spaced(box), b = button(g, "Lose 15 readings", () => { cut = !cut; b.setAttribute("aria-pressed", cut); draw(); }); b.setAttribute("aria-pressed", false); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const n = now.value, r = filter(k, ys.slice(0, n), 0.4, use)[n - 1]; say(out, "The note after reading ", [`${n}`], ": height ", [`${num(r.m[0], 1)} ± ${num(sd(r.S), 1)} cm`], ", speed ", [`${num(r.m[1], 1)} ± ${num(Math.sqrt(r.S[2]), 1)} cm per hour`], ". Everything orange follows from this."); };
  now.input.oninput = () => { clearInterval(timer); now.put(); draw(); }; draw();
}

// ---- how sure it gets (exact, with the fitted settings; no reading is needed for this)
function settle(box, alt) {
  const { k: K, sd: E } = DATA.settle, NAMES = [["10 minutes ahead", "f3"], ["1 hour ahead", "f4"], ["6 hours ahead", "f1"]], when = (k) => (k < 240 ? `${num(k / 4, 0)} minutes` : k < 5760 ? `${num(k / 240, 0)} hours` : `${num(k / 5760, 0)} days`); let i = 60;
  const x = (k) => Math.log10(k), p = plot(make("div", box), alt, (W) => { const f = frame(W, 250, [0, x(172800)], [-1.4, 2.3], { left: 44, yticks: [], xticks: [[x(4), "1 min"], [x(240), "1 hour"], [x(5760), "1 day"], [x(57600), W < 520 ? "10 d" : "10 days"]], x: "time since we switched it on", y: "error bar of the forecast, cm" }); let s = f.s; for (const v of [0.1, 1, 10, 100]) s += `<line x1="44" x2="${W - 6}" y1="${f.Y(x(v))}" y2="${f.Y(x(v))}" stroke="var(--rule)"/>` + text(38, f.Y(x(v)) + 4, v < 1 ? "0.1" : num(v, 0), "end"); NAMES.forEach(([, c], j) => { s += line(path(K.map((k) => f.X(x(k))), E.map((e) => f.Y(x(e[j])))), c, 2.4) + dot(f.X(x(K[i])), f.Y(x(E[i][j])), c, 4.5); }); return [250, s + `<line x1="${f.X(x(K[i]))}" x2="${f.X(x(K[i]))}" y1="18" y2="216" stroke="var(--muted)" stroke-dasharray="3 4"/>`]; });
  key(box, NAMES.map(([w, c]) => [c, w])); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, "After ", [when(K[i])], ": ", ...NAMES.flatMap(([w], j) => [[cm(E[i][j], E[i][j] < 1 ? 2 : 1)], ` ${w}${j < 2 ? ", " : "."}`])); };
  const pick = (px) => { const W = p.svg.clientWidth, v = ((px - 44) / (W - 50)) * x(172800); let b = 0; K.forEach((k, j) => { if (Math.abs(x(k) - v) < Math.abs(x(K[b]) - v)) b = j; }); i = b; draw(); }; hover(p.svg, pick, () => {}); draw();
}

// ---- the surprises of 11 March (real)
const HOURS = { shake: [5.5, 8], wave: [14.5, 16] };
function surprise(box, alt) {
  const E = {}; for (const k of ["shake", "wave"]) { const q = DATA.surprise[k]; E[k] = { e: unpack(q.e, Int16Array), large: unpack(q.large, Int16Array), sided: unpack(q.sided, Int16Array) }; }
  const M = { shake: 170, wave: 90 }; let view = "shake"; const h = (t) => HOURS[view][0] + t / 240, xt = () => every(...HOURS[view], 0.5), rings = (q, t) => q.large[t] > 500 && q.sided[t] > 700;
  const row = make("div", box), a = plot(row, alt, (W) => { const q = E[view], m = M[view], f = frame(W, 150, HOURS[view], [-m, m], { yticks: view === "shake" ? [-100, 0, 100] : [-50, 0, 50], xticks: xt(), x: " ", y: "surprise of each reading, in error bars" }); return [150, f.s + `<path d="${[...q.e].map((v, t) => `M${f.X(h(t)).toFixed(1)},${f.Y(0).toFixed(1)}V${f.Y(v / 100).toFixed(1)}`).join("")}" stroke="var(--f4)" stroke-width="1.2"/>`]; });
  const b = plot(row, "How one-sided the last five minutes of surprises were, from 0 to 1", (W) => { const q = E[view], T = range(0, q.e.length - 1, 1), f = frame(W, 160, HOURS[view], [0, 1.05], { yticks: [0, 0.5, 1], digits: 1, xticks: xt(), x: "11 March, UTC", y: "how one-sided the last 5 minutes were" }), at = (t) => f.Y(q.sided[t] / 1000); return [160, f.s + `<line x1="${f.L}" x2="${W - 6}" y1="${f.Y(0.7)}" y2="${f.Y(0.7)}" stroke="var(--f1)" stroke-width="1.6" stroke-dasharray="6 4"/>` + line(path(T.map((t) => f.X(h(t))), T.map(at)), "muted", 1.4) + T.filter((t) => q.large[t] > 500).map((t) => dot(f.X(h(t)), at(t), rings(q, t) ? "f1" : "f4", 3)).join("")]; });
  key(box, [["muted", "how one-sided"], ["f4", "also larger than 5 error bars", "dot"], ["f1", "both: the alarm rings", "dot"]]);
  const SAY = { shake: ["Surprises of more than ", ["150 error bars"], ", but up and down in turn. Where they are large they are never one-sided, so the alarm stays silent."], wave: ["The surprises are all on one side. The alarm rings at ", ["14:57:30"], ", when the wave is 1.5 cm high, and the crest comes 10 minutes later."] };
  const go = choose(box, [["shake", "The shaking"], ["wave", "The wave"]], "shake", (k) => { view = k; a.redraw(); b.redraw(); if (out) say(out, ...SAY[k]); }); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- the wave of 11 March, four ways (real)
function under(box, alt) {
  const U = DATA.under, NOAA = unpack(U.noaa, Int16Array), WAY = {}; for (const k of ["listen", "stop", "own", "back"]) WAY[k] = { left: unpack(U[k].left, Int16Array), sd: unpack(U[k].sd, Int16Array) }; let how = "own"; const n = NOAA.length, h = (t) => U.start + t / 60;
  const p = plot(make("div", box), alt, (W) => { const q = WAY[how], f = frame(W, 280, [h(0), h(n - 1)], [-17, 21], { yticks: [-10, 0, 10, 20], xticks: every(16, 26, 2, (v) => clock(v % 24)), x: "11 and 12 March, UTC", y: "reading minus tide, cm" }), T = range(0, n - 1, 1), xs = T.map((t) => f.X(h(t))), Y = (v) => f.Y(clamp(v / 100, -17, 21)); return [280, f.s + fill(area(xs, T.map((t) => Y(-2 * q.sd[t])), T.map((t) => Y(2 * q.sd[t]))), "f3", 0.28) + line(path(xs, T.map((t) => Y(NOAA[t]))), "muted", 3.4, 'opacity="0.55"') + line(path(xs, T.map((t) => Y(q.left[t]))), "f4", 1.5)]; });
  key(box, [["f4", "the wave that is left"], ["muted", "NOAA's version, made afterwards"], ["f3", "two error bars of the tide", "band"]]);
  const SAY = { listen: "The filter believes every reading, so most of the wave ends up in the tide. ", stop: "Good for the crest. But nobody corrects the tide any more, and its error bar grows for hours. ", own: "The tide and the wave both have a place in the note, and the filter can go on. ", back: "The same note, after the way back. This is the version for the report. " };
  const go = choose(box, [["listen", "Keep listening"], ["stop", "Stop listening"], ["own", "Give the wave its own part"], ["back", "Look back later"]], "own", (k) => { how = k; p.redraw(); if (out) say(out, SAY[k], "First crest: ", [cm(U.crest[k])], ` (NOAA ${cm(U.crest.noaa)}). Typical distance from NOAA's version, 9 to 12 hours later: `, [cm(U.late[k])], "."); }); const out = make("div", box, "say"); out.style.minHeight = "4.2em"; go();
}

// ---- what the alarm was (real)
const WHAT = [["muted", "nothing"], ["f2", "bad reading"], ["f1", "jump of the sensor"], ["f3", "wave"]];
function named(box, alt) {
  const N = {}; for (const [k, q] of Object.entries(DATA.named)) N[k] = { height: [...unpack(q.height, Int16Array)].map((v) => v / 100), chance: q.chance.map((c) => [...unpack(c, Int16Array)].map((v) => v / 1000)) };
  let which = "wave", i = 48; const T = range(0, 159, 1).map((k) => (k - 39) / 4), ticks = [-10, 0, 10, 20, 30].map((v) => [v, num(v, 0)]), rule = (f, x, top, bottom, c) => `<line x1="${f.X(x)}" x2="${f.X(x)}" y1="${top}" y2="${bottom}" stroke="var(--${c})" stroke-width="1.6" stroke-dasharray="6 4"/>`;
  const row = make("div", box), a = plot(row, alt, (W) => { const v = N[which].height, lo = Math.min(0, ...v), hi = Math.max(0, ...v), pad = (hi - lo) * 0.1, step = [0.2, 0.5, 1, 5, 10].find((s) => (hi - lo) / s < 5) || 20, f = frame(W, 180, [-10, 30], [lo - pad, hi + pad], { yticks: range(Math.ceil((lo - pad) / step) * step, hi + pad, step), digits: step < 1 ? 1 : 0, xticks: ticks, x: " ", y: "reading minus the forecast of the tide, cm" }); return [180, f.s + rule(f, 0, 18, 146, "muted") + line(path(T.map(f.X), v.map(f.Y)), "f4", 1.6) + dot(f.X(T[i]), f.Y(v[i]), "ink", 4.5)]; });
  const b = plot(row, "The chance of each explanation after every reading", (W) => { const f = frame(W, 180, [-10, 30], [-0.03, 1.05], { yticks: [0, 0.5, 1], digits: 1, xticks: ticks, x: "minutes from the alarm", y: "chance of each explanation, with the readings so far" }); return [180, f.s + rule(f, 0, 18, 146, "muted") + N[which].chance.map((c, j) => line(path(T.map(f.X), c.map(f.Y)), WHAT[j][0], 2.2)).join("") + N[which].chance.map((c, j) => dot(f.X(T[i]), f.Y(c[i]), WHAT[j][0], 4)).join("")]; });
  key(box, WHAT); const SAY = { wave: "The wave of 11 March at 46411. ", jump: "Recorder 21415 on 6 March: the reading jumps and stays there. ", small: "The wave of 9 March at 21414, about 5 mm high. The bank gets it wrong. " };
  const draw = () => { a.redraw(); b.redraw(); const c = N[which].chance.map((q) => q[i]), t = T[i], when = t === 0 ? "At the alarm" : `${num(Math.abs(t), Number.isInteger(t) ? 0 : 2)} minutes ${t < 0 ? "before" : "after"} the alarm`; say(out, SAY[which], `${when}: `, ...WHAT.flatMap(([, w], j) => [`${w} `, [`${num(100 * c[j], 0)} %`], j < 3 ? ", " : "."])); };
  const go = choose(box, [["wave", "A large wave"], ["jump", "A sensor that jumps"], ["small", "A tiny wave"]], "wave", (k) => { which = k; if (out) draw(); }), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  for (const p of [a, b]) hover(p.svg, (px) => { const W = p.svg.clientWidth, f = frame(W, 180, [-10, 30], [0, 1], { yticks: [0], xticks: [], x: " ", y: " " }), x0 = f.X(-10), x1 = f.X(30); i = clamp(Math.round(((px - x0) / (x1 - x0)) * 160 - 1), 0, 159); draw(); }, () => {}); go();
}

// ---- 19 recorders and two earthquakes (real)
function stations(box, alt) {
  const S = DATA.stations, LONG = { "11 March": [-30, 60], "9 March": [-30, 40] }; let day = "11 March", pick = "46411", at = [];
  const go0 = (k) => { day = k; if (!S[day][pick]) pick = "21414"; if (out) draw(); }, go = choose(box, [["11 March", "11 March, magnitude 9.1"], ["9 March", "9 March, magnitude 7.3"]], day, go0);
  const row = make("div", box), a = plot(row, alt, (W) => { const f = frame(W, 250, [2000, 17000], [0, 21], { yticks: [0, 5, 10, 15, 20], xticks: (W < 520 ? [4000, 8000, 12000, 16000] : range(4000, 16000, 2000)).map((v) => [v, count(v)]), x: "distance from the earthquake, km", y: "hours until the alarm" }); at = Object.entries(S[day]).map(([s, q]) => [s, f.X(q.km), f.Y(q.hours)]);
    const V = 0.215 * 3600; return [250, f.s + line(`M${f.X(2000)},${f.Y(2000 / V)}L${f.X(16200)},${f.Y(16200 / V)}`, "muted", 1.4, 'stroke-dasharray="5 4"') + text(f.X(14300), f.Y(20.2), "215 m/s", "end") + (day === "9 March" ? Object.values(S["11 March"]).map((q) => `<circle cx="${f.X(q.km)}" cy="${f.Y(q.hours)}" r="4" fill="none" stroke="var(--muted)"/>`).join("") : "") + at.map(([s, x, y]) => dot(x, y, s === pick ? "f1" : "f4", s === pick ? 7 : 5)).join("")]; });
  const b = plot(row, "The height of the sea without the tide around the alarm at the recorder that was picked", (W) => { const [lo, hi] = LONG[day], v = [...unpack(S[day][pick].trace, Int16Array)].map((x) => x / 100), T = v.map((_, i) => (i - 180) / 4), w = T.map((t, i) => i).filter((i) => T[i] >= lo && T[i] <= hi), m = Math.max(...w.map((i) => Math.abs(v[i]))) * 1.1, step = [0.5, 2, 5, 10, 20].find((s) => m / s < 3) || 20, f = frame(W, 190, [lo, hi], [-m, m], { yticks: range(-3 * step, 3 * step, step), digits: step < 1 ? 1 : 0, xticks: range(lo, hi, W < 520 ? 30 : 10).map((t) => [t, num(t, 0)]), x: `minutes from the alarm at ${pick}`, y: "height without the tide, cm" }); return [190, f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="18" y2="156" stroke="var(--f1)" stroke-width="1.6" stroke-dasharray="6 4"/>` + line(path(w.map((i) => f.X(T[i])), w.map((i) => f.Y(v[i]))), "f4", 1.6)]; });
  key(box, [["f4", "alarm of the filter", "dot"], ["f1", "the recorder below: tap another one", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { a.redraw(); b.redraw(); const q = S[day][pick]; say(out, `Recorder ${pick}, ${count(q.km)} km away: the alarm rings `, [`${num(q.hours, 1)} hours`], " after the earthquake", ...(day === "11 March" ? (q.cubic > 0 ? [", ", [q.cubic >= 90 ? `${num(q.cubic / 60, 1)} hours` : `${num(q.cubic, 0)} minutes`], " before the rule with 3 cm."] : [", ", [`${num(-q.cubic * 60, 0)} seconds`], " after the rule with 3 cm."]) : [". The wave is only about ", [`${num(10 * q.top, 0)} mm`], " high, so the rule with 3 cm never sees it."])); };
  hover(a.svg, (x, y) => { let best = null, d = 900; for (const [s, u, v] of at) { const r = (u - x) ** 2 + (v - y) ** 2; if (r < d) { d = r; best = s; } } if (best && best !== pick) { pick = best; draw(); } }, () => {}); go();
}
const FIGURES = { data, hands, correct, stream, settle, surprise, under, named, stations };
