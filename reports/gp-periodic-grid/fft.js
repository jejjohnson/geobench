// The figures of the page on the FFT solve. `DATA` is written by draw.py.
// ---- the pass, and the model with its first guesses
const N_ALL = 2608, DELTA = 6.208, RING_KM = N_ALL * DELTA, PASS = { ...DATA.pass, ...Object.fromEntries(["raw", "guess", "archive"].map((k) => [k, Array.from(unpack(DATA.pass[k], Int16Array), (v) => v / 100)])) }, LATS = [[57, "50° N"], [663, "20° N"], [1043, "0°"], [1423, "20° S"], [1817, "40° S"], [2280, "60° S"]];
const range01 = (n) => range(0, n - 1, 1);
const matern = (r, reach) => { const a = (Math.sqrt(3) * r) / reach; return (1 + a) * Math.exp(-a); };
function waveVariances(reach, size = 10) {   // s_j for j = 0 … N/2, a cosine sum over the lags that matter
  const lags = Math.min(N_ALL / 2 - 1, Math.ceil((9 * reach) / DELTA)), c = range01(lags + 1).map((m) => size * size * matern(m * DELTA, reach));
  return range01(N_ALL / 2 + 1).map((j) => { const w = 2 * Math.cos((2 * Math.PI * j) / N_ALL); let a = 0, b = 0; for (let m = lags; m > 0; m--) { const t = c[m] * 2 + w * a - b; b = a; a = t; } return c[0] + (w / 2) * a - b; });   // Clenshaw
}
// wavelength on a log axis, long waves on the left
const WAVES = [10000, 1000, 100, 20], byWave = (km) => -Math.log10(km), WAVE_TICKS = WAVES.map((k) => [byWave(k), count(k)]);

// ---- the real readings
function data(box, alt) {
  let view = "all"; const tools = make("div", box, "tools"), start = slider(tools, "Start of the piece", 0, N_ALL - 130, 1, 1700, (v) => `${count(v * DELTA)} km`);
  const p = plot(make("div", box), alt, (W) => {
    const H = 270;
    if (view === "all") { const f = frame(W, H, [0, N_ALL], [-40, 50], { yticks: [-40, -20, 0, 20, 40], xticks: W < 520 ? LATS.filter((_, i) => i !== 1 && i !== 3) : LATS, x: "latitude along the pass", y: "sea level anomaly, cm" }); return [H, f.s + line(path(PASS.raw.map((_, i) => f.X(i)), PASS.raw.map(f.Y)), "f4", 1.1)]; }
    const idx = view === "piece" ? range(start.value, start.value + 129, 1) : [...range(N_ALL - 60, N_ALL - 1, 1), ...range(0, 59, 1)], u = idx.map((i) => PASS.raw[i]), low = Math.floor((Math.min(...u) - 2) / 5) * 5, high = Math.ceil((Math.max(...u) + 2) / 5) * 5, wide = (high - low) / 5 > 8 ? 10 : 5;
    const x0 = view === "piece" ? start.value * DELTA : -60 * DELTA, f = frame(W, H, [x0, x0 + idx.length * DELTA], [low, high], { yticks: range(Math.ceil(low / wide) * wide, high, wide).filter((v) => v < high), x: view === "piece" ? "distance from the start of the pass, km" : "distance from the seam, km", y: "sea level anomaly, cm" }), xs = idx.map((_, i) => f.X(x0 + (i + (view === "piece" ? 0 : 0.5)) * DELTA));
    let s = f.s; if (view === "ends") s += `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="18" y2="${H - 34}" stroke="var(--f1)" stroke-width="2" stroke-dasharray="5 4"/>` + text(f.X(0) - 8, 32, "off Antarctica", "end", "ink") + text(f.X(0) + 8, 32, "off Kamchatka", "start", "ink");
    return [H, s + u.map((v, i) => dot(xs[i], f.Y(v), "f4", 2.8)).join("")];
  });
  const go = choose(box, [["all", "The whole pass"], ["piece", "800 km of it"], ["ends", "The two ends, joined"]], "all", (k) => { view = k; start.input.disabled = k !== "piece"; p.redraw(); say(out, ...{ all: [["2,608"], " readings in 47 minutes, and none is missing."], piece: ["One dot is one second of flight. The dots scatter by about ", ["2 cm"], " around something smooth."], ends: ["This is what the FFT believes: the last reading and the first one are ", ["6 km"], " apart. They have nothing to do with each other."] }[k]); });
  start.input.oninput = () => { start.put(); p.redraw(); }; const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- ring against line, 16 places (exact)
function matrix(box, alt) {
  const N = 16, tools = make("div", box, "tools"), reach = slider(tools, "Reach", 1, 10, 0.5, 5, (v) => `${num(v)} steps`); let pick = [1, 14];
  const row = make("div", box, "row keep"), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const far = (ring, i, j) => { const d = Math.abs(i - j); return ring ? Math.min(d, N - d) : d; };
  const draw = (ring) => { const cell = make("div", row); make("b", cell, "", ring ? "A ring" : "A line with two ends"); const p = plot(make("div", cell), alt, (W) => {
    const q = W / N; let s = ""; for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) s += `<rect x="${(j * q).toFixed(1)}" y="${(i * q).toFixed(1)}" width="${(q - 1).toFixed(1)}" height="${(q - 1).toFixed(1)}" fill="var(--f4)" opacity="${(0.05 + 0.95 * matern(far(ring, i, j), reach.value)).toFixed(3)}"/>`;
    return [W, s + `<rect x="${pick[1] * q}" y="${pick[0] * q}" width="${q - 1}" height="${q - 1}" fill="none" stroke="var(--f1)" stroke-width="2.5"/>`]; });
    p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), q = p.svg.clientWidth / N; pick = [clamp(Math.floor(y / q), 0, N - 1), clamp(Math.floor(x / q), 0, N - 1)]; tell(); }); return p; };
  const all = [draw(true), draw(false)];
  const tell = () => { all.forEach((p) => p.redraw()); const [i, j] = pick, a = far(true, i, j), b = far(false, i, j), show = (d) => `${num(matern(d, reach.value), 2)}`; say(out, `Places ${i + 1} and ${j + 1}. On the ring they are `, [`${a}`], ` step${a === 1 ? "" : "s"} apart, with a correlation of `, [show(a)], ". On the line it is ", [`${b}`], ` and `, [show(b)], a === b ? ". No difference here." : ". The ring took the short way round, over the seam."); };
  reach.input.oninput = () => { reach.put(); tell(); }; tell();
}

// ---- a wave through the covariance, 64 places (exact)
function waves(box, alt) {
  const N = 64, tools = make("div", box, "tools"), j = slider(tools, "Wave", 0, 16, 1, 3, (v) => `${v} times round`), reach = slider(tools, "Reach", 2, 16, 1, 4, (v) => `${v} steps`); let ring = true;
  const k = (d) => matern(ring ? Math.min(d, N - d) : d, reach.value), total = () => { let s = 0; for (let d = 0; d < N; d++) s += matern(Math.min(d, N - d), reach.value); return s; };
  const state = () => { const a = range01(N).map((n) => Math.cos((2 * Math.PI * j.value * n) / N)), t = total(), b = a.map((_, n) => a.reduce((s, v, m) => s + v * k(Math.abs(n - m)), 0) / t); return { a, b, share: range01(N).reduce((s, d) => s + matern(Math.min(d, N - d), reach.value) * Math.cos((2 * Math.PI * j.value * d) / N), 0) / t }; };
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 220, [0, N - 1], [-1.1, 1.1], { yticks: [-1, 0, 1], xticks: [[0, "1"], [15, "16"], [31, "32"], [47, "48"], [62.4, "64"]], x: "place", y: "wave, before and after" }), { a, b, share } = state(), xs = range01(N).map(f.X); return [220, f.s + line(path(xs, a.map(f.Y)), "f1", 2) + (ring ? "" : line(path(xs, a.map((v) => f.Y(v * share))), "muted", 1.5, 'stroke-dasharray="5 4"')) + line(path(xs, b.map(f.Y)), "f3", 2.6)]; });
  key(box, [["f1", "the wave that goes in"], ["f3", "what comes out"], ["muted", "what would come out on the ring"]]);
  const draw = () => { p.redraw(); const { a, b, share } = state(), worst = Math.max(...b.map((v, n) => Math.abs(v - a[n] * share))); say(out, ...(ring ? ["The same wave, times ", [num(share, 3)], ", at every place. (We divide by the largest variance, so the longest wave gets 1.)"] : ["Away from the ends it is still the wave times ", [num(share, 3)], ". Near the ends it is off by up to ", [num(worst, 2)], ", because the average has nobody to ask on one side."])); };
  const go = choose(box, [["ring", "A ring"], ["line", "A line with two ends"]], "ring", (q) => { ring = q === "ring"; draw(); }), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  for (const s of [j, reach]) s.input.oninput = () => { s.put(); draw(); }; go();
}

// ---- the filter, by wavelength and by distance (exact)
function filter(box, alt) {
  const tools = make("div", box, "tools"), noise = slider(tools, "Noise", 0.5, 8, 0.25, 2, (v) => `${num(v, 2)} cm`), reach = slider(tools, "Reach", 40, 300, 10, 100, (v) => `${v} km`), row = make("div", box, "row"), left = make("div", row), right = make("div", row); make("b", left, "", "How loud is each wave?"); make("b", right, "", "Whom does the best guess listen to?");
  let s = waveVariances(100); const J = range(1, N_ALL / 2, 1).filter((j) => j < 60 || j % 6 === 0), share = () => s.map((v) => v / (v + noise.value ** 2));
  const L = (v) => Math.log10(v), p = plot(make("div", left), alt, (W) => { const f = frame(W, 240, [byWave(RING_KM), byWave(12.4)], [-2.4, 4.4], { yticks: [], xticks: WAVE_TICKS, x: "wavelength, km", y: "variance of the wave, cm²" }), xs = J.map((j) => f.X(byWave(RING_KM / j))), q = share(); let m = f.s; for (const [v, w] of [[-2, "0.01"], [0, "1"], [2, "100"], [4, "10⁴"]]) m += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end"); const base = f.Y(-2.4); return [240, m + fill(area(xs, xs.map(() => base), J.map((j) => base - q[j] * (base - f.Y(4.4)))), "f3", 0.16) + line(path(xs, J.map((j) => f.Y(L(s[j])))), "f4", 2.4) + line(path([xs[0], xs.at(-1)], [f.Y(L(noise.value ** 2)), f.Y(L(noise.value ** 2))]), "f1", 2)]; });
  const M = 40, r = plot(make("div", right), alt, (W) => { const q = share(), w = range01(M + 1).map((m) => (q[0] + q.at(-1) * (m % 2 ? -1 : 1) + 2 * range(1, N_ALL / 2 - 1, 1).reduce((t, j) => t + q[j] * Math.cos((2 * Math.PI * j * m) / N_ALL), 0)) / N_ALL), top = Math.max(0.1, Math.ceil(w[0] * 10) / 10), f = frame(W, 240, [-250, 250], [-0.12 * top, top], { yticks: range(0, 1, top > 0.4 ? 0.2 : 0.1).filter((v) => v < top * 0.95), digits: 1, xticks: [[-200, "−200"], [-100, "−100"], [0, "0"], [100, "100"], [200, "200"]], x: "distance, km", y: "weight of a reading" }); let m = f.s; for (let i = -M; i <= M; i++) { const y = f.Y(w[Math.abs(i)]), z = f.Y(0); m += `<rect x="${(f.X(i * DELTA) - 1).toFixed(1)}" y="${Math.min(y, z).toFixed(1)}" width="2.4" height="${Math.max(0.5, Math.abs(y - z)).toFixed(1)}" fill="var(--f3)"/>`; } return [240, m]; });
  key(box, [["f4", "the sea, s"], ["f1", "the noise"], ["f3", "share that we keep", "band"], ["f3", "weight of a reading", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); r.redraw(); const q = share(), h = q.findIndex((v) => v < 0.5), bar = Math.sqrt((q[0] + q.at(-1) + 2 * q.slice(1, -1).reduce((a, b) => a + b, 0)) / N_ALL) * noise.value; say(out, ...(h > 0 ? ["A wave of ", [`${count(RING_KM / h)} km`], " is cut in half."] : ["Every wave is louder than the noise."]), " Error of one reading: ", [`${num(noise.value, 2)} cm`], ". Error bar after the filter: ", [`${num(bar, 2)} cm`], "."); };
  noise.input.oninput = () => { noise.put(); draw(); }; reach.input.oninput = () => { reach.put(); s = waveVariances(reach.value); draw(); }; draw();
}

// ---- who has a say near an end (exact)
function solveDense(A, b) { const n = b.length, M = A.map((r, i) => [...r, b[i]]); for (let k = 0; k < n; k++) for (let i = k + 1; i < n; i++) { const g = M[i][k] / M[k][k]; for (let j = k; j <= n; j++) M[i][j] -= g * M[k][j]; } const x = Array(n); for (let i = n - 1; i >= 0; i--) { x[i] = M[i][n]; for (let j = i + 1; j < n; j++) x[i] -= M[i][j] * x[j]; x[i] /= M[i][i]; } return x; }
function ends(box, alt) {   // the ring near its seam is a line that goes on past it, so 60 places on each side are enough
  const M = 60, S = 30, tools = make("div", box, "tools"), place = slider(tools, "We ask about place", 1, 25, 1, 1, (v) => `${v}`), noise = slider(tools, "Noise", 0.5, 8, 0.25, 2, (v) => `${num(v, 2)} cm`);
  const k = (a, b) => 100 * matern(Math.abs(a - b) * DELTA, 100);
  const weights = (ring) => { const at = range(ring ? -M : 0, M - 1, 1), n = place.value - 1, c = at.map((a) => k(a, n)), w = solveDense(at.map((a, i) => at.map((b, j) => k(a, b) + (i === j ? noise.value ** 2 : 0))), c); return { at, w, bar: Math.sqrt(Math.max(0, 100 - w.reduce((s, v, i) => s + v * c[i], 0))) }; };
  let now; const all = ["The ring", "The line with two ends"].map((title, q) => { make("b", box, "title", title); return plot(make("div", box), alt, (W) => {
    if (!now) return [140, ""]; const top = Math.max(...now[0].w, ...now[1].w) * 1.12, low = Math.min(0, ...now[0].w, ...now[1].w) * 1.3, step = top > 0.45 ? 0.2 : 0.1, f = frame(W, 145, [-S, S], [low, top], { yticks: range(0, 1, step).filter((v) => v < top * 0.92), digits: 1, xticks: [[-S + 0.5, "2,579"], [-9.5, "2,599"], [-1.5, W < 520 ? "" : "2,608"], [0.5, "1"], [9.5, "10"], [19.5, "20"], [S - 0.7, "30"]], x: "place", y: "weight of each reading" });
    let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="14" y2="${145 - 34}" stroke="var(--muted)" stroke-dasharray="4 4"/>`; if (q) s += text(f.X(-S / 2), 60, "no readings here"); now[q].at.forEach((a, i) => { if (a < -S || a >= S) return; const v = now[q].w[i], y = f.Y(v), z = f.Y(0); s += `<rect x="${(f.X(a + 0.15)).toFixed(1)}" y="${Math.min(y, z).toFixed(1)}" width="${(f.X(0.7) - f.X(0)).toFixed(1)}" height="${Math.max(0.4, Math.abs(y - z)).toFixed(1)}" fill="var(--${a < 0 ? "f1" : "f3"})"/>`; });
    return [145, s + `<path d="M${f.X(place.value - 0.5) - 5},${f.Y(low) + 5}l5,-8l5,8z" fill="var(--ink)"/>`]; }); });
  key(box, [["f3", "readings on this side", "dot"], ["f1", "readings from the other end of the pass", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { now = [weights(true), weights(false)]; all.forEach((p) => p.redraw()); const far = now[0].w.reduce((s, v, i) => s + (now[0].at[i] < 0 ? v : 0), 0); say(out, `${count((place.value - 1) * DELTA)} km from the end. On the ring, the other end has a weight of `, [`${num(100 * far, Math.abs(far) < 0.01 ? 1 : 0)} %`], ". Error bar: ", [`${num(now[0].bar, 2)} cm`], " on the ring, ", [`${num(now[1].bar, 2)} cm`], " on the line."); };
  for (const s of [place, noise]) s.input.oninput = () => { s.put(); draw(); }; draw();
}

// ---- the periodogram, and the curve of the model through it
function score(box, alt) {
  const H = N_ALL / 2, power = Array.from(unpack(DATA.power, Int16Array), (v) => 10 ** (v / 1000)), best = DATA.best, sea = DATA.summer; let view = "page", s;
  const edges = [1]; while (edges.at(-1) < H) edges.push(Math.max(edges.at(-1) + 1, Math.round(edges.at(-1) * 1.13)));
  const mine = edges.slice(0, -1).map((a, i) => { const g = power.slice(a, Math.min(edges[i + 1], H + 1)); return [RING_KM / (a + (g.length - 1) / 2), g.reduce((x, y) => x + y, 0) / g.length]; });
  const nats = (reach, noise, size = 10) => { const v = waveVariances(reach, size); return -0.5 * v.reduce((t, x, j) => t + (j === 0 ? 0 : j === H ? 1 : 2) * (power[j] / (x + noise ** 2) + Math.log(2 * Math.PI * (x + noise ** 2))), 0); }, top = nats(best.reach, best.noise, best.size);
  const tools = make("div", box, "tools"), reach = slider(tools, "Reach", 30, 250, 2, 200, (v) => `${v} km`), noise = slider(tools, "Noise", 1, 5, 0.05, 3.5, (v) => `${num(v, 2)} cm`), size = () => (view === "page" ? 10 : sea.size);
  const p = plot(make("div", box), alt, (W) => {
    if (!s) return [250, ""]; const low = 0.2, high = 4.4, f = frame(W, 250, [byWave(RING_KM * 1.1), byWave(12.4)], [low, high], { yticks: [], xticks: WAVE_TICKS, x: "wavelength, km", y: "power, cm²" }), J = range(1, H, 1).filter((j) => j < 60 || j % 6 === 0), y = (v) => f.Y(clamp(Math.log10(v), low, high)); let m = f.s;
    for (const [v, w] of [[1, "10"], [2, "100"], [3, "10³"], [4, "10⁴"]]) m += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end");
    return [250, m + (view === "page" ? mine : DATA.waves).map(([km, v]) => dot(f.X(byWave(km)), y(v), "f4", 3.2)).join("") + line(path(J.map((j) => f.X(byWave(RING_KM / j))), J.map((j) => y(s[j] + noise.value ** 2))), "f3", 2.6)];
  });
  key(box, [["f4", "the readings, a mean over nearby waves", "dot"], ["f3", "the model, sea plus noise"]]);
  const draw = () => { s = waveVariances(reach.value, size()); p.redraw(); if (view === "summer") return say(out, `All ${count(DATA.runs)} complete stretches of the summer. Between 30 and 60 km the dots lie above the best curve, by up to `, ["a quarter"], ", and at the shortest waves they lie below it. So the noise is not equally loud at all wavelengths."); const less = top - nats(reach.value, noise.value); say(out, "This curve is ", [`${num(Math.max(0, less), less < 10 ? 1 : 0)} nats`], " below the best score. ", ...(less < 1 ? ["Better than this is hardly possible."] : ["Try to get it down to 0."])); };
  const show = ({ reach: r, noise: n }) => { reach.value = r; noise.value = n; draw(); };
  const go = choose(box, [["page", "Our pass"], ["summer", "The whole summer"]], "page", (k) => { view = k; show(k === "page" ? { reach: 200, noise: 3.5 } : sea); });
  button(spaced(box), "Show the best curve", () => show(view === "page" ? best : sea));
  const out = make("div", box, "say"); out.style.minHeight = "4.2em"; go();
  for (const q of [reach, noise]) q.input.oninput = () => { q.put(); draw(); };
}

// ---- the pass, filtered
function result(box, alt) {
  const tools = make("div", box, "tools"), WIDE = 130, start = slider(tools, "Start of the piece", 0, N_ALL - WIDE, 1, 1700, (v) => `${count(v * DELTA)} km`); let other = false;
  const { raw, guess, archive, bar } = PASS, away = Math.sqrt(guess.reduce((t, v, i) => t + (v - archive[i]) ** 2, 0) / N_ALL);
  const p = plot(make("div", box), alt, (W) => {
    const idx = range(start.value, start.value + WIDE - 1, 1), u = idx.map((i) => raw[i]), low = Math.floor((Math.min(...u) - 1) / 5) * 5, high = Math.ceil((Math.max(...u) + 1) / 5) * 5, wide = high - low > 40 ? 10 : 5, x0 = start.value * DELTA;
    const f = frame(W, 270, [x0, x0 + WIDE * DELTA], [low, high], { yticks: range(Math.ceil(low / wide) * wide, high, wide).filter((v) => v < high), x: "distance from the start of the pass, km", y: "sea level anomaly, cm" }), xs = idx.map((i) => f.X(i * DELTA)), g = idx.map((i) => guess[i]);
    return [270, f.s + band(xs, g, f, bar) + u.map((v, i) => dot(xs[i], f.Y(v), "f4", 2.6)).join("") + line(path(xs, g.map(f.Y)), "f3", 2.6) + (other ? line(path(xs, idx.map((i) => f.Y(archive[i]))), "f1", 1.8) : "")];
  });
  key(box, [["f4", "one reading per second", "dot"], ["f3", "the best guess"], ["f3", "two error bars", "band"], ["f1", "the archive's filter"]]);
  const go = choose(box, [["ours", "Our filter"], ["both", "And the archive's"]], "ours", (k) => { other = k === "both"; p.redraw(); }), out = make("div", box, "say");
  say(out, "Error bar: ", [`${num(bar, 2)} cm`], " everywhere. Over the whole pass, our filter and the archive's differ by ", [`${num(away, 2)} cm`], " (root mean square).");
  start.input.oninput = () => { start.put(); p.redraw(); }; go();
}
const band = (xs, g, f, bar) => fill(area(xs, g.map((v) => f.Y(v - 2 * bar)), g.map((v) => f.Y(v + 2 * bar))), "f3", 0.28);
const FIGURES = { data, matrix, waves, filter, ends, score, result };
