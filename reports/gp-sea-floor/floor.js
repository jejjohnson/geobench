
// ---- a tsunami off Kamchatka: levels in cm, places in degrees or km from the hypocentre, runs of a simulator
const SHAPE = DATA.film.shape, FILM = unpack(DATA.film.level, Int8Array), SEA = unpack(DATA.film.sea, Uint8Array), COS = 0.7;
const stops = (R) => (u) => { const x = clamp(u, 0, 1) * (R.length - 1), k = Math.min(R.length - 2, Math.floor(x)); return mix(R[k], R[k + 1], x - k); };
const tide = (v) => (dark() ? stops([[70, 160, 255], [30, 80, 140], [22, 28, 36], [150, 70, 40], [255, 130, 70]]) : stops([[28, 92, 190], [140, 186, 232], [247, 248, 248], [244, 170, 134], [214, 74, 26]]))((v + 1) / 2);
const good = (u) => (dark() ? stops([[250, 170, 90], [170, 80, 110], [70, 50, 110], [26, 32, 46]]) : stops([[196, 60, 20], [240, 150, 100], [200, 205, 225], [244, 246, 249]]))(u);
const eager = (u) => (dark() ? stops([[26, 32, 46], [20, 90, 90], [60, 200, 160]]) : stops([[246, 248, 248], [150, 214, 196], [16, 140, 104]]))(u);
const land = () => (dark() ? [58, 56, 54] : [214, 210, 202]), pale = (v) => Math.sign(v) * Math.sqrt(Math.abs(v));
const share = (v) => `${num(100 * v, 1)} %`, clock = (m) => `${Math.floor(m / 60)} h ${String(Math.round(m % 60)).padStart(2, "0")} min`;
const cross = (x, y, colour, r = 5) => `<path d="M${x - r},${y - r}L${x + r},${y + r}M${x - r},${y + r}L${x + r},${y - r}" stroke="var(--${colour})" stroke-width="2.4" fill="none"/>`;

// ---- an emulator with a Matérn-5/2 kernel and the rules, in one or two dimensions
const cdf = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), p = Math.exp((-z * z) / 2) * 0.3989423 * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
function emulate(S, places, runs, values) {
  const k = (a, b) => { let r = 0; for (let d = 0; d < a.length; d++) r += ((a[d] - b[d]) / S.length[d]) ** 2; r = Math.sqrt(5 * r); return S.size ** 2 * (1 + r + (r * r) / 3) * Math.exp(-r); };
  const L = cholesky(runs.map((i, n) => runs.map((j, m) => k(places[i], places[j]) + (n === m ? 1e-6 : 0)))), z = forward(L, values.map((v) => v - S.mean));
  return places.map((p) => { const h = forward(L, runs.map((i) => k(p, places[i]))); let m = S.mean, v = S.size ** 2; h.forEach((a, i) => { m += a * z[i]; v -= a * a; }); return [m, Math.sqrt(Math.max(v, 1e-10))]; });
}
const WORTH = { improvement: ([m, s], best) => { const z = (best - m) / s; return (best - m) * cdf(z) + s * 0.3989423 * Math.exp((-z * z) / 2); }, bound: ([m, s]) => 2 * s - m, doubt: ([, s]) => s };
const RULES = [["improvement", "Expected improvement"], ["bound", "Lower bound"], ["doubt", "Largest doubt"]];
// the loop of both figures: what to draw, and the buttons that ask for the next run
function loop(box, S, places, truth, first, draw, most) {
  let rule = "improvement", runs = first.slice(), state = null, p = null; const best = () => Math.min(...runs.map((i) => truth[i]));
  const think = () => { const f = emulate(S, places, runs, runs.map((i) => truth[i])), w = f.map((v) => WORTH[rule](v, best())); runs.forEach((i) => (w[i] = Math.min(...w))); state = { f, w, next: w.indexOf(Math.max(...w)) }; };
  const pick = choose(box, RULES, rule, (k) => { rule = k; if (p) refresh(); }), body = make("div", box);
  p = draw(body, () => ({ ...state, runs, rule })); const tools = spaced(box), more = button(tools, "Next run", () => step(1)), five = button(tools, "Five more", () => step(5)); button(tools, "Start again", () => { runs = first.slice(); refresh(); });
  const out = quiet(box), step = (n) => { for (let i = 0; i < n && runs.length < most; i++) { runs.push(state.next); think(); } refresh(); };
  const refresh = () => { think(); more.disabled = five.disabled = runs.length >= most; p.redraw(); say(out, `After ${runs.length} runs, the best one misses `, [share(best())], " of the wave. The best in the whole table misses ", [share(Math.min(...truth))], "."); };
  pick(); refresh();
}

// ---- the tsunami (one run)
function film(box, alt) {
  let k = 3; const [T, ny, nx] = SHAPE, F = DATA.film, wide = nx * F.step, tall = ny * F.step;
  const p = plot(make("div", box), alt, (W) => {
    const h = (W * tall) / (wide * COS), X = (lon) => ((lon - F.west) / wide) * W, Y = (lat) => h - ((lat - F.south) / tall) * h, base = k * ny * nx;
    let s = picture(0, 0, W, h, nx, ny, (i, j) => { const c = (ny - 1 - j) * nx + i; return SEA[c] ? tide(pale(FILM[base + c] / F.scale / 40)) : land(); });
    s += `<path d="${F.rectangle.map(([a, b], i) => (i ? "L" : "M") + X(b).toFixed(1) + "," + Y(a).toFixed(1)).join("")}Z" fill="none" stroke="var(--ink)" stroke-width="1.4"/>` + cross(X(F.quake[1]), Y(F.quake[0]), "ink", 4);
    for (const r of DATA.waves.recorders) s += dot(X(r.place[1]), Y(r.place[0]), "f2", 4.5) + (W > 460 ? text(X(r.place[1]) + 7, Y(r.place[0]) + 4, r.name, "start", "ink") : "");
    return [h, s];
  });
  repaint(p); legend(box, "−40 cm", "40 cm", (u) => tide(pale(2 * u - 1))); key(box, [["f2", "a recorder on the sea floor", "dot"], ["ink", "the fault of the best run, and where the earthquake began (×)"]]);
  const t = slider(make("div", box, "tools"), "After the earthquake", 0, T - 1, 1, k, (v) => clock(F.minutes[v])); t.input.oninput = () => { k = t.value; t.put(); p.redraw(); }; p.redraw();
}

// ---- recorders against a run
function waves(box, alt) {
  let which = 1; const R = DATA.waves.recorders, out = [];
  const go = choose(box, [[0, "The first guess"], [1, "The best source"]], which, (k) => { which = k; if (out.length) show(); }), grid = make("div", box, "row keep");
  const plots = R.map((r) => { const c = make("div", grid); make("b", c, "", `Recorder ${r.name}`); return plot(c, alt, (W) => { const all = [...r.measured, ...r.runs[0], ...r.runs[1]], top = Math.max(...all) * 1.1, low = Math.min(...all) * 1.1, big = top > 30 ? 25 : top > 14 ? 10 : 5, F = frame(W, 150, [r.start, r.start + (r.measured.length - 1) / 60], [low, top], { left: 28, yticks: range(-50, 50, big), xticks: range(0, 8, 1).map((v) => v / 2).filter((v) => v >= r.start && v <= r.start + (r.measured.length - 1) / 60).map((v) => [v, `${v} h`]), x: " ", y: "cm" }), xs = r.measured.map((_, i) => F.X(r.start + i / 60)); return [150, F.s + line(path(xs, r.measured.map(F.Y)), "ink", 1.3) + line(path(xs, r.runs[which].map(F.Y)), "f1", 2.2)]; }); });
  key(box, [["ink", "measured"], ["f1", "the run"]]); out.push(quiet(box)); const show = () => { plots.forEach((p) => p.redraw()); const q = DATA.waves.said[which]; say(out[0], "This run misses ", [share(q[0])], " of the first wave, with a slip of ", [`${num(q[1], 1)} m`], "."); }; go(); show();
}

// ---- the loop along the trench (live)
function trench(box, alt) {
  const L = DATA.line, places = L.along.map((v) => [v]);
  loop(box, { ...L.settings, length: [L.settings.length[0]] }, places, L.share, L.first, (body, get) => plot(body, alt, (W) => {
    const { f, w, runs, next } = get(), F = frame(W, 250, [L.along[0], L.along.at(-1)], [0.2, 1.15], { left: 38, bottom: 14, yticks: [], xticks: [], x: " ", y: "share of the wave that is missed" }), xs = L.along.map(F.X), cut = (v) => F.Y(clamp(v, 0.2, 1.15));
    let s = [0.25, 0.5, 0.75, 1].map((v) => `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(v)}" y2="${F.Y(v)}" stroke="var(--rule)"/>` + text(F.L - 5, F.Y(v) + 4, `${100 * v} %`, "end")).join("");
    s += fill(area(xs, f.map(([m, d]) => cut(m - 2 * d)), f.map(([m, d]) => cut(m + 2 * d))), "f4", 0.2) + line(path(xs, f.map(([m]) => cut(m))), "f4", 2) + line(path(xs, L.share.map(F.Y)), "muted", 1.3, 'stroke-dasharray="4 4"');
    const top = 262, high = 70, lo = Math.min(...w), hi = Math.max(...w), Y = (v) => top + high - ((v - lo) / (hi - lo + 1e-12)) * (high - 8);
    s += fill(area(xs, w.map(() => top + high), w.map(Y)), "f3", 0.25) + line(path(xs, w.map(Y)), "f3", 1.6) + text(F.L, top + 4, "worth of a run there", "start");
    s += `<line x1="${xs[next]}" x2="${xs[next]}" y1="${F.T}" y2="${top + high}" stroke="var(--f3)" stroke-dasharray="3 3"/>` + runs.map((i) => dot(xs[i], F.Y(L.share[i]), "f1", 4.5)).join("");
    for (const v of [0, 100, 200, 300, 400]) s += text(F.X(v), top + high + 16, v); return [top + high + 34, s + text(W / 2, top + high + 32, "middle of the fault, km southwest of where the earthquake began")];
  }), 20);
  key(box, [["f1", "a run", "dot"], ["f4", "the emulator, with two standard deviations", "band"], ["muted", "the truth, which it can't see"], ["f3", "the next run"]]);
}

// ---- the loop along and across the trench (live)
function plane(box, alt) {
  const P = DATA.plane, nx = P.along.length, ny = P.across.length, places = P.across.flatMap((b) => P.along.map((a) => [a, b])), low = Math.min(...P.share), tint = (v) => good(Math.sqrt(clamp((v - low) / (1 - low), 0, 1)));
  loop(box, { ...P.settings, length: P.settings.length.slice(0, 2) }, places, P.share, P.first, (body, get) => {
    const row = halves(body, ["What the emulator thinks", "What a run is worth", "The truth"]); row[0].parentNode.style.gridTemplateColumns = "repeat(auto-fit, minmax(min(100%, 12.5rem), 1fr))";
    const plots = row.map((c, n) => plot(c, alt, (W) => { const { f, w, runs, next } = get(), w0 = Math.min(W, 340), h = w0 * 0.72, lo = Math.min(...w), hi = Math.max(...w), X = (i) => ((i % nx) + 0.5) * (w0 / nx), Y = (i) => (Math.floor(i / nx) + 0.5) * (h / ny); let s = picture(0, 0, w0, h, nx, ny, (i, j) => { const c0 = j * nx + i; return n === 0 ? tint(f[c0][0]) : n === 1 ? eager((w[c0] - lo) / (hi - lo + 1e-12)) : tint(P.share[c0]); }); s += runs.map((i, q) => dot(X(i), Y(i), q < P.first.length ? "muted" : "ink", 3.2)).join("") + (n === 1 ? cross(X(next), Y(next), "f1") : ""); const u = (v) => ((v - P.along[0]) / (P.along.at(-1) - P.along[0])) * w0; for (const v of [0, 200, 400]) s += text(u(v), h + 14, v); return [h + 32, s + text(w0 / 2, h + 29, n === 0 ? "km along the trench; down: away from it" : "")]; }));
    return { redraw: () => plots.forEach((p) => { p.redraw(); }) };
  }, 40);
  legend(box, share(low), "100 % is missed", (u) => tint(low + u * (1 - low))); key(box, [["muted", "the first runs", "dot"], ["ink", "runs that the rule chose", "dot"], ["f1", "the next one (×)"]]);
}

// ---- the race (measured)
function race(box, alt) {
  const R = DATA.race, names = { grid: ["evenly spread", "muted"], doubt: ["largest doubt", "f2"], simplex: ["downhill (Nelder-Mead)", "ink"], improvement: ["expected improvement", "f1"], bound: ["lower bound", "f3"], draw: ["Thompson, one by one", "f4"], draws: ["Thompson, four at a time", "f4"], waves: ["emulated waves", "f2"] }, sets = { rules: ["grid", "doubt", "simplex", "improvement"], good: ["improvement", "bound", "draw", "draws"], waves: ["improvement", "waves"] }; let set = "rules", p = null;
  const go = choose(box, [["rules", "With and without a rule"], ["good", "Which rule?"], ["waves", "Emulate the waves"]], set, (k) => { set = k; if (p) show(); });
  p = plot(make("div", box), alt, (W) => { const F = frame(W, 290, [8, R.runs], [0.36, 0.62], { left: 40, yticks: [], xticks: range(8, 48, 8).map((v) => [v, v]), x: "runs of the simulator", y: "missed by the best run so far" }); let s = [0.4, 0.45, 0.5, 0.55, 0.6].map((v) => `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(v)}" y2="${F.Y(v)}" stroke="var(--rule)"/>` + text(F.L - 5, F.Y(v) + 4, `${Math.round(100 * v)} %`, "end")).join("") + `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(R.least)}" y2="${F.Y(R.least)}" stroke="var(--muted)" stroke-dasharray="2 4"/>`; const xs = range(8, R.runs, 1).map(F.X), Y = (v) => F.Y(Math.min(v, 0.62)); for (const k of sets[set]) { const [, c] = names[k]; if (sets[set].length < 3) s += fill(area(xs, R[k].low.map(Y), R[k].high.map(Y)), c, 0.13); s += line(path(xs, R[k].middle.map(Y)), c, 2.3, k === "draws" ? 'stroke-dasharray="6 4"' : ""); } return [290, s + F.s]; });
  const words = make("div", box), show = () => { p.redraw(); words.replaceChildren(); key(words, sets[set].map((k) => [names[k][1], names[k][0] + (k === "draws" ? " (dashed)" : "")])); }; go(); show();
}

// ---- the answer on a map
function answer(box, alt) {
  const A = DATA.answer, up = unpack(A.up, Int16Array), sea = unpack(A.sea, Uint8Array), names = ["all recorders", ...A.without.map((n) => `without ${n}`)]; let k = 0;
  const p = plot(make("div", box), alt, (W) => { const w = Math.min(W, 620), wide = A.nx * A.step, tall = A.ny * A.step, h = (w * tall) / (wide * 0.63), X = (lon) => ((lon - A.west) / wide) * w, Y = (lat) => h - ((lat - A.south) / tall) * h; let s = picture(0, 0, w, h, A.nx, A.ny, (i, j) => { const c = (A.ny - 1 - j) * A.nx + i, v = up[c] / 1000; return Math.abs(v) < 0.02 && !sea[c] ? land() : mix(tide(pale(v / 2)), sea[c] ? tide(pale(v / 2)) : land(), 0.45); }); const ring = (c, colour, wd) => `<path d="${c.map(([a, b], i) => (i ? "L" : "M") + X(b).toFixed(1) + "," + Y(a).toFixed(1)).join("")}Z" fill="none" stroke="var(--${colour})" stroke-width="${wd}"/>`; s += A.corners.map((c, i) => (i && i !== k ? ring(c, "muted", 0.8) : "")).join("") + ring(A.corners[0], "ink", 2) + (k ? ring(A.corners[k], "f2", 2.2) : "") + cross(X(A.quake[1]), Y(A.quake[0]), "ink"); s += text(X(158.2), Y(54.6), "Kamchatka", "middle", "ink"); return [h, s]; });
  repaint(p); legend(box, "down 2 m", "up 2 m", (u) => tide(pale(2 * u - 1))); const t = slider(make("div", box, "tools"), "Fitted to", 0, names.length - 1, 1, 0, (v) => names[v]), out = quiet(box); t.input.oninput = () => { k = t.value; t.put(); show(); };
  const show = () => { p.redraw(); const r = A.rows[k]; say(out, "Middle ", [`${Math.round(r.source[0])} km`], " southwest of where it began, ", [`${Math.round(r.source[2])} km`], " long, ", [`${Math.round(r.source[3])} km`], " wide, slip ", [`${num(r.slip, 1)} m`], ", magnitude ", [num(r.magnitude, 1)], "."); }; show();
}

// ---- recorders that no run was compared with
function ahead(box, alt) {
  const grid = make("div", box, "row keep"); grid.style.gridTemplateColumns = "repeat(auto-fit, minmax(min(100%, 10.5rem), 1fr))";
  for (const r of DATA.ahead) { const c = make("div", grid); make("b", c, "", `${r.name}, ${r.where}`); plot(c, alt, (W) => { const top = Math.max(...r.measured, ...r.runs.flat()) * 1.12, low = Math.min(...r.measured, ...r.runs.flat()) * 1.12, end = r.start + (r.measured.length - 1) * r.step, F = frame(W, 140, [r.start, end], [low, top], { left: 24, yticks: [-4, -2, 0, 2, 4, 6], xticks: range(3, 9, 0.5).filter((v) => v >= r.start && v <= end - 0.05).map((v) => [v, `${v} h`]), x: " ", y: "cm" }), xs = r.measured.map((_, i) => F.X(r.start + i * r.step)); return [140, F.s + r.runs.slice(1).map((q) => line(path(xs, q.map(F.Y)), "f1", 0.8, 'opacity="0.55"')).join("") + line(path(xs, r.measured.map(F.Y)), "ink", 1.4) + line(path(xs, r.runs[0].map(F.Y)), "f1", 2.2)]; }).redraw(); }
  key(box, [["ink", "measured"], ["f1", "forecast (thin: without one of the recorders)"]]);
}

const FIGURES = { film, waves, trench, plane, race, answer, ahead };
