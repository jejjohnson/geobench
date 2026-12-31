// ---- storm surge on the coast of Texas and Louisiana: level in m, places in km along the coast from the southwest
const COAST = DATA.points, KM = COAST.map((_, i) => (i + 0.5) * DATA.step), TOWNS = [[61, "Corpus Christi"], [332, "Galveston"], [494, "Cameron"], [657, "Marsh Island"]], NONE = -128;
const FILM = Object.fromEntries(Object.entries(DATA.film).map(([k, f]) => [k, { rows: f.size[0], columns: f.size[1], level: unpack(f.level, Int8Array) }]));
const LAND = () => (dark() ? [70, 74, 80] : [222, 218, 208]), stops = (R) => (u) => { const x = clamp(u, 0, 1) * (R.length - 1), k = Math.min(R.length - 2, Math.floor(x)); return mix(R[k], R[k + 1], x - k); };
const water = stops([[42, 120, 214], [238, 241, 244], [250, 190, 90], [214, 70, 40], [90, 16, 40]]), level = (v) => water(v < 0 ? 0.25 * (1 + v / 1.5) : 0.25 + (0.75 * v) / 5);
const shore = (W, top, H = 210) => frame(W, H, [0, KM[KM.length - 1]], [0, top], { left: 28, top: 26, digits: 0, yticks: range(0, top, top > 6 ? 2 : 1), xticks: TOWNS.filter((_, i) => W > 520 || i !== 3), x: "along the coast, from southwest to east", y: "highest water level, m" });
const matern = (d) => { const a = Math.sqrt(5) * d; return (1 + a + (a * a) / 3) * Math.exp(-a); };
const lower = (L, b) => { const x = b.slice(); for (let i = 0; i < x.length; i++) { for (let j = 0; j < i; j++) x[i] -= L[i][j] * x[j]; x[i] /= L[i][i]; } return x; };

// ---- one storm, in both simulators (computed before)
function film(box, alt) {
  let which = "fine", out = null; const s = slider(make("div", box, "tools"), "Hour", 0, DATA.hours.length - 1, 1, 18, (k) => { const h = DATA.hours[k]; return Math.abs(h) < 0.05 ? "of the landfall" : `${num(Math.abs(h), 0)} ${h < 0 ? "before" : "after"} the landfall`; });
  const map = plot(make("div", box), alt, (W) => { const w = Math.min(W, 720), h = (w * DATA.km[1]) / DATA.km[0], f = FILM[which], n = f.rows * f.columns, z = w / DATA.km[0]; return [h + 4, picture(0, 0, w, h, f.columns, f.rows, (i, j) => { const v = f.level[s.value * n + (f.rows - 1 - j) * f.columns + i]; return v === NONE ? LAND() : level(v / 20); }) + COAST.filter((_, i) => i % 3 === 0).map(([x, y]) => `<circle cx="${x * z}" cy="${h - y * z}" r="1.8" fill="var(--ink)"/>`).join("") + TOWNS.slice(0, 3).map(([k, w0]) => { const p = COAST[Math.round(k / DATA.step - 0.5)]; return w0 === "Corpus Christi" ? text(p[0] * z + 8, h - p[1] * z + 4, w0, "start", "ink") : text(p[0] * z - 6, h - p[1] * z - 10, w0, w0 === "Cameron" ? "start" : "end", "ink"); }).join("")]; }); repaint(map);
  legend(box, "1.5 m below normal", "5 m above", (u) => level(-1.5 + 6.5 * u));
  const curve = plot(make("div", box), alt, (W) => { const F = shore(W, 5); return [210, F.s + ["coarse", "fine"].map((k) => line(path(KM.map(F.X), DATA.peak[k].map(F.Y)), k === "fine" ? "f4" : "f1", k === which ? 3 : 1.6)).join("")]; });
  key(box, [["f4", `cells of ${DATA.cells.fine} km`], ["f1", `cells of ${DATA.cells.coarse} km`]]);
  const go = choose(box, [["fine", `Fine, ${DATA.cells.fine} km`], ["coarse", `Coarse, ${DATA.cells.coarse} km`]], which, (k) => { which = k; draw(); }); out = quiet(box);
  let timer = null; const g = box.querySelector(".group"), run = button(g, "Play", () => { if (timer) return stop(); run.textContent = "Stop"; timer = setInterval(() => { s.value = (s.value + 1) % DATA.hours.length; draw(); }, 260); }), stop = () => { clearInterval(timer); timer = null; run.textContent = "Play"; };
  function draw() { map.redraw(); curve.redraw(); if (out) say(out, "The map shows the ", [which], " run, which took ", [`${num(DATA.seconds[which === "fine" ? 0 : 1], which === "fine" ? 0 : 2)} s`], ". The curves below are the highest level at each place, for both runs."); }
  s.input.oninput = () => { stop(); s.put(); draw(); }; go();
}

// ---- a storm of the reader (live): eight latent GPs with one matrix, mixed into sixty points
function storm(box, alt) {
  const M = DATA.storm, noise = M.noise ** 2, k = (a, b) => matern(Math.hypot(...a.map((v, d) => (v - b[d]) / M.length[d])));
  const solved = M.size.map((s, q) => { const L = cholesky(M.at.map((a, i) => M.at.map((b, j) => s * s * k(a, b) + (i === j ? noise : 0)))); return { L, w: lower(L, M.latent.map((t) => t[q])) }; });
  const tools = make("div", box, "tools"), S = [["Landfall at", 332, 5, (v) => `${num(v, 0)} km`], ["Pressure drop", 65, 1, (v) => `${num(v, 0)} hPa`], ["Radius", 40, 1, (v) => `${num(v, 0)} km`], ["Speed", 5.5, 0.1, (v) => `${num(v, 1)} m/s`]].map(([w, v, step, show], d) => slider(tools, w, M.least[d], M.most[d], step, v, show));
  const p = plot(make("div", box), alt, (W) => {
    const at = S.map((s, d) => (s.value - M.least[d]) / (M.most[d] - M.least[d])), across = M.at.map((a) => k(a, at)), t = solved.map(({ L, w }, q) => { const s2 = M.size[q] ** 2, h = lower(L, across.map((v) => s2 * v)); return [h.reduce((s, v, i) => s + v * w[i], 0), Math.max(0, s2 - h.reduce((s, v) => s + v * v, 0))]; });
    const mean = M.middle.map((m, i) => m + t.reduce((s, [v], q) => s + v * M.mixing[i][q], 0)), sd = M.middle.map((_, i) => Math.sqrt(noise + t.reduce((s, [, v], q) => s + v * M.mixing[i][q] ** 2, 0)));
    const F = shore(W, 8, 260), cut = (v) => F.Y(clamp(v, 0, 8)), x = F.X(S[0].value), top = mean.indexOf(Math.max(...mean));
    if (out) say(out, "Highest at ", [`${num(KM[top], 0)} km`], ": ", [`${num(mean[top], 1)} ± ${num(2 * sd[top], 1)} m`], `. That is ${num(Math.abs(KM[top] - S[0].value), 0)} km to the ${KM[top] >= S[0].value ? "right" : "left"} of the landfall (dashed).`);
    return [260, F.s + `<line x1="${x}" x2="${x}" y1="${F.T}" y2="${260 - F.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + fill(area(KM.map(F.X), mean.map((v, i) => cut(v - 2 * sd[i])), mean.map((v, i) => cut(v + 2 * sd[i]))), "f4", 0.25) + line(path(KM.map(F.X), mean.map(cut)), "f4", 2.4)];
  });
  const out = quiet(box); S.forEach((s) => (s.input.oninput = () => { s.put(); p.redraw(); })); p.redraw();
}

// ---- how many functions the coast needs (fitted)
function latent(box, alt) {
  const R = DATA.latent, colours = ["f1", "f4", "f3", "f2", "ink"], C = [...new Set(R.rows.map((r) => r.count))]; let n = 3;
  const two = halves(box, ["The first shapes along the coast", "Error on 56 new storms"]);
  const a = plot(two[0], alt, (W) => { const F = frame(W, 250, [0, KM[KM.length - 1]], [-0.35, 0.45], { left: 10, yticks: [0], xticks: TOWNS.slice(0, 3), x: " ", y: " " }); return [250, F.s + range(0, Math.min(n, 5) - 1, 1).map((q) => line(path(KM.map(F.X), R.shapes.map((r) => F.Y(r[q]))), colours[q])).join("")]; });
  const b = plot(two[1], alt, (W) => { const F = frame(W, 250, [0.5, 14.5], [0, 0.75], { left: 30, digits: 1, yticks: [0, 0.2, 0.4, 0.6], xticks: [1, 3, 5, 8, 14].map((v) => [v, v]), x: "number of latent functions", y: "typical error, m" }), curve = (same, c) => { const r = R.rows.filter((q) => q.same === same); return line(path(r.map((q) => F.X(q.count)), r.map((q) => F.Y(q.rmse))), c) + r.map((q) => dot(F.X(q.count), F.Y(q.rmse), c, q.count === n ? 6 : 3.2)).join(""); }; return [250, F.s + `<line x1="${F.X(0.5)}" x2="${F.X(14.5)}" y1="${F.Y(R.alone)}" y2="${F.Y(R.alone)}" stroke="var(--muted)" stroke-dasharray="4 3"/>` + curve(false, "f1") + curve(true, "f4")]; });
  key(two[1], [["f4", "one kernel for all (ICM)"], ["f1", "a kernel for each (LMC)"], ["muted", "60 separate GPs"]]);
  const s = slider(make("div", box, "tools"), "Latent functions", 0, C.length - 1, 1, C.indexOf(n), (k) => `${C[k]}`), out = quiet(box);
  const draw = () => { n = C[s.value]; s.put(); a.redraw(); b.redraw(); const e = (same) => R.rows.find((r) => r.count === n && r.same === same).rmse; say(out, [`${n}`], n === 1 ? " function holds " : " functions hold ", [`${num(100 * R.kept[n], 1)} %`], " of the variance of the runs. On new storms the error is ", [`${num(100 * e(true), 0)} cm`], " with one kernel, and ", [`${num(100 * e(false), 0)} cm`], ` with one for each.${n > 5 ? " The picture shows the first five." : ""}`); };
  s.input.oninput = draw; draw();
}

// ---- one point, one storm that moves along the coast (live)
function slice(box, alt) {
  const D = DATA.slice, c = D.coarse, all = D.fine; let n = 5, way = "both", out = null;
  const pick = () => range(0, n - 1, 1).map((i) => all[Math.round((i * (all.length - 1)) / (n - 1))]), xs = range(180, 520, 4);
  const tools = make("div", box, "tools"), runs = slider(tools, "Fine runs", 2, 12, 1, n, (v) => `${v}`), ratio = slider(tools, "Ratio ρ", 0, 1.5, 0.01, D.ratio, (v) => num(v, 2));
  const p = plot(make("div", box), alt, (W) => {
    const F = frame(W, 290, [180, 520], [-0.8, 5.4], { left: 28, digits: 0, yticks: [0, 1, 2, 3, 4, 5], xticks: [200, 300, 400, 500].map((v) => [v, v]), x: "place of the landfall, km along the coast", y: "highest level at High Island, m" }), few = pick(), rho = ratio.value;
    const Z = (v) => (v - D.middle) / D.spread, both = way === "both", R = both ? [...c.map(([x, v]) => [x, Z(v), 0]), ...few.map(([x, v]) => [x, Z(v), 1])] : few.map(([x, v]) => [x, Z(v), 1]);
    const k = both ? (x, f, y, g) => (f ? rho : 1) * (g ? rho : 1) * D.size ** 2 * matern(Math.abs(x - y) / D.length) + (f && g ? D.rest_size ** 2 * matern(Math.abs(x - y) / D.rest_length) : 0) : (x, f, y) => D.alone.size ** 2 * matern(Math.abs(x - y) / D.alone.length), shift = (f) => (both ? (f ? rho * D.shift[0] + D.shift[1] : D.shift[0]) : D.alone.shift);
    const L = cholesky(R.map(([x, , f], i) => R.map(([y, , g], j) => k(x, f, y, g) + (i === j ? D.noise ** 2 + 1e-6 : 0)))), w = lower(L, R.map(([, v, f]) => v - shift(f))), mean = [], sd = [];
    for (const x of xs) { const h = lower(L, R.map(([y, , g]) => k(x, 1, y, g))); mean.push(D.middle + D.spread * (shift(1) + h.reduce((s, v, i) => s + v * w[i], 0))); sd.push(D.spread * Math.sqrt(Math.max(0, k(x, 1, x, 1) - h.reduce((s, v) => s + v * v, 0)))); }
    const at = (x) => { const i = clamp((x - 180) / 4, 0, xs.length - 1.001), j = Math.floor(i); return mean[j] + (i - j) * (mean[j + 1] - mean[j]); }, off = Math.sqrt(all.reduce((s, [x, v]) => s + (v - at(x)) ** 2, 0) / all.length), cut = (v) => F.Y(clamp(v, -0.8, 5.4));
    if (out) say(out, "Typical error against all fine runs (small dots): ", [`${num(100 * off, 0)} cm`], both ? `, from ${n} fine runs and ${c.length} coarse ones.` : `, from ${n} fine runs alone.`);
    return [290, F.s + (both ? c.map(([x, v]) => dot(F.X(x), F.Y(v), "f1", 2.6)).join("") : "") + fill(area(xs.map(F.X), mean.map((v, i) => cut(v - 2 * sd[i])), mean.map((v, i) => cut(v + 2 * sd[i]))), "f4", 0.25) + line(path(xs.map(F.X), mean.map(cut)), "f4", 2.4) + all.map(([x, v]) => dot(F.X(x), F.Y(v), "muted", 2)).join("") + few.map(([x, v]) => dot(F.X(x), F.Y(v), "ink", 5)).join("")];
  });
  key(box, [["ink", "fine runs", "dot"], ["f1", "coarse runs", "dot"], ["f4", "the GP for the fine level", "band"]]);
  const go = choose(box, [["both", "With the coarse runs"], ["alone", "Fine runs alone"]], way, (v) => { way = v; p.redraw(); }); out = quiet(box); runs.input.oninput = () => { n = runs.value; runs.put(); p.redraw(); }; ratio.input.oninput = () => { ratio.put(); p.redraw(); }; go();
}

// ---- the same computing time in two ways (measured)
function budget(box, alt) {
  const R = DATA.budget.rows, lx = (v) => Math.log2(v), p = plot(make("div", box), alt, (W) => { const F = frame(W, 290, [lx(5), lx(56)], [lx(0.05), lx(0.95)], { left: 40, yticks: [], xticks: R.map((r) => [lx(r.budget), r.budget]), x: "computing time, in fine runs", y: "typical error, m" }); let s = F.s; for (const v of [0.06, 0.12, 0.25, 0.5]) s += `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(lx(v))}" y2="${F.Y(lx(v))}" stroke="var(--rule)"/>` + text(F.L - 6, F.Y(lx(v)) + 4, num(v, 2), "end"); s += `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(lx(DATA.budget.raw))}" y2="${F.Y(lx(DATA.budget.raw))}" stroke="var(--muted)" stroke-dasharray="4 3"/>`; for (const [k, c] of [["fine", "f1"], ["both", "f4"], ["there", "f3"]]) s += line(path(R.map((r) => F.X(lx(r.budget))), R.map((r) => F.Y(lx(r[k])))), c, 2.4) + R.map((r) => dot(F.X(lx(r.budget)), F.Y(lx(r[k])), c, 4)).join(""); return [290, s]; });
  key(box, [["f1", "fine runs only"], ["f4", `two fine runs less, ${DATA.budget.many} coarse runs more`], ["f3", "the same, and a coarse run of the new storm"], ["muted", "the coarse run itself"]]); return p;
}

const FIGURES = { film, storm, latent, slice, budget };
