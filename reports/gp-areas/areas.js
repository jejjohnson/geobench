// ---- the seas of `data/seas.json`, and the days with a buoy. The colours of a map and the row of choices are the Kuroshio's
const SEAS = DATA.seas, N = DATA.days.length, DAYS = DATA.days, PART = DATA.part, LINKS = DATA.links, NEAR = SEAS.map(() => []);
for (const [i, j] of LINKS) { NEAR[i].push(j); NEAR[j].push(i); }
const PARTS = Math.max(...PART) + 1, grid = (n, f) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => f(i, j)));
const names = (list) => list.map((j) => SEAS[j].name).join(", ");

// small dense matrices: 98 x 98 is quick enough to do while you drag
function inverse(A) {
  const n = A.length, M = A.map((r, i) => Float64Array.from([...r, ...r.map((_, j) => +(i === j))]));
  for (let k = 0; k < n; k++) { const p = M[k][k]; for (let j = 0; j < 2 * n; j++) M[k][j] /= p; for (let i = 0; i < n; i++) if (i !== k && M[i][k]) { const f = M[i][k]; for (let j = 0; j < 2 * n; j++) M[i][j] -= f * M[k][j]; } }
  return M.map((r) => Array.from(r.slice(n)));   // no pivoting: every matrix here is positive definite
}
const touch = new Set(LINKS.flatMap(([i, j]) => [i * N + j, j * N + i]));
const carQ = (rho) => grid(N, (i, j) => (i === j ? NEAR[i].length : touch.has(i * N + j) ? -rho : 0));
const kept = {}, correlation = (rho) => (kept[rho] ??= (() => { const S = inverse(carQ(rho)), d = S.map((r, i) => Math.sqrt(r[i])); return S.map((r, i) => r.map((v, j) => v / d[i] / d[j])); })());
let ready; const scaled = () => (ready ??= (() => {   // the covariance of u*: sum to zero in each part, typical variance 1
  const size = Array(PARTS).fill(0); PART.forEach((c) => size[c]++);
  const J = (i, j) => (PART[i] === PART[j] ? 1 / size[PART[i]] : 0), Q = carQ(1), S = inverse(grid(N, (i, j) => Q[i][j] + J(i, j))).map((r, i) => r.map((v, j) => v - J(i, j)));
  const log = Array(PARTS).fill(0); S.forEach((r, i) => (log[PART[i]] += Math.log(r[i]) / size[PART[i]]));
  return S.map((r, i) => r.map((v) => v / Math.exp(log[PART[i]])));
})());
let half; function draws(seed) { half ??= cholesky(scaled().map((r, i) => r.map((v, j) => v + (i === j ? 1e-9 : 0)))); const drawn = (k) => Array.from({ length: N }, normals(k)), z = drawn(seed + 1000); return { v: drawn(seed), u: half.map((r) => r.reduce((s, l, j) => s + l * z[j], 0)) }; }

// ---- a map; `colour(i)` gives a CSS colour for sea i, or null for "nothing to show"
const VIEWS = { world: ["World", -30, 330, -57, 73], asia: ["Asia and Australia", 32, 185, -46, 62], europe: ["Europe", -17, 43, 29, 69], america: ["North America", 175, 305, 5, 66] };
function atlas(box, alt, colour, o = {}) {
  let view = box.clientWidth < 520 ? o.phone || "asia" : "world", pick = o.pick ?? -1, links = !!o.links; const c = make("canvas", box); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;touch-action:pan-y;cursor:pointer";
  const scale = () => { const [, w, e, s, n] = VIEWS[view], W = c.clientWidth, k = W / (e - w), q = view === "world" ? k * 1.15 : k / Math.cos(((s + n) / 2) * Math.PI / 180); return { W, H: (n - s) * q, at: (x, y) => [(x - w) * k, (n - y) * q] }; };
  const trace = (rings, m) => { const p = new Path2D(); for (const r of rings) { for (let i = 0; i < r.length; i += 2) p[i ? "lineTo" : "moveTo"](...m.at(r[i] / 10, r[i + 1] / 10)); p.closePath(); } return p; };
  let shapes = [];
  function draw() {
    const m = scale(), q = window.devicePixelRatio || 1; if (!m.W) return; c.style.height = m.H + "px"; c.width = m.W * q; c.height = m.H * q; const g = c.getContext("2d"); g.setTransform(q, 0, 0, q, 0, 0);
    shapes = SEAS.map((s) => trace(s.r, m)); g.lineJoin = "round";
    SEAS.forEach((s, i) => { const f = i < N ? colour(i) : null; g.fillStyle = f || ink("panel"); g.fill(shapes[i]); g.strokeStyle = i < N ? ink("muted") : ink("rule"); g.lineWidth = i < N ? 0.7 : 0.5; g.stroke(shapes[i]); });
    const land = trace(DATA.land, m); g.fillStyle = ink("rule"); g.fill(land);
    if (links) { g.strokeStyle = ink("ink"); g.lineWidth = 1.2; g.beginPath(); for (const [i, j] of LINKS) { g.moveTo(...m.at(...SEAS[i].at)); g.lineTo(...m.at(...SEAS[j].at)); } g.stroke(); for (let i = 0; i < N; i++) spot(g, ...m.at(...SEAS[i].at), view === "world" ? 1.9 : 3, ink("ink"), ink("paper"), 0.8); }
    if (pick >= 0) { g.strokeStyle = ink("ink"); g.lineWidth = 2.4; g.stroke(shapes[pick]); }
    g.strokeStyle = ink("rule"); g.lineWidth = 1; g.strokeRect(0.5, 0.5, m.W - 1, m.H - 1);
  }
  new ResizeObserver(draw).observe(c); themed(draw);
  c.addEventListener("click", (e) => { const g = c.getContext("2d"), q = window.devicePixelRatio || 1, [x, y] = at(c, e); let i = -1; SEAS.forEach((s, k) => { if (g.isPointInPath(shapes[k], x * q, y * q)) i = k; }); if (i >= 0) { if (i < N) pick = i; draw(); o.tap?.(i); } });
  const views = choose(box, Object.entries(VIEWS).map(([k, v]) => [k, v[0]]), view, (k) => { view = k; draw(); }); views();
  return { draw, get pick() { return pick; }, set links(v) { links = v; draw(); } };
}
const blend = (a, b, t) => { const p = rgb(a), q = rgb(b); return css(p.map((v, i) => v + (q[i] - v) * t)); };
function ramp(box, low, high, colour) {   // a bar of colours with its two ends
  const row = make("div", box, "say"); make("span", row, "", low); const c = make("canvas", row); make("span", row, "", high); c.width = 120; c.height = 8; c.style.cssText = "display:inline-block;width:120px;height:10px;vertical-align:-1px;margin:0 6px;border:1px solid var(--rule)";
  const draw = () => { const g = c.getContext("2d"); for (let i = 0; i < 120; i++) { g.fillStyle = colour(i / 119); g.fillRect(i, 0, 1, 8); } }; draw(); themed(draw);
}
const switcher = (row, words, on, act) => { const b = button(row, words, () => { on = !on; b.setAttribute("aria-pressed", on); act(on); }); b.setAttribute("aria-pressed", on); return b; };
const plural = (n, w) => `${count(n)} ${w}${n === 1 ? "" : "s"}`;

// ---- what we have
const often = (d) => (d ? blend("paper", "f4", 0.18 + 0.82 * Math.log(d) / Math.log(366)) : null);
function start(box, alt) {
  const m = atlas(make("div", box), alt, (i) => often(DAYS[i]), { tap: (i) => tell(i) });
  const row = spaced(box); switcher(row, "Who touches whom", false, (v) => (m.links = v));
  ramp(box, "1 day", "366 days with a buoy", (t) => blend("paper", "f4", 0.18 + 0.82 * t));
  const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = (i) => (i >= N ? say(out, [SEAS[i].name], " touches no other sea, only the open ocean, so we leave it out.") : say(out, [SEAS[i].name], ": ", [plural(DAYS[i], "day")], ` with a buoy. It touches ${names(NEAR[i])}.`));
  say(out, "Grey seas had ", ["no buoy at all"], ". Tap a sea to see its number and its neighbours.");
}

// ---- the matrix that we write down, and the one that it means
function matrix(box, alt) {
  const row = make("div", box, "row"), panels = ["Precision: what we store", "Correlation: what it means"].map((w, k) => { const d = make("div", row); make("b", d, "", w); const c = make("canvas", d); c.setAttribute("role", "img"); c.setAttribute("aria-label", k ? "The correlations: one full block for each part of the map" : alt); c.style.cssText = "display:block;width:100%;max-width:400px"; return c; });
  const Q = carQ(0.99), S = correlation(0.99), paint = (c, f) => { const W = Math.min(400, c.parentNode.clientWidth), q = window.devicePixelRatio || 1; if (!W) return; c.style.height = W + "px"; c.width = c.height = W * q; const g = c.getContext("2d"), s = (W * q) / N; g.fillStyle = ink("paper"); g.fillRect(0, 0, W * q, W * q); for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const k = f(i, j); if (k) { g.fillStyle = k; g.fillRect(Math.floor(j * s), Math.floor(i * s), Math.ceil(s), Math.ceil(s)); } } g.strokeStyle = ink("rule"); g.lineWidth = q; g.strokeRect(0, 0, W * q, W * q); };
  const draw = () => { const a = ink("ink"), b = ink("f4"); paint(panels[0], (i, j) => (i === j ? a : Q[i][j] ? b : null)); const shades = Array.from({ length: 21 }, (_, t) => blend("paper", "f1", t / 20)); paint(panels[1], (i, j) => (Math.abs(S[i][j]) > 1e-9 ? shades[Math.max(1, Math.round(S[i][j] * 20))] : null)); };
  new ResizeObserver(draw).observe(row); themed(draw); key(box, [["ink", "a sea with itself", "dot"], ["f4", "two seas that touch", "dot"], ["f1", "correlated (darker is stronger)", "dot"]]);
}

// ---- what rho does
function car(box, alt) {
  const R = [0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999], first = SEAS.findIndex((s) => s.name === "South China Sea"); let m;
  const tools = make("div", box, "tools"), s = slider(tools, "ρ =", 0, R.length - 1, 1, 3, (k) => String(R[k])), C = () => correlation(R[s.value]);
  m = atlas(make("div", box), alt, (i) => { const v = C()[m?.pick ?? first][i]; return blend("paper", "f1", clamp(v, 0, 1)); }, { pick: first, tap: () => go() });
  ramp(box, "0", "1, correlation with the outlined sea", (t) => blend("paper", "f1", t)); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const go = () => { s.put(); m.draw(); const i = m.pick, r = C(), all = LINKS.reduce((a, [p, q]) => a + r[p][q], 0) / LINKS.length; say(out, [SEAS[i].name], ": correlation ", [num(NEAR[i].reduce((a, j) => a + r[i][j], 0) / NEAR[i].length, 2)], ` with the seas that it touches (${names(NEAR[i])}), on average. Over all links on the map: `, [num(all, 2)], ". Tap another sea."); };
  s.input.oninput = go; go();
}

// ---- draws of BYM2
function mix(box, alt) {
  let seed = 4, d = draws(seed); const tools = make("div", box, "tools"), s = slider(tools, "Shared with the neighbours, φ =", 0, 1, 0.1, 0.8, (v) => num(v, 1)), p = () => palette();
  const m = atlas(make("div", box), alt, (i) => css(p()((Math.sqrt(1 - s.value) * d.v[i] + Math.sqrt(s.value) * d.u[i]) / 2.5)), { tap: () => {} });
  const row = spaced(box); button(row, "Another draw", () => { d = draws(++seed); go(); }); ramp(box, "−2.5 σ", "+2.5 σ", (t) => css(p()(2 * t - 1))); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const go = () => { s.put(); m.draw(); say(out, ...(s.value === 0 ? ["Every sea has ", ["its own value"], ". The map plays no role."] : s.value === 1 ? [["Only neighbours"], ". This is the intrinsic field: smooth, and it sums to zero in each of the ten parts."] : [[`${num(100 * s.value, 0)} %`], " of the variance is shared with the neighbours, and the rest belongs to each sea alone."])); };
  s.input.oninput = go; go();
}

// ---- one sea through 2016: what the satellite saw, and the days on which we had a buoy
const YEAR = 366, HOT = unpack(DATA.days_hot, Uint8Array), READ = unpack(DATA.days_read, Uint8Array), F = DATA.fits;
const percent = (v) => `${num(100 * v, 0)} %`;
const month = (d) => new Date(Date.UTC(2016, 0, 1 + d)).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
function rows(box, alt) {
  const shown = ["Golfe du Lion", "Irish Sea", "Gulf of Sidra", "North Sea", "Mediterranean Sea", "Gulf of Alaska"].map((n) => SEAS.findIndex((s) => s.name === n)); let sea = shown[0], picture, f;
  const go = choose(box, shown.map((i) => [i, SEAS[i].name]), sea, (i) => { sea = i; picture?.redraw(); tell(); }), days = range(0, YEAR - 1, 1);
  picture = plot(make("div", box), alt, (W) => {
    f = frame(W, 230, [0, YEAR], [0, 100], { yticks: [0, 25, 50, 75, 100], xticks: (W < 520 ? [0, 91, 182, 274] : [0, 60, 121, 182, 244, 305]).map((d) => [d + 12, month(d).split(" ")[1]]), x: " ", y: "% of the sea that is hot", top: 24, left: 40, bottom: 46 });
    const hot = (k) => HOT[sea * YEAR + k], read = (k) => READ[sea * YEAR + k];
    return [230, f.s + `<path d="${area(days.map((k) => f.X(k + 0.5)), days.map(() => f.Y(0)), days.map((k) => f.Y(hot(k))))}" fill="var(--f1)" opacity="0.35"/>` + days.filter(read).map((k) => `<rect x="${f.X(k).toFixed(1)}" y="${read(k) === 2 ? 210 : 220}" width="${Math.max(1.2, f.X(1) - f.X(0)).toFixed(1)}" height="8" fill="var(--${read(k) === 2 ? "f1" : "f4"})"/>`).join("")];
  });
  key(box, [["f1", "share of the sea that was hot (satellite)", "band"], ["f1", "the buoy says hot", "dot"], ["f4", "the buoy says not hot", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  function tell(d) {
    if (d !== undefined) { const r = READ[sea * YEAR + d]; return say(out, [month(d)], `: ${HOT[sea * YEAR + d]} % of the sea was hot, and ${r ? `our buoy said ${r === 2 ? "hot" : "not hot"}` : "we had no buoy"}.`); }
    say(out, [SEAS[sea].name], `: we had a buoy on ${plural(F.all.days[sea], "day")}, and ${F.all.hot[sea]} of them were hot, so `, [percent(F.all.hot[sea] / F.all.days[sea])], ". For the whole year and the whole sea, the satellite says ", [percent(F.satellite[sea])], ".");
  }
  hover(picture.svg, (x) => { const k = Math.floor(((x - f.X(0)) / (f.X(YEAR) - f.X(0))) * YEAR); tell(k >= 0 && k < YEAR ? k : undefined); }, () => tell()); go();
}

// ---- before and after
const RECORDS = [["all", "Every day"], ["tenth", `Every ${DATA.apart}th day`]];
function shrink(box, alt) {
  let record = "all", near = -1, f, picture; const seen = range(0, N - 1, 1).filter((i) => DAYS[i]);
  const like = seen.map((i) => seen.filter((j) => DAYS[j] === DAYS[i])), aside = Object.fromEntries(seen.map((i, k) => [i, like[k].indexOf(i) - (like[k].length - 1) / 2]));   // seas with the same number of days stand side by side
  const X = (i) => f.X(Math.log10(DAYS[i])) + 7 * aside[i], go = choose(box, RECORDS, record, (k) => { record = k; near = -1; picture?.redraw(); tell(); });
  picture = plot(make("div", box), alt, (W) => {
    f = frame(W, 330, [-0.1, Math.log10(560)], [0, 1], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: [1, 3, 10, 30, 100, 300].map((v) => [Math.log10(v), v]), x: "days with a buoy in 2016", y: "share of hot days", top: 24, left: 40 }); const R = F[record];
    return [330, f.s + seen.map((i) => { const x = X(i).toFixed(1); return `<g opacity="${near < 0 || near === i ? 1 : 0.18}"><line x1="${x}" x2="${x}" y1="${f.Y(R.low[i])}" y2="${f.Y(R.high[i])}" stroke="var(--f1)" stroke-width="3" opacity="0.35"/>` + (R.days[i] ? dot(+x, f.Y(R.hot[i] / R.days[i]), "f4", 3.2) : "") + dot(+x, f.Y(R.mean[i]), "f1", 3.2) + `<circle cx="${x}" cy="${f.Y(F.satellite[i])}" r="3" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.5"/></g>`; }).join("")];
  });
  key(box, [["f4", "counted", "dot"], ["f1", "BYM2, with its 95 % range", "dot"], ["ink", "satellite (hollow)", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  function tell() {
    const R = F[record], i = near;
    if (i < 0) return say(out, "The satellite is inside the range in ", [`${seen.filter((k) => F.satellite[k] >= R.low[k] && F.satellite[k] <= R.high[k]).length} of ${seen.length}`], " seas with a buoy. Point at a sea to read it.");
    say(out, [SEAS[i].name], `: ${R.days[i] ? `${R.hot[i]} of ${plural(R.days[i], "day")} hot` : "no day is left"}. The model says `, [percent(R.mean[i])], `, from ${percent(R.low[i])} to ${percent(R.high[i])}, and the satellite `, [percent(F.satellite[i])], ".");
  }
  const set = (i) => { if (i !== near) { near = i; picture.redraw(); tell(); } }; hover(picture.svg, (x) => set(seen.reduce((a, b) => (Math.abs(X(b) - x) < Math.abs(X(a) - x) ? b : a))), () => set(-1)); go();
}

// ---- the answer on the map
function maps(box, alt) {
  const R = F.tenth, share = (v) => blend("paper", "f1", clamp(v / 0.7, 0, 1)), wide = (v) => blend("paper", "f2", clamp(v / 0.8, 0, 1)); let what = "raw", m;
  const of = { raw: (i) => (R.days[i] ? share(R.hot[i] / R.days[i]) : null), fit: (i) => share(R.mean[i]), sd: (i) => wide(R.high[i] - R.low[i]), truth: (i) => share(F.satellite[i]) };
  m = atlas(make("div", box), alt, (i) => of[what](i), { tap: (i) => tell(i) });
  const go = choose(box, [["raw", "Counted"], ["fit", "BYM2"], ["sd", "Width of its range"], ["truth", "Satellite"]], what, (k) => { what = k; m.draw(); });
  ramp(box, "0", "70 % of the days or more", (t) => blend("paper", "f1", t)); ramp(box, "0", "80 points between the ends of the range", (t) => blend("paper", "f2", t));
  const out = make("div", box, "say"); out.style.minHeight = "4.2em"; say(out, "Every tenth day. Grey seas have ", ["no count"], ". Tap a sea to read it.");
  const tell = (i) => (i >= N ? say(out, [SEAS[i].name], " touches no other sea, so we leave it out.") : say(out, [SEAS[i].name], `: counted ${R.days[i] ? `${R.hot[i]} of ${plural(R.days[i], "day")}` : "nothing"}. The model says `, [percent(R.mean[i])], `, from ${percent(R.low[i])} to ${percent(R.high[i])}, and the satellite `, [percent(F.satellite[i])], ".")); go();
}

const FIGURES = { start, matrix, car, mix, rows, shrink, maps };
