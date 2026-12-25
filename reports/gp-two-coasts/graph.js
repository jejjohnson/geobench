// The figures of the page on two coasts: DATA is written by draw.py, the small tools come from the introduction
// ---- the sea as a graph: water cells of 25 km, joined to the cells beside them
const NX = DATA.nx, NY = DATA.ny, STEP = DATA.h, KEEP = unpack(DATA.keep, Int16Array), N = KEEP.length, LAM = unpack(DATA.lam, Float32Array), READ = unpack(DATA.y, Int16Array), PATTERNS = unpack(DATA.U, Int8Array);
const NODE = (() => { const n = new Int16Array(NX * NY).fill(-1); KEEP.forEach((c, i) => (n[c] = i)); return n; })();
const col = (i) => KEEP[i] % NX, row = (i) => Math.floor(KEEP[i] / NX), nodeAt = (c, r) => (c < 0 || r < 0 || c >= NX || r >= NY ? -1 : NODE[r * NX + c]);
const BESIDE = Array.from({ length: N }, (_, i) => [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([a, b]) => nodeAt(col(i) + a, row(i) + b)).filter((j) => j >= 0));
const mix = (a, b, t) => a.map((v, k) => Math.round(v + (b[k] - v) * clamp(t, 0, 1)));
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), Math.abs(t));   // −1 blue, 0 paper, 1 orange
function scale(parent, low, high, colour) { const g = make("div", parent, "line"); g.style.cssText = "display:flex;gap:0.5rem;align-items:center;margin:0.3rem 0"; make("span", g, "", low); const c = make("span", g); c.style.cssText = "flex:0 1 9rem;height:9px;border-radius:2px"; const paint = () => (c.style.background = `linear-gradient(90deg, ${range(0, 10, 1).map((k) => `rgb(${colour(k / 10)})`).join(",")})`); paint(); onTheme(paint); make("span", g, "", high); }
const onTheme = (act) => new MutationObserver(act).observe(document.documentElement, { attributeFilter: ["class", "data-theme"] });
// a map on a canvas; `colour(i)` gives node i its [r, g, b], or null for no value
function seaMap(parent, alt, colour, o = {}) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const q = W / NX, H = q * NY, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d);
    const land = mix(rgb("paper"), rgb("muted"), 0.42), none = mix(rgb("paper"), rgb("muted"), 0.1); g.fillStyle = `rgb(${land})`; g.fillRect(0, 0, W, H);
    if (o.pixels && o.pixels()) drawPixels(g, W, H, land, none);
    else for (let i = 0; i < N; i++) { g.fillStyle = `rgb(${colour(i) || none})`; g.fillRect(col(i) * q, H - (row(i) + 1) * q, q + 0.4, q + 0.4); }
    g.fillStyle = ink("ink"); g.font = `${W < 330 ? 11 : 12}px ui-sans-serif, system-ui, sans-serif`; g.textAlign = "center";
    if (W > 220) g.fillText("Mexico", W * 0.85, H * 0.2); if (W > 220) { g.save(); g.translate(W * 0.40, H * 0.43); g.rotate(0.93); g.fillText("Baja California", 0, 4); g.restore(); }
    g.fillRect(W - 8 * q - 8, H - 12, 8 * q, 2); g.fillText("200 km", W - 4 * q - 8, H - 17);
    if (o.mark) { const i = o.mark(); g.strokeStyle = ink("ink"); g.lineWidth = 2; g.beginPath(); g.arc((col(i) + 0.5) * q, H - (row(i) + 0.5) * q, Math.max(6, q), 0, 7); g.stroke(); }
    if (o.line != null) { g.strokeStyle = ink("ink"); g.setLineDash([4, 4]); g.beginPath(); g.moveTo(0, H - (o.line + 0.5) * q); g.lineTo(W, H - (o.line + 0.5) * q); g.stroke(); } };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw);
  if (o.click) { c.style.cursor = "pointer"; c.addEventListener("click", (e) => { const [x, y] = at(c, e), q = c.clientWidth / NX, i = nodeAt(Math.floor(x / q), NY - 1 - Math.floor(y / q)); if (i >= 0) o.click(i); }); }
  return { redraw };
}
const warmth = (v) => both((v - 23) / 6);
const PIXELS = unpack(DATA.px, Uint8Array);
function drawPixels(g, W, H, land, none) {   // the satellite's own pixels, north at the top
  const c = document.createElement("canvas"), w = DATA.pw, h = DATA.ph; c.width = w; c.height = h; const q = c.getContext("2d"), im = q.createImageData(w, h), look = Array.from({ length: 256 }, (_, v) => (v === 255 ? land : v === 0 ? none : warmth(14 + v / 15)));
  PIXELS.forEach((v, k) => { im.data.set(look[v], 4 * k); im.data[4 * k + 3] = 255; }); q.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(c, 0, 0, W, H);
}

// ---- what we have (real readings)
function data(box, alt) {
  let raw = true; const hold = make("div", box); hold.style.maxWidth = "32rem";
  const m = seaMap(hold, alt, (i) => (READ[i] === DATA.missing ? null : warmth(READ[i] / 100)), { pixels: () => raw });
  scale(box, "17 °C", "29 °C", (t) => both(2 * t - 1)); key(box, [["rule", "no reading (cloud, or a doubtful pixel)", "dot"], ["muted", "land", "dot"]]);
  const go = choose(box, [["raw", "The pixels, 4 km"], ["nodes", "The nodes, 25 km"]], "raw", (k) => { raw = k === "raw"; m.redraw(); say(out, ...(raw ? [[count(DATA.facts.seen)], " pixels with a good reading, ", [`${num((100 * DATA.facts.seen) / DATA.facts.water, 0)} %`], " of the water in the box."] : [[count(N)], " nodes and ", [count(DATA.facts.links)], " links. ", [count(DATA.facts.readings)], " nodes have a reading, the mean of their pixels."])); });
  const out = make("div", box, "say"); go();
}

// ---- a reading at one node: what does it say about the others? (exact)
function solveSea(b, k2) {   // (κ²h² I + L) x = b by conjugate gradients
  const x = new Float64Array(N), r = Float64Array.from(b), p = Float64Array.from(b), Ap = new Float64Array(N); let rr = r.reduce((s, v) => s + v * v, 0); const stop = rr * 1e-14;
  for (let n = 0; n < 1500 && rr > stop; n++) { let pAp = 0; for (let i = 0; i < N; i++) { let v = (k2 + BESIDE[i].length) * p[i]; for (const j of BESIDE[i]) v -= p[j]; Ap[i] = v; pAp += v * p[i]; } const a = rr / pAp; let now = 0; for (let i = 0; i < N; i++) { x[i] += a * p[i]; r[i] -= a * Ap[i]; now += r[i] * r[i]; } const g = now / rr; rr = now; for (let i = 0; i < N; i++) p[i] = r[i] + g * p[i]; }
  return x;
}
function xK1(x) {   // x K₁(x), Abramowitz and Stegun 9.8.7 and 9.8.8
  if (x < 1e-6) return 1; const poly = (t, c) => c.reduceRight((s, v) => s * t + v, 0);
  if (x <= 2) { const t = (x / 3.75) ** 2, I1 = x * poly(t, [0.5, 0.87890594, 0.51498869, 0.15084934, 0.02658733, 0.00301532, 0.00032411]); return x * Math.log(x / 2) * I1 + poly((x * x) / 4, [1, 0.15443144, -0.67278579, -0.18156897, -0.01919402, -0.00110404, -0.00004686]); }
  return Math.sqrt(x) * Math.exp(-x) * poly(2 / x, [1.25331414, 0.23498619, -0.0365562, 0.01504268, -0.00780353, 0.00325614, -0.00068245]);
}
function reach(box, alt) {
  const tools = make("div", box, "tools"), far = slider(tools, "Range", 100, 1000, 25, 500, (v) => `${v} km`); let pick = nodeAt(29, 24);
  const two = make("div", box, "row keep"), cells = ["By water: the graph", "As the crow flies"].map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); let W = [[], []];
  const work = () => { const k2 = 8 * (STEP / far.value) ** 2, b = new Float64Array(N); b[pick] = 1; const x = solveSea(solveSea(b, k2), k2); W = [Array.from(x, (v) => v / x[pick]), Array.from({ length: N }, (_, i) => xK1(Math.sqrt(k2) * Math.hypot(col(i) - col(pick), row(i) - row(pick))))]; };
  const maps = cells.map((c, k) => seaMap(c, alt, (i) => mix(rgb("paper"), rgb("f1"), W[k][i]), { mark: () => pick, click: (i) => { pick = i; draw(); } }));
  scale(box, "0 °C", "1 °C", (t) => mix(rgb("paper"), rgb("f1"), t)); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { work(); maps.forEach((m) => m.redraw()); const [c, r] = [col(pick), row(pick)]; let j = -1; for (const s of [1, -1]) { let k = c, dry = 0; while ((k += s) >= 0 && k < NX) { const n = nodeAt(k, r); if (n < 0) dry++; else if (dry) { j = n; break; } } if (j >= 0) break; }
    if (j < 0) return say(out, "Tap a node on either side of the peninsula."); say(out, `One degree more at the circle. On the other side of the land, ${count(STEP * Math.abs(col(j) - c))} km away, we expect `, [`+${num(W[0][j], 2)} °C`], " by water, and ", [`+${num(W[1][j], 2)} °C`], " as the crow flies."); };
  far.input.oninput = () => { far.put(); draw(); }; draw();
}

// ---- a tiny sea with two arms: every matrix in full (exact)
const TINY = (() => {
  const at = []; for (let r = 5; r >= 1; r--) for (const c of [0, 1, 4, 5]) at.push([c, r]); for (let c = 0; c < 6; c++) at.push([c, 0]);
  at.sort((a, b) => (a[0] > 2.5) - (b[0] > 2.5) || (a[0] > 2.5 ? a[1] - b[1] : b[1] - a[1]) || a[0] - b[0]); const n = at.length, zero = () => Array.from({ length: n }, () => Array(n).fill(0)), L = zero();
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (Math.abs(at[i][0] - at[j][0]) + Math.abs(at[i][1] - at[j][1]) === 1) { L[i][j] = -1; L[i][i] += 1; }
  const A = L.map((r) => [...r]), V = zero(); for (let i = 0; i < n; i++) V[i][i] = 1;   // Jacobi
  for (let s = 0; s < 40; s++) for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { if (Math.abs(A[p][q]) < 1e-13) continue; const t0 = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(t0 || 1) / (Math.abs(t0) + Math.hypot(1, t0)), c = 1 / Math.hypot(1, t), z = t * c; for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - z * b; A[k][q] = z * a + c * b; } for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - z * b; A[q][k] = z * a + c * b; } for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - z * b; V[k][q] = z * a + c * b; } }
  const order = range(0, n - 1, 1).sort((a, b) => A[a][a] - A[b][b]), lam = order.map((k) => Math.max(0, A[k][k])), U = V.map((r) => order.map((k) => r[k])); order.forEach((_, k) => { if (U[0][k] < 0) U.forEach((r) => (r[k] *= -1)); });
  const k2 = 0.2, power = (p) => { const M = zero(); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (let k = 0; k < n; k++) s += U[i][k] * U[j][k] * (k2 + lam[k]) ** p; M[i][j] = Math.abs(s) < 1e-9 ? 0 : s; } return M; };
  return { at, n, lam, L, U, Lam: power(2), Sig: power(-2) };
})();
function twice(box, alt) {
  const V = { L: ["Links, L", TINY.L], Lam: ["Precision, Λ", TINY.Lam], Sig: ["Covariance, Σ", TINY.Sig], U: ["Patterns, U", TINY.U] }; let show = "Lam", pick = 5; const n = TINY.n;
  const go = choose(box, Object.entries(V).map(([k, v]) => [k, v[0]]), "Lam", (k) => { show = k; if (k === "U") pick = 1; else if (pick < 2) pick = 5; draw(); });
  const two = make("div", box, "row keep"), left = make("div", two), right = make("div", two), t1 = make("b", left), t2 = make("b", right);
  const value = (i) => (show === "U" ? TINY.U[i][pick] : V[show][1][i][pick]), top = () => Math.max(...range(0, n - 1, 1).map((i) => Math.abs(value(i)))), box1 = (x, y, s, v, m) => `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${s.toFixed(1)}" height="${s.toFixed(1)}" fill="var(--${v === 0 ? "panel" : v > 0 ? "f1" : "f4"})" opacity="${v === 0 ? 0.8 : (0.12 + 0.88 * Math.min(1, Math.abs(v) / m)).toFixed(2)}"/>`;
  const a = plot(make("div", left), alt, (W) => { const q = W / 6, m = top(), P = (i) => [TINY.at[i][0] * q + q / 2, (5 - TINY.at[i][1]) * q + q / 2]; let s = `<rect x="${2 * q}" y="0" width="${2 * q}" height="${5 * q}" fill="var(--muted)" opacity="0.3"/>` + text(3 * q, 2.5 * q, "land"); for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (TINY.L[i][j]) { const [x, y] = P(i), [u, v] = P(j); s += `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="var(--muted)" stroke-width="1.5"/>`; } for (let i = 0; i < n; i++) { const [x, y] = P(i), v = value(i); s += `<circle cx="${x}" cy="${y}" r="${q * 0.3}" fill="var(--paper)"/><circle cx="${x}" cy="${y}" r="${q * 0.3}" fill="var(--${v > 0 ? "f1" : v < 0 ? "f4" : "paper"})" fill-opacity="${Math.min(1, 0.08 + Math.abs(v) / m).toFixed(2)}" stroke="var(--${i === pick && show !== "U" ? "ink" : "muted"})" stroke-width="${i === pick && show !== "U" ? 3 : 1}"/>`; } return [W, s]; });
  const b = plot(make("div", right), alt, (W) => { const q = W / n, M = V[show][1], m = Math.max(...M.flat().map(Math.abs)) * (show === "U" ? 0.7 : 1); let s = ""; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) s += box1(j * q, i * q, q - 0.8, M[i][j], m); return [W, s + `<rect x="${pick * q - 0.5}" y="0" width="${q}" height="${W - 1}" fill="none" stroke="var(--ink)" stroke-width="2"/>`]; });
  a.svg.style.cursor = b.svg.style.cursor = "pointer"; b.svg.addEventListener("click", (e) => { pick = clamp(Math.floor((at(b.svg, e)[0] / b.svg.clientWidth) * n), 0, n - 1); draw(); });
  a.svg.addEventListener("click", (e) => { if (show === "U") return; const [x, y] = at(a.svg, e), q = a.svg.clientWidth / 6, i = TINY.at.findIndex(([c, r]) => c === Math.floor(x / q) && 5 - r === Math.floor(y / q)); if (i >= 0) { pick = i; draw(); } });
  key(box, [["f1", "positive", "dot"], ["f4", "negative", "dot"], ["panel", "zero", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { t1.textContent = show === "U" ? `Pattern ${pick}, on the sea` : "The marked column, on the sea"; t2.textContent = V[show][0]; a.redraw(); b.redraw(); const full = range(0, n - 1, 1).filter((i) => value(i) !== 0).length;
    say(out, ...(show === "U" ? [`Pattern ${pick}, with λ = `, [num(TINY.lam[pick], 2)], `. It gets `, [`${num(100 * (0.2 / (0.2 + TINY.lam[pick])) ** 2, 1)} %`], " of the variance that the constant pattern 0 gets."] : [`This node has a number with `, [`${full} of the ${n} nodes`], show === "L" ? ": itself and the nodes beside it." : show === "Lam" ? ": itself, the nodes beside it, and the nodes beside those. All others are exactly zero." : ". Nothing is zero, but the other arm is far away."])); };
  go();
}

// ---- the patterns of the real sea (exact)
const share = (far) => { const k2 = 8 * (STEP / far) ** 2, phi = Array.from(LAM, (l) => (k2 + l) ** -2), all = phi.reduce((s, v) => s + v, 0); return phi.map((v) => v / all); };
function patterns(box, alt) {
  const tools = make("div", box, "tools"), j = slider(tools, "Pattern", 0, 59, 1, 1, (v) => `${v}`), far = slider(tools, "Range", 100, 1000, 50, 500, (v) => `${v} km`), two = make("div", box, "row"), left = make("div", two), right = make("div", two); make("b", left, "", "The pattern"); make("b", right, "", "Its share of the variance"); let S = share(500);
  const m = seaMap(left, alt, (i) => both(PATTERNS[j.value * N + i] / 100));
  const p = plot(make("div", right), alt, (W) => { const Y = (v) => Math.log10(100 * v), f = frame(W, 240, [0, 60], [-3, 2.25], { left: 48, yticks: [], xticks: [[1, "0"], [20, "20"], [40, "40"], [59, "59"]], x: "number of the pattern", y: "percent" }); let s = f.s; for (const v of [-2, -1, 0, 1, 2]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, `${10 ** v}`, "end"); for (let k = 0; k < 60; k++) { const y = f.Y(clamp(Y(S[k]), -3, 2)), x = f.X(k + 0.15); s += `<rect x="${x}" y="${y}" width="${(f.X(1) - f.X(0)) * 0.72}" height="${f.Y(-3) - y}" fill="var(--${k === j.value ? "f1" : "f2"})"/>`; } return [240, s]; });
  scale(left, "one sign", "the other", (t) => both(2 * t - 1)); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { S = share(far.value); m.redraw(); p.redraw(); const l = LAM[j.value], wide = 2 * Math.PI * STEP / Math.sqrt(l); say(out, ...(j.value ? [`Pattern ${j.value}: λ = `, [num(l, 4)], ", so it goes up and down once in about ", [`${count(Math.round(wide / 10) * 10)} km`], ". Share: ", [`${num(100 * S[j.value], 2)} %`], "."] : ["Pattern 0 is the same number everywhere, because λ = 0. Share: ", [`${num(100 * S[0], 1)} %`], "."])); };
  j.input.oninput = () => { j.put(); draw(); }; far.input.oninput = () => { far.put(); draw(); }; draw();
}

// ---- how many patterns are enough (exact)
function cut(box, alt) {
  const tools = make("div", box, "tools"), M = slider(tools, "Patterns kept", 0, 100, 1, 67, (v) => count(Math.round(N ** (v / 100)))), kept = () => clamp(Math.round(N ** (M.value / 100)), 1, N), R = [[150, "f1"], [500, "f3"], [1000, "f4"]], C = R.map(([r]) => { let s = 0; return share(r).map((v) => (s += v)); });
  const p = plot(make("div", box), alt, (W) => { const X = (m) => Math.log10(m), f = frame(W, 250, [0, X(N)], [0, 100], { yticks: [0, 25, 50, 75, 95], xticks: [[0.03, "1"], [1, "10"], [2, "100"], [3, "1,000"]], x: "patterns kept, M", y: "variance kept, %" }), ms = range(0, 80, 1).map((k) => clamp(Math.round(N ** (k / 80)), 1, N)); return [250, f.s + R.map(([, c], k) => line(path(ms.map((m) => f.X(X(m))), ms.map((m) => f.Y(100 * C[k][m - 1]))), c, 2.4)).join("") + `<line x1="${f.X(X(kept()))}" x2="${f.X(X(kept()))}" y1="18" y2="216" stroke="var(--ink)" stroke-dasharray="4 4"/>` + R.map(([, c], k) => dot(f.X(X(kept())), f.Y(100 * C[k][kept() - 1]), c, 4.5)).join("")]; });
  key(box, R.map(([r, c]) => [c, `range ${r} km`])); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, `With ${count(kept())} patterns we keep `, ...R.flatMap(([r], k) => [[`${num(100 * C[k][kept() - 1], 0)} %`], ` at ${r} km${k < 2 ? ", " : ". "}`]), "For 95 % we need ", ...R.flatMap(([r], k) => [[count(C[k].findIndex((v) => v >= 0.95) + 1)], k < 2 ? ", " : ", "]), "for 99.9 % ", ...R.flatMap(([r], k) => [[count(C[k].findIndex((v) => v >= 0.999) + 1)], k < 2 ? ", " : "."])); };
  M.input.oninput = () => { M.put(); draw(); }; draw();
}

// ---- seconds for one score (measured)
function cost(box, alt) {
  const Q = DATA.times, L10 = Math.log10, SEC = { "-4": "0.1 ms", "-3": "1 ms", "-2": "10 ms", "-1": "0.1 s", 0: "1 s", 1: "10 s" }; let first = false;
  const WAYS = [["neighbours", "f3", (q) => q.neighbours], ["patterns, 38 of them", "f2", (q) => q.score_95 + (first ? q.eigen_95 + q.night_95 : 0)], ["patterns, 194", "f1", (q) => q.score_99 + (first ? q.eigen_99 + q.night_99 : 0)], ["full covariance of the readings", "muted", (q) => q.dense]];
  WAYS[1][0] = `patterns, the first ${DATA.kept[0]}`; WAYS[2][0] = `patterns, the first ${DATA.kept[1]}`;
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [L10(330), L10(52000)], [-4.3, 1.6], { left: 54, yticks: [], xticks: Q.map((q) => [L10(q.nodes), count(q.nodes)]).filter((_, k) => W > 420 || k !== 3), x: "nodes in the sea", y: "one score" }); let s = f.s; for (const k of range(-4, 1, 1)) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k)}" y2="${f.Y(k)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, SEC[k], "end");
    for (const [, c, g] of WAYS) { const q = Q.filter((one) => g(one) != null && Number.isFinite(g(one))), x = q.map((one) => f.X(L10(one.nodes))), y = q.map((one) => f.Y(L10(g(one)))); s += line(path(x, y), c, 2.4) + x.map((v, k) => dot(v, y[k], c, 4)).join(""); } return [270, s]; });
  const time = (v) => (v < 1 ? `${num(1000 * v, v < 0.01 ? 1 : 0)} ms` : `${num(v, 1)} s`);
  const go = choose(box, [["next", "One more score"], ["first", "The first score"]], "next", (k) => { first = k === "first"; p.redraw(); const q = Q.at(-1); say(out, ...(first ? ["With everything that comes before it. At 5 km the patterns need ", [time(WAYS[1][2](q))], " and ", [time(WAYS[2][2](q))], ", and the neighbours ", [time(q.neighbours)], "."] : ["The patterns are ready. At 5 km a new setting costs them ", [time(WAYS[1][2](q))], " and ", [time(WAYS[2][2](q))], ", and the neighbours ", [time(q.neighbours)], "."])); });
  key(box, WAYS.map(([w, c]) => [c, w])); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- 18 June 2013 with the settings of the ten other nights
const MAP = Object.fromEntries(Object.entries(DATA.page).map(([k, v]) => [k, Array.from(unpack(v, Int16Array), (q) => q / 100)])), WAY = { water: ["By water: the graph", "f3"], straight: ["Straight distance", "f1"], two: ["Two maps, each side alone", "f4"] };
function result(box, alt) {
  let bar = false; const two = make("div", box, "row keep"), maps = ["water", "straight"].map((w) => { const c = make("div", two); make("b", c, "", WAY[w][0]); return seaMap(c, alt, (i) => (bar ? mix(rgb("paper"), rgb("f2"), MAP[`${w}_sd`][i] / 3) : warmth(MAP[w][i])), { line: DATA.line }); });
  const a = make("div", box), b = make("div", box); scale(a, "17 °C", "29 °C", (t) => both(2 * t - 1)); scale(b, "0 °C", "3 °C", (t) => mix(rgb("paper"), rgb("f2"), t));
  const go = choose(box, [["guess", "The best guess"], ["bar", "The error bar"]], "guess", (k) => { bar = k === "bar"; a.hidden = bar; b.hidden = !bar; maps.forEach((m) => m.redraw()); say(out, ...(bar ? ["At the hidden Pacific coast on the dashed line: ", [`± ${num(MAP.water_sd[DATA.coast], 1)} °C`], " by water, and ", [`± ${num(MAP.straight_sd[DATA.coast], 1)} °C`], " by the straight distance."] : ["At the hidden Pacific coast on the dashed line: ", [`${num(MAP.water[DATA.coast], 1)} °C`], " by water, and ", [`${num(MAP.straight[DATA.coast], 1)} °C`], " by the straight distance."])); });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}
function section(box, alt) {
  const at = range(0, N - 1, 1).filter((i) => row(i) === DATA.line), end = Math.max(...at.map(col)) * STEP + 40, runs = []; at.forEach((i, k) => { if (k && col(i) - col(at[k - 1]) === 1) runs.at(-1).push(i); else runs.push([i]); }); let rival = "straight";
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [0, end], [13, 31], { yticks: [15, 20, 25, 30], x: "distance from the west edge, km", y: "°C" }), X = (i) => f.X((col(i) + 0.5) * STEP), Y = (v) => f.Y(clamp(v, 13, 31)); let s = ""; for (let k = 1; k < runs.length; k++) { const a = X(runs[k - 1].at(-1)) + 4, b = X(runs[k][0]) - 4; s += `<rect x="${a}" y="18" width="${b - a}" height="218" fill="var(--muted)" opacity="0.2"/>` + (b - a > 40 ? text((a + b) / 2, 32, "land") : ""); }
    s += f.s; for (const m of [rival, "water"]) for (const r of runs) { const q = r.map(X), v = r.map((i) => MAP[m][i]), e = r.map((i) => 2 * MAP[`${m}_sd`][i]); s += fill(area(q, v.map((u, k) => Y(u - e[k])), v.map((u, k) => Y(u + e[k]))), WAY[m][1], 0.16) + line(path(q, v.map(Y)), WAY[m][1], 2.4); } for (const i of at) if (READ[i] !== DATA.missing) s += dot(X(i), Y(READ[i] / 100), "ink", 3.5); return [270, s]; });
  const go = choose(box, [["straight", "Against the straight distance"], ["two", "Against two separate maps"]], "straight", (k) => { rival = k; p.redraw(); const i = DATA.coast; say(out, "At the Pacific coast: ", [`${num(MAP.water[i], 1)} ± ${num(2 * MAP.water_sd[i], 1)} °C`], " by water, ", [`${num(MAP[k][i], 1)} ± ${num(2 * MAP[`${k}_sd`][i], 1)} °C`], k === "two" ? " from the readings of the Pacific side alone." : " by the straight distance. The hot readings behind the land pull it up."); });
  key(box, [["f3", "by water, with two error bars"], ["f1", "straight distance"], ["f4", "two maps"], ["ink", "readings", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- readings that were hidden and predicted, on 20 other nights
function hidden(box, alt) {
  const ROWS = [["two", "Two separate maps"], ["cut", "Neighbours, two graphs"], ["water", "Neighbours"], ["patterns_99.9", `${count(DATA.kept[2])} patterns`], ["patterns_99", `${DATA.kept[1]} patterns`], ["patterns_95", `${DATA.kept[0]} patterns`], ["straight", "Straight distance"]]; let kind = "cloud";
  const p = plot(make("div", box), alt, (W) => { const parts = kind === "open" ? [["open", "f3"]] : [[`${kind}_pacific`, "f4"], [`${kind}_gulf`, "f1"]], L = W < 420 ? 128 : 160, H = 34 * ROWS.length + 44, X = (v) => L + ((W - L - 16) * v) / 2.5; let s = ""; for (const v of [0, 0.5, 1, 1.5, 2, 2.5]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="4" y2="${H - 40}" stroke="var(--rule)"/>` + text(X(v), H - 24, num(v, 1)); s += text((L + W) / 2, H - 6, "error of the hidden readings, °C");
    ROWS.forEach(([k, w], r) => { const y = 21 + 34 * r; s += text(L - 10, y + 4, w, "end"); const v = parts.map(([g]) => DATA.hidden[g][k].rmse); if (v.length > 1) s += `<line x1="${X(v[0])}" x2="${X(v[1])}" y1="${y}" y2="${y}" stroke="var(--muted)" stroke-width="2"/>`; parts.forEach(([, c], q) => (s += dot(X(v[q]), y, c, 6))); }); return [H, s]; });
  const WORDS = { strip: "200 km of coast, out to 100 km. ", cloud: "400 km of coast, out to 300 km. ", open: "Squares of 200 km in the open Pacific and south of the cape. " };
  const go = choose(box, [["cloud", "A large cloud"], ["strip", "A strip of coast"], ["open", "The open sea"]], "cloud", (k) => { kind = k; p.redraw(); const g = DATA.hidden[k]; say(out, WORDS[k], "Neighbours: ", [`${num(g.water.rmse, 2)} °C`], ", straight distance: ", [`${num(g.straight.rmse, 2)} °C`], ", two separate maps: ", [`${num(g.two.rmse, 2)} °C`], ` (${count(g.readings)} readings in ${g.holes} holes).`); });
  key(box, [["f4", "Pacific side", "dot"], ["f1", "Gulf side", "dot"], ["f3", "open sea", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}
const FIGURES = { data, reach, twice, patterns, cut, cost, result, section, hidden };
