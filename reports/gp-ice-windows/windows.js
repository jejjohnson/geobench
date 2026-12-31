// The figures of the page on local GPs. `draw.py` puts the numbers and the shared tools in front.
const U8 = Uint8Array, I16 = Int16Array, cm = (v, d = 1) => `${num(v, d)} cm`;
const icy = ramp([[8, 29, 88], [34, 94, 168], [65, 182, 196], [199, 233, 180], [255, 255, 217]]), unsure = ramp([[245, 243, 238], [240, 190, 140], [214, 104, 52], [110, 30, 30]]), both = ramp([[38, 74, 150], [150, 190, 225], [246, 245, 242], [240, 170, 130], [160, 40, 30]]);
const dark = () => document.documentElement.classList.contains("dark"), BLANK = () => (dark() ? [44, 42, 40] : [236, 234, 230]);
function image(nx, ny, x, y, w, h, colour) { const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const o = 4 * ((ny - 1 - j) * nx + i); im.data.set(colour(j * nx + i), o); im.data[o + 3] = 255; } g.putImageData(im, 0, 0); return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated" href="${c.toDataURL()}"/>`; }
const stage = (W) => { const w = Math.min(W, 560), h = (w * DATA.ny) / DATA.nx, L = (W - w) / 2, S = w / (DATA.nx * 20); return { w, h, L, S, X: (v) => L + (v - DATA.x0) * S, Y: (v) => h - (v - DATA.y0) * S }; };
const names = (b) => [["Greenland", -760, -1330], ["Canada", -2250, 620], ["Alaska", -1500, 1900], ["Siberia", 900, 2350], ["Svalbard", 480, -1560]].map(([n, x, y]) => text(b.X(x), b.Y(y), n)).join("") + dot(b.X(0), b.Y(0), "ink", 3);
const square = (b, x, y, w, colour, width = 2) => `<rect x="${b.X(x)}" y="${b.Y(y + w)}" width="${w * b.S}" height="${w * b.S}" fill="none" stroke="var(--${colour})" stroke-width="${width}"/>`;

// ---- what the satellites saw (real)
function data(box, alt) {
  const R = { all: unpack(DATA.obs, U8), one: unpack(DATA.one, U8) }; let k = "all";
  const p = plot(make("div", box), alt, (W) => { const b = stage(W), v = R[k]; return [b.h, image(DATA.nx, DATA.ny, b.L, 0, b.w, b.h, (i) => (v[i] ? icy((v[i] - 1) / 254) : BLANK())) + names(b) + square(b, -900, 500, 600, "f1") + `<line x1="${b.X(596)}" y1="${b.Y(-138)}" x2="${b.X(-642)}" y2="${b.Y(-313)}" stroke="var(--f1)" stroke-width="2" stroke-dasharray="6 3"/>`]; });
  const go = choose(box, [["all", "Nine days"], ["one", "1 March alone"]], "all", (q) => { k = q; p.redraw(); }); legend(box, "−5 cm", "55 cm above the water", icy); repaint(p); go();
}

// ---- one pass over the pole, 48 averages of 25 km (exact, computed here)
const KM = DATA.pass, LEVEL = KM.reduce((s, q) => s + q[1], 0) / KM.length, SIZE = 11, REACH = 200, NOISE = 4.5, WIDE = 250, LINE = range(0, 1250, 6.25), HOME = (x) => Math.min(4, Math.floor(x / WIDE));
const cov = (a, b) => { const r = (Math.sqrt(3) * Math.abs(a - b)) / REACH; return SIZE * SIZE * (1 + r) * Math.exp(-r); }, dotp = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function solve(A, B) { const n = A.length, L = A.map((r) => r.slice()); for (let j = 0; j < n; j++) { for (let k = 0; k < j; k++) L[j][j] -= L[j][k] ** 2; L[j][j] = Math.sqrt(L[j][j]); for (let i = j + 1; i < n; i++) { for (let k = 0; k < j; k++) L[i][j] -= L[i][k] * L[j][k]; L[i][j] /= L[j][j]; } } return B.map((b) => { const x = b.slice(); for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= L[i][k] * x[k]; x[i] /= L[i][i]; } for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= L[k][i] * x[k]; x[i] /= L[i][i]; } return x; }); }
function opinion(D) { if (!D.length) return { m: LINE.map(() => 0), v: LINE.map(() => SIZE * SIZE), w: LINE.map(() => []), D }; const A = D.map((a, i) => D.map((b, j) => cov(a[0], b[0]) + (i === j ? NOISE ** 2 : 0))), K = LINE.map((x) => D.map((q) => cov(x, q[0]))), w = solve(A, K); return { m: w.map((r) => dotp(r, D.map((q) => q[1] - LEVEL))), v: w.map((r, i) => SIZE * SIZE - dotp(r, K[i])), w, D }; }
const ALL = opinion(KM), near = (h) => range(0, 4, 1).map((j) => opinion(KM.filter((q) => q[0] >= j * WIDE - h && (q[0] < (j + 1) * WIDE + h || (j === 4 && q[0] <= 1250)))));
const bars = (f, xs, m, v, colour, o) => fill(area(xs, m.map((a, i) => f.Y(clamp(a + LEVEL + 2 * Math.sqrt(v[i]), -5, 65))), m.map((a, i) => f.Y(clamp(a + LEVEL - 2 * Math.sqrt(v[i]), -5, 65)))), colour, o);
const passframe = (W) => frame(W, 310, [0, 1250], [-5, 65], { yticks: [0, 20, 40, 60], x: "distance along the pass, km", y: "height of the ice above the water, cm" });
const borders = (f) => range(1, 4, 1).map((j) => `<line x1="${f.X(j * WIDE)}" x2="${f.X(j * WIDE)}" y1="18" y2="276" stroke="var(--muted)" stroke-dasharray="2 3"/>`).join(""), dots = (f) => KM.map((q) => dot(f.X(q[0]), f.Y(q[1]), "ink", 3.4)).join("");
function glue(ways, how) {
  if (how === "cut") return { m: LINE.map((x, i) => ways[HOME(x)].m[i]), v: LINE.map((x, i) => ways[HOME(x)].v[i]) };
  const w = LINE.map((x) => { const u = ways.map((_, j) => { const far = Math.max(j === 0 ? 0 : (j * WIDE - x), j === 4 ? 0 : x - (j + 1) * WIDE), q = clamp(far / 100 + 0.5, 0, 1); return 1 - q * q * (3 - 2 * q); }), s = u.reduce((a, b) => a + b); return u.map((a) => a / s); });
  const m = LINE.map((_, i) => ways.reduce((s, q, j) => s + w[i][j] * q.m[i], 0)); return { m, v: LINE.map((_, i) => ways.reduce((s, q, j) => s + w[i][j] * (q.v[i] + (q.m[i] - m[i]) ** 2), 0)) };
}
function windows(box, alt) {
  let how = "cut"; const tools = make("div", box, "tools"), H = slider(tools, "Borrow from the neighbours up to", 0, 250, 25, 0, (v) => `${v} km`);
  const p = plot(make("div", box), alt, (W) => { const f = passframe(W), xs = LINE.map(f.X), g = glue(near(H.value), how); let s = f.s + borders(f) + line(path(xs, ALL.m.map((v) => f.Y(v + LEVEL))), "ink", 1.4, 'stroke-dasharray="5 4"');
    for (const j of range(0, 4, 1)) { const I = LINE.map((_, i) => i).filter((i) => (how === "cut" ? HOME(LINE[i]) === j : LINE[i] >= j * WIDE && LINE[i] <= (j + 1) * WIDE)), pick = (a) => I.map((i) => a[i]); s += bars(f, pick(xs), pick(g.m), pick(g.v), "f4", 0.2) + line(path(pick(xs), pick(g.m).map((v) => f.Y(v + LEVEL))), "f4", 2.6); } return [310, s + dots(f)]; });
  const go = choose(box, [["cut", "Cut at the borders"], ["fade", "Fade over 100 km"]], "cut", (q) => { how = q; draw(); }); key(box, [["f4", "one GP per window"], ["f4", "two error bars", "band"], ["ink", "all readings at once"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const ways = near(H.value), jump = range(1, 4, 1).map((j) => { const i = LINE.indexOf(j * WIDE); return Math.abs(ways[j].m[i] - ways[j - 1].m[i]); }), g = glue(ways, how), off = Math.max(...g.m.map((v, i) => Math.abs(v - ALL.m[i]))), j = jump.indexOf(Math.max(...jump)); say(out, "At the border at ", [`${(j + 1) * WIDE} km`], " the two windows differ by ", [cm(jump[j])], how === "cut" ? ", and this is the step in the map. " : ", and the fade hides it. ", "The largest distance to the answer from all readings is ", [cm(off)], "."); };
  H.input.oninput = () => { H.put(); draw(); }; go();
}

// ---- the same pass, every window speaks about every place (exact, computed here)
const OWN = near(0), S2 = SIZE * SIZE;
function nested() { const n = 5, m = [], v = []; const C = OWN.map((a) => OWN.map((b) => a.D.map((p) => b.D.map((q) => cov(p[0], q[0]) + (p === q ? NOISE ** 2 : 0))))); LINE.forEach((_, i) => { const M = range(0, n - 1, 1).map((a) => range(0, n - 1, 1).map((b) => dotp(OWN[a].w[i], C[a][b].map((r) => dotp(r, OWN[b].w[i]))) + (a === b ? 1e-6 : 0))), k = M.map((r, a) => r[a]), w = solve(M, [k])[0]; m.push(dotp(w, OWN.map((o) => o.m[i]))); v.push(S2 - dotp(w, k)); }); return { m, v }; }
const vote = (rule) => { const m = [], v = []; LINE.forEach((_, i) => { const b = OWN.map((o) => (rule === "rbcm" ? 0.5 * Math.log(S2 / o.v[i]) : rule === "mean" ? 0.2 : 1)), extra = rule === "bcm" || rule === "rbcm" ? (1 - b.reduce((s, q) => s + q, 0)) / S2 : 0, L = OWN.reduce((s, o, j) => s + b[j] / o.v[i], extra); v.push(1 / L); m.push(OWN.reduce((s, o, j) => s + (b[j] * o.m[i]) / o.v[i], 0) / L); }); return { m, v }; };
const RULES = [["product", "Multiply"], ["mean", "Average"], ["bcm", "Committee"], ["rbcm", "Weighted committee"], ["nested", "Nested"]];
function experts(box, alt) {
  let g, k; const G = Object.fromEntries(RULES.map(([r]) => [r, r === "nested" ? nested() : vote(r)]));
  const p = plot(make("div", box), alt, (W) => { const f = passframe(W), xs = LINE.map(f.X), put = (m) => path(xs, m.map((v) => f.Y(v + LEVEL))); let s = f.s + borders(f) + bars(f, xs, g.m, g.v, "f1", 0.22); for (const v of [1, -1]) s += line(path(xs, ALL.m.map((a, i) => f.Y(clamp(a + LEVEL + v * 2 * Math.sqrt(ALL.v[i]), -5, 65)))), "ink", 1, 'stroke-dasharray="2 3"'); return [310, s + line(put(ALL.m), "ink", 1.5, 'stroke-dasharray="5 4"') + line(put(g.m), "f1", 2.6) + dots(f)]; });
  const go = choose(box, RULES, "product", (q) => { k = q; g = G[q]; p.redraw(); const r = (a) => Math.sqrt(a.reduce((s, v) => s + v, 0) / a.length); say(out, "Typically off by ", [cm(r(g.m.map((v, i) => (v - ALL.m[i]) ** 2)))], ", with a bar of ", [cm(r(g.v))], ". All readings at once have a bar of ", [cm(r(ALL.v))], ". ", { product: "Five windows that know nothing say zero five times, and very firmly.", mean: "The guess is the same as with multiplying, and the bar is far too wide.", bcm: "The prior is counted once and not five times.", rbcm: "A window that knows nothing here is not asked.", nested: "The windows are combined as what they are: five correlated measurements." }[q]); });
  key(box, [["f1", "the experts together"], ["f1", "two error bars", "band"], ["ink", "all readings at once, with its two bars"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em"; go();
}

// ---- the patch of 600 km (computed with all 13,027 readings)
function seams(box, alt) {
  const P = Object.fromEntries(Object.entries(DATA.patch).map(([k, v]) => [k, unpack(v, I16)])), H = { cut: [0, 25, 50, 100], fade: [0, 25, 50, 100], near: [10, 30, 100, 300] }; let how = "cut", view = "map", R; const holder = make("div", box), now = () => (how === "exact" ? P.exact : P[how + H[how][R.value]]);
  const p = plot(make("div", box), alt, (W) => { const w = Math.min(W, 480), L = (W - w) / 2, v = now(); let s = image(60, 60, L, 0, w, w, (i) => (view === "map" ? icy((v[i] / 100 - 5) / 40) : both((v[i] - P.exact[i]) / 600 + 0.5))); if (how !== "near" && how !== "exact") for (const q of [200, 400]) s += `<path d="M${L + (q / 600) * w},-1v6M${L + (q / 600) * w},${w + 1}v-6M${L - 1},${(q / 600) * w}h6M${L + w + 1},${(q / 600) * w}h-6" stroke="var(--ink)" stroke-width="2"/>`; return [w + 18, s + text(L + w / 2, w + 14, "600 km")]; });
  const g = choose(box, [["map", "The map"], ["gap", "Minus the exact map"]], "map", (q) => { view = q; a.style.display = q === "map" ? "" : "none"; c.style.display = q === "map" ? "none" : ""; show(); }), a = legend(box, "5 cm", "45 cm", icy), c = legend(box, "3 cm too low", "3 cm too high", both), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const h = choose(holder, [["cut", "Windows, cut"], ["fade", "Windows, faded"], ["near", "Each place its own"], ["exact", "Exact"]], "cut", (q) => { how = q; slot.replaceChildren(); if (q !== "exact") { R = slider(make("div", slot, "tools"), q === "near" ? "Closest readings" : "Borrow up to", 0, 3, 1, q === "near" ? 1 : 0, (i) => (q === "near" ? `${H[q][i]}` : `${H[q][i]} km`)); R.input.oninput = () => { R.put(); show(); }; } show(); }), slot = make("div", holder);
  const show = () => { p.redraw(); const v = now(); let s = 0, top = 0, step = 0; for (let i = 0; i < 3600; i++) { const d = Math.abs(v[i] - P.exact[i]) / 100; s += d * d; top = Math.max(top, d); if (i % 60) step = Math.max(step, Math.abs(v[i] - v[i - 1]) / 100); if (i >= 60) step = Math.max(step, Math.abs(v[i] - v[i - 60]) / 100); } say(out, ...(how === "exact" ? ["The exact map, from all 13,027 readings of the patch. "] : ["Typically off by ", [cm(Math.sqrt(s / 3600), 2)], ", at most by ", [cm(top)], ". "]), "The largest step between two pixels is ", [cm(step)], "."); };
  repaint(p); h(); g();
}

// ---- the settings that each window found (450 readings a window)
function settings(box, alt) {
  const VIEW = { mean: [2, "mean height", 0, 35, icy, "cm"], size: [3, "size of the bumps", 0, 12, unsure, "cm"], reach: [4, "reach", 0, 220, unsure, "km"], noise: [6, "noise", 5, 14, unsure, "cm"] }; let k = "mean", hit = null; const top = make("div", box);
  const p = plot(make("div", box), alt, (W) => { const b = stage(W), [c, , lo, hi, col] = VIEW[k]; let s = `<rect x="${b.L}" y="0" width="${b.w}" height="${b.h}" fill="${css(BLANK())}"/>`; for (const q of DATA.win) if (q[0] - 100 >= DATA.x0) s += `<rect x="${b.X(q[0] - 100) + 0.5}" y="${b.Y(q[1] + 100) + 0.5}" width="${200 * b.S - 1}" height="${200 * b.S - 1}" fill="${css(col((q[c] - lo) / (hi - lo)))}" ${q === hit ? 'stroke="var(--f4)" stroke-width="3"' : ""}/>`; return [b.h, s + names(b)]; });
  const go = choose(top, [["mean", "Mean"], ["size", "Size"], ["reach", "Reach"], ["noise", "Noise"]], "mean", (q) => { k = q; bar.replaceChildren(); legend(bar, `${VIEW[q][2]} ${VIEW[q][5]}`, `${VIEW[q][3]} ${VIEW[q][5]}, ${VIEW[q][1]}`, VIEW[q][4]); p.redraw(); }), bar = make("div", box), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = () => (hit ? say(out, "This window has ", [count(hit[7])], " readings. Mean ", [cm(hit[2])], ", size ", [cm(hit[3])], ", reach ", [`${count(hit[4])} km`], ", memory ", [`${num(hit[5])} days`], ", noise ", [cm(hit[6])], ".") : say(out, "Tap on a window to read its settings."));
  hover(p.svg, (x, y) => { const b = stage(p.svg.clientWidth), u = (x - b.L) / b.S + DATA.x0, v = (b.h - y) / b.S + DATA.y0, q = DATA.win.find((w) => Math.abs(w[0] - u) <= 100 && Math.abs(w[1] - v) <= 100); if (q && q !== hit) { hit = q; p.redraw(); tell(); } }, () => {}); repaint(p); go(); tell();
}

// ---- the whole Arctic
function arctic(box, alt) {
  const R = { cut: unpack(DATA.cut, U8), fade: unpack(DATA.fade, U8), bar: unpack(DATA.bar, U8) }; let k = "cut";
  const p = plot(make("div", box), alt, (W) => { const b = stage(W), v = R[k], col = k === "bar" ? unsure : icy; return [b.h, image(DATA.nx, DATA.ny, b.L, 0, b.w, b.h, (i) => (v[i] ? col((v[i] - 1) / 254) : BLANK())) + names(b)]; });
  const go = choose(box, [["cut", "Cut at the borders"], ["fade", "Faded"], ["bar", "One error bar"]], "cut", (q) => { k = q; a.style.display = q === "bar" ? "none" : ""; c.style.display = q === "bar" ? "" : "none"; p.redraw(); }), a = legend(box, "−5 cm", "55 cm above the water", icy), c = legend(box, "± 0 cm", "± 8 cm", unsure); repaint(p); go();
}

// ---- three places and two windows (exact)
function triangle(box, alt) {
  const tools = make("div", box, "tools"), r = slider(tools, "Correlation inside a window", 0, 0.99, 0.01, 0.9, (v) => num(v, 2));
  const p = plot(make("div", box), alt, (W) => { const w = Math.min(W, 520), L = (W - w) / 2, x = [0.16, 0.5, 0.84].map((u) => L + u * w), y = 78; let s = ""; for (const [c, k] of [["f4", 0], ["f1", 1]]) s += `<ellipse cx="${(x[k] + x[k + 1]) / 2}" cy="${y}" rx="${0.26 * w}" ry="52" fill="var(--${c})" opacity="0.16"/><ellipse cx="${(x[k] + x[k + 1]) / 2}" cy="${y}" rx="${0.26 * w}" ry="52" fill="none" stroke="var(--${c})" stroke-width="2"/>` + text((x[k] + x[k + 1]) / 2, y - 60, `window ${k + 1}`) + `<line x1="${x[k]}" x2="${x[k + 1]}" y1="${y}" y2="${y}" stroke="var(--ink)" stroke-width="2"/>` + text((x[k] + x[k + 1]) / 2, y - 8, num(r.value, 2), "middle", "ink"); s += `<path d="M${x[0]},${y + 34}Q${x[1]},${y + 112} ${x[2]},${y + 34}" fill="none" stroke="var(--muted)" stroke-dasharray="4 4" stroke-width="1.5"/>` + text(x[1], y + 90, "0, no window has both"); x.forEach((u, i) => (s += dot(u, y, "ink", 9) + text(u, y + 28, `place ${i + 1}`, "middle", "ink"))); return [172, s]; });
  const out = make("div", box, "say"); out.style.minHeight = "4.2em"; const show = () => { p.redraw(); const v = 4 - 4 * Math.SQRT2 * r.value; say(out, "The variance of f₁ − √2 f₂ + f₃ is ", [num(v, 2)], v < 0 ? ". A variance can't be negative, so there is no Gaussian with these three numbers." : ". This is a possible Gaussian, with places 1 and 3 independent."); }; r.input.oninput = () => { r.put(); show(); }; show();
}

// ---- one satellite hidden at a time (15 runs)
function trust(box, alt) {
  const WAYS = [["one, faded", "One setting"], ["committee", "Weighted committee"], ["own, cut", "Own settings, cut"], ["own, faded", "Own settings, faded"], ["smooth, faded", "Own, smoothed"]], PLACES = { thick: "Thick ice", beside: "Next to it", central: "Around the pole", outer: "Thin ice", edge: "Few readings" };
  const own = DATA.trust["own noise"], shared = DATA.trust["shared error"], VIEW = { block_less: "cm more than the plain mean, on means over 50 km", gain: "nats per reading more than the plain mean" }; let k = "block_less";
  const p = plot(make("div", box), alt, (W) => {
    const wide = W > 460, L = wide ? 160 : 8, step = wide ? 36 : 50, rows = k === "regions" ? DATA.regions.map(([q]) => [PLACES[q], [["muted", own.mean.regions[q][2]], ["f4", own["smooth, faded"].regions[q][2]], ["f1", shared["smooth, faded"].regions[q][2]]]]) : WAYS.map(([w, n]) => [n, [["f4", ...own[w][k]], ["f1", ...shared[w][k]]]]);
    const all = rows.flatMap(([, d]) => d.flatMap(([, v, e = 0]) => [v - 2 * e, v + 2 * e])).concat(0), lo = Math.min(...all), hi = Math.max(...all), gap = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5].find((g) => (hi - lo) / g < 7), a = Math.floor(lo / gap) * gap, b = Math.ceil(hi / gap) * gap, X = (v) => L + 12 + ((v - a) / (b - a)) * (W - L - 34), H = rows.length * step + 46; let s = "";
    for (let q = 0; q <= Math.round((b - a) / gap); q++) { const v = a + q * gap; s += `<line x1="${X(v)}" x2="${X(v)}" y1="4" y2="${H - 42}" stroke="var(--${Math.abs(v) < 1e-9 && k !== "regions" ? "ink" : "rule"})"/>` + text(X(v), H - 26, num(v, gap < 0.1 ? 2 : gap < 1 ? 1 : 0)); }
    rows.forEach(([n, d], i) => { const y = (wide ? 20 : 34) + i * step; s += wide ? text(L - 4, y + 4, n, "end") : text(8, y - 14, n, "start"); d.forEach(([c, v, e], m) => { const z = k === "regions" ? y : y + (m ? 6 : -6); if (e) s += `<line x1="${X(v - 2 * e)}" x2="${X(v + 2 * e)}" y1="${z}" y2="${z}" stroke="var(--${c})" stroke-width="2"/>`; s += dot(X(v), z, c, 4.5); }); });
    return [H, s + text((L + W) / 2, H - 6, k === "regions" ? "typical error of means over 50 km, cm" : VIEW[k])];
  });
  const keys = make("div", box), go = choose(box, [["block_less", "Error"], ["gain", "Score"], ["regions", "By region"]], "block_less", (q) => { k = q; keys.replaceChildren(); key(keys, [...(q === "regions" ? [["muted", "the plain mean within 100 km", "dot"]] : []), ["f4", "noise that is new in every reading", "dot"], ["f1", "and an error shared along a pass", "dot"]]); say(out, { block_less: "Left of the line is better than the plain mean. The bars are two standard errors over the five periods.", gain: "Right of the line is better than the plain mean. The bars are two standard errors over the five periods.", regions: "The two coloured dots are the windows with smoothed settings, faded." }[q]); p.redraw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}
const FIGURES = { data, windows, experts, seams, settings, arctic, triangle, trust };
