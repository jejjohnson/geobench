// The figures of the page on stopping early. `DATA` holds the readings of the storm day, the maps after some steps,
// how far each one is off, and the scores on the hidden satellites, all from the saved fits.
const NX = 80, NY = 44, { size: SIZE, reach: REACH, noise: NOISE } = DATA.theta, U8 = Uint8Array;
const REAL = unpack(DATA.obs, Uint16Array), LAND = unpack(DATA.land, U8), EXACT = unpack(DATA.exact, U8), SURE = unpack(DATA.data_sd, U8);
const POL = Object.fromEntries(Object.entries(DATA.pol).map(([k, p]) => [k, { ...p, mean: unpack(p.mean, U8), total: unpack(p.total, U8), rmean: unpack(p.rmean, Int16Array), rtot: unpack(p.rtot, Int16Array) }]));
const metre = (v, d = 1) => `${num(v, d)} m`, WAYS = [["cg", "Whole-map steps (CG)"], ["read", "One reading at a time"], ["both", "300 readings, then CG"]];
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p));
const ramp = (stops) => (u) => { const q = clamp(u, 0, 1) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(q)); return mix(stops[k], stops[k + 1], q - k); };
const waves = ramp([[238, 244, 236], [150, 203, 198], [58, 140, 184], [38, 74, 150], [92, 24, 110], [30, 6, 40]]), unsure = ramp([[245, 243, 238], [240, 190, 140], [214, 104, 52], [110, 30, 30]]);
const dark = () => document.documentElement.classList.contains("dark"), GROUND = () => (dark() ? [58, 56, 54] : [205, 202, 196]);
function picture(b, colour) { const c = document.createElement("canvas"); c.width = NX; c.height = NY; const g = c.getContext("2d"), im = g.createImageData(NX, NY); for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) { const k = j * NX + i, o = 4 * ((NY - 1 - j) * NX + i); im.data.set(LAND[k] ? GROUND() : colour(k), o); im.data[o + 3] = 255; } g.putImageData(im, 0, 0); return `<image x="${b.L}" y="6" width="${b.w}" height="${b.h}" preserveAspectRatio="none" style="image-rendering:pixelated" href="${c.toDataURL()}"/>`; }
const chart = (W) => { const L = 34, w = W - L - 6, h = w * (22 / 40) * 1.55; return { L, w, h, H: h + 32, X: (lon) => L + ((lon + 40) / 40) * w, Y: (lat) => 6 + ((62 - lat) / 22) * h }; };
const grid = (b) => { let s = `<rect x="${b.L}" y="6" width="${b.w}" height="${b.h}" fill="none" stroke="var(--rule)"/>`; for (const v of [-30, -20, -10]) s += text(b.X(v), b.h + 22, `${-v}° W`); for (const v of [45, 50, 55, 60]) s += text(b.L - 5, b.Y(v) + 4, `${v}°`, "end"); return s; };
const track = (b) => { const d = path(DATA.route.map((p) => b.X(p[1])), DATA.route.map((p) => b.Y(p[0]))); return `<path d="${d}" fill="none" stroke="#fff" stroke-width="4" opacity="0.85"/><path d="${d}" fill="none" stroke="#111" stroke-width="1.6" stroke-dasharray="6 4"/>`; };
function legend(box, low, high, colour) { const row = make("div", box, "say"), b = document.createElement("span"); Object.assign(b.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)", background: `linear-gradient(90deg, ${range(0, 10, 1).map((u) => css(colour(u / 10))).join(",")})` }); row.append(low, b, high); return row; }
const stops = (parent, words, js, first, act) => { const s = slider(parent, words, 0, js.length - 1, 1, js.indexOf(first), (i) => `${js[i]}`); s.input.oninput = () => { s.put(); act(); }; return s; };

// ---- what the satellites saw (real)
function data(box, alt) {
  let k = 24; const n = REAL.length / 4;
  const p = plot(make("div", box), alt, (W) => { const b = chart(W); let s = picture(b, () => (dark() ? [30, 34, 38] : [247, 249, 249])); for (let i = n - 1; i >= 0; i--) { const [x, y, t, h] = REAL.subarray(4 * i, 4 * i + 4); if (t / 1000 <= k) s += `<circle cx="${b.X(x / 1000 - 40).toFixed(1)}" cy="${b.Y(y / 1000 + 40).toFixed(1)}" r="${W < 500 ? 1.4 : 2}" fill="${css(waves((h / 1000 - 1) / 13))}"/>`; } return [b.H, s + track(b) + grid(b)]; });
  const go = choose(box, [[24, "The last 24 hours"], [12, "The last 12 hours"], [3, "The last 3 hours"]], 24, (q) => { k = q; p.redraw(); tell(); });
  legend(box, "1 m", "14 m high", waves); const out = make("div", box, "say");
  const tell = () => { let c = 0, top = 0; for (let i = 0; i < n; i++) if (REAL[4 * i + 2] / 1000 <= k) { c++; top = Math.max(top, REAL[4 * i + 3] / 1000); } say(out, [count(c)], " readings, the highest waves are ", [metre(top)], ". The dashed line is the way of the ship."); };
  themed(() => p.redraw()); go();
}

// ---- one pass of one satellite, sixteen readings (exact, computed here)
const KM = DATA.pass, LINE = range(0, 2800, 20), M = KM.length, MID = KM.reduce((s, q) => s + q[1], 0) / M;
const cov = (a, b) => { const r = (Math.sqrt(3) * Math.abs(a - b)) / REACH; return SIZE * SIZE * (1 + r) * Math.exp(-r); }, dotp = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
function solverRun(kind) {   // after each step: the guess and the total variance on the line
  const A = KM.map((a, i) => KM.map((b, j) => cov(a[0], b[0]) + (i === j ? NOISE * NOISE : 0))), y = KM.map((q) => q[1] - MID), K = LINE.map((x) => KM.map((q) => cov(x, q[0]))), mul = (v) => A.map((row) => dotp(row, v));
  let r = y.slice(); const left = A.map((row, i) => row[i]), kept = [], states = [{ m: LINE.map(() => 0), v: LINE.map(() => SIZE * SIZE), used: [] }], used = [];
  for (let j = 0; j < M; j++) {
    let s; if (kind === "cg") s = r.slice(); else { const i = left.reduce((a, v, q) => (v > left[a] + 1e-9 ? q : a), 0); s = KM.map((_, q) => +(q === i)); used.push(i); }
    for (let twice = 0; twice < 2; twice++) for (const o of kept) { const c = dotp(o.As, s); s = s.map((v, i) => v - c * o.s[i]); }
    let As = mul(s); const n = Math.sqrt(dotp(s, As)); s = s.map((v) => v / n); As = As.map((v) => v / n); kept.push({ s, As }); const g = dotp(s, y); r = r.map((v, i) => v - g * As[i]); As.forEach((v, i) => (left[i] -= v * v));
    const last = states[j], q = K.map((row) => dotp(row, s)); states.push({ m: last.m.map((v, i) => v + g * q[i]), v: last.v.map((v, i) => v - q[i] * q[i]), used: used.slice(), s });
  }
  return states;
}
function one(box, alt) {
  let kind = "cg"; const runs = { cg: solverRun("cg"), read: solverRun("read") }, tools = make("div", box, "tools"), J = slider(tools, "Steps", 0, M, 1, 1, (v) => `${v} of ${M}`), end = runs.cg[M];
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 300, [0, 2800], [0, 17], { yticks: [0, 5, 10, 15], x: "distance along the pass, km", y: "height of the waves, m" }), xs = LINE.map(f.X), now = runs[kind][J.value], at_ = (v) => f.Y(clamp(v + MID, 0, 17)), sd = now.v.map((v) => Math.sqrt(Math.max(v, 0))), in_ = end.v.map((v) => Math.sqrt(Math.max(v, 0)));
    let s = f.s + fill(area(xs, now.m.map((m, i) => at_(m + 2 * sd[i])), now.m.map((m, i) => at_(m - 2 * sd[i]))), "f1", 0.25) + fill(area(xs, now.m.map((m, i) => at_(m + 2 * in_[i])), now.m.map((m, i) => at_(m - 2 * in_[i]))), "f4", 0.38);
    s += line(path(xs, end.m.map(at_)), "ink", 1.4, 'stroke-dasharray="5 4"') + line(path(xs, now.m.map(at_)), "f4", 2.4);
    return [300, s + KM.map((q, i) => (kind === "read" && !now.used.includes(i) ? `<circle cx="${f.X(q[0])}" cy="${f.Y(q[1])}" r="4" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>` : dot(f.X(q[0]), f.Y(q[1]), "ink", 4.2))).join("")]; });
  const go = choose(box, WAYS.slice(0, 2), "cg", (q) => { kind = q; draw(); });
  key(box, [["f4", "the guess so far"], ["ink", "the finished answer"], ["f4", "unsure because of the data", "band"], ["f1", "unsure because we stopped", "band"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { p.redraw(); const now = runs[kind][J.value], d = now.m.map((v, i) => Math.abs(v - end.m[i])), i = d.indexOf(Math.max(...d)), w = Math.sqrt(Math.max(now.v[i] - end.v[i], 0)); say(out, J.value === 0 ? "Before the first step we only know the prior." : J.value === M ? "All 16 directions are used. The orange part is gone, and this is the exact answer." : kind === "cg" ? "Every step uses all 16 readings, but only one weighted sum of them." : "Only the filled dots were used. This is the exact answer for these readings.", ...(J.value && J.value < M ? [" The guess is off by at most ", [metre(d[i], 2)], ` (at ${count(LINE[i])} km), where the orange part alone says ± `, [metre(2 * w, 2)], "."] : [])); };
  J.input.oninput = () => { J.put(); draw(); }; go();
}

// ---- the map after some steps
function maps(box, alt) {
  let kind = "cg", view = "mean", tools, J; const holder = make("div", box);
  const p = plot(make("div", box), alt, (W) => { const b = chart(W), q = POL[kind], o = J.value * NX * NY, col = { mean: (k) => waves((q.mean[o + k] / 15 - 1) / 13), exact: (k) => waves((EXACT[k] / 15 - 1) / 13), work: (k) => unsure(Math.sqrt(Math.max(0, q.total[o + k] ** 2 - SURE[k] ** 2)) / 180), total: (k) => unsure(q.total[o + k] / 180) }[view]; return [b.H, picture(b, col) + track(b) + grid(b)]; });
  const g = choose(box, [["mean", "The guess"], ["work", "± from stopping"], ["total", "± in total"], ["exact", "The finished map"]], "mean", (q) => { view = q; show(); }), h = choose(box, WAYS, "cg", (q) => { kind = q; holder.replaceChildren(); tools = make("div", holder, "tools"); J = stops(tools, "Steps", POL[q].js, { cg: 10, read: 100, both: 310 }[q], show); show(); });
  const a = legend(box, "1 m", "14 m high", waves), c = legend(box, "± 0 m", "± 1.8 m (one standard deviation)", unsure), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const show = () => { if (!J) return; p.redraw(); const high = view === "mean" || view === "exact"; a.style.display = high ? "" : "none"; c.style.display = high ? "none" : ""; const q = POL[kind], j = q.js[J.value]; say(out, `After ${j} steps the guess is typically off by `, [metre(q.off[j], 2)], ", and the part of the error bar from stopping is ", [metre(q.work[j], 2)], "."); };
  themed(() => p.redraw()); h(); g();
}

// ---- how the two parts of the error bar change with the steps
function split(box, alt) {
  let kind = "cg"; const FLOOR = DATA.floor, LOG = (v) => Math.log10(clamp(v, 0.01, 3));
  const p = plot(make("div", box), alt, (W) => { const q = POL[kind], n = q.off.length - 1, f = frame(W, 300, [0, n], [-2, 0.5], { yticks: [], xticks: range(0, n, n > 500 ? 250 : n > 250 ? 60 : 50).map((v) => [v, `${v}`]), x: "steps", y: "m, typical over the sea (each line is ten times the one below)", left: 40 }); let s = f.s; for (const v of [0.01, 0.1, 1]) s += `<line x1="${f.L}" x2="${W - 6}" y1="${f.Y(LOG(v))}" y2="${f.Y(LOG(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(LOG(v)) + 4, `${v}`, "end"); const xs = q.off.map((_, i) => f.X(i)), put = (v, c, w, m) => line(path(xs, v.map((u) => f.Y(LOG(u)))), c, w, m); return [300, s + `<line x1="${f.L}" x2="${W - 6}" y1="${f.Y(LOG(FLOOR))}" y2="${f.Y(LOG(FLOOR))}" stroke="var(--f4)" stroke-width="2"/>` + put(q.work, "f1", 2.4) + put(q.total_, "f2", 2, 'stroke-dasharray="6 4"') + put(q.off, "ink", 1.8) + (at_ != null ? `<line x1="${f.X(at_)}" x2="${f.X(at_)}" y1="18" y2="266" stroke="var(--muted)"/>` : "")]; });
  let at_ = null; const go = choose(box, WAYS, "cg", (q) => { kind = q; at_ = q === "cg" ? 20 : q === "read" ? 300 : 310; show(); });
  key(box, [["ink", "how far the guess is off"], ["f1", "the bar, from stopping"], ["f4", "the bar, from the data"], ["f2", "the bar, both"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const show = () => { p.redraw(); const q = POL[kind]; say(out, `After ${at_} steps: off by `, [metre(q.off[at_], 2)], ", bar from stopping ", [metre(q.work[at_], 2)], ", residual ", [num(q.residual[at_], 2)], ". The finished map is inside two of these bars on ", [`${num(100 * q.inside[at_], 0)} %`], " of the sea. Move over the plot to read other steps."); };
  hover(p.svg, (x) => { const n = POL[kind].off.length - 1, W = p.svg.clientWidth; at_ = Math.round(clamp((x - 40) / (W - 46), 0, 1) * n); show(); }, () => {}); go();
}

// ---- along the way of the ship
const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp((-z * z) / 2), q = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - q : q; };
function route(box, alt) {
  let kind = "cg", J; const n = DATA.route.length, D = range(0, n - 1, 1).map((i) => (2598 * i) / (n - 1)), holder = make("div", box);
  const now = () => { const q = POL[kind], o = J.value * n; return { m: D.map((_, i) => q.rmean[o + i] / 1000), sd: D.map((_, i) => q.rtot[o + i] / 1000) }; }, chance = (m, sd) => m.map((v, i) => 1 - phi((9 - v) / sd[i]));
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 290, [0, 2598], [0, 17], { yticks: [0, 5, 10, 15], x: "distance sailed from west to east, km", y: "height of the waves, m" }), xs = D.map(f.X), { m, sd } = now(), q = (v) => f.Y(clamp(v, 0, 17)); return [290, f.s + `<line x1="${f.L}" x2="${W - 6}" y1="${q(9)}" y2="${q(9)}" stroke="var(--ink)" stroke-dasharray="2 3"/>` + fill(area(xs, m.map((v, i) => q(v + 2 * sd[i])), m.map((v, i) => q(v - 2 * sd[i]))), "f1", 0.25) + fill(area(xs, m.map((v, i) => q(v + 2 * DATA.rdat[i])), m.map((v, i) => q(v - 2 * DATA.rdat[i]))), "f4", 0.38) + line(path(xs, DATA.rex.map(q)), "ink", 1.4, 'stroke-dasharray="5 4"') + line(path(xs, m.map(q)), "f4", 2.4)]; });
  const go = choose(box, WAYS, "cg", (q) => { kind = q; holder.replaceChildren(); J = stops(make("div", holder, "tools"), "Steps", POL[q].js, { cg: 40, read: 100, both: 310 }[q], show); show(); });
  key(box, [["f4", "the guess so far"], ["ink", "the finished answer"], ["f4", "from the data", "band"], ["f1", "from stopping", "band"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const show = () => { p.redraw(); const { m, sd } = now(), both = chance(m, sd), naive = chance(m, DATA.rdat), end = chance(DATA.rex, DATA.rdat), gap = naive.map((v, i) => Math.abs(v - end[i])), i = gap.indexOf(Math.max(...gap)), pc = (v) => `${num(100 * v, 0)} %`; say(out, `The worst place is at ${count(D[i])} km, where we guess `, [metre(m[i])], " and the finished answer is ", [metre(DATA.rex[i])], ". The chance of waves above 9 m is in the end ", [pc(end[i])], ". Now we say ", [pc(naive[i])], " if we ignore the missing work, and ", [pc(both[i])], " if we count it."); }; go();
}

// ---- how good the map is after so many seconds
function clock(box, alt) {
  let what = "off"; const END = DATA.finish, LOG = (v) => Math.log10(clamp(v, 0.005, 3)), X1 = Math.ceil(END);
  const both = POL.both, cg = POL.cg, few = DATA.fewer, runs = [["f2", cg.seconds.slice(1), (k) => cg[k].slice(1)], ["f1", both.seconds.slice(1), (k) => both[k].slice(1)], ["f3", few.map((p) => p.seconds), (k) => few.map((p) => p[k])]];
  const p = plot(make("div", box), alt, (W) => {
    const f = frame(W, 300, [0, X1], [LOG(0.005), 0.5], { yticks: [], xticks: range(0, X1, 1).map((v) => [v, `${v}`]), x: "seconds until the map is there", y: "m, typical over the sea (each line is ten times the one below)", left: 40 }), Y = (v) => f.Y(LOG(v));
    let s = f.s; for (const v of [0.01, 0.1, 1]) s += `<line x1="${f.L}" x2="${W - 6}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, Y(v) + 4, `${v}`, "end");
    s += `<line x1="${f.X(END)}" x2="${f.X(END)}" y1="18" y2="${Y(0.005)}" stroke="var(--ink)" stroke-dasharray="5 4"/>` + text(f.X(END) - 6, 32, "finished", "end");
    return [300, s + runs.map(([c, t, v]) => line(path(t.map(f.X), v(what).map(Y)), c, 2.2)).join("") + few.map((q) => dot(f.X(q.seconds), Y(q[what]), "f3", 4)).join("")];
  });
  const go = choose(box, [["off", "How far is the guess off?"], ["work", "What does the bar say?"]], "off", (q) => { what = q; p.redraw(); tell(); });
  key(box, [["f2", "whole-map steps"], ["f1", "300 readings, then steps"], ["f3", "fewer readings, solved to the end", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const tell = () => { const q = few.find((r) => r.every === 3); say(out, "Every third reading, solved to the end, takes ", [`${num(q.seconds)} s`], " and is ", [metre(q.off, 2)], " off. The part of its bar that comes from the readings left out is ", [metre(q.work, 2)], "."); }; go();
}

// ---- one satellite hidden at a time, on twelve days
function trust(box, alt) {
  let what = "inside"; const rows = DATA.trust, WAY = [["steps, usual bar", "f2"], ["steps, total bar", "f1"], ["every 2", "f3"]];
  const p = plot(make("div", box), alt, (W) => {
    const share = what === "inside", [lo, hi] = share ? [70, 100] : [0, 1], L = 88, X = (v) => L + ((clamp(v, lo, hi) - lo) / (hi - lo)) * (W - L - 16), H = rows.length * 24 + 40; let s = "";
    for (const v of share ? [70, 80, 90, 95, 100] : [0, 0.25, 0.5, 0.75, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="4" y2="${H - 32}" stroke="var(--${v === 95 ? "ink" : "rule"})"/>` + text(X(v), H - 16, share ? `${v}${W < 500 ? "" : " %"}` : `${v} m`);
    rows.forEach((r, i) => { const y = 16 + 24 * i, xs = WAY.map(([w]) => X((share ? 100 : 1) * r[w][what])); s += text(L - 8, y + 4, r.name, "end") + `<line x1="${Math.min(...xs)}" x2="${Math.max(...xs)}" y1="${y}" y2="${y}" stroke="var(--rule)" stroke-width="2"/>`; WAY.forEach(([w, c], k) => { if (share || k) s += dot(xs[k], y, c, 5); }); });
    return [H, s];
  });
  const go = choose(box, [["inside", "Is the bar honest?"], ["error", "Is the guess good?"]], "inside", (q) => { what = q; p.redraw(); });
  key(box, [["f2", "40 steps, usual bar", "dot"], ["f1", "40 steps, total bar", "dot"], ["f3", "every second reading", "dot"]]); go();
}
const FIGURES = { data, one, maps, split, route, clock, trust };
