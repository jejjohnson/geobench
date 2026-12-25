const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)), bits = (s) => { const b = bytes(s); return (i) => (b[i >> 3] >> (i & 7)) & 1; };
const LAND = bits(DATA.land), F = new Int16Array(bytes(DATA.floats).buffer), FLOATS = DATA.ids.map((id, i) => ({ id, lat: F[4 * i] / 100, lon: F[4 * i + 1] / 100, s: 34000 + F[4 * i + 2], drift: F[4 * i + 3] <= -9998 ? null : F[4 * i + 3] / 100, lost: F[4 * i + 3] === -9998 }));
// the grid of the error bars: every 2 degrees, only where it is deep enough
const NX = 85, NY = 50, INDEX = (() => { const b = bits(DATA.sea), at_ = new Int32Array(NX * NY).fill(-1); let n = 0; for (let i = 0; i < NX * NY; i++) if (b(i)) at_[i] = n++; at_.n = n; return at_; })(), M = INDEX.n;
const table = (s) => Float32Array.from(new Uint16Array(bytes(s).buffer), (v) => v / 500), SD = table(DATA.sd), OVER = table(DATA.over), STEPS = DATA.J;
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p)), css = (c) => `rgb(${c.map(Math.round)})`;
const dark = () => document.documentElement.classList.contains("dark"), PAPER = () => (dark() ? [28, 25, 23] : [255, 255, 255]);
const ramp = (stops) => (u) => { const v = clamp(u, 0, 1) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(v)); return mix(stops[k], stops[k + 1], v - k); };
const salty = ramp([[22, 48, 110], [42, 120, 170], [139, 190, 190], [240, 214, 150], [214, 108, 48]]), blur = ramp([[247, 243, 226], [178, 208, 196], [86, 154, 176], [44, 84, 140], [30, 28, 74]]);
const change = (v) => mix(dark() ? [90, 86, 82] : [214, 210, 204], v > 0 ? [235, 84, 32] : [42, 120, 214], Math.abs(v) / 40);
const place = (lat, lon) => `${num(Math.abs(lat), 0)}° ${lat < 0 ? "S" : "N"}, ${num(lon > 180 ? 360 - lon : lon, 0)}° ${lon > 180 ? "W" : "E"}`;
function picture(x, y, w, h, nx, ny, colour) { const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const q = colour(i, ny - 1 - j); if (q) { im.data.set(q, 4 * (j * nx + i)); im.data[4 * (j * nx + i) + 3] = 255; } } g.putImageData(im, 0, 0); return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated" href="${c.toDataURL()}"/>`; }
const chart = (W) => { const L = 30, w = W - L - 4, h = (w * 100) / 170; return { L, w, h, H: h + 28, X: (lon) => L + ((lon - 120) / 170) * w, Y: (lat) => 6 + ((60 - lat) / 100) * h, back: ([x, y]) => [60 - ((y - 6) / h) * 100, 120 + ((x - L) / w) * 170] }; };
const land = (b) => picture(b.L, 6, b.w, b.h, 340, 200, (i, j) => (LAND(j * 340 + i) ? (dark() ? [70, 66, 62] : [205, 202, 196]) : null));
const lines = (b) => `<rect x="${b.L}" y="6" width="${b.w}" height="${b.h}" fill="none" stroke="var(--rule)"/>` + [[150, "150° E"], [180, "180°"], [210, "150° W"], [240, "120° W"], [270, "90° W"]].map(([v, t]) => text(b.X(v), b.h + 22, t)).join("") + [-30, 0, 30].map((v) => text(b.L - 4, b.Y(v) + 4, `${Math.abs(v)}°`, "end")).join("");
function legend(box, low, high, colour) { const row = make("div", box, "say"), b = document.createElement("span"), paint = () => (b.style.background = `linear-gradient(90deg, ${range(0, 8, 1).map((u) => css(colour(u / 8))).join(",")})`); Object.assign(b.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)" }); row.append(low, b, high); paint(); new MutationObserver(paint).observe(document.documentElement, { attributeFilter: ["class"] }); return row; }
const repaint = (p) => new MutationObserver(() => p.redraw()).observe(document.documentElement, { attributeFilter: ["class"] });
const pressed = (box, words) => box.querySelectorAll("button[aria-pressed]").forEach((b) => b.setAttribute("aria-pressed", b.textContent === words));

// ---- the floats of one month (real)
function data(box, alt) {
  let k = "sent"; const colour = { sent: (f) => css(salty((f.s - 34440) / 260)), drift: (f) => (f.drift === null ? "none" : css(change(f.drift))) };
  const order = { sent: FLOATS, drift: [...FLOATS].sort((a, b) => Math.abs(a.drift) - Math.abs(b.drift)) };
  const p = plot(make("div", box), alt, (W) => { const b = chart(W), r = W < 500 ? 2.1 : 3; return [b.H, land(b) + order[k].map((f) => `<circle cx="${b.X(f.lon).toFixed(1)}" cy="${b.Y(f.lat).toFixed(1)}" r="${k === "drift" && Math.abs(f.drift) > 10 ? r + 1 : r}" fill="${colour[k](f)}" ${f.drift === null && k === "drift" ? 'stroke="var(--muted)"' : 'stroke="var(--paper)" stroke-width="0.4"'}/>`).join("") + lines(b)]; });
  const go = choose(box, [["sent", "What the floats sent"], ["drift", "What was wrong with it"]], "sent", (q) => { k = q; p.redraw(); tell(); });
  const a = legend(box, "34.44", "34.70", salty), c = legend(box, "0.04 too fresh", "0.04 too salty", (u) => change(80 * u - 40)), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const wrong = FLOATS.filter((f) => f.drift > 10).length, judged = FLOATS.filter((f) => f.drift !== null).length, lost = FLOATS.filter((f) => f.lost).length;
  const tell = () => { a.style.display = k === "sent" ? "" : "none"; c.style.display = k === "sent" ? "none" : ""; say(out, ...(k === "sent" ? [["1,440 floats"], ", each dot is the mean of its readings in January 2020. Some orange dots sit alone between blue ones. Tap one."] : ["The correction that an expert made later. ", [`${wrong} of ${count(judged)}`], ` floats were too salty by more than 0.01. Empty dots have no correction: the expert gave up on ${lost} of them, and the others are not judged yet.`])); };
  p.svg.addEventListener("click", (e) => { const b = chart(p.svg.clientWidth), [x, y] = at(p.svg, e), d = (f) => Math.hypot(b.X(f.lon) - x, b.Y(f.lat) - y), f = FLOATS.reduce((u, v) => (d(v) < d(u) ? v : u)); if (d(f) < 20) say(out, `Float ${f.id} at ${place(f.lat, f.lon)}: it sent `, [num(f.s / 1000, 3)], ". ", ...(f.drift === null ? [f.lost ? "The expert could not correct it, and threw its salinity away." : "It is not judged yet."] : ["Later the expert found it ", [Math.abs(f.drift) < 1 ? "fine" : `${num(Math.abs(f.drift) / 1000, 3)} too ${f.drift > 0 ? "salty" : "fresh"}`], "."])); });
  repaint(p); go();
}

// ---- multiplications for M error bars, counted
const power = (v) => { const e = Math.floor(Math.log10(v) + 1e-9), sup = [..."" + e].map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join(""), a = v / 10 ** e; return a < 1.05 ? `10${sup}` : `${num(a, 1)} × 10${sup}`; };
function cost(box, alt) {
  const tools = make("div", box, "tools"), n = slider(tools, "Readings", 3, 6, 0.01, Math.log10(4570), (v) => count(Number((10 ** v).toPrecision(3)))), m = slider(tools, "Error bars", 0, 9, 0.05, Math.log10(188209), (v) => count(Number((10 ** v).toPrecision(2)))), J = 400, S = 100, IT = 60;
  const WAYS = [["ink", "keep the factor", (N) => [N ** 3 / 3, N * N / 2]], ["f4", "a new solve for each place", (N) => [0, IT * N * N]], ["f1", "keep 400 Lanczos steps", (N) => [J * N * N + J * J * N, J * N]], ["f3", "keep 100 misses", (N) => [S * IT * N * N, S * N]]];
  const p = plot(make("div", box), alt, (W) => { const N = 10 ** n.value, lo = 6, hi = 20, H = 300, f = frame(W, H, [0, 9], [lo, hi], { yticks: [], xticks: [[0, "1"], [3, "1,000"], [6, "1 million"], [8.6, "10⁹"]], x: "error bars that we ask for", y: "multiplications", left: 44 }), xs = range(0, 90, 1).map((v) => v / 10); let s = f.s + [8, 11, 14, 17].map((v) => `<line x1="44" x2="${W - 6}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(38, f.Y(v) + 4, power(10 ** v), "end")).join("") + `<line x1="${f.X(m.value)}" x2="${f.X(m.value)}" y1="18" y2="${H - 34}" stroke="var(--muted)" stroke-dasharray="3 4"/>`;
    for (const [c, , w] of WAYS) { const [a, b] = w(N), q = (v) => f.Y(clamp(Math.log10(a + b * 10 ** v), lo, hi)); s += line(path(xs.map(f.X), xs.map(q)), c, 2.4) + dot(f.X(m.value), q(m.value), c, 4.5); } return [H, s]; });
  key(box, WAYS.map(([c, w]) => [c, w])); const out = make("div", box, "say"); out.style.minHeight = "5.4em";
  const draw = () => { p.redraw(); const N = 10 ** n.value, K = 10 ** m.value, r = WAYS.map(([, w, g]) => [w, g(N)[0] + g(N)[1] * K]).sort((a, b) => a[1] - b[1]); say(out, "The fewest here: ", [r[0][0]], `, with ${power(r[0][1])}. The most: `, [r[3][0]], `, with ${power(r[3][1])}. The factor needs ${N ** 2 * 8 > 1e12 ? num((N ** 2 * 8) / 1e12, 1) + " TB" : N ** 2 * 8 > 1e9 ? num((N ** 2 * 8) / 1e9, 1) + " GB" : num((N ** 2 * 8) / 1e6, 0) + " MB"} of memory.`); };
  for (const s of [n, m]) s.input.oninput = () => { s.put(); draw(); }; draw();
}

// ---- the error bar after J Lanczos steps (computed)
function steps(box, alt) {
  let k = "love", cell = INDEX[29 * NX + 30], spot = [19, 181]; const tools = make("div", box, "tools"), j = slider(tools, "Lanczos steps", 0, STEPS.length - 1, 1, 3, (v) => STEPS[v]);
  const value = (c) => (k === "exact" ? SD[c] : OVER[j.value * M + c]);
  const p = plot(make("div", box), alt, (W) => { const b = chart(W), [la, lo] = spot; return [b.H, picture(b.L, 6, b.w, b.h, NX, NY, (i, q) => { const c = INDEX[q * NX + i]; return c < 0 ? null : k === "ratio" ? blur((OVER[j.value * M + c] / SD[c] - 1) / 2) : blur(value(c) / 34); }) + land(b) + lines(b) + `<circle cx="${b.X(lo)}" cy="${b.Y(la)}" r="6" fill="none" stroke="#fff" stroke-width="4"/><circle cx="${b.X(lo)}" cy="${b.Y(la)}" r="6" fill="none" stroke="#c2187f" stroke-width="2.4"/>`]; });
  const go = choose(box, [["love", "After these steps"], ["exact", "The exact one"], ["ratio", "How many times too large"]], "love", (q) => { k = q; draw(); });
  const one = legend(box, "0", "0.034", blur), two = legend(box, "exact", "3 times", blur);
  const below = plot(make("div", box), "The error bar at the marked place against the number of Lanczos steps", (W) => { const lg = STEPS.map(Math.log10), f = frame(W, 210, [1, 3], [0, 36], { yticks: [0, 10, 20, 30], xticks: [[1, "10"], [2, "100"], [Math.log10(400), "400"], [3 - 0.06, "1,000"]], x: "Lanczos steps", y: "error bar at the marked place, 0.001" }), xs = lg.map(f.X), up = STEPS.map((_, i) => OVER[i * M + cell]); return [210, f.s + `<line x1="${f.X(1)}" x2="${f.X(3)}" y1="${f.Y(SD[cell])}" y2="${f.Y(SD[cell])}" stroke="var(--ink)" stroke-width="1.8" stroke-dasharray="5 4"/>` + line(path(xs, up.map(f.Y)), "f1", 2.4) + dot(xs[j.value], f.Y(up[j.value]), "f1", 5)]; });
  key(box, [["f1", "from the Lanczos steps"], ["ink", "the exact one (dashed)"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const middle = (v) => [...v].sort((a, b) => a - b)[v.length >> 1], ratios = STEPS.map((_, i) => middle(range(0, M - 1, 1).map((c) => OVER[i * M + c] / SD[c])));
  const draw = () => { one.style.display = k === "ratio" ? "none" : ""; two.style.display = k === "ratio" ? "" : "none"; p.redraw(); below.redraw(); say(out, `At ${place(...spot)} the error bar is `, [num(OVER[j.value * M + cell] / 1000, 4)], ` after ${STEPS[j.value]} steps, and exactly `, [num(SD[cell] / 1000, 4)], ". Over the whole map it is typically ", [num(ratios[j.value], 2)], " times too large."); };
  p.svg.addEventListener("click", (e) => { const [la, lo] = chart(p.svg.clientWidth).back(at(p.svg, e)), i = Math.floor((lo - 120) / 2), q = Math.floor((la + 40) / 2), c = i >= 0 && i < NX && q >= 0 && q < NY ? INDEX[q * NX + i] : -1; if (c < 0) return; cell = c; spot = [2 * q - 39, 2 * i + 121]; draw(); });
  j.input.oninput = () => { j.put(); if (k === "exact") { k = "love"; pressed(box, "After these steps"); } draw(); }; repaint(p); go();
}

// ---- random estimates of the error bar along 179° W (real runs)
function probes(box, alt) {
  let k = "signs"; const D = DATA.line, tools = make("div", box, "tools"), l = slider(tools, "Solves", 0, 4, 1, 2, (v) => count(D.L[v]));
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 270, [-40, 60], [-12, 36], { yticks: [0, 10, 20, 30], xticks: [[-30, "30° S"], [0, "0°"], [30, "30° N"], [58, "60° N"]], x: "along 179° W, from south to north", y: "error bar, 0.001" }), xs = D.lat.map(f.X); let s = f.s;
    if (k === "signs") { D.signs[l.value].forEach((v, i) => { s += v < 0 ? text(xs[i], f.Y(-4) + 4, "×", "middle", "ink") : dot(xs[i], f.Y(clamp(Math.sqrt(v), 0, 36)), "f2", 4); }); s += text(f.X(-39), f.Y(-9.5) + 3, "× = a negative variance, no error bar at all", "start"); }
    else s += line(path(xs, D.misses[l.value].map((v) => f.Y(clamp(v, 0, 36)))), "f3", 1.6) + D.misses[l.value].map((v, i) => dot(xs[i], f.Y(clamp(v, 0, 36)), "f3", 3.4)).join("");
    return [270, s + line(path(xs, D.sd.map(f.Y)), "ink", 2.2, 'stroke-dasharray="5 4"')]; });
  const go = choose(box, [["signs", "Random signs"], ["misses", "Spread of the misses"]], "signs", (q) => { k = q; draw(); }); key(box, [["ink", "the exact error bar (dashed)"], ["f2", "from random signs", "dot"], ["f3", "from the misses", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, `With ${count(D.L[l.value])} solves, on the whole map: `, ...(k === "signs" ? [[`${num(DATA.neg[l.value], 0)} %`], " of the variances come out negative."] : ["the error bars are off by ", [`${num(DATA.off[l.value], 0)} %`], " on average, and none is negative."])); }; l.input.oninput = () => { l.put(); draw(); }; go();
}

// ---- six floats, checked in four ways (real)
function without(box, alt) {
  let q = 0; const SIX = DATA.six, NAMES = ["all readings", "without this reading", "without this float", "+ without suspicious"], SHORT = ["all", "− reading", "− float", "− suspicious"];
  const p = plot(make("div", box), alt, (W) => { const [, , , , fit, one, oneSd, all, allSd, rest, restSd, truth] = SIX[q], f = frame(W, 280, [0, 4], [-32, 82], { yticks: [-20, 0, 20, 40, 60, 80], xticks: (W < 620 ? SHORT : NAMES).map((w, i) => [i + 0.5, w]), x: "what the model was allowed to see", y: "sent minus predicted, 0.001" }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(4)}" y1="${f.Y(truth)}" y2="${f.Y(truth)}" stroke="var(--f1)" stroke-width="2.4" stroke-dasharray="6 4"/>`;
    [[fit, 0], [one, oneSd], [all, allSd], [rest, restSd]].forEach(([v, sd], i) => { const x = f.X(i + 0.5); if (sd) s += `<line x1="${x}" x2="${x}" y1="${f.Y(clamp(v - 2 * sd, -32, 82))}" y2="${f.Y(clamp(v + 2 * sd, -32, 82))}" stroke="var(--f4)" stroke-width="7" opacity="0.35"/>`; s += dot(x, f.Y(v), "f4", 6); }); return [280, s]; });
  const g = spaced(box), all = SIX.map((r, i) => button(g, `${r[0]}`, () => { q = i; draw(); })); key(box, [["f4", "miss, with two error bars", "dot"], ["f1", "what the expert took off later (dashed)"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const draw = () => { all.forEach((b, i) => b.setAttribute("aria-pressed", i === q)); p.redraw(); const [id, n, la, lo, , , , , , miss, sd, truth] = SIX[q], loud = miss > 1.65 * sd; say(out, `Float ${id} at ${place(la, lo)}, ${n} readings. Against the floats that we trust, the miss is `, [`${num(miss, 0)} ± ${num(sd, 0)}`], ". The expert took off ", [num(Math.abs(truth) < 0.5 ? 0 : truth, 0)], Math.abs(truth) < 3 ? (loud ? ". We would blame it, and it is fine." : ". The float is fine.") : "."); }; draw();
}

// ---- the alarm on the floats of January 2020 (real)
function found(box, alt) {
  let k = 2; const R = new Int16Array(bytes(DATA.judged).buffer), n = R.length / 7, rows = range(0, n - 1, 1).map((i) => Array.from(R.subarray(7 * i, 7 * i + 7), (v) => v / 100)), WAYS = [["0", "Median of 20 neighbours"], ["1", "Model, without the float"], ["2", "Model, also without suspicious"]];
  const bad = rows.filter((r) => r[0] > 10), fine = rows.filter((r) => Math.abs(r[0]) < 3), tools = make("div", box, "tools"), rate = slider(tools, "Fine floats that we blame", 1, 20, 1, 5, (v) => `${v} %`);
  const bar = () => { const v = fine.map((r) => r[4 + k]).sort((a, b) => a - b), at_ = (1 - rate.value / 100) * (v.length - 1), i = Math.floor(at_); return v[i] + (at_ - i) * (v[Math.min(i + 1, v.length - 1)] - v[i]); };
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 310, [-22, 82], [-62, 92], { yticks: [-40, 0, 40, 80], xticks: [[-20, "−20"], [0, "0"], [20, "20"], [40, "40"], [60, "60"], [80, "80"]], x: "what the expert took off later, 0.001", y: "what we found, 0.001" }), h = bar(); return [310, f.s + `<line x1="${f.X(-22)}" y1="${f.Y(-22)}" x2="${f.X(82)}" y2="${f.Y(82)}" stroke="var(--ink)" stroke-dasharray="5 4"/>` + rows.map((r) => dot(f.X(clamp(r[0], -22, 82)), f.Y(clamp(r[1 + k], -62, 92)), r[4 + k] > h ? "f1" : "muted", 2.4)).join("")]; });
  const go = choose(box, WAYS, "2", (q) => { k = +q; draw(); }); key(box, [["f1", "alarm", "dot"], ["muted", "no alarm", "dot"], ["ink", "found exactly what the expert found (dashed)"]]); const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const middle = (v) => [...v].sort((a, b) => a - b)[v.length >> 1], draw = () => { p.redraw(); const h = bar(); say(out, "We find ", [`${count(bad.filter((r) => r[4 + k] > h).length)} of the ${bad.length}`], ` bad floats and blame ${count(fine.filter((r) => r[4 + k] > h).length)} of the ${fine.length} fine ones. The size of a drift is typically off by `, [num(middle(bad.map((r) => Math.abs(r[1 + k] - r[0]))), 1)], "."); };
  rate.input.oninput = () => { rate.put(); draw(); }; go();
}
const FIGURES = { data, cost, steps, probes, without, found };
