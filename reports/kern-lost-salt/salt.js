// ---- salinity and temperature: 500 samples that we learn from, 1,500 good and up to 1,500 rejected ones of new floats
const pair = (o) => { const w = Array.from(unpack(o.warm, Int16Array), (v) => v / 1000); return Array.from(unpack(o.salt, Int16Array), (v, i) => [34 + v / 1000, w[i]]); };
const LEARN = pair(DATA.pairs.learn), GOOD = pair(DATA.pairs.good), BAD = pair(DATA.pairs.bad), S = DATA.salt, T = DATA.warm, percent = (v) => `${num(100 * v, 0)} %`;
const axes = (W, H = 340) => frame(W, H, [32.2, 36.2], [0, 30], { yticks: [0, 10, 20, 30], xticks: [33, 34, 35, 36].map((v) => [v, `${v}`]), x: "salinity", y: "temperature, °C" });
const cloud = (f, P, colour, o = 0.5, r = 2.2) => P.filter(([s]) => s > 32.2 && s < 36.2).map(([s, t]) => `<circle cx="${f.X(s).toFixed(1)}" cy="${f.Y(t).toFixed(1)}" r="${r}" fill="var(--${colour})" fill-opacity="${o}"/>`).join("");
// the cells of the map where `on` is true, as one path
const cells = (f, on) => { const w = f.X(S[1]) - f.X(S[0]), h = f.Y(T[0]) - f.Y(T[1]), n = S.length; let d = ""; for (let j = 0; j < T.length; j++) for (let i = 0; i < n; i++) if (on(j * n + i)) { const a = i; while (i + 1 < n && on(j * n + i + 1)) i++; const y = Math.max(f.Y(T[j]) - h / 2, f.Y(30)), x = Math.max(f.X(S[a]) - w / 2, f.X(32.2)); d += `M${x.toFixed(1)},${y.toFixed(1)}H${Math.min(f.X(S[i]) + w / 2, f.X(36.2)).toFixed(1)}V${Math.min(f.Y(T[j]) + h / 2, f.Y(0)).toFixed(1)}H${x.toFixed(1)}Z`; } return d; };
const flagged = (f, on) => `<path d="${cells(f, on)}" fill="var(--f4)" fill-opacity="0.16"/>`;

// ---- the samples
function samples(box, alt) {
  const tools = make("div", box, "tools"), SHOWN = { learn: "Good, early floats", good: "Good, new floats", bad: "Rejected, new floats" }, COLOUR = { learn: "ink", good: "f1", bad: "f4" }; let id = "learn";
  const p = plot(box, alt, (W) => { const f = axes(W); return [340, f.s + (id === "learn" ? "" : cloud(f, LEARN, "ink", 0.18)) + cloud(f, { learn: LEARN, good: GOOD, bad: BAD }[id], COLOUR[id], 0.55)]; }), k = key(box, [["ink", "good samples to learn from", "dot"], ["f1", "good, new floats", "dot"], ["f4", "rejected later", "dot"]]), out = quiet(box), off = BAD.filter(([s]) => s < 32.2 || s > 36.2).length;
  choose(tools, Object.entries(SHOWN), id, (a) => { id = a; p.redraw(); say(out, a === "learn" ? "All that we learn from: a band. No rejected samples." : a === "good" ? "Good samples of floats that we have not seen. Most are in the same band." : `Samples that an expert rejected later. Many are in the band too. ${off} of ${count(BAD.length)} are so far off that they are not in the picture.`); })();
}

// ---- the one-class model, solved in the browser: min ½ aᵀKa with 0 ≤ a ≤ 1/(ν N), Σa = 1
const M = DATA.mean, D = DATA.sd, unit = ([s, t]) => [(s - M[0]) / D[0], (t - M[1]) / D[1]], bell = (p, q, l) => Math.exp(-((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) / (2 * l * l));
function oneClass(Z, length, share) {
  const n = Z.length, K = Z.map((p) => Float64Array.from(Z, (q) => bell(p, q, length))), top = 1 / (share * n), a = new Float64Array(n), g = new Float64Array(n), whole = Math.floor(share * n + 1e-9);
  for (let i = 0; i < whole; i++) a[i] = top; if (whole < n) a[whole] = Math.max(0, 1 - whole * top);
  for (let i = 0; i < n; i++) if (a[i]) for (let j = 0; j < n; j++) g[j] += a[i] * K[i][j];
  for (let step = 0; step < 200000; step++) {
    let i = -1, j = -1; for (let k = 0; k < n; k++) { if (a[k] < top * (1 - 1e-12) && (i < 0 || g[k] < g[i])) i = k; if (a[k] > 0 && (j < 0 || g[k] > g[j])) j = k; }
    if (g[j] - g[i] < 1e-5) break;
    const move = Math.min((g[j] - g[i]) / Math.max(2 - 2 * K[i][j], 1e-12), top - a[i], a[j]), all = move === a[j]; a[i] += move; a[j] = all ? 0 : a[j] - move; for (let k = 0; k < n; k++) g[k] += move * (K[i][k] - K[j][k]);
  }
  const free = range(0, n - 1, 1).filter((k) => a[k] > 0 && a[k] < top * (1 - 1e-12)), at = free.length ? free.reduce((s, k) => s + g[k], 0) / free.length : g.reduce((s, v, k) => (a[k] > 0 ? Math.max(s, v) : s), 0), on = range(0, n - 1, 1).filter((k) => a[k] > 0);
  return { on, at, f: (q) => { let s = 0; for (const k of on) s += a[k] * bell(Z[k], q, length); return s; }, old: g.filter((v) => v < at - 1e-4).length / n };
}
function fence(box, alt) {
  const LENGTHS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6, 2.5], SHARES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5], Z = LEARN.map(unit), GRID = T.flatMap((t) => S.map((s) => unit([s, t]))), Q = [GOOD, BAD].map((P) => P.map(unit)); let m, out, shares;
  const tools = make("div", box, "tools"), l = slider(tools, "Length ℓ", 0, LENGTHS.length - 1, 1, 4, (i) => `${LENGTHS[i]}`), v = slider(tools, "Planned share outside ν", 0, SHARES.length - 1, 1, 2, (i) => percent(SHARES[i]));
  const p = plot(box, alt, (W) => { const f = axes(W); return [340, f.s + flagged(f, (i) => out[i]) + cloud(f, LEARN, "ink", 0.35) + m.on.map((i) => { const [s, t] = LEARN[i]; return s > 32.2 && s < 36.2 ? `<circle cx="${f.X(s).toFixed(1)}" cy="${f.Y(t).toFixed(1)}" r="4" fill="none" stroke="var(--f1)" stroke-width="1.6"/>` : ""; }).join("")]; });
  key(box, [["ink", "good samples to learn from", "dot"], ["f1", "samples that hold the boundary", "dot"], ["f4", "outside", "band"]]); const said = quiet(box);
  const go = () => { m = oneClass(Z, LENGTHS[l.value], SHARES[v.value]); out = GRID.map((q) => m.f(q) < m.at); shares = Q.map((P) => P.filter((q) => m.f(q) < m.at).length / P.length); p.redraw(); say(said, "Outside: ", [percent(m.old)], " of the samples we learned from, ", [percent(shares[0])], " of the good ones of new floats, ", [percent(shares[1])], ` of the rejected ones. ${m.on.length} of 500 samples hold the boundary.`); };
  for (const s of [l, v]) s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- four rules at 5 % false alarms
function rules(box, alt) {
  const WAYS = { salinity: "Salinity alone", ellipse: "Ellipse", density: "Density", "one-class": "One-class" }, MAPS = Object.fromEntries(Object.entries(DATA.maps).map(([k, s]) => [k, unpack(s, Int8Array)])), tools = make("div", box, "tools"); let id = "ellipse";
  const p = plot(box, alt, (W) => { const f = axes(W); return [340, f.s + flagged(f, (i) => MAPS[id][i]) + cloud(f, GOOD, "f1", 0.35, 1.9) + cloud(f, BAD, "f4", 0.55, 1.9)]; });
  key(box, [["f1", "good, new floats", "dot"], ["f4", "rejected later", "dot"], ["f4", "flagged", "band"]]); const out = quiet(box);
  choose(tools, Object.entries(WAYS), id, (a) => { id = a; p.redraw(); say(out, "With 5 % false alarms, this rule finds ", [percent(DATA.caught[a])], " of the rejected samples of this draw."); })();
}

// ---- found against false alarms
function curve(box, alt) {
  const tools = make("div", box, "tools"), INKS = { "one-class": ["f4", "one-class"], density: ["f1", "density"], ellipse: ["f3", "ellipse"], salinity: ["muted", "salinity alone"] }, X = DATA.at; let sea = "Pacific";
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [0, 0.3], [0, 0.8], { yticks: [0, 0.2, 0.4, 0.6, 0.8].slice(0, 5), digits: 1, xticks: [0, 0.05, 0.1, 0.2, 0.3].map((v) => [v, `${Math.round(100 * v)} %`]), x: "good samples flagged by mistake", y: "share of the rejected samples found" }); return [300, f.s + line(path(X.map(f.X), X.map(f.Y)), "rule", 1.5) + plumb(f.X(t.value), f.Y(0), f.Y(0.8)) + Object.entries(INKS).map(([k, [c]]) => line(path(X.map(f.X), DATA.curves[sea][k].map(f.Y)), c, 2.4)).join("")]; });
  const t = slider(tools, "False alarms", 0, 0.3, 0.005, 0.05, (v) => `${num(100 * v, 1)} %`);
  key(box, [...Object.values(INKS), ["rule", "guessing"]]); const out = quiet(box), go = () => { p.redraw(); const j = Math.round(t.value / 0.005), c = DATA.curves[sea]; say(out, "Found: one-class ", [percent(c["one-class"][j])], ", density ", [percent(c.density[j])], ", ellipse ", [percent(c.ellipse[j])], ", salinity alone ", [percent(c.salinity[j])], "."); };
  t.input.oninput = () => { t.put(); go(); }; choose(tools, [["Pacific", "North Pacific"], ["Atlantic", "North Atlantic"]], sea, (a) => { sea = a; go(); })();
}

const FIGURES = { samples, fence, rules, curve };
