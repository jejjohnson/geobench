// ---- what the figures of chapter 21 share: maps of the country in squares, side by side, and dots on them
const both = (b, d = 2) => `${num(b[0], d)} to ${num(b[1], d)}`;
const SAY = { people: "People", trees: "Trees", steep: "Rough ground", height: "Height", crops: "Crops" }, UNIT = { people: "people in a km²", trees: "% under trees", steep: "m, spread of the heights", height: "m above the sea", crops: "% of the land" };
// where v lies between a and b, from 0 to 1, on a log axis
const lg = Math.log10, logs = (v, a, b) => Math.log(Math.max(v, a) / a) / Math.log(b / a);
const COUNTRY = (() => { const { row, column, side, low, towns, rim } = DATA.country, R = unpack(row, Uint8Array), C = unpack(column, Uint8Array), high = Math.max(...R) + 1, wide = Math.max(...C) + 1, index = new Int16Array(high * wide).fill(-1); R.forEach((r, i) => { index[r * wide + C[i]] = i; }); return { R, C, high, wide, side, low, index, rim, towns: Object.entries(towns), many: R.length, x: Array.from(C, (c) => low[0] + (c + 0.5) * side), y: Array.from(R, (r) => low[1] + (r + 0.5) * side) }; })();
const cellAt = (x, y) => { const c = Math.floor((x - COUNTRY.low[0]) / COUNTRY.side), r = Math.floor((y - COUNTRY.low[1]) / COUNTRY.side); return c >= 0 && r >= 0 && c < COUNTRY.wide && r < COUNTRY.high ? COUNTRY.index[r * COUNTRY.wide + c] : -1; };
const townOf = (x, y) => { const [d, n] = COUNTRY.towns.map(([n, [a, b]]) => [Math.hypot(a - x, b - y), n]).sort((a, b) => a[0] - b[0])[0]; return d < 6 ? n : `${num(d, 0)} km from ${n}`; };
const places = (s) => { const v = unpack(s, Int16Array), out = []; for (let i = 0; i < v.length; i += 2) out.push([v[i] / 10, v[i + 1] / 10]); return out; };
// maps side by side; `panels()` gives for each { title, ends: [low, high], tint(t), shade(c) in 0 to 1 or null, over(f) }
function country(parent, alt, panels, tall = 430) {
  const STEPS = 24, G = []; const plain = (t) => mix("f4", t);
  const p = plot(parent, alt, (W) => {
    const P = panels(), each = W / P.length, k = Math.min((each - 8) / (COUNTRY.wide * COUNTRY.side), tall / (COUNTRY.high * COUNTRY.side)), h = COUNTRY.side * k, T = P.some((q) => q.ends) ? 42 : 20; let s = "";
    P.forEach((q, n) => {
      const L = n * each + (each - COUNTRY.wide * h) / 2, X = (x) => L + (x - COUNTRY.low[0]) * k, Y = (y) => T + COUNTRY.high * h - (y - COUNTRY.low[1]) * k, tint = q.tint ?? plain, levels = Array.from({ length: STEPS + 1 }, () => ""), mid = n * each + each / 2; G[n] = { X, Y, k, L, T, h };
      s += text(mid, 11, q.title ?? "");
      if (q.ends) { const w = Math.min(120, each - 76); for (let i = 0; i < 24; i++) s += `<rect x="${(mid - w / 2 + (i * w) / 24).toFixed(1)}" y="20" width="${(w / 24 + 0.5).toFixed(1)}" height="8" style="fill:${tint(i / 23)}"/>`; s += text(mid - w / 2 - 4, 28, q.ends[0], "end") + text(mid + w / 2 + 4, 28, q.ends[1], "start"); }
      for (let c = 0; c < COUNTRY.many; c++) { const v = q.shade ? q.shade(c) : null; levels[v === null ? 0 : Math.round(clamp(v, 0, 1) * (STEPS - 1)) + 1] += `M${(L + COUNTRY.C[c] * h).toFixed(1)} ${(T + (COUNTRY.high - 1 - COUNTRY.R[c]) * h).toFixed(1)}h${(h + 0.3).toFixed(2)}v${(h + 0.3).toFixed(2)}h-${(h + 0.3).toFixed(2)}z`; }
      levels.forEach((d, i) => { if (d) s += `<path d="${d}" shape-rendering="crispEdges" style="fill:${i ? tint((i - 1) / (STEPS - 1)) : "var(--panel)"}"/>`; });
      s += COUNTRY.rim.map((r) => `<path d="${path(r.map((v) => X(v[0])), r.map((v) => Y(v[1])))}Z" fill="none" stroke="var(--muted)" stroke-width="0.9"/>`).join("") + (q.over ? q.over(G[n]) : "");
    });
    return [T + COUNTRY.high * h + 6, s];
  });
  p.svg.style.touchAction = "manipulation";
  const onPlace = (act) => { p.svg.style.cursor = "crosshair"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e); G.forEach((g, n) => { const a = COUNTRY.low[0] + (x - g.L) / g.k, b = COUNTRY.low[1] + COUNTRY.high * COUNTRY.side - (y - g.T) / g.k; if (cellAt(a, b) >= 0 && a >= COUNTRY.low[0] && a < COUNTRY.low[0] + COUNTRY.wide * COUNTRY.side) act(a, b, n); }); }); };
  return { ...p, G, onPlace };
}
const twoSides = (t) => mix(t < 0.5 ? "f4" : "f1", Math.abs(2 * t - 1)), hot = (t) => mix("f1", t);
const ringAt = (g, x, y, r) => `<circle cx="${g.X(x).toFixed(1)}" cy="${g.Y(y).toFixed(1)}" r="${r.toFixed(1)}" fill="none" stroke="var(--ink)" stroke-width="1.8"/>`;
// n places drawn from a map of the squares, spread inside them
function thrown(weight, n, u) { const sum = new Float64Array(weight.length); let s = 0; weight.forEach((w, i) => { s += w; sum[i] = s; }); return Array.from({ length: n }, () => { const v = u() * s; let a = 0, b = sum.length - 1; while (a < b) { const m = (a + b) >> 1; sum[m] < v ? (a = m + 1) : (b = m); } return [COUNTRY.x[a] + (u() - 0.5) * COUNTRY.side, COUNTRY.y[a] + (u() - 0.5) * COUNTRY.side]; }); }
