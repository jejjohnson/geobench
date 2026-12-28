// ---- winds and heights over North America: places in 1000 km on a conformal map, winds in m/s, heights in m
const B = DATA.box, S = DATA.stations, FIT = DATA.fits, WIDE = B.x[1] - B.x[0], TALL = B.y[1] - B.y[0];
const stops = (R) => (u) => { const x = clamp(u, 0, 1) * (R.length - 1), k = Math.min(R.length - 2, Math.floor(x)); return mix(R[k], R[k + 1], x - k); };
const windy = (u) => (dark() ? stops([[24, 30, 38], [22, 62, 98], [30, 110, 140], [70, 160, 140]]) : stops([[248, 250, 251], [196, 222, 240], [128, 184, 220], [98, 190, 170]]))(u);
const signs = (v) => (dark() ? stops([[60, 150, 250], [26, 32, 40], [240, 110, 60]]) : stops([[42, 120, 214], [246, 246, 244], [224, 92, 44]]))((v + 1) / 2);
const arrow = (x, y, u, v, colour, w = 1.6, z = 1) => { const n = Math.hypot(u, v) * z; if (n < 0.6) return ""; const a = u / Math.hypot(u, v), b = -v / Math.hypot(u, v), X = x + a * n, Y = y + b * n, h = Math.min(6, 0.45 * n); return `<path d="M${x.toFixed(1)},${y.toFixed(1)}L${X.toFixed(1)},${Y.toFixed(1)}M${(X - h * (a - 0.5 * b)).toFixed(1)},${(Y - h * (b + 0.5 * a)).toFixed(1)}L${X.toFixed(1)},${Y.toFixed(1)}L${(X - h * (a + 0.5 * b)).toFixed(1)},${(Y - h * (b - 0.5 * a)).toFixed(1)}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linecap="round"/>`; };

// a Matérn-5/2 function: covariances of its value (0) and of its turned slopes, u = -∂y (1) and v = ∂x (2), at p with those at q
function bend(p, q, length) {
  const dx = p[0] - q[0], dy = p[1] - q[1], a = (Math.sqrt(5) * Math.hypot(dx, dy)) / length, e = Math.exp(-a), c = (5 / (3 * length ** 2)) * e, g = c * (1 + a), s = (c * 5) / length ** 2;
  return [[(1 + a + (a * a) / 3) * e, -g * dy, g * dx], [g * dy, g - s * dy * dy, s * dx * dy], [-g * dx, s * dx * dy, g - s * dx * dx]];
}
// g/f times the scale of the map: the wind for a slope of 1 m in 1000 km
const LAM = DATA.lambert, push = ([x, y]) => { const r = Math.hypot(x, LAM.r0 - y), lat = 2 * Math.atan((LAM.top / r) ** (1 / LAM.n)) - Math.PI / 2; return (9.80665e-6 / (2 * 7.2921e-5 * Math.sin(lat))) * ((LAM.n * r) / (6.371 * Math.cos(lat))); };
const flatPart = (kind, p, w, wide) => (kind === 0 ? [wide[0], wide[1] * p[0], wide[1] * p[1]] : kind === 1 ? [0, 0, -w * wide[1]] : [0, w * wide[1], 0]);
// one row for each number: { p: place, k: 0 height, 1 u, 2 v, w: push }
const P0 = DATA.prior, SAME = P0.wind ** 2, COV = {
  apart: (a, b) => (a.k === b.k ? SAME + FIT.apart.size ** 2 * bend(a.p, b.p, FIT.apart.length)[0][0] : 0),
  slope: (a, b) => { const s = FIT.slope, C = bend(a.p, b.p, s.length); return (a.k === b.k ? SAME : 0) + (s.size * s.length) ** 2 * (a.k === b.k ? C[3 - a.k][3 - a.k] : -C[1][2]); },
  turned: (a, b) => { const s = FIT.turned, f = flatPart(a.k, a.p, 1, [0, P0.wind]), g = flatPart(b.k, b.p, 1, [0, P0.wind]); return f[0] * g[0] + f[1] * g[1] + f[2] * g[2] + (s.size * s.length) ** 2 * bend(a.p, b.p, s.length)[a.k][b.k]; },
  balance: (a, b) => { const s = FIT.balance, wa = a.k ? a.w : 1, wb = b.k ? b.w : 1, f = flatPart(a.k, a.p, wa, [P0.height, P0.slope]), g = flatPart(b.k, b.p, wb, [P0.height, P0.slope]); let v = f[0] * g[0] + f[1] * g[1] + f[2] * g[2] + s.height_size ** 2 * wa * wb * bend(a.p, b.p, s.length)[a.k][b.k]; if (a.k && b.k) { const D = bend(a.p, b.p, s.rest_length), C = bend(a.p, b.p, s.other_length); v += (s.rest_size * s.rest_length) ** 2 * D[a.k][b.k] + (s.other_size * s.other_length) ** 2 * (a.k === b.k ? C[3 - a.k][3 - a.k] : -C[1][2]); } return v; },
};
function solved(kind, rows, values) { const K = COV[kind], s = FIT[kind], L = cholesky(rows.map((a, i) => rows.map((b, j) => (j > i ? 0 : K(a, b)) + (i === j ? (a.k ? s.noise : s.height_noise) ** 2 : 0)))), z = forward(L, values), w = z.slice(); for (let i = w.length - 1; i >= 0; i--) { w[i] /= L[i][i]; for (let j = 0; j < i; j++) w[j] -= L[i][j] * w[i]; } return (row) => rows.reduce((sum, r, i) => sum + w[i] * K(row, r), 0); }
// lines of equal value on a grid, by marching squares
function contours(V, nx, ny, step, X, Y) {
  let d = ""; const cut = (a, b, v) => (v - a) / (b - a);
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const a = V[j * nx + i], b = V[j * nx + i + 1], c = V[(j + 1) * nx + i + 1], e = V[(j + 1) * nx + i];
    for (let v = Math.ceil(Math.min(a, b, c, e) / step) * step; v <= Math.max(a, b, c, e); v += step) {
      const p = []; if (a < v !== b < v) p.push([i + cut(a, b, v), j]); if (b < v !== c < v) p.push([i + 1, j + cut(b, c, v)]); if (e < v !== c < v) p.push([i + cut(e, c, v), j + 1]); if (a < v !== e < v) p.push([i, j + cut(a, e, v)]);
      for (let k = 0; k + 1 < p.length; k += 2) d += `M${X(p[k][0]).toFixed(1)},${Y(p[k][1]).toFixed(1)}L${X(p[k + 1][0]).toFixed(1)},${Y(p[k + 1][1]).toFixed(1)}`;
    }
  }
  return d;
}

// ---- what one arrow says about the wind around it (live)
function one(box, alt) {
  const kinds = { apart: "u and v apart", slope: "A slope", turned: "A turned slope" }, L = 1, two = halves(box, Object.values(kinds)); let angle = 30; two[0].parentNode.style.gridTemplateColumns = "repeat(auto-fit, minmax(min(100%, 13rem), 1fr))";
  const plots = Object.keys(kinds).map((kind, n) => plot(two[n], alt, (W) => {
    const w = Math.min(W, 330), z = w / 4.4, X = (x) => w / 2 + x * z, Y = (y) => w / 2 - y * z, a = (angle * Math.PI) / 180, u = Math.cos(a), v = Math.sin(a); let s = `<rect x="0.5" y="0.5" width="${w - 1}" height="${w - 1}" fill="none" stroke="var(--rule)"/>`;
    for (const x of range(-2, 2, 0.4)) for (const y of range(-2, 2, 0.4)) { if (Math.hypot(x, y) < 0.1) continue; const C = bend([x, y], [0, 0], L), c = 5 / (3 * L * L), M = kind === "apart" ? [C[0][0], 0, C[0][0]] : kind === "turned" ? [C[1][1] / c, C[1][2] / c, C[2][2] / c] : [C[2][2] / c, -C[1][2] / c, C[1][1] / c], p = M[0] * u + M[1] * v, q = M[1] * u + M[2] * v, S0 = 0.42 * z; s += arrow(X(x) - (p * S0) / 2, Y(y) + (q * S0) / 2, p, q, "f4", 1.5, S0); }
    return [w, s + arrow(X(0) - (u * 0.7 * z) / 2, Y(0) + (v * 0.7 * z) / 2, u, v, "f1", 3.2, 0.7 * z)];
  }));
  key(box, [["f1", "the one reading"], ["f4", "the most likely wind around it"]]);
  const s = slider(make("div", box, "tools"), "Direction", 0, 360, 5, angle, (v) => `${v}°`); s.input.oninput = () => { angle = s.value; s.put(); plots.forEach((p) => p.redraw()); }; plots.forEach((p) => p.redraw());
}

// ---- a storm, seen by some of the balloons (live)
function map(box, alt) {
  let kind = "turned", storm = 0, off = new Set(), out = null; const nx = 57, ny = 43, gx = (i) => B.x[0] + (i * WIDE) / (nx - 1), gy = (j) => B.y[0] + (j * TALL) / (ny - 1);
  const pick = choose(box, DATA.storms.map((s, k) => [k, s.name]), storm, (k) => { storm = k; if (out) { hide(); p.redraw(); } });
  const live = () => S.map((_, i) => i).filter((i) => DATA.storms[storm].wind[i]), order = () => DATA.order.filter((i) => DATA.storms[storm].wind[i]);
  const tools = make("div", box, "tools"), many = slider(tools, "Balloons", 5, 65, 1, 40, (v) => `${v}`), hide = () => (off = new Set(order().slice(many.value)));
  const p = plot(make("div", box), alt, (W) => {
    const w = Math.min(W, 760), z = w / WIDE, h = TALL * z, X = (x) => (x - B.x[0]) * z, Y = (y) => h - (y - B.y[0]) * z, D = DATA.storms[storm], all = live(), used = all.filter((i) => !off.has(i)), rows = [], values = [];
    for (const i of used) { const w0 = push(S[i]); if (kind === "balance") { rows.push({ p: S[i], k: 0, w: w0 }); values.push(D.height[i] - P0.usual); } rows.push({ p: S[i], k: 1, w: w0 }, { p: S[i], k: 2, w: w0 }); values.push(...D.wind[i]); }
    const f = solved(kind, rows, values), wind = (q) => { const w0 = push(q); return [f({ p: q, k: 1, w: w0 }), f({ p: q, k: 2, w: w0 })]; }, U = [], H = [], hidden = kind === "turned" || kind === "balance";
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const q = [gx(i), gy(j)]; U.push(wind(q)); if (hidden) H.push(f({ p: q, k: 0, w: 1 })); }
    let s = picture(0, 0, w, h, nx - 1, ny - 1, (i, j) => windy(Math.hypot(...U[(ny - 2 - j) * nx + i]) / 60)), wrong = 0; const reach = Math.max(0.4, w / 760) * 0.95;
    for (const [name, L] of Object.entries(DATA.outlines)) s += `<path d="${L.map((r) => "M" + r.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("L")).join("")}" fill="none" stroke="var(--muted)" stroke-width="${name === "states" ? 0.4 : 0.9}" opacity="${name === "states" ? 0.5 : 0.8}"/>`;
    if (hidden) s += `<path d="${contours(H, nx, ny, kind === "balance" ? 60 : 6, (i) => (i * w) / (nx - 1), (j) => h - (j * h) / (ny - 1))}" fill="none" stroke="var(--f4)" stroke-width="1" opacity="0.75"/>`;
    else for (let j = 2; j < ny; j += 4) for (let i = 2; i < nx; i += 4) { const [u, v] = U[j * nx + i]; s += arrow((i * w) / (nx - 1), h - (j * h) / (ny - 1), u, v, "f4", 1, reach * 0.6); }
    for (const i of used) s += arrow(X(S[i][0]), Y(S[i][1]), ...D.wind[i], "ink", 1.5, reach) + dot(X(S[i][0]), Y(S[i][1]), "ink", 2.6);
    for (const i of all) if (off.has(i)) { const g = wind(S[i]); wrong += (g[0] - D.wind[i][0]) ** 2 + (g[1] - D.wind[i][1]) ** 2; s += arrow(X(S[i][0]), Y(S[i][1]), ...D.wind[i], "f1", 2.4, reach) + arrow(X(S[i][0]), Y(S[i][1]), ...g, "f2", 2, reach) + dot(X(S[i][0]), Y(S[i][1]), "f1", 3.4); }
    const n = all.length - used.length; if (out) say(out, `${used.length} balloons are used. `, ...(n ? [`At the ${n} hidden ones the wind is wrong by `, [`${num(Math.sqrt(wrong / n), 1)} m/s`], ", typically."] : ["None is hidden."]), " Tap a balloon to hide it or to bring it back.");
    return [h, s];
  });
  repaint(p); p.svg.addEventListener("click", (e) => { const [a, b] = at(p.svg, e), z = Math.min(p.svg.clientWidth, 760) / WIDE, near = live().map((i) => [Math.hypot((S[i][0] - B.x[0]) * z - a, TALL * z - (S[i][1] - B.y[0]) * z - b), i]).sort((q, r) => q[0] - r[0])[0]; if (near[0] < 22) { off.has(near[1]) ? off.delete(near[1]) : off.add(near[1]); p.redraw(); } });
  key(box, [["ink", "a balloon that is used"], ["f1", "a hidden one"], ["f2", "the prediction there"], ["f4", "lines of the hidden function, or the wind"]]); legend(box, "still", "60 m/s", (u) => windy(u));
  const go = choose(box, [["apart", "u and v apart"], ["slope", "A slope"], ["turned", "A turned slope"], ["balance", "… and the heights"]], kind, (k) => { kind = k; if (out) p.redraw(); }); out = quiet(box);
  many.input.oninput = () => { many.put(); hide(); p.redraw(); }; hide(); pick(); go(); p.redraw();
}

// ---- height, u and v: what each says about the others (live)
function blocks(box, alt) {
  let way = "balance"; const names = ["height", "wind to the east", "wind to the north"], short = ["h", "u", "v"], s = FIT.balance, n = 41, R = 2.6;
  const p = plot(make("div", box), alt, (W) => {
    const left = 34, gap = 8, c = Math.min((W - left - 2 * gap) / 3, 170), side = [0, 1, 2]; let S1 = "";
    for (const a of side) for (const b of side) {
      const x = left + b * (c + gap), y = 22 + a * (c + gap), own = [1, 5 / (3 * s.length ** 2), 5 / (3 * s.length ** 2)];
      S1 += picture(x, y, c, c, n, n, (i, j) => { const q = [((i + 0.5) / n - 0.5) * 2 * R, (0.5 - (j + 0.5) / n) * 2 * R], K = bend(q, [0, 0], way === "mix" ? FIT.mix.length : s.length); return signs(way === "mix" ? DATA.together[a][b] * K[0][0] : K[b][a] / Math.sqrt(own[a] * own[b])); }) + `<rect x="${x}" y="${y}" width="${c}" height="${c}" fill="none" stroke="var(--rule)"/>` + dot(x + c / 2, y + c / 2, "ink", 2.6);
      if (a === 0) S1 += text(x + c / 2, 14, W > 520 ? names[b] : short[b], "middle", "ink"); if (b === 0) S1 += text(left - 10, y + c / 2 + 4, short[a], "end", "ink");
    }
    return [22 + 3 * c + 2 * gap + 4, S1];
  });
  repaint(p); legend(box, "−1", "correlation 1", (u) => signs(2 * u - 1)); const out = make("div", box, "say");
  choose(box, [["balance", "From the physics"], ["mix", "A learned mix (15.2)"]], way, (k) => { way = k; p.redraw(); say(out, ...(k === "mix" ? ["The mix gives a height reading a correlation of ", [num(DATA.together[0][1], 2)], " with u and ", [num(DATA.together[0][2], 2)], " with v at the same place, and it can't have another shape. So it says nothing."] : ["A high reading of the height (first row) says: wind to the west on its south side, to the east on its north side. At the place itself it says ", ["nothing"], "."])); })();
}

// ---- how many balloons (measured)
function few(box, alt) {
  const F0 = DATA.few, C = F0.counts, lx = Math.log2, names = { slope: ["a slope", "f2"], apart: ["u and v apart", "f1"], turned: ["a turned slope", "f4"], balance: ["a turned slope, and the heights", "f3"] };
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 290, [lx(8.5), lx(66)], [0, 18], { left: 28, digits: 0, yticks: [0, 5, 10, 15], xticks: C.map((v) => [lx(v), num(v, 0)]), x: "balloons", y: "typical error of a hidden wind, m/s" }); return [290, F.s + Object.entries(names).map(([k, [, c]]) => line(path(C.map((v) => F.X(lx(v))), F0[k].map(F.Y)), c, 2.4) + C.map((v, i) => dot(F.X(lx(v)), F.Y(F0[k][i]), c, 4)).join("")).join("")]; });
  key(box, Object.values(names).map(([w, c]) => [c, w])); return p;
}

const FIGURES = { one, map, blocks, few };
