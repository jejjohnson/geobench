// ---- tutorial 5.3: counting particles
const D = DATA, S = D.gusts, U = D.station.wind, KGS = D.station.rate / 3600, AT = D.targets.map((t) => t.x), WHERE = AT.map((v) => `${count(v)} m`), TINT = { nose: "f1", pixel: "f4", strip: "f3", puff: "f2" };
const WORDS = { nose: "a nose: a box of 10 × 10 × 4 m", pixel: "a satellite's pixel of 30 m", strip: "all gas in a strip of 30 m" };
const howOff = (v) => (v >= 1 ? `a factor of ${num(1 + v, 1)}` : `± ${pc(v, v < 0.1 ? 1 : 0)}`), shares = [0.001, 0.01, 0.1, 1, 10].map((v) => [lg(v), v < 1 ? pc(v, v < 0.01 ? 1 : 0) : `× ${v}`]);

// ---- a run seen from above, with few particles and with many
function crowd(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), R = 21, C = 60, size = D.pixel, last = D.film; let seed = 4, way = 0, V, hit = null;
  const N = slider(tools, "particles", 1, 4, 0.25, 2.5, (v) => count(Number((10 ** v).toPrecision(2))));
  // gas in kg/m2. One moment: particles that left at any time are each somewhere by now.
  // Time spent: each is followed all the way, and every step of it counts
  const run = () => { const many = Number((10 ** N.value).toPrecision(2)), r = normals(seed * 104729), out = new Float32Array(R * C), per = 1 / (size * size); const put = (x, y, gas) => { const c = Math.floor(x / size), q = Math.floor(y / size + R / 2); if (c >= 0 && c < C && q >= 0 && q < R) out[q * C + c] += gas * per; };
    if (way === 0) for (let k = 0; k < many; k++) { const t = last * r.even(); put(U * t + spread(t, S.size[0], S.memory[0]) * r(), spread(t, S.size[1], S.memory[1]) * r(), (KGS * last) / many); }
    else { const step = 3, keep = S.memory.map((m) => Math.exp(-step / m)), kick = S.size.map((v, i) => v * Math.sqrt(1 - keep[i] ** 2)); for (let k = 0; k < many; k++) { let x = 0, y = 0, u = S.size[0] * r(), v = S.size[1] * r(); for (let t = 0; t < last; t += step) { const a = keep[0] * u + kick[0] * r(), b = keep[1] * v + kick[1] * r(); x += step * (U + (u + a) / 2); y += (step * (v + b)) / 2; u = a; v = b; put(x, y, (KGS * step) / many); } } }
    return out; };
  const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), p = (Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI)) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
  const exact = () => { const out = new Float32Array(R * C), step = 2; for (let t = step / 2; t < last; t += step) { const a = spread(t, S.size[0], S.memory[0]), b = spread(t, S.size[1], S.memory[1]), fx = range(0, C, 1).map((c) => phi((c * size - U * t) / a)), fy = range(0, R, 1).map((q) => phi(((q - R / 2) * size) / b)); for (let q = 0; q < R; q++) { const w = (fy[q + 1] - fy[q]) * KGS * step / (size * size); if (w > 1e-12) for (let c = 0; c < C; c++) out[q * C + c] += w * (fx[c + 1] - fx[c]); } } return out; };
  const truth = exact(); V = run(); const full = 2500;
  const go = scene(host, alt, R, C, (i) => Math.sqrt(D.ppm * (way === 2 ? truth : V)[i]), () => Math.sqrt(full), () => [], (r, c) => { hit = r * C + c; tell(); }); key(host, [["f1", "methane, seen from above; the leak is at the left edge", "dot"]]); const out = quiet(host);
  const tell = () => { let a = 0, b = 0; for (let c = 30; c < 37; c++) { const i = 10 * C + c; a += (V[i] / truth[i] - 1) ** 2; b++; } const off = Math.sqrt(a / b); say(out, way === 2 ? "The endless crowd, from the formula." : `${count(Number((10 ** N.value).toPrecision(2)))} particles: the pixels on the axis around 1 km are off by `, ...(way === 2 ? [] : [[howOff(off).replace("± ", "")], " of their true gas."])); if (hit != null) out.append(` Under your finger: ${short(Math.round(D.ppm * (way === 2 ? truth : V)[hit]))} ppm·m.`); };
  sliding([N], () => { V = run(); go(); tell(); }); pick(tools, ["one moment", "all the time spent", "endless particles"], 0, (k) => { way = k; if (k < 2) V = run(); go(); tell(); }); pick(tools, ["this run", "another run"], 0, (k) => { seed = k + 4; if (way < 2) V = run(); go(); tell(); });
}

// ---- the error against the number of particles
function price(box, alt) {
  const n = range(1, 6, 0.1).map((e) => 10 ** e);
  views(box, WHERE, 1, D.targets.map((T) => (h) => curves(h, alt, { x: n, log: true, first: nearest(n, D.usual), ticks: [10, 1e3, 1e5].map((v) => [v, count(v)]), xlab: "particles", ylab: "counting noise, share of the gas", y: [-3.2, 1.2], rows: shares, lines: () => Object.keys(WORDS).map((k) => ({ y: n.map((v) => lg(T.scatter[k] / Math.sqrt(v))), colour: TINT[k] })), keys: Object.keys(WORDS).map((k) => [TINT[k], WORDS[k]]), tell: (i) => { const v = Number(n[i].toPrecision(2)), e = (k) => T.scatter[k] / Math.sqrt(v); return [`${count(v)} particles, ${count(T.x)} m downwind: the nose is off by `, [howOff(e("nose"))], `, the pixel by ${howOff(e("pixel"))} and the strip by ${howOff(e("strip"))}.`]; } })));
}

// ---- wider boxes: less noise, more blur
function size(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), z = D.sizes, kinds = ["box", "bell"]; let a = 2, n = 1, kind = 0, go; const N = [1000, 10000, 100000];
  const parts = () => { const T = D.targets[a][kinds[kind]], noise = T.scatter.map((v) => v / Math.sqrt(N[n])), blur = T.off.map(Math.abs); return { noise, blur, all: noise.map((v, i) => Math.hypot(v, blur[i])) }; };
  go = curves(host, alt, { x: z, log: true, first: z.indexOf(1), ticks: [0.5, 1, 2, 4, 8].map((v) => [v, `${num(10 * v, 0)}`]), xlab: "width of the box, m", ylab: "error, share of the gas", y: [-3, 0.5], rows: shares.slice(0, 4), lines: () => { const p = parts(); return [{ y: p.noise.map(lg), colour: "f4", dash: true }, { y: p.blur.map(lg), colour: "f3", dash: true }, { y: p.all.map(lg), colour: "f1" }]; }, keys: [["f1", "both"], ["f4", "noise: too few in the box"], ["f3", "blur: the box is too wide"]], tell: (i) => { const p = parts(), b = p.all.indexOf(Math.min(...p.all)); return [`${num(10 * z[i], 0)} m wide: noise ${pc(p.noise[i], 1)}, blur ${pc(p.blur[i], 1)}, together `, [pc(p.all[i], 1)], `. Best of these sizes: ${num(10 * z[b], 0)} m, with ${pc(p.all[b], 1)}.`]; } });
  pick(tools, WHERE, a, (k) => { a = k; go(); }); pick(tools, N.map((v) => `${count(v)} particles`), n, (k) => { n = k; go(); }); pick(tools, ["boxes", "bells as wide"], 0, (k) => { kind = k; go(); });
}

// ---- how many particles for an error of a tenth
function needs(box, alt) {
  const ways = { nose: "count in the nose's box", wide: "count in the best wider box", puff: "every particle a small puff" }, tint = { nose: "f1", wide: "f3", puff: "f2" };
  views(box, WHERE.slice(1), 1, D.targets.slice(1).map((T) => (h) => rowsOf(h, alt, Object.keys(ways).map((k) => ({ words: ways[k], half: lg(T.tenth[k]), likely: [lg(T.tenth[k]), lg(T.tenth[k])], colour: tint[k], n: T.tenth[k] })), { first: 0, x: [1.5, 4.8], ticks: [100, 1000, 10000].map((v) => [lg(v), count(v)]), xlab: "particles for an error of 10 %", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`${about(Number(r.n.toPrecision(2)))} particles`], ` for an error of 10 % at the nose, ${count(T.x)} m downwind.`] })));
}

const FIGURES = { crowd, price, size, needs };
