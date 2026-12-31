// ---- the data, in km east and north of the corner of the box
const unpack = (s, Kind = Int16Array) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const EAST = 1022, NORTH = 890, DAY0 = Date.UTC(2024, 1, 5), date = (d) => new Date(DAY0 + d * 864e5).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const NX = 28, NY = 25, H = 50, MARGIN = 150, VIOLET = [138, 92, 208];
const TRACK = (() => { let all; return () => (all ??= { x: unpack(DATA.x), y: unpack(DATA.y), v: unpack(DATA.v), of: unpack(DATA.of) }); })();
const MAPS = (() => { let all; return () => (all ??= [unpack(DATA.mean), unpack(DATA.sd)]); })();
function node(kind, step, x, y) {   // the map (cm) between its nodes
  const A = MAPS()[kind], a = (x + MARGIN) / H, b = (y + MARGIN) / H, i = Math.floor(a), j = Math.floor(b), u = a - i, v = b - j, q = (p, r) => A[(step * NX + p) * NY + r] / 10;
  return (1 - u) * ((1 - v) * q(i, j) + v * q(i, j + 1)) + u * ((1 - v) * q(i + 1, j) + v * q(i + 1, j + 1));
}

// ---- shared by the figures of this page
const css = (c) => `rgb(${c.map(Math.round)})`;
const dark = () => document.documentElement.classList.contains("dark");
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p));
const PAPER = () => (dark() ? [28, 25, 23] : [255, 255, 255]), BLUE = [42, 120, 214], ORANGE = [235, 104, 52];
const signed = (u) => mix(PAPER(), u < 0 ? BLUE : ORANGE, Math.abs(u));   // −1 blue, 0 paper, 1 orange
function picture(x, y, w, h, nx, ny, colour, smooth = true) {
  const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const q = colour(i, j), k = 4 * (j * nx + i); if (q) { im.data.set(q, k); im.data[k + 3] = 255; } }
  g.putImageData(im, 0, 0);
  return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" ${smooth ? "" : 'style="image-rendering:pixelated"'} href="${c.toDataURL()}"/>`;
}
const two = (box, words, set, first = 0) => { const g = make("div", make("div", box, "tools"), "group"), all = words.map((w, i) => button(g, w, () => { all.forEach((b, k) => b.setAttribute("aria-pressed", k === i)); set(i); })); all[first].setAttribute("aria-pressed", true); };
const sheet = (n, m, v = 0) => Array.from({ length: n }, () => new Float64Array(m).fill(v));
function bar(box, low, high, colour) {
  const row = make("div", box, "say"), b = document.createElement("span"), paint = () => (b.style.background = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((u) => css(colour(u))).join(",")})`);
  Object.assign(b.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)" }); row.append(low, b, high); paint();
  new MutationObserver(paint).observe(document.documentElement, { attributeFilter: ["class"] }); return row;
}

const box_ = (W) => { const L = 40, w = W - L - 6, h = Math.min((w * NORTH) / EAST, 420), u = h === 420 ? (420 * EAST) / NORTH : w; return { L, w: u, h, T: 6, H: h + 34, X: (x) => L + (x / EAST) * u, Y: (y) => 6 + (1 - y / NORTH) * h }; };
const edges = (b) => { let s = `<rect x="${b.L}" y="${b.T}" width="${b.w}" height="${b.h}" fill="none" stroke="var(--rule)"/>`; for (const lon of [8, 11, 14, 17, 20]) s += text(clamp(b.X(((lon - 8) / 12) * EAST), 0, b.L + b.w - 10), b.T + b.h + 18, `${lon}° E`); for (const lat of [36, 38, 40, 42, 44]) s += text(b.L - 5, clamp(b.Y(((44 - lat) / 8) * NORTH) + 4, 14, 999), `${lat}°`, "end"); return s; };

const grey = () => (dark() ? [120, 116, 112] : [205, 205, 205]), shade = (v) => mix(grey(), v < 0 ? BLUE : ORANGE, Math.abs(v) / 60);

function data(box, alt) {
  let span = 3; const tools = make("div", box, "tools"), move = slider(tools, "Day", 0, 57, 3, 24, (v) => date(v));
  two(box, ["Three days", "Nine days"], (i) => { span = i ? 9 : 3; p.redraw(); });
  const p = plot(box, alt, (W) => {
    const b = box_(W), a = clamp(move.value - (span - 3) / 2, 0, 60 - span), T = TRACK(), seen = new Set(); let s = "", n = 0;
    for (let i = 0; i < T.x.length; i++) { const d = DATA.day[T.of[i]]; if (d < a || d >= a + span) continue; seen.add(T.of[i]); n++; s += `<circle cx="${b.X(T.x[i]).toFixed(1)}" cy="${b.Y(T.y[i]).toFixed(1)}" r="${W < 480 ? 2.4 : 3.4}" fill="${css(shade(T.v[i] / 10))}"/>`; }
    say(out, [`${date(a)} to ${date(a + span - 1)}`], `: ${seen.size} passes, ${n} readings.`); return [b.H, s + edges(b)];
  });
  bar(box, "60 cm low", "60 cm high", (u) => shade(120 * u - 60)); const out = make("div", box, "say"); move.input.oninput = () => { move.put(); p.redraw(); }; p.redraw();
  new MutationObserver(p.redraw).observe(document.documentElement, { attributeFilter: ["class"] });
}

function field(box, alt) {
  let kind = 0; const move = slider(make("div", box, "tools"), "Step", 0, 20, 1, 8, (v) => `${v + 1} of 21, ${date(3 * v)}`);
  two(box, ["The map", "Its error bar"], (i) => { kind = i; bars.forEach((e, k) => (e.style.display = k === i ? "" : "none")); p.redraw(); });
  const p = plot(box, alt, (W) => {
    const b = box_(W), n = 82, m = 72;
    return [b.H, picture(b.L, b.T, b.w, b.h, n, m, (i, j) => { const v = node(kind, move.value, ((i + 0.5) / n) * EAST, (1 - (j + 0.5) / m) * NORTH); return kind ? mix(PAPER(), VIOLET, v / 20) : signed(v / 60); }) + edges(b)];
  });
  const bars = [bar(box, "60 cm low", "60 cm high", (u) => signed(2 * u - 1)), bar(box, "0", "20 cm, one standard deviation", (u) => mix(PAPER(), VIOLET, u))]; bars[1].style.display = "none"; move.input.oninput = () => { move.put(); p.redraw(); };
  new MutationObserver(p.redraw).observe(document.documentElement, { attributeFilter: ["class"] });
}

function dial(box, alt) {
  const { days, score } = DATA.memory, us = days.map(Math.log), top = DATA.best.score, f_ = (u) => { const k = clamp(us.findIndex((v) => v >= u), 1, us.length - 1), w = (u - us[k - 1]) / (us[k] - us[k - 1]); return (1 - w) * score[k - 1] + w * score[k] - top; };
  const move = slider(make("div", box, "tools"), "Memory", us[0], us.at(-1), 0.001, Math.log(DATA.best.memory), (v) => `${num(Math.exp(v), Math.exp(v) < 10 ? 1 : 0)} days`);
  const p = plot(box, alt, (W) => {
    const f = frame(W, 250, [us[0], us.at(-1)], [-1300, 120], { yticks: [-1200, -900, -600, -300, 0], xticks: [0.5, 1, 3, 10, 30, 100, 300].map((d) => [Math.log(d), d]), x: "memory in time, days (log scale)", y: "nats, from the best memory", left: 52 });
    say(out, "Memory ", [`${num(Math.exp(move.value), 1)} days`], ": after one step of 3 days, ", [`${num(100 * Math.exp(-3 / Math.exp(move.value)), 1)} %`], " is left. Score ", [count(f_(move.value))], " nats."); return [250, f.s + line(path(us.map(f.X), score.map((v) => f.Y(v - top))), "f4", 2.5) + us.map((u, k) => dot(f.X(u), f.Y(score[k] - top), "f4", 2.5)).join("") + dot(f.X(move.value), f.Y(f_(move.value)), "f1", 5) + text(f.L + 4, 30, "← each step alone", "start") + text(W - 8, 30, "a random walk →", "end")];
  });
  const out = make("div", box, "say"); move.input.oninput = () => { move.put(); p.redraw(); }; p.redraw();
}

function hidden(box, alt) {
  let k = 0; two(box, DATA.passes.map((o) => `${o.name}, ${date(o.day)}`), (i) => { k = i; p.redraw(); });
  const p = plot(box, alt, (W) => {
    const o = DATA.passes[k], f = frame(W, 290, [0, 940], [-115, 100], { yticks: [-100, -50, 0, 50, 100], x: "distance along the pass, km", y: "sea level, cm from the mean" }), xs = o.km.map(f.X); let s = f.s;
    s += fill(area(xs, o.ours.map((v, i) => f.Y(v - 2 * o.bar[i])), o.ours.map((v, i) => f.Y(v + 2 * o.bar[i]))), "f4") + line(path(xs, o.three.map(f.Y)), "f1", 2) + line(path(xs, o.ours.map(f.Y)), "f4", 2.4); o.y.forEach((v, i) => (s += dot(xs[i], f.Y(v), "ink", 3)));
    say(out, "Error on this pass: space × time ", [`${num(o.errors[0])} cm`], ", three days ", [`${num(o.errors[1])} cm`], "."); return [290, s];
  });
  key(box, [["ink", "the hidden satellite", "dot"], ["f4", "space × time, with two standard deviations", "band"], ["f1", "one map from three days"]]); const out = make("div", box, "say"); p.redraw();
}

// ---- computed: the weights of one node's neighbours, −Λ_ij / Λ_ii
function neighbours(box, alt) {
  const tools = make("div", box, "tools"), mem = slider(tools, "Memory", 0, 4.6, 0.01, Math.log(20), (v) => `${num(Math.exp(v), Math.exp(v) < 10 ? 1 : 0)} days`), ran = slider(tools, "Range", 100, 600, 10, 300, (v) => `${v} km`), h = 50, gap = 3;
  const stencil = (dx, dy) => { const a = 4 + (8 * h * h) / ran.value ** 2, x = Math.abs(dx), y = Math.abs(dy); return x + y === 0 ? a * a + 4 : x + y === 1 ? -2 * a : x === 1 && y === 1 ? 2 : x + y === 2 ? 1 : 0; };
  const weight = (dt, dx, dy) => { const r = Math.exp(-gap / Math.exp(mem.value)); return dt === 0 && !dx && !dy ? null : (-(dt ? -r : 1 + r * r) * stencil(dx, dy)) / ((1 + r * r) * stencil(0, 0)); };
  const p = plot(box, alt, (W) => {
    const small = W < 520, pad = small ? 8 : 26, u = Math.min((W - 2 * pad) / 15, 46), left = (W - 15 * u - 2 * pad) / 2; let s = "";
    [-1, 0, 1].forEach((dt, k) => {
      const x0 = left + k * (5 * u + pad); s += text(x0 + 2.5 * u, 14, small ? ["before", "now", "after"][k] : ["3 days before", "the same step", "3 days after"][k], "middle", "ink");
      for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
        const w = weight(dt, i - 2, j - 2), x = x0 + i * u, y = 24 + j * u, me = w === null;
        s += `<rect data-w="${me ? "" : w}" data-t="${dt}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(u - 1.5).toFixed(1)}" height="${(u - 1.5).toFixed(1)}" rx="2" fill="${me ? "var(--ink)" : css(signed(Math.sign(w) * Math.sqrt(Math.abs(w) / 0.5)))}" stroke="var(--rule)"/>`;
        const c = [x + u / 2 - 0.75, y + u / 2 + 3.5]; if (me) s += `<text x="${c[0]}" y="${c[1]}" text-anchor="middle" style="fill:var(--paper);font-weight:700">?</text>`; else if (Math.abs(w) < 1e-12) s += text(...c, "×"); else if (!small) s += `<text x="${c[0]}" y="${c[1]}" text-anchor="middle" style="fill:var(--ink);font-size:10.5px">${num(w, 2)}</text>`;
      }
    });
    return [24 + 5 * u + 4, s];
  });
  const out = make("div", box, "say", "Point at a node to read its weight."); p.svg.style.touchAction = "pan-y";
  const read = (e) => { const { w, t } = e.target.dataset || {}; if (w === undefined) return; if (w === "") say(out, "This is the node that we want to guess."); else if (Math.abs(+w) < 1e-12) say(out, ["Not on the list"], ": once the others are known, it has nothing to add."); else say(out, "Weight ", [num(+w, 3)], +t ? " in another step." : " in the same step."); };
  p.svg.addEventListener("pointermove", read); p.svg.addEventListener("pointerdown", read); for (const q of [mem, ran]) q.input.oninput = () => { q.put(); p.redraw(); };
}

// ---- computed: a sum of two fields has a dense precision, the two stacked a sparse one
function inverse(A) { const n = A.length, M = A.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => +(i === j))]); for (let i = 0; i < n; i++) { let q = i; for (let r = i; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[q][i])) q = r; [M[i], M[q]] = [M[q], M[i]]; const d = M[i][i]; M[i] = M[i].map((v) => v / d); for (let r = 0; r < n; r++) if (r !== i) { const f = M[r][i]; if (f) M[r] = M[r].map((v, k) => v - f * M[i][k]); } } return M.map((r) => r.slice(n)); }
function stack(box, alt) {
  const n = 12, m = 3, r = 0.8, off = 0.5, noise = 0.3, chain = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? (i % (n - 1) ? 1 + r * r : 1) : Math.abs(i - j) === 1 ? -r : 0) / (1 - r * r))), pass = (i) => Math.floor(i / 4);
  const sum = inverse(inverse(chain).map((row, i) => row.map((v, j) => v + (pass(i) === pass(j) ? off * off : 0)))), q = 1 / (noise * noise);
  const both = Array.from({ length: n + m }, (_, i) => Array.from({ length: n + m }, (_, j) => (i < n && j < n ? chain[i][j] + (i === j ? q : 0) : i >= n && j >= n ? (i === j ? 1 / (off * off) + 4 * q : 0) : pass(Math.min(i, j)) === Math.max(i, j) - n ? q : 0)));
  const V = [["the sea alone, before the readings", chain], ["sea + offsets as one field, before the readings", sum], ["sea and offsets stacked, after the readings", both]]; let k = 0;
  two(box, ["The sea alone", "The sum as one field", "The two stacked"], (i) => { k = i; p.redraw(); });
  const p = plot(box, alt, (W) => {
    const [name, A] = V[k], N = A.length, S = Math.min(W - 8, 330), u = S / 15, x0 = (W - S) / 2, scale_ = (i, j) => Math.abs(A[i][j]) / Math.sqrt(A[i][i] * A[j][j]); let s = text(W / 2, 14, name, "middle", "ink"), count_ = 0;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const v = scale_(i, j), on = v > 1e-9; count_ += on; s += `<rect x="${(x0 + j * u).toFixed(1)}" y="${(24 + i * u).toFixed(1)}" width="${(u - 1.5).toFixed(1)}" height="${(u - 1.5).toFixed(1)}" fill="${on ? css(mix(PAPER(), i >= n || j >= n ? ORANGE : BLUE, 0.22 + 0.78 * Math.sqrt(v))) : "var(--paper)"}" stroke="var(--rule)" stroke-width="0.6"/>`; }
    say(out, [`${count_} of ${N * N}`], " entries are not zero", k === 1 ? ". Many are small, but none of them is zero." : k === 2 ? ". The three rows at the end are the offsets." : "."); return [24 + S + 4, s];
  });
  key(box, [["f4", "sea with sea"], ["f1", "with an offset"]]); const out = make("div", box, "say"); p.redraw();
}

// ---- computed: what elimination fills in, 120 nodes both times
function fillin(box, alt) {
  const near = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) <= 2 && Math.abs(a[2] - b[2]) <= 1, nodes = (nt, nx, ny) => { const out = []; for (let t = 0; t < nt; t++) for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) out.push([i, j, t]); return out; };
  const factor = (P) => { const n = P.length, L = sheet(n, n); let had = 0, all = 0; for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) if (near(P[i], P[j])) { L[i][j] = 1; had++; } for (let k = 0; k < n; k++) for (let i = k + 1; i < n; i++) if (L[i][k]) for (let j = k + 1; j <= i; j++) if (L[j][k] && !L[i][j]) L[i][j] = 2; for (const r of L) for (const v of r) all += v > 0; return { L, had, all, n }; };
  const M = [["one map, 12 × 10", factor(nodes(1, 12, 10))], ["4 steps of a map, 6 × 5", factor(nodes(4, 6, 5))]], row = make("div", box, "row keep");
  for (const [name, { L, had, all, n }] of M) { const c = make("div", row); make("b", c, "", name); const p = plot(c, alt + ": " + name, (W) => [W, `<rect width="${W}" height="${W}" fill="none" stroke="var(--rule)"/>` + picture(0, 0, W, W, n, n, (j, i) => (L[i][j] ? (L[i][j] === 1 ? BLUE : ORANGE) : null), false)]); new MutationObserver(p.redraw).observe(document.documentElement, { attributeFilter: ["class"] }); say(make("div", c, "say"), [count(had)], " entries in the precision, ", [count(all)], " in its factor"); }
  key(box, [["f4", "in the precision"], ["f1", "filled in by the factor"]]);
}

const FIGURES = { data, neighbours, stack, fillin, field, dial, hidden };
