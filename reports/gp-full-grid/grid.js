// ---- shared by the figures of this page
// base64 to numbers: whole numbers of 16 bits, `scale` to the unit
const open = (s, scale) => Array.from(new Int16Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer), (v) => v / scale);
const NONE = -999, DEPTH = DATA.depth, DAYS = DATA.days, FLAT = open(DATA.T, 100);
const TEMP = DEPTH.map((_, k) => FLAT.slice(k * DAYS, (k + 1) * DAYS).map((v) => (v * 100 === NONE ? null : v)));
const START = Date.UTC(1996, 5, 1);
const date = (n) => new Date(START + n * 864e5).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const MONTHS = [[30, "Jul 96"], [122, "Oct"], [214, "Jan 97"], [304, "Apr"], [395, "Jul"], [487, "Oct"], [579, "Jan 98"]];
const STOPS = [[4, 35, 51], [44, 51, 149], [116, 73, 146], [177, 95, 130], [235, 121, 88], [251, 180, 61], [232, 250, 91]];
const warm = (v) => { const u = clamp(v, 0, 1) * 6, i = Math.min(5, Math.floor(u)), a = STOPS[i], b = STOPS[i + 1]; return a.map((p, k) => Math.round(p + (u - i) * (b[k] - p))); };
const css = (c) => `rgb(${c})`;
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
// colours in a box of an SVG: `value(i, j)` for `nx` by `ny` cells, as one small picture
function picture(x, y, w, h, nx, ny, colour, smooth = true) {
  const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const q = colour(i, j), k = 4 * (j * nx + i); if (q) { im.data.set(q, k); im.data[k + 3] = 255; } }
  g.putImageData(im, 0, 0);
  return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" ${smooth ? "" : 'style="image-rendering:pixelated"'} href="${c.toDataURL()}"/>`;
}
function scale(box, low, high, unit) { const row = make("div", box, "say"), bar = document.createElement("span"); Object.assign(bar.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", background: `linear-gradient(90deg, ${STOPS.map(css).join(",")})` }); row.append(low, bar, high + " " + unit); return row; }
const two = (box, words, set, first = 0) => { const g = make("div", make("div", box, "tools"), "group"), all = words.map((w, i) => button(g, w, () => { all.forEach((b, k) => b.setAttribute("aria-pressed", k === i)); set(i); })); all[first].setAttribute("aria-pressed", true); };

// ---- the readings (real)
function data(box, alt) {
  let extra = 0;
  two(box, ["Ten complete depths", "Add the thermometer at 80 m"], (i) => { extra = i; p.redraw(); });
  const rows = () => DEPTH.map((d, k) => [d, k]).filter(([d]) => extra || d !== 80), L = 46, T = 8, B = 24, R = 4, H = 330;
  const p = plot(box, alt, (W) => {
    const r = rows(), h = (H - T - B) / r.length; let s = "";
    r.forEach(([d, k], i) => { s += picture(L, T + i * h, W - L - R, h - 1.5, DAYS, 1, (n) => (TEMP[k][n] === null ? null : warm((TEMP[k][n] - 7) / 22.5)), false) + text(L - 6, T + (i + 0.5) * h + 4, d + " m", "end"); });
    for (const [q, [n, w]] of MONTHS.entries()) { const x = L + (n / DAYS) * (W - L - R); s += `<line x1="${x}" x2="${x}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + (W > 480 || q % 2 === 0 ? text(Math.min(x, W - 22), H - B + 17, w) : ""); }
    return [H, s];
  });
  scale(box, "7", "29.5", "°C"); const out = make("div", box, "say", "Point at a strip to read it.");
  hover(p.svg, (x, y) => { const r = rows(), W = p.svg.clientWidth, n = clamp(Math.floor(((x - L) / (W - L - R)) * DAYS), 0, DAYS - 1), [d, k] = r[clamp(Math.floor(((y - T) / (H - T - B)) * r.length), 0, r.length - 1)], v = TEMP[k][n]; say(out, [date(n)], ` at ${d} m: `, [v === null ? "no reading" : num(v) + " °C"]); });
}

// ---- the product, entry by entry (six days, four depths)
function product(box, alt) {
  const A = 6, C = 4, N = A * C, kt = (i, j) => matern(i - j, 3.2), ks = (i, j) => matern(i - j, 2), shade = (v) => `color-mix(in srgb, var(--f4) ${Math.round(100 * v)}%, var(--paper))`;
  let at0 = [9, 14];
  const geo = (W) => { const small = W < 560, big = Math.min(small ? W - 8 : W * 0.56, 380), c = big / N, x0 = small ? 4 : W - big - 4, y0 = small ? 158 : 22; return { small, big, c, x0, y0, H: y0 + big + 8, kx: 4, u: small ? 17 : Math.min(24, (W - big - 60) / 7), sy: small ? 22 : 230, sx: small ? W / 2 + 6 : 4 }; };
  const p = plot(box, alt, (W) => {
    const g = geo(W), [r, c] = at0, i = Math.floor(r / C), j = Math.floor(c / C), a = r % C, b = c % C; let s = "";
    const cell = (x, y, w, v, on) => `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${w.toFixed(1)}" style="fill:${shade(v)}" ${on ? 'stroke="var(--f1)" stroke-width="3"' : 'stroke="var(--paper)" stroke-width="0.6"'}/>`;
    const grid = (x, y, w, n, f, on) => { let q = "", top = ""; for (let m = 0; m < n; m++) for (let k = 0; k < n; k++) { const e = cell(x + k * w, y + m * w, w, f(m, k), on(m, k)); on(m, k) ? (top += e) : (q += e); } return q + top; };
    s += text(g.kx, g.small ? 14 : 14, "days × days", "start", "ink") + grid(g.kx, 22, g.u, A, kt, (m, k) => m === i && k === j);
    s += text(g.sx, g.sy - 8, "depths × depths", "start", "ink") + grid(g.sx, g.sy, g.u, C, ks, (m, k) => m === a && k === b);
    s += text(g.x0, g.y0 - 8, "every reading × every reading", "start", "ink") + grid(g.x0, g.y0, g.c, N, (m, k) => kt(Math.floor(m / C), Math.floor(k / C)) * ks(m % C, k % C), (m, k) => m === r && k === c);
    for (let m = 0; m <= A; m++) { const q = m * C * g.c; s += `<path d="M${g.x0 + q},${g.y0}v${g.big}M${g.x0},${g.y0 + q}h${g.big}" stroke="var(--ink)" stroke-width="0.8" opacity="0.5"/>`; }
    return [g.small ? g.H : Math.max(g.H, g.sy + C * g.u + 8), s];
  });
  const out = make("div", box, "say");
  const tell = () => { const [r, c] = at0, i = Math.floor(r / C), j = Math.floor(c / C), a = r % C, b = c % C; say(out, `Day ${i + 1} at depth ${a + 1} against day ${j + 1} at depth ${b + 1}: `, [num(kt(i, j), 2)], " × ", [num(ks(a, b), 2)], " = ", [num(kt(i, j) * ks(a, b), 2)]); };
  hover(p.svg, (x, y) => { const g = geo(p.svg.clientWidth), c = Math.floor((x - g.x0) / g.c), r = Math.floor((y - g.y0) / g.c); if (r >= 0 && c >= 0 && r < N && c < N) { at0 = [r, c]; p.redraw(); tell(); } }); tell();
}
const matern = (d, ell) => { const a = (Math.sqrt(3) * Math.abs(d)) / ell; return (1 + a) * Math.exp(-a); };

// ---- one big multiplication, or two small ones (exact counts)
function sweep(box, alt) {
  const tools = make("div", box, "tools"), nt = slider(tools, "Days", 1, 4, 0.001, Math.log10(600), (v) => count(10 ** v)), ns = slider(tools, "Depths", 0.31, 3, 0.01, 1, (v) => count(10 ** v));
  const words = (v) => (v < 1e6 ? count(v) : v < 1e9 ? `${+(v / 1e6).toPrecision(3)} million` : v < 1e12 ? `${+(v / 1e9).toPrecision(3)} billion` : `${+(v / 1e12).toPrecision(3)} trillion`);
  const p = plot(box, alt, (W) => {
    const a = Math.round(10 ** nt.value), b = Math.round(10 ** ns.value), n = a * b, big = n * n, small = a * a * b + a * b * b, H = 150, top = 14, f = (v) => (Math.log10(v) / top) * (W - 8); let s = "";
    const bar = (y, label, v, colour) => `${text(0, y, label, "start", "ink")}<rect x="0" y="${y + 7}" width="${f(v)}" height="16" rx="2" fill="var(--${colour})"/>`;
    s += bar(14, `The big matrix: ${words(big)} multiplications`, big, "f1") + bar(64, `One side, then the other: ${words(small)}`, small, "f4");
    for (let k = 0; k <= 14; k += W < 480 ? 4 : 2) s += `<line x1="${(k / top) * (W - 8)}" x2="${(k / top) * (W - 8)}" y1="104" y2="109" stroke="var(--muted)"/>` + text((k / top) * (W - 8) + (k ? 0 : 2), 123, k ? `10${[..."" + k].map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("")}` : "1");
    s += text(W / 2, 145, "multiplications, log scale");
    say(out, `${count(a)} days × ${count(b)} depths = ${count(n)} readings. The two small matrices hold `, [words(a * a + b * b)], ` numbers and the big one `, [words(big)], `. The work is `, [`${count(big / small)} times`], " less.");
    return [H, s];
  });
  const out = make("div", box, "say"); for (const s of [nt, ns]) s.input.oninput = () => { s.put(); p.redraw(); };
}

// ---- patterns, one from each side, and what the noise lets through
function patterns(box, alt) {
  const Q = DATA.patterns, n = Q.gammaT.length, m = Q.gammaS.length, w = Q.width, inTime = open(Q.time, 10000), inDepth = Q.depth, known = Q.depths;
  const tools = make("div", box, "tools"), a = slider(tools, "Pattern in time, number", 1, n, 1, 3, (v) => v), b = slider(tools, "Pattern in depth, number", 1, m, 1, 2, (v) => v), e = slider(tools, "Noise", Math.log(0.02), Math.log(5), 0.01, Math.log(0.02), (v) => `${num(Math.exp(v), 2)} °C`);
  const top = (row) => Math.max(...row.map(Math.abs));
  const p = plot(box, alt, (W) => {
    const i = a.value - 1, j = b.value - 1, side = W < 480 ? 74 : 120, above = 56, wide = W - side - 10, h = 200, y = (k) => above + 6 + ((k + 0.5) / m) * h; let s = "";
    const t = inTime.slice(i * w, (i + 1) * w), d = inDepth.map((row) => row[j]), tt = top(t), dd = top(d);
    s += line(path(t.map((_, k) => side + 8 + (k / (w - 1)) * wide), t.map((v) => above / 2 - (v / tt) * 22)), "f4") + line(path(d.map((v) => 40 + ((side - 40) / 2) * (1 + (0.9 * v) / dd)), d.map((_, k) => y(k))), "f3");
    s += picture(side + 8, above + 6, wide, h, w, m, (x, k) => warm(0.5 + (0.5 * t[x] * d[k]) / (tt * dd)), false);
    known.forEach((z, k) => { s += dot(40 + ((side - 40) / 2) * (1 + (0.9 * d[k]) / dd), y(k), "f3", 2.6) + text(36, y(k) + 4, `${z} m`, "end"); });
    for (const [q, [day, name]] of MONTHS.entries()) if (W > 480 || q % 2 === 0) s += text(Math.min(side + 8 + (day / DAYS) * wide, W - 22), above + h + 22, name);
    const g = Q.gammaT[i] * Q.gammaS[j], keep = 100 * (g / (g + Math.exp(2 * e.value))), size = Math.sqrt(g);
    say(out, "In the rotated table the model expects about ", [`${num(size, size < 1 ? 2 : 1)} °C`], " here, and the noise adds about ", [`${num(Math.exp(e.value), 2)} °C`], ". The map keeps ", [`${keep > 99.9 ? "more than 99.9" : num(keep, keep > 99 || keep < 1 ? 1 : 0)} %`], " of what is there.");
    return [above + h + 28, s];
  });
  const out = make("div", box, "say"); for (const s of [a, b, e]) s.input.oninput = () => { s.put(); p.redraw(); };
}

// ---- the map and its error bar
function field(box, alt) {
  const M = DATA.map, ny = M.depth.length, mean = open(M.mean, 100), deepest = M.depth[ny - 1], known = DEPTH.filter((d) => d !== 80 && d <= deepest), L = 46, B = 24, H = 290; let kind = 0;
  two(box, ["The map", "Its error bar"], (i) => { kind = i; bars.forEach((b, k) => (b.style.display = k === i ? "" : "none")); p.redraw(); });
  const p = plot(box, alt, (W) => {
    let s = picture(L, 6, W - L - 4, H - 6 - B, DAYS, ny, (i, j) => warm(kind ? M.sd[j] / 3 : (mean[i * ny + j] - 7) / 22.5));
    for (const d of known) { const y = 6 + (d / deepest) * (H - 6 - B); s += `<path d="M${L - 5},${y}h5" stroke="var(--ink)" stroke-width="2"/>`; if (![10, 1].includes(d)) s += text(L - 8, y + 4, d + " m", "end"); }
    s += text(L - 8, 13, "0 m", "end"); for (const [q, [n, w]] of MONTHS.entries()) if (W > 480 || q % 2 === 0) s += text(Math.min(L + (n / DAYS) * (W - L - 4), W - 22), H - 6, w); return [H, s];
  });
  const bars = [scale(box, "7", "29.5", "°C"), scale(box, "0", "3", "°C, one standard deviation")], out = make("div", box, "say", "Point at the map to read it. The ticks on the left are the thermometers."); bars[1].style.display = "none";
  hover(p.svg, (x, y) => { const n = clamp(Math.floor(((x - L) / (p.svg.clientWidth - L - 4)) * DAYS), 0, DAYS - 1), j = clamp(Math.floor(((y - 6) / (H - 6 - B)) * ny), 0, ny - 1); say(out, [date(n)], ` at ${count(M.depth[j])} m: `, [`${num(mean[n * ny + j])} ± ${num(M.sd[j])} °C`]); });
}

// ---- the score against the memory, its two parts and its slope
function dial(box, alt) {
  const D = DATA.dial, us = D.memory.map(Math.log), n = us.length, peak = D.score.indexOf(Math.max(...D.score)), shift = { fit: D.fit[peak], volume: D.volume[peak], score: D.score[peak] };
  const move = slider(make("div", box, "tools"), "Memory in time", 0, n - 1, 1, 12, (v) => `${num(D.memory[v], D.memory[v] < 10 ? 1 : 0)} days`);
  const p = plot(box, alt, (W) => {
    const f = frame(W, 270, [us[0], us[n - 1]], [-2500, 2500], { yticks: [-2000, 0, 2000], xticks: [5, 10, 20, 40, 100].map((d) => [Math.log(d), d]), x: "memory in time, days (log scale)", y: "nats, from the best memory", left: 44 }), xs = us.map(f.X), inside = (v) => clamp(v, -2500, 2500); let s = f.s;
    for (const [k, c, w] of [["fit", "f3", 1.5], ["volume", "f2", 1.5], ["score", "f4", 2.5]]) { const keep = us.map((_, i) => i).filter((i) => D[k][i] - shift[k] === inside(D[k][i] - shift[k])); s += line(path(keep.map((i) => xs[i]), keep.map((i) => f.Y(D[k][i] - shift[k]))), c, w); }
    const i = move.value, v = D.score[i] - shift.score, d = D.slope[i], q = Math.min(0.5, 700 / Math.max(1, Math.abs(d)));
    s += line(path([f.X(us[i] - q), f.X(us[i] + q)], [f.Y(inside(v - q * d)), f.Y(inside(v + q * d))]), "f1", 2.5) + dot(xs[i], f.Y(inside(v)), "f1", 5);
    say(out, "Score ", [`${num(D.score[i], 0)} nats`], ", slope ", [`${num(d, 0)}`], Math.abs(i - peak) < 1 ? ". This is the best memory." : d > 0 ? ". It says: remember longer." : ". It says: remember less."); return [270, s];
  });
  key(box, [["f3", "how well it fits"], ["f2", "how simple it is"], ["f4", "the score, their sum"], ["f1", "the gradient"]]); const out = make("div", box, "say"); move.input.oninput = () => { move.put(); p.redraw(); };
}

// ---- a thermometer that the model never saw
function hidden(box, alt) {
  const Z = DATA.hidden, guess = Z.map((z) => open(z.guess, 100)), ns = range(0, DAYS - 1, 1); let at_ = 3;
  two(box, Z.map((z) => `${z.depth} m`), (i) => { at_ = i; p.redraw(); }, at_);
  const p = plot(box, alt, (W) => {
    const z = Z[at_], g = guess[at_], truth = TEMP[DEPTH.indexOf(z.depth)], f = frame(W, 270, [0, DAYS - 1], [6, 34], { yticks: [10, 15, 20, 25, 30], xticks: MONTHS.filter((_, q) => W > 480 || q % 2 === 0).map(([n, w]) => [Math.min(n, 575), w]), x: " ", y: `temperature at ${z.depth} m, °C` }); let s = f.s;
    const y = (v) => f.Y(clamp(v, 6, 34));
    s += fill(area(ns.map(f.X), g.map((v) => y(v - 2 * z.sd)), g.map((v) => y(v + 2 * z.sd))), "f4") + line(path(ns.map(f.X), truth.map(y)), "ink", 1.6) + line(path(ns.map(f.X), g.map(y)), "f4", 1.8);
    say(out, `Hidden at ${z.depth} m: the guess is off by `, [`${num(z.error, 2)} °C`], ", and a straight line between the neighbours by ", [`${num(z.neighbours, 2)} °C`], ". The error bar expects ", [`${num(z.sd, 2)} °C`], ".");
    return [270, s];
  });
  key(box, [["ink", "what it measured"], ["f4", "the guess, with two standard deviations", "band"]]); const out = make("div", box, "say");
}

// ---- knock out a reading: is what is left still a product?
function hole(box, alt) {
  const A = 7, C = 5, gone = new Set(), tools = make("div", box, "tools");
  button(tools, "One reading", () => { gone.clear(); gone.add(2 * C + 3); p.redraw(); }); button(tools, "A whole day", () => { gone.clear(); for (let k = 0; k < C; k++) gone.add(2 * C + k); p.redraw(); }); button(tools, "A whole depth", () => { gone.clear(); for (let k = 0; k < A; k++) gone.add(k * C + 3); p.redraw(); }); button(tools, "Put all back", () => { gone.clear(); p.redraw(); });
  const geo = (W) => { const small = W < 560, u = small ? Math.min(34, (W - 60) / A) : Math.min(38, (W * 0.42) / A), big = small ? Math.min(W - 8, 330) : Math.min(W * 0.5, 330); return { small, u, big, x0: small ? 4 : W - big - 4, y0: small ? C * u + 70 : 22 }; };
  const p = plot(box, alt, (W) => {
    const g = geo(W), N = A * C, c = g.big / N; let s = text(4, 14, "days →, depths ↓  (tap one)", "start", "ink");
    for (let i = 0; i < A; i++) for (let j = 0; j < C; j++) { const off = gone.has(i * C + j); s += `<rect data-k="${i * C + j}" x="${4 + i * g.u}" y="${22 + j * g.u}" width="${g.u - 3}" height="${g.u - 3}" rx="3" fill="var(--${off ? "paper" : "f4"})" stroke="var(--${off ? "f1" : "f4"})" stroke-width="1.5" ${off ? 'stroke-dasharray="3 3"' : 'opacity="0.75"'} style="cursor:pointer"/>`; }
    s += text(g.x0, g.y0 - 8, "the covariance that is left", "start", "ink") + picture(g.x0, g.y0, g.big, g.big, N, N, (i, j) => { if (gone.has(i) || gone.has(j)) return null; const v = matern(Math.floor(i / C) - Math.floor(j / C), 3.2) * matern((i % C) - (j % C), 2); return dark() ? [28 + 23 * v, 25 + 115 * v, 23 + 214 * v] : [255 - 213 * v, 255 - 135 * v, 255 - 41 * v]; }, false);
    for (const k of gone) s += `<path d="M${g.x0},${g.y0 + (k + 0.5) * c}h${g.big}M${g.x0 + (k + 0.5) * c},${g.y0}v${g.big}" stroke="var(--f1)" stroke-width="${c * 0.8}" opacity="0.35"/>`;
    const days = new Set(), deps = new Set(); for (let k = 0; k < N; k++) if (!gone.has(k)) { days.add(Math.floor(k / C)); deps.add(k % C); }
    const left = N - gone.size, still_ = left === days.size * deps.size;
    if (!left) say(out, "Nothing is left."); else if (!gone.size) say(out, [`${N} readings`], ` = ${A} days × ${C} depths, so the covariance is a product.`); else if (still_) say(out, [`${left} readings`], ` = ${days.size} days × ${deps.size} depths: a smaller grid, and `, ["still a product"], "."); else say(out, [`${left} readings`], ` on ${days.size} days × ${deps.size} depths: the table has a hole, and it is `, ["no product any more"], ".");
    return [Math.max(g.y0 + g.big, 22 + C * g.u) + 6, s];
  });
  const out = make("div", box, "say"); p.svg.addEventListener("click", (e) => { const k = e.target.dataset?.k; if (k === undefined) return; gone.has(+k) ? gone.delete(+k) : gone.add(+k); p.redraw(); });
}
const dark = () => document.documentElement.classList.contains("dark");

// ---- the silent thermometer, filled in from the others
function silent(box, alt) {
  const row = TEMP[DEPTH.indexOf(80)], S = DATA.silent, A = 320, B = 480, spells = S.day.reduce((all, n, i) => { if (i && n === S.day[i - 1] + 1) all.at(-1).push(i); else all.push([i]); return all; }, []);
  const p = plot(box, alt, (W) => {
    const f = frame(W, 270, [A, B], [17, 31], { yticks: [18, 20, 22, 24, 26, 28, 30], xticks: [[334, "1 May"], [365, "1 Jun"], [395, "1 Jul"], [426, "1 Aug"], [457, "1 Sep"]], x: "1997", y: "temperature at 80 m, °C" }); let s = f.s;
    for (const [k, c] of [[60, "f3"], [100, "f2"]]) { const t = TEMP[DEPTH.indexOf(k)], ns = range(A, B, 1); s += line(path(ns.map(f.X), ns.map((n) => f.Y(clamp(t[n], 17, 31)))), c, 1); }
    for (const spell of spells) { const xs = spell.map((i) => f.X(S.day[i])); s += fill(area(xs, spell.map((i) => f.Y(S.mean[i] - 2 * S.sd[i])), spell.map((i) => f.Y(S.mean[i] + 2 * S.sd[i]))), "f4", 0.22) + line(path(xs, spell.map((i) => f.Y(S.mean[i]))), "f4", 2.2); }
    for (let n = A; n <= B; n++) if (row[n] !== null) s += dot(f.X(n), f.Y(row[n]), "ink", 2.6); return [270, s];
  });
  key(box, [["ink", "readings at 80 m", "dot"], ["f4", "filled in, with two standard deviations", "band"], ["f3", "60 m"], ["f2", "100 m"]]);
}

const FIGURES = { data, product, sweep, patterns, field, dial, hidden, hole, silent };
