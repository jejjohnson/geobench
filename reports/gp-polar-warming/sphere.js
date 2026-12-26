// The figures of the page on harmonics as inducing features. `DATA` is written by draw.py.
const RAD = Math.PI / 180, lg = Math.log10;
const hex = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16)); };
const mix = (a, b, t) => a.map((v, k) => Math.round(v + (b[k] - v) * clamp(t, 0, 1)));
const rgb = (c) => `rgb(${c})`;
const onTheme = (act) => new MutationObserver(act).observe(document.documentElement, { attributeFilter: ["class", "data-theme"] });
const shades = () => { const [paper, cold, warm] = ["paper", "f4", "f1"].map(hex); return (v) => mix(paper, v < 0 ? cold : warm, 0.08 + 0.92 * Math.min(1, Math.abs(v))); };   // −1 blue, 0 pale, 1 orange
const ofKelvin = (T) => (T < 226 ? (T - 226) / 32 : (T - 226) / 26);
const day = (d) => (d < 11 ? `${21 + Math.floor(d)} December` : `${Math.floor(d) - 10} January`);
function scale(parent, low, high, colour) { const g = make("div", parent, "line"); g.style.cssText = "display:flex;gap:0.5rem;align-items:center;margin:0.3rem 0"; make("span", g, "", low); const c = make("span", g); c.style.cssText = "flex:0 1 9rem;height:9px;border-radius:2px"; const paint = () => { const f = colour(); c.style.background = `linear-gradient(90deg, ${range(0, 12, 1).map((k) => rgb(f(k / 12))).join(",")})`; }; paint(); onTheme(paint); make("span", g, "", high); return g; }
const kelvinScale = (box) => scale(box, "195 K", "250 K", () => { const s = shades(); return (t) => s(ofKelvin(195 + 55 * t)); });
function canvas(parent, alt, ratio, paint) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); let width = 0;
  const redraw = () => { const W = c.clientWidth; if (!W) return; width = W; const H = W * ratio, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"); c.width = W * d; c.height = H * d; c.style.height = H + "px"; g.scale(d, d); paint(g, W, H, d); };
  new ResizeObserver(() => { if (c.clientWidth !== width) redraw(); }).observe(c); onTheme(redraw); return { redraw };
}

// ---- discs around the poles, equal in area: `pole` 1 is the north, `reach` the distance of the rim from the pole in degrees
function disc(g, x0, y0, R, pole, reach, { cells, dots, names = true }, d) {
  const edge = Math.sin((reach / 2) * RAD), put = (lat, lon) => { const r = (R * Math.sin(((90 - pole * lat) / 2) * RAD)) / edge, q = lon * RAD; return [x0 + r * Math.sin(q), y0 + pole * r * Math.cos(q)]; };
  g.save(); g.beginPath(); g.arc(x0, y0, R, 0, 7); g.clip(); g.fillStyle = rgb(mix(hex("paper"), hex("muted"), 0.08)); g.fillRect(x0 - R, y0 - R, 2 * R, 2 * R);
  if (cells) {   // colour each pixel from (lat, lon)
    const n = Math.min(260, Math.round(2 * R)), im = new ImageData(n, n), s = shades(), of = cells(s);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const x = (2 * (i + 0.5)) / n - 1, y = (2 * (j + 0.5)) / n - 1, r = Math.hypot(x, y); if (r > 1.01) continue; const c = of(pole * (90 - (2 * Math.asin(Math.min(1, r * edge))) / RAD), Math.atan2(x, pole * y) / RAD); im.data.set([c[0], c[1], c[2], 255], 4 * (j * n + i)); }
    const o = document.createElement("canvas"); o.width = o.height = n; o.getContext("2d").putImageData(im, 0, 0); g.drawImage(o, x0 - R, y0 - R, 2 * R, 2 * R);
  }
  if (dots) dots(put, R);
  g.strokeStyle = ink("ink"); g.lineWidth = 0.8; g.globalAlpha = 0.55; g.beginPath();
  for (const r of DATA.land) { let up = true; for (let i = 0; i < r.length; i += 2) { const lat = r[i + 1], away = pole * lat < 90 - reach - 8 || lat < -89 || Math.abs(r[i]) > 179.8; if (away) { up = true; continue; } const [x, y] = put(lat, r[i]); up ? g.moveTo(x, y) : g.lineTo(x, y); up = false; } } g.stroke();
  g.globalAlpha = 0.3; for (const l of [30, 60]) if (90 - l < reach) { g.beginPath(); g.arc(x0, y0, Math.hypot(put(pole * l, 0)[0] - x0, put(pole * l, 0)[1] - y0), 0, 7); g.stroke(); }
  g.restore(); g.strokeStyle = ink("rule"); g.lineWidth = 1; g.beginPath(); g.arc(x0, y0, R, 0, 7); g.stroke();
  if (names) { g.fillStyle = ink("muted"); g.font = "12px ui-sans-serif, system-ui, sans-serif"; g.textAlign = "left"; g.fillText(pole > 0 ? "North" : "South", x0 - R, y0 - R + 10); }
}
const both = (parent, alt, what) => canvas(parent, alt, 0.5, (g, W, H, d) => { const R = W / 4 - 5; disc(g, W / 4, H / 2, R, 1, 90, what(g), d); disc(g, (3 * W) / 4, H / 2, R, -1, 90, what(g), d); });
// a map on a grid of latitude and longitude, between its points
function between(lat, lon, value) { const dy = lat[1] - lat[0], dx = lon[1] - lon[0], ny = lat.length, nx = lon.length; return (p, q) => { const y = clamp((p - lat[0]) / dy, 0, ny - 1), j = Math.min(ny - 2, Math.floor(y)), x = (((q - lon[0]) / dx) % nx + nx) % nx, i = Math.floor(x) % nx, k = (i + 1) % nx, a = y - j, b = x - Math.floor(x), v = (r, c) => value(r * nx + c); return (1 - a) * ((1 - b) * v(j, i) + b * v(j, k)) + a * ((1 - b) * v(j + 1, i) + b * v(j + 1, k)); }; }
const spot = (g, x, y, r, colour) => { g.fillStyle = colour; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); };

const LAT = unpack(DATA.lat, Int16Array), LON = unpack(DATA.lon, Int16Array), HEAT = unpack(DATA.T, Uint16Array), WHEN = unpack(DATA.d, Uint8Array);
function data(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "Day", 0, 24, 1, 15, day);
  const m = both(make("div", box), alt, (g) => ({ dots: (put, R) => { const s = shades(); for (let i = 0; i < LAT.length; i++) if (WHEN[i] === t.value) { const [x, y] = put(LAT[i] / 100, LON[i] / 100); spot(g, x, y, R < 120 ? 1.8 : 2.8, rgb(s(ofKelvin(HEAT[i] / 100)))); } } }));
  kelvinScale(box); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { m.redraw(); const [n, cap] = DATA.days[t.value]; say(out, "The instruments took ", [count(n)], " profiles on this day. Inside 60° N they measured ", [num(cap, 0) + " K"], " on average."); };
  t.input.oninput = () => { t.put(); draw(); }; draw();
}

const FS = DATA.line.F;
function walls(box, alt) {
  let room = 0; const L = DATA.line, tools = make("div", box, "tools"), n = slider(tools, "Pairs of waves", 0, FS.length - 1, 1, 6, (i) => String(FS[i])), now = () => L.rows[room ? 1 : 0][n.value];
  const p = plot(make("div", box), alt, (W) => {
    const H = 260, f = frame(W, H, [0, 25], [190, 260], { left: 34, yticks: [200, 220, 240, 260], xticks: range(0, 24, W < 480 ? 6 : 3).map((d) => [d + 0.5, `${d < 11 ? 21 + d : d - 10} ${d < 11 ? "Dec" : "Jan"}`]), x: "day", y: "temperature, K", top: 26 }), X = L.new.map(f.X), Y = (v) => f.Y(clamp(v, 190, 260)), band = ([m, s], c, o) => fill(area(X, m.map((v, i) => Y(v - 1.96 * s[i])), m.map((v, i) => Y(v + 1.96 * s[i]))), c, o);
    const r = now(); return [H, f.s + band(L.exact, "muted", 0.22) + band([r.mean, r.bar], "f4", 0.2) + line(path(X, L.exact[0].map(Y)), "ink", 1.6, 'stroke-dasharray="5 4"') + line(path(X, r.mean.map(Y)), "f4", 2.2) + L.days.map((d, i) => dot(f.X(d), Y(L.kelvin[i]), "ink", 2.2)).join("")];
  });
  key(box, [["ink", "a profile", "dot"], ["ink", "exact (dashed)"], ["f4", "from the waves, with a 95 % bar", "band"]]);
  const go = choose(box, [[0, "The waves end where the data end"], [1, "Eight days of room on both sides"]], 0, (k) => { room = k; draw(); }), out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const g = now().gap; say(out, [count(now().M)], " numbers instead of ", [count(L.days.length)], " readings. The gap to the exact score is ", [num(g, g < 1 ? 2 : 1) + " nats"], !room && n.value > 7 ? ", and it does not close, however many waves we add." : "."); };
  n.input.oninput = () => { n.put(); draw(); }; go();
}

// ---- harmonics, and the variance that the kernel gives them (Funk and Hecke)
function legendre(L, m, z) { let p = Math.sqrt(1 / (4 * Math.PI)); const s = Math.sqrt(Math.max(0, 1 - z * z)); for (let k = 1; k <= m; k++) p *= s * Math.sqrt((2 * k + 1) / (2 * k)); let before = 0; for (let l = m; l < L; l++) { const a = Math.sqrt((4 * (l + 1) ** 2 - 1) / ((l + 1) ** 2 - m * m)), b = l > m ? Math.sqrt((l * l - m * m) / (4 * l * l - 1)) : 0, next = a * (z * p - b * before); before = p; p = next; } return p; }
const S5 = Math.sqrt(5), matern5 = (r) => (1 + S5 * r + (5 * r * r) / 3) * Math.exp(-S5 * r);
function shares(reach, top) {   // (2ℓ + 1) a_ℓ / 4π: the share of each degree in the variance
  const n = 3000, sums = new Float64Array(top + 1); for (let i = 0; i < n; i++) { const q = ((i + 0.5) * Math.PI) / n, z = Math.cos(q), w = (Math.PI / n) * Math.sin(q) * matern5((2 * Math.sin(q / 2)) / reach); let a = 1, b = z; for (let l = 0; l <= top; l++) { sums[l] += w * a; [a, b] = [b, ((2 * l + 3) * z * b - (l + 1) * a) / (l + 2)]; } } return Array.from(sums, (v, l) => ((2 * l + 1) * v) / 2);
}
function harmonics(box, alt) {
  const tools = make("div", box, "tools"), l = slider(tools, "Degree ℓ", 0, 20, 1, 4, String), k = slider(tools, "of its patterns, number", 1, 9, 1, 5, String), r = slider(tools, "Reach of the kernel", 1000, 6000, 100, 2700, (v) => count(v) + " km"), row = make("div", box, "row"), a = make("div", row), b = make("div", row); let s = shares(2700 / 6371, 30);
  make("b", a, "", "One pattern"); make("b", b, "", "Share of the variance");
  const m = both(a, alt, () => ({ cells: (c) => { const L = l.value, o = k.value - 1 - L, q = Math.abs(o), top = Math.max(...range(0, 60, 1).map((i) => Math.abs(legendre(L, q, i / 60)))); return (lat, lon) => { const y = legendre(L, q, Math.sin(lat * RAD)) * (o < 0 ? Math.sin(q * lon * RAD) : Math.cos(q * lon * RAD)); return c(y / top); }; } }));
  const p = plot(b, alt, (W) => { const H = 190, f = frame(W, H, [-0.6, 24.6], [0, Math.max(0.2, ...s)], { left: 40, yticks: [], xticks: range(0, 24, 4).map((v) => [v, String(v)]), x: "degree ℓ", y: " " }), w = (f.X(1) - f.X(0)) * 0.72; let o = f.s; for (const v of [0, 0.1, 0.2, 0.3, 0.4, 0.5]) if (v <= Math.max(0.2, ...s)) o += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, 100 * v + " %", "end"); s.slice(0, 25).forEach((v, i) => (o += `<rect x="${f.X(i) - w / 2}" y="${f.Y(v)}" width="${w}" height="${f.Y(0) - f.Y(v)}" fill="var(--${i <= l.value ? "f4" : "rule"})"/>`)); return [H, o]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { k.input.max = 2 * l.value + 1; if (k.value > 2 * l.value + 1) k.value = 2 * l.value + 1; k.put(); m.redraw(); p.redraw(); const all = s.slice(0, l.value + 1).reduce((x, v) => x + v, 0); say(out, "Degree ", [String(l.value)], " has ", [String(2 * l.value + 1)], l.value ? " patterns, about " : " pattern, ", ...(l.value ? [[count(40030 / l.value) + " km"], " from crest to crest."] : ["the mean of the globe."]), " All degrees up to it are ", [count((l.value + 1) ** 2)], " numbers and see ", [num(100 * all, all > 0.99 ? 2 : 1) + " %"], " of the variance."); };
  l.input.oninput = () => { l.put(); draw(); }; k.input.oninput = () => { k.put(); draw(); }; r.input.oninput = () => { r.put(); s = shares(r.value / 6371, 30); draw(); }; draw();
}

const SUP = (k) => "10" + String(k).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
function logs(W, H, [x0, x1], [y0, y1], o) { const f = frame(W, H, [x0, x1], [y0, y1], { top: 26, ...o, yticks: [], xticks: o.xt.map((v) => [lg(v), count(v)]) }); for (let k = Math.ceil(y0); k <= y1; k += o.step || 1) f.s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(k)}" y2="${f.Y(k)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(k) + 4, k >= -1 && k <= 4 ? count(10 ** k) : SUP(k), "end"); return f; }
const WAYS = [["harmonics", "f4", "harmonics"], ["spiral", "f3", "places, evenly spread"], ["clusters", "f2", "places in the middle of clusters"], ["greedy", "f1", "the readings that are seen worst"], ["random", "muted", "random readings"]];
function gap(box, alt) {
  const p = plot(make("div", box), alt, (W) => { const H = 290, f = logs(W, H, [lg(15), lg(700)], [1, 4.4], { xt: [16, 36, 64, 100, 169, 256, 361, 625], x: "numbers in the summary, M", y: "gap to the exact score, nats", left: 46 }); let s = f.s; for (const [k, c] of [...WAYS].reverse()) { const xs = DATA.gap.map((r) => f.X(lg(r.M))), ys = DATA.gap.map((r) => f.Y(clamp(lg(r[k]), 1, 4.4))); s += line(path(xs, ys), c, k === "harmonics" ? 3 : 1.8) + xs.map((x, i) => dot(x, ys[i], c, k === "harmonics" ? 4 : 2.8)).join(""); } return [H, s]; });
  key(box, WAYS.map(([, c, w]) => [c, w])); return p;
}

function readings(box, alt) {
  const row = make("div", box, "row"), E = DATA.fitted, X10 = (W) => ({ xt: W < 300 ? [16, 64, 256] : [16, 36, 100, 256, 625], x: "numbers in the summary, M" });
  const curves = (f, of) => { let s = f.s + `<line x1="${f.L}" x2="${f.W}" y1="${f.Y(of(DATA.exact))}" y2="${f.Y(of(DATA.exact))}" stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="5 4"/>`; for (const [k, c] of [["prior", "f1"], ["bound", "f4"]]) { const xs = E.map((r) => f.X(lg(r.M))), ys = E.map((r) => f.Y(of(r[k]))); s += line(path(xs, ys), c, 2.4) + xs.map((x, j) => dot(x, ys[j], c)).join(""); } return s; };
  const a = make("div", row), b = make("div", row); make("b", a, "", "Fitted reach"); make("b", b, "", "Fitted noise");
  plot(a, alt, (W) => { const H = 220, f = logs(W, H, [lg(15), lg(700)], [3, 4.7], { ...X10(W), y: "km", left: 46 }); f.W = W - f.R; for (const v of [2000, 5000, 20000]) f.s += `<line x1="${f.L}" x2="${f.W}" y1="${f.Y(lg(v))}" y2="${f.Y(lg(v))}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(lg(v)) + 4, count(v), "end"); return [H, curves(f, (t) => lg(6371 * t[1]))]; });
  plot(b, alt, (W) => { const H = 220, o = X10(W), f = frame(W, H, [lg(15), lg(700)], [0, 5], { left: 26, top: 26, yticks: [0, 1, 2, 3, 4, 5], xticks: o.xt.map((v) => [lg(v), String(v)]), x: o.x, y: "K" }); f.W = W - f.R; return [H, curves(f, (t) => t[2])]; });
  key(box, [["ink", "exact (dashed)"], ["f4", "the harmonics summarise the answer (this page)"], ["f1", "the harmonics are the prior (9.4)"]]);
}

function patch(box, alt) {
  const D = DATA.day, V = unpack(D.means, Uint8Array), n = D.lat.length * D.lon.length, tools = make("div", box, "tools"), t = slider(tools, "Highest degree L", 0, D.rows.length - 1, 1, 2, (i) => String(D.rows[i].L));
  const show = (k) => () => ({ cells: (c) => { const v = between(D.lat, D.lon, (q) => 180 + V[k() * n + q] / 3); return (p, q) => c(ofKelvin(v(p, q))); } }), row = make("div", box, "row"), a = make("div", row), b = make("div", row); make("b", a, "", "Exact, all 3,767 readings"); make("b", b, "", "From the summary"); both(a, alt, show(() => 0)); const m = both(b, alt, show(() => t.value + 1));
  kelvinScale(box); const out = make("div", box, "say"); out.style.minHeight = "4em";
  const draw = () => { m.redraw(); const r = D.rows[t.value]; say(out, [count(r.M)], " numbers. The map is off by ", [num(r.mean, 2) + " K"], " (root mean square), and the exact bar is ", [num(r.exact_bar, 2) + " K"], ". The gap is ", [count(r.gap) + " nats"], `, or ${num(r.gap / DATA.readings, 2)} per reading.`); };
  t.input.oninput = () => { t.put(); draw(); }; draw();
}

function cap(box, alt) {
  const D = DATA.cap, V = unpack(D.maps, Int8Array), n = D.lat.length * D.lon.length, tools = make("div", box, "tools"), t = slider(tools, "Mixture", 0, D.shown.length - 1, 1, 0, (i) => String(D.shown[i] + 1)), row = make("div", box, "row"), a = make("div", row), b = make("div", row); make("b", a, "", "One mixture of harmonics"); make("b", b, "", "How much of each one is inside the cap");
  const m = both(a, alt, () => ({ cells: (c) => { const v = between(D.lat, D.lon, (q) => V[t.value * n + q] / 127); return (p, q) => c(v(p, q)); } }));
  const p = plot(b, alt, (W) => { const H = 200, f = frame(W, H, [0, 300], [0, 1], { left: 40, yticks: [], xticks: [0, 100, 200, 300].map((v) => [v, String(v)]), x: "mixtures, in order", y: " " }); let s = f.s; for (const v of [0, 0.5, 1]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, 100 * v + " %", "end"); const xs = D.inside.map((_, i) => f.X(i + 1)); s += line(path(xs, D.inside.map(f.Y)), "f4", 2.4) + `<line x1="${f.X(D.kept)}" x2="${f.X(D.kept)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + dot(f.X(D.shown[t.value] + 1), f.Y(D.inside[D.shown[t.value]]), "f1", 5); return [H, s]; });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; const draw = () => { m.redraw(); p.redraw(); say(out, [num(100 * D.inside[D.shown[t.value]], 1) + " %"], " of this mixture is inside the cap of 50° around the pole. We keep the first ", [String(D.kept)], " (dotted line) of ", [String(D.all)], "."); }; t.input.oninput = () => { t.put(); draw(); }; draw();
}

function hidden(box, alt) {
  const names = Object.keys(DATA.hidden[0].rows); let where = names[1];
  const p = plot(make("div", box), alt, (W) => { const rows = DATA.hidden.filter((r) => r.rows[where]), tight = W < 460, L = tight ? 8 : 250, step = tight ? 40 : 27, H = rows.length * step + 16, top = Math.max(...rows.map((r) => r.rows[where][0])) * 1.18, X = (v) => L + (v / top) * (W - L - 60); let s = ""; rows.forEach((r, i) => { const y = 14 + i * step + (tight ? 16 : 0), [e, inside] = r.rows[where]; s += tight ? text(L, y - 5, r.name, "start", "ink") : text(L - 10, y + 4, r.name, "end", "ink"); s += `<rect x="${L}" y="${tight ? y : y - 7}" width="${X(e) - L}" height="13" rx="2" fill="var(--${r.colour})"/>` + text(X(e) + 6, (tight ? y + 7 : y) + 4, num(e, 2) + (inside ? `  (${num(100 * inside, 0)} %)` : ""), "start"); }); return [H, s]; });
  make("div", box, "say", "Error of the hidden readings in K, and in brackets the share of them inside the 95 % bar.");
  choose(box, names.map((k) => [k, k[0].toUpperCase() + k.slice(1)]), where, (k) => { where = k; p.redraw(); })();
}

function result(box, alt) {
  const D = DATA.pole, V = unpack(D.mean, Uint8Array), S = unpack(D.bar, Uint8Array), n = D.lat.length * D.lon.length, tools = make("div", box, "tools"), t = slider(tools, "Day", 0, 24, 1, 8, (d) => day(d) + ", noon"), row = make("div", box, "row"), a = make("div", row), b = make("div", row); let what = "mean"; make("b", a, "", "North of 40° N"); make("b", b, "", "Mean of the cap north of 60° N");
  const m = canvas(a, alt, 1, (g, W, H, d) => disc(g, W / 2, H / 2, W / 2 - 6, 1, 50, { names: false, cells: (c) => { const at = t.value * n, v = between(D.lat, D.lon, (q) => (what === "mean" ? 180 + V[at + q] / 3 : S[at + q] / 25)), [paper, dark] = [hex("paper"), hex("f2")]; return (p, q) => (what === "mean" ? c(ofKelvin(v(p, q))) : mix(paper, dark, v(p, q) / 8)); } }, d));
  const p = plot(b, alt, (W) => { const H = Math.min(300, W * 0.9), f = frame(W, H, [0, 25], D.span, { left: 34, yticks: range(...D.span, 10), xticks: range(0, 24, W < 340 ? 8 : 4).map((d) => [d + 0.5, `${d < 11 ? 21 + d : d - 10} ${d < 11 ? "Dec" : "Jan"}`]), x: "day", y: "K", top: 26 }), X = D.times.map(f.X), [u, s] = D.cap; return [H, f.s + fill(area(X, u.map((v, i) => f.Y(v - 1.96 * s[i])), u.map((v, i) => f.Y(v + 1.96 * s[i]))), "f4", 0.3) + line(path(X, u.map(f.Y)), "f4", 2.2) + D.counted.map((v, i) => dot(f.X(i + 0.5), f.Y(v), "ink", 2.6)).join("") + `<line x1="${f.X(t.value + 0.5)}" x2="${f.X(t.value + 0.5)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--f1)" stroke-width="1.5"/>`]; });
  key(b, [["f4", "from the summary, with a 95 % bar", "band"], ["ink", "plain mean of the readings", "dot"]]); const scales = { mean: make("div", box), bar: make("div", box) }; kelvinScale(scales.mean); scale(scales.bar, "0 K", "8 K", () => { const [x, y] = [hex("paper"), hex("f2")]; return (v) => mix(x, y, v); });
  const out = make("div", box, "say"), go = choose(box, [["mean", "The temperature"], ["bar", "Its error bar"]], "mean", (k) => { what = k; draw(); }); out.style.minHeight = "2.8em";
  const draw = () => { for (const k in scales) scales[k].style.display = k === what ? "" : "none"; m.redraw(); p.redraw(); const i = t.value * 4 + 2, [u, s] = D.cap; let hot = 0, cold = 255; for (let q = 0; q < n; q++) { hot = Math.max(hot, V[t.value * n + q]); cold = Math.min(cold, V[t.value * n + q]); } say(out, "The cap has ", [`${num(u[i])} ± ${num(1.96 * s[i])} K`], ". On the map the coldest place has ", [count(180 + cold / 3) + " K"], " and the warmest ", [count(180 + hot / 3) + " K"], "."); };
  t.input.oninput = () => { t.put(); draw(); }; go();
}

function cost(box, alt) {
  const row = make("div", box, "row"), M = slider(make("div", box, "tools"), "Numbers in the summary", 500, 15000, 100, DATA.large, count); row.after(M.input.closest(".tools")); const N0 = DATA.N;
  const panel = (name, span, y, curves) => { const d = make("div", row); make("b", d, "", name); return plot(d, alt, (W) => { const H = 230, xs = range(0, 40, 1).map((v) => 3 + v / 10), f = logs(W, H, [3, 7], span, { xt: W < 300 ? [1000, 1e5] : [1000, 1e4, 1e5, 1e6], x: "readings", y, step: 3, left: 44 }); let s = f.s + `<line x1="${f.X(lg(N0))}" x2="${f.X(lg(N0))}" y1="${f.T}" y2="${H - f.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>`; for (const [c, g, dash] of curves) s += line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(lg(g(10 ** x)), ...span)))), c, 2.2, dash ? 'stroke-dasharray="6 4"' : ""); return [H, s]; }); };
  const a = panel("Memory", [-3, 6], "gigabytes", [["ink", (N) => (8 * N * N) / 1e9], ["f4", () => (24 * M.value ** 2) / 1e9]]), b = panel("Work for one score", [6, 21], "operations", [["ink", (N) => N ** 3 / 3], ["f4", (N) => N * M.value ** 2, 1], ["f4", () => M.value ** 3 / 3]]);
  key(box, [["ink", "the full table, by Cholesky"], ["f4", "the summary (dashed: the one pass over the readings)"]]); const out = make("div", box, "say"); const draw = () => { a.redraw(); b.redraw(); say(out, `For our ${count(N0)} readings (dotted line), each new setting is `, [count(+(N0 ** 3 / M.value ** 3).toPrecision(2)) + " times"], " less work than with the full table."); }; M.input.oninput = () => { M.put(); draw(); }; draw();
}
const FIGURES = { data, walls, harmonics, gap, readings, patch, cap, hidden, result, cost };
