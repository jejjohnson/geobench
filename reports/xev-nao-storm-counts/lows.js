// ---- the lows of the North Atlantic in winter: Iceland is always f4, Ireland f3, Portugal f1
const P = DATA.places, WORDS = { iceland: ["Iceland", "f4"], ireland: ["Ireland", "f3"], portugal: ["Portugal", "f1"] }, NAMES = Object.entries(WORDS).map(([k, v]) => [k, v[0]]);
const NAO = [Math.min(...DATA.nao), Math.max(...DATA.nao)], meanOf = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const rateOf = (k, x) => ends(P[k].draws[0].map((level, i) => level * P[k].draws[1][i] ** x));   // 5 %, 50 % and 95 %
const naoTicks = [-3, -2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]);
const signed = (v, d = 1) => (v > 0 ? "+" : "") + num(v, d);

// a flat map of the ocean, `inside(X, Y, km)` draws on it
function sea(W, inside) {
  const [a, b, c, d] = DATA.ends, km = W / (b - a), H = Math.round((d - c) * km), X = (v) => (v - a) * km, Y = (v) => (d - v) * km;
  const rings = DATA.land.map((r) => { let s = "M"; for (let i = 0; i < r.length; i += 2) s += (i ? "L" : "") + X(r[i]).toFixed(1) + "," + Y(r[i + 1]).toFixed(1); return s + "Z"; }).join("");
  return { H, X, Y, km, s: `<clipPath id="sea${W}"><rect width="${W}" height="${H}"/></clipPath><g clip-path="url(#sea${W})"><path d="${rings}" fill="var(--muted)" opacity="0.22"/>` + inside(X, Y, km) + "</g>" };
}
const circles = (X, Y, km) => Object.entries(P).map(([k, p]) => { const [x, y] = [X(p.at[0]), Y(p.at[1])]; return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(DATA.near * km).toFixed(1)}" fill="none" stroke="var(--${WORDS[k][1]})" stroke-width="2.4"/>`; }).join("");

// ---- the tracks of two winters
function winters(box, alt) {
  let i = 0; const pick = choose(box, DATA.winters.map((w, n) => [n, `Winter ${w.year - 1}/${String(w.year).slice(2)}`]), i, (n) => { i = +n; if (ready) go(); }); let ready = false;
  const way = (t, X, Y) => { let s = "M"; for (let j = 0; j < t.length; j += 2) s += (j ? "L" : "") + X(t[j]).toFixed(1) + "," + Y(t[j + 1]).toFixed(1); return s; };
  const p = plot(box, alt, (W) => {
    const w = DATA.winters[i], m = sea(W, (X, Y, km) => w.tracks.map((t) => line(way(t, X, Y), "muted", 0.8, 'opacity="0.4"')).join("") + Object.keys(P).map((k) => w.near[k].map((n) => line(way(w.tracks[n], X, Y), WORDS[k][1], 1.6, 'opacity="0.85"')).join("")).join("") + circles(X, Y, km)); return [m.H, m.s];
  });
  const out = quiet(box); key(box, [["muted", "the way of a low"], ...Object.values(WORDS).map(([w, c]) => [c, `passes ${w} within ${DATA.near} km`])]);
  const go = () => { p.redraw(); const w = DATA.winters[i], n = Object.fromEntries(Object.keys(P).map((k) => [k, w.near[k].length])); say(out, "The NAO was ", [signed(w.nao)], ` on average. Of ${w.lows} lows, `, [`${n.iceland} passed Iceland`], `, ${n.ireland} Ireland and `, [`${n.portugal} Portugal`], "."); }; ready = true; pick();
}

// ---- a dot for each month: its NAO, and how many lows passed
function counts(box, alt) {
  let k = "iceland", x = -2, f; const pick = choose(box, NAMES, k, (v) => { k = v; if (ready) go(); }); let ready = false; const XS = range(NAO[0], NAO[1], (NAO[1] - NAO[0]) / 40), jig = dice(3), shift = DATA.nao.map(() => (jig() - 0.5) * 0.5);
  const p = plot(box, alt, (W) => {
    const H = 300, c = P[k].counts, colour = WORDS[k][1], top = Math.max(...c) + 1; f = frame(W, H, [NAO[0] - 0.15, NAO[1] + 0.15], [-0.6, top], { yticks: range(0, top, top > 12 ? 5 : 2), left: 24, xticks: naoTicks, x: "NAO of the month", y: `lows in a month, within ${DATA.near} km` }); let s = f.s;
    s += c.map((n, i) => `<circle cx="${f.X(DATA.nao[i]).toFixed(1)}" cy="${f.Y(n + shift[i]).toFixed(1)}" r="2.6" fill="var(--${colour})" opacity="0.5"/>`).join(""); const r = XS.map((v) => rateOf(k, v)), px = XS.map(f.X);
    return [H, s + fill(area(px, r.map((v) => f.Y(v[0])), r.map((v) => f.Y(v[2]))), "ink", 0.2) + line(path(px, r.map((v) => f.Y(v[1]))), "ink", 2.4) + line(`M${f.X(x)} ${f.T}V${H - f.B}`, "ink", 1.2, 'stroke-dasharray="3 3"') + dot(f.X(x), f.Y(rateOf(k, x)[1]), "ink", 4.5)];
  });
  const out = quiet(box); key(box, [...Object.values(WORDS).map(([w, c]) => [c, `a month, ${w}`, "dot"]), ["ink", "the expected number, with its range"]]);
  const go = () => { p.redraw(); const [a, m, b] = rateOf(k, x); say(out, `With an NAO of ${signed(x)}, ${WORDS[k][0]} expects `, [`${num(m)} lows a month`], ` (${num(a)} to ${num(b)}).`); };
  hover(p.svg, (px) => { x = clamp(Math.round(f.back(px) * 10) / 10, ...NAO); go(); }, () => {}); arrows(p.svg, (d) => { x = clamp(Math.round(10 * x + d) / 10, ...NAO); go(); }); ready = true; pick();
}

// ---- the effect on a grid of places
function effect(box, alt) {
  const M = DATA.map; let i = M.reduce((b, c, n) => (c[5] < M[b][5] ? n : b), 0), m; const strong = (e) => Math.min(1, Math.abs(Math.log(e)) / 0.45);
  const p = plot(box, alt, (W) => {
    m = sea(W, (X, Y, km) => M.map(([x, y, , , , e, lo, hi], n) => { const sure = lo > 1 || hi < 1, r = 210 * km; return `<circle cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="${(sure ? r * (0.45 + 0.55 * strong(e)) : r * 0.3).toFixed(1)}" fill="var(--${sure ? (e > 1 ? "f4" : "f1") : "muted"})" opacity="${sure ? (0.35 + 0.6 * strong(e)).toFixed(2) : 0.6}"${n === i ? ' stroke="var(--ink)" stroke-width="2.4"' : ""}/>`; }).join("")); return [m.H, m.s];
  });
  const out = quiet(box); key(box, [["f4", "more lows with a higher NAO", "dot"], ["f1", "fewer lows", "dot"], ["muted", "can't tell", "dot"]]); const deg = (v, a, b) => `${num(Math.abs(v), v % 1 ? 1 : 0)}°${v < 0 ? b : a}`;
  const go = () => { p.redraw(); const [, , lat, lon, n, e, lo, hi] = M[i], pc = (v) => `${signed(100 * (v - 1), 0)} %`; say(out, `${deg(lat, "N", "S")}, ${deg(lon, "E", "W")}: `, [`${pc(e)} lows`], ` for one more unit of the NAO (${pc(lo)} to ${pc(hi)}), from ${count(n)} lows.`); };
  hover(p.svg, (x, y) => { const d = M.map((c) => (m.X(c[0]) - x) ** 2 + (m.Y(c[1]) - y) ** 2); i = d.indexOf(Math.min(...d)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, M.length - 1); go(); }); go();
}

// ---- how many lows in a month, once the NAO is known
function month(box, alt) {
  let k = "portugal", ready = false; const pick = choose(box, NAMES, k, (v) => { k = v; if (ready) go(); }), x = slider(make("div", box, "tools"), "NAO of the month", Math.ceil(10 * NAO[0]) / 10, Math.floor(10 * NAO[1]) / 10, 0.1, -2, (v) => signed(v)), KS = range(0, DATA.most, 1);
  const p = plot(box, alt, (W) => {
    const H = 270, m = rateOf(k, x.value)[1], all = meanOf(P[k].counts), f = frame(W, H, [-0.7, DATA.most + 0.7], [0, 70], { yticks: [0, 20, 40, 60], left: 24, xticks: KS.filter((v) => v % 5 === 0).map((v) => [v, String(v)]), x: `lows within ${DATA.near} km in a month`, y: "chance, %" }), w = f.X(0.8) - f.X(0); let s = f.s;
    KS.forEach((n) => { const v = 100 * poisson(n, m); s += `<rect x="${(f.X(n) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${WORDS[k][1]})" opacity="${n >= DATA.many ? 0.9 : 0.45}"/>`; });
    return [H, s + line(path(KS.map(f.X), KS.map((n) => f.Y(100 * poisson(n, all)))), "ink", 1.6, 'stroke-dasharray="4 3"') + KS.map((n) => dot(f.X(n), f.Y(100 * poisson(n, all)), "ink", 2.6)).join("")];
  });
  const out = quiet(box); key(box, [["f4", `the rate that knows the NAO; dark: ${DATA.many} or more`, "band"], ["ink", "one rate for every month"]]);
  const more = (m) => 100 * (1 - range(0, DATA.many - 1, 1).reduce((s, n) => s + poisson(n, m), 0));
  const go = () => { x.put(); p.redraw(); const r = rateOf(k, x.value), a = meanOf(P[k].counts); say(out, `Expected near ${WORDS[k][0]}: ${num(r[1])} lows. The chance of ${DATA.many} or more is `, [`${num(more(r[1]), more(r[1]) < 1 ? 1 : 0)} %`], `. One rate for every month says ${num(more(a), more(a) < 1 ? 1 : 0)} %.`); };
  x.input.oninput = go; ready = true; pick();
}

const FIGURES = { winters, counts, effect, month };
