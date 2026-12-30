// ---- rates that are read from the list of quakes: the power law f4, networks f1 and f2, the truth of a made record in ink
const spanWords = (d) => (d < 1 / 24 ? `${num(d * 1440, d < 0.007 ? 1 : 0)} min` : d < 1 ? `${num(d * 24, 0)} hours` : `${num(d, 0)} day${Math.round(d) === 1 ? "" : "s"}`);

// ---- the rate through the days of two large shocks
const READER = { power: ["Power law", "f4", "the power law"], net: ["Network", "f1", "the network that read 202 quakes"], taught: ["Network, taught on made quakes", "f2", "the network that read made quakes"] };
function days(box, alt) {
  let m = "net", show = false, spot = null, f; const [a, b, step] = DATA.window, [T, M] = DATA.quakes, pick = choose(box, Object.entries(READER).map(([k, v]) => [k, v[0]]), m, (k) => { m = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, cut = 96, low = -1.5, high = 4; f = frame(W, H, [a, b], [low, high], { yticks: [], top: cut + 28, left: 50, xticks: range(Math.ceil(a) + 1, b - 2, 4).map((v) => [v, dayWords(v)]), x: " ", y: "magnitude" }); const up = (v) => cut - 6 - (v / 3.6) * (cut - 26), curve = (k) => line(path(DATA.rates[k].map((_, i) => f.X(a + i * step)), DATA.rates[k].map((v) => f.Y(clamp(v, low, high)))), READER[k][1], k === m ? 2 : 1.4, k === m ? "" : 'opacity="0.45"');
    let s = [0, 1, 2, 3].map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${up(v).toFixed(1)}" y2="${up(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, up(v) + 4, v + 3, "end")).join("") + text(0, cut + 18, "quakes a day", "start") + f.s + powers(f, b, -1, 4); T.forEach((t, i) => { s += line(`M${f.X(t).toFixed(1)} ${up(0).toFixed(1)}V${up(M[i]).toFixed(1)}`, "ink", 0.8, 'opacity="0.6"'); });
    s += (m === "power" ? "" : curve("power")) + curve(m); if (spot !== null) s += line(`M${f.X(a + spot * step).toFixed(1)} ${H - f.B}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  key(box, [["ink", "quakes"], ["f4", "power law"], ["f1", "network"], ["f2", "network, taught"]]); const out = quiet(box), go = () => { p.redraw(); if (spot === null) { say(out, [`${T.length} quakes`], " in these days. Touch the plot to read the rates."); return; } const t = a + spot * step, at = (k) => { const v = 10 ** DATA.rates[k][spot]; return num(v, v < 10 ? 1 : 0); }; say(out, `${dayWords(t)}, ${hourWords(t)}: ${m === "power" ? "" : READER[m][2] + " says "}`, [`${at(m)} quakes a day`], m === "power" ? ", says the power law." : `, and the power law ${at("power")}.`); };
  hover(p.svg, (x) => { spot = clamp(Math.round((f.back(x) - a) / step), 0, DATA.rates.net.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- one quake alone: the rate after it, from networks that have read more and more
function after(box, alt) {
  const [a, b, n] = DATA.since, sizes = Object.keys(DATA.after).filter((k) => k !== "truth").map(Number).sort((x, y) => x - y); let i = 0, show = false, spot = Math.round(n * 0.75), f; const pick = choose(box, sizes.map((v, k) => [k, `${v.toLocaleString("en")} quakes`]), 0, (k) => { i = k; if (show) go(); }), xs = Array.from({ length: n }, (_, k) => a + ((b - a) * k) / (n - 1));
  const p = plot(box, alt, (W) => {
    const low = -1.5, high = 4; f = frame(W, 330, [a, b], [low, high], { yticks: [], left: 50, xticks: spansIn(10 ** a, 10 ** b), x: "time since the quake", y: "quakes a day" }); const X = xs.map(f.X), curve = (v, c, w, o) => line(path(X, v.map((u) => f.Y(clamp(u, low, high)))), c, w, o); let s = f.s + powers(f, b, -1, 4);
    DATA.magnitudes.forEach((m, k) => { s += curve(DATA.after.truth[k], "ink", 1.3, 'stroke-dasharray="5 4" opacity="0.7"') + curve(DATA.after[sizes[i]][k], "f1", 1.2 + 0.5 * k, `opacity="${0.45 + 0.18 * k}"`); }); return [330, s + line(`M${X[spot].toFixed(1)} ${330 - f.B}V20`, "ink", 1, 'stroke-dasharray="3 3"')];
  });
  key(box, [["f1", "the network, after magnitude 3, 4, 5, 6 (thicker)"], ["ink", "the truth"]]); const out = quiet(box), go = () => { p.redraw(); const k = DATA.magnitudes.length - 1, r = 10 ** (DATA.after[sizes[i]][k][spot] - DATA.after.truth[k][spot]); say(out, `${spanWords(10 ** xs[spot])} after a quake of magnitude ${DATA.magnitudes[k]}, the network's rate is `, [`${num(r, r < 0.1 ? 2 : r < 10 ? 1 : 0)} times`], " the true one."); };
  hover(p.svg, (x) => { spot = clamp(Math.round(((f.back(x) - a) / (b - a)) * (n - 1)), 0, n - 1); go(); }, () => {}); show = true; pick();
}

// ---- what a reader still loses, against how much it has read
const KIND = { power: ["the power law", "f4"], both: ["the power law times a network", "f3"], net: ["the network alone", "f1"] };
function learn(box, alt) {
  const L = DATA.learn, all = (k, v) => L.filter((o) => o.kind === k && o.quakes === v).map((o) => o.lost).sort((x, y) => x - y), mid = (k, v) => { const u = all(k, v); return u[(u.length - 1) >> 1]; }, sizes = [...new Set(L.map((o) => o.quakes))].sort((x, y) => x - y), low = -4, high = 0.3; let i = 1, f;
  const p = plot(box, alt, (W) => {
    f = frame(W, 300, [2, 4.45], [low, high], { yticks: [], left: 48, xticks: [[2, "100"], [3, "1,000"], [4, "10,000"]], x: "quakes it has read", y: "lost against the truth, nats a quake" }); let s = f.s + powers(f, 4.45, low, 0);
    for (const [k, [, c]] of Object.entries(KIND)) { const up = (v) => f.Y(clamp(lg(Math.max(v, 1e-9)), low, high)), Y = sizes.map((v) => up(mid(k, v))), X = sizes.map((v) => f.X(lg(v))); s += line(path(X, Y), c, 2.2) + X.map((x, j) => dot(x, Y[j], c, j === i ? 6 : 4)).join("") + sizes.flatMap((v, j) => all(k, v).map((u) => dot(X[j], up(u), c, 2))).join(""); } return [300, s];
  });
  key(box, [["f1", "network", "dot"], ["f3", "power law × network", "dot"], ["f4", "power law", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const at = (k) => num(Math.max(0, mid(k, sizes[i])), 3); say(out, `After ${sizes[i].toLocaleString("en")} quakes the middle one of the networks still loses `, [`${at("net")} nats a quake`], `, and the power law ${at("power")}.`); };
  hover(p.svg, (x) => { const v = f.back(x); i = sizes.reduce((q, s, j) => (Math.abs(lg(s) - v) < Math.abs(lg(sizes[q]) - v) ? j : q), 0); go(); }, () => {}); go();
}

const FIGURES = { days, after, learn };
