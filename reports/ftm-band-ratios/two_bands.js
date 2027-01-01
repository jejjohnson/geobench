// ---- tutorial 11.1: one leak from two bands, two days, or both
const N = D.size, WAYS = Object.keys(D.ways), said = { MBSP: "two bands, one day", SBMP: "one band, two days", MBMP: "two bands, two days" };

// ---- the four pictures
function pictures(box, alt) {
  const tools = make("div", box, "tools"), P = D.pictures.map((p) => Float32Array.from(unpack(p.light, Uint16Array), (v) => v / 60000)), names = ["2.2 µm, with the leak", "1.6 µm, with the leak", "2.2 µm, before", "1.6 µm, before"]; let n = 0, i = -1;
  const paint = pixelMap(box, alt, N, N, (k) => { const [a, b] = D.pictures[n].range; const v = (P[n][k] - a) / (b - a); return ["ink", document.documentElement.classList.contains("dark") ? v : 1 - v]; }, (k) => { i = k; tell(); }), out = quiet(box);
  const tell = () => (i < 0 ? say(out, "Dark is dark ground, or gas. Point at a pixel to follow it through the four pictures.") : say(out, "This pixel sends back ", [pc(P[n][i])], " of the light. In the four pictures: ", P.map((p) => pc(p[i])).join(", "), "."));
  pick(tools, names, 0, (k) => { n = k; paint(); tell(); });
}

// ---- the three signals, as gas
function three(box, alt) {
  const tools = make("div", box, "tools"), M = WAYS.map((w) => unpack(D.ways[w].map, Int16Array)); let n = 2, i = -1;
  const paint = pixelMap(box, alt, N, N, (k) => gasShade(2 * M[n][k], D.full), (k) => { i = k; tell(); });
  key(box, [["f1", "more gas than in the usual pixel", "dot"], ["f4", "less, which can't be", "dot"]]); const out = quiet(box);
  const tell = () => { const w = D.ways[WAYS[n]]; i < 0 ? say(out, `${WAYS[n]}, ${said[WAYS[n]]}: the empty desert scatters by `, [ppmm(w.noise)], ", and the best pixel of the leak reads ", [ppmm(w.peak)], ".") : say(out, "This pixel reads ", ...WAYS.flatMap((v, k) => [[ppmm(2 * M[k][i])], ` with ${v}${k < 2 ? ", " : "."}`])); };
  pick(tools, WAYS.map((w) => `${w}: ${said[w]}`), 2, (k) => { n = k; i = -1; paint(); tell(); });
}

// ---- the curve
function curve(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "The signal is", 0.1, 20, 0.1, 8.6, (v) => `${num(v)} %`), X = D.axis, names = ["one", "two"], inks = ["f4", "f1"], most = 100000;
  const back = (k, y) => between(D.curves[k], X, y);
  const p = plot(box, alt, (W) => { const H = 280, f = frame(W, H, [0, most], [0, 0.3], { yticks: [], left: 40, xticks: [0, 25000, 50000, 75000].map((v) => [v, count(v)]), x: "gas in the pixel, ppm·m", y: "signal, %" }), y = s.value / 100; return [H, f.s + rules(f, W, [0, 0.1, 0.2, 0.3].map((v) => [v, num(100 * v, 0)])) + boxed("cu", f, W, H, names.map((k, j) => line(path([0, ...X].map(f.X), [0, ...D.curves[k]].map(f.Y)), inks[j], 2.4) + line(path([0, most].map(f.X), [0, most * D.slopes[k]].map(f.Y)), inks[j], 1.3, 'stroke-dasharray="4 3"') + `<line x1="${f.L}" x2="${f.X(back(k, y))}" y1="${f.Y(y)}" y2="${f.Y(y)}" stroke="var(--ink)" stroke-dasharray="2 3"/>` + dot(f.X(back(k, y)), f.Y(y), inks[j], 5)).join(""))]; });
  key(box, [["f4", "2.2 µm alone (SBMP)"], ["f1", "2.2 against 1.6 µm (MBSP, MBMP)"]]); const out = quiet(box);
  const go = () => { s.put(); p.redraw(); const y = s.value / 100, a = back("one", y), b = back("two", y); say(out, "That is ", [ppmm(a)], " from one band, or ", [ppmm(b)], " from two. The dashed straight line would say ", [ppmm(y / D.slopes.two)], " for two."); };
  s.input.oninput = go; go();
}

// ---- leaks of our own
function planted(box, alt) {
  const tools = make("div", box, "tools"), R = Object.keys(D.planted).map(Number), inks = ["f3", "f4", "f1"]; let i = 3, bent = 0, f;
  const p = plot(box, alt, (W) => { const H = 300; f = frame(W, H, [-0.5, R.length - 0.5], [-1.5, 4], { yticks: [], left: 40, xticks: R.map((r, k) => [k, num(r / 1000, 0)]), x: "size of the leak, t/h", y: "mass that is read, over the truth" }); return [H, f.s + rules(f, W, [-1, 0, 1, 2, 3].map((v) => [v, num(v, 0)])) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(1)}" y2="${f.Y(1)}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + R.map((r, k) => WAYS.map((w, j) => { const [a, m, b] = D.planted[r][w + (bent ? " straight" : "")], x = f.X(k + (j - 1) * 0.24); return `<line x1="${x}" x2="${x}" y1="${f.Y(a)}" y2="${f.Y(b)}" stroke="var(--${inks[j]})" stroke-width="${k === i ? 7 : 4}" opacity="0.55"/>` + dot(x, f.Y(m), inks[j], k === i ? 5 : 4); }).join("")).join("")]; });
  key(box, WAYS.map((w, j) => [inks[j], w, "dot"])); const out = quiet(box);
  const go = () => { p.redraw(); say(out, `A leak of ${num(R[i] / 1000, 0)} t/h. In two of three tries `, ...WAYS.flatMap((w, j) => { const [a, , b] = D.planted[R[i]][w + (bent ? " straight" : "")]; return [`${w} reads `, [`${num(a, 2)} to ${num(b, 2)}`], j < 2 ? ", " : " times its mass."]; })); };
  pick(tools, ["read from the curve", "read from a straight line"], 0, (k) => { bent = k; go(); });
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, R.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); });
}

// ---- the season
function season(box, alt) {
  const S = D.season, all = unpack(S.maps, Int8Array), n = S.size, L = S.days.length, tools = make("div", box, "tools"), start = S.days.indexOf("20191120") < 0 ? S.days.findIndex((d) => d > "20191120") : S.days.indexOf("20191120"); let at = -1, timer = 0;
  const day = slider(tools, "Day", 0, L - 1, 1, start, (v) => dayOf(S.days[v])), value = (i) => all[day.value * n * n + i] * S.step;
  const paint = pixelMap(box, alt, n, n, (i) => gasShade(value(i), D.full), (i) => { at = i; tell(); });
  key(box, [["f1", "gas", "dot"], ["f4", "less than none: a flame, or changed ground", "dot"]]); const out = quiet(box);
  const tell = () => (at < 0 ? say(out, [dayOf(S.days[day.value])], ". The leak starts in the middle, and the frame is 1.1 km wide.") : say(out, [dayOf(S.days[day.value])], ": this pixel reads about ", [ppmm(value(at))], "."));
  const go = () => { day.put(); paint(); tell(); };
  const stop = () => { clearInterval(timer); timer = 0; play.textContent = "Play"; }, play = button(tools, "Play", () => { if (timer) return stop(); play.textContent = "Stop"; if (day.value >= L - 1) day.value = 0; timer = setInterval(() => { if (!box.isConnected || day.value >= L - 1) return stop(); day.value = day.value + 1; go(); }, 450); });
  day.input.oninput = () => { stop(); go(); }; go();
}

const FIGURES = { pictures, three, curve, planted, season };
