// ---- the data: 270 boxes, 516 months, and the saved parts
const unpack = (s) => new Int16Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const NT = 516, NS = DATA.lon.length, WEST = -6, NORTH = 45, COLS = 43, ROWS = 15;
const sea = (() => { let all; return (n, k) => 7 + (all ??= Uint8Array.from(atob(DATA.sea), (c) => c.charCodeAt(0)))[n * NS + k] / 10; })();
const ready = {}, series = (key, s) => (ready[key] ??= Float32Array.from(unpack(s), (v) => v / 100));
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const when = (n) => 1982 + (n + 0.5) / 12, monthOf = (n) => `${MONTHS[n % 12]} ${1982 + Math.floor(n / 12)}`;
const where = (k) => { const e = DATA.lon[k]; return `${num(DATA.lat[k])}° N, ${num(Math.abs(e))}° ${e < 0 ? "W" : "E"}`; };
const warm = (v, d = 1) => `${num(v, d)} °C`, signed = (v, d = 1) => (v < 0 ? "− " : "+ ") + num(Math.abs(v), d);
const LION = DATA.places[0], AUGUST = 499;

// ---- colours: blue for low and cold, orange for high and warm
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * clamp(t, 0, 1))).join(",")})`;
const diverge = (t) => { const v = clamp(t, -1, 1); return mix(rgb("paper"), rgb(v < 0 ? "f4" : "f1"), Math.abs(v)); };
const themed = (draw) => new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
const group = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = group(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const placed = (box, act) => choose(box, DATA.names.map((w, i) => [i, w]), 0, act);

function map(box, alt, colour, pick, chosen) {
  const g = plot(box, alt, (W) => {
    const c = W / COLS, h = c * 1.26; let s = "", top = "";
    for (let k = 0; k < NS; k++) { const x = (DATA.lon[k] - 0.5 - WEST) * c, y = (NORTH - DATA.lat[k] - 0.5) * h, r = `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${c.toFixed(1)}" height="${h.toFixed(1)}"`; s += `${r} fill="${colour(k)}" stroke="var(--rule)" stroke-width="0.5"/>`; if (k === chosen()) top = `${r} fill="none" stroke="var(--ink)" stroke-width="2.5"/>`; }
    return [h * ROWS + 2, s + top];
  });
  g.svg.style.cursor = "pointer";
  g.svg.addEventListener("click", (e) => { const [x, y] = at(g.svg, e), c = g.svg.clientWidth / COLS, i = WEST + Math.floor(x / c) + 0.5, j = NORTH - Math.floor(y / (c * 1.26)) - 0.5, k = DATA.lon.findIndex((v, q) => v === i && DATA.lat[q] === j); if (k >= 0) pick(k); });
  themed(g.redraw); return g;
}
function legend(box) { const r = make("div", box, "say"), a = make("span", r), c = make("span", r), b = make("span", r); return (from, to, words, colours) => { a.textContent = from; b.textContent = `${to}, ${words}`; c.style.cssText = `display:inline-block;width:120px;height:10px;border:1px solid var(--rule);margin:0 6px;background:linear-gradient(90deg,${colours.map((q) => `var(--${q})`).join(",")})`; }; }
const ticks = (a, b, W) => { const out = [], step = [1, 2, 5, 10, 20].find((k) => (b - a) / k <= W / 60); for (let y = Math.ceil(a / step) * step; y < b - 0.2; y += step) out.push([y, String(y)]); return out; };

// ---- the data: a map for one month, and one box over 43 years
function start(box, alt) {
  let k = LION; const tools = make("div", box, "tools"), month = slider(tools, "Month", 0, NT - 1, 1, AUGUST + 12, monthOf);
  const go = () => { month.put(); m.redraw(); c.redraw(); say(out, `${monthOf(month.value)}, ${where(k)}: `, [warm(sea(month.value, k))], "."); };
  const m = map(box, alt, (i) => diverge((sea(month.value, i) - 19.5) / 10.5), (i) => { k = i; go(); }, () => k); legend(box)("9", "30 °C", "temperature", ["f4", "paper", "f1"]);
  const c = plot(box, "The temperature of the chosen box from 1982 to 2024", (W) => { const f = frame(W, 190, [1982, 2025], [7, 32], { yticks: [10, 15, 20, 25, 30], xticks: ticks(1982, 2025, W), x: "year", y: "temperature of the chosen box, °C" }), xs = [], ys = []; for (let n = 0; n < NT; n++) { xs.push(f.X(when(n))); ys.push(f.Y(sea(n, k))); } return [190, f.s + line(path(xs, ys), "f4", 1.2) + dot(xs[month.value], ys[month.value], "f1", 5)]; });
  const out = make("div", box, "say"); month.input.addEventListener("input", go); go();
}

// ---- one draw of each part before any reading, and the covariance between months
const PARTS = [["trend", "Trend", "f1"], ["season", "Season", "f3"], ["weather", "Weather", "f2"]];
function build(box, alt) {
  const on = { trend: true, season: true, weather: true }, n = 240, P = DATA.prior, C = DATA.kernels;
  const g = group(box), all = PARTS.map(([k, w]) => [k, button(g, w, () => { on[k] = !on[k]; go(); })]), row = make("div", box, "row"), left = make("div", row), right = make("div", row);
  make("b", left, "", "One draw of each part, 20 years, °C"); make("b", right, "", "Covariance between the first 48 months");
  const a = plot(left, alt, (W) => {
    let s = "", y = 0;
    const panel = (f, colour, words, size, H, faint) => { const xs = [], ys = [], mid = y + 18 + (H - 22) / 2, up = (v) => mid - (v / size) * ((H - 22) / 2); for (let i = 0; i < n; i++) { xs.push(26 + (i / n) * (W - 30)); ys.push(up(f(i))); } for (const v of [-size, 0, size].map((v) => Math.trunc(v))) s += `<line x1="26" x2="${W - 4}" y1="${up(v)}" y2="${up(v)}" stroke="var(--rule)"/>` + text(21, up(v) + 4, num(v, 0), "end"); s += text(26, y + 11, words, "start", "ink") + line(path(xs, ys), colour, 1.4, faint ? 'opacity="0.15"' : ""); y += H; };
    PARTS.forEach(([k, w, c]) => panel((i) => P[k][i], c, w + (on[k] ? "" : " (off)"), k === "season" ? 5 : 2, k === "season" ? 92 : 78, !on[k]));
    panel((i) => PARTS.reduce((t, [k]) => t + (on[k] ? P[k][i] : 0), 0), "ink", "Their sum", 6, 112); return [y, s];
  });
  const b = make("canvas", right); b.width = b.height = 48; b.style.cssText = "image-rendering:pixelated;aspect-ratio:1;border:1px solid var(--rule);max-width:320px;width:100%"; b.setAttribute("role", "img"); b.setAttribute("aria-label", "The covariance between months of the parts that are switched on");
  const shade = () => { const c = b.getContext("2d"), sum = (d) => PARTS.reduce((t, [k]) => t + (on[k] ? C[k][d] : 0), 0), top = sum(0) || 1; for (let i = 0; i < 48; i++) for (let j = 0; j < 48; j++) { c.fillStyle = diverge(-sum(Math.abs(i - j)) / top); c.fillRect(j, i, 1, 1); } say(out, "Blue: the two months go together. Orange: they go against each other. The darkest blue is ", [`${num(sum(0), 2)} °C²`], "."); };
  const out = make("div", right, "say"), go = () => { all.forEach(([k, q]) => q.setAttribute("aria-pressed", on[k])); a.redraw(); shade(); }; themed(shade); go();
}

// ---- a toy that was computed (12 months, 5 places): A, whitened, diagonal
function diagonal(box, alt) {
  const T = DATA.toy, N = T.nt * T.ns, M = { A: unpack(T.A), B: unpack(T.B), D: unpack(T.D) };
  const words = { A: "The covariance A. The 12 × 12 blocks are months, and inside each block are the 5 places.", B: "Whitened: the fast product is now the identity, and only the slow one is left on top of it.", D: "Rotated into the slow patterns: everything is on the diagonal. Each entry is a slow share plus one." };
  let k = "A"; const first = choose(box, [["A", "1. As it is"], ["B", "2. Whitened"], ["D", "3. Rotated"]], "A", (q) => { k = q; draw(); }), c = make("canvas", box), out = make("div", box, "say"); c.width = c.height = N; c.style.cssText = "image-rendering:pixelated;aspect-ratio:1;border:1px solid var(--rule);max-width:380px;width:100%"; c.setAttribute("role", "img"); c.setAttribute("aria-label", alt);
  const draw = () => { const g = c.getContext("2d"); M[k].forEach((v, i) => { g.fillStyle = diverge(-v / 99); g.fillRect(i % N, Math.floor(i / N), 1, 1); }); out.textContent = words[k]; }; themed(draw); first();
}

// ---- one place, split into its parts
function split(box, alt) {
  let p = 0, from = 216, many = false; const get = (key) => series(`${p}${key}`, DATA.split[p][key]), draw = (k, i) => series(`${p}${k}${i}`, DATA.split[p].draws[k][i]);
  const first = placed(box, (q) => { p = q; go(); }), tools = make("div", box, "tools"), month = slider(tools, "Month", from, NT - 1, 1, 259, monthOf);
  const press = (words, act) => { const b = button(tools, words, () => { b.setAttribute("aria-pressed", act()); go(); }); b.setAttribute("aria-pressed", false); };
  press("Five draws", () => (many = !many)); press("All 43 years", () => { from = from ? 0 : 216; month.input.min = from; return !from; });
  const LIM = { trend: [[-1.3, 1.3], [-1, 0, 1]], season: [[-9, 9], [-5, 0, 5]], weather: [[-3.7, 3.7], [-3, 0, 3]] };
  const c = plot(box, alt, (W) => {
    let s = "", y = 0; const T = [when(from) - 0.04, 2025];
    const panel = (H, words, colour, v, [lim, yt], sd, rows) => {
      const q = frame(W, H, T, lim, { yticks: yt, xticks: ticks(...T, W), x: " ", bottom: 24, y: words }), xs = [], line_ = (u) => path(xs, xs.map((_, i) => q.Y(u(from + i)))); for (let n = from; n < NT; n++) xs.push(q.X(when(n)));
      s += `<g transform="translate(0 ${y})">` + q.s; if (sd && !many) s += fill(area(xs, xs.map((_, i) => q.Y(v(from + i) - 2 * sd[from + i])), xs.map((_, i) => q.Y(v(from + i) + 2 * sd[from + i]))), colour, 0.25);
      s += rows && many ? rows.map((r) => line(line_((n) => r[n]), colour, 0.9, 'opacity="0.6"')).join("") : line(line_(v), colour, 1.5);
      const x = q.X(when(month.value)); s += `<line x1="${x}" x2="${x}" y1="${q.T}" y2="${H - q.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + dot(x, q.Y(v(month.value)), colour, 5) + "</g>"; y += H;
    };
    const Y = get("y"), m = DATA.split[p].mean; panel(150, "Temperature, °C from the mean of the box", "ink", (n) => Y[n] - m, [[-10, 10], [-5, 0, 5]]);
    PARTS.forEach(([k, w, col]) => { const v = get(k); panel(k === "season" ? 100 : 124, `${w}, °C`, col, (n) => v[n], LIM[k], get(k + "_sd"), [0, 1, 2, 3, 4].map((i) => draw(k, i))); }); return [y, s];
  });
  const out = make("div", box, "say"); function go() { const n = month.value, r = (v) => Math.round(v * 100) / 100, t = r(get("trend")[n]), e = r(get("season")[n]), w = r(get("weather")[n]), a = r(get("y")[n]), m = r(a - t - e - w); month.put(); c.redraw(); say(out, `${monthOf(n)}, ${DATA.names[p]}: `, [warm(a, 2)], ` = ${num(m, 2)} (mean) ${signed(t, 2)} (trend) ${signed(e, 2)} (season) ${signed(w, 2)} (weather)`); }
  month.input.addEventListener("input", go); first();
}

// ---- the season's kernel with and without its yearly mean: who holds the warming?
function leak(box, alt) {
  let k = "season_keeps_mean"; const first = choose(box, [["season_keeps_mean", "The usual season kernel"], ["ours", "Without its yearly mean"]], k, (q) => { k = q; go(); });
  const c = plot(box, alt, (W) => {
    const f = frame(W, 250, [1982, 2025], [-1.7, 1.7], { yticks: [-1, 0, 1], xticks: ticks(1982, 2025, W), x: "year", y: "mean of the year over the whole sea, °C" }); let s = f.s;
    for (const [part, colour] of [["season", "f3"], ["trend", "f1"]]) { const [m, sd] = DATA.leak[`${k}_${part}`], xs = m.map((_, i) => f.X(1982.5 + i)); s += fill(area(xs, m.map((v, i) => f.Y(v - 2 * sd[i])), m.map((v, i) => f.Y(v + 2 * sd[i]))), colour, 0.25) + line(path(xs, m.map(f.Y)), colour, 2); } return [250, s];
  }); key(box, [["f1", "trend"], ["f3", "season"], ["muted", "two standard deviations", "band"]]);
  const out = make("div", box, "say"), last = (q) => { const m = DATA.leak[`${k}_${q}`][0], a = (from) => m.slice(from, from + 10).reduce((x, v) => x + v / 10, 0); return a(33) - a(0); };
  const go = () => { c.redraw(); say(out, "Last ten years minus the first ten: ", [warm(last("trend"), 2)], " in the trend and ", [warm(last("season"), 2)], " in the season."); }; first();
}

// ---- the warming in every box
function warming(box, alt) {
  let what = "gp", k = LION; const V = DATA.warming, SHOW = { gp: ["0.7", "1.6 °C", "last ten years minus the first ten", ["paper", "f1"], (v) => (v - 0.7) / 0.9], gp_sd: ["0.05", "0.12 °C", "one standard deviation", ["paper", "f2"], (v) => (v - 0.05) / 0.07] }; SHOW.line = SHOW.gp; SHOW.line_sd = SHOW.gp_sd;
  const first = choose(box, [["gp", "Sum of GPs"], ["line", "Straight lines"], ["gp_sd", "Error bar, GPs"], ["line_sd", "Error bar, lines"]], "gp", (q) => { what = q; go(); });
  const m = map(box, alt, (i) => mix(rgb("paper"), rgb(what.endsWith("sd") ? "f2" : "f1"), SHOW[what][4](V[what][i])), (i) => { k = i; go(); }, () => k), bar = legend(box), out = make("div", box, "say");
  const go = () => { m.redraw(); bar(...SHOW[what].slice(0, 4)); say(out, `${where(k)}: `, [`${num(V.gp[k], 2)} ± ${num(V.gp_sd[k], 2)} °C`], " from the sum of GPs, ", [`${num(V.line[k], 2)} ± ${num(V.line_sd[k], 2)} °C`], " from a straight line. Tap another box."); }; first();
}

// ---- 2021 to 2024, hidden and predicted
function future(box, alt) {
  let p = 0, what = "gp"; const G = [0, 1].map(() => make("div", box)), WAYS = { gp: "f4", more: "f3", line: "f1" };
  const first = [placed(G[0], (q) => { p = q; go(); }), choose(G[1], [["gp", "Sum of GPs"], ["more", "Sum of GPs and one line"], ["line", "The usual way"]], "gp", (q) => { what = q; go(); })];
  const c = plot(box, alt, (W) => {
    const f = frame(W, 260, [2011, 2025], [-3.4, 4.4], { yticks: [-2, 0, 2, 4], xticks: ticks(2011, 2025, W), x: "year", y: "°C from the mean of that calendar month, 1982 to 2020" }), F = DATA.future[p], at_ = (n) => f.X(when(n)), xs = F[what].map((_, i) => at_(468 + i)), col = WAYS[what];
    return [260, f.s + `<line x1="${f.X(2021)}" x2="${f.X(2021)}" y1="${f.T}" y2="${260 - f.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + text(f.X(2021) + 4, f.T + 10, "hidden", "start") + fill(area(xs, F[what].map((v, i) => f.Y(v - 2 * F[what + "_sd"][i])), F[what].map((v, i) => f.Y(v + 2 * F[what + "_sd"][i]))), col, 0.22) + line(path(xs, F[what].map(f.Y)), col, 2.4) + F.seen.map((v, i) => dot(at_(348 + i), f.Y(v), i < 120 ? "muted" : "ink", 2.2)).join("")];
  }); const out = make("div", box, "say");
  function go() { const F = DATA.future[p], e = F[what].map((v, i) => F.seen[120 + i] - v), r = Math.sqrt(e.reduce((a, v) => a + v * v, 0) / 48), i = e.filter((v, j) => Math.abs(v) < 2 * F[what + "_sd"][j]).length; c.redraw(); say(out, `${DATA.names[p]}, 48 hidden months: error `, [warm(r, 2)], ", ", [`${i} of 48`], " inside two error bars."); }
  first.forEach((f) => f());
}

const FIGURES = { start, build, diagonal, split, leak, warming, future };
