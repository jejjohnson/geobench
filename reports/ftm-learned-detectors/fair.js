// ---- tutorial 16.4: matched filter or network
const D = DATA, RUNS = [["desert_ragged", "desert"], ["city_ragged", "city"], ["farmland_ragged", "fields"], ["desert_published", "desert, published shapes"], ["city_published", "city, published shapes"], ["city_smooth", "city, smooth leaks"]], INKS = ["f4", "f2", "f3", "f1"], K = ["3", "10", "30"];
const wide = (rows) => { const v = Math.max(...rows.flatMap((r) => [r.half, ...r.likely].filter((x) => x != null))), top = Math.ceil(v / 100) * 100, step = top > 1200 ? 500 : top > 500 ? 200 : 100; return { x: [0, top * 1.06], ticks: range(0, top, step).filter((t) => t <= top).map((t) => [t, count(t)]) }; };

// ---- the curves
function race(box, alt) {
  const tools = make("div", box, "tools"), more = make("div", box, "tools"), host = make("div", box), W = Object.keys(D.share.city_ragged); let r = "city_ragged", k = "10";
  const at = (w) => D.share[r][w][k], go = curves(host, alt, { x: D.rates, log: true, first: 3, ticks: [[100], [200], [500], [1000], [2000]], xlab: "leak, kg/h in a wind of 3 m/s", ylab: "share of the leaks that are found", y: [0, 1.02], rows: shareRows, lines: () => W.map((w, i) => ({ y: at(w), colour: INKS[i], dots: true })), keys: W.map((w, i) => [INKS[i], w]), tell: (i) => [`Of the leaks of ${about(D.rates[i])} kg/h, found: `, ...W.flatMap((w, j) => [j ? ", " : "", [pc(at(w)[i], 0)], ` by ${j === 3 ? "the network" : w}`]), "."] });
  pick(tools, RUNS.map((x) => x[1]), 1, (j) => { r = RUNS[j][0]; go(); }); pick(more, K.map((v) => `${v} false finds`), 1, (j) => { k = K[j]; go(); });
}

// ---- the promise
function promise(box, alt) { views(box, RUNS.slice(0, 3).map((x) => x[1]), 1, RUNS.slice(0, 3).map(([r]) => (h) => { const rows = [...K, "turned 10"].flatMap((k) => [1, 2, 3].map((i) => ({ ...D.race[r][k][i], words: `${k.replace("turned 10", "10 upside-down")} ${k.startsWith("t") ? "" : "false "}finds: ${D.race[r][k][i].words}`, colour: INKS[i] }))); rowsOf(h, alt, rows, { ...wide(rows), first: 2, xlab: "leak that is found half of the time, kg/h", none: "above 2,200", tell: leaks }); })); }

// ---- who finds which
function who(box, alt) {
  const tools = make("div", box, "tools"); let r = "city_ragged", i = 3, f; const P = [["both", "f3", "both"], ["net", "f1", "the network alone"], ["rival", "f2", "heavy tails alone"], ["neither", "rule", "nobody"]], of = () => D.pairs[r]["10"];
  const p = plot(box, alt, (W) => { const H = 270, n = D.rates.length, w = of(), total = P.reduce((a, [k]) => a + w[k][0], 0); f = frame(W, H, [-0.5, n - 0.5], [0, 1], { yticks: [], left: 44, xticks: [0, 2, 4, 6, 8, 10].map((k) => [k, about(D.rates[k])]), x: "leak, kg/h in a wind of 3 m/s", y: "share of the leaks" }); const b = f.X(1) - f.X(0); return [H, f.s + rules(f, W, shareRows) + D.rates.map((_, k) => { let y = 0; return P.map(([q, c]) => { const v = w[q][k] / total, s = `<rect x="${f.X(k) - b * 0.42}" width="${b * 0.84}" y="${f.Y(y + v)}" height="${Math.max(0, f.Y(y) - f.Y(y + v))}" fill="var(--${c})" opacity="${k === i ? 1 : 0.65}"/>`; y += v; return s; }).join(""); }).join("")]; });
  key(box, P.map(([, c, w]) => [c, w, "dot"])); const out = quiet(box), go = () => { p.redraw(); const w = of(), total = P.reduce((a, [k]) => a + w[k][0], 0); say(out, `Of ${total} leaks of ${about(D.rates[i])} kg/h, both find ${w.both[i]}, `, [`the network alone ${w.net[i]}`], ", ", [`heavy tails alone ${w.rival[i]}`], `, and nobody ${w.neither[i]}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, D.rates.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, D.rates.length - 1); go(); }); pick(tools, RUNS.map((x) => x[1]), 1, (j) => { r = RUNS[j][0]; go(); });
}

// ---- by the ground
function under(box, alt) {
  const G = [["strange", ["ordinary ground", "middle", "strange ground"]], ["bright", ["dark ground", "middle", "bright ground"]]], tools = make("div", box, "tools"), hosts = G.map(() => make("div", box));
  G.forEach(([g, words], j) => views(hosts[j], ["desert", "city", "fields"], 1, RUNS.slice(0, 3).map(([r]) => (h) => { const o = D.grounds[r][g], names = Object.keys(o), rows = words.flatMap((w, t) => names.map((n, i) => ({ ...o[n][t], words: `${w}: ${i ? "network" : "heavy tails"}`, colour: i ? "f1" : "f2" }))); rowsOf(h, alt, rows, { ...wide(rows), first: 5, xlab: "leak that is found half of the time, kg/h", none: "above 2,200", tell: leaks }); })));
  pick(tools, ["by strangeness", "by brightness"], 0, (j) => { hosts.forEach((h, k) => (h.style.display = k === j ? "" : "none")); window.dispatchEvent(new Event("resize")); });
}

// ---- three trainings
function fooled(box, alt) { const G = ["desert", "city"]; views(box, G, 1, G.map((g) => (h) => { const rows = D.seeds[g].map((r, i) => ({ ...r, colour: i ? "f1" : "f3" })); rowsOf(h, alt, rows, { ...wide(rows), first: 1, xlab: "leak that is found half of the time, kg/h", none: "above 2,200", tell: leaks }); })); }

const FIGURES = { race, promise, who, under, fooled };
