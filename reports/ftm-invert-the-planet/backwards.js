// ---- tutorial 33.2: a flux for every box, with a run forwards and a run backwards
const F = D.feet, W2 = D.twice, M = D.memory, O = D.rounds, X = D.change, Y = D.cases;
const EYES = { mhd: ["a flask in Ireland", { lat: 53.3, lon: -9.9 }, 8], mlo: ["a flask on Mauna Loa", { lat: 19.5, lon: -155.6 }, 8], cgo: ["a flask in Tasmania", { lat: -40.7, lon: 144.7 }, 8], sahel: ["the satellite over the Sahel", { lat: 14, lon: 15 }, 8] };
const nameOf = (k) => (SOURCES[k][0] ? "wetlands, " : "") + SOURCES[k][1];

// footprints: what a Tg from each box and month would have done to one reading
function feet(box, alt) {
  const V = maps(F.maps), tools = make("div", box, "tools"); let n = 0, hit = null, go; const bar = make("div", box, "tools"), ago = slider(bar, "months before", 0, 8, 1, 0, (k) => (k ? String(k) : "the same month")); player(bar, ago, 9, () => go(), 700);
  const at = () => V.at(n * 12 + 8 - +ago.value), map = world(box, alt, (i) => steep(at()[i], 0.02, 5), { marks: () => [{ ...EYES[F.names[n]][1], words: "the reading" }], point: (i) => { hit = i; go(); } }); key(box, [["f1", "ppb in this reading for a Tg out of this box in a month: pale from 0.02, full colour at 5", "dot"]]); const out = quiet(box);
  go = () => { map(); const k = 8 - +ago.value; say(out, `A Tg let out in ${MONTH[k]}: at most `, [ppb(F.most[n][k], 2)], " in the reading of September", ...(hit == null ? ["."] : [`, and ${ppb(at()[hit], 2)} from ${spot(hit)}.`])); };
  pick(tools, F.names.map((k) => EYES[k][0]), 0, (k) => { n = k; if (go) go(); }); moved([ago], go);
}

// one number, two runs
function twice(box, alt) {
  const p = W2.pairs; let i = 0; const s = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [-4, 1], [-4, 1], { yticks: [], xticks: range(-4, 1, 1).map((e) => [e, String(Number((10 ** e).toPrecision(1)))]), left: 50, x: "run forwards, ppb", y: "run backwards, ppb" }); return [H, f.s + rules(f, W, range(-4, 1, 1).map((e) => [e, String(Number((10 ** e).toPrecision(1)))])) + line(path([f.X(-4), f.X(1)], [f.Y(-4), f.Y(1)]), "muted", 1, 'stroke-dasharray="4 4"') + W2.points.filter((v) => v[0] > 1e-4 && v[1] > 1e-4).map((v) => dot(f.X(lg(v[0])), f.Y(lg(v[1])), "f4", 2.6)).join("") + dot(f.X(lg(p[i][4])), f.Y(lg(p[i][5])), "f1", 5)]; });
  const tools = make("div", box, "tools"), out = quiet(box), go = () => { s.redraw(); const v = p[i]; say(out, `A Tg of ${MONTH[v[3]]} from ${v[1] === "wetlands" ? "the wetlands of " : ""}${v[2]} in ${EYES[v[0]][0]}: `, [`${v[4].toFixed(5)} ppb`], " forwards, ", [`${v[5].toFixed(5)} ppb`], " backwards."); }; const step = slider(tools, "pair", 1, p.length, 1, 1, (k) => String(k)); moved([step], () => { i = +step.value - 1; go(); });
}

// how long the air remembers where a gas came from
function memory(box, alt) {
  let n = 0, go; const tools = make("div", box, "tools"), host = make("div", box), m = () => M[n];
  go = curves(host, alt, { x: range(0, 11, 1), first: 3, ticks: monthTicks, xlab: "month", ylab: "ppb for a Tg let out in January", y: [0, 3], rows: [0, 1, 2, 3].map((v) => [v, num(v, 0)]), lines: () => [{ y: m().near, colour: "f1", dots: true }, { y: m().mean, colour: "f4", dots: true }], keys: [["f1", "over its own region"], ["f4", "the mean of all boxes"]], tell: (i) => [`${MONTH[i]}: `, [ppb(m().near[i], 2)], ` over the region and ${ppb(m().mean[i], 2)} as a mean. The pattern stands out by ${ppb(m().apart[i], 2)}.`] });
  pick(tools, M.map((v) => (v.source[0] === "wetlands" ? "wetlands, " : "") + v.source[1]), 0, (k) => { n = k; if (go) go(); });
}

// conjugate gradients
function rounds(box, alt) {
  const V = maps(D.path), N = O.all.data.length - 1, bar = make("div", box, "tools"), r = slider(bar, "round", 0, N, 1, N, (k) => String(k)); player(bar, r, N + 1, () => go(), 500); let hit = null;
  const map = world(box, alt, (i) => V.at(+r.value)[i] / 1.0, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "more than the maps, full colour at 1 Tg a year in a box", "dot"], ["f4", "less", "dot"]]); const out = quiet(box), cost = (k) => O.all.data[k] + O.all.prior[k];
  const go = () => { map(); const k = +r.value; say(out, `After ${k} round${k === 1 ? "" : "s"} the cost is `, [count(cost(k))], `, and all sources add up to ${count(O.all.whole[k])} Tg.`, ...(hit == null ? [] : [` ${spot(hit)}: ${more(V.at(k)[hit], 2)} Tg.`])); }; moved([r], go);
}

// the answer, box by box
function change(box, alt) {
  const V = maps(X.maps), U = maps(X.usual).at(0), words = ["2019", "satellite only", "known world: answer", "known world: truth"]; let n = 0, hit = null, go; const tools = make("div", box, "tools"), map = world(box, alt, (i) => V.at(n)[i], { point: (i) => { hit = i; go(); } }); key(box, [["f1", "more than the maps, full colour at 1 Tg a year in a box", "dot"], ["f4", "less", "dot"]]); const out = quiet(box);
  go = () => { map(); say(out, ...(hit == null ? ["Point at a box."] : [`${spot(hit)}: the maps say ${num(U[hit], 2)} Tg, and here it's `, [`${more(V.at(n)[hit], 2)} Tg`], "."])); }; pick(tools, words, 0, (k) => { n = k; if (go) go(); }); go();
}

// boxes against regions
function against(box, alt) {
  let w = "all", kind = 0, go; const tools = make("div", box, "tools"), more2 = make("div", box, "tools"), host = make("div", box), rows = () => SOURCES.map((s, k) => [s, k]).filter(([s]) => s[0] === kind).map(([s, k]) => { const c = Y[w], [lo, hi] = range90(c.regions[k], c.sd[k]); return { words: s[1], k, value: c.regions[k], lo, hi, pale: range90(D.prior[k], c.prior_sd[k]), truth: w === "known" ? D.truth[k] : null, other: c.boxes[k], colour: "f4" }; });
  go = ranged(host, alt, rows, { x: [-20, 130], ticks: [0, 50, 100].map((v) => [v, String(v)]), xlab: "Tg in 2019", first: 11, tell: (r) => [`${r.words}: box by box `, [`${num(r.other, 0)} Tg`], `, by region ${num(r.value, 0)} (${num(r.lo, 0)} to ${num(r.hi, 0)}). The maps say ${num(D.prior[r.k], 0)}`, ...(r.truth == null ? [] : [`, the truth is ${num(r.truth, 0)}`]), "."] });
  key(box, [["muted", "the maps", "dot"], ["f4", "by region (33.1), 90 % range", "dot"], ["f1", "box by box", "dot"], ["ink", "the truth, in the known world"]]); pick(tools, ["2019", "a known world"], 0, (k) => { w = ["all", "known"][k]; if (go) go(); }); pick(more2, ["all but wetlands", "wetlands"], 0, (k) => { kind = k; if (go) go(); });
}

const FIGURES = { feet, twice, memory, rounds, change, against };
