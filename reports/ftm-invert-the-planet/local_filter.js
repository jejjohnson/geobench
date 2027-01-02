// ---- tutorial 33.3: a crowd of worlds in place of a covariance
const S = D.sweep, E = D.exact, G = D.lag, N = D.runs;
const bell = (r) => (r < 1 ? 1 - (5 / 3) * r ** 2 + (5 / 8) * r ** 3 + r ** 4 / 2 - r ** 5 / 4 : r < 2 ? 4 - 5 * r + (5 / 3) * r ** 2 + (5 / 8) * r ** 3 - r ** 4 / 2 + r ** 5 / 12 - 2 / (3 * r) : 0);

// what a crowd believes about far places
function ties(box, alt) {
  const V = maps(D.ties.maps), far = maps(D.ties.far).at(0), names = D.ties.names; let n = 2, hit = null, go; const tools = make("div", box, "tools"), bar = make("div", box, "tools"), reach = slider(bar, "bell", 500, 6500, 500, 6500, (v) => (v > 6000 ? "none" : `${count(v)} km`));
  const value = (i) => V.at(n)[i] * (n && +reach.value <= 6000 ? bell(far[i] / +reach.value) : 1), map = world(box, alt, value, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "up together, full colour at 1", "dot"], ["f4", "one up, the other down", "dot"]]); const out = quiet(box);
  go = () => { map(); let off = 0, all = 0; for (let i = 0; i < BOXES; i++) { const w = SIZE[Math.floor(i / COLUMNS)]; off += w * (value(i) - V.at(0)[i]) ** 2; all += w; } say(out, ...(n ? ["Typical error of the ties: ", [num(Math.sqrt(off / all), 2)], "."] : ["The real ties, from the covariance itself."]), ...(hit == null ? [] : [` ${spot(hit)}: ${num(value(hit), 2)}, really ${num(V.at(0)[hit], 2)}.`])); };
  pick(tools, names.map((v) => (v === "exact" ? "exact" : `${v} worlds`)), n, (k) => { n = k; if (go) go(); }); moved([reach], go);
}

// size of the crowd and width of the bell
function sweep(box, alt) {
  const crowd = [...new Set(S.map((s) => s.members))], radii = [...new Set(S.map((s) => s.radius))], words = (r) => (r ? `${count(r)} km` : "no bell"); let n = 2; const at = (c, r) => S.find((s) => s.members === c && s.radius === r); const tools = make("div", box, "tools"), host = make("div", box); let go;
  go = curves(host, alt, { x: crowd, log: true, first: 2, ticks: crowd.map((c) => [c, String(c)]), xlab: "worlds in the crowd", ylab: "Tg a year, typical for a source", y: [0, D.sweepTop], rows: range(0, D.sweepTop, 2).map((v) => [v, String(v)]), lines: () => [{ y: crowd.map((c) => at(c, radii[n]).miss), colour: "f1", dots: true }, { y: crowd.map((c) => at(c, radii[n]).claim), colour: "f4", dots: true, dash: true }], more: (f, W) => [[E.miss, "", "f3"], [E.maps, "the maps' miss", "muted"]].map(([v, w, c]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--${c})" stroke-dasharray="2 3" stroke-width="1.5"/>` + (w ? text(W - f.R - 4, f.Y(v) - 4, w, "end") : "")).join(""), keys: [["f1", "how far the crowd is off"], ["f4", "how far it thinks it is off"], ["f3", "how far the closed answer is off"]], tell: (i) => { const s = at(crowd[i], radii[n]); return [`${crowd[i]} worlds, ${words(radii[n])}: off by `, [`${num(s.miss, 1)} Tg`], `, and it claims ${num(s.claim, 1)}.`]; } });
  pick(tools, radii.map(words), n, (k) => { n = k; if (go) go(); });
}

// how long to wait
function lag(box, alt) {
  const x = G.map((g) => g.lag);
  curves(box, alt, { x, first: 2, ticks: x.map((v) => [v, String(v)]), xlab: "months that we wait for more readings", ylab: "doubt that stays, share of the maps'", y: [0, 1], rows: shareRows, lines: () => [{ y: G.map((g) => g.kept), colour: "f1", dots: true }], tell: (i) => [x[i] ? `After ${x[i]} more month${x[i] > 1 ? "s" : ""}, ` : "With the readings of the same month only, ", [pc(G[i].kept, 0)], " of the doubt about a month's source is still there."] });
}

// the map of the crowd
function change(box, alt) {
  const V = maps(D.change), runs = Object.keys(N), words = { local: "32 worlds, bell", everywhere: "32 worlds, no bell", small: "12 worlds, bell" }; let n = 0, s = 0, hit = null, go; const one = make("div", box, "tools"), two = make("div", box, "tools"), at = () => V.at(s * runs.length + n), map = world(box, alt, (i) => at()[i], { point: (i) => { hit = i; go(); } }); key(box, [["f1", "more than the maps, full colour at 1 Tg a year in a box", "dot"], ["f4", "less", "dot"]]); const out = quiet(box);
  go = () => { map(); say(out, "All sources: ", [`${count(N[runs[n]][["real", "known"][s]].found.reduce((a, b) => a + b, 0))} Tg`], ".", ...(hit == null ? [] : [` ${spot(hit)}: ${more(at()[hit], 2)} Tg.`])); }; pick(one, runs.map((r) => words[r]), 0, (k) => { n = k; if (go) go(); }); pick(two, ["2019", "a known world"], 0, (k) => { s = k; if (go) go(); }); go();
}

// source by source
function against(box, alt) {
  let w = "real", kind = 0, go; const tools = make("div", box, "tools"), more2 = make("div", box, "tools"), host = make("div", box), T = () => D[w], rows = () => SOURCES.map((s, k) => [s, k]).filter(([s]) => s[0] === kind).map(([s, k]) => { const v = N.local[w].found[k], [lo, hi] = range90(v, N.local.sd[k]); return { words: s[1], k, value: v, lo, hi, pale: range90(T().prior[k], T().prior_sd[k]), truth: w === "known" ? T().truth[k] : null, other: T().found[k], colour: "f4" }; });
  go = ranged(host, alt, rows, { x: [-20, 130], ticks: [0, 50, 100].map((v) => [v, String(v)]), xlab: "Tg in 2019", first: 11, tell: (r) => [`${r.words}: the crowd says `, [`${num(r.value, 0)} Tg`], ` (${num(r.lo, 0)} to ${num(r.hi, 0)}), the closed answer ${num(r.other, 0)}, the maps ${num(T().prior[r.k], 0)}`, ...(r.truth == null ? [] : [`, the truth is ${num(r.truth, 0)}`]), "."] });
  key(box, [["muted", "the maps", "dot"], ["f4", "the crowd, 90 % range", "dot"], ["f1", "the closed answer", "dot"], ["ink", "the truth, in the known world"]]); pick(tools, ["2019", "a known world"], 0, (k) => { w = ["real", "known"][k]; if (go) go(); }); pick(more2, ["all but wetlands", "wetlands"], 0, (k) => { kind = k; if (go) go(); });
}

const FIGURES = { ties, sweep, lag, change, against };
