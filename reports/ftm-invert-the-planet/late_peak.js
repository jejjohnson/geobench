// ---- tutorial 33.6: when do the wetlands breathe out?
const G = D.groups, Q = D.parts, Z = D.delay, H = D.warm;
const AREA3 = [["north", "the north"], ["rest", "the rest"], ["world", "all"]], total = (v) => v.reduce((a, b) => a + b, 0), level = (v, like) => v.map((x) => (x / total(v)) * total(like)), when = (m) => { const k = ((m % 12) + 12) % 12, day = Math.round((k - Math.floor(k)) * 30); return day < 1 ? `mid-${MONTH[Math.floor(k)]}` : `${day} days after mid-${MONTH[Math.floor(k) % 12]}`; };
const peak = (v) => { let a = 0, b = 0; v.forEach((x, m) => { a += x * Math.cos((2 * Math.PI * m) / 12); b += x * Math.sin((2 * Math.PI * m) / 12); }); return ((Math.atan2(b, a) * 12) / (2 * Math.PI) + 12) % 12; };
const simple = (group, late, q10) => H[group][late].map((row) => row.reduce((a, w, k) => a + w * q10 ** ((H.first + k + 0.5 - 10) / 10), 0));
const ticksOf = (top) => { const step = [0.5, 1, 2, 5, 10].find((s) => top / s <= 5); return range(0, Math.floor(top / step + 1e-9), 1).map((k) => [k * step, num(k * step, step < 1 ? 1 : 0)]); };

// area times warmth, with three knobs
function recipe(box, alt) {
  let g = 0, go; const tools = make("div", box, "tools"), a = slider(make("div", box, "tools"), "ten degrees more multiply the gas by", 1, 5, 0.1, 2, (v) => num(v, 1)), b = slider(make("div", box, "tools"), "the soil is behind the air by", 0, H.north.length - 1, 1, 0, (v) => `${num(v / 2, 1)} months`), host = make("div", box), name = () => AREA3[g][0], now = () => level(simple(name(), +b.value, +a.value), G[name()].wetcharts), top = () => 5 * Math.ceil(Math.max(...G[name()].lpj, ...now(), ...G[name()].wetcharts) / 5);
  const p = plot(host, alt, (W) => { const H2 = 270, f = frame(W, H2, [-0.2, 11.2], [0, top()], { yticks: [], left: 44, xticks: monthTicks, x: "month of 2019", y: "Tg a month" }), xs = range(0, 11, 1).map(f.X); return [H2, f.s + rules(f, W, ticksOf(top())) + [[G[name()].wetcharts, "muted", 1], [G[name()].lpj, "f4", 1], [now(), "f1", 0]].map(([v, c, d]) => line(path(xs, v.map(f.Y)), c, 2.3, d ? 'stroke-dasharray="5 4"' : "")).join("")]; });
  key(host, [["f1", "water times warmth"], ["muted", "WetCHARTs"], ["f4", "LPJ"]]); const out = quiet(host); go = () => { p.redraw(); say(out, "The season is centred ", [when(peak(now()))], `. In WetCHARTs ${when(peak(G[name()].wetcharts))}, in LPJ ${when(peak(G[name()].lpj))}.`); }; pick(tools, AREA3.map((v) => v[1]), 0, (k) => { g = k; if (go) go(); }); moved([a, b], go);
}

// what drives it
function season(box, alt) {
  let g = 0, go; const tools = make("div", box, "tools"), host = make("div", box), v = () => G[AREA3[g][0]], rel = (x) => x.map((y) => y / Math.max(...x)); go = curves(host, alt, { x: range(0, 11, 1), first: 7, ticks: monthTicks, xlab: "month of 2019", ylab: "share of the largest month", y: [-0.05, 1.05], rows: shareRows, lines: () => [{ y: rel(v().water), colour: "f4", dots: true }, { y: v().warm.map((t) => clamp(t / Math.max(...v().warm), 0, 1)), colour: "f1", dots: true }, { y: rel(v().wetcharts), colour: "muted", dash: true }], keys: [["f4", "ground under water"], ["f1", "warmth above 0 °C"], ["muted", "WetCHARTs"]], tell: (i) => [`${MONTH[i]}: `, [`${num(v().water[i], 2)} million km²`], ` under water, ${num(v().warm[i], 0)} °C, and ${num(v().wetcharts[i], 1)} Tg in WetCHARTs.`] }); pick(tools, AREA3.map((x) => x[1]), 0, (k) => { g = k; if (go) go(); });
}

// the season from the air
function north(box, alt) {
  let g = 0, w = 0, go; const tools = make("div", box, "tools"), two = make("div", box, "tools"), host = make("div", box), v = () => G[AREA3[g][0]], k2 = () => D.known[AREA3[g][0]], tops = [12, 15, 25], show = stage(host);
  const p = () => show(`${g} ${w}`, (here) => { const t = tops[g]; curves(here, alt, { x: range(0, 11, 1), first: 8, ticks: monthTicks, xlab: "month", ylab: "Tg a month", y: [-t * 0.1, t], rows: ticksOf(t), lines: () => (w ? [{ y: v().wetcharts, colour: "muted", dash: true }, { y: k2().true, colour: "ink", dash: true }, { y: k2().found, colour: "f1", dots: true, lo: k2().found.map((x, i) => range90(x, v().sd[i])[0]), hi: k2().found.map((x, i) => range90(x, v().sd[i])[1]) }] : [{ y: v().wetcharts, colour: "muted", dash: true, lo: v().wetcharts.map((x, i) => range90(x, v().prior_sd[i])[0]), hi: v().wetcharts.map((x, i) => range90(x, v().prior_sd[i])[1]) }, { y: v().lpj, colour: "f4", dash: true }, { y: v().found, colour: "f1", dots: true, lo: v().found.map((x, i) => range90(x, v().sd[i])[0]), hi: v().found.map((x, i) => range90(x, v().sd[i])[1]) }]), keys: w ? [["f1", "the answer"], ["ink", "the truth"], ["muted", "our map"]] : [["f1", "the answer, 90 % range"], ["muted", "WetCHARTs, our map"], ["f4", "LPJ"]], tell: (i) => (w ? [`${MONTH[i]}: `, [`${num(k2().found[i], 1)} Tg`], `, the truth is ${num(k2().true[i], 1)}.`] : [`${MONTH[i]}: `, [`${num(v().found[i], 1)} Tg`], ` (${num(range90(v().found[i], v().sd[i])[0], 1)} to ${num(range90(v().found[i], v().sd[i])[1], 1)}), WetCHARTs ${num(v().wetcharts[i], 1)}, LPJ ${num(v().lpj[i], 1)}.`]) }); });
  go = p; pick(tools, AREA3.map((x) => x[1]), 0, (k) => { g = k; if (go && host) p(); }); pick(two, ["2019", "a known world"], 0, (k) => { w = k; p(); });
}

// the time of the peak
function peaks(box, alt) {
  const rows = () => AREA3.filter(([k]) => k !== "rest").flatMap(([k, w]) => { const q = G[k].peak, c = (v) => ((v - 1 + 12) % 12) + 1; return [{ words: w, k, value: c(q.found), lo: c(q.range[0]), hi: c(q.range[0]) + (q.range[2] - q.range[0]), pale: [c(q.prior_range[0]), c(q.prior_range[0]) + (q.prior_range[2] - q.prior_range[0])], truth: c(q.wetcharts), other: c(q.lpj) }]; });
  ranged(box, alt, () => rows().map((r) => ({ ...r, colour: "f4" })), { high: 44, left: 76, x: [2.5, 9.5], ticks: range(3, 9, 1).map((m) => [m, MONTH[m].slice(0, 3)]), xlab: "centre of the season (ticks: the middle of a month)", first: 0, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: the season is centred `, [when(r.value)], `. WetCHARTs: ${when(r.truth)}. LPJ: ${when(r.other)}.`] }); key(box, [["muted", "what we believed before", "dot"], ["f4", "the answer, 90 % range", "dot"], ["ink", "WetCHARTs (the tick)"], ["f1", "LPJ", "dot"]]);
}

// a month late
function delay(box, alt) {
  const V = maps(Z.maps), bar = make("div", box, "tools"), month = slider(bar, "month", 0, 11, 1, 6, (k) => MONTH[k]); player(bar, month, 12, () => go(), 600); let hit = null; const map = world(box, alt, (i) => V.at(+month.value)[i] / 8, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "more than before, full colour at 8 ppb", "dot"], ["f4", "less", "dot"]]); const out = quiet(box), go = () => { map(); const k = +month.value, v = V.at(k); let big = 0; for (let i = 0; i < BOXES; i++) if (Math.abs(v[i]) > Math.abs(big)) big = v[i]; say(out, `${MONTH[k]}: at most `, [`${more(big, 1)} ppb`], " in a column.", ...(hit == null ? [] : [` ${spot(hit)}: ${more(v[hit], 1)}.`])); }; moved([month], go);
}

// region by region
function parts(box, alt) {
  let n = 0; const host = make("div", box), bar = make("div", box, "tools"), show = stage(host), draw = () => show(String(n), (here) => { const q = Q[n], t = 2 * Math.ceil(Math.max(...q.found.map((x, i) => x + 1.645 * q.sd[i]), ...q.wetcharts, ...q.lpj) / 2); const name = D.names[n]; curves(here, alt, { x: range(0, 11, 1), first: 7, ticks: monthTicks, xlab: "month", ylab: "Tg a month", y: [-t * 0.15, t], rows: ticksOf(t), lines: () => [{ y: q.wetcharts, colour: "muted", dash: true }, { y: q.lpj, colour: "f4", dash: true }, { y: q.found, colour: "f1", dots: true, lo: q.found.map((x, i) => range90(x, q.sd[i])[0]), hi: q.found.map((x, i) => range90(x, q.sd[i])[1]) }], keys: [["f1", "the answer, 90 % range"], ["muted", "WetCHARTs"], ["f4", "LPJ"]], tell: (i) => [`${name}, ${MONTH[i]}: `, [`${num(q.found[i], 1)} Tg`], `, WetCHARTs ${num(q.wetcharts[i], 1)}, LPJ ${num(q.lpj[i], 1)}. Under water: ${num(q.water[i], 2)} million km² at ${num(q.warm[i], 0)} °C.`] }); }); const s = slider(bar, "region", 0, Q.length - 1, 1, 0, (k) => D.names[k]); moved([s], () => { n = +s.value; draw(); });
}

const FIGURES = { recipe, season, north, peaks, delay, parts };
