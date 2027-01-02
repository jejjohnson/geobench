// ---- tutorial 32.4: what the ground lets out, source by source
const N = D.names, COLOUR = { wetlands: "f4", cattle: "f1", waste: "f2", oil_gas: "ink", rice: "f3", fires: "f1" }, IN = D.words, V = maps(D.maps), total = (n) => D.totals[n];

// a map for each source
function sources(box, alt) {
  let k = 0, hit = null, go; const map = world(box, alt, (i) => steep(V.at(k)[i], 0.05, 20), { point: (i) => { hit = i; go(); } }); key(box, [["f1", "grams of methane from each m² in a year: 0.05 (pale) to 20 (full), on a log scale", "dot"]]); const out = quiet(box);
  go = () => { map(); say(out, `${IN[N[k]]}: `, [tg(total(N[k]))], ` a year. Half of it comes from ${D.near[N[k]]} boxes of ${count(BOXES)}.`, ...(hit == null ? [] : [` At ${spot(hit)}: ${num(V.at(k)[hit], 2)} g.`])); }; pick(make("div", box, "tools"), N.map((n) => IN[n]), 0, (n) => { k = n; if (go) go(); }); go();
}

// the sources that have a season
function year(box, alt) {
  const few = ["wetlands", "rice", "fires", "waste"], c = { wetlands: "f4", rice: "f3", fires: "f1", waste: "muted" }; curves(box, alt, { x: range(0, 11, 1), first: 7, ticks: monthTicks, xlab: "month", ylab: "Tg of methane, as if it went on for a year", y: [0, 215], rows: every(0, 200, 50), lines: () => few.map((n) => ({ y: D.months[n], colour: c[n], dash: n === "waste" })), keys: few.map((n) => [c[n], IN[n] + (n === "waste" ? ", no season on the map" : "")]), tell: (i) => [`${MONTH[i]}: wetlands `, [tg(D.months.wetlands[i])], `, rice ${tg(D.months.rice[i])}, fires ${tg(D.months.fires[i])}.`] });
}

// two maps of one source
function rivals(box, alt) {
  const R = Object.keys(D.rivals), G = maps(D.rival_maps); let k = 0, hit = null, go; const map = world(box, alt, (i) => { const v = G.at(k)[i]; return Math.sign(v) * steep(Math.abs(v), 0.05, 20); }, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "the second map has more, 20 g from each m² at full colour (log scale)", "dot"], ["f4", "the second map has less", "dot"]]); const out = quiet(box);
  go = () => { map(); const r = D.rivals[R[k]], [a, b] = D.pair[R[k]]; say(out, `${a}: `, [tg(r.totals[0])], `. ${b}: `, [tg(r.totals[1])], ". Give both the same total, and you'd still have to carry ", [pc(r.move, 0)], " of it to other boxes.", ...(hit == null ? [] : [` At ${spot(hit)}: ${more(G.at(k)[hit], 2)} g.`])); };
  pick(make("div", box, "tools"), R.map((n) => IN[n]), 0, (n) => { k = n; if (go) go(); }); go();
}

// ten models of the wetlands
function swamps(box, alt) {
  const Q = D.swamps, x = range(0, 11, 1), lpj = Q.months.length - 1; curves(box, alt, { x, first: 7, ticks: monthTicks, xlab: "month", ylab: "Tg of methane, as if it went on for a year", y: [0, 325], rows: every(0, 300, 50), lines: () => [...Q.months.slice(0, lpj).map((y) => ({ y, colour: "f4", width: 1.3 })), { y: Q.months[lpj], colour: "f1" }], keys: [["f4", "nine models of WetCHARTs"], ["f1", "LPJ-EOSIM"]], tell: (i) => { const v = Q.months.slice(0, lpj).map((m) => m[i]); return [`${MONTH[i]}: the nine say `, [`${num(Math.min(...v), 0)} to ${tg(Math.max(...v))}`], `, LPJ says ${tg(Q.months[lpj][i])}.`]; } });
}

// what each source adds at a station
function adds(box, alt) {
  const P = Object.keys(D.parts), few = D.sites.map((s, k) => [s, k]).filter(([s]) => D.place[s.site]).sort((a, b) => b[0].lat - a[0].lat), base = few.find(([s]) => s.site === "spo")[1]; let k = 0, go; const tools = make("div", box, "tools"), mean = (v) => v.reduce((t, a) => t + a, 0) / 12;
  const draw = bars(box, alt, () => P.map((n) => ({ words: IN[n], value: mean(D.parts[n][few[k][1]]), pale: mean(D.parts[n][base]), colour: n === "soils" ? "f4" : "f1" })), { x: [-30, 125], left: 128, show: (r) => num(r.value, 0) }); key(box, [["f1", "ppb at this station", "dot"], ["muted", "at the South Pole", "dot"]]); const out = quiet(box);
  go = () => { draw(); const s = few[k][0], top = P.map((n) => [n, mean(D.parts[n][few[k][1]]) - mean(D.parts[n][base])]).sort((a, b) => b[1] - a[1]); say(out, `${D.place[s.site]}, ${side(s.lat, "S", "N")}. More than at the South Pole, above all from `, [`${IN[top[0][0]].toLowerCase()} (${more(top[0][1])} ppb)`], ` and `, [`${IN[top[1][0]].toLowerCase()} (${more(top[1][1])})`], "."); };
  pick(tools, few.map(([s]) => D.place[s.site]), 0, (n) => { k = n; if (go) go(); }); go();
}

// turn the sources up and down
function mixer(box, alt) {
  const tools = make("div", box, "tools"), names = ["wetlands", "cattle", "waste", "oil_gas", "coal", "rice"], s = names.map((n) => slider(tools, IN[n], 0.5, 1.5, 0.05, 1, (v) => `× ${num(v, 2)}`)), lat = D.sites.map((q) => q.lat), order = [...lat.keys()].sort((a, b) => lat[a] - lat[b]), mean = (v) => { const g = v.filter((a) => a != null); return g.reduce((t, a) => t + a, 0) / g.length; };
  const seen = D.shape.seen, part = names.map((n) => { const m = D.parts[n].map((v) => mean(v)); return m; }), says = () => { const v = D.shape.model.map((b, k) => b + names.reduce((t, _, j) => t + (s[j].value - 1) * part[j][k], 0)), m = mean(v); return v.map((a) => a - m); }; let now = says(), f;
  const q = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [-95, 90], [-110, 130], { yticks: [], left: 44, xticks: latTicks, x: "latitude of the station", y: "ppb from the mean of all stations, 2019" }); return [H, f.s + rules(f, W, [-100, -50, 0, 50, 100].map((v) => [v, more(v)])) + order.map((k) => `<line x1="${f.X(lat[k])}" x2="${f.X(lat[k])}" y1="${f.Y(seen[k])}" y2="${f.Y(now[k])}" stroke="var(--muted)" stroke-width="1"/>` + dot(f.X(lat[k]), f.Y(seen[k]), "ink", 3.4) + dot(f.X(lat[k]), f.Y(clamp(now[k], -110, 130)), "f1", 3.4)).join("")]; });
  key(box, [["ink", "flasks", "dot"], ["f1", "model", "dot"]]); const out = quiet(box), miss = () => Math.sqrt(mean(seen.map((v, k) => (v - now[k]) ** 2))), first = miss();
  const go = () => { now = says(); q.redraw(); const t = names.reduce((a, n, j) => a + (s[j].value - 1) * total(n), 0); say(out, "The stations are missed by ", [ppb(miss(), 1)], ` (root mean square; ${num(first, 1)} at the start). You let out `, [`${num(Math.abs(t), 0)} Tg`], ` a year ${t < 0 ? "less" : "more"} than the maps.`); }; moved(s, go);
}

const FIGURES = { sources, year, rivals, swamps, adds, mixer };
