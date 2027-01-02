// ---- tutorial 32.2: how gas climbs, crosses and grows old
const K = D.climb, T = D.towers, H = D.heavy, A = D.ages, high = K.bands.findIndex((b) => b === 6), ways = [["all", "f1", "winds, storms and mixing"], ["no_storms", "f4", "without storms"], ["no_stirring", "f2", "without mixing near the ground"], ["winds_only", "muted", "winds only"]];
const above = (bands) => bands.slice(high).reduce((t, v) => t + v, 0);

// how much of the gas is above six kilometres
function climb(box, alt) {
  const x = range(1, K.days, 1), cases = [["texas", "january", "Texas, January"], ["texas", "july", "Texas, July"], ["congo", "january", "Congo, January"], ["congo", "july", "Congo, July"]], names = Object.keys(K.places);
  views(box, cases.map((c) => c[2]), 1, cases.map(([p, m, w]) => (h) => { const of = Object.fromEntries(ways.map(([n]) => [n, K.climb[m][n][names.indexOf(p)].map(above)])); curves(h, m === "july" && p === "texas" ? alt : `The same for a puff in ${w}`, { x, first: 9, ticks: [1, 10, 20, 30].map((v) => [v, String(v)]), xlab: "days after the puff", ylab: "share of the gas above 6 km", y: [0, 0.82], rows: [0, 0.25, 0.5, 0.75].map((v) => [v, pc(v, 0)]), lines: () => [...ways].reverse().map(([n, c]) => ({ y: of[n], colour: c, dash: n === "winds_only" })), keys: ways.map(([, c, t]) => [c, t]), tell: (i) => [`${w}, day ${x[i]}: `, [pc(of.all[i], 0)], ` of the gas is above 6 km, ${pc(of.no_storms[i], 0)} without storms, and ${pc(of.winds_only[i], 0)} with the winds only.`] }); }));
}

// where in the column the gas is
function column(box, alt) {
  const tools = make("div", box, "tools"), names = Object.keys(K.places), B = K.bands, walls = [...B.slice(0, -1), 21]; let w = 0, p = 0, go; const day = slider(tools, "day", 1, K.days, 1, 3, (v) => String(v)); player(tools, day, K.days + 1, () => go(), 250);
  const at = () => K.climb.july[ways[w][0]][p][day.value - 1], dense = (v) => v.map((s, k) => s / (walls[k + 1] - walls[k]));
  const q = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, 1], [0, 21], { yticks: [], xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), x: "share of the gas in each kilometre of height", y: "height, km" }); return [H, f.s + rules(f, W, every(0, 20, 5)) + dense(at()).map((v, k) => `<rect x="${f.X(0)}" y="${f.Y(walls[k + 1]) + 0.5}" width="${Math.max(f.X(Math.min(v, 1)) - f.X(0), 0)}" height="${f.Y(walls[k]) - f.Y(walls[k + 1]) - 1}" fill="var(--${ways[w][1]})" opacity="0.8"/>`).join("")]; });
  const out = quiet(box); go = () => { q.redraw(); const v = at(); say(out, `Day ${day.value}: `, [pc(v.slice(0, B.indexOf(2)).reduce((t, a) => t + a, 0), 0)], " of the gas is below 2 km and ", [pc(v.slice(B.indexOf(10)).reduce((t, a) => t + a, 0), 0)], " is above 10."); };
  pick(make("div", box, "tools"), ["Texas, July", "Congo, July"], p, (k) => { p = k; if (go) go(); }); pick(make("div", box, "tools"), ["all of it", "without storms", "without mixing", "winds only"], w, (k) => { w = k; if (go) go(); }); moved([day], go);
}

// what storms lift
function towers(box, alt) {
  const V = maps(T.maps), names = ["January", "July", "the whole year"]; let k = 1, hit = null, go; const map = world(box, alt, (i) => V.at(k)[i] / 800, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "air lifted through 5 km, full colour at 800 kg a day for each square metre", "dot"]]); const out = quiet(box);
  go = () => { map(); say(out, `${names[k][0].toUpperCase() + names[k].slice(1)}: on average storms lift `, [`${num(T.mean[k], 0)} kg a day`], ` through each square metre at 5 km. The whole column weighs ${count(T.column)} kg.`, ...(hit == null ? [] : [` At ${spot(hit)}: ${count(V.at(k)[hit])} kg.`])); };
  pick(make("div", box, "tools"), names, k, (n) => { k = n; if (go) go(); }); go();
}

// a gas of the north, by latitude
function crossing(box, alt) {
  const W3 = [["heavy", "f1", "winds, storms and mixing"], ["heavy_no_storms", "f4", "without storms"]], mean = (v) => v.reduce((t, a) => t + a, 0) / v.length, seen = mean(H.seen.value), line3 = Object.fromEntries(W3.map(([n]) => [n, H.ways[n].zonal.map((v) => v - mean(H.ways[n].stations))]));
  curves(box, alt, { x: D.lat, first: 32, ticks: latTicks, xlab: "latitude", ylab: "SF₆ near the ground, ppt from the mean of the stations", y: [-0.4, 0.88], rows: [-0.4, 0, 0.4, 0.8].map((v) => [v, more(v, 1)]), lines: () => [...W3].reverse().map(([n, c]) => ({ y: line3[n], colour: c })), more: (f) => H.seen.value.map((v, k) => dot(f.X(H.seen.lat[k]), f.Y(v - seen), "ink", 4)).join(""), keys: [["ink", "five stations, 2019", "dot"], ...W3.map(([, c, w]) => [c, w])], tell: (i) => [`At ${side(D.lat[i], "S", "N")} the full model has `, [`${more(line3.heavy[i], 2)} ppt`], `, and ${more(line3.heavy_no_storms[i], 2)} without storms.`] });
}

// the age of the air
function ages(box, alt) {
  let out; section(box, alt, { x: WALL, y: [...A.high.map((h) => h - 0.5), A.high.at(-1) + 0.5], xticks: latTicks, yticks: every(0, 40, 10), xlab: "latitude", ylab: "height, km", shade: (r, c) => A.age[r][c] / 6, point: (r, c) => say(out, `At ${side(rowAt(c), "S", "N")} and ${A.high[r]} km the air is `, [`${num(A.age[r][c], 1)} years`], " old.") });
  key(box, [["f1", "years since the air left the ground, full colour at 6", "dot"]]); out = quiet(box); say(out, "Point at a place to read its age.");
}

// against balloons and planes
function balloons(box, alt) {
  const S = A.seen, at = (h) => S.years.map((_, k) => k).filter((k) => Math.abs(S.high[k] - h) < 0.6), lev = [16, 20, 25];
  views(box, lev.map((h) => `${h} km`), 1, lev.map((h) => (host) => { const list = at(h), y = A.age[A.high.indexOf(h)]; curves(host, h === 20 ? alt : `The same at ${h} km`, { x: D.lat, first: 34, ticks: latTicks, xlab: "latitude", ylab: "age of the air, years", y: [0, 7], rows: every(0, 6, 2), lines: () => [{ y, colour: "f1" }], more: (f) => list.map((k) => dot(f.X(S.lat[k]), f.Y(S.years[k]), S.kind[k] === "balloon" ? "f4" : "ink", 3.4)).join(""), keys: [["f1", "our model"], ["f4", "balloons", "dot"], ["ink", "planes", "dot"]], tell: (i) => [`At ${side(D.lat[i], "S", "N")} and ${h} km the model's air is `, [`${num(y[i], 1)} years`], " old."] }); }));
}

const FIGURES = { climb, column, towers, crossing, ages, balloons };
