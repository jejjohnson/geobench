// ---- tutorial 32.5: the model as a satellite, a station and a plane see it
const K = D.kernel, C = D.cost, L = D.looks, A = D.against, S = D.stations, P = D.planes;
const levels = range(0, 11, 1).map((k) => 1000 * (k + 0.5) / 12);

// the weight that a satellite gives each height
function kernel(box, alt) {
  const names = [["north", "40 to 80° N"], ["middle", "20° S to 20° N"], ["south", "60 to 30° S"]]; let n = 1, w = 0, go; const tools = make("div", box, "tools"), more2 = make("div", box, "tools"), b = () => K[names[n][0]];
  const q = plot(box, alt, (W) => { const H = 300, x = w ? [1100, 2000] : [0, 1.4], f = frame(W, H, x, [1000, 0], { yticks: [], xticks: w ? [1200, 1400, 1600, 1800, 2000].map((v) => [v, count(v)]) : [0, 0.5, 1].map((v) => [v, num(v, 1)]), left: 44, x: w ? "methane, ppb" : "averaging kernel: 1 is a fair share", y: "pressure, hPa" }), curve = (v, c, d = "") => line(path(v.map(f.X), levels.map(f.Y)), c, 2.3, d); return [H, f.s + rules(f, W, [0, 250, 500, 750, 1000].map((v) => [v, String(v)])) + (w ? curve(b().guess, "f4", 'stroke-dasharray="5 4"') + curve(b().model, "f1") : `<line x1="${f.X(1)}" x2="${f.X(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--muted)" stroke-dasharray="4 4"/>` + curve(b().kernel, "f1"))]; });
  const legend = make("div", box), out = quiet(box); go = () => { q.redraw(); legend.replaceChildren(); key(legend, w ? [["f1", "our model"], ["f4", "what the satellite assumed"]] : [["f1", "the averaging kernel"], ["muted", "a fair share"]]); const v = b(); say(out, ...(w ? [`The whole column of the model is `, [ppb(v.plain)], `. Seen through the kernel it's `, [ppb(v.smooth)], "."] : [`In the lowest layer the kernel is `, [num(v.kernel.at(-1), 2)], `, in the top one `, [num(v.kernel[0], 2)], "."])); };
  pick(tools, names.map((v) => v[1]), n, (k) => { n = k; if (go) go(); }); pick(more2, ["the kernel", "the gas"], w, (k) => { w = k; if (go) go(); }); go();
}

// what it costs to leave the kernel out
function cost(box, alt) {
  let out; section(box, alt, { x: range(0, 12, 1), y: WALL, xticks: MONTH.map((m, k) => [k + 0.5, m[0]]), yticks: latTicks, left: 50, xlab: "month", ylab: "latitude", shade: (r, c) => (C.table[c][r] == null ? null : C.table[c][r] / 20), point: (r, c) => say(out, `${MONTH[c]}, ${side(rowAt(r), "S", "N")}: `, ...(C.table[c][r] == null ? ["the satellite saw nothing."] : [[`${more(C.table[c][r], 1)} ppb`], " if you leave the kernel out."])) });
  key(box, [["f1", "the plain column is higher, full colour at 20 ppb", "dot"], ["f4", "the plain column is lower", "dot"]]); out = quiet(box); say(out, "Point at a month and a latitude.");
}

// where and when the satellite looks
function looks(box, alt) {
  const V = maps(L.maps), tools = make("div", box, "tools"); let hit = null, go; const month = slider(tools, "month", 0, 11, 1, 0, (k) => MONTH[k]); player(tools, month, 12, () => go(), 600); const map = world(box, alt, (i) => V.at(month.value)[i] / 31, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "days with a look, full colour for every day of the month", "dot"]]); const out = quiet(box);
  go = () => { map(); const k = +month.value; say(out, `${MONTH[k]}: `, [pc(L.seen[k], 0)], " of the globe is seen at least once.", ...(hit == null ? [] : [` ${spot(hit)}: ${num(V.at(k)[hit], 0)} days.`])); }; moved([month], go);
}

// the year's mean, by satellite and by model
function against(box, alt) {
  const V = maps(A.maps), mid = A.middle; let k = 0, hit = null, go; const there = (i) => V.at(0)[i] !== 0, map = world(box, alt, (i) => (!there(i) ? 0 : k < 2 ? V.at(k)[i] / 50 : (V.at(0)[i] - V.at(1)[i]) / 30), { point: (i) => { hit = i; go(); } }), legend = make("div", box), out = quiet(box);
  go = () => { map(); legend.replaceChildren(); key(legend, k < 2 ? [["f1", `more than ${count(mid)} ppb, full colour at 50 more`, "dot"], ["f4", "less", "dot"]] : [["f1", "the satellite has more, full colour at 30 ppb", "dot"], ["f4", "the model has more", "dot"]]); say(out, ...[["What the satellite says, as the mean of all its looks in 2019."], ["The model at the same places and days, through the same kernel."], ["Satellite minus model."]][k], ...(hit == null ? [] : !there(hit) ? [` ${spot(hit)}: never seen.`] : [` ${spot(hit)}: satellite `, [ppb(V.at(0)[hit] + mid)], `, model ${ppb(V.at(1)[hit] + mid)}.`])); };
  pick(make("div", box, "tools"), ["the satellite", "the model", "the difference"], 0, (n) => { k = n; if (go) go(); }); go();
}

// stations, on the right floor or on the ground
function stations(box, alt) {
  const order = [...S.keys()].sort((a, b) => S[a].lat - S[b].lat), lat = order.map((k) => S[k].lat), q = (n) => order.map((k) => S[k][n]); let w = 0;
  views(box, ["at their height", "all on the ground"], 0, ["right", "floor"].map((n) => (h) => curves(h, n === "right" ? alt : "The same with every station in the lowest layer: the mountain stations are too high", { x: lat, first: lat.length - 8, ticks: latTicks, xlab: "latitude of the station", ylab: "ppb from the mean of all stations, 2019", y: [-120, 150], rows: [-100, -50, 0, 50, 100].map((v) => [v, more(v)]), lines: () => [], more: (f) => lat.map((v, k) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${f.Y(q("seen")[k])}" y2="${f.Y(clamp(q(n)[k], -120, 150))}" stroke="var(--muted)"/>`).join("") + dotsOf(f, lat, q("seen"), "ink", 3.4) + lat.map((v, k) => dot(f.X(v), f.Y(clamp(q(n)[k], -120, 150)), q("layer")[k] > 0 ? "f4" : "f1", 3.4)).join(""), keys: [["ink", "flasks", "dot"], ["f1", "model, station near the ground", "dot"], ["f4", "model, station on a mountain", "dot"]], tell: (i) => { const s = S[order[i]]; return [`${s.site.toUpperCase()}, ${side(s.lat, "S", "N")}, ${count(s.high)} m up: flasks `, [`${more(s.seen)} ppb`], `, model ${more(s[n])}.`]; } })));
}

// a plane from pole to pole
function planes(box, alt) {
  const R = P.rungs; views(box, ["the plane", "the model", "the difference"], 0, [(r, c) => P.seen[c][r], (r, c) => P.says[c][r], (r, c) => P.seen[c][r] - P.says[c][r]].map((of, n) => (h) => { let out; section(h, n ? `The same, ${n > 1 ? "plane minus model" : "by the model"}` : alt, { x: P.belts, y: R, xticks: latTicks, yticks: R.slice(0, -1).filter((v) => v % 2 === 0).map((v) => [v, String(v)]), xlab: "latitude", ylab: "height, km", shade: (r, c) => (P.count[c][r] ? of(r, c) / (n > 1 ? 30 : 70) : null), point: (r, c) => say(out, `${side(P.belts[c], "S", "N")} to ${side(P.belts[c + 1], "S", "N")}, ${R[r]} to ${R[r + 1]} km, ${P.count[c][r]} flasks: `, [`${more(of(r, c))} ppb`], n > 1 ? " more by plane." : " from the mean of the flight.") }); key(h, [["f1", n > 1 ? "the plane has more, full colour at 30 ppb" : "more than the mean of the flight, full colour at 70 ppb", "dot"], ["f4", "less", "dot"]]); out = quiet(h); say(out, "Point at a box."); }));
}

const FIGURES = { kernel, cost, looks, against, stations, planes };
