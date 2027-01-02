// ---- tutorial 32.1: a gas on a sphere
const part = (v) => pc(v, v > 0.995 && v < 0.9995 ? 1 : 0);
const B = D.thin, E = D.even, P = D.push, H = D.ball, F = D.puffs, Q = D.parts;

// the boxes get thin towards the poles, and so do the steps
function boxes(box, alt) {
  const at = B.lat.map((_, k) => k).slice(1, -1), q = (v) => at.map((k) => v[k]), x = q(B.lat), tell = (i) => [`At ${side(x[i], "S", "N")} a box is `, [`${num(q(B.wide)[i], 0)} km`], ` wide. The strongest wind of the year crosses it in `, [`${num(q(B.longest)[i], 0)} minutes`], `; our step is ${B.step}.`];
  views(box, ["how wide", "how long a step"], 0, [(h) => curves(h, alt, { x, first: 41, ticks: latTicks, xlab: "latitude", ylab: "width of a box, km", y: [0, 600], rows: every(0, 600, 200), lines: () => [{ y: q(B.wide), colour: "f4" }], tell }),
    (h) => curves(h, "The time in which the strongest wind of 2019 crosses a box: two hours near the equator and minutes next to the poles, where it is below the step of 30 minutes", { x, first: 41, ticks: latTicks, xlab: "latitude", ylab: "minutes to cross a box", y: [0, 180], rows: every(0, 180, 30), lines: () => [{ y: x.map(() => B.step), colour: "f1", dash: true }, { y: q(B.longest), colour: "f4" }], keys: [["f4", "the strongest wind crosses a box"], ["f1", "our step"]], tell })]);
}

// an evenly mixed gas on winds that don't add up
function even(box, alt) {
  const V = maps(E.seen), tools = make("div", box, "tools"); let mended = false, hit = null, go;
  const day = slider(tools, "day", 1, V.count, 1, 1, (v) => String(v)); const map = world(box, alt, (i) => (mended ? 0 : V.at(day.value - 1)[i] / 200), { point: (i) => { hit = i; go(); } });
  key(box, [["f1", "too much, full colour at 200 ppb", "dot"], ["f4", "too little", "dot"]]); const out = quiet(box);
  go = () => { map(); const d = day.value; say(out, ...(mended ? [`After ${d} ${d > 1 ? "days" : "day"} every box still holds ${count(E.level)} ppb. The largest error anywhere is `, [`${E.good[d].toExponential(0).replace("e-", " × 10^−")} ppb`], "."] : [`After ${d} ${d > 1 ? "days" : "day"} the columns are off by `, [`${num(E.bad[d], 0)} ppb`], ` on average (root mean square). They should all hold ${count(E.level)}.`, ...(hit == null ? [] : [` At ${spot(hit)}: ${more(V.at(d - 1)[hit])} ppb.`])])); };
  pick(make("div", box, "tools"), ["the winds as they are", "the mended winds"], 0, (k) => { mended = !!k; if (go) go(); }); moved([day], go);
}

// how hard the wind is pushed
function push(box, alt) {
  const x = P.lat; curves(box, alt, { x, first: 32, ticks: latTicks, xlab: "latitude", ylab: "north-south wind, m/s", y: [0, 13], rows: every(0, 12, 3), lines: () => [{ y: P.wind_by_row, colour: "f4" }, { y: P.nudge_by_row, colour: "f1" }], keys: [["f4", "the wind itself"], ["f1", "the push that mends it"]], tell: (i) => [`At ${side(x[i], "S", "N")} the wind is `, [`${num(P.wind_by_row[i], 1)} m/s`], ` and the push `, [`${num(P.nudge_by_row[i], 2)} m/s`], "."] });
}

// a round hill, once around the world
function ball(box, alt) {
  const angles = ["0", "45", "90"], ways = ["start", "first", "limited"]; let a = 1, w = 0, go; const V = Object.fromEntries(angles.map((n) => [n, Object.fromEntries(ways.map((k) => [k, maps(H[n][k])]))]));
  const first = make("div", box, "tools"), second = make("div", box, "tools"), map = world(box, alt, (i) => V[angles[a]][ways[w]].at(0)[i]); key(box, [["f1", "full colour at 1, the top of the hill at the start", "dot"]]); const out = quiet(box);
  go = () => { map(); const r = H[angles[a]]; say(out, ...(w ? ["After one trip the top of the hill is at ", [pc(r.numbers[ways[w]].top, 0)], ` of its height, and the error is ${pc(r.numbers[ways[w]].off, 0)} of the hill. Nothing is lost: the total is the same to 15 digits.`] : ["The hill at the start, and where it must come back to after twelve days."])); };
  pick(first, ["round the equator", "aslant", "over the poles"], a, (k) => { a = k; if (go) go(); }); pick(second, ["at the start", "flat boxes", "tilted boxes"], w, (k) => { w = k; if (go) go(); }); go();
}

// one Tg of methane from Texas or from the Congo
function puff(box, alt) {
  const names = Object.keys(F.places), V = maps(F.seen), n = F.days.length, tools = make("div", box, "tools"); let p = 0, hit = null, go;
  const day = slider(tools, "day", 0, n - 1, 1, 3, (k) => String(F.days[k])); player(tools, day, n, () => go()); const here = () => V.at(p * n + +day.value), map = world(box, alt, (i) => steep(here()[i], 0.03, 30), { marks: () => [{ lat: F.places[names[p]][0], lon: F.places[names[p]][1] }], point: (i) => { hit = i; go(); } });
  key(box, [["f1", "more methane in the column: from 0.03 ppb (pale) to 30 ppb (full), each step ten times more", "dot"]]); const out = quiet(box);
  go = () => { map(); const d = F.days[day.value]; say(out, `Day ${d}: `, [part(F.north[p][d - 1])], ` of the gas is north of the equator. Spread evenly over the globe it would be ${num(F.even, 2)} ppb.`, ...(hit == null ? [] : [` At ${spot(hit)}: ${num(here()[hit], 2)} ppb.`])); };
  pick(make("div", box, "tools"), ["let out in Texas", "let out in the Congo"], 0, (k) => { p = k; if (go) go(); }); moved([day], go);
}

// who gets across the equator
function across(box, alt) {
  const x = F.north[0].map((_, k) => k + 1); curves(box, alt, { x, first: 29, ticks: every(0, 90, 30), xlab: "days after the puff", ylab: "share north of the equator", y: [0, 1.03], rows: shareRows, lines: () => [{ y: x.map(() => 0.5), colour: "muted", dash: true }, { y: F.north[0], colour: "f1" }, { y: F.north[1], colour: "f4" }], keys: [["f1", "let out in Texas"], ["f4", "let out in the Congo, at 1° S"], ["muted", "spread evenly"]], tell: (i) => [`Day ${x[i]}: `, [part(F.north[0][i])], ` of the Texan puff and `, [pc(F.north[1][i], 0)], " of the Congolese one are in the north."] });
}

// winds of three hours against their mean over a day
function daily(box, alt) {
  const V = maps(Q.maps), top = Q.top; let w = 0, go; const tools = make("div", box, "tools"), map = world(box, alt, (i) => (w < 2 ? V.at(w)[i] / top : (V.at(1)[i] - V.at(0)[i]) / top), { marks: () => [{ lat: Q.place[0], lon: Q.place[1] }] }); key(box, [["f1", "gas, full colour at the largest column", "dot"], ["f4", "too little", "dot"]]); const out = quiet(box);
  go = () => { map(); say(out, ...[[`A puff after ${Q.days} days on winds that change every three hours.`], [`The same on one mean wind a day. The two maps have a correlation of `, [num(Q.alike, 2)], "."], ["The second map minus the first. The error is ", [pc(Q.off, 0)], " of the puff."]][w]); };
  pick(tools, ["eight winds a day", "one wind a day", "the difference"], 0, (k) => { w = k; if (go) go(); }); go();
}

const FIGURES = { boxes, even, push, ball, puff, across, daily };
