// ---- tutorial 21.3: the fires ink, the land f4, the field f2, a map of the same fires f1
const FIRES = places(DATA.fires), layer = (k) => Array.from(unpack(DATA[k], Int16Array), (v) => v / 1000), MEAN = layer("mean"), SD = layer("sd"), FIELD = layer("field"), GROUND = layer("ground");
const RATE0 = DATA.n / DATA.area, overlay = (g) => specks(FIRES.map((p) => [g.X(p[0]), g.Y(p[1])]), "ink", 1.7, 0.55), per100 = (v) => 100 * Math.exp(v);
// the chance that a normal number is above z
const above = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), q = 0.3989422804 * Math.exp((-z * z) / 2) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? q : 1 - q; };

// ---- fields drawn from the prior
function surprise(box, alt) {
  const tools = make("div", box, "tools"), reach = slider(tools, "Range", 10, 300, 5, 80, (v) => `${v} km`), size = slider(tools, "Size", 0.1, 2.5, 0.05, 1.2, (v) => num(v, 2)), M = 220; let seed, v; button(tools, "Another surprise", () => { roll(); go(); });
  const z = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()), roll = () => { seed = Array.from({ length: M }, () => { const w = Math.sqrt(1 / (z() ** 2 + z() ** 2)); return [z() * w, z() * w, 2 * Math.PI * Math.random()]; }); };   // waves with the spectrum of a Matérn-1 field
  const map = country(box, alt, () => [{ title: "times as many fires", ends: ["1/20", "× 20"], tint: twoSides, shade: (c) => (v[c] / Math.log(20) + 1) / 2 }], 400);
  const out = quiet(box), go = () => { reach.put(); size.put(); const l = reach.value / Math.sqrt(8), a = size.value * Math.sqrt(2 / M); v = COUNTRY.x.map((x, c) => { let s = 0; for (const [p, q, h] of seed) s += Math.cos((p * x + q * COUNTRY.y[c]) / l + h); return a * s; }); map.redraw(); const f = Math.exp(DATA.z90 * size.value); say(out, `At nine places in ten the surprise is between a factor `, [`1/${num(f, 1)} and ${num(f, 1)}`], `. Two places ${reach.value} km apart hardly know each other (correlation 0.14).`); }; reach.input.oninput = size.input.oninput = go; roll(); go();
}

// ---- the mesh
function mesh(box, alt) {
  const V = places(DATA.corners), E = unpack(DATA.edges, Uint16Array), xs = V.map((q) => q[0]), ys = V.map((q) => q[1]), a = Math.min(...xs), b = Math.max(...xs), c = Math.min(...ys), d = Math.max(...ys);
  plot(box, alt, (W) => { const H = 440, k = Math.min((W - 8) / (b - a), (H - 8) / (d - c)), L = (W - k * (b - a)) / 2, X = (x) => L + (x - a) * k, Y = (y) => 4 + (d - y) * k; let s = ""; for (let i = 0; i < E.length; i += 2) s += `M${X(xs[E[i]]).toFixed(1)} ${Y(ys[E[i]]).toFixed(1)}L${X(xs[E[i + 1]]).toFixed(1)} ${Y(ys[E[i + 1]]).toFixed(1)}`; return [H, COUNTRY.rim.map((r) => `<path d="${path(r.map((q) => X(q[0])), r.map((q) => Y(q[1])))}Z" fill="var(--panel)" stroke="var(--ink)" stroke-width="1.3"/>`).join("") + line(s, "f2", 0.8, 'opacity="0.75"') + specks(FIRES.map((p) => [X(p[0]), Y(p[1])]), "ink", 1.7, 0.7)]; });
  say(quiet(box), [`${count(V.length)} corners`], `. The field has one number at each, and is a flat plate on each triangle between them.`);
}

// ---- the parts of the map
function field(box, alt) {
  let c = cellAt(159.9, 464.6), seen = true; const t = make("div", box, "group"), b = button(t, "Hide the fires", () => { seen = !seen; b.textContent = seen ? "Hide the fires" : "Show the fires"; go(); }), rate = (v) => (Math.log(per100(v)) - Math.log(0.1)) / Math.log(400);
  const over = (g) => (seen ? overlay(g) : "") + ringAt(g, COUNTRY.x[c], COUNTRY.y[c], 5), map = country(box, alt, () => [{ title: "the land", ends: ["0.1", "40"], shade: (i) => rate(GROUND[i]), over }, { title: "× the surprise", ends: ["1/20", "20"], tint: twoSides, shade: (i) => (FIELD[i] / Math.log(20) + 1) / 2, over }, { title: "= the rate", ends: ["0.1", "40"], shade: (i) => rate(MEAN[i]), over }], 330);
  const out = quiet(box), go = () => { map.redraw(); say(out, `At the ring (${townOf(COUNTRY.x[c], COUNTRY.y[c])}): the land says ${num(per100(GROUND[c]), 1)} fires in 100 km², the surprise is a factor ${num(Math.exp(FIELD[c]), 2)}, together `, [num(per100(MEAN[c]), 1)], ` (${num(per100(MEAN[c] - DATA.z90 * SD[c]), 1)} to ${num(per100(MEAN[c] + DATA.z90 * SD[c]), 1)}).`); }; map.onPlace((x, y) => { c = cellAt(x, y); go(); }); go();
}

// ---- where the rate is above a level
function chance(box, alt) {
  const tools = make("div", box, "tools"), level = slider(tools, "Above", 0.5, 10, 0.5, 2, (v) => `${num(v, 1)} times the mean`), P = () => { const l = Math.log(level.value * RATE0); return MEAN.map((m, i) => above((l - m) / SD[i])); }; let p;
  const map = country(box, alt, () => [{ title: "chance that the rate is higher", ends: ["0", "1"], tint: hot, shade: (c) => p[c] }], 430), out = quiet(box), go = () => { level.put(); p = P(); map.redraw(); const n = p.length, s = p.filter((v) => v > DATA.sure).length / n, o = p.filter((v) => v < 1 - DATA.sure).length / n; say(out, `More than ${num(level.value * RATE0 * 100, 1)} fires in 100 km²: `, [`${pct(s)} of the land for sure`], `, ${pct(o)} for sure not, and ${pct(1 - s - o)} undecided (sure means ${pct(DATA.sure)}).`); }; level.input.oninput = go; go();
}

// ---- the slopes, with and without the field
function slopes(box, alt) {
  const N = DATA.names, WAYS = [["the land alone", "f1", 9, (k, i) => [DATA.alone.slopes[i], DATA.z95 * DATA.alone.sd[i]]], ["with the field, INLA", "f4", 2, (k) => [DATA.slopes[k][0], DATA.z95 * DATA.slopes[k][1]]], ["with the field, NUTS", "ink", -4, (k) => [DATA.chain[k][0], DATA.z95 * DATA.chain[k][1]]]];
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [-0.35, 1.35], [N.length - 0.4, -0.6], { yticks: [], left: 88, xticks: [0, 0.5, 1].map((v) => [v, v]), x: "slope, for one step of the feature's spread", y: " " }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)" stroke-width="1.5"/>`; N.forEach((k, i) => { s += text(82, f.Y(i) + 4, SAY[k], "end", "ink"); WAYS.forEach(([, c, up, of]) => { const y = f.Y(i) - up + 3, [m, d] = of(k, i); s += line(`M${f.X(m - d).toFixed(1)} ${y}H${f.X(m + d).toFixed(1)}`, c, 3) + dot(f.X(m), y, c, 3.4); }); }); return [H, s]; }); p.redraw();
  key(box, WAYS.map(([w, c]) => [c, w])); say(quiet(box), "95 % ranges. The slope for people goes from ", [`${num(DATA.alone.slopes[N.indexOf("people")], 2)} to ${num(DATA.slopes.people[0], 2)}`], " once the field is there, and its range gets longer. INLA and the chain agree.");
}

// ---- hidden fires, hidden squares
function scores(box, alt) {
  let which = "half", show = false; const pick = choose(box, [["half", "Half of the fires hidden"], ["squares", "Squares of 50 km hidden"]], which, (k) => { which = k; if (show) go(); }), top = (kind, all, w) => all.reduce((a, v) => (DATA.scores[`${kind} ${v}`][w][0] > DATA.scores[`${kind} ${a}`][w][0] ? v : a)), best = (w) => top("map", DATA.widths, w);
  const p = plot(box, alt, (W) => { const ROWS = [["features", "the land", "f1"], ["field", "the field", "f2"], ["both", "land and field", "f4"], [`map ${best(which)}`, `smoothed, ${best(which)} km`, "muted"], ...(which === "half" ? [[`past ${top("past", DATA.past, which)}`, "14 other summers", "ink"]] : [])], H = 64 + ROWS.length * 34, f = frame(W, H, [0, 1.6], [ROWS.length - 0.4, -0.6], { yticks: [], left: 120, xticks: [0, 0.5, 1, 1.5].map((v) => [v, num(v, 1)]), x: "gain over an even map, nats a fire", y: " " }); let s = f.s; ROWS.forEach(([k, w, c], i) => { const [m, a, b] = DATA.scores[k][which]; s += text(114, f.Y(i) + 4, w, "end", "ink") + line(`M${f.X(Math.max(0, a)).toFixed(1)} ${f.Y(i)}H${f.X(b).toFixed(1)}`, c, 3, 'opacity="0.5"') + dot(f.X(m), f.Y(i), c, 5) + text(f.X(m), f.Y(i) - 9, num(m, 2)); }); return [H, s]; });
  const out = quiet(box), go = () => { p.redraw(); const g = (k) => DATA.scores[k][which][0]; say(out, "Land and field together: ", [`${num(g("both"), 2)} nats a fire`], `. The land alone has ${num(g("features"), 2)}, the field alone ${num(g("field"), 2)}, and a smoothed map of the same fires ${num(g(`map ${best(which)}`), 2)}.`); }; show = true; pick();
}

// ---- the range of the field against the width of the mesh
function reach(box, alt) {
  const SETS = { fires: [["every fire", "f2", DATA.reach.fires], ["each place once", "f4", DATA.reach.places], ["a number for each square", "ink", DATA.reach.own]], made: [["smooth field only", "f2", DATA.reach.made], ["with crowded squares", "f1", DATA.reach.crowded], ["crowded, and a number for each square", "ink", DATA.reach.crowded_own]], half: [["fitted to half of the fires, with its gain on the other half", "f2", DATA.reach.half]] };
  let which = "fires", ready = false; const EDGES = DATA.reach.fires.map((r) => r[0]), FINEST = Math.min(...EDGES), X = (e) => Math.log(Math.max(...EDGES) / e);
  const pick = choose(box, [["fires", "The fires of 2015"], ["made", "Made summers, true range " + DATA.reach.truth + " km"], ["half", "Half of the fires hidden"]], which, (k) => { which = k; if (ready) go(); });
  const legend = make("div", box), p = plot(box, alt, (W) => { const H = 320, f = frame(W, H, [-0.08, X(FINEST) + 0.08], [0, 135], { yticks: [0, 25, 50, 75, 100, 125], left: 42, xticks: EDGES.map((e) => [X(e), e]), x: "km between the corners of the mesh, finer to the right", y: "range of the field, km" }); let s = f.s; if (which === "made") s += line(`M${f.L} ${f.Y(DATA.reach.truth)}H${W - f.R}`, "muted", 1.5, 'stroke-dasharray="5 4"');
    SETS[which].forEach(([, c, rows], j) => { const runs = [...new Set(rows.map((r) => r[1]))]; runs.forEach((one) => { const own = rows.filter((r) => r[1] === one), x = (r) => f.X(X(r[0])) + (j - 1) * 5; s += line(path(own.map(x), own.map((r) => f.Y(r[2]))), c, 1.6, 'opacity="0.7"'); own.forEach((r) => { if (runs.length === 1) s += line(`M${x(r).toFixed(1)} ${f.Y(Math.min(134, r[4])).toFixed(1)}V${f.Y(r[3]).toFixed(1)}`, c, 2.5, 'opacity="0.45"'); s += dot(x(r), f.Y(r[2]), c, 3.8); if (which === "half") s += text(x(r) + 20, f.Y(r[2]) - 8, num(DATA.reach.gain[r[0]], 2)); }); }); }); return [H, s]; });
  const out = quiet(box), last = (rows) => rows[rows.length - 1], go = () => { legend.innerHTML = ""; key(legend, SETS[which].map(([w, c]) => [c, w])); p.redraw(); if (which === "fires") { const [a, b] = [DATA.reach.fires[0], last(DATA.reach.fires)], q = last(DATA.reach.places); say(out, "With every fire: ", [`${num(a[2], 0)} km on the coarse mesh, ${num(b[2], 0)} km on the finest`], `. With each place counted once: ${num(DATA.reach.places[0][2], 0)} and ${num(q[2], 0)} km. With a number for each square: ${num(DATA.reach.own[0][2], 0)} and ${num(last(DATA.reach.own)[2], 0)} km. The bars are 95 % ranges.`); } else if (which === "half") { const h = DATA.reach.half, e = last(h)[0]; say(out, "The labels are gains on the hidden fires, in nats a fire over an even map: ", [`${num(DATA.reach.gain[h[0][0]], 2)} on the coarse mesh, ${num(DATA.reach.gain[e], 2)} with corners ${e} km apart`], `. There the field reaches ${num(last(h)[2], 0)} km.`); } else { const fine = (rows) => rows.filter((r) => r[0] === Math.min(...rows.map((v) => v[0]))).map((r) => num(r[2], 0)).join(", "); say(out, "On the finest mesh, a smooth field alone gives back ", [`${fine(DATA.reach.made)} km`], ` in the made summers. With crowded squares the same fit says ${fine(DATA.reach.crowded)} km. The dashed line is the truth.`); } }; ready = true; pick();
}

const FIGURES = { surprise, mesh, field, chance, slopes, reach, scores };
