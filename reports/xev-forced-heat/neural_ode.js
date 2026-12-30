// ---- tutorial 11.1: the slope of the location is what a small network says, for the hottest day of the year in the cell of Madrid
const SPAN = range(FIRST, UNTIL, 1), T100 = DATA.period, FITS = DATA.fits, clockOf = (t) => (t - (FIRST + LAST) / 2) / ((LAST - FIRST) / 2), STEP1 = 2 / (LAST - FIRST), stateOf = (v) => (v - DATA.level) / DATA.unit, heatOf = (z) => DATA.level + DATA.unit * z;
// a network is [into, lean, out, push, start]; its slope is that of the state over half of the record
const says = ([into, lean, out, push], z, u, kind = "both") => out.reduce((s, a, i) => s + a * Math.tanh(into[i][0] * (kind === "clock" ? 0 : z) + into[i][1] * (kind === "state" ? 0 : u) + lean[i]), push);
const follow = (net, z, from, to, kind) => { const out = [z]; for (let t = from; t < to; t++) { const u = clockOf(t), a = says(net, z, u, kind), b = says(net, z + STEP1 * a, u + STEP1, kind); z += (STEP1 * (a + b)) / 2; out.push(z); } return out.map(heatOf); };
const perDecade = (s) => (s * DATA.unit * 10 * STEP1);

function record(box, alt) {
  const rows = FITS.both.location; let year = LAST, p; const over = (f, W) => within(f, range(FIRST, LAST, 1).map((t) => t + 0.5), rows.slice(0, LAST - FIRST + 1), "f4", 0.3) + (p ? dot(...p.at(year), "f1", 6) : "");
  p = yearly(box, alt, unpack(DATA.highs, Int16Array), FIRST, LAST, { range: [-5, 45], yticks: [0, 10, 20, 30, 40], colour: () => "ink", over }); const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"], ["f4", "location from the neural ODE, and 90 %", "band"]]);
  const go = () => { p.mark(); const r = rows[year - FIRST]; say(out, `${dated(p.day(year))}: `, [degrees(p.top(year))], `. The location of that year is `, [degrees(r[0])], ` (${both(r)}).`); }, move = (y) => { year = clamp(y, FIRST, LAST); go(); };
  hover(p.svg, (x) => move(Math.floor(p.f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); go();
}

// ---- the slope at every place of the plane, and the curve that follows it
function field(box, alt) {
  let n = 0, year = FIRST, heat = 36.2, f; const tools = make("div", box, "tools"), g = make("div", tools, "group"); button(g, "Another network", () => { n = (n + 1) % DATA.nets.length; go(); }); button(g, "Its own start", () => { year = FIRST; heat = heatOf(DATA.nets[n][4]); go(); });
  const p = plot(box, alt, (W) => {
    const H = 330, net = DATA.nets[n], nx = W < 480 ? 13 : 20, ny = 11; f = frame(W, H, [FIRST - 1, LAST + 1], [33, 43], { yticks: [34, 36, 38, 40, 42], xticks: yearAxis(FIRST, LAST, W), x: "year", y: "location, °C" }); const kx = f.X(1) - f.X(0), ky = f.Y(0) - f.Y(1); let s = "";
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { const t = FIRST + ((i + 0.5) * (LAST - FIRST)) / nx, v = 33.4 + (j * 9.2) / (ny - 1), slope = perDecade(says(net, stateOf(v), clockOf(t))), dx = 10 * kx, dy = -slope * ky, r = 8.5 / Math.hypot(dx, dy), [x, y, a, b] = [f.X(t), f.Y(v), dx * r, dy * r], k = slope > 0 ? "f1" : "f4", o = (0.3 + 0.7 * Math.min(Math.abs(slope), 1)).toFixed(2); s += `<path d="M${(x - a).toFixed(1)} ${(y - b).toFixed(1)}L${(x + a).toFixed(1)} ${(y + b).toFixed(1)}m${(-0.45 * a + 0.3 * b).toFixed(1)} ${(-0.45 * b - 0.3 * a).toFixed(1)}L${(x + a).toFixed(1)} ${(y + b).toFixed(1)}l${(-0.45 * a - 0.3 * b).toFixed(1)} ${(-0.45 * b + 0.3 * a).toFixed(1)}" fill="none" stroke="var(--${k})" stroke-width="1.5" opacity="${o}"/>`; }
    const run = follow(net, stateOf(heat), year, LAST), xs = range(year, LAST, 1);
    return [H, f.s + inBox("fi", f, W, H, s + maxima(f) + line(path(xs.map(f.X), run.map(f.Y)), "ink", 2.8)) + dot(f.X(year), f.Y(heat), "f2", 6.5)];
  }); p.svg.style.cursor = "crosshair";
  const out = quiet(box); key(box, [["f1", "the network says: warmer"], ["f4", "colder"], ["f2", "your start", "dot"], ["ink", "the curve that follows the arrows"]]);
  const go = () => { p.redraw(); const net = DATA.nets[n], end = follow(net, stateOf(heat), year, LAST).at(-1), s = perDecade(says(net, stateOf(heat), clockOf(year))); say(out, `Network ${n + 1} of ${DATA.nets.length}. At ${degrees(heat)} in ${year} it says `, [`${signed(s, 2)} °C in ten years`], `. The curve ends at ${degrees(end)} in ${LAST}.`); };
  p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e); year = clamp(Math.round(f.back(x)), FIRST, LAST - 5); heat = clamp(f.up(y), 33.4, 42.6); go(); }); heat = heatOf(DATA.nets[0][4]); go();
}

// ---- curves from the prior, for three things that a network may look at
const LOOKS = [["both", "The location and the year"], ["clock", "Only the year"], ["state", "Only the location"]];
function kinds(box, alt) {
  let kind = "both", seed = 1; const show = choose(box, LOOKS, kind, (k) => { kind = k; go(); }), g = make("div", make("div", box, "tools"), "group"); button(g, "Draw others", () => { seed++; go(); }); let runs = [];
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [FIRST, LAST], [28, 47], { yticks: [30, 35, 40, 45], xticks: yearAxis(FIRST, LAST, W), x: "year", y: "location, °C" }), xs = range(FIRST, LAST, 1).map(f.X); return [H, f.s + inBox("ki", f, W, H, runs.map((r, i) => line(path(xs, r.map(f.Y)), ["f4", "f1", "f3", "f2"][i % 4], 2)).join(""))]; });
  const out = quiet(box);
  const go = () => { const z = normals(97 * seed), many = DATA.hidden; runs = range(1, 8, 1).map(() => { const net = [Array.from({ length: many }, () => [z(), z()]), Array.from({ length: many }, z), Array.from({ length: many }, () => (DATA.push * z()) / Math.sqrt(many)), DATA.push * z()]; return follow(net, (DATA.start / DATA.unit) * z(), FIRST, LAST, kind); }); p.redraw(); const turns = runs.filter((r) => { const d = r.slice(1).map((v, i) => v - r[i]); return Math.min(...d) < -1e-3 && Math.max(...d) > 1e-3; }).length; say(out, [`${turns} of 8`], turns === 1 ? " curves goes up and down." : " curves go up and down.", kind === "state" ? " A slope that only depends on the location can't turn round." : ""); }; show();
}

// ---- the same network without a prior, after more and more steps of training
function trained(box, alt) {
  const R = DATA.trained, B = DATA.believer; let who = "none", f; const show = choose(box, [["none", "No prior"], ["prior", "With the prior"]], who, (k) => { who = k; go(); }), n = slider(make("div", box, "tools"), "Trained for", 0, R.length - 1, 1, 3, (v) => `${count(R[v].steps)} steps`), xs = range(FIRST, LAST, 1);
  const p = plot(box, alt, (W) => {
    const H = 330; f = frame(W, H, [FIRST - 1, LAST + 1], [28, 47], { yticks: [30, 35, 40, 45], xticks: yearAxis(FIRST, LAST, W), x: "year", y: "hottest day of the year, °C" }); const px = xs.map(f.X), upto = xs.length;
    const run = who === "prior" ? within(f, xs, B.location.slice(0, upto), "f4") : R[n.value].location.map((r, i) => line(path(px, r.slice(0, upto).map(f.Y)), ["f4", "f1", "f3", "f2"][i], 2.2)).join("");
    return [H, beyond(f, W, H, DATA.split + 0.5, "hidden") + f.s + inBox("tr", f, W, H, run + maxima(f, DATA.split))];
  });
  const out = quiet(box), k1 = key(box, [["ink", "a year that the fit saw", "dot"], ["f2", "a year that it didn't", "dot"]]);
  const go = () => { n.put(); n.input.disabled = who === "prior"; p.redraw(); if (who === "prior") return say(out, "In 2025 the location is ", [degrees(B.location[LAST - FIRST][0])], ` (${both(B.location[LAST - FIRST])}). It never calls a later year impossible.`); const r = R[n.value], ends = r.location.map((v) => v[LAST - FIRST]), bad = r.later.filter((v) => v === null).length; say(out, `Four random starts. For ${LAST} they say `, [`${num(Math.min(...ends))} to ${num(Math.max(...ends))} °C`], `. ${bad ? `${bad} of 4 call a year impossible that then came.` : "None calls a later year impossible."}`); }; n.input.oninput = go; show();
}

// ---- the years after the record, with four priors on the curve
const WHO = [["both", "Neural ODE"], ["line", "Line"], ["smooth", "GP round a line"], ["still", "Stands still"]];
function future(box, alt) {
  let who = "both", year = UNTIL, f; const show = choose(box, WHO, who, (k) => { who = k; go(); });
  const p = plot(box, alt, (W) => { const H = 340; f = frame(W, H, [FIRST - 1, UNTIL + 1], [33, 51], { yticks: [34, 38, 42, 46, 50], xticks: yearAxis(FIRST, UNTIL, W), x: "year", y: "hottest day of the year, °C" }); return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("fu", f, W, H, within(f, SPAN, FITS[who].level, "f1", 0.2) + within(f, SPAN, FITS[who].location, "f4") + maxima(f) + line(`M${f.X(year)} ${f.T}V${H - f.B}`, "ink", 1.2))]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of a year", "dot"], ["f4", "location, and 90 %", "band"], ["f1", `${T100}-year level, and 90 %`, "band"]]);
  const go = () => { p.redraw(); const a = FITS[who].location[year - FIRST], b = FITS[who].level[year - FIRST]; say(out, `${year}: the location is `, [degrees(a[0])], ` (${both(a)}), and the ${T100}-year level `, [degrees(b[0])], ` (${both(b)}).`); }, move = (t) => { year = clamp(t, FIRST, UNTIL); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

const FIGURES = { record, field, kinds, trained, future };
