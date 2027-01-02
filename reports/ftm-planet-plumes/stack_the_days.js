// ---- tutorial 34.3: many days over one place
const D = DATA, C = D.cell;

// ---- the average of all days, turned with the wind or not
function turning(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), names = Object.keys(D.maps); let who = names[0], way = "turned", go, hit = null;
  const words = (n) => (n === "ours" ? `our own ${num(D.shown, 0)} t/h` : n.replace(" landfills", "").replace(" landfill", "").replace(" mine", "").replace(" County", "")), ready = {};
  const V = () => (ready[who + way] ??= opened(D.maps[who][way]));
  const first = D.maps.ours.turned, { rows, columns } = first, out = quiet(make("div", box));
  const tell = () => { const v = V(); let most = 0; v.forEach((a) => (most = Math.max(most, a))); say(out, `${who === "ours" ? "A quiet place with a leak of ours" : who}, ${D.days[who]} days, `, [way === "turned" ? "every day turned so that the wind blows to the right" : "north on top, no day turned"], `. The brightest spot has ${num(most, 1)} ppb.`); if (hit != null) out.append(` Under the pointer: ${num(v[hit], 1)} ppb.`); };
  go = scene(host, alt, rows, columns, (i) => V()[i], () => 12, () => [{ row: rows - 1 - D.source[1], column: D.source[0], size: 0.7 }], (r, c) => { hit = r * columns + c; tell(); });
  key(host, [["f1", "more methane, full colour at 12 ppb", "dot"], ["f4", "less", "dot"]]);
  pick(tools, ["turned", "not turned"], 0, (k) => { way = k ? "north" : "turned"; go(); tell(); });
  pick(tools, names.map(words), 0, (k) => { who = names[k]; go(); tell(); });
}

// ---- how the noise falls at places without a leak
function noise(box, alt) {
  const N = D.noise, x = N.days, ideal = x.map((n) => N.net[0] * Math.sqrt(x[0] / n));
  curves(box, alt, { x, log: true, first: 3, ticks: x.map((v) => [v, String(v)]), xlab: "days in the average", ylab: "false leak at a quiet place, t/h", y: [0, 2], rows: [1, 2, 5, 10, 20, 50, 100].map((v) => [lg(v), short(v)]), lines: () => [{ y: ideal.map(lg), colour: "ink", dash: true, width: 1.5 }, { y: N.raw.map(lg), colour: "f4", dots: true }, { y: N.net.map(lg), colour: "f1", dots: true }], keys: [["f1", "without the ground's own pattern"], ["f4", "as it is"], ["ink", "one over the root of the days"]], tell: (i) => [`${x[i]} days: a place without a leak typically shows `, [`${num(N.net[i], 1)} t/h`], `, and ${num(N.raw[i], 1)} if the ground's pattern stays in.`] });
}

// ---- the sites
function sites(box, alt) {
  const rows = D.sites.map((s) => ({ ...s, colour: s.likely[0] > 0 ? "f1" : "f4" }));
  const top = Math.max(...rows.map((r) => r.likely[1])), step = top > 60 ? 20 : 10;
  rowsOf(box, alt, rows, { first: 0, x: [Math.min(-5, ...rows.map((r) => r.likely[0])), top * 1.03], ticks: range(0, Math.floor(top / step) * step, step).map((v) => [v, num(v, 0)]), xlab: "leak from the average of 2021, t/h", tell: (r) => [r.words + ": ", [`${num(r.half, 1)} t/h`], `. Nine times in ten between ${num(r.likely[0], 0)} and ${num(r.likely[1], 0)}.`] });
}

const FIGURES = { turning, noise, sites };
