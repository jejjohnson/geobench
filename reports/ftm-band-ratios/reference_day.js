// ---- tutorial 11.2: the day to compare with
const middle = (v) => { const s = Float64Array.from(v).sort(); return s[s.length >> 1]; }, scatter = (v) => { const s = Float64Array.from(v).sort(), q = (p) => s[Math.round(p * (s.length - 1))]; return (q(0.84) - q(0.16)) / 2; };
const apart = (a, b) => Math.round(Math.abs(new Date(`${a.slice(0, 4)}-${a.slice(4, 6)}-${a.slice(6)}`) - new Date(`${b.slice(0, 4)}-${b.slice(4, 6)}-${b.slice(6)}`)) / 864e5);

// ---- the fields
function fields(box, alt) {
  const n = D.size, m = n * n, A = unpack(D.ratios, Uint8Array), G = unpack(D.greens, Int8Array), L = D.days.length, tools = make("div", box, "tools"), index = (d) => D.days.findIndex((e) => e.day.endsWith(d)), name = (v) => dayOf(D.days[v].day); let show = 0, at = -1, gas = [], green = [];
  const a = slider(tools, "The day", 0, L - 1, 1, index(D.first[1]), name), b = slider(tools, "compared with", 0, L - 1, 1, index(D.first[0]), name);
  const inverse = (s, craft) => Math.sign(s) * between([0, ...D.curves[craft]], [0, ...D.axis], Math.abs(s));
  const work = () => { const i = a.value, r = b.value, s = Float32Array.from({ length: m }, (_, k) => (A[i * m + k] - A[r * m + k]) * D.step), c = middle(s); gas = s.map((v) => inverse(v - c, D.days[i].craft)); const g = Float32Array.from({ length: m }, (_, k) => (G[i * m + k] - G[r * m + k]) * D.green_step), h = middle(g); green = g.map((v) => v - h); };
  const paint = pixelMap(box, alt, n, n, (k) => (show ? [green[k] > 0 ? "f3" : "f2", Math.abs(green[k]) / 1.2] : gasShade(gas[k], D.full)), (k) => { at = k; tell(); }), hint = quiet(box), out = quiet(box);
  const tell = () => (at < 0 ? (a.value === b.value ? say(out, "A day against itself. Pick two.") : say(out, [`${apart(D.days[a.value].day, D.days[b.value].day)} days`], " apart. The pixels scatter by ", [ppmm(scatter(gas))], ". There is no leak here.")) : say(out, "This pixel reads ", [ppmm(gas[at])], ", and it got ", [Math.abs(green[at]) < 0.1 ? "neither greener nor browner" : green[at] > 0 ? "greener" : "browner"], " than the usual pixel."));
  const go = () => { a.put(); b.put(); work(); paint(); say(hint, show ? "Green: greener than on the other day. Purple: browner." : `Orange: looks like gas, up to ${count(D.full)} ppm·m. Blue: less than none.`); tell(); };
  pick(tools, ["the gas that isn't there", "what happened to the plants"], 0, (k) => { show = k; go(); }); a.input.oninput = b.input.oninput = () => { at = -1; go(); };
}

// ---- days apart
function lag(box, alt) {
  const tools = make("div", box, "tools"), inks = { fields: "f3", desert: "f1" }, ticks = [1000, 10000, 100000, 1000000]; let fake = 0, i = 0, f;
  const mid = (g) => Math.max(1, (g.days[0] + g.days[1]) / 2), near = () => D.groups.fields.filter((g) => !fake || g.fake);
  const p = plot(box, alt, (W) => { const H = 310, y = (v) => f.Y(lg(v)); f = frame(W, H, [lg(2), lg(330)], fake ? [2.7, 5.4] : [3, 6.3], { yticks: [], left: 58, xticks: [2, 5, 10, 30, 100, 300].map((v) => [lg(v), num(v, 0)]), x: "days between the two pictures", y: fake ? "the largest leak that isn't there, t/h" : "scatter of a pixel, ppm·m" });
    const dots = fake ? "" : ["desert", "fields"].map((k) => D.points[k].map(([d, v]) => `<circle cx="${f.X(lg(d)).toFixed(1)}" cy="${y(v).toFixed(1)}" r="1.6" fill="var(--${inks[k]})" opacity="0.3"/>`).join("")).join("");
    const lines = ["desert", "fields"].map((k) => { const g = D.groups[k].filter((q) => !fake || q.fake); if (!g.length) return `<line x1="${f.L}" x2="${W - f.R}" y1="${y(D.desert_fake[2])}" y2="${y(D.desert_fake[2])}" stroke="var(--${inks[k]})" stroke-width="2.4"/>`; const q = g.map((r) => r[fake ? "fake" : "noise"]), x = g.map((r) => f.X(lg(mid(r)))); return fill(area(x, q.map((r) => y(r[0])), q.map((r) => y(r[2]))), inks[k]) + line(path(x, q.map((r) => y(r[1]))), inks[k], 2.6) + x.map((v, j) => dot(v, y(q[j][1]), inks[k], j === i ? 5.5 : 3.5)).join(""); }).join("");
    const none = fake ? "" : `<line x1="${f.L}" x2="${W - f.R}" y1="${y(D.alone.fields)}" y2="${y(D.alone.fields)}" stroke="var(--ink)" stroke-dasharray="4 3"/>`;
    return [H, f.s + rules(f, W, (fake ? [1000, 10000, 100000] : ticks).map((v) => [lg(v), fake ? count(v / 1000) : count(v)])) + boxed("lag", f, W, H, dots + lines + none)]; });
  const none = key(box, [["f3", "irrigated fields"], ["f1", "desert"], ["ink", "fields, two bands and no other day"]]).lastChild; const out = quiet(box);
  const go = () => { i = clamp(i, 0, near().length - 1); p.redraw(); const g = near()[i], d = D.groups.desert[i], when = `Pictures ${g.days[0] ? `${g.days[0] + 1} to ${g.days[1]}` : `up to ${g.days[1]}`} days apart: `; fake ? say(out, when, "the fields fake a leak of ", [tonnes(g.fake[1])], ". The desert fakes ", [tonnes(D.desert_fake[2])], ", but for one day with a flame.") : say(out, when, "a pixel of the fields scatters by ", [ppmm(g.noise[1])], ", one of the desert by ", [ppmm(d.noise[1])], "."); };
  pick(tools, ["the scatter of a pixel", "the largest leak that isn't there"], 0, (k) => { fake = k; none.style.display = k ? "none" : ""; go(); });
  hover(p.svg, (x) => { i = nearest(near().map((g) => lg(mid(g))), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i += d; go(); });
}

// ---- the frame
function frame_(box, alt) {
  const tools = make("div", box, "tools"), R = Object.keys(D.frames); let r = 0, i = 0, f;
  const p = plot(box, alt, (W) => { const H = 270, F = D.frames[R[r]], x = F.map((v) => v.side / 1000); f = frame(W, H, [0.5, 4.1], [0.65, 1.05], { yticks: [], left: 46, xticks: [1, 2, 3, 4].map((v) => [v, num(v, 0)]), x: "width of the picture, km", y: "mass of the leak that is read" }); return [H, f.s + rules(f, W, [0.7, 0.8, 0.9, 1].map((v) => [v, pc(v, 0)])) + ["empty", "every"].map((k, j) => line(path(x.map(f.X), F.map((v) => f.Y(v[k]))), ["f3", "f1"][j], 2.6) + F.map((v, q) => dot(f.X(x[q]), f.Y(v[k]), ["f3", "f1"][j], q === i ? 5.5 : 3.5)).join("")).join("")]; });
  key(box, [["f1", "scale factors from every pixel"], ["f3", "from the pixels that a first look finds empty"]]); const out = quiet(box);
  const go = () => { p.redraw(); const v = D.frames[R[r]][i]; say(out, `In a picture ${num(v.side / 1000)} km wide the leak covers `, [pc(v.covered, 0)], " of the pixels. Every pixel in the fit: ", [pc(v.every, 0)], " of the mass. Empty ones only: ", [pc(v.empty, 0)], "."); };
  pick(tools, R.map((v) => `a leak of ${num(v / 1000, 0)} t/h`), 0, (k) => { r = k; go(); });
  hover(p.svg, (x) => { i = nearest(D.frames[R[r]].map((v) => v.side / 1000), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, D.frames[R[r]].length - 1); go(); });
}

// ---- gas in the reference
function ghosts(box, alt) {
  const H = D.ghosts, tools = make("div", box, "tools"), names = Object.keys(H.maps), n = H.size, M = names.map((k) => unpack(H.maps[k], Int16Array)); let k = 0;
  const words = names.map((d) => (d === "many" ? `the middle of ${H.count} days` : dayOf(d) + (d === H.reference ? ", before the leak" : ""))), read = (d) => (d === "many" ? H.many : d === H.reference ? H.clean : H.each[d]);
  const paint = pixelMap(box, alt, n, n, (i) => gasShade(2 * M[k][i], 20000), () => {}); key(box, [["f1", "gas on 20 November", "dot"], ["f4", "gas on the other day", "dot"]]); const out = quiet(box);
  pick(tools, words, 0, (j) => { k = j; paint(); const d = names[k]; say(out, "20 November against ", words[k], ": the plume holds ", [`${count(Number(read(d).toPrecision(3)))} kg`], d === H.reference ? "." : `, against ${count(Number(H.clean.toPrecision(3)))} kg with a clean day.`); });
}

const FIGURES = { fields, lag, frame: frame_, ghosts };
