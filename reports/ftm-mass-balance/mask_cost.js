// ---- tutorial 19.1: what the mask costs
const D = DATA, R = D.gas.rows, C = D.gas.columns, GAS = opened(D.gas), READ = opened(D.reading), SOFT = opened(D.soft);

// ---- the pixels above a line that touch the surroundings of the leak
function masked(line, least = 5) {
  const up = Uint8Array.from(SOFT, (v) => v > line * D.softNoise), seen = new Uint8Array(R * C), out = new Uint8Array(R * C);
  for (let i = 0; i < R * C; i++) { if (!up[i] || seen[i]) continue; const group = [i]; seen[i] = 1; let near = false; for (let k = 0; k < group.length; k++) { const r = Math.floor(group[k] / C), c = group[k] % C; near ||= Math.abs(r - D.source[0]) <= 4 && Math.abs(c - D.source[1]) <= 4; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const q = (r + a) * C + c + b; if (r + a >= 0 && r + a < R && c + b >= 0 && c + b < C && up[q] && !seen[q]) { seen[q] = 1; group.push(q); } } } if (near && group.length >= least) for (const q of group) out[q] = 1; }
  return out;
}
const sum = (v, m) => { let s = 0; for (let i = 0; i < v.length; i++) if (!m || m[i]) s += v[i]; return s * D.kg; };
function mask(box, alt) {
  const tools = make("div", box, "tools"); let shown = READ, m;
  const go = sheet(box, alt, R, C, (i) => shown[i], 2500, () => outline(m, R, C) + leak(...D.source) + ruler(R)); key(box, [["f1", "gas, full colour at 2,500 ppm m", "dot"], ["ink", "the mask"]]);
  const s = slider(box, "line, in noises of the blurred map:", 0.5, 8, 0.25, 2, (v) => num(v, 2)), out = quiet(box), act = () => { s.put(); m = masked(s.value); go(); const n = m.reduce((a, b) => a + b, 0); say(out, `The mask has ${count(n)} pixels. It holds `, [`${kg(sum(READ, m))}`], `. Under it are ${kg(sum(GAS, m))} of true gas, of the ${kg(sum(GAS))} in this picture.`); };
  s.input.addEventListener("input", act); pick(tools, ["what the filter reads", "the true gas"], 0, (k) => { shown = k ? GAS : READ; act(); });
}

// ---- no mask, in growing circles
function circle(box, alt) {
  const c = D.circles, x = c.radius.map((v) => v / 1000), top = 700;
  curves(box, alt, { x, first: 10, ticks: [[1, "1"], [2, "2"], [3, "3"], [4, "4"]], xlab: "radius of the circle around the leak, km", ylab: "mass, kg", y: [-100, top], rows: [0, 200, 400, 600].map((v) => [v, count(v)]), lines: () => [{ y: c.true, colour: "ink", dash: true, lo: c.true.map((v, i) => v - c.off[i]), hi: c.true.map((v, i) => v + c.off[i]) }, { y: c.read, colour: "f1", dots: true }, { y: c.off, colour: "f4" }, { y: c.independent, colour: "f4", dash: true }], keys: [["ink", "true gas, and where the ground may move it"], ["f1", "sum of the map"], ["f4", "error from the ground; dashed: if no two pixels were alike"]], tell: (i) => [`Within ${num(x[i], 1)} km there are ${kg(c.true[i])} of gas and the map sums to `, [kg(c.read[i])], `. Clean ground alone is off by `, [kg(c.off[i])], ` there. If each pixel had an error of its own, it would be ${kg(c.independent[i])}.`] });
}

// ---- kept and added against the line
function line_(box, alt) {
  const W = [["blurred", "blurred, touching the leak"], ["touching", "touching, not blurred"], ["every", "every pixel above the line"]], tools = make("div", box, "tools"), more = make("div", box, "tools"), host = make("div", box); let r = 1, w = "blurred"; const of = () => D.recipes[w];
  const go = curves(host, alt, { x: D.lines, first: 8, ticks: range(0, 6, 1).map((v) => [v, String(v)]), xlab: "line, in noises", ylab: "share of the gas within 2.5 km", y: [0, 1.58], rows: [0, 0.5, 1, 1.5].map((v) => [v, pc(v, 0)]), lines: () => [{ y: of().both[r], colour: "ink", dash: true }, { y: of().kept[r], colour: "f1" }, { y: of().added[r], colour: "f4" }], keys: [["f1", "gas in the mask"], ["f4", "ground in the mask, read as gas"], ["ink", "both: what you'd report"]], tell: (i) => [`With a line at ${num(D.lines[i], 2)} noises the mask holds `, [pc(of().kept[r][i], 0)], " of the gas, and the ground adds ", [pc(of().added[r][i], 0)], `. Together ${pc(of().both[r][i], 0)}, give or take ${pc(of().spread[r][i], 0)} from plume to plume.`] });
  pick(tools, D.rates.map(kgh), 1, (k) => { r = k; go(); }); pick(more, W.map((v) => v[1]), 0, (k) => { w = W[k][0]; go(); });
}

// ---- kept against the size of the leak
function size(box, alt) {
  const s = D.sizes, one = (k) => s[k].map((v) => v[0]), kept = one("kept"), both = one("both"), off = one("spread");
  curves(box, alt, { x: s.rates, log: true, first: 3, ticks: [[200], [500], [1000], [2000], [5000], [10000], [20000]].map(([v]) => [v, v < 1000 ? String(v) : `${v / 1000}k`]), xlab: "leak, kg/h in a wind of 3 m/s", ylab: "share of the gas within 2.5 km", y: [0, 1.25], rows: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), lines: () => [{ y: both, colour: "f1", lo: both.map((v, i) => Math.max(v - off[i], 0)), hi: both.map((v, i) => v + off[i]), dots: true }, { y: kept, colour: "ink", dash: true }], keys: [["f1", "mass in the mask, and its spread"], ["ink", "of that, gas"]], tell: (i) => [`Of a leak of ${kgh(s.rates[i])} the mask keeps `, [pc(kept[i], 0)], ` of the gas. With the ground that it picks up, it reads ${pc(both[i], 0)}, give or take ${pc(off[i], 0)}.`] });
}

const FIGURES = { mask, circle, line: line_, size };
