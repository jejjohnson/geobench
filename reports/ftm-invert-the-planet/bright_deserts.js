// ---- tutorial 33.5: errors of the satellite that look like gas
const A = D.bias, W3 = D.ways, O = D.orbits;
const wet = ([k, r]) => r + (k ? " (wet)" : ""), largest = (v, n) => v.map((x, k) => [x, k]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, n);

// the error and the ground
function bias(box, alt) {
  const V = maps(A.maps), top = maps(A.top).at(0); let n = 0, hit = null, go; const tools = make("div", box, "tools"), map = world(box, alt, (i) => (n === 0 ? V.at(0)[i] / 20 : n === 1 ? V.at(1)[i] / 60 : top[i] / 40), { point: (i) => { hit = i; go(); } }), legend = make("div", box), out = quiet(box);
  const words = [[["f1", "the old product has more than usual, full colour at 20 ppb", "dot"], ["f4", "less", "dot"]], [["f1", "bright ground, full colour at 60 % of the light", "dot"]], [["f1", "the satellite seems to have more, full colour at 40 ppb", "dot"], ["f4", "less", "dot"]]];
  go = () => { map(); legend.replaceChildren(); key(legend, words[n]); const seen = hit != null && V.at(1)[hit] !== 0; say(out, ...(hit == null ? ["Point at a box."] : !seen ? [`${spot(hit)}: not used.`] : [`${spot(hit)}: `, [n === 0 ? `${more(V.at(0)[hit], 0)} ppb` : n === 1 ? pc(V.at(1)[hit] / 100, 0) : `${more(top[hit], 0)} ppb`], n === 1 ? " of the light comes back." : "."])); };
  pick(tools, ["old minus corrected", "how bright the ground is", "our own stratosphere"], 0, (k) => { n = k; if (go) go(); }); go();
}
function curve(box, alt) {
  const c = A.curve, x = c.map((v) => v[0]); let q = D.learned, off = q.reduce((a, b) => a + b, 0) / q.length; const mean = c.reduce((a, v) => a + v[1] * v[2], 0) / c.reduce((a, v) => a + v[1], 0);
  const learned = (v) => { const k = D.knots; if (v <= k[0]) return q[0]; for (let i = 1; i < k.length; i++) if (v <= k[i]) return q[i - 1] + ((q[i] - q[i - 1]) * (v - k[i - 1])) / (k[i] - k[i - 1]); return q.at(-1); }; off = c.reduce((a, v) => a + v[1] * learned(v[0]), 0) / c.reduce((a, v) => a + v[1], 0);
  curves(box, alt, { x, first: 8, ticks: [0.1, 0.2, 0.3, 0.4, 0.5].map((v) => [v, pc(v, 0)]), xlab: "light that the ground throws back at 2.3 µm", ylab: "ppb from the mean", y: [-25, 15], rows: [-20, -10, 0, 10].map((v) => [v, v ? more(v) : "0"]), lines: () => [{ y: c.map((v) => v[2] - mean), lo: c.map((v) => v[2] - mean - v[3]), hi: c.map((v) => v[2] - mean + v[3]), colour: "f1", dots: true }, { y: x.map((v) => learned(v) - off), colour: "f4", dash: true, dots: true }], keys: [["f1", "old minus corrected, with one sigma"], ["f4", "learned by the inversion on its own"]], tell: (i) => [`Ground at ${pc(x[i], 0)}: `, [`${more(c[i][2] - mean, 0)} ppb`], `, and the inversion found ${more(learned(x[i]) - off, 0)}.`] });
}

// an error over some regions, pushed through the gain
function paint(box, alt) {
  const on = new Set([8, 7]), tools = make("div", box, "tools"), size = slider(tools, "error", -20, 20, 1, 10, (v) => `${more(v)} ppb`); let go; const map = world(box, alt, (i) => (on.has(Math.round(PART[i])) ? +size.value / 20 : 0), { point: () => {} }); const canvas = box.querySelector("canvas"); canvas.style.cursor = "pointer";
  canvas.addEventListener("click", (e) => { const b = canvas.getBoundingClientRect(), lat = 90 - ((e.clientY - b.top) / b.height) * 180, lon = ((e.clientX - b.left) / b.width) * 360 - 180; let r = 0; while (r < ROWS - 1 && WALL[r + 1] < lat) r++; const k = Math.round(PART[r * COLUMNS + (Math.floor((lon + 182.5) / 5) % COLUMNS)]); if (k < 0) return; on.has(k) ? on.delete(k) : on.add(k); go(); });
  const sum = () => SOURCES.map((_, s) => [...on].reduce((a, k) => a + D.cross[k][s], 0) * (+size.value / 10)), host = make("div", box), draw = bars(host, "What the painted error does to the sources", () => largest(sum(), 7).map(([v, k]) => ({ words: wet(SOURCES[k]), value: v, colour: v > 0 ? "f1" : "f4" })), { left: 170, x: [-25, 25], show: (r) => more(r.value, 1) }); key(box, [["f1", "gas that isn't there, Tg a year", "dot"], ["f4", "gas that goes missing", "dot"]]); const out = quiet(box);
  go = () => { map(); draw(); const v = sum(); say(out, "Click a region to paint it. Painted: ", [[...on].map((k) => PLACE[k]).join(", ") || "nothing"], `. False sources `, [`${num(v.filter((x) => x > 0).reduce((a, b) => a + b, 0), 0)} Tg`], `, false sinks ${num(-v.filter((x) => x < 0).reduce((a, b) => a + b, 0), 0)} Tg.`); }; moved([size], go);
}

// the row of the gain that belongs to a source
function votes(box, alt) {
  const V = maps(D.votes); let n = 8, hit = null, go; const tools = make("div", box, "tools"), s = slider(tools, "source", 0, SOURCES.length - 1, 1, 8, (k) => wet(SOURCES[k])), map = world(box, alt, (i) => V.at(+s.value)[i] / 15, { point: (i) => { hit = i; go(); } }); key(box, [["f1", "1 ppb more here means more from this source, full colour at 0.015 Tg", "dot"], ["f4", "means less", "dot"]]); const out = quiet(box);
  go = () => { map(); let all = 0; const v = V.at(+s.value); for (let i = 0; i < BOXES; i++) all += v[i]; say(out, `1 ppb more in every box, all year: `, [`${num(all / 1000, 2)} Tg`], ` for ${wet(SOURCES[+s.value])}.`, ...(hit == null ? [] : [` ${spot(hit)} alone: ${more(v[hit] / 1000, 4)}.`])); }; moved([s], go);
}

// the answers
function ways(box, alt) {
  const list = { operational_plain: "old product, taken as it is", operational: "old product, offsets by latitude", learned: "old product, offsets by brightness too", own_top_plain: "corrected, our own stratosphere, no offsets" }, names = Object.keys(list); let w = names[0], kind = 0, go; const tools = make("div", box, "tools"), more2 = make("div", box, "tools"), host = make("div", box), ref = W3.corrected, rows = () => SOURCES.map((s, k) => [s, k]).filter(([s]) => s[0] === kind).map(([s, k]) => { const [lo, hi] = range90(ref.found[k], ref.sd[k]); return { words: s[1], k, value: ref.found[k], lo, hi, other: W3[w].found[k], colour: "f4" }; });
  go = ranged(host, alt, rows, { x: [-20, 130], ticks: [0, 50, 100].map((v) => [v, String(v)]), xlab: "Tg in 2019", first: 8, tell: (r) => [`${r.words}: `, [`${num(r.other, 0)} Tg`], ` this way, ${num(r.value, 0)} (${num(r.lo, 0)} to ${num(r.hi, 0)}) with the corrected product. All sources: ${count(W3[w].whole.found)} against ${count(ref.whole.found)}.`] });
  key(box, [["f4", "corrected product with offsets, 90 % range", "dot"], ["f1", "this way", "dot"]]); pick(tools, names.map((n) => list[n]), 0, (k) => { w = names[k]; if (go) go(); }); pick(more2, ["all but wetlands", "wetlands"], 0, (k) => { kind = k; if (go) go(); });
}

// stripes
function stripes(box, alt) {
  let day = 0, n = 0, go; const tools = make("div", box, "tools"), two = make("div", box, "tools"), host = make("div", box), canvas = make("canvas", host); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); const w = 720, h = 430; Object.assign(canvas, { width: w, height: h }); Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", borderRadius: "6px" });
  const paintIt = () => { const g = canvas.getContext("2d"), o = O[day], v = o[["operational", "blended"][n]], orange = ink("f1"), blue = ink("f4"); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, w, h); o.lon.forEach((x, k) => { const a = clamp(v[k] / 25, -1, 1); g.globalAlpha = Math.max(Math.abs(a), 0.06); g.fillStyle = a > 0 ? orange : blue; g.fillRect(((x + 5) / 17) * w - 3, ((32 - o.lat[k]) / 10) * h - 3, 6, 6); }); g.globalAlpha = 1; }; new MutationObserver(paintIt).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  key(box, [["f1", "more than the middle of the scene, full colour at 25 ppb", "dot"], ["f4", "less", "dot"]]); const under = make("div", box), wide = D.wide; const c = curves(under, "How large the stripes are when they are averaged over wider strips", { x: wide, log: true, first: 0, height: 210, ticks: wide.map((v) => [v, String(v)]), xlab: "width of a strip, km", ylab: "typical height of a stripe, ppb", y: [0, 7], rows: [0, 2, 4, 6].map((v) => [v, String(v)]), lines: () => [["operational", "f1"], ["blended", "f4"]].flatMap(([k, colour]) => [k, `${k}_chance`].map((n, dash) => ({ y: wide.map((_, i) => O[day].wide[n][i] ?? null), colour, dots: !dash, dash: !!dash }))), keys: [["f1", "old product"], ["f4", "corrected product"], ["muted", "dashed: if stripes knew nothing of each other"]], tell: (i) => { const w = O[day].wide; return w.operational[i] == null ? ["This scene is too narrow for that."] : [`Strips of ${wide[i]} km: `, [ppb(w.operational[i], 1)], ` (${num(w.operational_chance[i], 1)} if they knew nothing of each other), corrected ${ppb(w.blended[i], 1)}.`]; } });
  go = () => { paintIt(); c(); }; pick(tools, O.map((o) => `${+o.day.slice(6)} July`), 0, (k) => { day = k; if (go) go(); }); pick(two, ["old product", "corrected"], 0, (k) => { n = k; if (go) go(); }); go();
}

const FIGURES = { bias, curve, paint, votes, ways, stripes };
