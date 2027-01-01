// ---- tutorial 19.4: the wind that belongs to a length, and the budget
const D = DATA, LEN = ["square", "longest", "circle"], names = LEN.map((n) => WORDS[n]);
const winds = [2, 4, 6, 8].map((v) => [v, String(v)]);

// ---- wind against height
function height(box, alt) {
  const h = D.heights, e = h.era5, z = h.height.map(lg); let i = 24, f;
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [0, 1.75], [0, 3.2], { yticks: [], left: 46, xticks: [0, 0.5, 1, 1.5].map((v) => [v, v === 1 ? "1 = at 10 m" : String(v)]), x: "wind, over the wind at 10 m", y: "height, m" }); return [H, f.s + rules(f, W, [0, 1, 2, 3].map((v) => [v, count(10 ** v)])) + line(path(h.wind.map(f.X), z.map(f.Y)), "f1", 2.4) + line(path([f.X(0), f.X(1.75)], [f.Y(z[i]), f.Y(z[i])]), "muted", 1.5, 'stroke-dasharray="4 3"') + e.hours.map((_, k) => dot(f.X(e.wind_100[k] / e.wind[k]), f.Y(2), "f4", 5)).join("") + dot(f.X(1), f.Y(1), "ink", 5) + dot(f.X(h.wind[i]), f.Y(z[i]), "f1", 4.5)]; });
  key(box, [["f1", "the mean wind in our simulations"], ["f4", "ERA5 above the desert, 100 m, three hours", "dot"]]); const out = quiet(box), go = () => { p.redraw(); say(out, `At ${about(h.height[i])} m the wind is `, [`${times(h.wind[i])} times`], " the wind at 10 m."); };
  hover(p.svg, (_, y) => { i = nearest(z, f.up(y)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, z.length - 1); go(); }); go();
}

// ---- the calibration
function fitted(box, alt) {
  const x = range(1.5, 8, 0.25), L = bits(D.learn);
  views(box, names, 0, LEN.map((n) => (h) => { const k = D.fits[n], top = n === "square" ? 4.2 : 12.6, [a, b] = k.linear, V = D.lines.varon, G = D.lines.guanter, own = [x, x.map((u) => a * u + b), "ink"], P = D.winds.map((u, i) => ({ x: u, y: k.points[i], colour: L[i] ? "f1" : "f4" }));
    dots(h, alt, { points: () => P, r: 2.6, opacity: 0.55, first: 7, x: [1.4, 8.1], y: [0, top], xticks: winds, yticks: (n === "square" ? [0, 1, 2, 3, 4] : [0, 4, 8, 12]).map((v) => [v, String(v)]), xlab: "wind at 10 m, m/s", ylab: "wind that makes the rate right, m/s", lines: () => [own, ...(n === "square" ? [[x, x.map((u) => V[0] * Math.log(u) + V[1]), "f2", true], [x, x.map((u) => G[0] * u + G[1]), "f3", true]] : [[x, x, "muted", true]])], keys: [["f1", "200 plumes that we fit", "dot"], ["f4", "200 that we don't", "dot"], ["ink", `${times(a)} × wind + ${times(b)}`], ...(n === "square" ? [["f2", "Varon and others (2018)"], ["f3", "Guanter and others (2021)"]] : [["muted", "the wind at 10 m"]])], tell: (p) => [`With a wind of ${num(p.x, 1)} m/s at 10 m, this plume needs `, [`${num(p.y, 1)} m/s`], ` in the formula. Our line says ${num(a * p.x + b, 1)}.`] }); }));
}

// ---- pairs
function swap(box, alt) { views(box, names, 0, LEN.map((n) => (h) => rowsOf(h, alt, LEN.map((m) => ({ ...D.swap[n][m], words: m === n ? "with its own wind" : `with the wind of: ${WORDS[m]}`, colour: m === n ? "f3" : "f1" })), { ...ratioRows, tell: ratio }))); }

// ---- other masks
function masks(box, alt) { const W = { usual: "the mask of the fit: 2 noises", strict: "3 noises", loose: "1.5 noises", blurry: "blurred over 2 pixels", wide: "two pixels wider all round" }; views(box, names, 0, LEN.map((n) => (h) => rowsOf(h, alt, Object.keys(W).map((r, i) => ({ ...D.others[r][n], words: W[r], colour: i ? "f1" : "f3" })), { ...ratioRows, x: [0, 2.1], ticks: [0, 0.5, 1, 1.5, 2].map((t) => [t, t === 1 ? "1 = true" : String(t)]), tell: ratio }))); }

// ---- the budget
function budget(box, alt) { views(box, names, 0, LEN.map((n) => (h) => { const b = D.budget[n], x = b.rows.map((r) => r.error), flat = x.map(() => b.own); curves(h, alt, { x, first: 3, ticks: x.map((v) => [v, pc(v, 0)]), xlab: "error of the wind at 10 m", ylab: "error of the leak", y: [0, 0.65], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), lines: () => [{ y: b.rows.map((r) => r.wind), colour: "f4" }, { y: flat, colour: "f2" }, { y: b.rows.map((r) => r.sum), colour: "ink", dash: true }, { y: b.rows.map((r) => r.off), colour: "f1", dots: true }], keys: [["f4", "from the wind"], ["f2", "from the plume, its mask and the ground"], ["ink", "both, in squares"], ["f1", "what 200 plumes do"]], tell: (i) => { const r = b.rows[i], w = r.wind ** 2 / (r.wind ** 2 + b.own ** 2); return [`With a wind that's off by ${pc(x[i], 0)}, the leak is off by `, [pc(r.off, 0)], `. The sum of squares says ${pc(r.sum, 0)}, and the wind has ${pc(w, 0)} of it.`]; } }); })); }

// ---- does the bar hold
function holds(box, alt) { views(box, names, 0, LEN.map((n) => (h) => { const b = D.budget[n].hold, x = D.levels; curves(h, alt, { x, first: 2, ticks: x.map((v) => [v, pc(v, 0)]), xlab: "what the error bar promises", ylab: "how often the true leak is in it", y: [0.2, 1.04], rows: [0.25, 0.5, 0.75, 1].map((v) => [v, pc(v, 0)]), lines: () => [{ y: x, colour: "ink", dash: true }, { y: b["wind alone"], colour: "f4", dots: true }, { y: b["fit alone"], colour: "f2", dots: true }, { y: b.both, colour: "f1", dots: true }], keys: [["ink", "as promised"], ["f4", "the wind alone"], ["f2", "the plume alone"], ["f1", "both"]], tell: (i) => [`A bar that promises ${pc(x[i], 0)} holds the true leak for `, [pc(b.both[i], 0)], ` of the plumes with both errors in it, ${pc(b["wind alone"][i], 0)} with the wind alone and ${pc(b["fit alone"][i], 0)} with the plume alone.`] }); })); }

// ---- published leaks
function published(box, alt) {
  const more = make("div", box, "tools"), hosts = ["mine", "theirs"].map(() => make("div", box)), z = 1.2816;
  hosts.forEach((host, k) => views(host, D.published.map((p) => `plume ${p.name}`), 1, D.published.map((p) => (h) => { const of = p[["mine", "theirs"][k]].of, rows = [{ half: p.rate, likely: [p.rate - z * p.spread, p.rate + z * p.spread], words: "Carbon Mapper", colour: "ink" }, ...LEN.map((n) => ({ ...of[n], words: WORDS[n], colour: INK[n] }))], top = Math.max(p.rate, ...["mine", "theirs"].flatMap((m) => LEN.map((n) => p[m].of[n].likely[1]))) * 1.05, step = [200, 500, 1000, 2000].find((s) => top / s < 5); rowsOf(h, alt, rows, { first: 1, x: [0, top], ticks: range(0, Math.floor(top / step) * step, step).map((v) => [v, count(v)]), xlab: "leak, kg/h, with 8 of 10 chances", tell: (r, i) => i ? [`${r.words[0].toUpperCase() + r.words.slice(1)}: ${kg(r.mass)} over ${about(r.long)} m gives `, [kgh(r.half)], `, likely ${about(r.likely[0])} to ${about(r.likely[1])}. Errors: plume ${pc(r.parts.fit, 0)}, wind ${pc(r.parts.wind, 0)}, ground ${pc(r.parts.ground, 0)}.`] : ["Published: ", [kgh(r.half)], `, likely ${about(r.likely[0])} to ${about(r.likely[1])}.`] }); })));
  pick(more, ["in our own mask", "in their outline"], 0, (k) => { hosts.forEach((h, q) => (h.style.display = q === k ? "" : "none")); window.dispatchEvent(new Event("resize")); });
}

const FIGURES = { height, fit: fitted, swap, masks, budget, holds, published };
