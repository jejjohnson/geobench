// ---- tutorial 30.3: down, from a wide pixel to its sites
const D = DATA, Q = D.real, E = D.made;

// ---- one wide pixel by hand
function share(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "the wide pixel", 2, 20, 0.5, 9, (v) => `${num(v, 1)} t/h`), s = slider(tools, "a leak seen at A", 0, 12, 0.5, 4, (v) => `${num(v, 1)} t/h`), host = make("div", box), G = [["A", 30], ["B", 50], ["C", 15], ["D", 5]];
  const p = bars(host, alt, { x: [0, 16], ticks: step(0, 15, 5), xlab: "t/h", rows: () => { const rest = t.value - s.value; return G.map(([n, w], k) => { const v = (rest * w) / 100 + (k ? 0 : s.value); return [`Group ${n}, ${w} % of the site map`, Math.max(v, 0), v < 0 ? "f2" : "f1", `${num(v, 1)} t/h`]; }); } }), out = quiet(box);
  const go = () => { p.redraw(); const r = t.value - s.value; say(out, `${num(t.value, 1)} less the leak is `, [`${num(r, 1)} t/h`], r < 0 ? " to share. Less than nothing! The pixel is noisy, or the leak was read too high." : " to share by the site map. Then A gets its leak back."); }; sliding([t, s], go); go();
}

// ---- the real box, brought down
function down(box, alt) {
  const V = [["TROPOMI's squares", Q.even, 0.6], ["shared by the sites", Q.down, 0.6], ["the plane, misses counted", Q.truth, 1.5]];
  swap(box, V.map(([w]) => w), 1, (h, k) => squares(h, alt, { rows: 15, columns: 20, grid: 5, size: D.box, values: V[k][1], full: V[k][2], start: [`${V[k][0][0].toUpperCase() + V[k][0].slice(1)}: `, [th(V[k][1].reduce((a, b) => a + b, 0))], ` in the box. Full colour is ${V[k][2]} t/h in a small square.`], tell: (v) => ["This small square: ", [`${num(v, 2)} t/h`], "."] }));
}

// ---- which map to share by
function rule(box, alt) {
  const R = Q.days, K = [["even", "the same for every square", "f4"], ["sites", "by the number of sites", "f4"], ["gas", "by the gas they make", "f4"], ["learned", "by that gas to the power 0.4", "f3"], ["found", "by the finds of the other days", "f1"], ["both", "by both", "f1"], ["chance", "by chance alone, if that power were exactly right", "f4"]];
  rowsOf(box, alt, K.map(([n, w, c]) => ({ words: w, half: R[n][1], likely: [R[n][0], R[n][2]], colour: c })), { first: 4, x: [0, 0.55], ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5].map((v) => [v, off(v)]), xlab: "share of the gas in the wrong small square", tell: (r) => [big(r.words) + ": ", [`${off(r.half)} of the gas`], ` lands in the wrong small square. Other halves of the days give ${off(r.likely[0])} to ${off(r.likely[1])}.`] });
}

// ---- what is left after subtracting, and what was
function rests(box, alt) {
  dots(box, alt, { x: [0, 20], y: [-10, 25], xticks: step(0, 20, 5), yticks: step(-10, 20, 10, (v) => num(v, 0)), xlab: "true gas that wasn't found, t/h", ylab: "wide pixel less the finds", r: 3, opacity: 0.7, points: () => E.rest.map((v, k) => ({ x: v, y: E.left[k], colour: E.left[k] < 0 ? "f2" : "f4" })).filter((q) => q.x < 20 && q.y < 25 && q.y > -10), lines: () => [[[0, 20], [0, 20], "ink", true], [[0, 20], [0, 0], "ink"]], keys: [["f4", "a wide pixel of a made field", "dot"], ["f2", "less than nothing is left", "dot"], ["ink", "a perfect pixel"]], tell: (q) => [`Truly ${th(q.x)} wasn't found here. The pixel less the finds says `, [`${num(q.y, 1)} t/h`], `. In ${off(E.below)} of the pixels this is below zero.`] });
}

// ---- ways to share, on made fields
function ways(box, alt) {
  const K = [["even_no_finds", "the pixel alone, spread evenly", "f4"], ["found", "the finds alone", "f4"], ["even", "finds taken out first, the rest evenly", "f3"], ["ground", "finds first, the rest by the sites", "f3"], ["cut", "the same, rests below zero set to zero", "f2"], ["calm", "the same, every rest pulled to the mean", "f1"], ["box", "the finds, and the box's rest by the sites", "f4"]];
  swap(box, ["small squares", "wide squares"], 0, (h, k) => told(h, alt, { first: 5, x: [0, k ? 1.4 : 2.9], ticks: (k ? [0, 0.5, 1] : [0, 1, 2]).map((v) => [v, off(v)]), xlab: "typical error, over the mean square", rows: K.map(([n, w, c]) => ({ words: big(w), value: E.errors[n][k], colour: c, said: off(E.errors[n][k]), n })), tell: (r) => { const b = E.mean_bias[r.n] - E.mean_bias.calm; return [`${r.words}: `, [`${off(E.errors[r.n][k])} off`], Math.abs(b) < 1 ? ". The box keeps its total." : `. The wide pixels have a sum, and the box comes out ${num(Math.abs(b), 1)} t/h ${b > 0 ? "higher" : "lower"} than that on average.`]; } }));
}
const FIGURES = { share, down, rule, rests, ways };
