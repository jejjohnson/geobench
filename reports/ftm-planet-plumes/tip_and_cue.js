// ---- tutorial 34.4: a wide eye tells a sharp one where to look
const D = DATA, SHARP = { tanager: ["Tanager-1", "f1"], emit: ["EMIT", "f4"] };
const both = (of) => Object.entries(SHARP).map(([k, [, colour]]) => ({ y: of(D.odds[k]), colour, dots: true }));
const keysOf = Object.values(SHARP).map(([w, c]) => [c, w]);

// ---- how often a sharp look holds a plume, by what TROPOMI saw near it, and how far
function odds(box, alt) {
  const near = ["none", "1", "2 to 4", "5 to 14", "15 and more"], ring = ["5", "10", "20", "50", "100", "200", "more"];
  const one = (part, words, xlab, tell) => (h) => curves(h, alt, { x: words.map((_, k) => k), ticks: named(words.map((w) => w.replace(" to ", "–").replace(" and more", "+"))), xlab, ylab: "looks with a plume", y: [0, 1], rows: tenths(0, 1), lines: () => both((o) => o[part].hit), keys: keysOf, first: 0, tell: (i) => [tell(i), [`Tanager-1 found a plume in ${pc(D.odds.tanager[part].hit[i], 0)}`], ` of ${count(D.odds.tanager[part].looks[i])} looks, EMIT in ${pc(D.odds.emit[part].hit[i], 0)} of ${count(D.odds.emit[part].looks[i])}.`] });
  views(box, ["how many plumes near", "how far the nearest is"], 0, [
    one("near", near, "plumes of TROPOMI in 2021 within 50 km", (i) => (i ? `Where TROPOMI saw ${near[i]} plume${i > 1 ? "s" : ""}: ` : "Where TROPOMI saw none: ")),
    one("ring", ring, "km to TROPOMI's nearest plume, up to", (i) => (i < 6 ? `Nearest plume ${i ? ring[i - 1] + " to " : "within "}${ring[i]} km away: ` : "Nearest plume more than 200 km away: ")),
  ]);
}

// ---- a hunt with a limited number of looks
function hunt(box, alt) {
  const rules_ = { list: ["down TROPOMI's list", "f1"], clever: ["the most methane expected", "f3"], known: ["back to known plumes", "f2"], random: ["anywhere", "ink"] }, x = D.hunt.list[0].map((_, k) => k * D.round);
  curves(box, alt, { x, first: 4, ticks: [0, 1000, 2000, 3000].map((v) => [v, count(v)]), xlab: "looks", ylab: "methane found", y: [0, 1], rows: tenths(0, 1), lines: () => Object.entries(rules_).map(([k, [, colour]]) => ({ y: D.hunt[k][0], lo: D.hunt[k][1], hi: D.hunt[k][2], colour })), keys: Object.values(rules_).map(([w, c]) => [c, w]), tell: (i) => [`After ${count(x[i])} looks: `, [`${pc(D.hunt.list[0][i], 0)} of the methane down the list`], `, ${pc(D.hunt.clever[0][i], 0)} by the most expected, ${pc(D.hunt.known[0][i], 0)} back at known plumes and ${pc(D.hunt.random[0][i], 0)} anywhere.`] });
}

// ---- the same looks as a census
function census(box, alt) {
  const ways = { doubt: ["more looks where the gas varies most", "f1"], shared: ["each class its share", "f3"], random: ["anywhere", "ink"], busy: ["busiest places, taken for the world", "f4"] }, b = D.budgets;
  const many = b.map((v) => [v, count(v)]), off = (h) => curves(h, alt, { x: b, log: true, ticks: many, first: 1, xlab: "looks", ylab: "typical error of the total", y: [0, 0.5], rows: tenths(0, 0.5, 0.1), lines: () => ["doubt", "shared", "random"].map((k) => ({ y: D.census[k].off, colour: ways[k][1], dots: true })), keys: ["doubt", "shared", "random"].map((k) => [ways[k][1], ways[k][0]]), tell: (i) => [`With ${count(b[i])} looks the total is off by `, [`${pc(D.census.doubt.off[i], 0)} if the looks go where the gas varies most`], `, by ${pc(D.census.shared.off[i], 0)} if each class gets its share, and by ${pc(D.census.random.off[i], 0)} if they go anywhere.`] });
  const where = (h) => rowsOf(h, alt, Object.keys(ways).map((k) => ({ words: ways[k][0], half: lg(D.census[k].middle[1]), likely: D.census[k].range.map((r) => lg(r[1])), colour: ways[k][1] })), { first: 3, x: [-0.4, 1.3], ticks: [0.5, 1, 2, 5, 10, 20].map((v) => [lg(v), `${short(v)} ×`]), xlab: `total said over true total, ${count(b[1])} looks`, tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [`${num(10 ** r.half, r.half > 0.3 ? 1 : 2)} times the true total`], `. 9 of 10 tries: ${num(10 ** r.likely[0], 2)} to ${num(10 ** r.likely[1], 2)}.`] });
  views(box, ["how far off", "where it lands"], 0, [off, where]);
}

const FIGURES = { odds, hunt, census };
