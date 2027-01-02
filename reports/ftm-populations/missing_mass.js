// ---- tutorial 28.3: the worse the camera, the bigger the average plume
const D = DATA, B = D.by_wind, NAMES = { laser: "The laser's list", ours: "Our law" }, words = (b) => (b.wind[0] === 0 ? `below ${b.wind[1]}` : b.wind[1] > 15 ? `above ${b.wind[0]}` : `${b.wind[0]} to ${b.wind[1]}`);

// one basin, and a camera that gets worse
function camera(box, alt) {
  const tools = make("div", box, "tools"); let k = "laser", go; pick(tools, Object.values(NAMES), 0, (i) => { k = Object.keys(NAMES)[i]; go && go(); }); const C = () => D.laws[k].curve, top = 3.5;
  go = curves(box, alt, { x: D.halves, log: true, ticks: [[10], [100], [1000], [10000, "10 t"]], xlab: "leak that the camera sees half of the time, kg/h", ylab: "average plume, kg/h", y: [1.2, top], rows: [[lg(30), "30"], [2, "100"], [lg(300), "300"], [3, "1,000"]], first: nearest(D.halves, 177), lines: () => [{ y: C().mean.map((v) => Math.min(lg(v), top)), colour: "f1" }, { y: D.halves.map(() => lg(D.laws[k].true)), colour: "ink", dash: true, width: 1.6 }], keys: [["f1", "what the camera reports"], ["ink", "the truth"]], tell: (i) => [`Half-point ${kgh(D.halves[i])}: the average plume has `, [kgh(C().mean[i])], `, and the truth is ${kgh(D.laws[k].true)}. The camera sees `, [pc(C().leaks[i], C().leaks[i] < 0.01 ? 2 : 0)], ` of the leaks and `, [pc(C().gas[i], C().gas[i] < 0.01 ? 2 : 0)], " of the gas."] });
}

// the same camera in more and more wind
function wind(box, alt) {
  views(box, ["Average reading", "Plumes an hour"], 0, [["mean", "mean_range", "law_mean", "kg/h", [0, 700], [0, 200, 400, 600]], ["pace", "pace_range", "law_pace", "plumes in an hour of flight", [0, 52], [0, 10, 20, 30, 40, 50]]].map(([v, r, law, y, ys, rows]) => (host) => { let i = 4, f; const at = (k) => k;
    const p = plot(host, alt, (W) => { const H = 260; f = frame(W, H, [-0.5, B.length - 0.5], ys, { yticks: [], left: 40, xticks: B.map((b, k) => [k, words(b).replace("below", "<").replace("above", ">").replace(" to ", "–")]), x: "wind, m/s", y }); const bar = (k, q, c, dx) => `<line x1="${f.X(k) + dx}" x2="${f.X(k) + dx}" y1="${f.Y(q[0])}" y2="${f.Y(q[2])}" stroke="var(--${c})" stroke-width="4" opacity="0.35"/>`; return [H, f.s + rules(f, W, rows.map((q) => [q, String(q)])) + B.map((b, k) => bar(k, b[r], "f4", -7) + dot(f.X(at(k)) - 7, f.Y(b[v]), "f4", k === i ? 7 : 5) + bar(k, b[law], "f1", 7) + dot(f.X(k) + 7, f.Y(b[law][1]), "f1", k === i ? 7 : 5)).join("")]; });
    key(host, [["f4", "what came", "dot"], ["f1", "one law of leaks, and the camera's eye", "dot"]]); const out = quiet(host), go = () => { p.redraw(); const b = B[i]; say(out, `${words(b)[0].toUpperCase() + words(b).slice(1)} m/s: ${b.plumes} plumes in ${num(b.hours, 1)} hours, `, [`${num(b.pace, 0)} an hour`], `, with an average reading of `, [kgh(b.mean)], `. The one law expects ${num(b.law_pace[1], 0)} (${ends(b.law_pace, (q) => num(q, 0))}) and ${num(b.law_mean[1], 0)} kg/h (${ends(b.law_mean, (q) => num(q, 0))}). The camera should see ${pc(b.share[1], 0)} of the leaks here.`); };
    hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, B.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, B.length - 1); go(); }); go(); }));
}

// back from the readings to the leaks, calm and windy strips each on their own
function sides(box, alt) {
  const S = D.sides, rows = [["calm", "calm strips, as read"], ["windy", "windy strips, as read"], ["calm", "calm strips, corrected"], ["windy", "windy strips, corrected"]].map(([k, w], i) => (i < 2 ? { words: w, mark: S[k].reading, k, raw: 1 } : { words: w, r: S[k].mean, k, colour: "f1" }));
  spans(box, alt, rows, { x: [0, 520], ticks: [0, 100, 200, 300, 400, 500].map((v) => [v, String(v)]), xlab: "the average leak, kg/h", first: 3, keys: [["ink", "average of the readings"], ["f1", "after the correction", "dot"]], tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}, from ${S[r.k].plumes} plumes: `, [kgh(r.raw ? r.mark : r.r[1])], r.raw ? "." : ` (${ends(r.r, (v) => num(v, 0))}).`] });
}

// how far back can one go?
function repair(box, alt) {
  const tools = make("div", box, "tools"); let k = "ours", go; pick(tools, [NAMES.ours, NAMES.laser], 0, (i) => { k = ["ours", "laser"][i]; go && go(); }); const C = () => D.repair[k], X = D.repair.ours.map((c) => c.half), cap = (v) => clamp(lg(v), -0.7, 1.7);
  go = curves(box, alt, { x: X, log: true, ticks: [[3], [10], [30], [100], [300], [800]], xlab: "leak that the camera sees half of the time, kg/h", ylab: "average leak found, over the true one", y: [-0.7, 1.7], rows: [[lg(0.3), "0.3"], [0, "1"], [lg(3), "3"], [1, "10"], [lg(30), "30"]], first: 3, lines: () => [{ y: C().map((c) => cap(c.raw[1])), colour: "muted", dots: true }, { y: C().map((c) => cap(c.weighted[1])), colour: "f2", dots: true }, { y: C().map((c) => cap(c.middle[1])), lo: C().map((c) => cap(c.middle[0])), hi: C().map((c) => cap(c.middle[2])), colour: "f1", dots: true }], keys: [["muted", "the average of the readings"], ["f2", "each plume stands for the missed ones"], ["f1", "our fit, 9 of 10 records"]], tell: (i) => { const c = C()[i]; return [`Half-point ${kgh(c.half)}, where the camera sees ${pc(c.share, c.share < 0.01 ? 1 : 0)} of the leaks. Readings `, [num(c.raw[1], 1)], ` times the truth, weighted ${num(c.weighted[1], 1)}, our fit `, [num(c.middle[1], 1)], ` (${num(c.middle[0], 1)} to ${num(c.middle[2], 1)}). Its own range holds the truth in ${pc(c.holds, 0)} of the records.`]; } });
}

const FIGURES = { camera, wind, sides, repair };
