// ---- tutorial 16.1: implant a plume
const D = DATA;

// ---- one leak, put in
function put(box, alt) {
  const sizes = Object.keys(D.views), tools = make("div", box, "tools"), more = make("div", box, "tools"), host = make("div", box); host.style.maxWidth = "420px";
  const { rows, columns } = D.before, before = opened(D.before), P = opened(D.ground), T = opened(D.shape), M = Object.fromEntries(sizes.map((r) => [r, opened(D.views[r].map)])); let k = -1, mode = 0, hit = null;
  const gas = (i) => (k < 0 ? 0 : D.views[sizes[k]].most * T[i]), one = make("div", host), two = make("div", host), map = scene(one, alt, rows, columns, (i) => (k < 0 ? before : M[sizes[k]])[i], () => 6, () => [], (r, c) => { hit = r * columns + c; tell(); });
  const light = picture(two, alt, rows, columns, (i) => { const v = k < 0 ? 0 : D.views[sizes[k]].dimmer * T[i]; return grey(P[i] * (1 - v)); }, (i) => { hit = i; tell(); }); key(box, [["f1", "like methane, full colour at 6 noises", "dot"], ["f4", "the opposite", "dot"]]); const out = quiet(box);
  const tell = () => { const v = k < 0 ? null : D.views[sizes[k]]; say(out, v ? "In its densest pixel the leak makes " : "The ground as it is, without the leak.", ...(v ? [[`${about(v.most)} ppm m`], ` and takes ${pc(v.dimmer, 1)} of the light in the best channel. ${v.above} of its pixels are above the line: `, [v.found ? "found." : "not found."]] : []), hit == null ? "" : ` This pixel has ${about(gas(hit))} ppm m of our gas and reads ${num((k < 0 ? before : M[sizes[k]])[hit], 1)} noises.`); };
  const go = () => { one.style.display = mode ? "none" : ""; two.style.display = mode ? "" : "none"; (mode ? light : map)(); tell(); };
  pick(tools, ["no leak", ...sizes.map((r) => `${count(r)} kg/h`)], 4, (j) => { k = j - 1; go(); }); pick(more, ["the filter's map", "the light"], 0, (j) => { mode = j; go(); });
}

// ---- which one is real?
function quiz(box, alt) {
  const sides = [1, 0, 1]; let right = 0, done = 0;
  D.quiz.forEach((q, n) => { const row = make("div", box, "row keep"); let said = false; const tries = [0, 1].map((s) => { const cell = make("div", row), isReal = sides[n] === s, v = opened(isReal ? q.real : q.fake), go = scene(cell, `${alt}. Pair ${n + 1}, ${s ? "right" : "left"}`, q.real.rows, q.real.columns, (i) => v[i], () => 6, () => [], () => {}); go(); const b = make("button", cell, "", "this one"); b.style.marginTop = "0.4rem"; return { b, isReal }; });
    const answer = make("p", box, "line"); tries.forEach(({ b, isReal }) => b.addEventListener("click", () => { if (said) return; said = true; done++; right += isReal; tries.forEach((t) => { t.b.textContent = t.isReal ? `real: plume ${q.name}` : "ours"; t.b.disabled = true; }); answer.textContent = isReal ? "Yes." : "No, that one is ours."; tell(); })); });
  const out = quiet(box), tell = () => say(out, done ? `${right} of ${done} right.` : "Each pair has the same gas for each metre downwind. Tap the one that you think is real."); tell();
}

// ---- the share found
const SHAPES = [["smooth", "f4", "smooth"], ["ragged", "f1", "ragged"], ["published", "f3", "published plumes"]];
function found(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), K = ["3", "10", "30"]; let k = "10";
  const go = curves(host, alt, { x: D.rates, log: true, first: 3, ticks: [[100], [300], [1000], [3000]], xlab: "leak, kg/h in a wind of 3 m/s", ylab: "share of the leaks that are found", y: [0, 1.02], rows: shareRows, lines: () => SHAPES.map(([n, c]) => ({ y: D.forms[n][k].share, colour: c, dots: true })), keys: SHAPES.map(([, c, w]) => [c, w]), tell: (i) => [`Of the leaks of ${about(D.rates[i])} kg/h, `, [pc(D.forms.smooth[k].share[i], 0)], " of the smooth ones are found, ", [pc(D.forms.ragged[k].share[i], 0)], " of the ragged ones and ", [pc(D.forms.published[k].share[i], 0)], ` of the ones with a published plume's shape. Half are found at ${SHAPES.map(([n]) => about(D.forms[n][k].half)).join(", ")} kg/h.`] });
  pick(tools, K.map((v) => `${v} false finds`), 1, (j) => { k = K[j]; go(); });
}

// ---- how many leaks
function counts(box, alt) {
  const C = D.counts, of = (j) => C.spread.map((s) => s[j]); curves(box, alt, { x: C.n, log: true, first: 2, ticks: C.n.map((v) => [v]), left: 48, xlab: "leaks of each size", ylab: "leak that is found half of the time, kg/h", y: [150, 320], rows: [150, 200, 250, 300].map((v) => [v, count(v)]), lines: () => [{ y: of(1), lo: of(0), hi: of(2), colour: "f1", dots: true }], keys: [["f1", "the middle, and 8 of 10 tries"]], tell: (i) => [`With ${C.n[i]} leaks of each size, 8 of 10 tries say something between `, [`${about(C.spread[i][0])} and ${about(C.spread[i][2])} kg/h`], "."] });
}

// ---- the published plumes
function checks(box, alt) {
  const R = [...D.checks].sort((a, b) => a.alike - b.alike), lo = 2, hi = 3.8; let i = 0, f; const at = (r, n) => 1 / (1 + Math.exp(-(Math.log(r) - Math.log(D.curves[n][0])) / D.curves[n][1]));
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [lo, hi], [-0.08, 1.08], { yticks: [], left: 44, xticks: [100, 300, 1000, 3000].map((v) => [lg(v), count(v)]), x: "leak, as in a wind of 3 m/s, kg/h", y: "chance that it's found" }); const xs = range(lo, hi, 0.02); return [H, f.s + rules(f, W, shareRows) + upright(f, H, f.X(lg(R[i].alike)), "muted") + ["ragged", "published"].map((n, k) => line(path(xs.map(f.X), xs.map((x) => f.Y(at(10 ** x, n)))), k ? "f3" : "f1", 2.2)).join("") + R.map((r) => dot(f.X(lg(r.alike)), f.Y(r.found ? 1 : 0), r.found ? "f4" : "f2", 5)).join("")]; });
  key(box, [["f1", "the curve of the ragged leaks"], ["f3", "of the published shapes"], ["f4", "a published plume, found", "dot"], ["f2", "not found", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const r = R[i]; say(out, `Plume ${r.name}, published as ${about(r.rate)} kg/h: the two curves give it a chance of `, [pc(at(r.alike, "ragged"), 0)], " and ", [pc(at(r.alike, "published"), 0)], ". The filter ", [r.found ? "finds it." : "misses it."]); };
  hover(p.svg, (x) => { i = nearest(R.map((r) => lg(r.alike)), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, R.length - 1); go(); }); go();
}

const FIGURES = { put, quiz, found, counts, checks };
