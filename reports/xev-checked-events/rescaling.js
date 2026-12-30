// ---- the clocks of four rates: constant f1, Hawkes with an exponential f3, with a power law f4, and with the sizes f2; the record in ink
const NAMES = { constant: "Constant", exponential: "Exponential", power: "Power law", sizes: "With sizes" }, HUE = { constant: "f1", exponential: "f3", power: "f4", sizes: "f2" };
for (const m of Object.values(DATA.models)) for (const k of ["whole", "hidden"]) m[k].ticks = timesOf(m[k].ticks);
DATA.fixed.ticks = timesOf(DATA.fixed.ticks);
const pct = (v, d = 0) => `${num(100 * v, d)} %`, hidden = TIMES.filter((t) => t >= DATA.seen), dashed = 'stroke-dasharray="4 4"';
const pickModel = (box, act, more = []) => choose(box, [...Object.entries(NAMES), ...more], "power", act), across = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");

// ---- the same quakes on two clocks
function clocks(box, alt) {
  let which = "power", k = 0, show = false; const windows = choose(box, DATA.windows.map((w, i) => [i, w[0]]), 0, (i) => { k = i; if (show) go(); }), models = pickModel(box, (m) => { which = m; if (show) go(); });
  const part = () => { const [, a, b] = DATA.windows[k], T = DATA.models[which].whole.ticks, ids = TIMES.map((_, i) => i).filter((i) => TIMES[i] >= a && TIMES[i] < b), i = ids[0], j = ids[ids.length - 1]; return { a, b, ids, T, from: i ? T[i - 1] : 0, to: T[j + 1] ?? DATA.models[which].whole.last }; };
  const p = plot(box, alt, (W) => {
    const { a, b, ids, T, from, to } = part(), H = 270, X = (t) => 8 + ((t - a) / (b - a)) * (W - 16), Z = (v) => 8 + ((v - from) / (to - from)) * (W - 16), up = 44, low = 214; let s = text(0, 11, "the clock on the wall", "start") + text(0, H - 2, "the clock of the rate", "start");
    s += line(`M8 ${up}H${W - 8}`, "muted", 1) + line(`M8 ${low}H${W - 8}`, "muted", 1); let links = ""; for (const i of ids) links += `M${X(TIMES[i]).toFixed(1)} ${up}L${Z(T[i]).toFixed(1)} ${low}`; s += `<path d="${links}" stroke="var(--${HUE[which]})" stroke-width="0.8" opacity="0.4" fill="none"/>`;
    s += sticks(ids.map((i) => X(TIMES[i])), up - 16, up, "ink", 1.1, 0.8) + sticks(ids.map((i) => Z(T[i])), low, low + 16, HUE[which], 1.4, 1); const step = b - a > 20 ? 28 : b - a > 3 ? 2 : 1; for (let d = Math.ceil(a); d < b; d += step) s += text(clamp(X(d), 24, W - 24), 26, dayWords(d)); const wide = to - from, tick = [1, 2, 5, 10, 20, 50, 100, 200].find((v) => wide / v <= 6) ?? 500; for (let v = 0; v <= wide; v += tick) s += line(`M${Z(from + v).toFixed(1)} ${low + 18}v5`, "muted", 1) + text(clamp(Z(from + v), 8, W - 12), low + 36, num(v, 0)); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const { ids, from, to } = part(); say(out, [`${ids.length} quakes`], `, and the rate expected ${num(to - from, to - from < 10 ? 1 : 0)}. `, which === "constant" ? "This clock runs like the one on the wall." : "This clock runs fast after a quake and slowly when it's quiet."); }; show = true; windows(); models();
}

// ---- sorted gaps against the exponential law
const LONG = { whole: "The year it was fitted to", hidden: "The hidden ten months" };
function sorted(box, alt) {
  let which = "power", when = "whole", show = false; const models = pickModel(box, (m) => { which = m; if (show) go(); }), times = choose(box, Object.entries(LONG), when, (k) => { when = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const m = DATA.models[which][when], n = m.ticks.length, H = Math.min(380, W), top = 9, f = frame(W, H, [0, 7.6], [0, top], { yticks: [0, 2, 4, 6, 8], left: 26, xticks: [0, 2, 4, 6].map((v) => [v, v]), x: "the gap that it should be", y: "gap on the clock" }), want = m.ranks.map((r) => -Math.log(1 - (r - 0.5) / n)), cut = (v) => f.Y(Math.min(v, top)); let s = f.s;
    s += fill(area(want.map(f.X), m.band[0].map(cut), m.band[1].map(cut)), "muted", 0.22) + line(`M${f.X(0)} ${f.Y(0)}L${f.X(7.5)} ${f.Y(7.5)}`, "muted", 1.2, dashed); m.gaps.forEach((g, i) => (s += g > top ? `<path d="M${(f.X(want[i]) - 4).toFixed(1)},${f.T + 5}h8l-4,-7z" fill="var(--${HUE[which]})"/>` : dot(f.X(want[i]), f.Y(g), HUE[which], 3.4))); return [H, s];
  });
  key(box, [["muted", "where 90 % would be if the rate were right", "band"]]); const out = quiet(box), go = () => { p.redraw(); const m = DATA.models[which][when]; say(out, "Largest distance between the two laws: ", [pct(m.checks[0], 1)], `. The longest gap is ${num(Math.max(...m.gaps), 1)}${Math.max(...m.gaps) > 9 ? ", so it's beyond the plot (▲)" : ""}.`); }; show = true; models(); times();
}

// ---- the count minus the clock, by date
function ahead(box, alt) {
  let which = "power", show = false; const of = (m) => (m === "fixed" ? DATA.fixed : DATA.models[m].whole), hue = (m) => HUE[m] ?? "ink", models = pickModel(box, (m) => { which = m; if (show) go(); }, [["fixed", "With sizes, Norcia 6.5"]]), N = TIMES.length;
  const lead = (m) => { const T = of(m).ticks, out = [[0, 0]]; T.forEach((v, i) => out.push([TIMES[i], i - v], [TIMES[i], i + 1 - v])); out.push([DATA.days, N - of(m).last]); return out; };
  const p = plot(box, alt, (W) => {
    const all = lead(which), big = which === "constant", ends = big ? [-60, 520] : [-100, 160], H = 300, f = frame(W, H, [0, DATA.days], ends, { yticks: big ? [0, 200, 400] : [-50, 0, 50, 100, 150], left: 34, xticks: everyMonths(W > 560 ? 1 : 2), x: " ", y: "quakes that came, minus the clock" }), lim = of(which).limits[1] * N;
    let s = f.s + `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(lim).toFixed(1)}" height="${(f.Y(-lim) - f.Y(lim)).toFixed(1)}" fill="var(--muted)" opacity="0.22"/>`; if (!big) for (const k of Object.keys(NAMES)) if (k !== which && k !== "constant") { const o = lead(k); s += line(path(o.map((q) => f.X(q[0])), o.map((q) => f.Y(q[1]))), HUE[k], 1, 'opacity="0.35"'); } return [H, s + line(path(all.map((q) => f.X(q[0])), all.map((q) => f.Y(q[1]))), hue(which), 2.2)];
  });
  key(box, [["muted", "19 of 20 records without a mistake stay inside", "band"]]); const out = quiet(box), go = () => { p.redraw(); const all = lead(which), top = all.reduce((a, q) => (q[1] > a[1] ? q : a)); const low = all.reduce((a, q) => (q[1] < a[1] ? q : a)), far = top[1] > -low[1] ? top : low; say(out, `On ${dayWords(far[0])} the count is `, [`${num(Math.abs(far[1]), 0)} quakes ${far[1] > 0 ? "ahead of" : "behind"}`], ` the clock. A record without a mistake would stay within ${num(of(which).limits[1] * N, 0)}.`); }; show = true; models();
}

// ---- what kind of gap follows what kind of gap: fifths against fifths
function neighbours(box, alt) {
  let which = "power", show = false; const models = pickModel(box, (m) => { which = m; if (show) go(); }), K = 5;
  const table = () => { const T = DATA.models[which].whole.ticks, g = T.map((v, i) => v - (i ? T[i - 1] : 0)), n = g.length, order = g.map((_, i) => i).sort((a, b) => g[a] - g[b]), fifth = new Array(n); order.forEach((i, r) => (fifth[i] = Math.floor((r * K) / n))); const c = Array.from({ length: K }, () => new Array(K).fill(0)); for (let i = 1; i < n; i++) c[fifth[i - 1]][fifth[i]]++; return c.map((r) => r.map((v) => (v * K * K) / (n - 1))); };
  const p = plot(box, alt, (W) => {
    const size = Math.min(W - 70, 330), H = size + 62, c = size / K, L = 62, T = 20, rows = table(); let s = text(0, 11, "the gap after it", "start") + text(L + size / 2, H - 4, "a gap on the clock"); const WORDS = ["shortest", "", "middle", "", "longest"];
    rows.forEach((r, i) => r.forEach((v, j) => { const x = L + i * c, y = T + (K - 1 - j) * c, strong = Math.min(0.85, Math.abs(Math.log2(Math.max(v, 0.2))) * 0.55); s += `<rect x="${(x + 1).toFixed(1)}" y="${(y + 1).toFixed(1)}" width="${(c - 2).toFixed(1)}" height="${(c - 2).toFixed(1)}" fill="var(--${v > 1 ? "f1" : "f4"})" opacity="${strong.toFixed(2)}"/>` + text(x + c / 2, y + c / 2 + 4, num(v, 1)); })); WORDS.forEach((w, i) => { s += text(L + (i + 0.5) * c, T + size + 18, w) + text(L - 6, T + (K - 0.5 - i) * c + 4, w, "end"); }); return [H, s];
  });
  key(box, [["f1", "more often than by chance", "band"], ["f4", "less often", "band"]]); const out = quiet(box), go = () => { p.redraw(); const t = table(); say(out, "After one of the shortest gaps, another one of the shortest comes ", [`${num(t[0][0], 1)} times`], ` as often as by chance. The rank correlation is ${num(DATA.models[which].whole.checks[2], 2)}.`); }; show = true; models();
}

// ---- which check finds which mistake
const WRONG = { nothing: "Nothing", season: "A season", triggering: "Triggering", memory: "A longer memory", sizes: "Sizes" }, CHECK = [["f4", "the gaps"], ["f1", "the order"], ["f3", "the neighbours"], ["f2", "the sizes"]];
function study(box, alt) {
  let k = 1, show = false; const pick = choose(box, DATA.lengths.map((n, i) => [i, `${count(n)} events`]), k, (i) => { k = i; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const R = Object.keys(WRONG), step = 58, H = R.length * step + 58, f = frame(W, H, [0, 1], [0, 1], { yticks: [], left: 112, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]), x: "records in which the check finds it, %", y: "left out of the rate" }); let s = f.s; for (const v of [0, 0.25, 0.5, 0.75, 1]) s += line(`M${f.X(v)} ${f.T}V${H - f.B}`, "rule", 1);
    s += line(`M${f.X(DATA.alarm)} ${f.T}V${H - f.B}`, "muted", 1.2, dashed); R.forEach((r, i) => { const y = f.T + (i + 0.5) * step; s += text(0, y + 4, WRONG[r], "start"); DATA.study[r][k].forEach((v, j) => (s += line(`M${f.X(0)} ${y + (j - 1.5) * 11}H${f.X(v).toFixed(1)}`, CHECK[j][0], 2, 'opacity="0.5"') + dot(f.X(v), y + (j - 1.5) * 11, CHECK[j][0], 5))); }); return [H, s];
  });
  key(box, [...CHECK.map(([c, w]) => [c, w, "dot"]), ["muted", "5 %: false alarms"]]); const out = quiet(box), go = () => { p.redraw(); const v = DATA.study.season[k]; say(out, `With ${count(DATA.lengths[k])} events, a season that was left out is found by the order in `, [pct(v[1])], ` of the records, and by the gaps in ${pct(v[0])}.`); }; show = true; pick();
}

const FIGURES = { clocks, sorted, ahead, neighbours, study };
