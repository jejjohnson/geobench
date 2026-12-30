// ---- tutorial 5.3: a rate, a tail, and the level they give together
const D = days(), U = DATA.record.line, STORMS = DATA.place.map((i) => ({ z: D.x[i], year: D.year(i), name: D.named(i) })).sort((a, b) => b.z - a.z), YEARS = DATA.years, [RATE, SCALE, SHAPE] = DATA.middle, FIRST = DATA.record.years[0];
const levelOf = (t, r, s, x) => U + (Math.abs(x) < 1e-6 ? s * Math.log(t * r) : (s / x) * ((t * r) ** x - 1));   // passed once in t years on average
const PERIODS = [1, 10, 100, 1000], years = (t) => (t < 9.95 ? num(t, 1) : count(t < 1000 ? Math.round(t) : Math.round(t / 100) * 100)), seenAt = STORMS.map((s, j) => [Math.log10(YEARS / (j + 0.5)), s.z]);
const levelFrame = (W, H, top = 700) => frame(W, H, [Math.log10(0.35), 3], [0, top], { yticks: range(0, top, top > 800 ? 200 : 100), xticks: logTicks(PERIODS), x: "once in so many years, on average", y: "storm, mm" });

// ---- three sliders: one for the rate, two for the tail
function knobs(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Storms a year λ", 1, 8, 0.01, RATE, (v) => num(v, 2)), b = slider(tools, "Scale σ", 8, 40, 0.5, SCALE, (v) => mm(v, 1)), c = slider(tools, "Shape ξ", -0.3, 0.6, 0.01, SHAPE, (v) => num(v, 2)), g = spaced(box);
  const put = (r, s, x) => { a.value = r; b.value = s; c.value = x; go(); }; button(g, "València", () => put(RATE, SCALE, SHAPE)); button(g, "Twice the storms", () => put(2 * RATE, SCALE, SHAPE)); button(g, "Shape + 0.1", () => put(RATE, SCALE, SHAPE + 0.1));
  const xs = range(Math.log10(0.35), 3, 0.05), at = (r, s, x) => (q) => levelOf(Math.max(10 ** q, 1 / r), r, s, x);
  const p = plot(box, alt, (W) => { const H = 310, f = levelFrame(W, H), curve = (h, k, w, more) => line(path(xs.map(f.X), xs.map((q) => f.Y(h(q)))), k, w, more); return [H, f.s + inBox("kn", f, W, H, line(`M${f.L} ${f.Y(U)}H${W}`, "f1", 1.4) + seenAt.map(([q, z]) => dot(f.X(q), f.Y(z), "f4", 2.4)).join("") + curve(at(RATE, SCALE, SHAPE), "muted", 1.6, 'stroke-dasharray="5 4"') + curve(at(a.value, b.value, c.value), "f2", 2.8))]; });
  const out = quiet(box); key(box, [["f4", "a storm, at the place of its rank", "dot"], ["f2", "your rate and tail"], ["muted", "València's (dashed)"], ["f1", "the line"]]);
  const go = () => { a.put(); b.put(); c.put(); p.redraw(); const z = (t) => mm(levelOf(t, a.value, b.value, c.value)); say(out, "Once in 10 years: ", [z(10)], ". In 100 years: ", [z(100)], ". In 1,000 years: ", [z(1000)], "."); }; for (const q of [a, b, c]) q.input.oninput = go; go();
}

// ---- 88 squares, a year each: storms and years aren't counted the same way
function years_with(box, alt) {
  const r = slider(make("div", box, "tools"), "Storms above", Math.ceil(U), 170, 1, 60, (v) => mm(v));
  const p = plot(box, alt, (W) => {
    const n = 11, w = Math.min((W - 40) / n, 46), h = 30, x0 = 38; let s = ""; const by = new Array(YEARS).fill(0); STORMS.forEach((q) => { if (q.z > r.value) by[q.year - FIRST] += 1; });
    by.forEach((m, i) => { const x = x0 + (i % n) * w, y = 4 + Math.floor(i / n) * h; if (i % n === 0) s += text(x0 - 6, y + 18, String(FIRST + i), "end"); s += `<rect x="${x + 1}" y="${y + 1}" width="${w - 3}" height="${h - 3}" rx="3" fill="var(--${m ? "f4" : "rule"})" opacity="${m ? 0.18 + 0.1 * Math.min(m, 6) : 0.35}"/>`; if (m) s += text(x + w / 2, y + 19, String(m)); });
    return [8 * h + 8, s];
  });
  const out = quiet(box); const go = () => { r.put(); p.redraw(); const up = STORMS.filter((q) => q.z > r.value), some = new Set(up.map((q) => q.year)).size, t = YEARS / up.length; say(out, `${up.length} storms in 88 years, so once in `, [`${num(t, 1)} years`], `. But they fall in ${some} different years, `, [`${num((100 * some) / YEARS, 0)} %`], ` of all. The formula says ${num(100 * (1 - Math.exp(-1 / t)), 0)} %.`); }; r.input.oninput = go; go();
}

// ---- the range, and what's left of it when one part is known
function bands(box, alt) {
  let who = "both", i = DATA.periods.findIndex((t) => t > 95), f; const NAMES = { both: "Nothing is known", rate: "The tail is known", tail: "The rate is known" }, show = choose(box, Object.entries(NAMES), who, (v) => { who = v; go(); }), px = () => DATA.periods.map((t) => f.X(Math.log10(t)));
  const p = plot(box, alt, (W) => { const H = 330, c = DATA.curve[who]; f = levelFrame(W, H, 1000); const x = px(), all = DATA.curve.both, cl = (v) => f.Y(Math.min(v, 1100)); return [H, f.s + inBox("ba", f, W, H, fill(area(x, all.map((v) => cl(v[1])), all.map((v) => cl(v[2]))), "muted", 0.14) + fill(area(x, c.map((v) => cl(v[1])), c.map((v) => cl(v[2]))), "f2", 0.26) + line(path(x, c.map((v) => cl(v[0]))), "f2", 2.4) + seenAt.map(([q, z]) => dot(f.X(q), f.Y(z), "f4", 2.4)).join("") + line(`M${x[i]} ${f.T}V${H - f.B}`, "f1", 1.4))]; });
  const out = quiet(box); key(box, [["f4", "a storm, at the place of its rank", "dot"], ["f2", "the level, with 90 %"], ["muted", "90 % when nothing is known", "band"]]);
  const go = () => { p.redraw(); const v = DATA.curve[who][i], w = DATA.curve.both[i]; say(out, `Once in ${years(DATA.periods[i])} years: `, [mm(v[0])], ` (${both(v)}). `, who === "both" ? "" : `The range is ${num((100 * (v[2] - v[1])) / (w[2] - w[1]), 0)} % as wide as the full one.`); };
  hover(p.svg, (x) => { const q = f.back(x); i = DATA.periods.reduce((b, t, j) => (Math.abs(Math.log10(t) - q) < Math.abs(Math.log10(DATA.periods[b]) - q) ? j : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, DATA.periods.length - 1); go(); }); show();
}

// ---- how long you wait for a storm of some size
function rare(box, alt) {
  const r = slider(make("div", box, "tools"), "Storm of", 50, 400, 1, 262, (v) => mm(v)), K = DATA.kept, wait = (z) => K.rate.map((l, j) => 1 / (l * Math.max(passes(z - U, K.scale[j], K.shape[j]), 1e-12)));
  const p = plot(box, alt, (W) => {
    const H = 260, t = wait(r.value).map(Math.log10), w = 0.1, bins = range(-0.5, 5, w).map((q) => t.filter((v) => v >= q && v < q + w).length / t.length), top = Math.max(...bins), f = frame(W, H, [-0.5, 5], [0, 1.1], { yticks: [], left: 6, xticks: logTicks([1, 10, 100, 1000, 10000]), x: "once in so many years, on average", y: "how likely" }), b = rangeOf(t); let s = f.s;
    bins.forEach((v, k) => { const q = -0.5 + k * w; if (v) s += `<rect x="${(f.X(q) + 0.5).toFixed(1)}" width="${(f.X(w) - f.X(0) - 1).toFixed(1)}" y="${f.Y(v / top).toFixed(1)}" height="${(f.Y(0) - f.Y(v / top)).toFixed(1)}" fill="var(--f2)" opacity="${q + w / 2 >= b[1] && q + w / 2 <= b[2] ? 0.65 : 0.25}"/>`; });
    return [H, s + line(`M${f.X(Math.log10(YEARS))} ${f.T}V${H - f.B}`, "f1", 1.8) + text(f.X(Math.log10(YEARS)) + 5, f.T + 10, "the record", "start")];
  });
  const out = quiet(box); const go = () => { r.put(); p.redraw(); const b = rangeOf(wait(r.value)); say(out, `A storm of more than ${mm(r.value)} comes once in `, [`${years(b[0])} years`], ` (${years(b[1])} to ${years(b[2])}). There ${((n) => (n === 1 ? "was 1" : `were ${n}`))(STORMS.filter((q) => q.z > r.value).length)} in 88 years.`); }; r.input.oninput = go; go();
}

// ---- one half of the record says how many storms the other one has
function halves(box, alt) {
  let who = "first", i = 3; const show = choose(box, [["first", `${FIRST}–${DATA.half - 1} says ${DATA.half}–${DATA.record.years[1]}`], ["second", "and the other way"]], who, (v) => { who = v; go(); }); let hit;
  const p = plot(box, alt, (W) => {
    const rows = DATA.halves[who].rows, H = rows.length * 30 + 52, L = 66, top = 20, end = 190, X = (v) => L + (Math.sqrt(v) / Math.sqrt(end)) * (W - L - 10); let s = text(0, 11, "above", "start"); hit = (y) => clamp(Math.floor((y - top) / 30), 0, rows.length - 1);
    for (const v of [0, 5, 20, 50, 100, 150]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top}" y2="${H - 32}" stroke="var(--rule)"/>` + text(X(v), H - 18, String(v));
    rows.forEach((q, j) => { const y = top + j * 30 + 15; s += text(L - 10, y + 4, `${num(q.level, q.level % 1 ? 1 : 0)} mm`, "end") + `<line x1="${X(q.said[1])}" x2="${X(q.said[2])}" y1="${y}" y2="${y}" stroke="var(--f2)" stroke-width="${j === i ? 13 : 9}" stroke-linecap="round" opacity="0.35"/>` + dot(X(q.said[0]), y, "f2", 3) + dot(X(q.seen), y, "f1", 5); });
    return [H, s + text((W + L) / 2, H - 3, `storms in ${DATA.halves[who].years[1]} years`)];
  });
  const out = quiet(box); key(box, [["f1", "seen", "dot"], ["f2", "said by the other half, with 90 %", "band"]]);
  const go = () => { p.redraw(); const q = DATA.halves[who].rows[i]; say(out, `Above ${num(q.level, q.level % 1 ? 1 : 0)} mm it says ${num(q.said[0], 0)} storms (${both(q.said)}). There ${q.seen === 1 ? "was" : "were"} `, [String(q.seen)], "."); };
  hover(p.svg, (_, y) => { i = hit(y); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, DATA.halves[who].rows.length - 1); go(); }); show();
}

const FIGURES = { knobs, years_with, bands, rare, halves };
