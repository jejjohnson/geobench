// ---- tutorial 24.6: one source of methane, on, off, seen or not
const tons = (v, d = 0) => `${num(v, d)} t`, NAMES = ["Seen nine times in ten", "Five in ten", "Two in ten"], who = (box, act) => choose(box, NAMES.map((w, i) => [i, w]), 1, (v) => act(+v)), dayName = (t) => { const [, m, d] = t.slice(0, 10).split("-"); return `${+d} ${MONTHS[m - 1]}, ${t.slice(11)}`; };

// ---- the looks, and the chance that it is on all the time
function looks(box, alt) {
  let k = 1, j = 1, f; const show = who(box, (v) => { k = v; j = DATA.shown[k].seen.indexOf(1); go(); });
  const p = plot(box, alt, (W) => { const s = DATA.shown[k], H = 210; f = frame(W, H, [-0.3, 17.6], [0, 1.16], { yticks: [], left: 40, xticks: [0, 4, 8, 12, 16].map((v) => [v, v]), x: "days since the first flight", y: "chance that the source is on" }); return [H, f.s + [0, 0.5, 1].map((v) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, pc(v), "end")).join("") + fill(area(s.time.map(f.X), s.time.map(() => f.Y(0)), s.on.map(f.Y)), "f1", 0.22) + line(path(s.time.map(f.X), s.on.map(f.Y)), "f1", 1.8) + s.days.map((d, n) => `<circle cx="${f.X(d).toFixed(1)}" cy="${(f.Y(1.1) + (n % 2) * 9 - 4).toFixed(1)}" r="${n === j ? 6 : 4}" fill="var(--${s.seen[n] ? "f1" : "paper"})" stroke="var(--ink)" stroke-width="${n === j ? 2.4 : 1.2}"/>`).join("")]; });
  const q = plot(box, "Four histories of the source that agree with its looks", (W) => { const s = DATA.shown[k], h = 26, top = 2200, X = (t) => 40 + ((t + 0.3) / 17.9) * (W - 46); return [4 * h + 16, text(0, 10, "four histories that fit the looks: the height is the rate", "start") + s.few.map((states, r) => { const y = 16 + (r + 1) * h - 4; let d = `M${X(s.time[0]).toFixed(1)} ${y}`; states.forEach((v, n) => { d += `H${X(s.time[n]).toFixed(1)}V${(y - (Math.sqrt(DATA.rates[v]) / Math.sqrt(top)) * (h - 6)).toFixed(1)}`; }); return `<path d="${d}H${X(s.time.at(-1)).toFixed(1)}V${y}Z" fill="var(--f4)" opacity="0.75"/><line x1="40" x2="${W - 6}" y1="${y}" y2="${y}" stroke="var(--rule)"/>`; }).join("")]; });
  key(box, [["f1", "a look that saw it", "dot"], ["ink", "a ring: a look that saw nothing", "dot"]]); const out = quiet(box), go = () => { p.redraw(); q.redraw(); const s = DATA.shown[k]; say(out, `${dayName(s.when[j])}: `, [s.seen[j] ? `seen${s.rate[j] ? `, ${count(s.rate[j])} kg/h` : ""}` : "nothing seen"], ` in a wind of ${num(s.wind[j], 1)} m/s. It was on `, [pc(s.on_share[0])], ` of the time (${num(100 * s.on_share[1], 0)} to ${num(100 * s.on_share[2], 0)} %).`); };
  hover(p.svg, (x) => { j = nearest(DATA.shown[k].days, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { j = clamp(j + d, 0, DATA.shown[k].days.length - 1); go(); }); show();
}

// ---- the total of one source
function tonnes(box, alt) {
  let k = 1, f; const show = who(box, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const s = DATA.shown[k], H = 230, high = Math.max(s.whole, s.draws[Math.floor(s.draws.length * 0.98)]) * 1.1, n = 24, w = high / n, bins = Array(n).fill(0); s.draws.forEach((v) => { bins[Math.min(n - 1, Math.floor(v / w))]++; }); const top = Math.max(...bins), step = [5, 10, 20, 50, 100].find((q) => high / q < 6) || 100; f = frame(W, H, [0, high], [0, 1.25], { yticks: [], left: 8, xticks: range(0, Math.floor(high / step), 1).map((v) => [v * step, v * step]), x: "tonnes of methane in 17 days", y: "how many of 200 histories" }); const bw = f.X(w) - f.X(0); return [H, f.s + bins.map((v, i) => bar(f, f.X(i * w) + 0.5, bw - 1, v / top, "f1", 0.6)).join("") + upright(f, H, f.X(s.share), "f4", 'stroke-width="2.4"') + upright(f, H, f.X(s.whole), "f2", 'stroke-width="2.4"')]; });
  key(box, [["f1", "histories that fit the looks", "band"], ["f4", "mean rate × share of looks that saw it"], ["f2", "mean rate, all the time"]]); const out = quiet(box), go = () => { p.redraw(); const s = DATA.shown[k]; say(out, "The histories give ", [tons(s.tonnes[0])], ` (${num(s.tonnes[1], 0)} to ${num(s.tonnes[2], 0)}), ${tons(s.average)} on average. The two simple sums give ${tons(s.share)} and ${tons(s.whole)}.`); }; show();
}

// ---- all sources
function basin(box, alt) {
  const S = DATA.sources, B = DATA.basin, X = S.share.map((v) => lg(Math.max(v, 0.1))), Y = S.average.map((v) => lg(Math.max(v, 0.1))); let i = S.average.reduce((b, v, n) => (v > S.average[b] ? n : b), 0), f; const T = [[0, 1], [1, 10], [2, 100], [3, "1,000"]];
  const p = plot(box, alt, (W) => { const H = 330; f = frame(W, H, [-0.6, 3.1], [-1.05, 3.1], { yticks: [], left: 40, xticks: T, x: "mean rate × share of looks that saw it, tonnes", y: "mean of the histories, tonnes" }); return [H, f.s + T.map(([v, w]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end")).join("") + `<path d="M${f.X(-0.6)} ${f.Y(-0.6)}L${f.X(3.1)} ${f.Y(3.1)}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + X.map((x, n) => `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(Y[n]).toFixed(1)}" r="3" fill="var(--f1)" opacity="0.45"/>`).join("") + dot(f.X(X[i]), f.Y(Y[i]), "f1", 7)]; });
  key(box, [["f1", "a source", "dot"], ["ink", "dashed: both sums agree"]]); const out = quiet(box), go = () => { p.redraw(); const q = S.tonnes[i], m = S.average[i]; say(out, `A source seen by ${S.seen[i]} of ${S.looks[i]} looks: `, [tons(m, m < 10 ? 1 : 0)], ` (${num(q[1], q[1] < 10 ? 1 : 0)} to ${num(q[2], 0)}), simple sum ${tons(S.share[i], S.share[i] < 10 ? 1 : 0)}. All together ${count(B.chain[0])} t, against ${count(B.share)} t.`); };
  hover(p.svg, (x, y) => { i = X.reduce((b, v, n) => (Math.hypot(f.X(v) - x, f.Y(Y[n]) - y) < Math.hypot(f.X(X[b]) - x, f.Y(Y[b]) - y) ? n : b), 0); go(); }, () => {}); go();
}

// ---- the tests
function checks(box, alt) {
  let k = "made"; const pick = { made: () => ["chain", "share", "whole"].map((n) => DATA.made[n]), hidden: () => ["chain", "share", "whole"].map((n) => DATA.hidden[n].times) }, W3 = [["The histories", "f1"], ["Mean rate × share of looks", "f4"], ["Mean rate, all the time", "f2"]]; let p, out;
  const show = choose(box, [["made", "Made sources"], ["hidden", "Hidden flights"]], k, (v) => { k = v; go(); }), go = () => { if (!out) return; p.redraw(); const q = pick[k](); say(out, k === "made" ? "Made basins, whose total is known: the histories give " : "What the hidden flights should have read, over what they did read: the histories give ", [`${num(q[0][0], 2)} times`], ` the truth (${num(q[0][1], 2)} to ${num(q[0][2], 2)}).`); };
  show(); p = rows(box, alt, () => W3.map(([w, c], i) => [w, pick[k]()[i], c]), { low: 0, high: 3.2, ticks: [0, 1, 2, 3].map((v) => [v, v ? `× ${v}` : "0"]), words: "told over true", mark: () => 1 }); out = quiet(box); go();
}

// ---- looks that see nothing
function empty(box, alt) {
  let g = "day", h = DATA.gone[2], f; const words = { 0: "Never", 0.01: "1 % a day", 0.0333: "3 % a day", 0.1: "10 % a day" }, one = make("div", box, "say"); one.textContent = "A look every"; const a = choose(box, [["hour", "Hour"], ["day", "Day"], ["week", "Week"]], g, (v) => { g = v; go(); }), two = make("div", box, "say"); two.textContent = "Somebody repairs it"; const b = choose(box, DATA.gone.map((v) => [v, words[v]]), h, (v) => { h = v; go(); }); let n = 3, p, out;
  const at0 = () => DATA.empties[`${g} ${+h}`], go = () => { if (!out) return; p.redraw(); const [off, on, fixed] = at0()[n]; say(out, `After ${n} empty look${n === 1 ? "" : "s"}, one every ${g}: repaired `, [pc(fixed)], `, off for now ${pc(off)}, on but not seen ${pc(on)}.`); };
  p = plot(box, alt, (W) => { const H = 240, R = at0(), xs = range(0, R.length - 1, 1); f = frame(W, H, [0, R.length - 1], [0, 1], { yticks: [], left: 40, xticks: range(0, 10, 2).map((v) => [v, v]), x: "looks in a row that saw nothing", y: "chance" }); const px = xs.map(f.X), z = xs.map(() => f.Y(0)), s1 = R.map((q) => f.Y(q[1])), s2 = R.map((q) => f.Y(q[1] + q[0])), o = xs.map(() => f.Y(1)); return [H, f.s + [0, 0.5, 1].map((v) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, pc(v), "end")).join("") + fill(area(px, z, s1), "f1", 0.75) + fill(area(px, s1, s2), "f4", 0.55) + fill(area(px, s2, o), "f3", 0.6) + upright(f, H, f.X(n))]; });
  key(box, [["f3", "repaired", "band"], ["f4", "off for now", "band"], ["f1", "on, and not seen", "band"]]); out = quiet(box); hover(p.svg, (x) => { n = clamp(Math.round(f.back(x)), 0, 10); go(); }, () => {}); arrows(p.svg, (d) => { n = clamp(n + d, 0, 10); go(); }); a(); b();
}

const FIGURES = { looks, tonnes, basin, checks, empty };
