// ---- the quakes so far, on the map
function quakes(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Until", 9.1, DATA.days, 0.1, 76.2, (v) => hourWords(v));
  const p = country(box, alt, (m) => { let old = "", fresh = ""; for (let i = 0; i < NQ && Q.t[i] <= s.value; i++) { const new_ = s.value - Q.t[i] < 7, c = circle(m.X(Q.x[i]), m.Y(Q.y[i]), radius(Q.m[i]), new_ ? "f1" : "f4", new_ ? 0.75 : 0.35); if (new_) fresh += c; else old += c; } return old + fresh; });
  key(box, [["f1", "the last seven days", "dot"], ["f4", "before", "dot"]]); const out = quiet(box);
  s.input.oninput = () => { s.put(); p.redraw(); const n = Q.t.filter((t) => t <= s.value).length, k = Q.t.filter((t) => t <= s.value && s.value - t < 7).length; say(out, [count(n)], ` quakes of magnitude 3 or more so far, ${count(k)} of them in the last seven days.`); }; s.input.oninput();
}

// ---- the children of one quake
const E = DATA.etas, cloudSize = (m) => E.near * Math.exp((E.grow * (m - 3)) / 2), kids = (m) => E.children * Math.exp(E.by_size * (m - 3)), comeBy = (d) => 1 - (1 + d / E.soon) ** -E.fade;
function children(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Magnitude", 3, 6.5, 0.1, 5.5, (v) => num(v)), b = slider(tools, "After", -2, 2.56, 0.02, 0, (v) => { const d = 10 ** v; return d < 1 ? `${num(d * 24, d < 0.1 ? 1 : 0)} hours` : `${num(d, d < 10 ? 1 : 0)} days`; }); let seed = 1; button(tools, "Another one", () => { seed++; go(); });
  let now = []; const p = country(box, alt, (m) => now.map(([x, y, t]) => circle(m.X(x), m.Y(y), 2.2, "f4", 0.75)).join("") + circle(m.X(0), m.Y(0), radius(a.value), "f1", 0.9), false), out = quiet(box);
  const go = () => { const u = uniform(seed * 7919 + 13), n = kids(a.value), size = cloudSize(a.value), day = 10 ** b.value; now = []; let total = -Math.log(1 - u()); while (total < n) { const t = E.soon * ((1 - u()) ** (-1 / E.fade) - 1), r = size * Math.sqrt((1 - u()) ** (-1 / E.far) - 1), w = 2 * Math.PI * u(); if (t < day) now.push([r * Math.sin(w), r * Math.cos(w), t]); total -= Math.log(1 - u()); } a.put(); b.put(); p.redraw(); const half = size * Math.sqrt(0.5 ** (-1 / E.far) - 1); say(out, "On average ", [num(n * comeBy(day), n * comeBy(day) < 10 ? 1 : 0)], " children by then. Half of them are within ", [`${num(half, 1)} km`], "."); };
  a.input.oninput = b.input.oninput = go; go();
}

// ---- what each step of the ladder gains on the hidden months
const STEPS = [["constant", "even and constant"], ["library", "exponential, normal cloud"], ["omori", "+ Omori's long memory"], ["cloud", "+ a cloud with a long tail"], ["sizes", "+ more children by size"], ["etas", "+ a wider cloud by size"]];
function ladder(box, alt) {
  const p = plot(box, alt, (W) => { const H = 46 * STEPS.length + 44, f = frame(W, H, [0, 5.6], [0, 1], { yticks: [], left: 8, top: 8, xticks: [0, 1, 2, 3, 4, 5].map((v) => [v, v]), x: "gain on the hidden quakes, nats a quake", y: " " }); let s = f.s; STEPS.forEach(([k, w], i) => { const y = 14 + 46 * i, g = k === "constant" ? [0, 0] : DATA.ladder[k]; s += text(f.L, y + 6, w, "start", "ink") + `<rect x="${f.X(0)}" y="${y + 11}" width="${f.X(g[0]) - f.X(0)}" height="16" fill="var(--f4)"/><rect x="${f.X(g[0])}" y="${y + 11}" width="${f.X(g[1]) - f.X(0)}" height="16" fill="var(--f1)"/>` + text(f.X(g[0] + g[1]) + 6, y + 24, num(g[0] + g[1], 2), "start", "ink"); }); return [H, s]; });
  key(box, [["f4", "from knowing when", "band"], ["f1", "from knowing where", "band"]]).querySelectorAll("span").forEach((e) => e.style.setProperty("--o", "1"));
}

// ---- the family of each strong quake
function family(box, alt) {
  let k = DATA.first, show = false; const F = DATA.families, pick = choose(box, F.map((q, i) => [i, `${dayWords(q.day)} · ${num(q.magnitude)}`]), k, (i) => { k = i; if (show) go(); });
  const p = country(box, alt, (m) => { const q = F[k]; let s = "", top = ""; for (let i = 0; i < NQ; i++) { const c = q.share[i] / 100; if (i === q.quake) continue; if (c > 0.05) top += circle(m.X(Q.x[i]), m.Y(Q.y[i]), radius(Q.m[i]) + 0.4, "f4", 0.2 + 0.8 * c); else s += circle(m.X(Q.x[i]), m.Y(Q.y[i]), 1, "muted", 0.3); } q.parents.forEach(([j, c]) => { if (c > 0.05) top += `<path d="M${m.X(Q.x[j]).toFixed(1)} ${m.Y(Q.y[j]).toFixed(1)}L${m.X(Q.x[q.quake]).toFixed(1)} ${m.Y(Q.y[q.quake]).toFixed(1)}" stroke="var(--f3)" stroke-width="${(1 + 3 * c).toFixed(1)}"/>` + circle(m.X(Q.x[j]), m.Y(Q.y[j]), radius(Q.m[j]) + 1.5, "f3", 0.95); }); return s + top + circle(m.X(Q.x[q.quake]), m.Y(Q.y[q.quake]), radius(q.magnitude), "f1", 0.85); });
  key(box, [["f1", "the quake", "dot"], ["f4", "its likely children", "dot"], ["f3", "its likely parents", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const q = F[k], [j, c] = q.parents[0]; say(out, [num(q.children, 0)], " of the quakes of the year were its children. ", ...(q.alone > 0.5 ? ["It came by itself: nothing was there before it."] : ["Its likeliest parent is a quake of magnitude ", [num(Q.m[j])], ` on ${hourWords(Q.t[j])} (${pct(c)}).`])); }; show = true; pick();
}

// ---- the next seven days, from a fit to the days before
function week(box, alt) {
  let k = 2, came = false, show = false; const M = DATA.moments, one = choose(box, M.map((q, i) => [i, hourWords(q.day)]), k, (i) => { k = i; if (show) go(); }), two_ = choose(box, [["no", "The forecast"], ["yes", "and what came"]], "no", (v) => { came = v === "yes"; if (show) go(); });
  const p = country(box, alt, (m) => tiles(m, M[k].map, (v) => ["f4", v < 0.02 ? 0 : (Math.log10(v) + 2) / 4]) + (came ? M[k].quakes.map(([x, y], i) => circle(m.X(x), m.Y(y), radius(M[k].sizes[i]), "f1", 0.7)).join("") : ""));
  key(box, [["f4", "expected in each cell, darker is more (log scale)", "band"], ["f1", "the quakes that came", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); const q = M[k], [a, b, c] = q.range; say(out, "Forecast: ", [`${count(a)} to ${c < DATA.most ? "" : "more than "}${count(c)} quakes`], `, and a chance of ${chance(q.strong[1])} for one of magnitude 5 or more. `, q.ran_away ? `${pct(q.ran_away / DATA.futures)} of the draws ran away and are not on the map. ` : "", ...(came ? [[count(q.came)], ` came, ${q.strong_came[1] ? "at least one of them that strong" : "none of them that strong"}.`] : ["Nothing after this hour was used."])); }; show = true; one(); two_();
}

// ---- every week of the hidden months
function weeks(box, alt) {
  let spot = null, f; const D = DATA.weeks, L = (v) => Math.log10(v + 1), p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [58, 366], [0, 2.75], { yticks: [], left: 40, xticks: everyMonths(2).filter(([v]) => v > 62), x: "start of the week, 2016 to 2017", y: "quakes in the week" }); const w = Math.max(3, (f.X(7) - f.X(0)) * 0.62); return [H, f.s + rows(f, W, [0, 3, 10, 30, 100, 300].map((v) => [L(v), v])) + D.map((q) => `<rect x="${(f.X(q[0] + 3.5) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(L(q[3])).toFixed(1)}" height="${(f.Y(L(q[1])) - f.Y(L(q[3]))).toFixed(1)}" fill="var(--f4)" opacity="0.3"/>`).join("") + D.map((q, i) => dot(f.X(q[0] + 3.5), f.Y(L(q[4])), q[4] < q[1] || q[4] > q[3] ? "f1" : "ink", i === spot ? 5.5 : 3.4)).join("")]; });
  key(box, [["f4", "forecast, 90 % range", "band"], ["ink", "came", "dot"], ["f1", "came, outside the range", "dot"]]); const out = quiet(box), go = () => { p.redraw(); if (spot === null) return say(out, [`${DATA.inside} of ${D.length}`], " weeks are inside the range. Touch one."); const q = D[spot]; say(out, `From ${dayWords(q[0])}: forecast ${count(q[1])} to ${count(q[3])}, `, [count(q[4])], " came."); };
  hover(p.svg, (x) => { const d = f.back(x) - 3.5; spot = D.reduce((b, q, i) => (Math.abs(q[0] - d) < Math.abs(D[b][0] - d) ? i : b), 0); go(); }, () => { spot = null; go(); }); go();
}

const FIGURES = { quakes, children, ladder, family, week, weeks };
