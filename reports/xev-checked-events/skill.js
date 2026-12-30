// ---- warnings of wet days: hits f4, false alarms f1, misses f2, the rain in ink
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], FIRSTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"';
const WHO = { season: "Season", rain: "Rain before", lows: "Yesterday's low", seen: "Today's low" }, HUE = { season: "f1", rain: "f3", lows: "f4", seen: "f2" }, RULE = { day: "Day by day", near: "Spells, one day off is fine", first: "The first day" };
const rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const runs = (days) => { const out = []; days.forEach((v, i) => { if (v && !days[i - 1]) out.push([i, i]); if (v) out[out.length - 1][1] = i; }); return out; };
// what each rule makes of the warnings: for each day "hit", "false", "miss" or nothing, and the counts
function judge(rule, warned, wet) {
  const n = wet.length, sign = new Array(n).fill(""); let hits = 0, wrong = 0, missed = 0; const W = runs(warned), S = runs(wet);
  if (rule === "near") { let j = 0; const good = new Set(), took = new Set(); W.forEach(([a, b], i) => { while (j < S.length && S[j][1] < a - 1) j++; if (j < S.length && S[j][0] <= b + 1) { good.add(i); took.add(j); j++; } }); W.forEach(([a, b], i) => { for (let d = a; d <= b; d++) sign[d] = good.has(i) ? "hit" : "false"; }); S.forEach(([a, b], k) => { if (!took.has(k)) for (let d = a; d <= b; d++) if (!warned[d]) sign[d] = "miss"; }); hits = good.size; wrong = W.length - hits; missed = S.length - took.size; }
  else for (let d = 0; d < n; d++) { const event = rule === "day" ? wet[d] : wet[d] && !wet[d - 1]; if (rule === "first" && wet[d] && !event) continue; if (warned[d] && event) { sign[d] = "hit"; hits++; } else if (warned[d]) { sign[d] = "false"; wrong++; } else if (event) { sign[d] = "miss"; missed++; } }
  return { sign, hits, wrong, missed };
}
const SIGN = { hit: "f4", false: "f1", miss: "f2" }, LEGEND = [["f4", "hit", "band"], ["f1", "false alarm", "band"], ["f2", "miss", "band"]], one = (n, w) => `${num(n, 0)} ${w}${n === 1 ? "" : w.endsWith("s") ? "es" : "s"}`;
const verdict = (out, j) => say(out, [one(j.hits, "hit")], `, ${one(j.missed, "miss")}, ${one(j.wrong, "false alarm")}. `, j.hits + j.missed ? `${pct(j.hits / (j.hits + j.missed))} of what came was warned` : "", j.hits + j.wrong ? `, and ${pct(j.hits / (j.hits + j.wrong))} of the warnings were right.` : ".");

// ---- one autumn, a day a column
function days(box, alt) {
  let k = 0, who = "rain", rule = "day", show = false; const A = choose(box, DATA.seasons.map((s, i) => [i, s.name]), 0, (i) => { k = i; if (show) go(); }), B = choose(box, Object.entries(WHO), who, (w) => { who = w; if (show) go(); }), C = choose(box, Object.entries(RULE), rule, (r) => { rule = r; if (show) go(); }); let j;
  const p = plot(box, alt, (W) => {
    const s0 = DATA.seasons[k], n = s0.rain.length, H = 226, X = (d) => 4 + (d / n) * (W - 8), w = Math.max(1.6, (W - 8) / n - 0.8), base = 130, top = 14, Y = (v) => base - (Math.min(v, 100) / 100) * (base - top); let s = text(0, 10, "rain, mm a day", "start") + `<line x1="4" x2="${W - 4}" y1="${Y(DATA.wet).toFixed(1)}" y2="${Y(DATA.wet).toFixed(1)}" stroke="var(--muted)" ${dashed}/>`;
    s0.rain.forEach((v, d) => { if (v > 0) s += `<rect x="${X(d).toFixed(1)}" width="${w.toFixed(1)}" y="${Y(v).toFixed(1)}" height="${(base - Y(v)).toFixed(1)}" fill="var(--${v >= DATA.wet ? "ink" : "muted"})" opacity="${v >= DATA.wet ? 1 : 0.5}"/>`; }); s += line(`M4 ${base}H${W - 4}`, "muted", 1) + text(0, 160, "warnings", "start");
    [...s0.warned[who]].forEach((c, d) => { const q = j.sign[d]; if (c === "1") s += `<rect x="${X(d).toFixed(1)}" width="${w.toFixed(1)}" y="168" height="24" fill="var(--${q ? SIGN[q] : "muted"})" opacity="${q ? 1 : 0.5}"/>`; else if (q === "miss") s += `<rect x="${X(d).toFixed(1)}" width="${w.toFixed(1)}" y="184" height="8" fill="var(--f2)"/>`; }); s += line(`M4 192H${W - 4}`, "muted", 1); FIRSTS.forEach((d, m) => { const q = d - s0.first; if (q >= 0 && q < n) s += line(`M${X(q).toFixed(1)} 192v5`, "muted", 1) + text(X(q) + 4, 210, MONTH[m], "start"); }); return [H, s];
  });
  key(box, [...LEGEND, ["muted", "doesn't count", "band"]]); const out = quiet(box), go = () => { const s0 = DATA.seasons[k]; j = judge(rule, [...s0.warned[who]].map((c) => c === "1"), s0.rain.map((v) => v >= DATA.wet)); p.redraw(); verdict(out, j); }; j = { sign: [] }; show = true; A(); B(); C();
}

// ---- be the forecaster: touch a day to warn or not
function play(box, alt) {
  const n = DATA.toy.days, wet = Array.from({ length: n }, (_, d) => DATA.toy.wet.includes(d)); let warned = wet.map((_, d) => !!wet[d - 1]), C = 1;
  const p = plot(box, alt, (W) => { const w = Math.min(34, W / n), H = 96; C = w; let s = text(0, 10, "it rained", "start") + text(0, 62, "you warned", "start"); for (let d = 0; d < n; d++) { const x = d * w + 1; s += `<rect x="${x.toFixed(1)}" y="16" width="${(w - 2).toFixed(1)}" height="26" fill="${wet[d] ? "var(--ink)" : "none"}" stroke="var(--rule)"/><rect x="${x.toFixed(1)}" y="68" width="${(w - 2).toFixed(1)}" height="26" fill="${warned[d] ? "var(--f4)" : "none"}" stroke="var(--muted)"/>`; } return [H, s]; });
  const tools = make("div", box, "tools"); for (const [w, f] of [["The day after", (d) => !!wet[d - 1]], ["All the time", () => true], ["Perfect", (d) => wet[d]], ["Clear", () => false]]) make("button", tools, "", w).onclick = () => { warned = wet.map((_, d) => f(d)); go(); };
  const table = make("div", box); const go = () => { p.redraw(); table.replaceChildren(); const t = make("table", table), head = make("tr", make("thead", t)); for (const w of ["Counted", "Hit", "Right"]) make("th", head, "", w).style.cssText = "text-align:left;padding:2px 14px 2px 0"; const body = make("tbody", t); for (const [r, w] of Object.entries(RULE)) { const j = judge(r, warned, wet), tr = make("tr", body); for (const c of [w, `${j.hits} of ${j.hits + j.missed}`, j.hits + j.wrong ? `${j.hits} of ${j.hits + j.wrong}` : "—"]) make("td", tr, "", c).style.padding = "2px 14px 2px 0"; } };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const r = p.svg.getBoundingClientRect(), d = Math.floor((e.clientX - r.left) / C); if (d >= 0 && d < n) { warned[d] = !warned[d]; go(); } }); go();
}

// ---- the same warnings by three rules: what share of the events is hit, what share of the warnings is right
const LONG = { day: "Day by day", near: "One day off is fine", first: "The first day", ready: "First day, own threshold" };
function rules(box, alt) {
  let rule = "day", show = false; const pick = choose(box, Object.entries(LONG), rule, (r) => { rule = r; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = Math.min(380, W), f = frame(W, H, [0, 1.02], [0, 1.02], { yticks: [], left: 34, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]), x: "warnings that were right, %", y: "events that were warned, %" }); let s = f.s + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]));
    for (const c of [0.05, 0.1, 0.2, 0.4, 0.7]) { const xs = range(0, 200, 1).map((i) => c + ((1 - c) * i) / 200), ys = xs.map((x) => 1 / (1 / c + 1 - 1 / x)); s += line(path(xs.map(f.X), ys.map(f.Y)), "muted", 1, `opacity="0.5" ${dashed}`) + text(f.X(1) - 2, f.Y(ys[200]) - 4, pct(c), "end"); }
    for (const k of Object.keys(WHO)) { const [y, x] = DATA.rules[rule][k]; s += dot(f.X(x), f.Y(y), HUE[k], 7); } return [H, s];
  });
  key(box, Object.keys(WHO).map((k) => [HUE[k], WHO[k], "dot"])); const out = quiet(box), go = () => { p.redraw(); const [h, r] = DATA.rules[rule].rain; say(out, "The rain before warns of ", [pct(h, h < 0.1 ? 1 : 0)], ` of the events, and ${pct(r, r < 0.1 ? 1 : 0)} of its warnings are right.`); }; show = true; pick();
}

// ---- what a warning is worth, by the cost of acting on it
function worth(box, alt) {
  let how = "own", show = false, R = DATA.ratios; const pick = choose(box, [["own", "Each user has a threshold"], ["fixed", `Everybody gets the same ${DATA.usual} days`]], how, (h) => { how = h; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 300, ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], f = frame(W, H, [Math.log(R[0]), Math.log(R[R.length - 1])], [-0.2, 0.4], { yticks: [], left: 40, xticks: ticks.map((v) => [Math.log(v), num(100 * v, 0)]), x: "cost of acting, % of the loss that it saves", y: "saved, % of what a perfect forecast saves" }), xs = R.map((r) => f.X(Math.log(r))); let s = f.s + rows(f, W, [-0.2, 0, 0.2, 0.4].map((v) => [v, num(100 * v, 0)])); for (const k of Object.keys(WHO)) { let d = "", on = false; DATA[how === "own" ? "worth" : "fixed"][k].forEach((v, i) => { if (v < -0.2) { on = false; return; } d += `${on ? "L" : "M"}${xs[i].toFixed(1)},${f.Y(Math.min(v, 0.4)).toFixed(1)}`; on = true; }); s += line(d, HUE[k], 2.4); } return [H, s]; });
  key(box, Object.keys(WHO).map((k) => [HUE[k], WHO[k]])); const out = quiet(box), go = () => { p.redraw(); const D = DATA[how === "own" ? "worth" : "fixed"].lows, best = D.indexOf(Math.max(...D)); say(out, "With yesterday's low you save at most ", [pct(D[best])], `, when acting costs ${pct(R[best])} of the loss. ${how === "own" ? "" : "To others the same warnings do harm: they're below zero."}`); }; show = true; pick();
}

const FIGURES = { days, play, rules, worth };
