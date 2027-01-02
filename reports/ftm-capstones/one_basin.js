// ---- tutorial 35.3: one square of 40 km, everything that looked at it, and one total
const D = DATA, th = (v) => `${num(v, v < 9.95 ? 1 : 0)} t/h`, WIDE = 38, HIGH = 39;
const WHO = { plane: "the plane", tanager: "Tanager-1", methanesat: "MethaneSAT", tropomi: "TROPOMI", teams: "teams at small sites" };
const plain = (v) => num(v, v < 9.95 ? 1 : 0);
const first = (s) => s[0].toUpperCase() + s.slice(1), colourOf = (r) => (r.parts[1] === 0 ? "f1" : r.parts[0] === 0 ? "f3" : "f4");
const label = (x, y, s) => text(x, y, s, "start", "ink").replace("<text", `<text style="paint-order: stroke; stroke: var(--paper); stroke-width: 4px"`);
const SIGHT = [["f1", "sees large leaks", "dot"], ["f4", "sees everything, or nearly", "dot"], ["f3", "sees small sites", "dot"]];
// rows on one scale: a name above, a range and a dot, and a tap picks the row
function ranges(box, alt, names, [x0, x1], ticks, xlab, drawn, high = 38) {
  let i = 0, f; const act = { pick: () => {} };
  const p = plot(box, alt, (W) => { const H = names().length * high + 40; f = (v) => 10 + ((lg(clamp(v, x0, x1)) - lg(x0)) / (lg(x1) - lg(x0))) * (W - 24); return [H, ticks.map((v) => `<line x1="${f(v)}" x2="${f(v)}" y1="2" y2="${H - 36}" stroke="var(--rule)"/>` + text(f(v), H - 21, short(v))).join("") + text(W / 2, H - 4, xlab) + names().map((n, k) => { const y = 2 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + label(8, y + 14, n) + drawn(k, f, y + 25, k === i); }).join("")]; });
  const go = (k) => { i = clamp(k, 0, names().length - 1); p.redraw(); act.pick(i); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const q = p.svg.getBoundingClientRect(), k = Math.floor((e.clientY - q.top - 2) / high); if (k >= 0 && k < names().length) go(k); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => go(i + d));
  return { go, act, here: () => i };
}
const stroke = (f, a, b, y, c, w = 8, o = 0.35) => `<line x1="${f(a)}" x2="${f(b)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="${w}" opacity="${o}"/>`;

// the square itself: leaks, sites, or the map of an area mapper
function square(box, alt) {
  const tools = make("div", box, "tools"); let mode = 0, i = D.leaks.reduce((b, l, k) => (l[2] > D.leaks[b][2] ? k : b), 0), f; const top = Math.max(...D.squares.map((s) => s[2]));
  const order = D.leaks.map((_, k) => k).sort((a, b) => D.leaks[b][2] - D.leaks[a][2]);
  const p = plot(box, alt, (W) => { const s = W / WIDE, H = s * HIGH; f = { X: (v) => v * s, Y: (v) => H - v * s, back: (x, y) => [x / s, (H - y) / s] }; const wells = D.sites.map((q) => `<circle cx="${f.X(q[0]).toFixed(1)}" cy="${f.Y(q[1]).toFixed(1)}" r="1.4" fill="var(--${mode === 1 ? "f3" : "muted"})" opacity="${mode === 1 ? 0.9 : 0.4}"/>`).join("");
    const bar = `<line x1="${W - 12 - 10 * s}" x2="${W - 12}" y1="${H - 12}" y2="${H - 12}" stroke="var(--ink)" stroke-width="2"/>` + label(W - 12 - 10 * s, H - 18, "10 km");
    if (mode === 2) return [H, D.squares.map((q) => `<rect x="${f.X(q[0] - 2.35)}" y="${f.Y(q[1] + 2.78)}" width="${4.7 * s}" height="${5.56 * s}" fill="var(--f4)" opacity="${clamp(q[2] / top, 0, 1) * 0.85}"/>`).join("") + wells + bar];
    return [H, `<rect width="${W}" height="${H}" fill="var(--panel)" opacity="0.5"/>` + wells + (mode === 0 ? order.map((k) => { const l = D.leaks[k]; return `<circle cx="${f.X(l[0])}" cy="${f.Y(l[1])}" r="${1.2 + Math.sqrt(l[2]) / 6}" fill="var(--f1)" opacity="${k === i ? 1 : 0.45}" stroke="var(--${k === i ? "ink" : "paper"})" stroke-width="${k === i ? 2 : 0.6}"/>`; }).join("") : D.stations.map((q) => `<rect x="${f.X(q[0]) - 4}" y="${f.Y(q[1]) - 4}" width="8" height="8" fill="var(--ink)" stroke="var(--paper)"/>`).join("")) + bar]; });
  const legend = make("div", box), out = quiet(box), go = () => { p.redraw(); legend.innerHTML = ""; if (mode === 0) { key(legend, [["f1", "a plume of the plane, spring 2024: larger is more gas", "dot"], ["muted", "sites", "dot"]]); const l = D.leaks[i], far = Math.min(...D.sites.map((q) => Math.hypot(q[0] - l[0], q[1] - l[1]))); say(out, "This one lets out ", [kgh(l[2])], `, and the nearest site is ${far < 1 ? `${num(10 * Math.round(far * 100), 0)} m` : `${num(far, 1)} km`} away. ${count(D.leaks.length)} plumes of more than 100 kg/h in 13 days of flying.`); } else if (mode === 1) { key(legend, [["f3", "a site with wells", "dot"], ["ink", "a compressor station or gas plant", "dot"]]); say(out, [count(D.sites.length)], ` sites and ${D.stations.length} stations and plants.`); } else { key(legend, [["f4", "darker is more gas", "band"], ["muted", "sites", "dot"]]); say(out, `MethaneSAT's map, the mean of six pictures. It adds up to `, [th(D.rows.find((r) => r.name === "MethaneSAT").value)], " in the whole square."); } };
  p.svg.addEventListener("pointerdown", (e) => { const [x, y] = f.back(...at(p.svg, e)); i = D.leaks.reduce((b, l, k) => (Math.hypot(l[0] - x, l[1] - y) < Math.hypot(D.leaks[b][0] - x, D.leaks[b][1] - y) ? k : b), 0); go(); }); p.svg.style.touchAction = "pan-y"; pick(tools, ["large leaks", "sites", "MethaneSAT"], 0, (k) => { mode = k; go(); });
}

// what each of them says, with its own error and with all of them
function readings(box, alt) {
  const R = D.rows, tools = make("div", box, "tools"); let all = 0; const s = D.answer.spread[1], width = (r, whole) => 1.645 * Math.hypot(r.chance, whole ? r.own : 0, whole ? r.alike : 0, whole ? s * r.season : 0), sides = (r, w) => [r.value * Math.exp(-width(r, w)), r.value * Math.exp(width(r, w))];
  const t = ranges(box, alt, () => R.map((r) => first(r.name)), [1, 100], [1, 3, 10, 30, 100], "t/h", (k, f, y, on) => { const r = R[k], c = colourOf(r); return (all ? stroke(f, ...sides(r, true), y, c, 8, 0.25) : "") + stroke(f, ...sides(r, false), y, c, 4, 0.9) + dot(f(r.value), y, c, on ? 6.5 : 4.5); });
  key(box, SIGHT); const out = quiet(box); t.act.pick = (k) => { const r = R[k], [a, b] = sides(r, all); say(out, `${first(r.name)}: `, [th(r.value)], `, 90 % between ${plain(a)} and ${plain(b)} ${all ? "with everything that it may have wrong" : "if only chance counts"}.`); };
  pick(tools, ["chance alone", "all its errors"], 0, (k) => { all = k; t.go(t.here()); });
}

// the joint answer for any choice of instruments
function believe(box, alt) {
  const tools = make("div", box, "tools"), on = D.makers.map(() => true), now = () => D.sets.find((s) => D.makers.every((m, k) => s.makers.includes(m) === on[k])), KIND = [["total", "the whole square", "f4"], ["large", "large leaks", "f1"], ["small", "small sites", "f3"]];
  const keys = D.makers.map((m, k) => { const b = button(tools, WHO[m], () => { on[k] = !on[k]; if (!on.some((v) => v)) on[k] = true; go(); }); return b; }); let t;
  t = ranges(box, alt, () => KIND.map((v) => v[1]), [0.5, 160], [1, 3, 10, 30, 100], "t/h", (k, f, y, here) => { const [n, , c] = KIND[k], v = now()[n], w = D.answer[n]; return stroke(f, v[0], v[2], y, c, 8, 0.35) + dot(f(v[1]), y, c, here ? 7 : 5) + `<line x1="${f(w[1])}" x2="${f(w[1])}" y1="${y - 8}" y2="${y + 8}" stroke="var(--ink)" stroke-width="2"/>`; }, 46);
  key(box, [["ink", "with all five"]]); const out = quiet(box), go = () => { keys.forEach((b, k) => b.setAttribute("aria-pressed", on[k])); t.go(t.here()); }; t.act.pick = (k) => { const v = now()[KIND[k][0]], n = on.filter((q) => q).length; say(out, `${n === 5 ? "All five" : D.makers.filter((_, q) => on[q]).map((m) => WHO[m]).join(", ").replace(/^./, (c) => c.toUpperCase())}: ${KIND[k][1]} `, [th(v[1])], `, 90 % between ${plain(v[0])} and ${plain(v[2])}.`); }; go();
}

// how long the bar is without a link, and after the next campaign
function links(box, alt) {
  const SETS = [[D.links, { nothing: "as it is", looks: "no chance in the looks", alike: "we know which sites ours are like", seasons: "no seasons", plane: "a perfect plane", tanager: "a perfect Tanager-1", methanesat: "a perfect MethaneSAT", tropomi: "a perfect TROPOMI", teams: "perfect teams on the ground" }], [D.plans, { nothing: "as it is", together: "four more flights, all in one season", seasons: "four more flights, a season each", curve: "a meter for the plane", teams: "many more small sites on foot" }]], tools = make("div", box, "tools"); let j = 0, i = 0, top = 0.72; const high = 40, rowsNow = () => Object.entries(SETS[j][1]).map(([k, w]) => [w, SETS[j][0][k]]);
  const p = plot(box, alt, (W) => { const R = rowsNow(), H = R.length * high + 8; return [H, R.map(([w, v], k) => { const y = 2 + k * high, x = (v / top) * (W - 70); return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 14, w, "start", "ink") + `<rect x="8" y="${y + 20}" width="${x}" height="12" fill="var(--${k ? "f1" : "f4"})" opacity="0.8"/>` + text(x + 14, y + 31, `× ${num(Math.exp(v), 2)}`, "start", "ink"); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const R = rowsNow(), [w, v] = R[i]; say(out, `${first(w)}: the upper end of the bar is `, [`${num(Math.exp(v), 2)} times`], ` the lower one${i ? `, where it was ${num(Math.exp(R[0][1]), 2)}` : ""}.`); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const q = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - q.top - 2) / high), 0, rowsNow().length - 1); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, rowsNow().length - 1); go(); }); pick(tools, ["make a link perfect", "the next campaign"], 0, (k) => { j = k; i = 0; go(); });
}

// each reading as all the others foretell it
function hidden(box, alt) {
  const R = D.rows, ok = (k) => D.hidden[k].rank > 0.05 && D.hidden[k].rank < 0.95;
  const t = ranges(box, alt, () => R.map((r) => first(r.name)), [0.15, 100], [0.3, 1, 3, 10, 30, 100], "t/h", (k, f, y, on) => stroke(f, D.hidden[k].made[0], D.hidden[k].made[2], y, "f4", 8, 0.3) + dot(f(R[k].value), y, ok(k) ? "ink" : "f2", on ? 6.5 : 4.5));
  key(box, [["f4", "what the others foretell, 90 %", "band"], ["ink", "what it read", "dot"], ["f2", "outside", "dot"]]); const out = quiet(box); t.act.pick = (k) => { const h = D.hidden[k]; say(out, `${first(R[k].name)} should read ${plain(h.made[0])} to ${plain(h.made[2])}, and it read `, [plain(R[k].value)], "."); }; t.go(7);
}

// made squares whose truth is known
function exam(box, alt) {
  const SET = [["all", "all five"], ["bare", "all five, at their word"], ["points", "without the maps"], ["wide", "the two maps alone"]], T = D.worlds.slice().sort((a, b) => a.truth - b.truth), tools = make("div", box, "tools"); let j = 0, i = 48, f; const of = (t) => t[SET[j][0]], ok = (t) => t.truth > of(t)[0] && t.truth < of(t)[2];
  const p = plot(box, alt, (W) => { const H = 300, lo = lg(0.3), hi = lg(3.3); f = frame(W, H, [-1, T.length], [lo, hi], { yticks: [], left: 40, xticks: [], x: "96 made squares, the smallest total first", y: "our answer over the truth" }); return [H, f.s + rules(f, W, [[0.33, "⅓"], [0.5, "½"], [1, "1"], [2, "2"], [3, "3"]].map(([v, w]) => [lg(v), w])) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)"/>` + T.map((t, k) => { const c = ok(t) ? "f4" : "f2", y = (v) => f.Y(clamp(lg(v / t.truth), lo, hi)); return `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${y(of(t)[0])}" y2="${y(of(t)[2])}" stroke="var(--${c})" stroke-width="${k === i ? 5 : 2}" opacity="${k === i ? 1 : 0.6}"/>` + dot(f.X(k), y(of(t)[1]), c, k === i ? 5 : 1.8); }).join("")]; });
  key(box, [["f4", "a 90 % bar that holds the truth"], ["f2", "one that misses it"]]); const out = quiet(box), go = () => { p.redraw(); const t = T[i]; say(out, `This square lets out ${th(t.truth)}. The answer: `, [th(of(t)[1])], `, ${plain(of(t)[0])} to ${plain(of(t)[2])}. Of the 96 bars, `, [pc(D.holds[SET[j][0]][2], 0)], " hold."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, T.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, T.length - 1); go(); }); pick(tools, SET.map((s) => s[1]), 0, (k) => { j = k; go(); });
}

const FIGURES = { square, readings, believe, links, hidden, exam };
