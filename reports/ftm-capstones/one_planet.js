// ---- tutorial 35.4: one planet, one year, and every version of its budget
const V = D.versions, F = Object.keys(D.factors), B = D.budget, LAST = B.length - 1, WHOLE = B[LAST], PART = maps(D.map).at(0);
const FACTOR = { maps: "maps", satellite: "satellite", oh: "OH", crowd: "trust in the satellite", spread: "trust in the maps" };
const LEVEL = { maps: { ours: "chapter 33's", others: "other groups'" }, satellite: { blended: "corrected", operational: "as it comes" }, oh: { 0.01: "known", 2: "known to 2 %", 5: "known to 5 %" }, crowd: { 10: "high", 40: "middle", 160: "low" }, spread: { 0.5: "high", 1: "middle", 2: "low" } };
const nameOf = (f, v) => LEVEL[f][v], mean = (v) => v.reduce((a, b) => a + b, 0) / v.length, tone = ["f1", "f4", "f2"];

const burn = (k) => (D.oh[k] < 0.05 ? "OH stays as it is." : `OH comes out ${num(D.oh[k], 0)} % weaker${D.allowed[k] ? "" : ", too much for another gas"}.`);

// each version's sum over the world, coloured by one of its choices
function versions(box, alt) {
  const tools = make("div", box, "tools"); let j = 2, i = D.own, f; const order = V.map((_, k) => k).sort((a, b) => WHOLE.found[a] - WHOLE.found[b]), at = []; order.forEach((k, r) => (at[k] = r));
  const levels = () => D.factors[F[j]], col = (k) => tone[levels().indexOf(V[k][j])];
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [-2, V.length + 1], [390, 640], { yticks: [], left: 40, xticks: [], x: "108 versions, the smallest sum first", y: "Tg in 2019" }); return [H, f.s + rules(f, W, [400, 450, 500, 550, 600].map((v) => [v, String(v)])) + V.map((_, k) => `<line x1="${f.X(at[k])}" x2="${f.X(at[k])}" y1="${f.Y(WHOLE.found[k] - 1.645 * WHOLE.sd[k])}" y2="${f.Y(WHOLE.found[k] + 1.645 * WHOLE.sd[k])}" stroke="var(--${col(k)})" stroke-width="${k === i ? 5 : 2}" opacity="${k === i ? 1 : 0.55}"/>` + dot(f.X(at[k]), f.Y(WHOLE.found[k]), col(k), k === i ? 6 : 2.2) + (D.allowed[k] ? "" : `<line x1="${f.X(at[k])}" x2="${f.X(at[k])}" y1="${f.Y(392)}" y2="${f.Y(401)}" stroke="var(--ink)" stroke-width="2"/>`)).join("")]; });
  const legend = make("div", box), out = quiet(box), go = () => { legend.innerHTML = ""; key(legend, levels().map((v, k) => [tone[k], `${FACTOR[F[j]]}: ${nameOf(F[j], v)}`, "dot"]).concat([["ink", "ruled out by another gas"]])); p.redraw(); say(out, `${V[i].map((v, q) => `${FACTOR[F[q]]} ${nameOf(F[q], v)}`).join(", ")}: `, [tg(WHOLE.found[i])], `, 90 % between ${num(WHOLE.found[i] - 1.645 * WHOLE.sd[i], 0)} and ${num(WHOLE.found[i] + 1.645 * WHOLE.sd[i], 0)}. ${burn(i)}`); };
  hover(p.svg, (x) => { i = order[clamp(Math.round(f.back(x)), 0, V.length - 1)]; go(); }, () => {}); arrows(p.svg, (d) => { i = order[clamp(at[i] + d, 0, V.length - 1)]; go(); });
  pick(tools, F.map((n) => FACTOR[n]), 2, (k) => { j = k; go(); });
}

// pick the choices yourself
function choose_(box, alt) {
  const want = V[D.own].slice(); let here = 11, go; const rowsOfTools = F.map((n, j) => { const t = make("div", box, "tools"), l = make("span", t); l.textContent = `${FACTOR[n]}:`; l.className = "label"; return [t, n, j]; });
  const k = () => V.findIndex((v) => v.every((x, j) => x === want[j])), found = (r) => B[r].found[k()], out = quiet(box);
  rowsOfTools.forEach(([t, n, j]) => pick(t, D.factors[n].map((v) => nameOf(n, v)), D.factors[n].indexOf(want[j]), (q) => { want[j] = D.factors[n][q]; if (go) { go(); tell(); } }));
  go = world(box, alt, (i) => { const r = PART[i]; return r < 0 ? 0 : clamp((found(r) - B[r].maps[0]) / B[r].maps[0] / 0.6, -1, 1); }, { point: (i) => { if (PART[i] >= 0) { here = PART[i]; tell(); } } });
  key(box, [["f1", "more than our maps say, full colour at 60 %", "dot"], ["f4", "less", "dot"]]); box.append(out);
  const tell = () => { const q = k(), r = here; say(out, "The world: ", [tg(WHOLE.found[q])], ` ± ${num(1.645 * WHOLE.sd[q], 0)}. ${D.words[r][0].toUpperCase() + D.words[r].slice(1)}: ${num(B[r].found[q], 0)} ± ${num(1.645 * B[r].sd[q], 0)}, where our maps say ${num(B[r].maps[0], 0)}. ${burn(q)}`); }; go(); tell();
}

// rows with a range for one version and for all of them
function regions(box, alt) {
  const tools = make("div", box, "tools"); let set = "allowed"; const order = range(0, LAST - 1, 1).sort((a, b) => (a < 14 && b < 14 ? B[b].allowed[1] - B[a].allowed[1] : a - b)); let i = 0, f; const high = 30, L = 132, top = 210;
  const p = plot(box, alt, (W) => { const H = order.length * high + 44; f = { X: (v) => L + (clamp(v, 0, top) / top) * (W - L - 12) }; const n = order.length; return [H, [0, 50, 100, 150, 200].map((v) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="2" y2="${H - 38}" stroke="var(--rule)"/>` + text(f.X(v), H - 23, String(v), "middle")).join("") + text(L + (W - L - 12) / 2, H - 5, "Tg in 2019", "middle") + order.map((r, k) => { const y = 2 + k * high + high / 2, b = B[r], big = b[set][0] > top; return (k === i ? `<rect x="0" width="${W}" y="${y - high / 2 + 1}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(L - 8, y + 4, r === 14 ? "not wetlands" : D.words[r], "end", "ink") + (big ? text(f.X(top), y + 4, `${num(b[set][1], 0)}, off the page`, "end", "muted") : `<line x1="${f.X(b[set][0])}" x2="${f.X(b[set][2])}" y1="${y}" y2="${y}" stroke="var(--f1)" stroke-width="13" opacity="0.3"/><line x1="${f.X(b.one[0])}" x2="${f.X(b.one[2])}" y1="${y}" y2="${y}" stroke="var(--f4)" stroke-width="4"/>` + b.maps.map((v) => `<line x1="${f.X(v)}" x2="${f.X(v)}" y1="${y - 8}" y2="${y + 8}" stroke="var(--ink)" stroke-width="2"/>`).join("")); }).join("")]; });
  key(box, [["f1", "many versions, 90 %", "band"], ["f4", "one version, 90 %"], ["ink", "two sets of maps (the ticks)"]]); const out = quiet(box), go = () => { p.redraw(); const r = order[i], b = B[r]; say(out, `${r === 14 ? "Everything but wetlands" : D.words[r][0].toUpperCase() + D.words[r].slice(1)}: `, [tg(b[set][1])], `, ${num(b[set][0], 0)} to ${num(b[set][2], 0)} over ${set === "even" ? "all 108" : "the 65 allowed"} versions. One version said ${num(b.one[0], 0)} to ${num(b.one[2], 0)}.`); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const q = p.svg.getBoundingClientRect(), k = Math.floor((e.clientY - q.top - 2) / high); if (k >= 0 && k < order.length) { i = k; go(); } }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, order.length - 1); go(); }); pick(tools, ["the 65 allowed", "all 108"], 0, (k) => { set = k ? "even" : "allowed"; go(); });
}

// what each hidden station measured, less what was foretold
function stations(box, alt) {
  const S = D.stations, tools = make("div", box, "tools"); let all = 0, i = 20, f; const of = (s) => (all ? [s[5], s[6]] : [s[3], s[4]]), ok = (s) => Math.abs(of(s)[0]) < 1.645 * of(s)[1];
  const go0 = world(box, alt, () => 0, { marks: () => S.map((s, k) => ({ lat: s[1], lon: s[2], colour: ok(s) ? "f4" : "f2", size: k === i ? 5 : 2.8 })) });
  const p = plot(box, "the miss at each hidden station, from north to south, with the range that was promised", (W) => { const H = 250; f = frame(W, H, [-1, S.length], [-34, 34], { yticks: [], left: 40, xticks: [], x: "49 stations, from north to south", y: "measured less foretold, ppb" }); return [H, f.s + rules(f, W, [-30, -15, 0, 15, 30].map((v) => [v, num(v, 0)])) + S.map((s, k) => { const [m, e] = of(s); return `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${f.Y(clamp(1.645 * e, -34, 34))}" y2="${f.Y(clamp(-1.645 * e, -34, 34))}" stroke="var(--f4)" stroke-width="${k === i ? 7 : 4}" opacity="0.3"/>` + dot(f.X(k), f.Y(clamp(m, -34, 34)), ok(s) ? "ink" : "f2", k === i ? 5.5 : 3); }).join("")]; });
  key(box, [["f4", "what the range allows", "band"], ["ink", "inside", "dot"], ["f2", "outside", "dot"]]); const out = quiet(box), go = () => { go0(); p.redraw(); const s = S[i], n = S.filter(ok).length; say(out, `Station ${s[0].toUpperCase()}, ${num(Math.abs(s[1]), 0)}° ${s[1] < 0 ? "S" : "N"}: `, [`${more(of(s)[0], 0)} ppb`], `, allowed ± ${num(1.645 * of(s)[1], 0)}. The ranges hold ${n} of ${S.length}.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, S.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, S.length - 1); go(); }); pick(tools, ["one version", "all versions"], 0, (k) => { all = k; go(); });
}

// how far each choice moves a region
function blame(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Region", 0, LAST, 1, LAST, (v) => D.words[v]); let i = 2, f; const high = 40;
  const p = plot(box, alt, (W) => { const b = B[s.value], rows = [...F.map((n) => [FACTOR[n], Math.max(...b.effect[n].means) - Math.min(...b.effect[n].means)]), ["the range inside a version", 3.29 * b.inside]], top = Math.max(...rows.map((r) => r[1])) * 1.15, H = rows.length * high + 10; f = (v) => 8 + (v / top) * (W - 70); return [H, rows.map(([w, v], k) => { const y = 4 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 14, w, "start", "ink") + `<rect x="8" y="${y + 20}" height="12" width="${Math.max(f(v) - 8, 1)}" fill="var(--${k < F.length ? "f1" : "f4"})" opacity="0.8"/>` + text(f(v) + 6, y + 30, `${num(v, v < 10 ? 1 : 0)} Tg`, "start", "ink"); }).join("")]; });
  key(box, [["f1", "how far a choice moves the middle"], ["f4", "the 90 % range of one version"]]); const out = quiet(box), go = () => { s.put(); p.redraw(); const b = B[s.value]; if (i >= F.length) return say(out, "One version is unsure by ", [tg(3.29 * b.inside)], " from end to end."); const n = F[i], e = b.effect[n]; say(out, `${FACTOR[n][0].toUpperCase() + FACTOR[n].slice(1)}: `, ...e.means.flatMap((v, k) => [`${k ? ", " : ""}${nameOf(n, D.factors[n][k])} `, [tg(v)]]), "."); };
  s.input.addEventListener("input", go); p.svg.style.touchAction = "pan-y"; const on = (e) => { const q = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - q.top - 4) / high), 0, F.length); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, F.length); go(); }); go();
}

const FIGURES = { versions, choose: choose_, regions, stations, blame };
