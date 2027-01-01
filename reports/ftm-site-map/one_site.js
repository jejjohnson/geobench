// ---- tutorial 23.1: many finds of one place
const D = DATA, MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAYS = D.days.map((d) => `${+d.slice(6)} ${MONTHS[+d.slice(4, 6) - 1]}`), ALL = D.days.length, MID = D.finds.map(([t, l, b, r]) => [(t + b) / 2, (l + r) / 2]), HUES = ["f1", "f4", "f3", "f2"];

// the finds of one picture, or of all of them
function days(box, alt) {
  const tools = make("div", box, "tools"), s = slider(tools, "Picture of", 0, ALL, 1, ALL, (v) => (v === ALL ? "all eight days" : DAYS[v])), on = () => D.finds.filter((f) => s.value === ALL || f[5] === s.value);
  const p = photo(box, alt, () => ({ shot: D.shot, boxes: on().map((f) => ({ at: f, colour: "f1", wide: s.value === ALL ? 1 : 2.4 })) })); key(box, [["f1", "a find of the network"]]); const out = quiet(box);
  const go = () => { p.redraw(); s.value === ALL ? say(out, "Eight pictures have ", [some(on().length, "find")], " on this square kilometre.") : say(out, `${DAYS[s.value]}: `, [some(on().length, "find")], ` here, of ${count(D.each[s.value])} on the whole ground. Move the slider: most boxes stay, some come and go.`); }; s.input.addEventListener("input", () => { s.put(); go(); }); go();
}

const metres = (a, b) => D.metre * Math.hypot(a[0] - b[0], a[1] - b[1]);
function chain(near) { const site = MID.map((_, k) => k), root = (k) => (site[k] === k ? k : (site[k] = root(site[k]))); MID.forEach((a, i) => { for (let j = 0; j < i; j++) if (metres(a, MID[j]) <= near) site[root(i)] = root(j); }); return MID.map((_, k) => root(k)); }
function strongest(near) {
  const site = MID.map(() => -1), S = []; for (const k of [...MID.keys()].sort((a, b) => D.finds[b][4] - D.finds[a][4])) { let best = -1, far = near; S.forEach((s, j) => { const d = metres(MID[k], [s.r / s.n, s.c / s.n]); if (!s.seen.has(D.finds[k][5]) && d < far) { best = j; far = d; } }); if (best < 0) best = S.push({ r: 0, c: 0, n: 0, seen: new Set() }) - 1; const s = S[best]; s.r += MID[k][0]; s.c += MID[k][1]; s.n++; s.seen.add(D.finds[k][5]); site[k] = best; } return site;
}
// the same finds, joined for the radius you choose
function radius(box, alt) {
  const top = make("div", box, "tools"), tools = make("div", box, "tools"), s = slider(tools, "Radius", D.slider[0], D.slider[1], 5, D.near, (v) => `${v} m`), host = make("div", box), ways = [strongest, chain]; let w = 0, site = [];
  const p = photo(host, alt, () => { const ids = [...new Set(site)], of = new Map(ids.map((v) => { const at = site.map((q, k) => (q === v ? k : -1)).filter((k) => k >= 0); return [v, at]; })); return { shot: D.shot, more: (k) => ids.map((v, j) => { const at = of.get(v), r = at.map((q) => MID[q][0]), c = at.map((q) => MID[q][1]), R = r.reduce((a, b) => a + b, 0) / r.length, C = c.reduce((a, b) => a + b, 0) / c.length, hue = HUES[j % 4]; return at.map((q) => `<path d="M${C * k},${R * k}L${MID[q][1] * k},${MID[q][0] * k}" stroke="var(--${hue})" stroke-width="3"/>` + dot(MID[q][1] * k, MID[q][0] * k, hue, 4)).join("") + `<circle cx="${C * k}" cy="${R * k}" r="${Math.max(7, ((s.value / D.metre) * k) / 2)}" fill="none" stroke="var(--${hue})" stroke-width="1.5"/>`; }).join("") }; });
  const out = quiet(box), go = () => { site = ways[w](s.value); p.redraw(); const n = new Set(site).size; say(out, `${count(D.finds.length)} finds make `, [some(n, "site")], ` at ${s.value} m.`); }; s.input.addEventListener("input", () => { s.put(); go(); }); pick(top, ["strongest first", "chains"], 0, (k) => { w = k; go(); });
}

// how far apart pairs of finds are, and pairs of plumes
function apart(box, alt) {
  const E = D.distances, bars = (h, sets, tell, keys) => { const n = sets[0][0].length, X = range(0, n - 1, 1), top = Math.max(...X.map((k) => sets.reduce((t, [v]) => t + v[k], 0))), L = (v) => lg(1 + v), high = L(top); let i = 0, f; const p = plot(h, alt, (W) => { const H = 260; f = frame(W, H, [0, n * D.step], [0, high * 1.05], { yticks: [], left: 48, xticks: [0, 100, 200, 300, 400].map((v) => [v, String(v)]), x: "distance between the two, m", y: "pairs (steps of ten)" }); return [H, f.s + rules(f, W, [0, 10, 100, 1000].filter((v) => v <= top).map((v) => [L(v), count(v)])) + X.map((k) => { let y = 0; return sets.map(([v, c]) => { const a = L(y), b = L(y + v[k]); y += v[k]; return `<rect x="${f.X(k * D.step)}" width="${Math.max(f.X(D.step) - f.X(0) - 0.6, 1)}" y="${f.Y(b)}" height="${f.Y(a) - f.Y(b)}" fill="var(--${c})" opacity="${k === i ? 1 : 0.7}"/>`; }).join(""); }).join("")]; }); key(h, keys); const out = quiet(h), go = () => { p.redraw(); say(out, `${i * D.step} to ${(i + 1) * D.step} m: `, ...tell(i)); }; hover(p.svg, (x) => { i = clamp(Math.floor(f.back(x) / D.step), 0, n - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, n - 1); go(); }); go(); };
  views(box, ["finds of pads", "methane plumes"], 0, [(h) => { bars(h, [[E.same, "f3"], [E.other, "f2"]], (i) => [[count(E.same[i])], " pairs of the same pad, and ", [count(E.other[i])], " of two pads."], [["f3", "the same pad, in two pictures", "dot"], ["f2", "two pads", "dot"]]); say(quiet(h), "Two finds of one pad are typically ", [`${num(E.typical, 0)} m`], ` apart, and ${pc(D.most, 0)} of them within `, [`${num(E.most, 0)} m`], `. From the list of ${D.years[0]} to that of ${D.years[1]}, ${count(D.names.pairs)} sites match, typically ${num(D.names.moved, 1)} m apart, and ${D.names.pairs - D.names.same_name} of them get another name from rounded coordinates.`); }, (h) => { bars(h, [[D.plumes.pairs, "f1"]], (i) => [[count(D.plumes.pairs[i])], " pairs of plumes."], [["f1", "two plumes seen on different passes", "dot"]]); say(quiet(h), `${count(D.plumes.plumes)} plumes from ${count(D.plumes.passes)} passes of an aircraft on ${D.plumes.days} days of 2024.`); }]);
}

// splits and lumps against the radius; and how many sites each radius gives
function mistakes(box, alt) {
  const X = D.radii.map((r) => r.near), ticks = [10, 30, 100, 300, 1000].map((v) => [v, String(v)]), pads = D.radii[0].gathered.pads, worst = (w) => D.radii.map((r) => r[w]);
  const one = (w) => (h) => { const R = worst(w); curves(h, alt, { x: X, log: true, first: X.indexOf(D.near), ticks, xlab: "radius, m", ylab: `of ${pads} pads`, y: [0, 1.02], rows: shareRows, lines: () => [{ y: R.map((r) => r.split / r.pads), colour: "f4", dots: true }, { y: R.map((r) => r.in_lumps / r.pads), colour: "f1", dots: true }], keys: [["f4", "pads split into several sites"], ["f1", "pads that share a site with another"]], tell: (i) => [`${X[i]} m: `, [some(R[i].split, "pad")], " split, and ", [R[i].in_lumps ? String(R[i].in_lumps) : "none"], R[i].in_lumps ? ` in ${some(R[i].lumped, "shared site")}.` : " shares a site."] }); };
  views(box, ["strongest first", "chains", "how many sites"], 0, [one("gathered"), one("chained"), (h) => { const A = D.radii.map((r) => r.gathered.sites), B = D.plumes.sites; curves(h, alt, { x: X, log: true, first: X.indexOf(D.near), ticks, xlab: "radius, m", ylab: "sites", left: 50, y: [0, 1600], rows: [0, 500, 1000, 1500].map((v) => [v, count(v)]), lines: () => [{ y: A, colour: "f3", dots: true }, { y: B, colour: "f1", dots: true }], keys: [["f3", "finds of pads"], ["f1", "methane plumes"]], tell: (i) => [`${X[i]} m: `, [count(A[i])], ` sites from ${count(D.total)} finds of pads, and `, [count(B[i])], ` from ${count(D.plumes.plumes)} plumes.`] }); }]);
}

const LISTS = [["merged", "merged, mean score of eight days", "f1"], ["mean map", "one list from the mean of eight maps", "f3"], ["best", "merged, best score of the eight", "f2"], ["votes", "merged, number of days", "f2"]];
function worth(box, alt) {
  const one = Object.keys(D.lists).filter((k) => !LISTS.some(([n]) => n === k)), rows = [...one.map((k, j) => ({ words: `${DAYS[j]} alone`, colour: "f4", ...D.lists[k] })), ...LISTS.map(([k, words, colour]) => ({ words, colour, ...D.lists[k] }))].map((r) => ({ ...r, half: r.mean, likely: [r.mean, r.mean] }));
  rowsOf(box, alt, rows, { first: one.length, x: [0.69, 0.78], ticks: [0.7, 0.72, 0.74, 0.76].map((v) => [v, pc(v, 0)]), xlab: "average precision on the test ground", tell: (r) => [`${r.words}: average precision `, [pc(r.mean)], `. With the line at ${num(r.line, 2)} that is best on the practice ground it has ${r.right} of ${r.pads} pads (${pc(r.recall, 0)}), and ${pc(r.precision, 0)} of its ${r.finds} finds are on the map.`] });
}

function votes(box, alt) {
  const B = D.by_days; let i = ALL - 1, f; const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [0.4, ALL + 0.6], [0, 1.03], { yticks: [], left: 44, xticks: B.map((b) => [b.days, String(b.days)]), x: "in how many of the eight pictures", y: "sites that are on the map" }); return [H, f.s + rules(f, W, shareRows) + B.map((b, k) => `<rect x="${f.X(b.days - 0.38)}" width="${f.X(0.76) - f.X(0)}" y="${f.Y(b.on_map / b.sites)}" height="${f.Y(0) - f.Y(b.on_map / b.sites)}" fill="var(--${k === i ? "f1" : "f4"})"/>` + text(f.X(b.days), f.Y(b.on_map / b.sites) - 5, String(b.sites))).join("")]; }), out = quiet(box), go = () => { p.redraw(); const b = B[i]; say(out, `Seen in ${b.days} of 8: `, [some(b.sites, "site")], ", of which ", [String(b.on_map)], ` (${pc(b.on_map / b.sites, 0)}) are on the map. The number over a bar is how many sites it has.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)) - 1, 0, ALL - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, ALL - 1); go(); }); go();
}

const FIGURES = { days, radius, apart, mistakes, worth, votes };
