// ---- tutorial 35.2: one well, a year, four satellites
const D = DATA, LAW = D.law, NAMES = { S2A: "Sentinel-2A", S2B: "Sentinel-2B", L8: "Landsat 8" }, INKS = { S2A: "f1", S2B: "f4", L8: "f3" };
const start = since(D.first.replaceAll("-", "")), dayOf = (i) => { const d = new Date((start + i) * 864e5); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; }, ticksOf = monthTicks(start, start + D.days, 2).map(([v, w]) => [v - start, w]);
const DAYS = range(0, D.days - 1, 1), kt = (v) => `${num(v, 1)} thousand t`, th = (v) => `${num(v, 1)} t/h`;

// what each clear look says, by satellite
function looks(box, alt) {
  const on = { S2A: true, S2B: true, L8: true }, tools = make("div", box, "tools"); let i = Math.floor(D.looks.length / 2), f; const now = () => D.looks.filter((l) => on[l[1]]);
  for (const c in on) { const b = button(tools, NAMES[c], () => { if (on[c] && now().length === D.looks.filter((l) => l[1] === c).length) return; on[c] = !on[c]; b.setAttribute("aria-pressed", on[c]); i = clamp(i, 0, now().length - 1); go(); }); b.setAttribute("aria-pressed", "true"); }
  const top = 20, p = plot(box, alt, (W) => { const H = 290, L = now(); f = frame(W, H, [-5, D.days + 4], [-1.6, top], { yticks: [], left: 40, xticks: ticksOf, x: "September 2019 to August 2020", y: "t/h" }); return [H, f.s + rules(f, W, [0, 5, 10, 15, 20].map((v) => [v, String(v)])) + L.map((l, k) => { const c = INKS[l[1]], x = f.X(l[0]), big = k === i; return l[2] > 0 ? dot(x, f.Y(Math.min(l[2], top)), c, big ? 7 : 3.6) : `<line x1="${x}" x2="${x}" y1="${f.Y(-0.25)}" y2="${f.Y(-1.3)}" stroke="var(--${c})" stroke-width="${big ? 5 : 2}"/>`; }).join("")]; });
  key(box, [...Object.keys(NAMES).map((c) => [INKS[c], NAMES[c], "dot"])]); const out = quiet(box), go = () => { p.redraw(); const L = now(), l = L[i], n = L.filter((q) => q[2] > 0).length; say(out, `${dayOf(l[0])}, ${NAMES[l[1]]}: `, [l[2] > 0 ? th(l[2]) : "no plume"], `. ${n} of ${L.length} clear looks have a plume. Strokes at the bottom are looks without one.`); };
  hover(p.svg, (x) => { i = nearest(now().map((l) => l[0]), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, now().length - 1); go(); }); go();
}

// the hidden days: a rate, a chance, and the gas so far
function chain(box, alt) {
  const o = { x: DAYS, ticks: ticksOf, xlab: "September 2019 to August 2020", first: 120 };
  views(box, ["rate", "chance", "gas so far"], 0, [
    (b) => curves(b, alt, { ...o, ylab: "t/h", y: [0, 20], rows: [0, 5, 10, 15, 20].map((v) => [v, String(v)]), lines: () => [{ y: LAW.band[1], lo: LAW.band[0], hi: LAW.band[2], colour: "f1" }], more: (f) => D.looks.filter((l) => l[2] > 0).map((l) => dot(f.X(l[0]), f.Y(Math.min(l[2], 20)), "ink", 2)).join(""), keys: [["f1", "the rate, and its 90 % band"], ["ink", "a look with a plume", "dot"]], tell: (i) => [`On ${dayOf(i)}: `, [th(LAW.band[1][i])], `, 90 % between ${num(LAW.band[0][i], 1)} and ${num(LAW.band[2][i], 1)}.`] }),
    (b) => curves(b, "the chance that the well leaked, day by day", { ...o, ylab: "chance of a leak", y: [0, 1.04], rows: shareRows, lines: () => [{ y: LAW.on, colour: "f1" }], more: (f) => D.looks.map((l) => dot(f.X(l[0]), f.Y(l[2] > 0 ? 1 : 0.02), l[2] > 0 ? "ink" : "f2", 2.4)).join(""), keys: [["f1", "the chance"], ["ink", "a plume", "dot"], ["f2", "a clear look without one", "dot"]], tell: (i) => [`On ${dayOf(i)} the well leaked with a chance of `, [pc(LAW.on[i], 0)], "."] }),
    (b) => curves(b, "the gas since September, in thousands of tonnes", { ...o, ylab: "thousand t", y: [0, 50], rows: [0, 10, 20, 30, 40, 50].map((v) => [v, String(v)]), lines: () => [{ y: LAW.growing[1], lo: LAW.growing[0], hi: LAW.growing[2], colour: "f1" }], keys: [["f1", "the gas so far, and its 90 % band"]], tell: (i) => [`By ${dayOf(i)}: `, [kt(LAW.growing[1][i])], `, 90 % between ${num(LAW.growing[0][i], 1)} and ${num(LAW.growing[2][i], 1)}.`] }),
  ]);
}

// the year's gas, in several ways
function total(box, alt) {
  const H = D.hand, hand = (v) => [v, v, v], rows = [
    { words: "the plumes' mean, all year long", r: hand(H.plumes), colour: "f2", why: "It counts each day as a day with a plume." },
    { words: "a zero for each look without a plume", r: hand(H.zeros), colour: "f3", why: "A leak that was too faint to see counts as none." },
    { words: "each plume over its chance to be seen", r: [H.over_chance * (1 - 1.645 * H.error), H.over_chance, H.over_chance * (1 + 1.645 * H.error)], colour: "f3", why: "The formula of the plan, with its own error bar." },
    { words: "the chain of days, looks alone", r: LAW.alone, why: "The days in between are filled in, and the faint leaks too." },
    { words: "and the errors that all looks share", r: LAW.mass, colour: "f1", why: "This is our answer." },
    ...Object.keys(NAMES).map((c) => ({ words: `${NAMES[c]} alone`, r: D.crafts[c].alone, why: `From ${D.looks.filter((l) => l[1] === c).length} looks.` })),
  ];
  spans(box, alt, rows, { x: [20, 62], first: 4, ticks: [20, 30, 40, 50, 60].map((v) => [v, String(v)]), xlab: "thousand tonnes in the year", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": ", [kt(r.r[1])], r.r[0] === r.r[2] ? `. ${r.why}` : `, 90 % between ${num(r.r[0], 1)} and ${num(r.r[2], 1)}. ${r.why}`] });
}

// each satellite, forecast by the others
function forecast(box, alt) {
  const ids = Object.keys(NAMES), tools = make("div", box, "tools"); let c = "S2A", i = 5, f; const top = lg(60), low = lg(0.15), y = (v) => f.Y(clamp(lg(Math.max(v, 1e-6)), low, top));
  const p = plot(box, alt, (W) => { const H = 290, R = D.forecast[c].rows; f = frame(W, H, [-1, R.length], [low, top], { yticks: [], left: 44, xticks: [], x: "looks of the hidden satellite, in order", y: "signal, t/h in a wind of 3 m/s" }); return [H, f.s + rules(f, W, [0.3, 1, 3, 10, 30].map((v) => [lg(v), short(v)])) + R.map((r, k) => { const ok = r.reading >= r.made[0] && r.reading <= r.made[2], big = k === i; return `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${y(r.made[0])}" y2="${y(r.made[2])}" stroke="var(--f4)" stroke-width="${big ? 6 : 3}" opacity="${big ? 0.9 : 0.4}"/>` + dot(f.X(k), y(r.reading), ok ? "ink" : "f2", big ? 5.5 : 3); }).join("")]; });
  key(box, [["f4", "the others' forecast, 90 %"], ["ink", "what it read", "dot"], ["f2", "outside", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const F = D.forecast[c], r = F.rows[i]; say(out, `${NAMES[c]}, ${dayOf((Date.parse(r.day) / 864e5) - start)}: forecast ${short(Math.max(r.made[0], 0))} to ${short(r.made[2])}, read `, [short(Math.max(r.reading, 0))], `. The ranges hold ${pc(F.holds[2], 0)} of its ${F.rows.length} readings.`); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, D.forecast[c].rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, D.forecast[c].rows.length - 1); go(); });
  pick(tools, ids.map((v) => NAMES[v]), 0, (k) => { c = ids[k]; i = Math.min(i, D.forecast[c].rows.length - 1); go(); });
}

// the same year with fewer looks
function few(box, alt) {
  const N = [...new Set(D.few.map((r) => r.looks))], F = [...D.few]; let i = F.length - 1, f; const at = (r) => N.indexOf(r.looks) + 0.13 * ((D.few.indexOf(r) % (F.length / N.length)) - 2.5);
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [-0.6, N.length - 0.4], [0, 82], { yticks: [], left: 40, xticks: N.map((v, k) => [k, String(v)]), x: "clear looks in the year", y: "thousand t" }); return [H, f.s + rules(f, W, [0, 20, 40, 60, 80].map((v) => [v, String(v)])) + `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(LAW.alone[2])}" height="${f.Y(LAW.alone[0]) - f.Y(LAW.alone[2])}" fill="var(--f1)" opacity="0.2"/>` + F.map((r, k) => `<line x1="${f.X(at(r))}" x2="${f.X(at(r))}" y1="${f.Y(Math.min(r.got[2], 82))}" y2="${f.Y(r.got[0])}" stroke="var(--f4)" stroke-width="${k === i ? 5 : 2.4}"/>` + dot(f.X(at(r)), f.Y(r.got[1]), "f4", k === i ? 6 : 3.4) + `<circle cx="${f.X(at(r))}" cy="${f.Y(Math.min(r.hand, 82))}" r="3.4" fill="var(--panel)" stroke="var(--f2)" stroke-width="2"/>`).join("")]; });
  key(box, [["f4", "the chain of days, 90 %"], ["f2", "by hand", "dot"], ["f1", "all the looks", "band"]]); const out = quiet(box), go = () => { p.redraw(); const r = F[i]; say(out, `${r.looks} looks picked at random: `, [kt(r.got[1])], `, 90 % between ${num(r.got[0], 0)} and ${num(r.got[2], 0)}. By hand ${num(r.hand, 0)}.`); };
  hover(p.svg, (x) => { i = nearest(F.map(at), f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, F.length - 1); go(); }); go();
}

// TROPOMI's days, turned into the wind
function wide(box, alt) {
  const M = D.wide, on = opened(M.maps.on), off = opened(M.maps.off), { rows, columns } = M.maps.on, tools = make("div", box, "tools"); let m = 0; const V = () => [off, on][m];
  // downwind is to the right
  const go = scene(box, alt, columns, rows, (i) => { const r = Math.floor(i / rows), c = i % rows; return V()[c * columns + (columns - 1 - r)]; }, () => 50, () => [{ row: (columns - 1) / 2, column: nearest(M.along, 0), size: 0.8 }], () => {});
  key(box, [["f1", "more gas downwind", "dot"], ["f4", "less", "dot"], ["ink", "the well; the wind blows to the right"]]);
  const R = M.rows, name = (r) => (r.place[0] || r.place[1] ? `${[r.place[0] ? `${Math.abs(r.place[0])} km ${r.place[0] > 0 ? "north" : "south"}` : "", r.place[1] ? `${Math.abs(r.place[1])} km ${r.place[1] > 0 ? "east" : "west"}` : ""].filter(Boolean).join(", ")}` : "the well"); let i = 0, f;
  const p = plot(box, "the change of the flow of gas during the leak, at the well and at eight places around it", (W) => { const H = 110; f = frame(W, H, [-18, 18], [0, 1], { yticks: [], left: 8, xticks: [-15, -10, -5, 0, 5, 10, 15].map((v) => [v, num(v, 0)]), x: "more gas while the well leaked, t/h", y: " " }); return [H, f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + R.map((r, k) => dot(f.X(r.more), f.Y(0.5), k ? "muted" : "f1", k === i ? 8 : 5)).join("")]; });
  key(box, [["f1", "the well", "dot"], ["muted", "eight places around it", "dot"]]); const out = quiet(box), tell = () => { p.redraw(); const r = R[i]; say(out, `At ${name(r)}: ${num(r.outside.rate, 0)} t/h without the leak and ${num(r.during.rate, 0)} during it, so `, [`${num(Math.abs(r.more), 0)} t/h ${r.more < 0 ? "less" : "more"}`], "."); };
  hover(p.svg, (x) => { i = nearest(R.map((r) => r.more), f.back(x)); tell(); }, () => {}); arrows(p.svg, (d) => { i = (i + d + R.length) % R.length; tell(); });
  pick(tools, ["without the leak", "during the leak"], 1, (k) => { m = k; go(); }); tell();
}

const FIGURES = { looks, chain, total, forecast, few, wide };
