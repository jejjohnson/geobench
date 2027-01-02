// ---- tutorial 31.3: light and heavy carbon
const KINDS = [["microbes", "f4"], ["fossil", "f1"], ["fire", "f3"]], marks = D.signatures, Y = D.years, years20 = yearsAt(2000, 2005, 2010, 2015, 2020, 2025), low = [-64, -22];

// three taps, and the air they make
function mix(box, alt) {
  const tools = make("div", box, "tools"), first = { microbes: 360, fossil: 220, fire: 27 }, S = KINDS.map(([k]) => slider(tools, k === "fossil" ? "fossil gas" : k, 0, 600, 1, first[k], (v) => `${v} Tg a year`)), now = D.carbon.at(-1); let f;
  const all = () => S.reduce((s, q) => s + q.value, 0), mean = () => S.reduce((s, q, k) => s + q.value * marks[KINDS[k][0]], 0) / Math.max(all(), 1), air = () => ((1 + mean() / 1000) / (1 - D.drain / 1000) - 1) * 1000;
  const p = plot(box, alt, (W) => { const H = 190; f = frame(W, H, low, [0, 3], { yticks: [], left: 8, xticks: every(-60, -30, 10, (v) => `−${-v}`), x: "heavy carbon, ‰ against the standard", y: " " }); const X = f.X, y1 = f.Y(0.8), y2 = f.Y(1.9), top = 26; return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${y1}" y2="${y1}" stroke="var(--rule)"/><line x1="${f.L}" x2="${W - f.R}" y1="${y2}" y2="${y2}" stroke="var(--rule)"/>` + KINDS.map(([k, c], n) => `<circle cx="${X(marks[k])}" cy="${y1}" r="${(top * Math.sqrt(S[n].value / 600)).toFixed(1)}" fill="var(--${c})" opacity="0.75"/>`).join("") + dot(X(mean()), y1, "ink", 4) + `<line x1="${X(mean())}" x2="${X(air())}" y1="${y1}" y2="${y2}" stroke="var(--ink)" stroke-width="1.5"/>` + dot(X(air()), y2, "ink", 6) + `<line x1="${X(now)}" x2="${X(now)}" y1="${y2 - 14}" y2="${y2 + 14}" stroke="var(--f2)" stroke-width="2.5"/>` + text(W - 8, y2 - 18, "the air", "end") + text(W - 8, y1 - 8, "the taps", "end")]; });
  key(box, [...KINDS.map(([k, c]) => [c, k === "fossil" ? "fossil gas" : k, "dot"]), ["f2", `the air of ${Y.at(-1)}`]]); const out = quiet(box);
  moved(S, () => { p.redraw(); say(out, `The taps give ${tg(all())} a year at ${permil(mean(), 1)}. The drain takes the light carbon first, so the air settles at `, [permil(air(), 1)], `. Measured in ${Y.at(-1)}: ${permil(now, 1)}.`); });
}

// both records, and the fit
function air(box, alt) {
  const c = D.carbon; views(box, ["heavy carbon", "the level"], 0, [(h) => curves(h, alt, { x: Y, first: 22, ticks: years20, xlab: "year", ylab: "heavy carbon in methane, ‰", y: [-47.92, -46.95], rows: every(-47.8, -47.0, 0.2, (v) => `−${num(-v, 1)}`), left: 52, lines: () => [{ y: D.fit.carbon, colour: "f1" }], more: (f) => dotsOf(f, Y, c, "ink", 3.5), keys: [["ink", "measured", "dot"], ["f1", "one box with two kinds of carbon"]], tell: (i) => [`${Y[i]}: `, [c[i] == null ? "not enough months in both halves" : permil(c[i])], `. The box says ${permil(D.fit.carbon[i])}.`] }),
    (h) => curves(h, "The level of methane from 2000 to 2025, flat until 2006 and rising since, with the same box through it", { x: Y, first: 22, ticks: years20, xlab: "year", ylab: "methane, ppb", y: [1750, 1960], rows: every(1750, 1950, 50), lines: () => [{ y: D.fit.level, colour: "f1" }], more: (f) => dotsOf(f, Y, D.level, "ink", 3.5), tell: (i) => [`${Y[i]}: `, [ppb(D.level[i])], ` measured, ${ppb(D.fit.level[i])} in the box.`] })]);
}

// who let it out
function taps(box, alt) {
  const V = D.inventory, n = Y.length; views(box, ["the history", "the growth"], 0, [(h) => curves(h, alt, { x: Y, first: 21, ticks: years20, xlab: "year", ylab: "Tg of methane a year", y: [0, 480], rows: every(0, 400, 100), lines: () => KINDS.slice(0, 2).map(([, c], k) => ({ y: D.best[k], lo: D.range[k].low, hi: D.range[k].high, colour: c })).concat([{ y: D.fires, colour: "f3" }, { y: [...V.fossil, null], colour: "f1", dash: true }]), keys: [["f4", "microbes, and 9 in 10 that fit"], ["f1", "fossil gas (dashed: EDGAR's count)"], ["f3", "fires (satellites), and 10 Tg of wood and dung"]], tell: (i) => [`${Y[i]}: microbes `, [tg(D.best[0][i])], `, fossil gas `, [tg(D.best[1][i])], `, fires ${tg(D.fires[i])}.`] }),
    (h) => curves(h, "How far each tap is above its mean of 2001 to 2006. Microbes climb by about 70 Tg until 2021 and fall back a little. Fossil gas stays within about 20 Tg", { x: Y, first: 21, ticks: years20, xlab: "year", ylab: "Tg a year, more than in 2001–06", y: [-25, 90], rows: every(-20, 80, 20, (v) => (v ? more(v) : "0")), lines: () => KINDS.slice(0, 2).map(([, c], k) => ({ y: D.best[k].map((v) => v - base(D.best[k])), colour: c })).concat([{ y: [...V.fossil.map((v) => v - base(V.fossil)), null], colour: "f1", dash: true }, { y: [...V.microbes.map((v) => v - base(V.microbes)), null], colour: "f4", dash: true }]), keys: [["f4", "microbes (dashed: EDGAR's count of herds, rice and waste)"], ["f1", "fossil gas (dashed: EDGAR's count)"]], tell: (i) => [`${Y[i]}: microbes `, [`${more(D.best[0][i] - base(D.best[0]))} Tg`], `, fossil gas `, [`${more(D.best[1][i] - base(D.best[1]))} Tg`], ...(i < n - 1 ? [`. EDGAR counts ${more(V.microbes[i] - base(V.microbes))} and ${more(V.fossil[i] - base(V.fossil))}.`] : ["."])] })]);
}
const base = (v) => v.slice(1, 7).reduce((a, b) => a + b, 0) / 6;

// each doubt alone: what it does to a level and to a change
function doubts(box, alt) {
  const W = { drain: "how the drain prefers light carbon", lifetime: "the lifetime", microbes: "the mark of microbes", fossil: "the mark of fossil gas", fire: "the mark of fires", fires: "the amount of fire", air: "the measurements" }, names = Object.keys(W).sort((a, b) => D.doubts[b].level - D.doubts[a].level); let i = 0, f; const high = 42;
  const p = plot(box, alt, (w) => { const H = names.length * high + 46; f = frame(w, H, [0, 24], [0, names.length], { yticks: [], left: 8, top: 6, xticks: every(0, 20, 5), x: "error of the fossil tap, Tg a year", y: " " }); return [H, f.s + names.map((n, k) => { const y = 6 + k * high + 18, bar = (v, c, d) => `<rect x="${f.X(0)}" y="${y + d}" width="${Math.max(1, f.X(v) - f.X(0))}" height="7" rx="2" fill="var(--${c})"/>`; return (k === i ? `<rect x="0" width="${w}" y="${y - 16}" height="${high - 2}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y - 2, W[n], "start", "ink") + bar(D.doubts[n].level, "f1", 3) + bar(D.doubts[n].change, "f4", 12); }).join("")]; });
  key(box, [["f1", "how much there was in 2001–06", "dot"], ["f4", "how much it grew until 2020–24", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const n = names[i]; say(out, `Not knowing ${W[n]} moves the fossil tap by `, [`${num(D.doubts[n].level, 1)} Tg`], `, and its growth by `, [`${num(D.doubts[n].change, 1)} Tg`], " (one standard error)."); };
  p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(); i = clamp(Math.floor((e.clientY - b.top - 6) / high), 0, names.length - 1); go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = clamp(i + d, 0, names.length - 1); go(); }); go();
}

// the two clocks of a change
function wait(box, alt) {
  const W = D.wait, two = [["microbes", "f4"], ["fossil", "f1"]];
  views(box, ["heavy carbon", "the level"], 0, [(h) => curves(h, alt, { x: W.years, first: 6, ticks: every(0, 60, 10), xlab: "years after 30 Tg a year more", ylab: "heavy carbon, ‰", left: 52, y: [-49.25, -48.15], rows: every(-49.2, -48.2, 0.2, (v) => `−${num(-v, 1)}`), lines: () => two.flatMap(([k, c]) => [{ y: W.years.map(() => W[k].ends[1]), colour: c, dash: true, width: 1.3 }, { y: W[k].carbon, colour: c }]), keys: [["f4", "from microbes"], ["f1", "from gas fields"], ["muted", "dashed: where it settles"]], tell: (i) => [`After ${num(W.years[i], 1)} years: `, [permil(W.microbes.carbon[i])], ` with microbes and `, [permil(W.fossil.carbon[i])], ` with gas fields. They settle at ${permil(W.microbes.ends[1])} and ${permil(W.fossil.ends[1])}.`] }),
    (h) => curves(h, "The level after 30 Tg a year more, which is the same for both. It rises from 1,787 to 1,886 ppb, and is halfway after about six years", { x: W.years, first: 6, ticks: every(0, 60, 10), xlab: "years after 30 Tg a year more", ylab: "methane, ppb", y: [1775, 1895], rows: every(1780, 1880, 20), lines: () => [{ y: W.years.map(() => W.microbes.ends[0]), colour: "muted", dash: true }, { y: W.microbes.level, colour: "ink" }], keys: [["ink", "from microbes or from gas fields: the same"], ["muted", "where it settles"]], tell: (i) => [`After ${num(W.years[i], 1)} years: `, [ppb(W.microbes.level[i])], `, of ${ppb(W.microbes.ends[0])} at the end.`] })]);
}

// was the turn of 2023 a change of the taps?
function turn(box, alt) {
  const S = D.stay; curves(box, alt, { x: Y, first: 25, ticks: years20, xlab: "year", ylab: "heavy carbon in methane, ‰", left: 52, y: [-47.92, -46.95], rows: every(-47.8, -47.0, 0.2, (v) => `−${num(-v, 1)}`), lines: () => [{ y: S.stayed[1], colour: "f4" }, { y: S.went[1], colour: "f1" }], more: (f) => dotsOf(f, Y, D.carbon, "ink", 3.5), keys: [["ink", "measured", "dot"], ["f1", "with the taps that fit"], ["f4", "if the taps of 2020–22 had stayed"]], tell: (i) => [`${Y[i]}: `, [permil(S.went[1][i])], ` with the taps that fit, `, [permil(S.stayed[1][i])], " if they had stayed."] });
}

const FIGURES = { mix, air, taps, doubts, wait, turn };
