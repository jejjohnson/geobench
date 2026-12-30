// ---- tutorial 7.4: the wettest day of each month in Valencia, mm, and a law that goes round with the year
const M = DATA.months, COUNT = M.rain.length, NAMES = MONTHS.map((m) => m.slice(0, 3)), T100 = DATA.period, FITS = DATA.fits, K = DATA.waves, ALL = range(0, 11, 1), mm = (v) => `${num(v, 0)} mm`;
const TICKS = ALL.map((m) => [m, NAMES[m][0]]), monthOf = (f, x) => clamp(Math.round(f.back(x)), 0, 11), wide = (f) => f.X(1) - f.X(0);
const lit = (f, H, m) => `<rect x="${(f.X(m) - wide(f) / 2).toFixed(1)}" y="${f.T}" width="${wide(f).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f1)" opacity="0.14"/>`;
const whisker = (f, x, v, c, w = 3) => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.Y(v[1]).toFixed(1)}" y2="${f.Y(v[2]).toFixed(1)}" stroke="var(--${c})" stroke-width="${w}" opacity="0.55"/>` + dot(x, f.Y(v[0]), c, 4);
const ribbon = (f, rows, c, o = 0.2) => { const px = ALL.map(f.X); return fill(area(px, rows.map((r) => f.Y(r[1])), rows.map((r) => f.Y(r[2]))), c, o) + line(path(px, rows.map((r) => f.Y(r[0]))), c, 2.4); };

// ---- every rainy day by its month, and the wettest day of each month: the standard plot of yearly maxima (docs/apps/plots, `block-maxima`), folded on one year
function record(box, alt) {
  const day = unpack(DATA.days.at, Uint16Array), rain = unpack(DATA.days.rain, Int16Array); let m = 9, f;
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 310 : 350; f = frame(W, H, [-0.6, 11.6], [0, 275], { yticks: [0, 50, 100, 150, 200, 250], xticks: TICKS, x: "month", y: "rain of the day, mm" }); let d = ""; day.forEach((v, i) => { d += `M${f.X(v / 1000 - 0.5).toFixed(1)} ${f.Y(rain[i] / 10).toFixed(1)}h0`; });
    return [H, f.s + lit(f, H, m) + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.4 : 1.7}" stroke-linecap="round" opacity="0.5"/>` + M.rain.map((v, i) => dot(f.X(M.at[i] / 1000 - 0.5), f.Y(v), M.month[i] - 1 === m ? "f1" : "ink", 2.3)).join("")];
  });
  const out = quiet(box); key(box, [["muted", "a day with rain", "dot"], ["ink", "wettest day of a month", "dot"]]);
  const move = (v) => { m = clamp(v, 0, 11); p.redraw(); say(out, `${MONTHS[m]}: the wettest day has `, [mm(DATA.mean[m])], ` on average, and passed ${num(DATA.storm, 0)} mm in `, [`${DATA.storms[m]}`], ` of ${M.month.filter((v) => v === m + 1).length} years.`); };
  hover(p.svg, (x) => move(monthOf(f, x)), () => {}); arrows(p.svg, (d) => move(m + d)); move(m);
}

// ---- the columns of the design matrix, and the location they add up to
function waves(box, alt) {
  let k = K, m = 9, f; const show = choose(box, range(0, DATA.most, 1).map((v) => [String(v), v === 0 ? "Ones only" : v === 1 ? "1 wave" : `${v} waves`]), String(k), (v) => { k = +v; go(); });
  const p = plot(box, alt, (W) => {
    const R = 17, rows = 2 * k + 1, top = rows * R + 28, H = top + 190; f = frame(W, H, [-0.6, 11.6], [-14, 26], { yticks: [-10, 0, 10, 20], xticks: TICKS, x: "month", y: " ", top }); const w = wide(f), fit = FITS[k]; let s = f.s + text(0, top - 9, "location, mm", "start") + lit(f, H, m);
    for (let j = 0; j < rows; j++) { const wave = Math.ceil(j / 2), cos = j % 2 === 1; s += text(f.L - 5, j * R + 12, j ? `${cos ? "cos" : "sin"} ${wave}` : "1", "end"); ALL.forEach((i) => { const v = j ? Math[cos ? "cos" : "sin"]((2 * Math.PI * wave * i) / 12) : 0; s += `<rect x="${(f.X(i) - w / 2).toFixed(1)}" y="${j * R + 1}" width="${(w + 0.4).toFixed(1)}" height="${R - 3}" shape-rendering="crispEdges" style="fill:${j ? twoWays(v) : "var(--muted)"}"/>`; }); }
    return [H, s + ribbon(f, fit.location, "f2") + ALL.map((i) => whisker(f, f.X(i), DATA.alone.location[i], "ink", 2)).join("")];
  });
  const out = quiet(box); key(box, [["f4", "−1"], ["f1", "+1"], ["f2", "their sum, with 90 %"], ["ink", "a law for this month alone, with 90 %", "dot"]]);
  const go = () => { p.redraw(); say(out, `${MONTHS[m]}: a location of `, [`${num(FITS[k].location[m][0])} mm`], ` with ${k ? `${k} wave${k > 1 ? "s" : ""}` : "ones only"}, and ${num(DATA.alone.location[m][0])} mm alone. ${FITS[k].unknowns} unknowns.`); };
  const move = (v) => { m = clamp(v, 0, 11); go(); }; hover(p.svg, (x) => move(monthOf(f, x)), () => {}); arrows(p.svg, (d) => move(m + d)); show();
}

// ---- what the hidden years say about the number of waves
function choice(box, alt) {
  const bars = [...range(0, DATA.most, 1).map((k) => [k === 0 ? "none" : String(k), FITS[k].hidden, FITS[k].unknowns]), ["alone", DATA.alone.hidden, DATA.alone.unknowns]], base = bars[0][1]; let i = K, f;
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-0.5, bars.length - 0.5], [0, 72], { yticks: [0, 20, 40, 60], xticks: bars.map((b, j) => [j, b[0]]), x: "waves, or twelve laws alone", y: "gain on hidden years, nats" }); return [H, f.s + bars.map((b, j) => { const w = 0.62 * wide(f), v = b[1] - base; return `<rect x="${(f.X(j) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${j === bars.length - 1 ? "muted" : "f2"})" opacity="${j === i ? 1 : 0.55}"/>` + text(f.X(j), f.Y(v) - 5, num(v, 0)); }).join("")]; });
  const out = quiet(box), move = (j) => { i = clamp(j, 0, bars.length - 1); p.redraw(); const b = bars[i]; say(out, i === bars.length - 1 ? "Twelve laws that know nothing of each other: " : i ? `${i} wave${i > 1 ? "s" : ""}: ` : "One law for all months: ", [`${b[2]} unknowns`], `, and ${signed(b[1] - base)} nats on hidden years.`); };
  hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(i + d)); move(i);
}

// ---- the level of each month
function levels(box, alt) {
  let who = "waves", m = 9, f; const show = choose(box, [["waves", `${K} waves`], ["alone", "Twelve laws alone"], ["none", "One law"]], who, (k) => { who = k; go(); }), of = () => (who === "waves" ? FITS[K].month : who === "alone" ? DATA.alone.month : FITS[0].month);
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [-0.6, 11.6], [0, 440], { yticks: [0, 100, 200, 300, 400], xticks: TICKS, x: "month", y: "wettest day of the month, mm" }); return [H, f.s + lit(f, H, m) + (who === "alone" ? ALL.map((i) => whisker(f, f.X(i), of()[i], "f1", 6)).join("") : ribbon(f, of(), "f1")) + M.rain.map((v, i) => dot(f.X(M.month[i] - 1 + 0.5 * ((M.year[i] - DATA.years[0]) / (DATA.years[1] - DATA.years[0]) - 0.5)), f.Y(v), "ink", 1.9)).join("")]; });
  const out = quiet(box); key(box, [["ink", "a month", "dot"], ["f1", `the level that the month passes once in ${T100} years, with 90 %`]]);
  const go = () => { p.redraw(); const v = of()[m]; say(out, `${MONTHS[m]}: `, [mm(v[0])], ` once in ${T100} years (${both(v, 0)}).`); }; const move = (v) => { m = clamp(v, 0, 11); go(); }; hover(p.svg, (x) => move(monthOf(f, x)), () => {}); arrows(p.svg, (d) => move(m + d)); show();
}

// ---- the wettest day of the year, put together from twelve months
function year(box, alt) {
  const Ts = DATA.periods, A = DATA.curve, B = DATA.yearly.curve, top = DATA.yearly.maxima.slice().sort((a, b) => a - b), n = top.length; let T = T100, f; const X = (t) => f.X(Math.log10(t));
  const p = plot(box, alt, (W) => { const H = 330; f = frame(W, H, [Math.log10(2), Math.log10(200)], [0, 520], { yticks: [0, 100, 200, 300, 400, 500], xticks: [2, 5, 10, 20, 50, 100, 200].map((v) => [Math.log10(v), String(v)]), x: "return period, years", y: "wettest day of the year, mm" }); const px = Ts.map(X), curve = (c, k) => fill(area(px, c.map((r) => f.Y(r[1])), c.map((r) => f.Y(r[2]))), k, 0.16) + line(path(px, c.map((r) => f.Y(r[0]))), k, 2.4); return [H, f.s + inBox("yr", f, W, H, curve(B, "f4") + curve(A, "f1") + top.map((v, i) => { const t = (n + 1) / (n - i); return t >= 2 ? dot(X(t), f.Y(v), "ink", 2.8) : ""; }).join("") + upright(f, H, X(T)))]; });
  const out = quiet(box); key(box, [["f1", "twelve months together, with 90 %"], ["f4", "one GEV for the yearly maxima, with 90 %"], ["ink", "a year of the record", "dot"]]);
  const go = () => { p.redraw(); const i = Ts.reduce((b, t, j) => (Math.abs(Math.log(t / T)) < Math.abs(Math.log(Ts[b] / T)) ? j : b), 0); say(out, `Once in ${num(Ts[i], 0)} years: `, [mm(A[i][0])], ` (${both(A[i], 0)}) from the months, and `, [mm(B[i][0])], ` (${both(B[i], 0)}) from the yearly maxima.`); }; hover(p.svg, (x) => { T = clamp(10 ** f.back(x), 2, 200); go(); }, () => {}); go();
}

// ---- which month brings a storm above a level
function who(box, alt) {
  const L = DATA.levels, z = slider(make("div", box, "tools"), "A day of more than", L[0], L.at(-1), L[1] - L[0], 100, mm); let f;
  const row = () => DATA.share[Math.round((z.value - L[0]) / (L[1] - L[0]))];
  const p = plot(box, alt, (W) => { const H = 250; f = frame(W, H, [-0.6, 11.6], [0, 60], { yticks: [0, 20, 40, 60], xticks: TICKS, x: "month", y: "% of the storms above it" }); return [H, f.s + row().map((v, m) => { const w = 0.7 * wide(f), h = f.Y(0) - f.Y(100 * v); return `<rect x="${(f.X(m) - w / 2).toFixed(1)}" y="${(f.Y(0) - h).toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" fill="var(--${DATA.autumn.includes(m + 1) ? "f1" : "f4"})" opacity="0.85"/>`; }).join("")]; });
  const out = quiet(box); key(box, [["f1", `${MONTHS[DATA.autumn[0] - 1]} to ${MONTHS[DATA.autumn.at(-1) - 1]}`, "band"], ["f4", "the other months", "band"]]);
  z.input.oninput = () => { z.put(); p.redraw(); const a = row().reduce((s, v, m) => s + (DATA.autumn.includes(m + 1) ? v : 0), 0); say(out, `Of the months with a day above ${mm(z.value)}, `, [`${num(100 * a, 0)} %`], ` are in the autumn, and ${num(100 * Math.max(...row()), 0)} % are ${/^[AO]/.test(MONTHS[row().indexOf(Math.max(...row()))]) ? "an" : "a"} ${MONTHS[row().indexOf(Math.max(...row()))]}.`); }; z.input.oninput();
}

const FIGURES = { record, waves, choice, levels, year, who };
