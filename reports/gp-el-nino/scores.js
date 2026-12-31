// ---- forecasts of El Niño and their scores: ink the index, orange the calm GP, blue the GP with seasons, purple a normal year, green "it stays"
const Y = DATA.y, T0 = DATA.first, LEAD = range(1, 12, 1), MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], sum = (v) => v.reduce((a, b) => a + b, 0);
const WHO = { calm: ["the GP", "f1"], season: ["the GP that knows the seasons", "f4"], normal: ["a normal year", "f2"], stays: ["it stays as it is", "f3"] };
const when = (i) => `${MONTHS[i % 12]} ${T0 + Math.floor(i / 12)}`, pct = (v) => `${num(100 * v, 0)} %`;
const crpsOf = (m, s, y) => { const z = (y - m) / s; return s * (z * (2 * cdf(z) - 1) + 2 * pdf(z) - 1 / Math.sqrt(Math.PI)); };
const seenAt = (k, h) => Y[DATA.starts[k] + h];

// ---- one forecast (measured)
function fan(box, alt) {
  let who = "calm", k = DATA.shown, out = null; const S = DATA.starts, last = S.length - 1;
  const p = plot(make("div", box), alt, (W) => {
    const a = S[k], M = DATA.models[who], x = LEAD.map((h) => a + h), F = frame(W, 300, [a - 36, a + 14], [-3, 5.2], { left: 30, yticks: [-2, 0, 2, 4], xticks: range(a - 36, a + 12, 12).map((i) => [i, when(i)]), x: " ", y: "Niño 3.4, °C above or below normal" }), m = M.mean[k], s = M.std[k], c = WHO[who][1];
    const past = range(a - 36, a, 1), X = [a, ...x].map(F.X), band = (u) => [Y[a], ...m.map((v, h) => v + u * 1.645 * s[h])].map(F.Y);
    return [300, F.s + line(path([F.L, W - F.R], [F.Y(0), F.Y(0)]), "ink", 1, 'stroke-dasharray="3 3"') + fill(area(X, band(-1), band(1)), c, 0.2) + line(path(X, band(0)), c, 2.4) + line(path(past.map(F.X), past.map((i) => F.Y(Y[i]))), "ink", 2) + x.filter((i) => i < Y.length).map((i) => dot(F.X(i), F.Y(Y[i]), "ink", 2.8)).join("")];
  });
  key(box, [["ink", "what the forecast has seen"], ["ink", "what came later", "dot"], ["f1", "the forecast, with its 90 % range", "band"]]);
  const s = slider(make("div", box, "tools"), "Forecast made in", 0, last, 1, k, (v) => when(S[v]));
  const talk = () => { k = s.value; s.put(); p.redraw(); if (!out) return; const M = DATA.models[who], known = LEAD.filter((h) => S[k] + h < Y.length); if (!known.length) { say(out, "Nobody knows yet what comes here. The forecast for ", [when(S[k] + 6)], ` is ${num(M.mean[k][5], 1)} ± ${num(1.645 * M.std[k][5], 1)} °C.`); return; } const hit = known.filter((h) => Math.abs(seenAt(k, h) - M.mean[k][h - 1]) < 1.645 * M.std[k][h - 1]).length; say(out, [`${hit} of ${known.length}`], " months are in the 90 % range. The mean CRPS is ", [`${num(sum(known.map((h) => crpsOf(M.mean[k][h - 1], M.std[k][h - 1], seenAt(k, h)))) / known.length, 2)} °C`], "."); };
  s.input.oninput = talk; const go = choose(box, ["calm", "season", "normal", "stays"].map((w) => [w, WHO[w][0][0].toUpperCase() + WHO[w][0].slice(1)]), who, (v) => { who = v; talk(); }); out = quiet(box); go();
}

// ---- what the CRPS measures (live)
function crps(box, alt) {
  const y = 1, tools = make("div", box, "tools"), mean = slider(tools, "Forecast", -2, 3, 0.1, 0, (v) => `${num(v, 1)} °C`), std = slider(tools, "Its standard deviation", 0.05, 2, 0.05, 0.7, (v) => `${num(v, 2)} °C`); let out = null;
  const p = plot(make("div", box), alt, (W) => {
    const F = frame(W, 280, [-3, 4], [0, 1], { left: 34, digits: 1, yticks: [0, 0.5, 1], xticks: range(-3, 4, 1).map((v) => [v, num(v, 0)]), x: "Niño 3.4, °C", y: "probability that it stays below" }), xs = range(-3, 4, 0.02), g = xs.map((x) => cdf((x - mean.value) / std.value)), low = xs.filter((x) => x <= y), n = low.length;
    return [280, F.s + fill(area(low.map(F.X), low.map(() => F.Y(0)), g.slice(0, n).map(F.Y)), "f1", 0.25) + fill(area(xs.slice(n).map(F.X), g.slice(n).map(F.Y), xs.slice(n).map(() => F.Y(1))), "f1", 0.25) + line(path([-3, y, y, 4].map(F.X), [0, 0, 1, 1].map(F.Y)), "ink", 2) + line(path(xs.map(F.X), g.map(F.Y)), "f1", 2.4)];
  });
  key(box, [["f1", "the forecast"], ["ink", "what happened: 1 °C"], ["f1", "what the CRPS counts (squared)", "band"]]); out = quiet(box);
  const talk = () => { mean.put(); std.put(); p.redraw(); const m = mean.value, s = std.value; say(out, "CRPS: ", [`${num(crpsOf(m, s, y), 2)} °C`], `. A forecast without error bars would get its error, ${num(Math.abs(y - m), 2)} °C. The log score: `, [num(Math.log(pdf((y - m) / s) / s), 1)], " nats."); };
  mean.input.oninput = std.input.oninput = talk; talk();
}

// ---- the histogram, and what happens if the error bars are stretched (live)
function histogram(box, alt) {
  let h = 6, out = null; const tools = make("div", box, "tools"), wide = slider(tools, "Error bars times", 0.3, 2.5, 0.05, 1, (v) => num(v, 2)), N = DATA.scored, M = DATA.models.calm, B = 10;
  const of = () => { const n = Array(B).fill(0); let hit = 0, c = 0; for (let k = 0; k < N; k++) { const m = M.mean[k][h - 1], s = M.std[k][h - 1] * wide.value, y = seenAt(k, h), u = cdf((y - m) / s); n[Math.min(B - 1, Math.floor(u * B))]++; hit += Math.abs(u - 0.5) < 0.45; c += crpsOf(m, s, y); } return { n, hit: hit / N, crps: c / N }; };
  const p = plot(make("div", box), alt, (W) => {
    const q = of(), top = Math.max(140, ...q.n) * 1.05, F = frame(W, 270, [0, 1], [0, top], { left: 34, yticks: [0, 50, 100, ...(top > 160 ? [200] : [])], xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(v, 2)]), x: "truth far below the forecast: 0, far above: 1", y: "forecasts" }), [lo, hi] = [DATA.fair.low[h - 1], DATA.fair.high[h - 1]], w = F.X(1 / B) - F.X(0);
    return [270, F.s + q.n.map((v, i) => `<rect x="${F.X(i / B) + 1}" y="${F.Y(v)}" width="${w - 2}" height="${F.Y(0) - F.Y(v)}" fill="var(--f1)" opacity="0.55"/>`).join("") + `<rect x="${F.X(0)}" y="${F.Y(hi)}" width="${F.X(1) - F.X(0)}" height="${F.Y(lo) - F.Y(hi)}" fill="var(--ink)" opacity="0.13"/>`];
  });
  key(box, [["f1", "552 forecasts of the GP", "band"], ["ink", "where 90 % of the bars of a perfect forecast are", "band"]]);
  const talk = () => { wide.put(); p.redraw(); if (!out) return; const q = of(); say(out, "In the 90 % range: ", [pct(q.hit)], ". CRPS: ", [`${num(q.crps, 3)} °C`], ". The error of the mean doesn't change."); };
  wide.input.oninput = talk; const go = choose(box, [[1, "1 month ahead"], [6, "6 months"], [12, "12 months"]], h, (v) => { h = v; talk(); }); out = quiet(box); go();
}

// ---- the coverage of each calendar month (measured)
function months(box, alt) {
  let h = 12; const p = plot(make("div", box), alt, (W) => {
    const F = frame(W, 280, [-0.3, 11.3], [65, 101], { left: 34, yticks: [70, 80, 90, 100], xticks: MONTHS.map((v, i) => [i, W < 480 ? v[0] : v]), x: "month that is forecast", y: "in the 90 % range, %" }), X = MONTHS.map((_, i) => F.X(i));
    return [280, F.s + `<rect x="${F.L}" y="${F.Y(100 * DATA.fair.month[1])}" width="${W - F.R - F.L}" height="${F.Y(100 * DATA.fair.month[0]) - F.Y(100 * DATA.fair.month[1])}" fill="var(--ink)" opacity="0.1"/>` + line(path([F.L, W - F.R], [F.Y(90), F.Y(90)]), "ink", 1, 'stroke-dasharray="3 3"') + ["calm", "season"].map((w) => { const v = DATA.by_month[w][h - 1].map((u) => F.Y(100 * u)); return line(path(X, v), WHO[w][1], 2.4) + X.map((x, i) => dot(x, v[i], WHO[w][1], 3.4)).join(""); }).join("")];
  });
  key(box, [["f1", "the GP"], ["f4", "the GP that knows the seasons"], ["ink", "where 90 % of the months of a perfect forecast are", "band"]]); const go = choose(box, [[3, "3 months ahead"], [6, "6 months"], [12, "12 months"]], h, (v) => { h = v; p.redraw(); }); go();
}

// ---- the CRPS by lead (measured)
function leads(box, alt) {
  let how = "crps"; const p = plot(make("div", box), alt, (W) => {
    const top = how === "crps" ? 0.8 : 1.4, F = frame(W, 290, [0.7, 12.3], [0, top], { left: 34, digits: 1, yticks: how === "crps" ? [0, 0.2, 0.4, 0.6, 0.8] : [0, 0.4, 0.8, 1.2], xticks: [1, 3, 6, 9, 12].map((v) => [v, `${v}`]), x: "months ahead", y: how === "crps" ? "CRPS, °C (lower is better)" : "standard deviation of the forecast, °C" }), X = LEAD.map(F.X);
    return [290, F.s + ["stays", "normal", "calm", "season"].map((w) => { const v = DATA[how][w].map(F.Y); return line(path(X, v), WHO[w][1], 2.4) + X.map((x, i) => dot(x, v[i], WHO[w][1], 2.8)).join(""); }).join("")];
  });
  key(box, Object.values(WHO).map(([w, c]) => [c, w])); choose(box, [["crps", "Its score"], ["std", "How sure it is"]], how, (v) => { how = v; p.redraw(); })();
}

// ---- whole paths and shuffled ones (measured)
function paths(box, alt) {
  const E = DATA.example, a = E.start; let way = "paths", out = null;
  const p = plot(make("div", box), alt, (W) => {
    const F = frame(W, 290, [a - 12.5, a + 13.2], [-2, 4.6], { left: 30, yticks: [-2, 0, 2, 4], xticks: [a - 12, a - 6, a, a + 6, a + 12].map((i) => [i, when(i)]), x: " ", y: "Niño 3.4, °C" }), past = range(a - 12, a, 1);
    return [290, F.s + line(path([F.L, W - F.R], [F.Y(0), F.Y(0)]), "ink", 1, 'stroke-dasharray="3 3"') + E[way].map((v) => line(path([a, ...LEAD.map((h) => a + h)].map(F.X), [Y[a], ...v].map(F.Y)), "f4", 1.1, 'opacity="0.75"')).join("") + line(path(past.map(F.X), past.map((i) => F.Y(Y[i]))), "ink", 2) + LEAD.map((h) => dot(F.X(a + h), F.Y(Y[a + h]), "ink", 2.8)).join("")];
  });
  key(box, [["f4", "12 of the 100 members"], ["ink", "what the forecast has seen"], ["ink", "what came later", "dot"]]);
  const talk = () => { p.redraw(); if (!out) return; const r = DATA.path_scores[way]; say(out, "Over all forecasts, single months: CRPS ", [`${num(r.crps, 3)} °C`], `, ${pct(r.coverage)} in the 90 % range. The average of the year: `, [pct(r.average.coverage)], ". Its highest month: ", [pct(r.highest.coverage)], "."); };
  const go = choose(box, [["paths", "Paths of the GP"], ["shuffled", "Each month shuffled"]], way, (v) => { way = v; talk(); }); out = quiet(box); go();
}

const FIGURES = { fan, crps, histogram, months, leads, paths };
