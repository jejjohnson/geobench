// ---- waits for the next storm: a rate that never changes f1, the season f4, the record in ink
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], FIRSTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], YEAR = 365;
const dayWords = (d) => { d = ((Math.floor(d) % YEAR) + YEAR) % YEAR; let m = 11; while (FIRSTS[m] > d) m--; return `${d - FIRSTS[m] + 1} ${MONTH[m]}`; }, monthTicks = (W) => FIRSTS.map((d, m) => [d, MONTH[m]]).filter((_, m) => m % (W > 560 ? 1 : 2) === 0);
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const MEAN = DATA.rate.reduce((a, v) => a + v, 0) / YEAR, nearest = (x) => DATA.days.reduce((b, v, i) => (Math.abs(v - x) < Math.abs(DATA.days[b] - x) ? i : b), 0);
// the chance that nothing comes until each day after a date, when the rate is `times` as high, and the mean wait from every date
const quiet_until = (from, times, days) => { const out = [1]; for (let i = 0; i < days; i++) out.push(out[i] * Math.exp((-times * DATA.rate[(from + i) % YEAR]) / YEAR)); return out; };
function meanWaits(times) { const S = quiet_until(0, times, 2 * YEAR), whole = S[YEAR], out = []; let sum = 0; for (let i = 0; i < YEAR; i++) sum += (S[i] + S[i + 1]) / 2; for (let d = 0; d < YEAR; d++) { out.push(sum / S[d] / (1 - whole)); sum += (S[d + YEAR] + S[d + YEAR + 1]) / 2 - (S[d] + S[d + 1]) / 2; } return out; }

// ---- the mean wait from every date
function wait(box, alt) {
  let spot = null, f; const p = plot(box, alt, (W) => {
    const H = 320, X = DATA.days; f = frame(W, H, [0, YEAR], [0, 210], { yticks: [0, 50, 100, 150, 200], left: 34, xticks: monthTicks(W), x: "today", y: "mean wait for the next storm, days" }); let s = f.s;
    s += fill(area(X.map(f.X), DATA.band[0].map(f.Y), DATA.band[1].map(f.Y)), "f4", 0.2) + line(`M${f.X(0)} ${f.Y(DATA.usual).toFixed(1)}H${f.X(YEAR)}`, "f1", 1.8, dashed) + line(path(X.map(f.X), DATA.wait.map(f.Y)), "f4", 2.6);
    const hi = Math.max(...DATA.rate), base = f.Y(0); s += fill(area(range(0, YEAR - 1, 1).map(f.X), DATA.rate.map(() => base), DATA.rate.map((r) => base - (r / hi) * 46)), "muted", 0.28); if (spot !== null) s += line(`M${f.X(X[spot]).toFixed(1)} ${f.T}V${base}`, "muted", 1) + dot(f.X(X[spot]), f.Y(DATA.wait[spot]), "f4", 5); return [H, s];
  });
  key(box, [["f4", "the season, with 90 %"], ["f1", "a rate that never changes"], ["muted", "how often storms come", "band"]]); const out = quiet(box), go = () => { p.redraw(); const i = spot ?? DATA.wait.indexOf(Math.min(...DATA.wait)); say(out, spot === null ? "The shortest wait: on " : "On ", `${dayWords(DATA.days[i])} it's `, [`${num(DATA.wait[i], 0)} days`], ` on average (${num(DATA.band[0][i], 0)} to ${num(DATA.band[1][i], 0)}). ${spot === null ? "Touch a date." : ""}`); };
  hover(p.svg, (x) => { spot = nearest(clamp(((x - f.X(0)) / (f.X(YEAR) - f.X(0))) * YEAR, 0, YEAR)); go(); }, () => { spot = null; go(); }); go();
}

// ---- the whole law of the wait, in steps of ten days
function law(box, alt) {
  const tools = make("div", box, "tools"), day = slider(tools, "Today is", 0, 364, 1, 243, dayWords), step = 15, LONG = 540;
  const p = plot(box, alt, (W) => {
    const S = quiet_until(day.value, 1, LONG), H = 290, f = frame(W, H, [0, LONG], [0, 0.26], { yticks: [], left: 34, xticks: [0, 120, 240, 360, 480].map((v) => [v, v]), x: "days until the next storm", y: `chance for each ${step} days, %` }), w = f.X(step) - f.X(0) - 1.5; let s = f.s + rows(f, W, [0, 0.1, 0.2].map((v) => [v, num(100 * v, 0)]));
    for (let a = 0; a < LONG; a += step) { const v = S[a] - S[a + step]; s += `<rect x="${(f.X(a) + 0.75).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)" opacity="0.8"/>`; }
    const m = meanWaits(1)[day.value], half = S.findIndex((v) => v <= 0.5); return [H, s + line(`M${f.X(m).toFixed(1)} ${f.Y(0)}V${f.Y(0.24)}`, "f1", 2, dashed) + line(`M${f.X(half).toFixed(1)} ${f.Y(0)}V${f.Y(0.24)}`, "ink", 1.6)];
  });
  key(box, [["f4", "chance", "band"], ["ink", "the median"], ["f1", "the mean"]]); const out = quiet(box), go = () => { day.put(); p.redraw(); const S = quiet_until(day.value, 1, LONG); say(out, "The mean is ", [`${num(meanWaits(1)[day.value], 0)} days`], `, and half of the waits are over after ${S.findIndex((v) => v <= 0.5)}.`); }; day.input.oninput = go; go();
}

// ---- the record
function record(box, alt) {
  let spot = null, f; const X = DATA.days, inside = X.filter((_, i) => DATA.real[i] >= DATA.wait[i] + DATA.off[0][i] && DATA.real[i] <= DATA.wait[i] + DATA.off[1][i]).length;
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [0, YEAR], [0, 230], { yticks: [0, 50, 100, 150, 200], left: 34, xticks: monthTicks(W), x: "today", y: "mean wait, days" }); const at = (k) => DATA.wait.map((v, i) => f.Y(v + DATA.off[k][i])); let s = f.s + fill(area(X.map(f.X), at(0), at(1)), "muted", 0.25) + line(path(X.map(f.X), DATA.wait.map(f.Y)), "f4", 2.4); X.forEach((x, i) => (s += dot(f.X(x), f.Y(DATA.real[i]), "ink", i === spot ? 5 : 2.6))); return [H, s]; });
  key(box, [["ink", "the record", "dot"], ["f4", "the season's rate"], ["muted", "90 % of made records", "band"]]); const out = quiet(box), go = () => { p.redraw(); if (spot === null) say(out, [`${inside} of ${X.length} dates`], " are inside the band. Touch one."); else say(out, `From ${dayWords(X[spot])} on the ${DATA.years} years had to wait `, [`${num(DATA.real[spot], 0)} days`], ` on average. The rate says ${num(DATA.wait[spot], 0)}.`); };
  hover(p.svg, (x) => { spot = nearest(clamp(((x - f.X(0)) / (f.X(YEAR) - f.X(0))) * YEAR, 0, YEAR)); go(); }, () => { spot = null; go(); }); go();
}

// ---- the same season, for storms that are rarer or more common: the wait as a share of the usual one
function rarer(box, alt) {
  const tools = make("div", box, "tools"), often = slider(tools, "Storms a year", -1.3, 1.7, 0.05, Math.log10(MEAN), (v) => num(10 ** v, 10 ** v < 1 ? 2 : 1)), xs = range(0, YEAR - 1, 1); let m, n;
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, YEAR], [Math.log2(0.25), Math.log2(3)], { yticks: [], left: 40, xticks: monthTicks(W), x: "today", y: "mean wait, times the usual one" }), Y = (v) => f.Y(Math.log2(clamp(v, 0.25, 3))); return [H, f.s + rows(f, W, [0.25, 0.5, 1, 2].map((v) => [Math.log2(v), v])) + line(path(xs.map(f.X), DATA.rate.map((r) => Y(MEAN / r))), "muted", 1.6, dashed) + line(path(xs.map(f.X), m.map((v) => Y((v * n) / YEAR))), "f4", 2.6)]; });
  key(box, [["f4", "the mean wait"], ["muted", "one over the rate of today"]]); const out = quiet(box), go = () => { often.put(); n = 10 ** often.value; m = meanWaits(n / MEAN); p.redraw(); const lo = Math.min(...m), hi = Math.max(...m); say(out, `Usually ${num(YEAR / n, 0)} days. Between `, [`${num(lo, 0)} and ${num(hi, 0)} days`], `, and shortest on ${dayWords(m.indexOf(lo))}.`); }; often.input.oninput = go; go();
}

const FIGURES = { wait, law, record, rarer };
