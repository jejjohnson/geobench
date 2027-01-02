// ---- tutorial 27.1: leaks by the hour of the day and by the season
const D = DATA, S = D.site, HOURS = range(0, 23, 1).map((h) => h + 0.5), clockTicks = [0, 6, 12, 18].map((h) => [h, `${h}:00`]), at_ = (h) => `${h}:00`, hourly = (v) => [...v], waveAt = (w, h) => w.mean * (1 + w.tall * Math.cos((2 * Math.PI * (h - w.peak)) / 24));
const someShares = (...v) => v.map((q) => [q, pc(q, 0)]);

// one look a day at an hour that you choose
function clock(box, alt) {
  const A = S.all, fine = range(0, 24, 0.5); let h = 10; const tools = make("div", box, "tools"), s = slider(tools, "The satellite passes at", 0, 23, 1, h, at_);
  const p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [0, 24], [0, 0.66], { yticks: [], left: 44, xticks: clockTicks, x: "hour of the day at the site", y: "share of the minutes with a leak" }); return [H, f.s + rules(f, W, someShares(0, 0.2, 0.4, 0.6)) + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(A.mean)}" y2="${f.Y(A.mean)}" stroke="var(--ink)" stroke-dasharray="5 4"/>` + fill(area(HOURS.map(f.X), A.ends[0].map(f.Y), A.ends[1].map(f.Y)), "f4", 0.16) + line(path(HOURS.map(f.X), A.share.map(f.Y)), "f4", 2.4) + line(path(fine.map(f.X), fine.map((t) => f.Y(waveAt(A, t)))), "f1", 2) + upright(f, H, f.X(h + 0.5), "muted") + dot(f.X(h + 0.5), f.Y(A.share[h]), "f4", 6)]; });
  key(box, [["f4", `the record, ${A.days} days, and its range`], ["f1", "one wave a day"], ["ink", "the mean of all hours"]]); const out = quiet(box), go = () => { h = s.value; s.put(); p.redraw(); say(out, `A perfect satellite that comes at ${at_(h)} every day sees a leak on `, [pc(A.share[h], 0)], ` of its passes (${pc(A.ends[0][h], 0)} to ${pc(A.ends[1][h], 0)}). The site leaks `, [pc(A.mean, 0)], ` of the time.`); }; s.input.addEventListener("input", go); go();
}

// the same leak at every hour, as the sensors read it
function air(box, alt) {
  const A = S.air; curves(box, alt, { x: HOURS, first: 15, ticks: clockTicks, xlab: "hour of the day at the site", ylab: "times the mean of the day", y: [0, 2], rows: [0, 0.5, 1, 1.5, 2].map((v) => [v, v ? short(v) : "0"]), lines: () => [{ y: A.signal, colour: "f4" }, { y: A.wind.map((v) => v / (A.wind.reduce((a, b) => a + b) / 24)), colour: "f3", dash: true }], keys: [["f4", "what the sensors would read, for a leak that never changes"], ["f3", "the wind"]], tell: (i) => [`From ${at_(i)} to ${at_(i + 1)} a steady leak reads `, [`${num(A.signal[i], 1)} times`], ` its mean. The wind blows at ${num(A.wind[i], 1)} m/s.`] });
}

// only leaks above a limit
function strong(box, alt) {
  const T = S.strong; views(box, T.map((t) => (t.least ? `from ${short(t.least)} kg/h` : "all rates")), 3, T.map((t) => (host) => curves(host, alt, { x: HOURS, first: 9, ticks: clockTicks, xlab: "hour of the day at the site", ylab: "share of the minutes with such a leak", y: [0, 0.62], rows: someShares(0, 0.2, 0.4, 0.6), lines: () => [{ y: t.share, lo: t.ends[0], hi: t.ends[1], colour: "f4" }, { y: HOURS.map((h) => waveAt(t, h)), colour: "f1", width: 1.8 }], keys: [["f4", `${t.leaks} leaks, and the range`], ["f1", "one wave a day"]], tell: (i) => [`From ${at_(i)} to ${at_(i + 1)}: on `, [pc(t.share[i], 0)], ` of the time (${pc(t.ends[0][i], 0)} to ${pc(t.ends[1][i], 0)}). The mean of the day is ${pc(t.mean, 0)}, and the wave is ${pc(t.tall, 0)} of it high (${pc(t.tall_ends[0], 0)} to ${pc(t.tall_ends[1], 0)}).`] })));
}

// one pass a day can't tell a tall wave from a busy site
function pairs(box, alt) {
  const P = S.pairs, one = S.passes.one, low = P.mean.map((m) => (m * one.ends[0]) / one.share), high = P.mean.map((m) => (m * one.ends[1]) / one.share);
  curves(box, alt, { x: P.tall, first: 0, ticks: someShares(0, 0.2, 0.4, 0.6), xlab: "height of the daily wave, of the mean", ylab: "share of the time with a leak", y: [0, 0.8], rows: someShares(0, 0.25, 0.5, 0.75), lines: () => [{ y: P.mean, lo: low, hi: high, colour: "f4" }], more: (f) => dot(f.X(S.all.tall), f.Y(S.all.mean), "f1", 6), keys: [["f4", "all pairs that fit one pass a day at 10:30"], ["f1", "the truth", "dot"]], tell: (i) => [`If the wave is ${pc(P.tall[i], 0)} high, the same passes mean that the site leaks `, [pc(P.mean[i], 0)], " of the time."] });
}

// landfills by the month
function season(box, alt) {
  const L = D.landfills, M = L.months, X = range(0, 11, 1).map((m) => (m + 0.5) / 12), times = (v) => Math.exp(v), C = L.curve;
  curves(box, alt, { x: C.year, first: 0, ticks: [[0.04, "Jan"], [0.29, "Apr"], [0.54, "Jul"], [0.79, "Oct"]], xlab: "month (south of the equator, half a year later)", ylab: "rate over the landfill's own mean", y: [0.7, 1.35], rows: [0.8, 1, 1.2].map((v) => [v, short(v)]), lines: () => [{ y: C.mean.map(times), lo: C.ends[0].map(times), hi: C.ends[1].map(times), colour: "f1" }], more: (f) => M.mean.map((v, k) => `<line x1="${f.X(X[k])}" x2="${f.X(X[k])}" y1="${f.Y(times(v - 1.645 * M.error[k]))}" y2="${f.Y(times(v + 1.645 * M.error[k]))}" stroke="var(--f4)" stroke-width="2"/>` + dot(f.X(X[k]), f.Y(times(v)), "f4", 4)).join(""), keys: [["f4", "mean of each month", "dot"], ["f1", "one wave a year, and its range"]], tell: (i) => { const m = clamp(Math.floor(C.year[i] * 12), 0, 11); return [`${MONTHS[m]} (${M.looks[m]} plumes): `, [`${num(times(M.mean[m]), 2)} times`], ` a landfill's own mean. The wave says ${num(times(C.mean[i]), 2)} (${num(times(C.ends[0][i]), 2)} to ${num(times(C.ends[1][i]), 2)}).`]; } });
}

const FIGURES = { clock, air, strong, pairs, season };
