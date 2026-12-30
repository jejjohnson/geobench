const YEAR = 365, monthAt = MONTH.map((m, k) => [(Date.UTC(2001, k, 1) - Date.UTC(2001, 0, 1)) / 864e5, m]);
const dayName = (d) => dayWords(dateOf("2001-01-01", Math.round(d)));
const someMonths = (W) => monthAt.filter((_, k) => k % (W < 500 ? 3 : 1) === 0);

// ---- one equation: the start decides the year
function start(box, alt) {
  const S = DATA.side, n = S.length, tools = make("div", box, "tools"), out = quiet(box), a = slider(tools, "first number of the start", S[0], S[n - 1], 0.1, 1, (v) => num(v, 1)), b = slider(tools, "second number of the start", S[0], S[n - 1], 0.1, 0, (v) => num(v, 1)); let now;
  const xs = DATA.fan[0].map((_, k) => k * DATA.each + 0.5), top = Math.max(...DATA.fan.flatMap((c) => c.slice(Math.round(60 / DATA.each)))) * 1.05, cap = (v) => Math.min(v, top);   // a few starts begin with a burst in January, which is cut off
  // between the solved starts: the logarithms of the rates, weighted by how close they are
  const solve = () => { const at = (v) => { const u = ((v - S[0]) / (S[n - 1] - S[0])) * (n - 1), k = Math.min(n - 2, Math.floor(u)); return [k, u - k]; }, [i, p] = at(+a.value), [j, q] = at(+b.value), lg = (r, c) => DATA.fan[r * n + c]; now = xs.map((_, d) => Math.exp((1 - p) * (1 - q) * Math.log(lg(i, j)[d]) + p * (1 - q) * Math.log(lg(i + 1, j)[d]) + (1 - p) * q * Math.log(lg(i, j + 1)[d]) + p * q * Math.log(lg(i + 1, j + 1)[d]))); };
  const p = plot(box, alt, (W) => { const H = 260, f = frame(W, H, [0, YEAR], [0, top], { yticks: [0, 1, 2, 3, 4, 5].filter((v) => v < top), top: 26, left: 30, xticks: someMonths(W), x: " ", y: "events a day" }); return [H, f.s + DATA.fan.map((c) => line(path(xs.map(f.X), c.map((v) => f.Y(cap(v)))), "f3", 0.9, 'opacity="0.35"')).join("") + line(path(xs.map(f.X), now.map((v) => f.Y(cap(v)))), "f1", 2.8)]; });
  key(box, [["f1", "your start"], ["f3", "other starts, same equation"]]); const go = () => { solve(); p.redraw(); const k = now.indexOf(Math.max(...now)), sum = now.reduce((s, v) => s + v, 0) * DATA.each; say(out, "This year is at its highest around ", [dayName(xs[k])], `, with about ${num(sum, 0)} events in all.`); };
  for (const q of [a, b]) q.input.oninput = () => { q.put(); go(); }; go();
}

// ---- a made year that the model has not seen: what it expects after so many days
function read(box, alt) {
  let y = 0, show = false; const pick = choose(box, DATA.years.map((_, k) => [k, `Year ${k + 1}`]), y, (k) => { y = k; if (show) go(); }), tools = make("div", box, "tools"), out = quiet(box), R = DATA.read, i = slider(tools, "read until", 0, R.length - 1, 1, 5, (v) => (R[v] ? dayName(R[v] - 1) : "nothing yet"));
  const xs = DATA.years[0].rate.map((_, k) => k * DATA.each + 0.5), top = Math.max(...DATA.years.flatMap((o) => [...o.rate, ...o.counts.map((c) => c / DATA.sums)])) * 1.05, cap = (v) => Math.min(v, top);
  const p = plot(box, alt, (W) => {
    const H = 280, o = DATA.years[y], till = R[i.value], [mid, low, high] = o.rows[i.value], f = frame(W, H, [0, YEAR], [0, top], { yticks: [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5].filter((v) => v < top), digits: 1, top: 26, left: 38, xticks: someMonths(W), x: " ", y: "events a day" }), X = xs.map(f.X); let s = f.s;
    o.counts.forEach((c, k) => { const a = k * DATA.sums, b = Math.min(YEAR, a + DATA.sums); if (c) s += `<rect x="${f.X(a).toFixed(1)}" y="${f.Y(c / DATA.sums).toFixed(1)}" width="${(f.X(b) - f.X(a) - 0.8).toFixed(1)}" height="${(f.Y(0) - f.Y(c / DATA.sums)).toFixed(1)}" fill="var(--ink)" opacity="${b <= till ? 0.55 : 0.12}"/>`; });
    s += fill(area(X, low.map((v) => f.Y(cap(v))), high.map((v) => f.Y(cap(v)))), "f1", 0.2) + line(path(X, mid.map((v) => f.Y(cap(v)))), "f1", 2.4) + line(path(X, o.rate.map(f.Y)), "f4", 1.8, 'stroke-dasharray="5 4"') + line(`M${f.X(till).toFixed(1)} ${f.Y(0)}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  key(box, [["ink", "events, week by week"], ["f1", "the rate, 90 % range"], ["f4", "the true rate"]]); const go = () => { p.redraw(); const o = DATA.years[y], [mid] = o.rows[i.value], till = R[i.value], rest = xs.reduce((s, x, k) => s + (x > till ? mid[k] * DATA.each : 0), 0); say(out, till ? `After ${till} days` : "Before the first day", ", the model expects ", [`${num(rest, 0)} more events`], ` and ${o.left[i.value]} came.`); };
  i.input.oninput = () => { i.put(); go(); }; show = true; pick();
}

const FIGURES = { start, read };
