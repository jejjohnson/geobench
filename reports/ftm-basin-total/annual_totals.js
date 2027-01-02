// ---- tutorial 29.2: a year from a few snapshots
const D = DATA, C = D.campaigns;

// ---- six campaigns and three error bars for each
function six(box, alt) {
  const K = [["readings", "errors of the readings"], ["leaks", "other leaks"], ["days", "other days"]];
  swap(box, K.map(([, w]) => w), 0, (host, k) => { const [n] = K[k]; rowsOf(host, alt, C.map((c) => ({ words: c.name, half: c.rate, likely: [c[n][0], c[n][2]], c, colour: "f1" })), { first: 3, x: [0, 40], ticks: step(0, 40, 10), xlab: "t/h from the square, leaks above 100 kg/h", tell: (r) => [`${r.words}: `, [th(r.half)], `, ${from(r.c[n])} if ${["only the readings are off", "other leaks had been on", "other days had been flown"][k]}. ${r.c.plumes} plumes, ${num(r.c.looks, 1)} looks at each place.`] }); });
}

// ---- the days of one campaign
function days(box, alt) {
  swap(box, C.map((c) => c.name), 5, (host, k) => { const c = C[k], all = c.daily.filter((d) => d.rate != null), p = plot(host, alt, (W) => { const H = 230, f = frame(W, H, [-0.5, all.length - 0.5], [0, 92], { yticks: [0, 30, 60, 90], left: 30, xticks: all.map((d, i) => [i, all.length > 7 && i % 2 ? "" : d.day.slice(5).replace("-", "/")]), x: "month/day", y: "t/h" }), w = Math.min(34, (W - 40) / all.length - 6);
      return [H, f.s + all.map((d, i) => `<rect x="${f.X(i) - w / 2}" width="${w}" y="${f.Y(d.rate)}" height="${f.Y(0) - f.Y(d.rate)}" fill="var(--f1)" opacity="${0.25 + 0.75 * d.share}"/>`).join("") + stroke(f.L, f.Y(c.rate), W - 6, f.Y(c.rate), "ink", 1.6, 'stroke-dasharray="5 4"')]; }); const out = quiet(host), v = all.map((d) => d.rate); say(out, `${c.name}: single days say `, [`${num(Math.min(...v), 0)} to ${num(Math.max(...v), 0)} t/h`], `, all days together ${th(c.rate)} (dashed). A pale bar covered little of the square.`); });
}

// ---- the mean of a survey over the truth
function means(box, alt) {
  const tools = make("div", box, "tools"), t2 = make("div", box, "tools"), host = make("div", box), G = D.games, N = G.sites.draws.map((d) => d.count); let who = "sites", p; const s = slider(t2, "surveyed", 0, N.length - 1, 1, 4, (v) => count(N[v]));
  p = plot(host, alt, (W) => { const d = G[who].draws[s.value], H = 210, top = Math.max(...d.bins) * 1.1, f = frame(W, H, [0, 3], [0, top], { yticks: [], left: 8, xticks: [[0, "0"], [1, "1 = true"], [2, "2"], [3, "3"]], x: "the survey's mean over the true one", y: "how often" }), w = 3 / d.bins.length; return [H, f.s + d.bins.map((v, k) => `<rect x="${f.X(k * w) + 0.5}" width="${f.X(w) - f.X(0) - 1}" y="${f.Y(v)}" height="${f.Y(0) - f.Y(v)}" fill="var(--${(k + 0.5) * w < 1 ? "f4" : "f1"})"/>`).join("") + upright(f, H, f.X(1))]; }); const out = quiet(box);
  const go = () => { p.redraw(); const d = G[who].draws[s.value]; say(out, `${count(d.count)} ${who === "sites" ? "sites" : "leaks"}: `, [`${pc(d.below, 0)} of the surveys come out too low`], `. 9 of 10 lie between ${num(d.range[0], 2)} and ${num(d.range[2], 2)} times the truth.`); };
  sliding([s], go); pick(tools, ["all sites of the basin", "leaks the plane can see"], 0, (k) => { who = ["sites", "leaks"][k]; go(); });
}

// ---- what a number of snapshots says about the year
function year(box, alt) {
  const tools = make("div", box, "tools"), r = slider(tools, "a snapshot says", 5, 50, 1, 20, (v) => `${v} t/h`), host = make("div", box), F = D.moves.factor, Y = 8.76;
  const p = plot(host, alt, (W) => { const H = F.length * 40 + 44, f = frame(W, H, [0, 1000], [0, F.length], { yticks: [], left: 96, top: 6, xticks: step(0, 1000, 250, count), x: "thousand tonnes a year", y: " " }); return [H, f.s + F.map((q, k) => { const y = 26 + k * 40, v = q.range.map((x) => x * r.value * Y); return text(90, y + 4, q.count > 1 ? `${q.count} snapshots` : "one snapshot", "end", "ink") + `<line x1="${f.X(v[0])}" x2="${f.X(Math.min(v[2], 1000))}" y1="${y}" y2="${y}" stroke="var(--f1)" stroke-width="8" opacity="0.35" stroke-linecap="round"/>` + dot(f.X(r.value * Y), y, "f1", 5); }).join("")]; }), out = quiet(box);
  const go = () => { p.redraw(); const a = F[0].range, v = r.value * Y; say(out, `${r.value} t/h is `, [`${count(round2(v))} thousand tonnes a year`], `, if it never changes. From one campaign the year could be ${count(round2(a[0] * v))} to ${count(round2(a[2] * v))}.`); }; sliding([r], go); go();
}

const FIGURES = { six, days, means, year };
