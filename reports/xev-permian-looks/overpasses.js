// ---- a year of flights: Sentinel-2 f4, both satellites f3, a clear sky full, a cloudy one hollow
const WHO = [["sentinel2", "Sentinel-2"], ["both", "With Landsat"]], MONTHS = [[0, "Jan"], [91, "Apr"], [182, "Jul"], [274, "Oct"]], lasts = (d) => (d < 1 ? `${num(24 * d, 24 * d < 10 ? 1 : 0)} hours` : `${num(d, d < 10 ? 1 : 0)} days`);
const kept = (F, t, d) => { let miss = 1; F.days.forEach((x, i) => { if (x >= t && x <= t + d) miss *= F.cloud[i]; }); return 1 - miss; };

// ---- the chance that an event is seen, by the day on which it starts
function year(box, alt) {
  let who = "sentinel2", show = false; const pick = choose(box, WHO, who, (k) => { who = k; if (show) go(); }), tools = make("div", box, "tools"), long = slider(tools, "The event lasts", lg(0.1), lg(30), 0.01, lg(3), (v) => lasts(10 ** v)), ts = range(0, 366, 0.25); let ys;
  const p = plot(box, alt, (W) => {
    const F = DATA.flights[who], H = 300, f = frame(W, H, [0, 366], [-0.3, 1], { yticks: [], left: 46, top: 28, xticks: MONTHS, x: "2024, the day on which the event starts", y: "chance that a flight sees it" }), px = ts.map(f.X); ys = ts.map((t) => kept(F, t, 10 ** long.value));
    return [H, f.s + rows(f, W, PERCENT) + fill(area(px, ys.map(() => f.Y(0)), ys.map(f.Y)), "f4", 0.55) + F.days.map((d, i) => `<line x1="${f.X(d).toFixed(1)}" x2="${f.X(d).toFixed(1)}" y1="${f.Y(-0.24).toFixed(1)}" y2="${f.Y(-0.08).toFixed(1)}" stroke="var(--ink)" stroke-width="2" opacity="${(0.12 + 0.88 * (1 - F.cloud[i])).toFixed(2)}"/>`).join("")];
  });
  key(box, [["ink", "a flight: the paler, the cloudier"], ["f4", "chance that the event is seen", "band"]]); const out = quiet(box), go = () => { long.put(); p.redraw(); say(out, `Events of ${lasts(10 ** long.value)} are seen in `, [pct(ys.reduce((a, b) => a + b, 0) / ys.length)], ` of the cases. ${count(DATA.flights[who].days.length)} flights, ${pct(DATA.flights[who].mean_cloud)} of the sky in cloud on average.`); }; long.input.oninput = go; show = true; pick();
}

// ---- the share seen, by how long the event lasts
function lengths(box, alt) {
  let spot = null, f; const L = DATA.lengths.map(lg), of = (k, x) => { let i = 0; while (i < L.length - 2 && L[i + 1] < x) i++; const w = clamp((x - L[i]) / (L[i + 1] - L[i]), 0, 1), v = DATA.coverage[k]; return v[i] * (1 - w) + v[i + 1] * w; };
  const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [L[0], L[L.length - 1]], [0, 1], { yticks: [], left: 46, top: 28, xticks: [[lg(1 / 24), "1 h"], [lg(0.25), "6 h"], [0, "1 day"], [lg(5), "5"], [lg(28), "28"]], x: "how long the event lasts", y: "share of the events that are seen" }); const px = L.map(f.X); let s = f.s + rows(f, W, PERCENT) + line(path(px, DATA.no_clouds.sentinel2.map(f.Y)), "f4", 1.4, dashed) + line(path(px, DATA.coverage.both.map(f.Y)), "f3", 2.4) + line(path(px, DATA.coverage.sentinel2.map(f.Y)), "f4", 2.4);
    if (spot !== null) s += `<line x1="${f.X(spot)}" x2="${f.X(spot)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>` + dot(f.X(spot), f.Y(of("sentinel2", spot)), "f4", 5) + dot(f.X(spot), f.Y(of("both", spot)), "f3", 5); return [H, s];
  });
  key(box, [["f4", "Sentinel-2"], ["f4", "without any cloud (dashed)"], ["f3", "with Landsat"]]); const out = quiet(box), go = () => { p.redraw(); const x = spot ?? 0; say(out, `An event of ${lasts(10 ** x)}: Sentinel-2 sees `, [pct(of("sentinel2", x))], ", with Landsat ", [pct(of("both", x))], "."); }; hover(p.svg, (x) => { spot = clamp(f.back(x), L[0], L[L.length - 1]); go(); }, () => { spot = null; go(); }); go();
}

// ---- a made year, counted and corrected
function corrected(box, alt) {
  const p = plot(box, alt, (W) => { const D = DATA.made, H = 170, f = frame(W, H, [0, 0.8], [1.6, -0.7], { yticks: [], left: 12, xticks: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, num(v, 1)]), x: "events a day", y: " " }); let s = f.s + `<line x1="${f.X(D.rate)}" x2="${f.X(D.rate)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" ${dashed}/>`; [["events counted, divided by the days", D.counted, "f1"], ["corrected with the schedule and the clouds", D.corrected, "f4"]].forEach(([w, v, c], i) => { const y = f.Y(i) + 8; s += label(14, y - 12, w) + across(f.X(v[0]), f.X(v[2]), y, c, 3) + dot(f.X(v[1]), y, c, 5.5); }); return [H, s]; });
  say(quiet(box), "The truth is ", [`${num(DATA.made.rate, 1)} a day`], ` (dashed). Counting gives ${num(DATA.made.counted[1], 2)}, the corrected rate `, [num(DATA.made.corrected[1], 2)], ".");
}

// ---- the same sources with fewer looks
function fewer(box, alt) {
  let what = "hours", show = false; const pick = choose(box, [["hours", "How long a spell lasts"], ["duty", "Share of the time on"]], what, (k) => { what = k; if (show) go(); }), NAMES = DATA.left.map((q) => (q.every ? `one in ${q.every === 0.5 ? "half a day" : `${q.every} days`}` : "every look"));
  const p = plot(box, alt, (W) => { const long = what === "hours", H = 300, f = frame(W, H, [-0.5, 2.5], long ? [lg(0.15), lg(3000)] : [0, 1], { yticks: [], left: 52, xticks: NAMES.map((n, i) => [i, n]), x: "looks that are kept", y: long ? "a spell lasts" : "share of the time on" }); let s = f.s + rows(f, W, long ? [[0, "1 h"], [lg(24), "1 day"], [lg(240), "10 days"], [lg(2400), "100"]] : PERCENT); DATA.left.forEach((q, i) => [["f4", 0, -9], ["f1", 1, 9]].forEach(([c, k, off]) => { const v = q[what][k].map((a) => f.Y(long ? lg(Math.max(a, 0.15)) : a)), x = f.X(i) + off; s += span(x, v[0], v[2], c, 3) + dot(x, v[1], c, 5.5); })); return [H, s]; });
  key(box, [["f4", "the steady kind", "dot"], ["f1", "the flickering kind", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const v = DATA.left.map((q) => q[what][1]); what === "hours" ? say(out, "The spells of the flickering kind last ", [hoursOf(v[0][1])], " with every look, and ", [hoursOf(v[2][1])], ` when the looks are ${DATA.left[2].every} days apart or more.`) : say(out, "The share of the time on of the flickering kind goes from ", [pct(v[0][1])], " to ", [pct(v[2][1])], "."); }; show = true; pick();
}

const FIGURES = { year, lengths, corrected, fewer };
