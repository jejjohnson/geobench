// ---- tutorial 22.2: the fires ink, hectares f1, the rate f4
const WAYS = { thirst: ["Thirst of the air", "hPa", 0], wind: ["Wind", "m/s", 1], hour: ["Hour of the day", "UTC", 0] }, SIZES = { 10: "10", 100: "100", 1000: "1,000" };

// ---- fires a day and hectares a day
function calendar(box, alt) {
  const R = DATA.record, Y = range(2001, 2015, 1); let y = 2003, d = 0; const top = make("div", box, "group"), s = slider(top, "Year:", 2001, 2015, 1, y, (v) => `${v}`);
  const at0 = (v) => Math.round((v - 2001) * 365.25 - 0.4), p = plot(box, alt, (W) => { const H = 330, i = at0(y), n = Math.min(365, R.fires.length - i), a = R.fires.slice(i, i + n), b = R.area.slice(i, i + n), X = (v) => 44 + (v / 365) * (W - 50); let out = text(0, 11, "fires a day", "start") + text(0, 171, "hectares burned by the fires of that day", "start"); const F = (v) => 145 - (v / 220) * 125, G = (v) => 310 - (v / 110000) * 130; for (const v of [0, 100, 200]) out += `<line x1="44" x2="${W - 6}" y1="${F(v)}" y2="${F(v)}" stroke="var(--rule)"/>` + text(38, F(v) + 4, v, "end"); for (const v of [0, 50000, 100000]) out += `<line x1="44" x2="${W - 6}" y1="${G(v)}" y2="${G(v)}" stroke="var(--rule)"/>` + text(38, G(v) + 4, v ? `${v / 1000}k` : "0", "end"); a.forEach((v, k) => { if (v) out += line(`M${X(k).toFixed(1)} ${F(0)}V${F(v).toFixed(1)}`, "ink", 1.2, 'opacity="0.6"'); }); b.forEach((v, k) => { if (v) out += line(`M${X(k).toFixed(1)} ${G(0)}V${G(v).toFixed(1)}`, "f1", 1.6); }); [0, 2, 4, 6, 8, 10].forEach((m) => { out += text(X(m * 30.4 + 15), 326, MONTHS[m]); }); return [H, out]; });
  const out = quiet(box), go = () => { p.redraw(); const i = at0(y), b = R.area.slice(i, i + 365), sum = b.reduce((u, v) => u + v, 0), order = [...b].sort((u, v) => v - u); let c = 0, k = 0; while (c < sum / 2) c += order[k++]; say(out, `${y}: ${count(sum)} ha burned, `, [`half of it in fires that began on ${k} ${k === 1 ? "day" : "days"}`], "."); }; s.input.oninput = () => { y = s.value; s.put(); go(); }; go();
}

// ---- the chance to pass a size, along the weather
function chances(box, alt) {
  let k = "thirst", show = false; const pick = choose(box, Object.entries(WAYS).map(([a, b]) => [a, b[0]]), k, (v) => { k = v; if (show) go(); }), C = { 10: "f4", 100: "f2", 1000: "f1" };
  const p = plot(box, alt, (W) => { const H = 280, D = DATA.ways[k], keep = D.at.map((_, i) => i).filter((i) => D.many[i] > 300), f = frame(W, H, k === "hour" ? [0, 23] : [Math.min(...D.at) * 0.9, Math.max(...D.at) * 1.04], [Math.log(0.0002), Math.log(0.5)], { yticks: [], left: 50, xticks: (k === "thirst" ? [10, 20, 30, 40, 50] : k === "wind" ? [2, 4, 6] : [0, 6, 12, 18]).map((v) => [v, v]), x: WAYS[k][1], y: "share of the fires that pass a size" }); return [H, f.s + rows(f, W, [0.001, 0.01, 0.1].map((v) => [Math.log(v), `${v * 100} %`])) + Object.keys(SIZES).map((a) => { const some = keep.filter((i) => D[`over${a}`][i] > 0); return line(path(some.map((i) => f.X(D.at[i])), some.map((i) => f.Y(Math.log(D[`over${a}`][i])))), C[a], 2.2) + some.map((i) => dot(f.X(D.at[i]), f.Y(Math.log(D[`over${a}`][i])), C[a], 3.2)).join(""); }).join("")]; });
  key(box, Object.entries(SIZES).map(([a, w]) => [C[a], `${w} ha`])); const out = quiet(box), go = () => { p.redraw(); const D = DATA.ways[k], v = D.over100, n = v.length - 1; if (k === "hour") { say(out, `Of the fires that begin at 14 h, `, [`${num(100 * v[14], 1)} % pass 100 ha`], `, and of those that begin at 22 h, ${num(100 * v[22], 1)} %.`); return; } say(out, `From the lowest tenth to the highest the share above 100 ha goes from ${num(100 * v[0], 1)} % to `, [`${num(100 * v[n], 1)} %`], `, and above 1,000 ha from ${num(100 * D.over1000[0], 2)} % to ${num(100 * D.over1000[n], 2)} %.`); }; show = true; pick();
}

// ---- what is worth knowing when a fire begins
function worth(box, alt) {
  let a = "100", show = false; const pick = choose(box, Object.entries(SIZES).map(([v, w]) => [v, `${w} ha`]), a, (v) => { a = v; if (show) go(); }), R = [["place", "the place", "f1"], ["season", "+ time of the year", "f3"], ["weather", "+ weather of the day", "f4"], ["hour", "+ hour", "f4"]];
  const p = plot(box, alt, (W) => { const H = 150, L = 140, D = DATA.passing[a].top, X = (v) => L + v * (W - L - 40); return [H, `<line x1="${X(DATA.top).toFixed(1)}" x2="${X(DATA.top).toFixed(1)}" y1="4" y2="124" stroke="var(--muted)" stroke-dasharray="4 4"/>` + text(X(DATA.top), 140, "chance") + R.map(([k, w, c], i) => text(L - 6, 24 + i * 28, w, "end", "ink") + `<rect x="${L}" y="${12 + i * 28}" height="17" width="${(X(D[k]) - L).toFixed(1)}" fill="var(--${c})"/>` + text(X(D[k]) + 5, 25 + i * 28, pct(D[k]), "start", "ink")).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const D = DATA.passing[a]; say(out, `${count(D.came)} of the ${count(DATA.hidden)} hidden fires passed ${SIZES[a]} ha. The tenth of the fires that looked worst at the start holds `, [pct(D.top.weather)], " of them if you know the weather, and ", pct(D.top.place), " if you know the place."); }; show = true; pick();
}

// ---- watch some boxes on some days
function watch(box, alt) {
  let k = "hectares", show = false; const pick = choose(box, [["map", "Same boxes, every day"], ["fires", "Most fires expected"], ["hectares", "Most hectares expected"]], k, (v) => { k = v; if (show) go(); }), Y = ["2011", "2012", "2013", "2014", "2015"];
  const p = plot(box, alt, (W) => { const H = 210, G = DATA.guard[k], all = [...Y.map((y) => [y, G.years[y]]), ["all five", G.area[0]]], f = frame(W, H, [-0.6, 5.6], [0, 0.8], { yticks: [], left: 40, xticks: all.map(([y], i) => [i, y]), x: " ", y: "share of the hectares that you watched" }), w = ((W - 46) / 6) * 0.66; return [H, f.s + rows(f, W, [0, 0.25, 0.5, 0.75].map((v) => [v, pct(v)])) + all.map(([, v], i) => `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${i === 5 ? "f1" : "muted"})" opacity="${i === 5 ? 1 : 0.5}"/>` + text(f.X(i), f.Y(v) - 5, pct(v), "middle", "ink")).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const G = DATA.guard[k]; say(out, `With 2 % of all boxes and days you see ${pct(G.fires[0])} of the fires and `, [`${pct(G.area[0])} of the hectares`], "."); }; show = true; pick();
}

// ---- the hectares of each year
function years(box, alt) {
  let k = "weather", show = false; const pick = choose(box, [["none", "One law"], ["place", "The place"], ["weather", "And the weather"]], k, (v) => { k = v; if (show) go(); }), Y = Object.keys(DATA.sums), low = 10000, high = 700000;
  const p = plot(box, alt, (W) => { const H = 52 + Y.length * 19, f = frame(W, H, [Math.log(low), Math.log(high)], [Y.length - 0.4, -0.6], { yticks: [], left: 40, xticks: [10000, 30000, 100000, 300000].map((v) => [Math.log(v), count(v)]), x: "hectares burned in the year", y: " " }); return [H, f.s + Y.map((y, i) => { const S = DATA.sums[y], [a, m, b] = S[k], ok = S.came >= a && S.came <= b; return text(34, f.Y(i) + 4, y, "end", "ink") + line(`M${f.X(Math.log(a)).toFixed(1)} ${f.Y(i)}H${f.X(Math.log(b)).toFixed(1)}`, "f4", 7, 'opacity="0.35"') + line(`M${f.X(Math.log(m)).toFixed(1)} ${f.Y(i) - 4}v8`, "f4", 2) + dot(f.X(Math.log(S.came)), f.Y(i), ok ? "ink" : "f1", 4); }).join("")]; });
  key(box, [["f4", "90 % range, from the other years", "band"], ["ink", "came, inside", "dot"], ["f1", "came, outside", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const S = DATA.sums["2003"]; say(out, [`${DATA.inside[k]} of 15 years`], ` lie inside. For 2003 the range is ${count(S[k][0] / 1000)},000 to ${count(S[k][2] / 1000)},000 ha, and ${count(S.came / 1000)},000 burned.`); }; show = true; pick();
}

// ---- are neighbours alike?
function alike(box, alt) {
  const E = DATA.alike.none.edges, names = E.slice(0, -1).map((v, i) => `${v} to ${E[i + 1]}`), p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [-0.5, names.length - 0.5], [-0.05, 0.22], { yticks: [], left: 36, xticks: names.map((v, i) => [i, v]), x: "distance between two fires within 2 days, km", y: "correlation of the sizes" }), c = DATA.alike.none.chance; return [H, f.s + rows(f, W, [0, 0.1, 0.2].map((v) => [v, v])) + fill(`${area(names.map((_, i) => f.X(i)), c[0].map(f.Y), c[1].map(f.Y))}`, "muted", 0.25) + [["none", "ink"], ["place", "f1"], ["weather", "f4"]].map(([k, q]) => line(path(names.map((_, i) => f.X(i)), DATA.alike[k].seen.map(f.Y)), q, 2.2) + DATA.alike[k].seen.map((v, i) => dot(f.X(i), f.Y(v), q, 3.6)).join("")).join("")]; });
  key(box, [["ink", "sizes as they are"], ["f1", "less the place"], ["f4", "less the weather too"], ["muted", "chance", "band"]]); p.redraw(); const a = DATA.alike; say(quiet(box), "Under 2 km apart the correlation falls from ", [`${num(a.none.seen[0], 2)} to ${num(a.weather.seen[0], 2)}`], " when the law knows the place, the season and the weather.");
}

const FIGURES = { calendar, chances, worth, watch, years, alike };
