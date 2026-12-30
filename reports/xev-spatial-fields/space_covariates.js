// ---- tutorial 13.3: the height, the sea and the land in the mean of a Gaussian process
const S3 = DATA.stations, MANY3 = S3.names.length, deg = (v, d = 0) => `${num(v, d)} °C`, ALPS = DATA.alps, TWICE = (la, lo) => [2 * la, 2 * lo];   // `chart` draws cells of 0.25°, and these are half as wide
const heat3 = (v) => (v - 24) / 14, off3 = (v) => v / 5, LEVEL = [-1, 1, "10 °C", "38 °C"];
const dots3 = (f, colour, r = 4, picked = -1) => S3.lat.map((la, i) => bead(...spot(f, ALPS, ...TWICE(la, S3.lon[i])), i === picked ? 7 : r, `style="fill:${twoWays(clamp(colour(i), -1, 1))}" stroke="var(--ink)" stroke-width="${i === picked ? 2.4 : 0.6}"`)).join("");
const placed = (c) => `${num(ALPS.lat[c], 1)}° N, ${num(ALPS.lon[c], 1)}° E, ${num(ALPS.height[c], 0)} m`;

// ---- the hottest day against the height, with a slope by hand
function height(box, alt) {
  let i = null, f; const tools = make("div", box, "tools"), l = slider(tools, "°C per km of height", -12, 0, 0.1, 0, (v) => num(v, 1)), mean = (a) => a.reduce((x, y) => x + y, 0) / a.length, hs = S3.height.map((h) => h / 1000); let base, left;
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [0, 3200], [8, 42], { yticks: [10, 20, 30, 40], xticks: [0, 1000, 2000, 3000].map((v) => [v, num(v, 0)]), x: "height, m", y: "location of the hottest day, °C" }); let s = f.s + inBox("hh", f, W, H, line(`M${f.X(0)},${f.Y(base)}L${f.X(3200)},${f.Y(base + 3.2 * l.value)}`, "f1", 2.6)); hs.forEach((h, j) => { s += `<circle cx="${f.X(1000 * h).toFixed(1)}" cy="${f.Y(S3.middle[j]).toFixed(1)}" r="${j === i ? 6 : 3}" fill="var(--${j === i ? "f1" : "f4"})" opacity="${j === i ? 1 : 0.6}"/>`; }); return [H, s]; });
  const map = chart(box, "What the line leaves over at each station, on a map of the Alps", ALPS, () => [-1, 1, "−5 °C", "+5 °C", "what the line leaves over"], () => 0, (g) => dots3(g, (j) => off3(left[j]), 4, i));
  const out = quiet(box), go = () => { l.put(); base = mean(S3.middle) - l.value * mean(hs); left = S3.middle.map((m, j) => m - base - l.value * hs[j]); p.redraw(); map.redraw(); const sd = Math.sqrt(mean(left.map((v) => v * v))); if (i === null) say(out, "The line leaves over ", [deg(sd, 1)], " at a typical station. Turn the slope until it's smallest."); else say(out, `${S3.names[i]}, ${num(S3.height[i], 0)} m: ${deg(S3.middle[i], 1)}, and ${signed(left[i])} °C off the line. A typical station: `, [deg(sd, 1)], "."); };
  l.input.oninput = go; hover(p.svg, (x, y) => { let b = 1e9; hs.forEach((h, j) => { const d = Math.hypot(f.X(1000 * h) - x, f.Y(S3.middle[j]) - y); if (d < b) { b = d; i = j; } }); go(); }, () => {}); go();
}

// ---- the map of the Alps, without and with the height
function alps(box, alt) {
  let k = "none", c; const VIEWS = { none: "Without the height", height: "With the height", height_field: "What the field adds" }, show = choose(box, Object.entries(VIEWS), k, (v) => { k = v; go(); });
  const map = chart(box, alt, ALPS, () => (k === "height_field" ? [-1, 1, "−5 °C", "+5 °C", "the field, after the height"] : [...LEVEL, "location of the hottest day"]), (i) => (k === "height_field" ? off3 : heat3)(DATA.maps[k][i][0]), (f) => (k === "none" ? dots3(f, (i) => heat3(S3.middle[i]), 2.8) : "") + ringed(f, c));
  const out = quiet(box), go = () => { map.redraw(); const a = DATA.maps.none[c], b = DATA.maps.height[c]; say(out, `${placed(c)}. Without the height ${deg(a[0])} (${both(a, 0)}), with it `, [deg(b[0])], ` (${both(b, 0)}).`); }; map.onCell((i) => { c = i; go(); }); c = map.near(...TWICE(...DATA.ask)); show();
}

// ---- a cut from south to north
function section(box, alt) {
  const lons = [...new Set(ALPS.lon)].sort((a, b) => a - b), first = lons.reduce((b, v, i) => (Math.abs(v - DATA.ask[1]) < Math.abs(lons[b] - DATA.ask[1]) ? i : b), 0), tools = make("div", box, "tools"), l = slider(tools, "Longitude", 0, lons.length - 1, 1, first, (v) => `${num(lons[v], 1)}° E`); let j = null, f, cells = [];
  const load = () => { cells = ALPS.lon.map((v, i) => i).filter((i) => ALPS.lon[i] === lons[l.value]).sort((a, b) => ALPS.lat[a] - ALPS.lat[b]); }, LAT = [43.5, 48.5], ticks = [44, 45, 46, 47, 48].map((v) => [v, `${v}°`]);
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, LAT, [4, 42], { yticks: [10, 20, 30, 40], xticks: ticks, x: "latitude", y: "location of the hottest day, °C" }); const xs = cells.map((c) => f.X(ALPS.lat[c])); let s = f.s; for (const [k, c] of [["none", "f1"], ["height", "f4"]]) { const v = cells.map((i) => DATA.maps[k][i]); s += `<path d="${path(xs, v.map((r) => f.Y(r[2])))}L${path([...xs].reverse(), [...v].reverse().map((r) => f.Y(r[1]))).slice(1)}Z" fill="var(--${c})" opacity="0.2"/>` + line(path(xs, v.map((r) => f.Y(r[0]))), c, 2.4); } if (j !== null && j < cells.length) s += upright(f, H, xs[j], "muted"); return [H, s]; });
  const q = plot(box, "The height of the land along the same line", (W) => { const H = 130, g = frame(W, H, LAT, [0, 3000], { yticks: [0, 1000, 2000, 3000], xticks: ticks, x: "latitude", y: "mean height of the cell, m" }), xs = cells.map((c) => g.X(ALPS.lat[c])); return [H, g.s + `<path d="${path(xs, cells.map((c) => g.Y(Math.max(0, ALPS.height[c]))))}L${xs.at(-1)},${g.Y(0)}L${xs[0]},${g.Y(0)}Z" fill="var(--muted)" opacity="0.45"/>`]; });
  const out = quiet(box); key(box, [["f1", "without the height"], ["f4", "with the height"], ["muted", "the land", "band"]]);
  const go = () => { l.put(); p.redraw(); q.redraw(); const c = cells[Math.min(j ?? cells.reduce((b, v, i) => (ALPS.height[v] > ALPS.height[cells[b]] ? i : b), 0), cells.length - 1)], a = DATA.maps.none[c], b = DATA.maps.height[c]; say(out, `${placed(c)}: ${deg(a[0])} without the height, and `, [deg(b[0])], " with it."); };
  l.input.oninput = () => { j = null; load(); go(); }; hover(p.svg, (x) => { const v = f.back(x); j = cells.reduce((b, c, i) => (Math.abs(ALPS.lat[c] - v) < Math.abs(ALPS.lat[cells[b]] - v) ? i : b), 0); go(); }, () => {}); load(); go();
}

// ---- stations that the map hasn't seen
function guessed(box, alt) {
  let k = "none", i = null, f; const VIEWS = { none: "Without the height", height: "With the height", climbed: "Learned in the valleys" }, show = choose(box, Object.entries(VIEWS), k, (v) => { k = v; i = null; go(); }), rows = () => DATA.guess[k];
  const p = plot(box, alt, (W) => { const H = Math.min(330, W * 0.85), lo = 8, hi = 44; f = frame(W, H, [lo, hi], [lo, hi], { yticks: [10, 20, 30, 40], xticks: [10, 20, 30, 40].map((v) => [v, String(v)]), x: "what the station's own record says, °C", y: "what the others say, °C" }); let s = f.s + inBox("gs", f, W, H, line(`M${f.X(lo)},${f.Y(lo)}L${f.X(hi)},${f.Y(hi)}`, "ink", 1.2) + rows().map(([j, m, a, b]) => `<line x1="${f.X(S3.middle[j]).toFixed(1)}" x2="${f.X(S3.middle[j]).toFixed(1)}" y1="${f.Y(a).toFixed(1)}" y2="${f.Y(b).toFixed(1)}" stroke="var(--${S3.high[j] ? "f1" : "f4"})" stroke-width="1.6" opacity="0.5"/>` + dot(f.X(S3.middle[j]), f.Y(clamp(m, lo, hi)), S3.high[j] ? "f1" : "f4", j === i ? 6 : 3)).join("")); return [H, s]; });
  const out = quiet(box); key(box, [["f1", "above 1,000 m", "dot"], ["f4", "below", "dot"]]);
  const go = () => { p.redraw(); if (i === null) say(out, "A typical error of ", [deg(DATA.off[k].all, 1)], k === "climbed" ? " at the high stations, by a map that never saw one." : `, and ${deg(DATA.off[k].high, 1)} above 1,000 m.`); else { const r = rows().find((q) => q[0] === i); say(out, `${S3.names[i]}, ${num(S3.height[i], 0)} m: ${deg(S3.middle[i], 1)}, and the others say `, [deg(r[1], 1)], ` (${num(r[2], 1)} to ${num(r[3], 1)}).`); } };
  hover(p.svg, (x, y) => { let b = 1e9; for (const [j, m] of rows()) { const d = Math.hypot(f.X(S3.middle[j]) - x, f.Y(m) - y); if (d < b) { b = d; i = j; } } go(); }, () => {}); show();
}

const FIGURES = { height, alps, section, guessed };
