// ---- tutorial 29.1: seen, missed and diffuse
const D = DATA, L = D.lines, LINES = [["leaks the plane saw", D.plain.seen, L.seen, "f1"], ["leaks it missed", D.plain.missed, L.missed, "f2"], ["small sites", L.small[1], L.small, "f3"], ["cows and landfills", L.cows, null, "f4"]];

// ---- every plume over New Mexico's Permian
function ground(box, alt) {
  const tools = make("div", box, "tools"), cut = slider(tools, "show plumes above", 0, 1000, 50, 0, (v) => `${count(v)} kg/h`), host = make("div", box), M = D.map; let i = null, f;
  const p = plot(host, alt, (W) => { const H = (W * 0.96) / (1.23 * 0.843) + 40; f = frame(W, H, [-104.4, -103.15], [31.99, 32.97], { yticks: [32, 32.5], digits: 1, left: 34, xticks: [[-104.25, "104.25° W"], [-103.75, "103.75"], [-103.25, "103.25"]], x: "longitude", y: "° N" });
    return [H, f.s + D.plants.lat.map((la, k) => `<rect x="${f.X(D.plants.lon[k]) - 2.5}" y="${f.Y(la) - 2.5}" width="5" height="5" fill="var(--muted)" opacity="0.7"/>`).join("") + M.lat.map((la, k) => (M.rate[k] >= cut.value ? `<circle cx="${f.X(M.lon[k]).toFixed(1)}" cy="${f.Y(la).toFixed(1)}" r="${(Math.sqrt(M.rate[k]) / 5).toFixed(1)}" fill="var(--f1)" opacity="0.4"/>` : "")).join("") + (i == null ? "" : `<circle cx="${f.X(M.lon[i])}" cy="${f.Y(M.lat[i])}" r="${Math.sqrt(M.rate[i]) / 5 + 2}" fill="none" stroke="var(--ink)" stroke-width="2"/>`)]; });
  key(box, [["f1", "a plume, as wide as its rate says", "dot"], ["muted", "a compressor station or a gas plant", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); if (i == null || M.rate[i] < cut.value) { const on = M.rate.filter((r) => r >= cut.value).length; say(out, [`${count(on)} plumes`], ` of ${count(D.plumes)}. Point at one.`); } else say(out, [`${about(M.rate[i])} kg/h`], `, at a place that the plane passed ${M.looks[i]} time${M.looks[i] > 1 ? "s" : ""}. So it counts for ${about(M.rate[i] / M.looks[i])} kg/h.`); };
  hover(p.svg, (x, y) => { let best = 600; i = null; M.lat.forEach((la, k) => { if (M.rate[k] < cut.value) return; const d = (f.X(M.lon[k]) - x) ** 2 + (f.Y(la) - y) ** 2; if (d < best) { best = d; i = k; } }); go(); }, () => {}); sliding([cut], go); go();
}

// ---- seen and missed by size, and the small sites next to them
function sizes(box, alt) {
  const T = D.teams, share = (T.shares[0] + T.shares[1]) / 2, B = D.by_size.slice(2), names = ["under 10 kg/h", "10 to 50", "50 to 100"], small = [T.by_size.slice(1, 4), T.by_size.slice(4, 6), T.by_size.slice(6, 7)].map((v) => share * v.reduce((a, b) => a + b, 0));
  const rows = [...names.map((w, k) => [w, 0, 0, small[k]]), ...B.map((b, k) => [["100 to 200", "200 to 500", "500 to 1,000", "above 1,000"][k], b.seen, b.whole - b.seen, 0])]; let i = 4, f; const high = 34;
  const p = plot(box, alt, (W) => { const H = rows.length * high + 44; f = frame(W, H, [0, 58], [0, rows.length], { yticks: [], left: 96, top: 6, xticks: step(0, 50, 10), x: "t/h from leaks of this size", y: " " });
    return [H, f.s + rows.map(([w, a, b, c], k) => { const y = 6 + k * high; let x = 0; return (k === i ? `<rect width="${W}" x="0" y="${y}" height="${high - 2}" fill="var(--panel)"/>` : "") + text(90, y + 20, w, "end", "ink") + [[a, "f1"], [b, "f2"], [c, "f3"]].map(([v, col]) => { const s = `<rect x="${f.X(x)}" y="${y + 7}" width="${Math.max(0, f.X(x + v) - f.X(x))}" height="18" fill="var(--${col})"/>`; x += v; return s; }).join(""); }).join("")]; });
  key(box, [["f1", "seen by the plane"], ["f2", "missed by the plane"], ["f3", "small sites, from ground teams"]]); const out = quiet(box);
  const go = () => { p.redraw(); const [w, a, b, c] = rows[i]; c ? say(out, `Sites of ${w}${w.includes("kg") ? "" : " kg/h"}: about `, [th(c)], ". The plane sees almost none of them.") : say(out, `Leaks of ${w} kg/h: the plane saw `, [th(a)], ` and missed about ${th(b)}, ${pc(b / (a + b), 0)} of them.`); };
  hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 6) / high), 0, rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}

// ---- the account: switch lines on and off
function account(box, alt) {
  const on = LINES.map(() => true), tools = make("div", box, "group"), host = make("div", box), out = quiet(box); let f;
  const p = plot(host, alt, (W) => { const H = 96; f = frame(W, H, [0, 200], [0, 1], { yticks: [], left: 8, top: 6, xticks: step(0, 200, 50), x: "t/h", y: " " }); let x = 0; const bar = LINES.map(([, v, , c], k) => { if (!on[k]) return ""; const s = `<rect x="${f.X(x)}" y="18" width="${f.X(x + v) - f.X(x)}" height="26" fill="var(--${c})"/>`; x += v; return s; }).join(""); const r = L.total; return [H, f.s + bar + (on.every(Boolean) ? stroke(f.X(r[0]), 52, f.X(r[2]), 52, "ink", 2) + stroke(f.X(r[0]), 48, f.X(r[0]), 56, "ink", 2) + stroke(f.X(r[2]), 48, f.X(r[2]), 56, "ink", 2) : "")]; });
  const go = () => { p.redraw(); const s = LINES.reduce((a, [, v], k) => a + (on[k] ? v : 0), 0); on.every(Boolean) ? say(out, "All lines: ", [th(s)], `. 9 of 10 draws lie between ${spanned(L.total)}, the black line.`) : say(out, on.some(Boolean) ? "These lines: " : "No lines: ", [th(s)], `, ${pc(s / LINES.reduce((a, [, v]) => a + v, 0), 0)} of the account.`); };
  LINES.forEach(([w, v, r, c], k) => { const b = button(tools, `${w}: ${th(v)}`, () => { on[k] = !on[k]; b.setAttribute("aria-pressed", on[k]); go(); }); b.setAttribute("aria-pressed", true); b.style.borderLeft = `6px solid var(--${c})`; }); go();
}

// ---- three totals that count something twice or not at all
function overlap(box, alt) {
  const W = D.wrong, t = D.plain.seen + D.plain.missed + L.small[1] + L.cows, rows = [["the account", t, "f1", "each leak once"], ["only what the plane saw", W.seen_only, "f4", "no missed leaks, no small sites"], ["the plane, seen and missed", W.no_small, "f4", "no small sites"], ["only the ground teams' sites", W.teams_only, "f4", "their 2021, before the box grew"], ["the plane and all sites", W.both, "f2", "large leaks are in both"]]; let i = 4;
  const p = bars(box, alt, { x: [0, 255], ticks: step(0, 200, 50), xlab: "t/h", rows: () => rows.map(([w, v, c]) => [w, v, c, th(v)]) }), out = quiet(box);
  const go = () => { p.redraw(); const [w, v, , why] = rows[i]; say(out, big(w) + ": ", [th(v)], `, ${why}.${i ? ` That's ${th(Math.abs(v - t))} ${v > t ? "more" : "less"} than the account.` : ""}`); };
  hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 6) / 42), 0, rows.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, rows.length - 1); go(); }); go();
}

// ---- one error at a time, and the cloud of seen against missed
function errors(box, alt) {
  const W = { days: "which days were flown", wind: "the wind of the plane's rates", scale: "how many of the small sites are here", curve: "the chance to see a leak", readings: "each reading on its own", sites: "the ground teams' own error" };
  views(box, ["one error at a time", "two lines that share them"], 0, [
    (h) => rowsOf(h, alt, [{ words: "all of them together", half: L.total[1], likely: [L.total[0], L.total[2]], colour: "f1" }, ...Object.entries(W).map(([k, w]) => ({ words: w, half: D.alone[k].total[1], likely: [D.alone[k].total[0], D.alone[k].total[2]] }))], { x: [100, 205], ticks: step(100, 200, 25), xlab: "total, t/h", tell: (r) => [big(r.words) + ": the total lies between ", [spanned([r.likely[0], 0, r.likely[1]])], " in 9 of 10 draws."] }),
    (h) => dots(h, alt, { x: [40, 130], y: [0, 70], xticks: step(50, 125, 25), yticks: step(0, 60, 20), xlab: "seen by the plane, t/h", ylab: "missed, t/h", r: 3, opacity: 0.45, points: () => D.cloud.map(([a, b]) => ({ x: a, y: b, colour: "f2" })), lines: () => [], tell: (q) => ["In this draw the plane saw ", [th(q.x)], " and missed ", [th(q.y)], `. The two go up together (their ranks have a correlation of ${num(D.alike, 2)}), so the spread of the total is ${num(D.joint, 0)} t/h, and not ${num(D.apart, 0)}.`] }),
  ]);
}

const FIGURES = { ground, sizes, account, overlap, errors };
