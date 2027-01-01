// ---- tutorial 25.4: seen by at least one
const D = DATA;

// a square of side 1: across the luck of the first look, up that of the second
function two_looks(box, alt) {
  const tools = make("div", box, "tools"), show = (v) => pc(v, 0), a = slider(tools, "First look sees it", 0, 1, 0.01, D.pair[0], show), b = slider(tools, "Second look sees it", 0, 1, 0.01, D.pair[1], show), r = slider(tools, "Luck that they share", 0, 1, 0.01, D.pair[2], show);
  const p = plot(box, alt, (W) => { const H = 70, q = both(), X = (v) => 8 + v * (W - 16), parts = [["both", q.both, "f3", 0.9], ["only the first", q.one, "f4", 0.85], ["only the second", q.two, "f2", 0.85], ["neither", q.none, "f1", 0.45]]; let at = 0; return [H, parts.map(([, v, c, o]) => { const s = `<rect x="${X(at)}" width="${X(at + v) - X(at)}" y="8" height="34" fill="var(--${c})" opacity="${o}"/>` + (v > 0.09 ? text((X(at) + X(at + v)) / 2, 58, pc(v, 0), "middle", "ink") : ""); at += v; return s; }).join("")]; });
  const both = () => { const none = (1 - r.value) * (1 - a.value) * (1 - b.value) + r.value * Math.min(1 - a.value, 1 - b.value); return { none, one: 1 - b.value - none, two: 1 - a.value - none, both: a.value + b.value + none - 1 }; };
  key(box, [["f3", "both see it", "dot"], ["f4", "only the first", "dot"], ["f2", "only the second", "dot"], ["f1", "neither", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = both(); say(out, "Seen by at least one: ", [pc(1 - q.none, 0)], `. With luck of their own it would be ${pc(1 - (1 - a.value) * (1 - b.value), 0)}, and the better one alone has ${pc(Math.max(a.value, b.value), 0)}.`); }; for (const e of [a, b, r]) e.input.addEventListener("input", () => { e.put(); go(); }); go();
}

function eyes(box, alt) {
  const Q = D.differ, n = D.eyes.near.passes; bars(box, alt, [["each has the same chance on every pass", Q.flat, "f4"], ["the chance goes with the rate", Q.rate, "f4"], ["with the rate and the wind", Q.wind, "f4"], ["what happened", Q.seen, "f3"]].map(([words, value, colour]) => ({ words, value, colour })), { most: 20, first: 3, show: (v) => num(v, v % 1 ? 1 : 0), tell: (r) => r.colour === "f3" ? [`In ${n} passes over ${D.near[0]} to ${D.near[1]} kg/h the two sensors gave different answers `, [`${Q.seen} times`], `: ${D.eyes.near.both} times both saw it, ${D.eyes.near.neither} times neither. The luck that they share, from 0 to 1: ${num(D.eyes.rho.half, 2)} (${num(D.eyes.rho.low, 2)} to ${num(D.eyes.rho.high, 2)}).`] : [`If ${r.words}, and their luck is their own, they should differ `, [`${num(r.value, 1)} times`], ` in ${n}.`] });
}

function readers(box, alt) {
  const P = [...D.pictures].sort((a, b) => a.rate / a.wind - b.rate / b.wind); let i = 0; const high = 34, p = plot(box, alt, (W) => { const H = P.length * high + 8; return [H, P.map((q, k) => { const y = 4 + k * high; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="${high - 3}" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 20, `${count(q.rate)} kg/h in ${num(q.wind, 1)} m/s`, "start", "ink") + range(0, q.of - 1, 1).map((j) => { const x = W - 20 - (q.of - 1 - j) * 26, yes = j < q.saw; return `<circle cx="${x}" cy="${y + 15}" r="8" fill="${yes ? "var(--f3)" : "none"}" stroke="var(--${yes ? "f3" : "f1"})" stroke-width="2"/>`; }).join(""); }).join("")]; });
  key(box, [["f3", "a team that saw it", "dot"], ["f1", "one that didn't", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = P[i]; say(out, `${date(q.day)}: `, [`${q.saw} of ${q.of} teams`], " found the plume in the same picture."); }; hover(p.svg, (x, y) => { i = clamp(Math.floor((y - 4) / high), 0, P.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, P.length - 1); go(); }); go();
}

function clouds(box, alt) {
  const C = D.clouds, Q = C.days; let i = 0, f; const p = plot(box, alt, (W) => { const H = 220; f = frame(W, H, [-0.5, Q.length - 0.5], [0, 1.03], { yticks: [], left: 44, xticks: Q.map((q, k) => [k, MONTH[+q.day.slice(5, 7) - 1]]), x: `the ${Q.length} days of ${Q[0].day.slice(0, 4)} with both`, y: "share of the picture in cloud" }); const w = f.X(0.36) - f.X(0); return [H, f.s + rules(f, W, shareRows) + Q.map((q, k) => [[q.one, -0.38, "f4"], [q.two, 0.02, "f2"]].map(([v, d, c]) => `<rect x="${f.X(k + d)}" width="${w}" y="${f.Y(Math.max(v, 0.004))}" height="${f.Y(0) - f.Y(Math.max(v, 0.004))}" fill="var(--${c})" opacity="${k === i ? 1 : 0.6}"/>`).join("")).join("")]; });
  key(box, [["f4", "Sentinel-2", "dot"], ["f2", "Landsat", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = Q[i]; say(out, `${+q.day.slice(8)} ${MONTH[+q.day.slice(5, 7) - 1]}: `, [pc(q.one, 0)], " and ", [pc(q.two, 0)], ` in cloud. On such days both are blind over ${pc(C.if_anyhow, 0)} to ${pc(C.both_dark, 0)} of the ground. If the cloudy days of one weren't those of the other, it would be ${pc(C.if_apart, 0)}.`); }; hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, Q.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, Q.length - 1); go(); }); go();
}

function looks(box, alt) {
  const S = D.station; curves(box, alt, { x: S.looks, ticks: [0, 3, 6, 9, 12].map((v) => [v, String(v)]), xlab: "passes of Sentinel-2", ylab: "seen at least once", y: [0, 1.03], rows: shareRows, first: 6, keys: [["f4", "with the average chance"], ["f1", "with all that we don't know"]], lines: () => [{ y: S.sure, colour: "f4", dots: true }, { y: S.unsure, colour: "f1", dots: true }], tell: (i) => [`After ${S.looks[i]} ${S.looks[i] === 1 ? "pass" : "passes"}: `, [pc(S.sure[i], 0)], " if the chance of a look were known, ", [pc(S.unsure[i], 0)], ` with what we know of it (${pc(S.chance.low, 0)} to ${pc(S.chance.high, 0)}).`] });
}

const CRAFT = { sentinel: ["Sentinel-2, our detector", "f4"], tanager: ["Tanager-1 over a desert", "f2"], insight: ["a plane like Insight M", "f3"] };
function fleet(box, alt) {
  const tools = make("div", box, "tools"), q = slider(tools, "Leak", 1, 4, 0.02, lg(D.at.rate), (v) => `${about(10 ** v)} kg/h`), u = slider(tools, "Wind", 1, 10, 0.5, D.at.wind, (v) => `${num(v, 1)} m/s`), names = Object.keys(CRAFT), n = names.map((k) => slider(tools, `Passes of ${CRAFT[k][0]}`, 0, 10, 1, D.month[k], (v) => num(v, 0))), clear = { sentinel: D.station.clear, tanager: D.station.clear * D.taken, insight: 1 };
  const one = (k) => clear[k] * seenAt((10 ** q.value * D.usual) / u.value, D.fleet[k].half, D.fleet[k].slope), at = (k, j) => 1 - (1 - one(k)) ** n[j].value;
  const p = plot(box, alt, (W) => { const rows = [...names.map((k, j) => [CRAFT[k][0], at(k, j), CRAFT[k][1]]), ["at least one of all", 1 - names.reduce((s, k, j) => s * (1 - at(k, j)), 1), "f1"]], H = rows.length * 36 + 6; return [H, rows.map(([w, v, c], j) => text(8, 16 + j * 36, w, "start", "ink") + `<rect x="8" y="${21 + j * 36}" height="11" width="${Math.max(v * (W - 74), 1)}" fill="var(--${c})"/>` + text(14 + v * (W - 74), 31 + j * 36, pc(v, 0), "start")).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); say(out, "One pass sees it with a chance of ", ...names.flatMap((k, j) => [j ? ", " : "", [pc(one(k), 0)], ` (${CRAFT[k][0].split(",")[0]})`]), ", clouds and all."); }; for (const e of [q, u, ...n]) e.input.addEventListener("input", () => { e.put(); go(); }); go();
}

const FIGURES = { two_looks, eyes, readers, clouds, looks, fleet };
