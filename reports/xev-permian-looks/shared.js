// ---- what the figures of the chapter share: rates, winds, bars with a range
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const lg = Math.log10, ln = Math.log, windy = (v) => `${num(v, 1)} m/s`, PERCENT = [[0, "0"], [0.25, "25 %"], [0.5, "50 %"], [0.75, "75 %"], [1, "100 %"]];
const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989422804 * Math.exp((-z * z) / 2), p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
const span = (x, lo, hi, colour, w = 2) => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${lo.toFixed(1)}" y2="${hi.toFixed(1)}" stroke="var(--${colour})" stroke-width="${w}"/>`, across = (lo, hi, y, colour, w = 2) => `<line x1="${lo.toFixed(1)}" x2="${hi.toFixed(1)}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--${colour})" stroke-width="${w}"/>`;
const seenAt = (x, y, seen, r = 4.2, colour = "f4") => (seen ? dot(x, y, colour, r) : `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r - 0.8}" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.6"/>`);
const uniform = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const label = (x, y, s) => text(x, y, s, "start", "ink").replace("<text", '<text style="paint-order: stroke; stroke: var(--paper); stroke-width: 5px"');
const chanceOn = (duty, memory, lag, from = 1) => duty + (from - duty) * Math.exp(-lag / memory), hoursOf = (h) => (h < 48 ? `${num(h, h < 10 ? 1 : 0)} hours` : `${num(h / 24, h < 240 ? 1 : 0)} days`);
const GAPS = ["< 1 h", "1–12 h", "½–1½ d", "1½–2½ d", "2½–5 d", "> 5 d"];
// how often the next look sees a source, by the time since the look before: the record and the models
function byGap(box, alt, record, models, words) {   // record [after empty, after a sighting][gap], models {key: [words, colour, values[gap][before][3]]}
  const names = Object.keys(models); let which = names[0], after = 1, show = false, spot = null, f;
  const one = names.length > 1 ? choose(box, names.map((k) => [k, models[k][0]]), which, (k) => { which = k; if (show) go(); }) : () => {}, two = choose(box, [[1, "After a sighting"], [0, "After an empty look"]], after, (k) => { after = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 290; f = frame(W, H, [-0.5, 5.5], [0, 1], { yticks: [], left: 46, top: 28, xticks: GAPS.map((g, i) => [i, g]), x: "time since the look before", y: "share of the next looks that see the source" }); const c = models[which][1], w = Math.min(34, (f.X(1) - f.X(0)) * 0.6);
    return [H, f.s + rows(f, W, PERCENT) + models[which][2].map((v, i) => { const [a, b, d] = v[after], x = f.X(i); return `<rect x="${(x - w / 2).toFixed(1)}" width="${w}" y="${f.Y(d).toFixed(1)}" height="${(f.Y(a) - f.Y(d)).toFixed(1)}" fill="var(--${c})" opacity="0.28"/>` + across(x - w / 2, x + w / 2, f.Y(b), c, 2.4); }).join("") + record[after].map((v, i) => dot(f.X(i), f.Y(v), i === spot ? "f1" : "ink", 5)).join("")];
  });
  key(box, [["ink", "the record", "dot"], ["f4", words, "band"]]); const out = quiet(box), go = () => { p.redraw(); const i = spot ?? 5, m = models[which][2][i][after]; say(out, `${GAPS[i]}: the record says `, [pct(record[after][i])], `, the model ${pct(m[1])} (${pct(m[0])} to ${pct(m[2])}).`); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)), 0, 5); go(); }, () => { spot = null; go(); }); show = true; one(); two();
}
