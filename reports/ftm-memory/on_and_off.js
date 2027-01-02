// ---- tutorial 27.3: a hidden switch
const D = DATA, S = D.switch, hoursOf = (h) => (h < 0.9 ? `${num(h * 60, 0)} minutes` : h === 1 ? "1 hour" : `${short(h)} hours`), PLANS = { once: "once a day", four: "4 a day, 2 h apart", crowd: "4 a day, 9 min apart" };

// on now: on again later?
function again(box, alt) {
  curves(box, alt, { x: S.hours, log: true, first: 3, ticks: [[1 / 60, "1 min"], [0.25, "15 min"], [2, "2 h"], [24, "1 day"]], xlab: "time after a look that saw the site on", ylab: "on again", y: [0, 1.04], rows: shareRows, lines: () => [{ y: S.again, lo: S.ends[0], hi: S.ends[1], colour: "f4", dots: true }, { y: S.model, colour: "f1" }, { y: S.hours.map(() => S.share), colour: "muted", dash: true }], keys: [["f4", "the record, and its range"], ["f1", "a switch"], ["muted", "share of all time"]], tell: (i) => [`${hoursOf(S.hours[i])} later the site is on in `, [pc(S.again[i], 0)], ` of the cases (${pc(S.ends[0][i], 0)} to ${pc(S.ends[1][i], 0)}). The switch says ${pc(S.model[i], 0)}, and a look that knows nothing ${pc(S.share, 0)}.`] });
}

// twenty looks, and what they are worth
function worth(box, alt) {
  const W2 = D.worth; curves(box, alt, { x: W2.gaps, log: true, first: 1, ticks: [[0.1, "6 min"], [1, "1 h"], [8, "8 h"], [48, "2 days"]], xlab: "time between two looks", ylab: "worth so many separate looks", y: [0, 21.5], rows: [0, 5, 10, 15, 20].map((v) => [v, String(v)]), lines: () => [{ y: W2.worth, colour: "f4", dots: true }], tell: (i) => [`${W2.looks} looks, ${hoursOf(W2.gaps[i])} apart, say as much about the share as `, [`${num(W2.worth[i], W2.worth[i] < 10 ? 1 : 0)} looks`], " that know nothing of each other."] });
}

// six records of each plan
function plans(box, alt) {
  views(box, Object.values(PLANS), 2, Object.keys(PLANS).map((name) => (host) => { const P = D.plans[name].shown, n = P.at.length; let i = 0, g; const high = 44, p = plot(host, alt, (W) => { const half = Math.min(W * 0.5, 230), cell = (half - 8) / n, H = 6 * high + 44; g = { high }; const X = (v) => half + 14 + v * (W - half - 24); return [H, text(0, 11, "twenty looks: filled is on", "start") + text(half + 14, 11, "share, two ranges", "start") + `<line x1="${X(S.share)}" x2="${X(S.share)}" y1="18" y2="${H - 24}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + [0, 0.5, 1].map((v) => text(X(v), H - 6, pc(v, 0))).join("") + P.seen.map((s, k) => { const y = 24 + k * high, c = P.counted[k], w = P.switch[k], bar = (r, dy, colour) => `<line x1="${X(r[0])}" x2="${X(r[1])}" y1="${y + dy}" y2="${y + dy}" stroke="var(--${colour})" stroke-width="6" opacity="0.75"/>`; return (k === i ? `<rect x="0" width="${W}" y="${y - 4}" height="${high - 6}" fill="var(--panel)" opacity="0.8"/>` : "") + s.map((v, j) => `<rect x="${(4 + j * cell).toFixed(1)}" y="${y + 6}" width="${(cell - 1.5).toFixed(1)}" height="18" fill="var(--${v ? "f4" : "rule"})"/>`).join("") + bar(c, 9, "f2") + bar(w, 21, "f1"); }).join("")]; });
    key(host, [["f2", "counting"], ["f1", "with a switch"], ["ink", "the truth"]]); const out = quiet(host), go = () => { p.redraw(); const c = P.counted[i], w = P.switch[i]; say(out, `Record ${i + 1}: on in `, [`${P.seen[i].reduce((a, b) => a + b)} of ${n}`], ` looks. Counting says ${pc(c[0], 0)} to ${pc(c[1], 0)}, the switch `, [`${pc(w[0], 0)} to ${pc(w[1], 0)}`], `. The truth is ${pc(S.share, 0)}.`); };
    p.svg.style.touchAction = "pan-y"; for (const e of ["pointermove", "pointerdown"]) p.svg.addEventListener(e, (v) => { i = clamp(Math.floor((v.clientY - p.svg.getBoundingClientRect().top - 20) / g.high), 0, 5); go(); }); arrows(p.svg, (d) => { i = clamp(i + d, 0, 5); go(); }); go(); }));
}

// how often the range is right
function holds(box, alt) {
  const P = Object.keys(PLANS).map((k) => D.plans[k]); barsOf(box, alt, () => [[P.map((p) => p.counted.holds), "f2"], [P.map((p) => p.switch.holds), "f1"]], { ticks: ["once a day", "2 h apart", "9 min apart"].map((w, k) => [k, w]), xlab: "twenty looks at the real site, 200 times each", ylab: "the range holds the truth", top: 1.04, rows: shareRows, first: 2, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0.9)}" y2="${f.Y(0.9)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`, keys: [["f2", "counting", "dot"], ["f1", "with a switch", "dot"], ["ink", "what it should be"]], tell: (i) => [`${Object.values(PLANS)[i]}: the 90 % range from counting holds the truth in `, [pc(P[i].counted.holds, 0)], ` of the records, with a switch in `, [pc(P[i].switch.holds, 0)], `. The ranges are ${num(100 * P[i].counted.width, 0)} and ${num(100 * P[i].switch.width, 0)} points wide.`] });
}

const FIGURES = { again, worth, plans, holds };
