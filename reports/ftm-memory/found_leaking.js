// ---- tutorial 27.7: a site is on the list because it leaked
const D = DATA, WAYS = ["every look", "without the find", "after the find"];

// equal sites with a perfect camera: what each way of counting says
function game(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Every site leaks", 0.02, 0.5, 0.02, 0.1, (v) => pc(v, 0)), b = slider(tools, "Looks at each", 2, 40, 1, 10, (v) => String(v)), got = () => { const p = a.value, n = b.value, q = 1 - (1 - p) ** n; return [p / q, ((n * p) / q - 1) / (n - 1), p]; };
  const go = barsOf(box, alt, () => [[got(), (k) => ["f2", "f3", "f1"][k]]], { ticks: WAYS.map((w, k) => [k, w]), xlab: "which looks we count, at sites that were found", ylab: "share of the looks with a leak", top: 0.7, rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), first: 0, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(a.value)}" y2="${f.Y(a.value)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`, keys: [["ink", "the truth"]], tell: (i) => { const v = got(); return [`Count ${WAYS[i]}: `, [pc(v[i], 1)], `. The truth is ${pc(a.value, 0)}. A site is found at all with a chance of ${pc(1 - (1 - a.value) ** b.value, 0)}.`]; } });
  for (const e of [a, b]) e.input.addEventListener("input", () => { e.put(); go(); });
}

// sites that differ
function mixed(box, alt) {
  const M = D.made.mixed, V = [D.made.field, M.missed, M.listed, M.after, M.all], W2 = ["all sites: the truth", "sites never found: the truth", "sites on the list: the truth", "counted after each find", "every look counted"]; let i = 2; const p = plot(box, alt, (W) => { const H = V.length * 40 + 8, X = (v) => 8 + (v / 0.25) * (W - 70); return [H, V.map((v, k) => { const y = 4 + k * 40; return (k === i ? `<rect x="0" width="${W}" y="${y}" height="38" fill="var(--panel)" opacity="0.8"/>` : "") + text(8, y + 14, W2[k], "start", "ink") + `<rect x="8" y="${y + 20}" width="${X(v) - 8}" height="11" fill="var(--${k < 3 ? "f4" : "f2"})" opacity="0.85"/>` + text(X(v) + 6, y + 30, pc(v, 0), "start"); }).join("")]; }), out = quiet(box), go = () => { p.redraw(); say(out, `${W2[i][0].toUpperCase() + W2[i].slice(1)}: `, [pc(V[i], 1)], `. ${count(M.sites)} of 200,000 sites were found.`); };
  p.svg.style.touchAction = "pan-y"; for (const e of ["pointermove", "pointerdown"]) p.svg.addEventListener(e, (v) => { i = clamp(Math.floor((v.clientY - p.svg.getBoundingClientRect().top - 4) / 40), 0, V.length - 1); go(); }); arrows(p.svg, (d) => { i = clamp(i + d, 0, V.length - 1); go(); }); go();
}

// the gas site after a find
function gas(box, alt) {
  const G = D.gas_site, A = G.again, h = (v) => (v < 1 ? `${num(60 * v, 0)} minutes` : v < 48 ? some(v, "hour") : `${num(v / 24, 0)} days`); curves(box, alt, { x: A.map((a) => a.hours), log: true, first: 7, ticks: [[0.25, "15 min"], [2, "2 h"], [24, "1 day"], [168, "a week"]], xlab: "time since a look that found a leak", ylab: "share of the looks that see a leak", y: [0.3, 0.95], rows: [0.4, 0.6, 0.8].map((v) => [v, pc(v, 0)]), lines: () => [{ y: A.map((a) => a.share), colour: "f4", dots: true }, { y: A.map(() => G.share), colour: "ink", dash: true }], keys: [["f4", "after the find"], ["ink", "the truth, over 71 days"]], tell: (i) => [`${h(A[i].hours)} after a find the site leaks in `, [pc(A[i].share, 0)], ` of the cases, and over all days in ${pc(G.share, 0)}.`] });
}

// the lists of the Permian flights
function permian(box, alt) {
  const C = D.permian.cuts, keys_ = [["all", "every look so far", "f2"], ["after", "after the find", "f3"], ["other_day", "after the find, on another day", "f1"], ["truth", "what came later", "f4"]]; views(box, C.map((c) => `after ${c.days} days`), 0, C.map((c) => (host) => rowsOf(host, alt, keys_.map(([k, words, colour]) => ({ words, colour, half: c[k].share, likely: c[k].ends, k })), { first: 0, x: [0.25, 0.85], ticks: [0.3, 0.5, 0.7].map((v) => [v, pc(v, 0)]), xlab: `share of the looks that see a leak, ${c.sources} sources`, tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: `, [pc(r.half, 0)], ` (${pc(r.likely[0], 0)} to ${pc(r.likely[1], 0)}), from ${count(c[r.k].looks)} looks.`] })));
}

const FIGURES = { game, mixed, gas, permian };
