// ---- tutorial 27.4: does one leak set off the next?
const D = DATA;

// a few leaks and what they do to the rate
function echo(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Each sets off", 0, 1, 0.05, 0.5, (v) => num(v, 2)), b = slider(tools, "Fades in", 1, 12, 0.5, 4, (v) => `${num(v, 1)} h`), L = [6, 20, 22, 23.5, 41], X = range(0, 60, 0.25), base = 0.07, rate = (t) => base + L.filter((s) => s < t).reduce((r, s) => r + (a.value / b.value) * Math.exp(-(t - s) / b.value), 0);
  const p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [0, 60], [0, 0.72], { yticks: [], left: 40, xticks: [0, 12, 24, 36, 48, 60].map((v) => [v, `${v} h`]), x: "time at the site", y: "leaks per hour" }), id = "e" + Math.random().toString(36).slice(2); return [H, f.s + rules(f, W, [0, 0.2, 0.4, 0.6].map((v) => [v, v ? short(v) : "0"])) + boxed(id, f, W, H, fill(area(X.map(f.X), X.map(() => f.Y(0)), X.map((t) => f.Y(rate(t)))), "f1", 0.14) + line(path(X.map(f.X), X.map((t) => f.Y(rate(t)))), "f1", 2.4) + line(path([f.X(0), f.X(60)], [f.Y(base), f.Y(base)]), "muted", 1.6, 'stroke-dasharray="5 4"') + L.map((s) => `<line x1="${f.X(s)}" x2="${f.X(s)}" y1="${f.Y(0)}" y2="${f.Y(0) - 16}" stroke="var(--f4)" stroke-width="3"/>`).join(""))]; });
  key(box, [["f4", "a leak"], ["f1", "the rate"], ["muted", "leaks by themselves"]]); const out = quiet(box), go = () => { a.put(); b.put(); p.redraw(); const n = a.value; say(out, n < 1 ? `One leak that came by itself brings ` : "Every leak brings at least one more: ", [n < 1 ? `${num(1 / (1 - n), 1)} leaks` : "the chain may never end"], n < 1 ? " in all, with its children and their children. " : ". ", `Just after the third of the bunch the rate is ${num(rate(23.6) / base, 1)} times the usual one.`); }; for (const e of [a, b]) e.input.addEventListener("input", go); go();
}

// the rate by the hours since the last leak
function after(box, alt) {
  const words = ["as listed", "joined"]; views(box, words, 1, ["counted", "joined"].map((way) => (host) => { const R = D.real[way], A = R.after, E = A.edges, tick = (k) => (E[k] ? short(E[k]) : "0"); barsOf(host, alt, () => [[A.times, "f4"]], { ticks: E.map((_, k) => [k - 0.5, tick(k)]), xlab: "hours since this machine's last leak ended", ylab: "times the usual rate", top: 6.2, rows: [0, 1, 2, 4, 6].map((v) => [v, String(v)]), first: 2, more: (f, W) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(1)}" y2="${f.Y(1)}" stroke="var(--ink)" stroke-dasharray="5 4"/>` + A.times.map((_, k) => `<line x1="${f.X(k)}" x2="${f.X(k)}" y1="${f.Y(Math.min(A.ends[0][k], 6.2))}" y2="${f.Y(Math.min(A.ends[1][k], 6.2))}" stroke="var(--ink)" stroke-width="1.5"/>`).join(""), tell: (i) => [`${tick(i)} to ${tick(i + 1)} hours after a leak: ${A.leaks[i]} leaks where a steady rate gives ${num(A.usual[i], 1)}. That's `, [`${num(A.times[i], 1)} times`], ` as many (${num(A.ends[0][i], 1)} to ${num(A.ends[1][i], 1)}).`] }); }));
}

// what the fit finds in sites whose answer we know
function fake(box, alt) {
  const M = D.made, R = D.real, of = (words, m, colour, known) => ({ words, half: m.effect[1], likely: [m.effect[0], m.effect[2]], colour, known, gain: m.gain }), real = (words, r) => ({ words, half: r.effect, likely: r.effect_ends, colour: "f4", mine: r });
  const rows = [of("made, no echo, as listed", M["counted 0"], "f2", 0), of("made, no echo, joined", M["joined 0"], "f1", 0), of("made, echo of 0.5, as listed", M["counted 0.5"], "f2", 0.5), of("made, echo of 0.5, joined", M["joined 0.5"], "f1", 0.5), real("our site, as listed", R.counted), real("our site, joined", R.joined)];
  rowsOf(box, alt, rows, { first: 0, x: [-0.04, 1.4], ticks: [0, 0.5, 1].map((v) => [v, String(v)]), xlab: "leaks that the fit says one leak sets off", tell: (r) => r.mine ? [`${r.words[0].toUpperCase() + r.words.slice(1)}: `, [num(r.half, 2)], ` (${num(r.likely[0], 2)} to ${num(r.likely[1], 2)}), and a gain of `, [`${num(r.mine.gain, 0)} nats`], ` over no echo.`] : [`40 made sites where each leak sets off ${r.known || "none"}: the fit says `, [num(r.half, 2)], ` (${num(Math.abs(r.likely[0]), 2)} to ${num(r.likely[1], 2)}) and gains ${num(r.gain[1], 0)} nats.`] });
}

// gains on hidden parts of the record
function blocks(box, alt) {
  const R = D.real.joined, B = R.blocks, top = 8; let i = 3, f; const p = plot(box, alt, (W) => { const H = 230; f = frame(W, H, [-0.6, 9.6], [-top, top], { yticks: [], left: 44, xticks: range(0, 9, 1).map((k) => [k, String(k + 1)]), x: "tenth of the record, hidden from the fit", y: "gain over no echo, nats" }); return [H, f.s + rules(f, W, [-5, 0, 5].map((v) => [v, num(v, 0)])) + B.map((v, k) => `<rect x="${f.X(k - 0.4)}" width="${f.X(0.8) - f.X(0)}" y="${f.Y(Math.max(v, 0))}" height="${Math.abs(f.Y(v) - f.Y(0))}" fill="var(--${v < 0 ? "f2" : "f4"})" opacity="${k === i ? 1 : 0.65}"/>`).join("")]; }), out = quiet(box), go = () => { p.redraw(); say(out, `Tenth ${i + 1}, a week of the record: `, [`${B[i] > 0 ? "+" : ""}${num(B[i], 1)} nats`], `. All ten together: `, [`${num(R.hidden, 0)} nats`], "."); };
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, 9); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 9); go(); }); go();
}

const FIGURES = { echo, after, fake, blocks };
