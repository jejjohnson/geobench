// ---- the gaps of Old Faithful: after a short eruption f3, after a long one f4, a law without memory f1
const total = (a) => a.reduce((x, y) => x + y, 0), ticks = (a, b, c) => range(a, b, c).map((v) => [v, v]);
const linked = (a) => { const x = a.slice(0, -1), y = a.slice(1), p = total(x) / x.length, q = total(y) / y.length; return total(x.map((v, i) => (v - p) * (y[i] - q))) / Math.sqrt(total(x.map((v) => (v - p) ** 2)) * total(y.map((v) => (v - q) ** 2))); };

// ---- fifteen days, a row each
function days(box, alt) {
  const SETS = { record: DATA.gap, none: DATA.made.none, two: DATA.made.two }, WORDS = { record: "The record", none: "No memory", two: "Two groups" }; let which = "record", show = false; const pick = choose(box, Object.entries(WORDS), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 340, f = frame(W, H, [0, 24], [15, 0], { yticks: [], left: 22, xticks: ticks(0, 24, 6), x: "hour of the day", y: "day" }); let s = f.s, t = 0; for (let d = 0; d < 15; d++) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(d + 0.5)}" y2="${f.Y(d + 0.5)}" stroke="var(--rule)"/>` + (d % 2 ? "" : text(f.L - 6, f.Y(d + 0.5) + 4, String(d + 1), "end"));
    for (const g of SETS[which]) { t += g / 60; const d = Math.floor(t / 24); if (d < 15) { const x = f.X(t - 24 * d).toFixed(1); s += `<line x1="${x}" x2="${x}" y1="${(f.Y(d) + 3).toFixed(1)}" y2="${(f.Y(d + 1) - 3).toFixed(1)}" stroke="var(--${which === "none" ? "f1" : "f4"})" stroke-width="2"/>`; } } return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "the record, or gaps like it"], ["f1", "gaps without a memory"]]);
  const go = () => { p.redraw(); const a = SETS[which], low = Math.min(...a), high = Math.max(...a); say(out, { record: "Old Faithful: ", none: "The same mean gap, without a memory: ", two: "Gaps drawn from two groups: " }[which], [`gaps from ${num(low, 0)} to ${num(high, 0)} minutes`], "."); }; show = true; pick();
}

// ---- from bursts to a clock
function shape(box, alt) {
  const S = DATA.shapes, at = slider(make("div", box, "tools"), "Shape", 0, S.length - 1, 1, S.findIndex((q) => q.k === 1), (i) => String(S[i].k));
  const p = plot(box, alt, (W) => {
    const H = 300, q = S[at.value], f = frame(W, H, [0, DATA.until], [0, 6], { top: 92, yticks: [0, 2, 4, 6], left: 24, xticks: ticks(0, DATA.until, 1), x: "time since the last event, in mean gaps", y: " " }), colour = q.k < 1 ? "f3" : q.k === 1 ? "f1" : "f4"; let s = f.s + text(0, 11, "events in a row, 24 mean gaps", "start") + text(0, 78, "hazard, events per mean gap", "start"); const X = (t) => 4 + (t / 24) * (W - 8);
    s += `<line x1="4" x2="${W - 4}" y1="38" y2="38" stroke="var(--rule)"/>`; for (const t of q.events) if (t <= 24) s += `<line x1="${X(t).toFixed(1)}" x2="${X(t).toFixed(1)}" y1="22" y2="54" stroke="var(--${colour})" stroke-width="2.4"/>`;
    const xs = q.hazard.map((_, i) => ((i + 1) / q.hazard.length) * DATA.until), keep = xs.filter((_, i) => q.hazard[i] <= 6); const first = q.hazard.findIndex((v) => v <= 6), n = q.hazard.slice(first).findIndex((v) => v > 6), last = n < 0 ? xs.length : first + n; return [H, s + line(path(xs.slice(first, last).map(f.X), q.hazard.slice(first, last).map(f.Y)), colour, 2.6)];
  });
  const out = quiet(box); const go = () => { at.put(); p.redraw(); const k = S[at.value].k; say(out, k < 1 ? "Bursts. " : k === 1 ? "The Poisson process. " : k < 5 ? "More even. " : "Nearly a clock. ", [k < 1 ? "The longer it's quiet, the less likely an event" : k === 1 ? "The time since the last event doesn't matter" : "The longer it's quiet, the more likely an event"], "."); }; at.input.oninput = go; go();
}

// ---- the histogram and the laws
function gaps(box, alt) {
  const B = DATA.bins, NAMES = { exponential: "Exponential", gamma: "Gamma", weibull: "Weibull", lognormal: "Log-normal", two: "Two groups", last: "Last eruption" }; let which = "exponential", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const n = B.short.length, end = B.first + n * B.wide, N = DATA.gap.length, H = 300, f = frame(W, H, [0, end], [0, 0.042], { yticks: [], left: 8, xticks: ticks(0, 100, 20), x: "gap, minutes", y: "share of the gaps" }), high = (c) => c / N / B.wide; let s = f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--rule)"/>`;
    for (let i = 0; i < n; i++) { const a = f.X(B.first + i * B.wide) + 0.6, w = f.X(B.first + (i + 1) * B.wide) - 0.6 - a, u = high(B.short[i]), v = high(B.long[i]); s += `<rect x="${a.toFixed(1)}" y="${f.Y(u).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(u)).toFixed(1)}" fill="var(--f3)" opacity="0.4"/><rect x="${a.toFixed(1)}" y="${f.Y(u + v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(u) - f.Y(u + v)).toFixed(1)}" fill="var(--f4)" opacity="0.4"/>`; }
    const D = DATA.laws[which].density, xs = range(1, (D.long ?? D).length, 1), draw = (d, colour, part) => line(path(xs.map(f.X), d.map((v) => f.Y(part * v))), colour, 2.6); return [H, s + (which === "last" ? draw(D.short, "f3", DATA.share) + draw(D.long, "f4", 1 - DATA.share) : draw(D, which === "exponential" ? "f1" : "ink", 1))];
  });
  const out = quiet(box); key(box, [["f3", "gaps after a short eruption", "band"], ["f4", "gaps after a long one", "band"]]);
  const go = () => { p.redraw(); const L = DATA.laws[which], n = `${L.numbers} number${L.numbers > 1 ? "s" : ""}. `; if (which === "exponential") say(out, n, ["The shortest gaps are the most likely ones"], `, and there are none in the record. The 90 % range is ${L.wide} minutes wide.`); else say(out, n, [`${num(L.gain, 2)} nats a gap`], ` better than the exponential on hidden days, with a 90 % range of ${L.wide} minutes.`); }; show = true; pick();
}

// ---- how long you still have to wait
function wait(box, alt) {
  const NAMES = { none: "No memory", two: "Two groups", short: "After a short one", long: "After a long one" }, HUE = { none: "f1", two: "ink", short: "f3", long: "f4" }; let which = "two", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); }), quietFor = slider(make("div", box, "tools"), "Quiet for", 0, 100, 1, 40, (v) => `${v} minutes`);
  const p = plot(box, alt, (W) => {
    const H = 290, top = 110, f = frame(W, H, [0, 110], [0, top], { yticks: [0, 30, 60, 90], left: 24, xticks: ticks(0, 100, 20), x: "minutes since the last eruption", y: "minutes still to wait" }), L = DATA.wait[which].left, xs = L.map((_, t) => f.X(t)), cap = (v) => f.Y(clamp(v, 0, top)), t = Math.min(quietFor.value, L.length - 1);
    return [H, f.s + fill(area(xs, L.map((v) => cap(v[1])), L.map((v) => cap(v[2]))), HUE[which]) + line(path(xs, L.map((v) => cap(v[0]))), HUE[which], 2.6) + line(`M${f.X(t)} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"') + dot(f.X(t), cap(L[t][0]), HUE[which], 5)];
  });
  const out = quiet(box); const go = () => { quietFor.put(); p.redraw(); const w = DATA.wait[which], t = quietFor.value; if (t >= w.left.length) { say(out, `After ${t} quiet minutes `, ["it should have come long ago"], ". The law has nothing left to say."); return; } const [m, a, b] = w.left[t]; say(out, `Still `, [`${num(m, 0)} minutes`], ` (${num(a, 0)} to ${num(b, 0)}). The chance to see it in the next ${DATA.soon} minutes is ${num(100 * w.soon[t], 0)} %.`); }; quietFor.input.oninput = go; show = true; pick();
}

// ---- each gap and the next one
function pairs(box, alt) {
  let real = true, show = false; const pick = choose(box, [["record", "The record"], ["made", "Independent gaps"]], "record", (k) => { real = k === "record"; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = Math.min(380, W), f = frame(W, H, [38, 112], [38, 112], { yticks: [40, 60, 80, 100], left: 30, xticks: ticks(40, 100, 20), x: "a gap, minutes", y: "the next gap, minutes" }), a = real ? DATA.gap : DATA.made.two; let s = f.s; for (let i = 0; i + 1 < a.length; i++) s += `<circle cx="${f.X(a[i]).toFixed(1)}" cy="${f.Y(a[i + 1]).toFixed(1)}" r="3" fill="var(--${!real ? "muted" : DATA.before[i + 1] ? "f4" : "f3"})" opacity="0.6"/>`; return [H, s];
  });
  const out = quiet(box); key(box, [["f3", "the eruption between them was short", "dot"], ["f4", "it was long", "dot"], ["muted", "made gaps", "dot"]]);
  const go = () => { p.redraw(); say(out, real ? "After a short gap comes a long one. The correlation is " : "The same law, each gap drawn by itself. The correlation is ", [num(linked(real ? DATA.gap : DATA.made.two), 2)], "."); }; show = true; pick();
}

const FIGURES = { days, shape, gaps, wait, pairs };
