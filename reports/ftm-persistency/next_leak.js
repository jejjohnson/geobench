// ---- tutorial 26.4: how long until the next leak
const D = DATA, S = D.source, LEVEL = pc(D.level, 0), dayTicks = range(0, S.hours.at(-1), 12).map((v) => [v, `${v} h`]), held = (v) => (v < 48 ? `${num(v, v < 10 ? 1 : 0)} hours` : `${num(v / 24, 1)} days`);

// the chance that nothing has come yet
function nothing(box, alt) {
  curves(box, alt, { x: S.hours, first: nearest(S.hours, 8), ticks: W2(dayTicks), xlab: "hours from now", ylab: "chance that no leak has begun yet", y: [0, 1.03], rows: shareRows, lines: () => [{ y: S.known, lo: S.band[1], hi: S.band[0], colour: "f4" }, { y: S.unsure, colour: "f1" }], keys: [["f4", `if the rate were ${num(S.rate, 1)} a day, and with the ends of its range`], ["f1", "all rates that fit, each with its chance"]], tell: (i) => [`After ${num(S.hours[i], 0)} hours: `, [pc(S.known[i], 0)], ` with one rate, and `, [pc(S.unsure[i], 0)], ` with all that fit (from ${pc(S.band[1][i], 0)} to ${pc(S.band[0][i], 0)}).`] });
  const w = S.wait; say(quiet(box), `The mean wait: `, [held(w.known)], ` with one rate, `, [held(w.unsure)], ` with all. Half of the waits are shorter than ${held(w.middle.known)} and ${held(w.middle.unsure)}.`);
}
const W2 = (t) => t.filter((_, k) => k % 2 === 0);

// your own rate and your own shift
function shift(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Leaks a day", -1, 1.3, 0.02, lg(S.rate), (v) => short(10 ** v)), b = slider(tools, "You stay", 1, 48, 1, S.shift.hours, (v) => `${v} h`), X = range(0, 48, 1), of = (r, h) => 1 - Math.exp((-r * h) / 24);
  const p = plot(box, alt, (W) => { const H = 240, f = frame(W, H, [0, 48], [0, 1.03], { yticks: [], left: 44, xticks: W2(dayTicks).filter(([v]) => v <= 48), x: "hours on site", y: "chance to see a leak begin" }), r = 10 ** a.value; return [H, f.s + rules(f, W, shareRows) + fill(area(X.map(f.X), X.map((h) => f.Y(of(S.range[0], h))), X.map((h) => f.Y(of(S.range[1], h)))), "f1", 0.14) + line(path(X.map(f.X), X.map((h) => f.Y(of(r, h)))), "f4", 2.4) + dot(f.X(b.value), f.Y(of(r, b.value)), "f4", 6)]; });
  key(box, [["f4", "your rate"], ["f1", "the range of our source"]]); const out = quiet(box), go = () => { a.put(); b.put(); p.redraw(); const r = 10 ** a.value; say(out, `${short(r)} leaks a day: one every `, [held(24 / r)], ` on average. In ${b.value} hours you see one begin with a chance of `, [pc(of(r, b.value), 0)], `, and you'd see ${short((r * b.value) / 24)} on average.`); }; for (const e of [a, b]) e.input.addEventListener("input", go); go();
  const q = S.pauses; say(quiet(box), `Our source, with every rate that fits, in ${S.shift.hours} hours: `, ...S.spells.flatMap((r, k) => [[pc(r.shift, 0)], ` if a leak lasts ${short(r.spell)} h (a mean wait of ${held(r.wait)})${k < S.spells.length - 1 ? ", " : ". "}`]), `With the middle rate, and if a leak only begins when none is on (${pc(1 - q.on, 0)} of the time): `, [pc(q.shift, 0)], ` and ${held(q.wait)}.`);
}

// the next shift, after a quiet stretch
function after(box, alt) {
  curves(box, alt, { x: S.hours, first: 0, ticks: W2(dayTicks), xlab: "hours that somebody watched, and nothing began", ylab: `a leak in the next ${S.shift.hours} hours`, y: [0, 0.72], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), lines: () => [{ y: S.hours.map(() => S.shift.known), colour: "f4" }, { y: S.after, colour: "f1" }], keys: [["f4", "one known rate: it forgets"], ["f1", "a rate we have to learn: quiet is news"]], tell: (i) => [`After ${num(S.hours[i], 0)} quiet hours the next shift sees a leak begin with `, [pc(S.shift.known, 0)], ` if the rate is known, and with `, [pc(S.after[i], 0)], ` if it isn't.`] });
}

// every source: seen again after so many empty days?
function basin(box, alt) {
  const B = D.basin, E = B.empty.filter((e) => e.days >= D.fewest), curve = (f, k, c) => line(path(E.map((e) => f.X(e.empty)), E.map((e) => f.Y(e[k]))), c, 2.4) + E.map((e) => dot(f.X(e.empty), f.Y(e[k]), c, 4)).join(""); barsOf(box, alt, () => [[E.map((e) => e.share), "f4"]], { ticks: E.map((e) => [e.empty, String(e.empty)]), xlab: "days with looks, all empty, since it was last seen", ylab: "seen on the next day with looks", top: 0.66, rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), first: 0, more: (f) => curve(f, "same", "f2") + curve(f, "own", "f1") + curve(f, "ends", "f3") + curve(f, "memory", "ink"), keys: [["f4", "what the aircraft saw", "dot"], ["f2", "one chance for all"], ["f1", "each source has its own, and keeps it"], ["f3", "… and may end for good"], ["ink", "all alike, but leaks last for days"]], tell: (i) => [`After ${E[i].empty ? some(E[i].empty, "empty day") : "a day that saw it"}: seen on `, [`${E[i].seen} of ${E[i].days}`], ` (${pc(E[i].share, 0)}). One chance for all says ${pc(E[i].same, 0)}, a chance for each source `, [pc(E[i].own, 0)], `, with an end ${pc(E[i].ends, 0)}, and leaks that last ${pc(E[i].memory, 0)}.`] });
  const N = B.nats; say(quiet(box), `${B.sources} sources, ${B.days} days. Each strip of the basin is forecast from the others. Against one chance for all, a chance of its own for each source gains `, [`${num(N.own - N.same, 0)} nats`], ` (${num(B.gain.own[0], 0)} to ${num(B.gain.own[1], 0)}). An end adds ${num(N.ends - N.own, 1)} (${num(B.more[0], 1)} to ${num(B.more[1], 1)}); ${pc(B.part_over, 0)} of the sources would end between one day with looks and the next. Sources that are all alike, with leaks that last, gain ${num(N.memory - N.same, 0)} (${num(B.gain.memory[0], 0)} to ${num(B.gain.memory[1], 0)}).`);
  const O = B.one, [stays, begins, sees] = B.memory; say(quiet(box), `The source of 26.3 has been empty on its last ${some(O.empty, "day")}. Seen on the next one: `, [pc(O.own, 0)], ` if its chance never changes, `, [pc(O.ends, 0)], ` if it may have ended, and ${pc(O.memory, 0)} if leaks last for days. The chances of a source follow a beta law with ${num(B.beta[0], 2)} and ${num(B.beta[1], 2)}. Leaks that last: on again the next day in ${pc(stays, 0)}, begun anew in ${pc(begins, 0)}, and seen in ${pc(sees, 0)}.`);
}

// empty looks in a row at a well that leaked for ten months
function well(box, alt) {
  const W3 = D.well; barsOf(box, alt, () => [[W3.runs, "f4"], [W3.expected, "f1"]], { ticks: W3.empty.map((v, k) => [k, v === 5 ? "5" : `${v}`]), xlab: "at least so many empty looks in a row", ylab: "stretches in ten months", rows: [0, 5, 10, 15].map((v) => [v, String(v)]), first: 1, keys: [["f4", "what we count", "dot"], ["f1", "if every look is empty or not on its own", "dot"]], tell: (i) => [`${some(W3.empty[i], "empty look")} in a row: `, [some(W3.runs[i], "stretch", "stretches")], ` in ${W3.looks} looks, and we'd expect ${num(W3.expected[i], 1)}. A given stretch gets that long, though the leak goes on, with a chance of `, [pc(W3.chance[i], W3.chance[i] < 0.01 ? 2 : 1)], "."] });
}

const FIGURES = { nothing, shift, after, basin, well };
