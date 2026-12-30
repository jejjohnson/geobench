// ---- a source that switches: seen f4, empty looks hollow, the chance that it's on f4
const DATES = [[0, "30 Apr"], [6, "6 May"], [12, "12 May"], [17, "17 May"]];

// ---- three sources and what the looks saw, with the chance that each is on
function looks(box, alt) {
  let curve = false, show = false; const pick = choose(box, [["no", "The looks"], ["yes", "Is it on?"]], "no", (k) => { curve = k === "yes"; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.shown, tall = 88, H = 40 + tall * D.length, f = frame(W, H, [-0.4, 20.4], [0, 1], { yticks: [], left: 46, top: 12, xticks: DATES, x: "2024", y: " " }); let s = f.s;
    D.forEach((q, i) => { const base = 12 + tall * (i + 1) - 22, Y = (v) => base - v * (tall - 40); s += text(6, base - 18, "ABC"[i], "start", "ink") + across(f.L, W - f.R, base, "rule", 1) + (curve ? text(f.L - 6, Y(1) + 4, "100 %", "end") + text(f.L - 6, base + 4, "0", "end") + line(path(q.curve.map((c) => f.X(c[0])), q.curve.map((c) => Y(c[1]))), "f4", 1.8) : ""); q.days.forEach((d, k) => (s += seenAt(f.X(d), base + (curve ? 9 : -18) + ((k % 2) * 7 - 3.5), q.seen[k], 4))); });
    return [H, s];
  });
  key(box, [["f4", "a look that saw a plume", "dot"], ["muted", "a look that saw nothing (hollow)", "dot"]]); const out = quiet(box), go = () => { p.redraw(); curve ? say(out, "Right after a sighting the source is surely on. Then the chance falls back to ", [pct(DATA.fit.on)], ", its share of the time on. An empty look pushes it down.") : say(out, DATA.shown.map((q, i) => `${"ABC"[i]}: ${q.seen.reduce((a, b) => a + b, 0)} of ${q.seen.length}`).join(", ") + " looks saw a plume. How long was each of them on?"); }; show = true; pick();
}

// ---- the two numbers of a switch
function switching(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "A spell lasts", lg(0.1), lg(40), 0.01, lg(DATA.fit.spell), (v) => hoursOf(24 * 10 ** v)), b = slider(tools, "A pause lasts", lg(0.1), lg(40), 0.01, lg(DATA.fit.pause), (v) => hoursOf(24 * 10 ** v)); let seed = 6; button(tools, "Another source", () => { seed++; go(); }); const xs = range(0, 18, 0.05);
  const p = plot(box, alt, (W) => {
    const on = 10 ** a.value, off = 10 ** b.value, duty = on / (on + off), memory = 1 / (1 / on + 1 / off), H = 300, f = frame(W, H, [0, 18], [-0.28, 1], { yticks: [], left: 46, top: 28, xticks: [0, 6, 12, 18].map((v) => [v, v]), x: "days since a sighting", y: "chance that it's still, or again, on" }); let s = f.s + rows(f, W, PERCENT) + line(path(xs.map(f.X), xs.map((x) => f.Y(chanceOn(duty, memory, x)))), "f4", 2.6) + across(f.L, W - f.R, f.Y(duty), "muted", 1.2);
    const u = uniform(seed * 7919); let bars = ""; for (let t = 0; t < 18; ) { const end = Math.min(18, t - on * ln(1 - u())); bars += `M${f.X(t).toFixed(1)} ${f.Y(-0.16).toFixed(1)}H${f.X(end).toFixed(1)}`; t = end - off * ln(1 - u()); }
    return [H, s + across(f.L, W - f.R, f.Y(-0.16), "rule", 12) + `<path d="${bars}" stroke="var(--f1)" stroke-width="12"/>`];
  });
  key(box, [["f4", "the chance that it's on"], ["muted", "its share of the time on"], ["f1", "one made source: on", "band"]]); const out = quiet(box), go = () => { a.put(); b.put(); p.redraw(); const on = 10 ** a.value, off = 10 ** b.value; say(out, "On ", [pct(on / (on + off))], " of the time. After ", [hoursOf(24 / (1 / on + 1 / off))], " two thirds of what a sighting told us are gone."); }; a.input.oninput = b.input.oninput = go; go();
}

// ---- how often is a source on? three answers, on the record and on made sources
function counted(box, alt) {
  let which = "record", show = false; const pick = choose(box, [["record", "The record"], ["made", "Made sources, truth known"]], which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.counted[which], H = 190, f = frame(W, H, [0.2, 0.8], [2.6, -0.7], { yticks: [], left: 12, xticks: [0.2, 0.4, 0.6, 0.8].map((v) => [v, pct(v)]), x: "share of the time that a source is on", y: " " }); let s = f.s; if (which === "made") s += `<line x1="${f.X(DATA.truth)}" x2="${f.X(DATA.truth)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" ${dashed}/>`;
    ["the share of looks that saw it", "misses corrected, the list not", "misses and the list corrected"].forEach((w, i) => { const v = D[i], y = f.Y(i) + 8; s += label(14, y - 12, w) + (v.length > 1 ? across(f.X(v[0]), f.X(v[2]), y, ["muted", "f1", "f4"][i], 3) : "") + dot(f.X(v[v.length > 1 ? 1 : 0]), y, ["muted", "f1", "f4"][i], 5.5); }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const D = DATA.counted[which]; which === "made" ? say(out, "The truth is ", [pct(DATA.truth)], ` (dashed). Without the list in the model the answer is ${pct(D[1][1])}. With it, `, [pct(D[2][1])], ".") : say(out, "Counting says ", [pct(D[0][0])], " and the full model ", [pct(D[2][1])], ". Two errors of counting cancel here."); }; show = true; pick();
}

// ---- where one chain fails
const gaps = (box, alt) => byGap(box, alt, DATA.again, { one: ["", "f4", DATA.model] }, "one chain for every source, 90 % of made records");

const FIGURES = { looks, switching, counted, gaps };
