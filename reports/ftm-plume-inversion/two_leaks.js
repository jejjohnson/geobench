// ---- tutorial 20.4: one leak or two
const D = DATA, { rows, columns } = D.shown[0].reading, FULL = 3000, KIND = [["white", "errors jump from cell to cell", "f1"], ["clumps", "errors come in clumps", "f3"]];
const at2 = (s) => [D.source[0] + s[1] / D.size, D.source[1] + s[0] / D.size], names = (on) => { const n = D.names.filter((_, k) => on[k]); return n.length === 1 ? n[0] + " alone" : n.slice(0, -1).join(", ") + " and " + n.at(-1); };
// the cells of this page are three pixels wide, so its words are smaller
const word2 = (x, y, s, anchor = "middle") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="ink" style="font-size:2.2px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.5px">${s}</text>`;
const wells = (on) => D.sites.map((s, k) => { const [r, c] = at2(s); return `<circle cx="${c}" cy="${r}" r="0.9" fill="${on[k] ? "var(--ink)" : "var(--paper)"}" stroke="var(--ink)" stroke-width="0.35"/>` + word2(c, r - 1.6, D.names[k]); }).join("");

// ---- switches
function switches(box, alt) {
  views(box, ["a picture of two leaks", "a picture of one leak"], 0, D.shown.map((S) => (h) => {
    const on = [1, 0, 0, 0], V = opened(S.reading), M = S.made.map(opened), tools = make("div", h, "tools"), g = make("div", tools, "group"), now = () => D.switches.findIndex((s) => s.every((v, k) => v === on[k]));
    const B = D.names.slice(1).map((n, k) => button(g, `${n} off`, () => { on[k + 1] = 1 - on[k + 1]; go(); })), top = (w) => word2(columns - 1, 3, w, "end");
    const a = sheet(make("div", h), alt, rows, columns, (i) => V[i], FULL, () => wells(on) + top("what we see")), b = sheet(make("div", h), "What the wells that are on predict", rows, columns, (i) => M[now()][i], FULL, () => wells(on) + top("what these wells predict")), c = sheet(make("div", h), "What is left", rows, columns, (i) => V[i] - M[now()][i], FULL, () => top("what is left"));
    key(h, [["f1", "gas, full colour at 3,000 ppm m", "dot"], ["f4", "less than none", "dot"]]); const out = quiet(h), go = () => { B.forEach((q, k) => (q.textContent = `${D.names[k + 1]} ${on[k + 1] ? "on" : "off"}`)); a(); b(); c(); const k = now(), q = S.of.white; say(out, `With ${names(on)}: `, [D.names.filter((_, j) => on[j]).map((n) => `${n} ${about(q.sizes[k][D.names.indexOf(n)])}`).join(", ") + " kg/h"], ". Score against A alone: ", [`${q.gain[k] > 0 ? "+" : ""}${num(q.gain[k], 0)}`], `. The best score is ${num(Math.max(...q.gain), 0)}. True: ${S.ratio ? `A and B, ${count(D.rate)} kg/h each` : `A alone, ${count(D.rate)} kg/h`}.`); }; go();
  }));
}

// ---- belief
function belief(box, alt) {
  views(box, ["a picture of two leaks", "a picture of one leak"], 1, D.shown.map((S) => (h) => { const P = KIND.map(([k]) => [1, 2, 3, 4].map((n) => S.of[k].chance.reduce((t, p, j) => t + (D.switches[j].reduce((a, b) => a + b, 0) === n ? p : 0), 0))); bars2(h, alt, P, [1, 2, 3, 4].map((n) => `${n} leak${n > 1 ? "s" : ""}`), (i) => ["Chance of " + (i ? `${i + 1} leaks: ` : "a single leak: "), ...P.flatMap((p, k) => [k ? ", " : "", [pc(p[i], 0)], ` (${KIND[k][1]})`]), "."]); }));
}
// pairs of bars, one for each error model
function bars2(box, alt, sets, words, tell) {
  let i = 0, f; const p = plot(box, alt, (W) => { const H = 230; f = frame(W, H, [-0.5, words.length - 0.5], [0, 1], { yticks: [], left: 46, xticks: words.map((w, k) => [k, w]), x: " ", y: " " }); const w = ((W - f.L - f.R) / words.length) * 0.32; return [H, f.s + `<rect x="${f.X(i - 0.48)}" y="${f.T}" width="${f.X(0.96) - f.X(0)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.7"/>` + rules(f, W, shareRows) + sets.map((s, k) => s.map((v, j) => `<rect x="${(f.X(j) + (k ? 1 : -w - 1)).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${Math.max(1, f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${KIND[k][2]})"/>`).join("")).join("")]; });
  key(box, KIND.map(([, w, c]) => [c, w, "dot"])); const out = quiet(box), go = () => { p.redraw(); say(out, ...tell(i)); }; hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, words.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, words.length - 1); go(); }); go();
}
function alone(box, alt) { const P = KIND.map(([k]) => D[k].of[0].leaks); bars2(box, alt, P, [1, 2, 3, 4].map((n) => `${n} leak${n > 1 ? "s" : ""}`), (i) => [`It finds ${i + 1} leak${i ? "s" : ""} in `, ...P.flatMap((p, k) => [k ? ", " : "", [pc(p[i], 0)], ` (${KIND[k][1]})`]), " of the pictures. All of them hold one."]); }

// ---- found
function found(box, alt) {
  const x = D.white.of.map((o) => o.ratio), line_ = (get) => KIND.map(([k, words, colour]) => ({ y: D[k].of.map(get), colour, words, dots: true }));
  views(box, ["as the evidence says", "aimed at 1 in 10 false"], 1, [line_((o) => (o.ratio ? o.found : o.second)), line_((o) => (o.ratio ? o.found_over : o.over))].map((L, v) => (h) => curves(h, alt, { x, first: 3, ticks: [0, 0.5, 1, 1.5, 2].map((t) => [t, String(t)]), xlab: "second leak over the first (0: there is none)", ylab: "a second leak is found", y: [0, 1], rows: shareRows, lines: () => L, keys: KIND.map(([, w, c]) => [c, w]), tell: (i) => [i ? `Second leak ${x[i]} times the first: it says "B leaks" in ` : "No second leak, and yet it finds one somewhere in ", ...L.flatMap((l, k) => [k ? ", " : "", [pc(l.y[i], 0)], ` (${l.words})`]), " of the pictures."] })));
}

// ---- size
function size(box, alt) {
  const row = (q, words, colour) => ({ half: q[1], likely: [q[0], q[2]], words, colour }), S = D.clumps.of.filter((o) => o.ratio);
  views(box, S.map((s) => (s.ratio === 1 ? "as large" : s.ratio < 1 ? `${s.ratio} of the first` : `${s.ratio} times`)), 2, S.map((s, i) => (h) => { const L = D.lines[String(s.ratio)] || D.lines[s.ratio.toFixed(1)], w = D.white.of.filter((o) => o.ratio)[i]; const of3 = (q, who) => [row(L[q], `${who}: step between lines, 19.5`, "f2"), row(w[q === "second" ? "size" : q], `${who}: fit, errors jump`, "f1"), row(s[q === "second" ? "size" : q], `${who}: fit, errors in clumps`, "f3")]; rowsOf(h, alt, [...of3("second", "second leak"), ...of3("first", "first leak")], { x: [-0.8, 3.4], ticks: [0, 1, 2, 3].map((t) => [t, String(t)]), first: 1, xlab: "estimate, as a share of the true first leak", tell: (r) => [r.words[0].toUpperCase() + r.words.slice(1) + ": in the middle ", [times(r.half)], `, and 8 of 10 between ${times(r.likely[0])} and ${times(r.likely[1])}. True: ${r.words.startsWith("s") ? s.ratio : 1}.`] }); }));
}

const FIGURES = { switches, belief, alone, found, size };
