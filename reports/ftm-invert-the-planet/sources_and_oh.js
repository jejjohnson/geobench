// ---- tutorial 33.4: more gas out, or less gas burned?
const T = D.twins, B = D.belts, R = D.ridge, K = D.known, Q = D.real, N = D.knob, U = D.directions;

// two causes, one map
function twins(box, alt) {
  const V = maps(T.maps), bar = make("div", box, "tools"), month = slider(bar, "month", 0, 11, 1, 11, (k) => MONTH[k]); player(bar, month, 12, () => go(), 600); let n = 0, hit = null, go; const tools = make("div", box, "tools"), at = (w, i) => V.at(w * 12 + +month.value)[i], value = (i) => (n < 2 ? at(n, i) : at(0, i) - at(1, i));
  const map = world(box, alt, (i) => value(i) / (n < 2 ? 12 : 2), { point: (i) => { hit = i; go(); } }), legend = make("div", box), out = quiet(box);
  go = () => { map(); legend.replaceChildren(); key(legend, n < 2 ? [["f1", "the column has more, full colour at 12 ppb", "dot"]] : [["f1", "less OH gives more, full colour at 2 ppb", "dot"], ["f4", "less", "dot"]]); const k = +month.value; say(out, `${MONTH[k]}, mean over the globe: ${ppb(T.globe.oh[k], 1)} from less OH, ${ppb(T.globe.sources[k], 1)} from sources.`, ...(hit == null ? [] : [` ${spot(hit)}: `, [n < 2 ? ppb(value(hit), 1) : `${more(value(hit), 1)} ppb`], "."])); };
  pick(tools, ["5 % less OH", "the best sources", "the difference"], 0, (k) => { n = k; if (go) go(); }); moved([month], go);
}

// by latitude and month
function belts(box, alt) {
  views(box, ["5 % less OH", "the best sources", "the difference"], 2, [(r, c) => B.oh[c][r], (r, c) => B.sources[c][r], (r, c) => B.oh[c][r] - B.sources[c][r]].map((of, n) => (h) => { let out; section(h, alt, { x: range(0, 12, 1), y: WALL, xticks: MONTH.map((m, k) => [k + 0.5, m[0]]), yticks: latTicks, left: 50, xlab: "month", ylab: "latitude", shade: (r, c) => of(r, c) / (n < 2 ? 12 : 1), point: (r, c) => say(out, `${MONTH[c]}, ${side(rowAt(r), "S", "N")}: `, [`${more(of(r, c), 2)} ppb`], ".") }); key(h, [["f1", n < 2 ? "more, full colour at 12 ppb" : "less OH gives more, full colour at 1 ppb", "dot"], ["f4", "less", "dot"]]); out = quiet(h); say(out, "Point at a month and a latitude."); }));
}

// ellipses of 90 % in the plane of sources and OH
const ring2 = (at, c, n = 72) => { const k = Math.sqrt(4.605), a = Math.sqrt(c[0][0]), b = c[0][1] / a, d = Math.sqrt(Math.max(c[1][1] - b * b, 0)); return range(0, n, 1).map((i) => { const t = (2 * Math.PI * i) / n, u = k * Math.cos(t), v = k * Math.sin(t); return [at[0] + a * u, at[1] + b * u + d * v]; }); };
function plane(box, alt, draws, o = {}) { return plot(box, alt, (W) => { const H = 320, f = frame(W, H, o.x || [450, 700], [-14, 22], { yticks: [], xticks: (o.ticks || [500, 600, 700]).map((v) => [v, String(v)]), left: 50, x: "all sources, Tg a year", y: "how much weaker OH is, %" }), id = "r" + Math.random().toString(36).slice(2, 8); return [H, f.s + rules(f, W, [-10, 0, 10, 20].map((v) => [v, v ? more(v) : "0"])) + boxed(id, f, W, H, draws().map((e) => { const q = ring2(e.at, e.cov), xs = q.map((v) => f.X(v[0])), ys = q.map((v) => f.Y(v[1])); return fill(path(xs, ys) + "Z", e.colour, 0.16) + line(path(xs, ys), e.colour, 2) + dot(f.X(e.at[0]), f.Y(e.at[1]), e.colour, 4); }).join("") + (o.truth ? text(f.X(o.truth[0]), f.Y(o.truth[1]) + 5, "✕", "middle", "ink") : ""))]; }); }
function ridge(box, alt) {
  const names = ["flasks", "sat", "both"], words = ["flasks", "satellite", "both"]; let n = 2; const tools = make("div", box, "tools"), one = (k) => ({ at: [D.prior + R[k].at[0], R[k].at[1]], cov: R[k].cov, colour: k === "prior" ? "muted" : "f1" }); let go; const p = plane(box, alt, () => [one("prior"), one(names[n])]); key(box, [["muted", "before any reading", "dot"], ["f1", "after them, 90 % range", "dot"]]); const out = quiet(box);
  go = () => { p.redraw(); const r = R[names[n]], sd = Math.sqrt(r.cov[0][0]), oh = Math.sqrt(r.cov[1][1]); say(out, `${words[n][0].toUpperCase() + words[n].slice(1)}: `, [`${count(D.prior + r.at[0])} Tg`], ` (±${num(1.645 * sd, 0)}) and OH ${num(r.at[1], 1)} % weaker (±${num(1.645 * oh, 1)}). Their errors go together with ${num(r.cov[0][1] / sd / oh, 2)}.`); }; pick(tools, words, n, (k) => { n = k; if (go) go(); }); go();
}

// who takes the blame
function known(box, alt) {
  let w = 0, kind = 0, go; const tools = make("div", box, "tools"), more2 = make("div", box, "tools"), host = make("div", box), t = () => (w ? Q : K), rows = () => SOURCES.map((s, k) => [s, k]).filter(([s]) => s[0] === kind).map(([s, k]) => { const [lo, hi] = range90(t().free[k], t().free_sd[k]); return { words: s[1], k, value: t().free[k], lo, hi, other: t().fixed[k], truth: w ? null : K.truth[k], colour: "f4" }; });
  go = ranged(host, alt, rows, { x: [-20, 130], ticks: [0, 50, 100].map((v) => [v, String(v)]), xlab: "Tg in the year", first: 11, tell: (r) => [`${r.words}: `, [`${num(r.other, 1)} Tg`], ` if OH is taken as known, ${num(r.value, 1)} (${num(r.lo, 0)} to ${num(r.hi, 0)}) if it isn't`, ...(r.truth == null ? [] : [`. The truth is ${num(r.truth, 1)}`]), "."] });
  key(box, [["f1", "OH taken as known", "dot"], ["f4", "OH free too, 90 % range", "dot"], ["ink", "the truth, in the made-up world"]]); pick(tools, ["the made-up world", "2019"], 0, (k) => { w = k; if (go) go(); }); pick(more2, ["all but wetlands", "wetlands"], 0, (k) => { kind = k; if (go) go(); });
}

// the value of knowing OH
function knob(box, alt) {
  const bar = make("div", box, "tools"), s = slider(bar, "OH known to", 0, N.length - 1, 1, 5, (k) => (N[k].shared < 0.5 ? "exactly" : `±${num(1.645 * N[k].shared, 0)} %`)); let go; const now = () => N[+s.value], p = plane(box, alt, () => [{ at: [D.prior + 0, 0], cov: now().before, colour: "muted" }, { at: [D.prior + now().made[0], now().made[1]], cov: now().cov, colour: "f1" }], { truth: [D.prior + D.truth[0], D.truth[1]] }); key(box, [["muted", "before any reading", "dot"], ["f1", "after them, 90 % range", "dot"], ["ink", "✕ the truth"]]); const out = quiet(box);
  go = () => { p.redraw(); const n = now(); say(out, "All sources: ", [`${count(D.prior + n.made[0])} Tg`], ` (±${num(1.645 * Math.sqrt(n.cov[0][0]), 0)}), OH ${num(n.made[1], 1)} % weaker (±${num(1.645 * Math.sqrt(n.cov[1][1]), 1)}).`); }; moved([s], go);
}

// the widest directions that the readings leave open
function directions(box, alt) {
  const bar = make("div", box, "tools"), s = slider(bar, "direction", 1, 8, 1, 1, (k) => String(k)), names = [...SOURCES.map(([k, r]) => r + (k ? " (wet)" : "")), "what OH leaves"]; const draw = bars(box, alt, () => { const m = U.moves[+s.value - 1]; return m.map((v, k) => [v, k]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 8).map(([v, k]) => ({ words: names[k], value: v, colour: v > 0 ? "f1" : "f4" })); }, { left: 168, x: [-13, 13], show: (r) => more(r.value, 1) }); key(box, [["f1", "up together", "dot"], ["f4", "down at the same time, Tg a year", "dot"]]); const out = quiet(box);
  moved([s], () => { draw(); const k = +s.value - 1; say(out, `Direction ${k + 1}: known to ±${num(1.645 * U.before[k], 0)} Tg before the readings, and to `, [`±${num(1.645 * U.after[k], 0)} Tg`], " after them."); });
}

const FIGURES = { twins, belts, ridge, known, knob, directions };
