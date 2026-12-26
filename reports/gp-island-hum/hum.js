const pieces = (xs, ys) => { let s = "", pen = false; ys.forEach((y, i) => { if (y == null || Number.isNaN(y)) { pen = false; return; } s += (pen ? "L" : "M") + xs[i].toFixed(1) + "," + y.toFixed(1); pen = true; }); return s; };
const fallback = (v, f) => (v == null ? null : f(v)), DASH = 'stroke-dasharray="6 4"', ROOT3 = Math.sqrt(3);
const KERNELS = ["Matérn-1/2", "Matérn-3/2", "Matérn-5/2"];
const ten = (e) => (e < 0 ? num(10 ** e, -e) : count(10 ** e));
const show = (v) => (v >= 10 ? count(v) : v >= 1 ? num(v, 1) : v >= 0.1 ? num(v, 2) : num(v, 3));
// axes with powers of ten on both sides; x and y are logarithms
function logs(W, H, x, y, xticks, xname, yname) {
  const f = frame(W, H, x, y, { yticks: [], xticks: xticks.map((v) => [Math.log10(v), `${v}`]), x: xname, y: yname, left: 52 });
  let s = f.s; for (let e = Math.ceil(y[0]); e <= y[1]; e++) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(e)}" y2="${f.Y(e)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(e) + 4, ten(e), "end");
  return { ...f, s, low: y[0], x: (v) => f.X(Math.log10(v)), y: (v) => f.Y(clamp(Math.log10(v), ...y)) };
}
const marks = (f, all, k, colour, more = "") => { const rows = all.filter((r) => r[k] > 10 ** f.low); return line(path(rows.map((r) => f.x(r[0])), rows.map((r) => f.y(r[k]))), colour, 2.2, more) + rows.map((r) => dot(f.x(r[0]), f.y(r[k]), colour, 4)).join(""); };

// ---- the record (real)
function data(box, alt) {
  let view = "year"; const names = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"], starts = [0, 59, 120, 181, 243, 304];
  const p = plot(make("div", box), alt, (W) => {
    if (view === "day") { const f = frame(W, 400, [0, 24], [-4, 4.4], { yticks: [-4, -2, 0, 2, 4], xticks: [0, 6, 12, 18, 24].map((h) => [h === 24 ? 23.4 : h || 0.4, `${h}`]), x: "13 January 2021, hours UTC", y: "logarithm of the power" }), xs = range(0, 23, 1).map((h) => f.X(h + 0.5)), m = DATA.day_map, b = DATA.day_bar;
      return [400, f.s + DATA.day.map((v, i) => (v == null ? "" : `<circle cx="${f.X(i / 60).toFixed(1)}" cy="${f.Y(clamp(v, -4, 4)).toFixed(1)}" r="1.5" fill="var(--muted)"/>`)).join("") + fill(area(xs, m.map((v, i) => f.Y(v - 2 * b[i])), m.map((v, i) => f.Y(v + 2 * b[i]))), "f1", 0.35) + line(path(xs, m.map(f.Y)), "f1", 2.4)]; }
    const o = { xticks: starts.map((d, i) => [d + 15, names[i]]) }, f = frame(W, 190, [0, 365], [-4, 5], { ...o, yticks: [-4, -2, 0, 2, 4], x: "\u00a0", y: "ground: logarithm of the power" }), g = frame(W, 200, [0, 365], [0, 4.6], { ...o, yticks: [0, 1, 2, 3, 4], x: "2021", y: "buoy 46025: height of the waves, m" });
    const X = DATA.year.map((_, i) => f.X(i / 8)); return [400, f.s + line(pieces(X, DATA.year.map((v) => fallback(v, f.Y))), "f1", 1.3) + `<g transform="translate(0 200)">` + g.s + [[67.7, 73.7], [339.5, 349]].map(([a, b]) => `<rect x="${g.X(a)}" y="${g.T}" width="${g.X(b) - g.X(a)}" height="${200 - g.T - g.B}" fill="var(--f2)" opacity="0.22"/>`).join("") + line(pieces(X, DATA.height.map((v) => fallback(v, g.Y))), "f4", 1.3) + "</g>"];
  });
  const go = choose(box, [["year", "The whole year"], ["day", "One day, every minute"]], "year", (k) => { view = k; p.redraw(); legend?.remove(); legend = k === "year" ? key(box, [["f1", "the hum, smoothed"], ["f4", "the buoy"], ["f2", "the buoy is silent", "band"]]) : key(box, [["muted", "one minute", "dot"], ["f1", "the map of this page, with two standard deviations"]]); out.before(legend); k === "year" ? say(out, "Every storm shakes the island. In December the buoy says nothing for ", ["9 days and 10 hours"], ".") : say(out, "A single minute is off by a factor of about ", ["1.7"], ", up or down. But there are 1,440 of them."); });
  let legend; const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- a value is not enough (exact)
function past(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "Speed at the inducing time", -1.6, 1.6, 0.1, 1.2, (v) => `${num(v, 1)} per memory`), T = range(-1.5, 1.5, 0.05), h = 0.8;
  const ahead = (s, t) => { const a = Math.abs(t), e = Math.exp(-ROOT3 * a); return (1 + ROOT3 * a) * e * h + t * e * s; };
  const open = (t) => { const a = ROOT3 * Math.abs(t), e = Math.exp(-2 * a); return Math.sqrt(Math.max(0, 1 - e * ((1 + a) ** 2 + a * a))); }, blind = (t) => { const a = ROOT3 * Math.abs(t); return Math.sqrt(Math.max(0, 1 - ((1 + a) * Math.exp(-a)) ** 2)); };
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 300, [-1.5, 1.5], [-2, 2.6], { yticks: [-2, -1, 0, 1, 2], xticks: [-1, 0, 1].map((v) => [v, num(v, 0)]), x: "time from the inducing time, in memories ℓ", y: "f, in units of its size" }), xs = T.map(f.X), band = (m, sd, c, o) => fill(area(xs, T.map((t) => f.Y(m(t) - 2 * sd(t))), T.map((t) => f.Y(m(t) + 2 * sd(t)))), c, o), flat = (t) => ahead(0, t), mine = (t) => ahead(S.value, t);
    const clip = `<clipPath id="pc"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${300 - f.T - f.B}"/></clipPath>`;
    return [300, f.s + clip + `<g clip-path="url(#pc)">` + band(flat, blind, "f4", 0.16) + band(mine, open, "f1", 0.25) + line(path(xs, T.map((t) => f.Y(flat(t)))), "f4", 2, DASH) + line(path(xs, T.map((t) => f.Y(mine(t)))), "f1", 2.6) + `</g><line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${300 - f.B}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + dot(f.X(0), f.Y(h), "ink", 5.5)]; });
  key(box, [["f4", "we know the height"], ["f1", "we know the height and the speed"], ["ink", "the inducing time", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); say(out, "A quarter of a memory later: ", [`${num(ahead(S.value, 0.25), 2)} ± ${num(2 * open(0.25), 2)}`], " if we know the state, and ", [`${num(ahead(0, 0.25), 2)} ± ${num(2 * blind(0.25), 2)}`], " if we only know the height."); }; S.input.oninput = () => { S.put(); draw(); }; draw();
}

// ---- lost variance between two inducing times (exact)
function lost(box, alt) {
  const WORDS = ["2 ℓ", "1 ℓ", "1/2 ℓ", "1/4 ℓ", "1/8 ℓ"], tools = make("div", box, "tools"), D = slider(tools, "Spacing", 0, 4, 1, 1, (v) => WORDS[v]); let k = KERNELS[1];
  const p = plot(make("div", box), alt, (W) => { const d = DATA.lost[k][D.value], n = d.states.length, f = frame(W, 270, [0, 1], [0, 1.06], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: [[0.03, "τₘ"], [0.5, "halfway"], [0.965, "τₘ₊₁"]], x: "time between two inducing times", y: "share of the variance that is lost", left: 42 }), xs = range(0, n - 1, 1).map((i) => f.X(i / (n - 1))); return [270, f.s + fill(area(xs, xs.map(() => f.Y(0)), d.states.map(f.Y)), "f1", 0.16) + line(path(xs, d.values.map(f.Y)), "f4", 2.4, DASH) + line(path(xs, d.states.map(f.Y)), "f1", 2.6)]; });
  const go = choose(box, KERNELS.map((n) => [n, n]), KERNELS[1], (v) => { k = v; draw(); }); key(box, [["f4", "inducing values"], ["f1", "inducing states"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const d = DATA.lost[k][D.value], m = (d.states.length - 1) / 2, pc = (v) => `${v < 0.0001 ? "less than 0.01" : num(100 * v, v < 0.01 ? 2 : v < 0.1 ? 1 : 0)} %`; say(out, "Halfway, states lose ", [pc(d.states[m])], " and values ", [pc(d.values[m])], k === KERNELS[0] ? ". For this kernel the state is the value, so the two are the same." : "."); }; D.input.oninput = () => { D.put(); draw(); }; go();
}

// ---- the precision of q(u) (computed)
function matrices(box, alt) {
  const row = make("div", box, "row"), one = (which, title) => { const M = DATA.links[which], n = M.length, div = make("div", row); make("b", div, "", title); plot(div, `${title}: ${alt}`, (W) => { const S = Math.min(W, 300), c = S / n; let s = `<rect width="${S}" height="${S}" fill="var(--panel)" opacity="0.5"/>`; M.forEach((r, i) => r.forEach((v, j) => { if (v > 1e-6) s += `<rect x="${(j * c).toFixed(1)}" y="${(i * c).toFixed(1)}" width="${(c - 1).toFixed(1)}" height="${(c - 1).toFixed(1)}" fill="var(--${which === "states" ? "f1" : "f4"})" opacity="${clamp(1 + Math.log10(v) / 4.5, 0.12, 1).toFixed(2)}"/>`; })); return [S, s]; }); };
  one("values", "8 inducing values"); one("states", "8 inducing states, two numbers each"); say(make("div", box, "say"), "Each square is a link between two numbers of the summary, on a logarithmic scale. An empty square is a link that is ", ["exactly zero"], ".");
}

// ---- nats lost against the number of inducing times (computed)
function nats(box, alt) {
  let k = KERNELS[1], view = 1; const p = plot(make("div", box), alt, (W) => { const c = DATA.nats[k], f = logs(W, 320, [-0.08, 2.05], view === 1 ? [-1.6, 5.3] : [-4.6, 0.2], [1, 2, 4, 8, 12, 24, 48, 96].filter((v) => W > 420 || v !== 12), "inducing times a day", view === 1 ? "nats lost, of 86,390 readings" : "typical error of the map, log power"); return [320, f.s + marks(f, c.values, view, "f4", DASH) + marks(f, c.states, view, "f1")]; });
  const go = choose(box, KERNELS.map((n) => [n, n]), k, (v) => { k = v; draw(); }), way = choose(box, [["nats", "The score"], ["map", "The map"]], "nats", (v) => { view = v === "nats" ? 1 : 2; draw(); });
  key(box, [["f4", "inducing values", "dot"], ["f1", "inducing states", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  function draw() { if (!out) return; p.redraw(); const at = (kind) => DATA.nats[k][kind].find((r) => r[0] === 12); view === 1 ? say(out, "With one every two hours, states lose ", [`${show(at("states")[1])} nats`], " and values ", [`${show(at("values")[1])}`], ". The exact score of this kernel is ", [`${count(DATA.score[k])}`], ".") : say(out, "With one every two hours, the map moves by ", [show(at("states")[2]) === "0.000" ? "less than 0.001" : show(at("states")[2])], " with states and by ", [show(at("values")[2])], " with values. The error bar of the exact map is about 0.05."); }
  queueMicrotask(() => { go(); way(); });
}

// ---- the settings that the bound picks (computed)
function settings(box, alt) {
  const WHAT = { memory: ["memory ℓ, days", [0, 6.4], [0, 2, 4, 6], 0, "days"], noise: ["noise σ_ε, log power", [0.53, 0.58], [0.53, 0.54, 0.55, 0.56, 0.57], 2, ""], size: ["size σ_f, log power", [0, 5.2], [0, 1, 2, 3, 4, 5], 0, ""] }; let k = "memory";
  const p = plot(make("div", box), alt, (W) => { const [name, y, ticks, d] = WHAT[k], a = DATA.refit.a_day, f = frame(W, 280, [-0.08, 1.45], y, { yticks: ticks, digits: d, xticks: a.map((v) => [Math.log10(v), `${v}`]), x: "inducing states a day", y: name, left: 42 }), xs = a.map((v) => f.X(Math.log10(v))), ys = DATA.refit[k].map((v) => f.Y(clamp(v, ...y))); return [280, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(DATA.exact[k])}" y2="${f.Y(DATA.exact[k])}" stroke="var(--ink)" stroke-width="1.6" ${DASH}/>` + line(path(xs, ys), "f1", 2.4) + xs.map((x, i) => dot(x, ys[i], "f1", 4.5)).join("")]; });
  const go = choose(box, [["memory", "Memory"], ["noise", "Noise"], ["size", "Size"]], "memory", (v) => { k = v; p.redraw(); const u = WHAT[v][4], n = (x) => `${num(x, v === "noise" ? 3 : 2)}${u && ` ${u}`}`, i = DATA.refit.a_day.indexOf(4); say(out, "One state a day says ", [n(DATA.refit[v][0])], ", four say ", [n(DATA.refit[v][i])], ", and the exact filter says ", [n(DATA.exact[v])], "."); });
  key(box, [["f1", "the best setting of the bound", "dot"], ["ink", "the best setting of the exact score"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- seconds (measured)
function cost(box, alt) {
  const SETS = { plain: [["filter and smoother over every minute", "f2", 'opacity="0.55"'], ["filter over every minute", "ink"], ["inducing values", "f4"], ["inducing states", "f1"]], real: [["real noise, every minute", "f2"], ["real noise, inducing states", "f1"]] }; let k = "plain", legend;
  const p = plot(make("div", box), alt, (W) => { const f = logs(W, 320, [1.1, 2.62], [-1.6, 2.2], [15, 30, 60, 120, 240, 365], "days of record, 1,440 readings each", "seconds, one core"); return [320, f.s + SETS[k].map(([n, c, more]) => (more ? line(path(DATA.cost[n].map((r) => f.x(r[0])), DATA.cost[n].map((r) => f.y(r[1]))), c, 9, more) : marks(f, DATA.cost[n], 1, c))).join("")]; });
  const go = choose(box, [["plain", "Gaussian noise"], ["real", "The noise of Step 6"]], "plain", (v) => { k = v; p.redraw(); legend?.remove(); legend = key(box, SETS[v].map(([n, c]) => [c, n.replace("real noise, ", "")])); }); go();
}

// ---- the silent buoy (real)
function silent(box, alt) {
  const s = DATA.silent, n = s.hum.length, first = new Date(s.first.replace(" ", "T") + "Z"), day0 = first.getUTCDate() + first.getUTCHours() / 24, seen = { near: false, line: true }, T = range(0, n - 1, 1).map((i) => day0 + i / 24);
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 330, [T[0], T[n - 1]], [0, 4.6], { yticks: [0, 1, 2, 3, 4], xticks: range(3, 19, W > 520 ? 2 : 4).map((d) => [d, `${d}`]), x: "December 2021, UTC", y: "height of the waves, m" }), xs = T.map(f.X), up = Math.exp(2 * s.spread); let o = f.s + fill(area(xs, s.hum.map((v) => f.Y(v / up)), s.hum.map((v) => f.Y(Math.min(4.6, v * up)))), "f1", 0.18);
    if (seen.line) o += line(path(xs, s.line.map(f.Y)), "muted", 1.8, DASH); if (seen.near) o += line(pieces(xs, s.near.map((v) => fallback(v, f.Y))), "f3", 1.8); return [330, o + line(path(xs, s.hum.map(f.Y)), "f1", 2.4) + line(pieces(xs, s.buoy.map((v) => fallback(v, f.Y))), "f4", 2)]; });
  const g = spaced(box); for (const [k, w] of [["line", "Straight line"], ["near", "The next buoy, 40 km away"]]) { const b = button(g, w, () => { seen[k] = !seen[k]; b.setAttribute("aria-pressed", seen[k]); p.redraw(); }); b.setAttribute("aria-pressed", seen[k]); }
  key(box, [["f4", "the buoy, until it stops"], ["f1", "from the hum, with two standard deviations"], ["muted", "straight line"], ["f3", "the next buoy, scaled"]]);
}

const FIGURES = { data, past, lost, matrices, nats, settings, cost, silent };
