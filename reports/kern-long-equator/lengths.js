// ---- page 9.1: the lengths of a kernel, found by a gradient
const middle = (v) => { const s = [...v].sort((a, b) => a - b), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; }, logs = (f) => ({ ...f, at: (v) => f.X(Math.log10(v)), up2: (v) => f.Y(Math.log10(v)) });
const warmth = (t) => (t < 0.5 ? mix(rgb("f4"), rgb("paper"), 2 * t) : mix(rgb("paper"), rgb("f1"), 2 * t - 1)), css = (c) => `rgb(${c})`;
const km = (v) => `${count(Math.round(v * 100) * 10)} km`;

function maps(parent, alt) {
  const [HIGH, WIDE] = DATA.shape, [cold, warm] = DATA.range, P = Object.fromEntries(Object.entries(DATA.places).map(([k, v]) => [k, Array.from(unpack(v, Int16Array), (q) => q / 100)]));
  const M = Object.fromEntries(Object.entries(DATA.maps).map(([k, v]) => [k, unpack(v, Int16Array)])), tools = make("div", parent, "tools"); let id = "two", seen = false;
  const p = plot(parent, alt, (W) => {
    const H = Math.max(190, W * 0.36), f = frame(W, H, [140, 280], [-20, 20], { left: 34, yticks: [], xticks: [[160, "160° E"], [200, "160° W"], [240, "120° W"]], x: " ", y: " " }), w = (W - f.L - f.R) / WIDE, h = (H - f.T - f.B) / HIGH, v = M[id], hue = (t) => css(warmth((t - cold) / (warm - cold)));
    let s = ""; for (let i = 0; i < HIGH * WIDE; i++) s += `<rect x="${(f.L + (i % WIDE) * w).toFixed(1)}" y="${(f.T + Math.floor(i / WIDE) * h).toFixed(1)}" width="${(w + 0.5).toFixed(1)}" height="${(h + 0.5).toFixed(1)}" fill="${v[i] < 0 ? "var(--muted)" : hue(v[i] / 100)}"/>`;
    if (seen) s += P.lon.map((q, i) => `<circle cx="${f.X(q).toFixed(1)}" cy="${f.Y(P.lat[i]).toFixed(1)}" r="2.6" fill="${hue(P.t[i])}" stroke="var(--ink)" stroke-width="0.6"/>`).join("");
    const [a, b] = DATA.lengths[id].map((q) => q / 0.1112);   // degrees
    s += `<ellipse cx="${f.X(200)}" cy="${f.Y(0)}" rx="${(f.X(a) - f.X(0)).toFixed(1)}" ry="${(f.Y(0) - f.Y(b)).toFixed(1)}" fill="none" stroke="var(--ink)" stroke-width="2"/>` + dot(f.X(200), f.Y(0));
    return [H, s + f.s + [[-10, "10° S"], [0, "0°"], [10, "10° N"]].map(([q, t]) => text(f.L - 3, f.Y(q) + 4, t.replace("° ", "°"), "end")).join("")];
  });
  scale(parent, `${cold} °C`, `${warm} °C`, warmth); const out = quiet(parent);
  const go = () => { p.redraw(); const [a, b] = DATA.lengths[id]; say(out, "Length from east to west ", [km(a)], ", from north to south ", [km(b)], ". The outline shows how far one length reaches from its middle."); };
  onTheme(() => p.redraw()); const first = choose(tools, [["one length", "One length"], ["two", "Two lengths"]], id, (a) => { id = a; go(); }); const b = button(tools, "Show the profiles", () => { seen = !seen; b.setAttribute("aria-pressed", seen); p.redraw(); }); b.setAttribute("aria-pressed", false); first();
}

// ---- the error over the two lengths, and four ways down
const NAMED = ["both 1,000 km", "both short", "long and short", "both long"];
function surface(parent, alt) {
  const S = DATA.surface, n = S.east.length, lo = Math.min(...S.errors.flat()), hue = (v) => css(mix(mix(rgb("f4"), rgb("paper"), 0.1), rgb("paper"), Math.sqrt(Math.log(v / lo) / Math.log(3.2 / lo)))); let id = "0", upto = 99;
  const tools = make("div", parent, "tools"), e = S.east.map(Math.log10), u = S.north.map(Math.log10), step = [(e[1] - e[0]) / 2, (u[1] - u[0]) / 2];
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 600), f = logs(frame(W, 360, [e[0] - step[0], e.at(-1) + step[0]], [u[0] - step[1], u.at(-1) + step[1]], { left: 58, yticks: [], xticks: [0.5, 1, 3, 10, 30].map((v) => [Math.log10(v), count(v * 1000)]), x: "length from east to west, km", y: "length from north to south, km" }));
    let s = ""; S.errors.forEach((r, i) => r.forEach((v, j) => { const x = f.X(e[j] - step[0]), y = f.Y(u[i] + step[1]); s += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(f.X(e[j] + step[0]) - x + 0.5).toFixed(1)}" height="${(f.Y(u[i] - step[1]) - y + 0.5).toFixed(1)}" fill="${hue(v)}"/>`; }));
    s += `<path d="M${f.X(Math.max(e[0], u[0]))},${f.Y(Math.max(e[0], u[0]))}L${f.X(u.at(-1))},${f.Y(u.at(-1))}" stroke="var(--muted)" stroke-dasharray="4 3" fill="none"/>`;
    const w = DATA.walks[+id].slice(0, upto + 1); s += line(path(w.map((q) => f.at(q[0])), w.map((q) => f.up2(q[1]))), "f1", 2.5) + w.map((q, i) => dot(f.at(q[0]), f.up2(q[1]), "f1", i === w.length - 1 ? 5.5 : 3.5)).join("");
    return [360, s + f.s + [0.1, 0.3, 1, 3].map((v) => text(f.L - 6, f.up2(v) + 4, count(v * 1000), "end")).join("")]; });
  const walk = slider(parent, "Step", 0, 30, 1, 30, (v) => String(v)), out = quiet(parent);
  const go = () => { upto = walk.value; p.redraw(); const w = DATA.walks[+id][Math.min(upto, DATA.walks[+id].length - 1)]; say(out, `Step ${Math.min(upto, DATA.walks[+id].length - 1)}: `, [km(w[0])], " from east to west, ", [km(w[1])], " from north to south, error ", [`${num(w[2], 2)} °C`], "."); };
  walk.input.oninput = () => { walk.put(); go(); }; onTheme(() => p.redraw());
  key(parent, [["f4", "darker: smaller error", "band"], ["muted", "both lengths the same"], ["f1", "the steps of the gradient"]]);
  choose(tools, NAMED.map((w, i) => [String(i), `Start: ${w}`]), id, (a) => { id = a; walk.input.max = DATA.walks[+a].length - 1; walk.value = DATA.walks[+a].length - 1; go(); })();
}

// ---- the race
function race(parent, alt) {
  const R = DATA.race, ratio = R.seconds.slope / R.seconds.error, best = (v) => { let b = Infinity; return v.map((q) => (b = Math.min(b, q))); }, guess = best(R.guesses), top = 2.2, bottom = 1.2, end = R.guesses.length;
  plot(parent, alt, (W0) => { const W = Math.min(W0, 640), f = frame(W, 300, [0, Math.log10(end * 1.05)], [bottom, top], { left: 40, digits: 1, yticks: [1.2, 1.4, 1.6, 1.8, 2, 2.2], xticks: [1, 3, 10, 30, 100, 200].map((v) => [Math.log10(v), count(v)]), x: "work, in solves without a gradient", y: "best held-out error so far, °C" }), X = (v) => f.X(Math.log10(v));
    return [300, f.s + inside(f, W, 300, line(path(guess.map((_, i) => X(i + 1)), guess.map(f.Y)), "muted", 3) + R.gradient.map((g) => { const b = best(g); return line(path(b.map((_, i) => X((i + 1) * ratio)), b.map(f.Y)), "f1", 2); }).join(""))]; });
  key(parent, [["f1", "the gradient, from five starts"], ["muted", "random guesses"]]);
}

// ---- how many profiles
function counts(parent, alt) {
  const N = Object.keys(DATA.counts).map(Number), SETS = { "one length": ["one length", "muted"], two: ["two lengths", "f4"], "and the hour": ["with day and hour, four lengths", "f1"] }, tools = make("div", parent, "tools"); let at = 1;
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 300, [Math.log(45), Math.log(1100)], [1, 3.1], { left: 36, yticks: [1, 1.5, 2, 2.5, 3], digits: 1, xticks: N.map((n) => [Math.log(n), count(n)]), x: "profiles to learn from", y: at ? "error on hidden floats, °C" : "error that the fit reports, °C" });
    return [300, f.s + Object.entries(SETS).map(([k, [, c]]) => { const v = N.map((n) => DATA.counts[n][k][at]); return line(path(N.map((n) => f.X(Math.log(n))), v.map(f.Y)), c, 2.5) + v.map((q, i) => dot(f.X(Math.log(N[i])), f.Y(q), c, 4)).join(""); }).join("")]; });
  key(parent, Object.values(SETS).map(([w, c]) => [c, w]));
  choose(tools, [["1", "On hidden floats"], ["0", "What the fit reports"]], "1", (a) => { at = +a; p.redraw(); })();
}

const FIGURES = { maps, surface, race, counts };
