// ---- will the sun be out in an hour? clearness: 0 is dark, 1 is a clear sky, more than 1 has light from the sides of clouds
const D1 = DATA.days, GR = D1.grid, DENS = Object.fromEntries(Object.entries(D1.density).map(([k, s]) => [k, unpack(s, Int16Array)])), NG = GR.length;
const NAMES = { samples_mean: ["Two layers, the usual bound", "f4"], samples_log: ["Two layers, average the densities", "f2"], points_log: ["… with sigma points", "f3"], analogs: ["The 100 most similar hours", "f1"] };
const bell = (x, m, v) => Math.exp((-0.5 * (x - m) ** 2) / v) / Math.sqrt(2 * Math.PI * v), cutAt = (id, F, W, H) => `<clipPath id="${id}"><rect x="${F.L}" y="${F.T}" width="${W - F.L - F.R}" height="${H - F.T - F.B}"/></clipPath>`;
const TICKS = [[0, "0"], [0.5, "0.5"], [1, "1"], [1.5, "1.5"]], rows = (F, W, ticks) => ticks.map(([v, w]) => `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(v)}" y2="${F.Y(v)}" stroke="var(--rule)"/>` + text(F.L - 6, F.Y(v) + 4, w, "end")).join("");
const clock = (h) => { const m = Math.round(((h + 24) % 24) * 60); return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`; };

// ---- a day of sunshine, and the forecast for the next hour
function day(box, alt) {
  let kind = "samples_mean", which = 0, step = 0; const pick = choose(box, D1.names.map((n, i) => [i, n]), 0, (i) => { which = i; const L = D1.at[which].length; bar.input.max = L - 1; bar.value = i ? Math.round(0.45 * L) : D1.start; if (ready) go(); }); let ready = false;
  const tools = make("div", box, "tools"), bar = slider(tools, "Now", 0, 80, 1, 30, (v) => clock(D1.hours[which][Math.min(v, D1.hours[which].length - 1)])), row = make("div", box, "row"), left = make("div", row), right = make("div", row); row.style.gridTemplateColumns = "minmax(0, 1.7fr) minmax(0, 1fr)";
  const y = [-0.1, 1.55], now = () => clamp(step, 0, D1.at[which].length - 1);
  const p = plot(left, alt, (W) => {
    const H = 300, h = D1.hours[which], T = D1.trace[which], F = frame(W, H, [T.hours[0], T.hours[T.hours.length - 1]], y, { left: 30, yticks: [], xticks: range(Math.ceil(T.hours[0]), Math.floor(T.hours[T.hours.length - 1]), 2).map((v) => [v, clock(v)]), x: "local solar time", y: "clearness" }), t = h[now()];
    let s = F.s + rows(F, W, TICKS) + `<rect x="${F.X(t - 1)}" y="${F.T}" width="${F.X(t) - F.X(t - 1)}" height="${H - F.T - F.B}" fill="var(--panel)"/>`, d = "", pen = false;
    T.clear.forEach((v, i) => { if (v === null || T.hours[i] > t + 1e-6) pen = false; else { d += `${pen ? "L" : "M"}${F.X(T.hours[i]).toFixed(1)},${F.Y(v).toFixed(1)}`; pen = true; } });
    let f = ""; pen = false; T.clear.forEach((v, i) => { if (v === null || T.hours[i] < t - 1e-6) pen = false; else { f += `${pen ? "L" : "M"}${F.X(T.hours[i]).toFixed(1)},${F.Y(v).toFixed(1)}`; pen = true; } });
    const n = D1.at[which][now()]; return [H, s + line(f, "muted", 1.2, 'opacity="0.55"') + line(d, "ink", 1.8) + `<line x1="${F.X(t + 1)}" x2="${F.X(t + 1)}" y1="${F.T}" y2="${H - F.B}" stroke="var(--f1)" stroke-dasharray="4 3"/>` + dot(F.X(t + 1), F.Y(D1.later[n]), "f1", 5)];
  });
  const q = plot(right, "The forecast of the chosen model for one hour later, as a density that is drawn sideways", (W) => {
    const H = 300, n = D1.at[which][now()], F = frame(W, H, [0, 5], y, { left: 30, yticks: [], xticks: [], x: "how likely", y: "clearness in one hour" }), V = Array.from(GR, (_, i) => DENS[kind][n * NG + i] / 100), c = NAMES[kind][1], xs = V.map((v) => F.X(Math.min(v, 5)));
    return [H, F.s + rows(F, W, TICKS) + cutAt("day", F, W, H) + `<g clip-path="url(#day)">` + fill(path([F.X(0), ...xs, F.X(0)], [F.Y(GR[0]), ...GR.map(F.Y), F.Y(GR[NG - 1])]) + "Z", c, 0.25) + line(path(xs, GR.map(F.Y)), c, 2.2) + "</g>" + `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(D1.later[n])}" y2="${F.Y(D1.later[n])}" stroke="var(--f1)" stroke-width="2" stroke-dasharray="4 3"/>`];
  });
  const out = quiet(box), go = () => { step = bar.value; bar.put(); p.redraw(); q.redraw(); const n = D1.at[which][now()], i = clamp((D1.later[n] - GR[0]) / (GR[1] - GR[0]), 0, NG - 1), k = Math.floor(i), v = DENS[kind][n * NG + k] / 100; say(out, "What happened: ", [num(D1.later[n], 2)], ". The density there is ", [num(v, 2)], `, so the log score of this forecast is ${num(Math.log(Math.max(v, 0.005)), 1)}.`); };
  bar.input.oninput = go; key(box, [["ink", "until now"], ["f1", "one hour later"]]); const model = choose(box, Object.entries(NAMES).map(([k, [w]]) => [k, w]), kind, (k) => { kind = k; if (ready) go(); }); pick(); model(); ready = true; go();
}

// ---- a hidden number with an error bar goes through the second layer (live)
function through(box, alt) {
  let way = "samples", seed = 1; const S = DATA.stack.points_log, C = S.curve, step = C.h[1] - C.h[0], atH = (v, h) => { const i = clamp((h - C.h[0]) / step, 0, C.h.length - 1.001), k = Math.floor(i); return v[k] + (i - k) * (v[k + 1] - v[k]); };
  const tools = make("div", box, "tools"), mid = slider(tools, "Hidden number", -2.5, 2.5, 0.05, DATA.stack.start[0], (v) => num(v, 2)), sd = slider(tools, "Its error bar", 0.05, 1.5, 0.05, DATA.stack.start[1], (v) => num(v, 2));
  const ways = () => { if (way === "points") return S.points.map((x, i) => [x, S.share[i]]); const g = normals(seed * 7919); return range(1, 8, 1).map(() => [g(), 1 / 8]); };
  const row = make("div", box, "row"), left = make("div", row), right = make("div", row); row.style.gridTemplateColumns = "minmax(0, 1.5fr) minmax(0, 1fr)"; const y = [-0.2, 1.6], H = 320, big = (w) => 2 + 9 * Math.sqrt(w), send = () => ways().map(([x, w]) => { const h = mid.value + sd.value * x; return { h, w, m: atH(C.mean, h), v: atH(C.sd, h) ** 2 + S.noise ** 2 }; });
  const p = plot(left, alt, (W) => {
    const F = frame(W, H, [-3.5, 3.5], y, { left: 30, yticks: [], xticks: [-3, -2, -1, 0, 1, 2, 3].map((v) => [v, num(v, 0)]), x: "hidden number", y: "clearness in one hour" }), xs = C.h.map(F.X), base = H - F.B, hs = range(-3.5, 3.5, 0.05);
    let s = F.s + rows(F, W, TICKS) + cutAt("through", F, W, H) + `<g clip-path="url(#through)">` + fill(area(xs, C.mean.map((m, i) => F.Y(m - 1.645 * C.sd[i])), C.mean.map((m, i) => F.Y(m + 1.645 * C.sd[i]))), "f4", 0.2) + line(path(xs, C.mean.map(F.Y)), "f4", 2.2);
    s += fill(path(hs.map(F.X), hs.map((h) => base - 40 * Math.exp(-0.5 * ((h - mid.value) / sd.value) ** 2))) + `L${F.X(3.5)},${base}L${F.X(-3.5)},${base}Z`, "muted", 0.3);
    for (const { h, w, m } of send()) s += `<path d="M${F.X(h)},${base}V${F.Y(m)}H${W - F.R}" fill="none" stroke="var(--f3)" stroke-width="1" opacity="0.55"/>` + dot(F.X(h), base - 4, "f3", big(w)) + dot(F.X(h), F.Y(m), "f3", big(w)); return [H, s + "</g>"];
  });
  const q = plot(right, "The density that comes out, a sum of one bell for each way", (W) => {
    const L = send(), V = GR.map((g) => L.reduce((a, { m, v, w }) => a + w * bell(g, m, v), 0)), top = 1.1 * Math.max(...V), F = frame(W, H, [0, top], y, { left: 30, yticks: [], xticks: [], x: "how likely", y: "what comes out" });
    let s = F.s + rows(F, W, TICKS); for (const { m, v, w } of L) s += line(path(GR.map((g) => F.X(w * bell(g, m, v))), GR.map(F.Y)), "f3", 0.9, 'opacity="0.6"'); return [H, s + line(path(V.map(F.X), GR.map(F.Y)), "ink", 2.4)];
  });
  const go = () => { mid.put(); sd.put(); p.redraw(); q.redraw(); }; mid.input.oninput = sd.input.oninput = go; key(box, [["f4", "the second layer"], ["muted", "what the first layer says", "band"], ["f3", "a way through"], ["ink", "all ways together"]]);
  choose(box, [["samples", "8 random draws"], ["points", "8 learned sigma points"]], way, (k) => { way = k; again.disabled = k === "points"; go(); }); const g = make("div", box, "tools"), again = button(g, "Draw again", () => { seed++; go(); }); again.disabled = false; go();
}

// ---- the average of the logs against the log of the average (live)
function logs(box, alt) {
  const tools = make("div", box, "tools"), gap = slider(tools, "Distance between the two ways", 0, 1.2, 0.02, 0.8, (v) => num(v, 2)), wide = slider(tools, "Spread of each way", 0.06, 0.6, 0.01, 0.1, (v) => num(v, 2)), SHARE = DATA.share, Y = DATA.like, MID = Y.reduce((a, b) => a + b, 0) / Y.length, two = (g) => [MID - (1 - SHARE) * g, MID + SHARE * g];
  const score = (g, s) => { const [a, b] = two(g); let logs = 0, dens = 0; for (const y of Y) { const p = bell(y, a, s * s), q = bell(y, b, s * s); logs += SHARE * Math.log(p + 1e-300) + (1 - SHARE) * Math.log(q + 1e-300); dens += Math.log(SHARE * p + (1 - SHARE) * q + 1e-300); } return [logs / Y.length, dens / Y.length]; };
  let best = [[-1e9], [-1e9]]; for (const g of range(0, 1.2, 0.02)) for (const s of range(0.06, 0.6, 0.01)) score(g, s).forEach((v, i) => { if (v > best[i][0]) best[i] = [v, g, s]; });
  const p = plot(make("div", box), alt, (W) => {
    const H = 260, [lower, upper] = two(gap.value), s0 = wide.value, V = GR.map((x) => SHARE * bell(x, lower, s0 * s0) + (1 - SHARE) * bell(x, upper, s0 * s0)), bins = range(-0.2, 1.5, 0.1).map((b) => Y.filter((v) => v >= b && v < b + 0.1).length / Y.length / 0.1), top = 1.1 * Math.max(...V, ...bins), F = frame(W, H, [-0.2, 1.6], [0, top], { left: 8, yticks: [], xticks: TICKS, x: "clearness in one hour", y: "how often" }); let s = F.s;
    bins.forEach((v, i) => (s += `<rect x="${F.X(-0.2 + 0.1 * i) + 1}" y="${F.Y(v)}" width="${F.X(0.1) - F.X(0) - 2}" height="${F.Y(0) - F.Y(v)}" fill="var(--f1)" opacity="0.3"/>`));
    return [H, s + line(path(GR.map(F.X), GR.map((x) => F.Y(SHARE * bell(x, lower, s0 * s0)))), "f3", 1.2) + line(path(GR.map(F.X), GR.map((x) => F.Y((1 - SHARE) * bell(x, upper, s0 * s0)))), "f3", 1.2) + line(path(GR.map(F.X), V.map(F.Y)), "ink", 2.4)];
  });
  const out = quiet(box), go = () => { gap.put(); wide.put(); p.redraw(); const [a, b] = score(gap.value, wide.value); say(out, "Average of the logs: ", [num(a, 2)], `. Log of the average: `, [num(b, 2)], "."); }; gap.input.oninput = wide.input.oninput = go;
  key(box, [["f1", "what happened after hours like this", "band"], ["f3", "the two ways"], ["ink", "both together"]]); const g = make("div", box, "group"); [["Best for the average of the logs", 0], ["Best for the log of the average", 1]].forEach(([w, i]) => button(g, w, () => { gap.value = best[i][1]; wide.value = best[i][2]; go(); })); go();
}

// ---- every model at four stations (measured)
const LOOKS = { one_mean: ["one layer, usual bound", "muted"], points_mean: ["two layers, fixed points, logs", "f4"], samples_mean: ["two layers, samples, logs", "f4"], one_log: ["one layer, densities", "muted"], samples_log: ["two layers, samples, densities", "f2"], points_log: ["two layers, sigma points, densities", "f3"], waves_log: ["the same with random waves", "f3"], analogs: ["the 100 most similar hours", "f1"] };
function kinds(box, alt) {
  let what = "nats"; const p = plot(make("div", box), alt, (W) => {
    const wide = W > 560, left = wide ? 226 : 8, step = wide ? 30 : 42, top = 10, R = DATA.kinds, n = Object.keys(LOOKS).length, all = Object.values(R).flatMap((r) => r[what]), a = Math.min(...all), b = Math.max(...all), lo = a - 0.05 * (b - a), hi = b + 0.05 * (b - a), X = (v) => left + ((v - lo) / (hi - lo)) * (W - left - 8), H = top + n * step + 34, gap = what === "nats" ? 0.5 : 0.05; let s = "";
    for (const v of range(Math.ceil(lo / gap) * gap, hi, gap)) if (v <= hi) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${top}" y2="${top + n * step}" stroke="var(--rule)"/>` + text(X(v), top + n * step + 16, num(v, what === "nats" ? 1 : 2));
    Object.entries(LOOKS).forEach(([k, [w, c]], i) => { const y = top + (i + (wide ? 0.5 : 0.72)) * step, V = R[k][what], m = V.reduce((p, q) => p + q, 0) / V.length; s += (wide ? text(left - 10, y + 4, w, "end", "ink") : text(left, y - 13, w, "start", "ink")) + V.map((v) => `<circle cx="${X(v).toFixed(1)}" cy="${y}" r="3.4" fill="var(--${c})" opacity="0.45"/>`).join("") + `<path d="M${X(m)},${y - 9}V${y + 9}" stroke="var(--${c})" stroke-width="4"/>`; });
    return [H, s + text((left + W) / 2, H - 2, what === "nats" ? "log score of an hour, nats (more is better)" : "CRPS, clearness (less is better)")];
  });
  key(box, [["muted", "one station", "dot"], ["muted", "the average of four"]]); choose(box, [["nats", "Log score"], ["crps", "CRPS"]], what, (k) => { what = k; p.redraw(); })();
}

// ---- where the truth falls in the forecast (measured)
function ranks(box, alt) {
  let kind = "samples_mean"; const p = plot(make("div", box), alt, (W) => { const H = 220, V = DATA.ranks[kind], F = frame(W, H, [0, 1], [0, 3], { left: 26, yticks: [0, 1, 2, 3], xticks: [[0, "0"], [0.25, "0.25"], [0.5, "0.5"], [0.75, "0.75"], [1, "1"]], x: "share of the forecast that lies below what happened", y: "how often, 1 is right" }), w = (F.X(1) - F.X(0)) / V.length; return [H, F.s + V.map((v, i) => `<rect x="${F.X(i / V.length) + 1}" y="${F.Y(Math.min(v, 3))}" width="${w - 2}" height="${F.Y(0) - F.Y(Math.min(v, 3))}" fill="var(--${NAMES[kind][1]})" opacity="0.6"/>`).join("") + `<line x1="${F.X(0)}" x2="${F.X(1)}" y1="${F.Y(1)}" y2="${F.Y(1)}" stroke="var(--ink)" stroke-dasharray="5 4"/>`]; });
  choose(box, Object.entries(NAMES).map(([k, [w]]) => [k, w]), kind, (k) => { kind = k; p.redraw(); })();
}

// ---- how many ways (measured)
function ways(box, alt) {
  const V = DATA.ways, lx = Math.log2, K = { samples_log: NAMES.samples_log, points_log: ["Two layers, sigma points", "f3"] };
  const p = plot(make("div", box), alt, (W) => { const F = frame(W, 260, [0.8, 4.2], DATA.ways.range, { left: 34, digits: 2, yticks: DATA.ways.ticks, xticks: V.many.map((v) => [lx(v), num(v, 0)]), x: "ways through the stack in training", y: "log score, nats" }); return [260, F.s + `<line x1="${F.L}" x2="${W - F.R}" y1="${F.Y(V.one)}" y2="${F.Y(V.one)}" stroke="var(--f4)" stroke-width="1.6" stroke-dasharray="6 4"/>` + Object.entries(K).map(([k, [, c]]) => line(path(V.many.map((v) => F.X(lx(v))), V[k].map(F.Y)), c, 2.4) + V.many.map((v, i) => dot(F.X(lx(v)), F.Y(V[k][i]), c, 4)).join("")).join("")]; });
  key(box, [...Object.values(K).map(([w, c]) => [c, w]), ["f4", "the usual bound, 8 samples"]]); return p;
}

const FIGURES = { day, through, logs, kinds, ranks, ways };
