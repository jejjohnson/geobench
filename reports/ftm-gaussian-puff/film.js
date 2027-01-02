// ---- tutorial 4.2: a wind and a leak that change
const D = DATA, CLOCKS = ["18:36:29", "18:36:43", "18:36:58"], minutes = (s) => num(s / 60, 1), sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, num(v, 0)]), WINDS = { 10: "mast, 10 m", 11: "lidar, 11 m" };

// ---- three pictures of one plume
function film(box, alt) {
  const V = range(0, 2, 1).map((k) => opened(D.maps["g" + k])), tools = make("div", box, "tools"), host = make("div", box); let w = 0, hit = null;
  const go = scene(host, alt, D.rows, D.columns, (i) => V[w][i], () => D.full, () => [{ row: -D.west / D.size, column: -D.south / D.size, size: 3 }], (r, c) => { hit = [r, c]; tell(); }); key(host, [["f1", `gas, full colour at ${num(D.full, 0)} ppm·m; north is to the right`, "dot"]]); const out = quiet(host);
  const tell = () => { say(out, `The plume at ${CLOCKS[w]} UTC. The circle is the pipe, and the picture is ${count(D.columns * D.size)} m long.`); if (hit) { const [r, c] = hit, n = D.south + c * D.size; say(out, `At ${CLOCKS[w]}, ${num(n, 0)} m north of the pipe, this cell reads `, [`${about(Math.round(V[w][r * D.columns + c]))} ppm·m`], `. All gas of the strip across the plume there: ${n < 0 ? "none counted" : `${num(1000 * D.seen[w][Math.min(Math.floor(n / 150), 7)], 0)} g per metre`}.`); } };
  pick(tools, CLOCKS, 0, (k) => { w = k; go(); tell(); });
}

// ---- the wind before the pictures, and how far back the picture goes
function wind(box, alt) {
  const W = D.wind, t = W.when.map((v) => v - D.now[0]), use = t.map((v, i) => i).filter((i) => t[i] <= D.now[2] - D.now[0] + 20), x = use.map((i) => t[i]), R = D.winds[10].rows[0], far = (s) => between(R.age, R.far, -s);
  curves(box, alt, { x, first: nearest(x, -120), ticks: [-240, -180, -120, -60, 0].map((v) => [v, v ? num(v / 60, 0) : "picture"]), xlab: "minutes before the first picture", ylab: "wind, m/s", y: [0, 9.5], rows: [0, 2, 4, 6, 8].map((v) => [v, num(v, 0)]), lines: () => [{ y: use.map((i) => W.low[i]), colour: "f4", width: 1.5 }, { y: use.map((i) => W.high[i]), colour: "f1" }], keys: [["f1", "10 m above the ground"], ["f4", "2 m"]], tell: (i) => (x[i] >= 0 ? [`At the time of the pictures the wind is `, [`${num(W.high[use[i]], 1)} m/s`], " at 10 m."] : [`${minutes(-x[i])} minutes before the picture the wind was `, [`${num(W.high[use[i]], 1)} m/s`], `. Gas that left the pipe then, and has gone with the wind since, is `, [`${about(far(x[i]))} m`], " away."]) });
}

// ---- puffs in an hour of real wind
function follow(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), names = { steady: "a steady hour", turning: "a turning wind", calm: "hardly any wind" }, keys_ = Object.keys(names); let k = "turning", burst = false;
  const T = slider(tools, "minute of the hour", 5, 60, 1, 45, (v) => `${v}`), LAST = 40, leak = (m) => (burst ? (m >= 25 && m < 30 ? 5 : 0.2) : 1);
  const puffs = () => { const H = D.hours[k], u = H.speed.map((s, i) => -s * Math.sin((H.way[i] * Math.PI) / 180)), v = H.speed.map((s, i) => -s * Math.cos((H.way[i] * Math.PI) / 180)), out = []; for (let b = T.value; b > Math.max(0, T.value - LAST); b -= 0.25) { let x = 0, y = 0, s = 0; for (let t = b; t < T.value - 1e-9; t += 0.25) { const i = Math.min(Math.floor(t), 59); x += u[i] * 15; y += v[i] * 15; s += H.speed[i] * 15; } out.push({ x, y, s, m: leak(b - 0.25), age: T.value - b }); } const i = Math.min(Math.floor(T.value) - 1, 59); return { out, u: u[i], v: v[i], speed: H.speed[i] }; };
  let now = puffs(), hit = null; const SPAN = { steady: 3000, turning: 3000, calm: 900 };
  const p = plot(host, alt, (W) => { const H = Math.round(W * 0.86), all = now.out.filter((q) => Math.hypot(q.x, q.y) < SPAN[k]), ends = (v) => [Math.min(0, ...all.map(v)), Math.max(0, ...all.map(v))], [x0, x1] = ends((q) => q.x), [y0, y1] = ends((q) => q.y), z = Math.min(W / (x1 - x0 + 0.25 * SPAN[k]), H / (y1 - y0 + 0.25 * SPAN[k])), X = (x) => W / 2 + (x - (x0 + x1) / 2) * z, Y = (y) => H / 2 - (y - (y0 + y1) / 2) * z; now.X = X; now.Y = Y;
    const bar = [500, 200, 100].find((v) => v * z < W / 3), long = 3 * SPAN[k], puffsvg = all.map((q) => { const r = Math.max(2, 1.5 * wideOf("D", Math.max(q.s, 5)) * z); return `<circle cx="${X(q.x).toFixed(1)}" cy="${Y(q.y).toFixed(1)}" r="${r.toFixed(1)}" fill="var(--f1)" opacity="${clamp(0.5 * q.m * Math.min(1, 6 / r), 0.03, 0.8).toFixed(3)}"/>`; }).join("");
    return [H, `<clipPath id="inside"><rect width="${W}" height="${H}"/></clipPath><g clip-path="url(#inside)"><rect width="${W}" height="${H}" fill="var(--panel)"/>` + puffsvg + line(path([X(0), X((now.u / now.speed) * long)], [Y(0), Y((now.v / now.speed) * long)]), "f4", 2, 'stroke-dasharray="6 5"') + dot(X(0), Y(0), "ink", 5) + `<line x1="10" x2="${10 + bar * z}" y1="${H - 12}" y2="${H - 12}" stroke="var(--ink)" stroke-width="2"/>` + text(10, H - 18, `${bar} m`, "start", "ink") + (hit ? `<circle cx="${X(hit.x)}" cy="${Y(hit.y)}" r="6" fill="none" stroke="var(--ink)" stroke-width="2"/>` : "") + "</g>"]; });
  key(host, [["f1", "puffs, one every 15 s", "dot"], ["f4", "the straight plume of this minute's wind"], ["ink", "the well", "dot"]]); const out = quiet(host);
  const tell = () => (hit ? say(out, "This puff left the well ", [`${num(hit.age, 1)} minutes ago`], `. Since then it has gone ${about(hit.s)} m, and it is ${about(Math.round(Math.hypot(hit.x, hit.y)))} m from the well.`) : say(out, `Minute ${T.value}, wind ${num(now.speed, 1)} m/s. Touch a puff to see when it left the well.`));
  const go = () => { now = puffs(); hit = null; p.redraw(); tell(); }; hover(p.svg, (x, y) => { let b = 30; hit = null; now.out.forEach((q) => { const d = Math.hypot(now.X(q.x) - x, now.Y(q.y) - y); if (d < b) { b = d; hit = q; } }); p.redraw(); tell(); }, () => {}); arrows(p.svg, (d) => { T.value = clamp(T.value + d, 5, 60); go(); });
  sliding([T], go); pick(tools, keys_.map((q) => names[q]), 1, (i) => { k = keys_[i]; go(); }); pick(tools, ["a steady leak", "five minutes of burst"], 0, (i) => { burst = !!i; go(); });
}

// ---- gas per metre
function metre(box, alt) {
  const x = D.bins, big = (v) => v.map((q) => (q == null ? null : 1000 * q)), draws = Object.keys(WINDS).flatMap((w) => [0, 2].map((k) => [w, k]));
  views(box, draws.map(([w, k]) => `${CLOCKS[k]}, ${WINDS[w]}`), 0, draws.map(([w, k]) => (h) => { const S = D.winds[w], says = big(S.rows[k].says), seen = big(D.seen[k]), flat = (D.rate / 3600 / S.rows[k].read.wind) * 1000; curves(h, alt, { x, first: 5, ticks: metres(250, 1000, 250), xlab: "metres north of the pipe", ylab: "grams of methane per metre", y: [0, 45], rows: [0, 10, 20, 30, 40].map((v) => [v, num(v, 0)]), lines: () => [{ y: x.map(() => flat), colour: "ink", dash: true }, { y: says, colour: "f4" }, { y: seen, colour: "f1", dots: true }], keys: [["f1", "in the picture"], ["f4", "puffs in the wind of the record"], ["ink", "a steady plume in the wind of now"]], tell: (i) => [`${num(x[i] - 75, 0)} to ${num(x[i] + 75, 0)} m from the pipe the picture has `, [`${num(seen[i], 0)} g in each metre`], `. ${says[i] == null ? "The wind record doesn't reach back that far" : `The puffs say ${num(says[i], 0)}`}, a steady plume ${num(flat, 0)}.`] }); }));
}

// ---- the leak's history from one picture
function history(box, alt) {
  const draws = Object.keys(WINDS).flatMap((w) => [0, 2].map((k) => [w, k]));
  views(box, draws.map(([w, k]) => `${CLOCKS[k]}, ${WINDS[w]}`), 0, draws.map(([w, k]) => (h) => { const R = D.winds[w].rows[k].read, pts = (q) => q.leak.map((v, i) => [q.ago[i] == null ? null : -q.ago[i] / 60, v]).filter(([a]) => a != null), a = pts(R.flat), b = pts(R.tape); let i = Math.min(5, b.length - 1);
    const p = sheet(h, alt, { x: [-5, 0], y: [0, 1060], xticks: [-5, -4, -3, -2, -1, 0].map((v) => [v, num(v, 0)]), yticks: [0, 250, 500, 750, 1000].map((v) => [v, num(v, 0)]), xlab: "minutes before the picture", ylab: "leak rate, kg/h", draw: (X, Y) => line(path([X(-5), X(0)], [Y(D.rate), Y(D.rate)]), "ink", 1.6, 'stroke-dasharray="5 4"') + [[a, "f4"], [b, "f1"]].map(([q, c]) => line(path(q.map((v) => X(v[0])), q.map((v) => Y(v[1]))), c) + q.map((v, n) => dot(X(v[0]), Y(v[1]), c, n === i ? 6 : 4)).join("")).join("") });
    key(h, [["f1", "read with the wind of the record"], ["f4", "read with the wind of now"], ["ink", "the meter at the time of the pictures"]]); const out = quiet(h), go = () => { p.redraw(); say(out, `The gas at ${num(D.bins[i], 0)} m. With the wind of now it left ${num(-a[i][0], 1)} minutes ago, from a leak of ${about(a[i][1])} kg/h. `, ...(b[i] ? ["With the record it left ", [`${num(-b[i][0], 1)} minutes ago, from a leak of ${about(b[i][1])} kg/h`], "."] : ["The record doesn't reach back that far."])); };
    pointing(p, () => a, (k) => { i = k; go(); }); go(); }));
}

// ---- how far beside
function turns(box, alt) {
  const names = { 1: "the wind of the last minute", 10: "the mean of ten minutes", 60: "the mean of an hour" }, far = Object.keys(D.turns);
  views(box, far.map((a) => `${count(+a)} m from the leak`), 1, far.map((a) => (h) => { const S = D.turns[a]; rowsOf(h, alt, Object.keys(names).map((n, k) => ({ words: names[n], half: lg(Math.max(S.off[n][1], 1)), likely: [S.off[n][0], S.off[n][2]].map((v) => lg(Math.max(v, 1))), real: S.off[n], out: S.outside[n].D, colour: ["f1", "f3", "f4"][k] })), { first: 1, x: [0, 3.4], ticks: [1, 10, 100, 1000].map((v) => [lg(v), count(v)]), xlab: "metres beside the straight plume", tell: (r) => [`With ${r.words} the gas is `, [`${num(r.real[1], 0)} m`], ` beside the straight plume in the middle case, and up to ${about(Math.round(r.real[2]))} m in 9 of 10. In ${pc(r.out, 0)} of the cases that's outside a plume of letter D. The gas took ${num(S.age[1], 0)} minutes to get there.`] }); }));
}

const FIGURES = { film, wind, follow, metre, history, turns };
