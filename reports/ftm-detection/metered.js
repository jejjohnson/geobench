// ---- tutorial 25.3: fit the curve from releases, and from leaks of our own
const D = DATA, SITE = { ehrenberg: "Ehrenberg", casa_grande: "Casa Grande" };

function finds_only(box, alt) {
  const R = D.finds.rows, X = range(-0.3, 2, 0.02).map((e) => 10 ** e), words = R.map((r) => (r.kept === 1 ? "all misses kept" : r.kept ? `${pc(r.kept, 0)} of them` : "none")), C = ["f4", "f2", "f3", "f1"]; let now = 3;
  const go = curves(box, alt, { x: X, log: true, ticks: [1, 3, 10, 30, 100].map((v) => [v]), xlab: "gas let go, kg/h", ylab: "chance to be seen", y: [0, 1.03], rows: shareRows, first: nearest(X, 3), keys: R.map((r, k) => [C[k], words[k]]), lines: () => R.map((r, k) => ({ y: X.map((x) => seenAt(x, r.half, r.slope)), colour: C[k] })), tell: (i) => [`${D.finds.missed} of ${D.finds.passes} passes missed. A leak of `, [`${short(X[i])} kg/h`], " is seen with a chance of ", ...R.flatMap((r, k) => [k ? ", " : "", [pc(seenAt(X[i], r.half, r.slope), 0)], ` (${words[k]})`]), "."] });
}

function design(box, alt) {
  const word = (r) => (r.aim === "astray" ? `within ${short(r.factor)} times, aimed ${short(D.astray)} times too high` : `within ${short(r.factor)} times of the half-point`);
  views(box, ["error of the half-point", "error at 9 of 10"], 0, [0, 1].map((j) => (h) => bars(h, alt, D.design.map((r) => ({ words: word(r), value: (r.wrong[j] - 1) * 100, colour: r.aim === "astray" ? "f1" : "f4", r })), { most: 42, first: 1, show: (v) => `${num(v, 0)} %`, tell: (q) => [`${D.passes} releases between ${short(q.r.low)} and ${short(q.r.high)} kg/h get the ${j ? "leak that is seen 9 times of 10" : "half-point"} wrong by `, [`${num(q.value, 0)} %`], ", typically."] })));
}

function pictures(box, alt) {
  const P = D.days, tools = make("div", box, "tools"), host = make("div", box), n = P[0].map.rows, maps = P.map((p) => opened(p.map)), light = P.map((p) => opened(p.light)); let k = 0, mode = 0, hit = null;
  const row = make("div", host); const gas = make("div", row), ground = make("div", row); const out = quiet(box);
  const mark = [{ row: n / 2, column: n / 2, size: D.near }], drawGas = scene(gas, alt, n, n, (i) => maps[k][i], () => D.full, () => mark, (r, c) => { hit = r * n + c; tell(); }), drawLight = picture(ground, `${alt}: the ground`, n, n, (i) => grey(light[k][i]), (i) => { hit = i; tell(); });
  const tell = () => { const p = P[k]; say(out, `${date(p.day)}, ${SITE[p.site]}: `, [p.rate > D.nothing ? `${about(p.rate)} kg/h` : "the valve shut, or nearly"], p.wind && p.rate > D.nothing ? ` in ${num(p.wind, 1)} m/s` : "", ". ", p.clear ? [`Near the pad the map reaches ${num(p.strongest, 1)} noises, and our line is at ${num(p.line, 1)}: `][0] : "", [p.clear ? (p.seen ? "seen" : "not seen") : "clouds, no look"], p.teams ? `. ${p.teams_saw} of ${p.teams} teams saw it.` : ".", hit == null ? "" : ` This pixel: ${num(maps[k][hit], 1)} noises.`); };
  const go = () => { gas.style.display = mode ? "none" : ""; ground.style.display = mode ? "" : "none"; drawGas(); drawLight(); tell(); };
  pick(tools, P.map((p) => date(p.day).replace(/ 20\d\d/, "")), 0, (i) => { k = i; go(); }); const t2 = make("div", box, "tools"); pick(t2, ["gas", "ground"], 0, (m) => { mode = m; go(); }); key(box, [["f1", `like gas, full colour at ${D.full} noises`, "dot"], ["f4", "the opposite", "dot"]]);
}

function implants(box, alt) {
  const real = D.days.filter((p) => p.clear && p.rate > D.nothing).map((p) => ({ ...p, size: (p.rate * D.wind) / p.wind })), edges = range(2, 4.6, 0.2), sizes = D.sown.rate.map((q, k) => (q * D.wind) / D.sown.wind[k]), bins = edges.slice(1).map((b, k) => { const at = sizes.map((_, i) => i).filter((i) => lg(sizes[i]) > edges[k] && lg(sizes[i]) <= b); return { x: (edges[k] + b) / 2, n: at.length, share: at.reduce((s, i) => s + D.sown.seen[i], 0) / at.length }; }).filter((b) => b.n > 9);
  curves(box, alt, { x: D.grid, log: true, ticks: [100, 1000, 10000].map((v) => [v]), xlab: `leak, as if the wind were ${D.wind} m/s, kg/h`, ylab: "chance to be seen", y: TALL, rows: shareRows, first: nearest(D.grid, 3000), keys: [["f4", "leaks that we put in"], ["ink", "their shares", "dot"], ["f2", "the teams, on the metered ones"], ["f3", "metered, we see it", "dot"], ["f1", "metered, we don't", "dot"]], lines: () => [{ y: D.ours.y, lo: D.ours.lo, hi: D.ours.hi, colour: "f4" }, { y: D.teams.y, lo: D.teams.lo, hi: D.teams.hi, colour: "f2" }], more: (f) => bins.map((b) => dot(f.X(b.x), f.Y(b.share), "ink", 3.4)).join("") + passes(f, real.map((p) => p.size), real.map((p) => p.seen), 5), tell: (i) => [[`${about(D.grid[i])} kg/h`], ": our detector sees ", [pc(D.ours.y[i], 0)], " of the leaks that we put in, and a team sees ", [pc(D.teams.y[i], 0)], ` of the metered ones (${pc(D.teams.lo[i], 0)} to ${pc(D.teams.hi[i], 0)}).`] });
}

function shift(box, alt) {
  const S = D.shift, keep = S.tries.map((_, i) => i).filter((i) => S.tries[i] > 0.3 && S.tries[i] < 3.4), X = keep.map((i) => S.tries[i]), Y = keep.map((i) => S.density[i]);
  curves(box, alt, { x: X, log: true, ticks: [0.5, 1, 2, 3].map((v) => [v]), xlab: "half-point of real leaks, over that of ours", ylab: "how likely", y: [0, 1.05], rows: [], left: 10, first: nearest(X, 1), lines: () => [{ y: Y, colour: "f4" }], more: (f) => fill(area(X.map((x) => f.X(lg(x))), X.map(() => f.Y(0)), Y.map(f.Y)), "f4", 0.15) + line(path([f.X(0), f.X(0)], [f.Y(0), f.Y(1.05)]), "ink", 1.4, 'stroke-dasharray="5 4"'), tell: (i) => [`${num(X[i], 2)} times is ${pc(Y[i], 0)} as likely as the best. ${D.real.passes} metered passes say `, [`${num(S.factor.half, 2)}`], `, and 9 of 10 draws lie between ${num(S.factor.low, 2)} and ${num(S.factor.high, 2)}.`] });
}

const FIGURES = { finds_only, design, pictures, implants, shift };
