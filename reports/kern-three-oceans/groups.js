// ---- 1,200 samples of sea water: salinity and temperature
const SALT = Array.from(unpack(DATA.salt, Int16Array), (v) => 35 + v / 1000), WARM = Array.from(unpack(DATA.warm, Int16Array), (v) => v / 1000), N = SALT.length, whole = (s) => Array.from(unpack(s, Int8Array)), SEA = whole(DATA.sea);
const TINT = ["f4", "f1", "f3", "f2", "ink", "muted", "rule"], NAMES = DATA.seas, standard = (v) => { const m = v.reduce((a, b) => a + b) / N, s = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / N); return v.map((x) => (x - m) / s); }, Z1 = standard(SALT), Z2 = standard(WARM);
const axes = (W, H = 340) => frame(W, H, [33.2, 39.6], [0, 30], { yticks: [0, 10, 20, 30], xticks: [34, 35, 36, 37, 38, 39].map((v) => [v, `${v}`]), x: "salinity", y: "temperature, °C" });
const orders = (k, at = []) => (k ? orders(k - 1).flatMap((p) => range(0, k - 1, 1).map((i) => [...p.slice(0, i), k - 1, ...p.slice(i)])) : [at]), THREE = orders(3);
// the share in the right group, and the names that make it largest
const match = (a) => { const C = [0, 1, 2].map(() => [0, 0, 0]); a.forEach((g, i) => C[g][SEA[i]]++); const sum = (p) => p.reduce((s, c, g) => s + C[g][c], 0), p = THREE.reduce((b, q) => (sum(q) > sum(b) ? q : b)); return { p, share: sum(p) / N }; };
const cloud = (f, a) => range(0, N - 1, 1).map((i) => `<circle cx="${f.X(SALT[i]).toFixed(1)}" cy="${f.Y(WARM[i]).toFixed(1)}" r="2.6" fill="var(--${a ? TINT[a[i]] : "ink"})" fill-opacity="${a ? 0.75 : 0.4}"/>`).join(""), percent = (v) => `${num(100 * v, v > 0.985 && v < 0.9995 ? 1 : 0)} %`;

// ---- the samples, and what three methods make of them
function water(box, alt) {
  const WAYS = { none: [null, "No colours"], sea: [SEA, "The true seas"], means: [whole(DATA.means), "k-means"], rbf: [whole(DATA.RBF["0.3"]), "Kernel k-means, RBF"], graph: [whole(DATA.graph[DATA.near]), "Graph of neighbours"] }, tools = make("div", box, "tools"); let id = "none";
  const p = plot(box, alt, (W) => { const f = axes(W); return [340, f.s + cloud(f, WAYS[id][0])]; }), k = key(box, NAMES.map((n, i) => [TINT[i], n, "dot"])), out = quiet(box);
  choose(tools, Object.entries(WAYS).map(([a, [, w]]) => [a, w]), id, (a) => { id = a; k.style.visibility = a === "none" ? "hidden" : ""; p.redraw(); a === "none" ? say(out, "This is all that a method gets. How many groups do you see?") : a === "sea" ? say(out, "Where the samples come from. No method sees this.") : say(out, [percent(match(WAYS[a][0]).share)], " of the samples are in the right group."); })();
}

// ---- k-means and kernel k-means, one step at a time, in the browser
function step(box, alt) {
  const tools = make("div", box, "tools"), LENGTH = [0, 0.15, 0.2, 0.3, 0.5, 1, 2]; let length = 0, a, seed = 1, steps = 0, done = false, K = null; const rows = range(0, N - 1, 1);
  const table = () => { K = rows.map((i) => Float32Array.from(rows, (j) => (length ? Math.exp(-((Z1[i] - Z1[j]) ** 2 + (Z2[i] - Z2[j]) ** 2) / (2 * length * length)) : Z1[i] * Z1[j] + Z2[i] * Z2[j]))); };
  const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }, apart = (i, j) => K[i][i] + K[j][j] - 2 * K[i][j];
  const assign = (D) => rows.map((i) => { let b = 0; for (const g of [1, 2]) if (D[g][i] < D[b][i]) b = g; return b; });
  const begin = () => { const at = [Math.floor(random() * N)]; while (at.length < 3) { const d = rows.map((i) => Math.max(0, Math.min(...at.map((j) => apart(i, j))))); let u = random() * d.reduce((x, y) => x + y); at.push(Math.max(0, d.findIndex((v) => (u -= v) <= 0))); } a = assign(at.map((j) => rows.map((i) => apart(i, j)))); steps = 0; done = false; };
  const toMeans = () => [0, 1, 2].map((g) => { const m = rows.filter((i) => a[i] === g), s = rows.map((i) => { let t = 0; const r = K[i]; for (const j of m) t += r[j]; return t / m.length; }), own = m.reduce((t, i) => t + s[i], 0) / m.length; return rows.map((i) => (m.length ? K[i][i] - 2 * s[i] + own : Infinity)); });
  const once = () => { const b = assign(toMeans()); done = b.every((g, i) => g === a[i]); a = b; if (!done) steps++; };
  const p = plot(box, alt, (W) => { const f = axes(W), q = match(a).p; return [340, f.s + cloud(f, a.map((g) => q[g]))]; }), more = make("div", box, "tools"), out = quiet(box);
  const go = () => { const D = toMeans(), sum = a.reduce((t, g, i) => t + D[g][i], 0); p.redraw(); say(out, done ? "Finished. " : `Step ${steps}. `, [percent(match(a).share)], " in the right group. Sum of the squared distances to the means: ", [num(sum, 0)], "."); };
  button(more, "One step", () => { once(); go(); }); button(more, "To the end", () => { for (let i = 0; i < 200 && !done; i++) once(); go(); }); button(more, "New random start", () => { begin(); go(); });
  choose(tools, LENGTH.map((l) => [`${l}`, l ? `RBF ${l}` : "k-means"]), "0", (l) => { length = +l; table(); begin(); go(); })();
}

// ---- the graph: the groups, and the same samples on its smoothest functions
function graph(box, alt) {
  const tools = make("div", box, "tools"), MANY = Object.keys(DATA.graph).map(Number).sort((x, y) => x - y), ALL = Object.fromEntries(MANY.map((n) => [n, whole(DATA.graph[n])]));
  const t = slider(tools, "Neighbours", 0, MANY.length - 1, 1, MANY.indexOf(DATA.near), (i) => `${MANY[i]}`), far = (i, j) => (Z1[i] - Z1[j]) ** 2 + (Z2[i] - Z2[j]) ** 2, rows = range(0, N - 1, 1), near = rows.map((i) => rows.filter((j) => j !== i).map((j) => [far(i, j), j]).sort((x, y) => x[0] - y[0]).slice(0, 30).map((e) => e[1]));
  const p = plot(box, alt, (W) => { const f = axes(W), n = Math.min(MANY[t.value], 30); return [340, f.s + `<path d="${rows.map((i) => near[i].slice(0, n).map((j) => `M${f.X(SALT[i]).toFixed(0)},${f.Y(WARM[i]).toFixed(0)}L${f.X(SALT[j]).toFixed(0)},${f.Y(WARM[j]).toFixed(0)}`).join("")).join("")}" stroke="var(--muted)" stroke-opacity="0.25" fill="none"/>` + cloud(f, ALL[MANY[t.value]])]; });
  key(box, NAMES.map((n, i) => [TINT[i], n, "dot"])); const out = quiet(box), go = () => { const n = MANY[t.value], e = DATA.pieces[n]; p.redraw(); say(out, `${e >= 8 ? "The graph is in 8 or more pieces. " : e > 1 ? `The graph is in ${e} pieces. ` : "The graph is in one piece. "}`, [percent(match(ALL[n]).share)], ` of the samples are in the right group.${n > 30 ? " (The picture shows only 30 lines for each sample.)" : ""}`); };
  t.input.oninput = () => { t.put(); go(); }; go();
}

// ---- how many groups?
function many(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "Groups", 2, 7, 1, 3, (k) => `${k}`), mean = (v) => v.reduce((x, y) => x + y) / v.length;
  const p = plot(box, alt, (W) => { const f = axes(W, 300); return [300, f.s + cloud(f, whole(DATA.groups[t.value]))]; });
  const q = plot(box, "How well the groups of two halves agree, for 2 to 7 groups", (W) => { const f = frame(W, 200, [1.6, 7.4], [0.6, 1], { yticks: [0.6, 0.8, 1], digits: 1, xticks: [2, 3, 4, 5, 6, 7].map((v) => [v, `${v}`]), x: "groups", y: "agreement of two halves" }), S = DATA.stable, K = Object.keys(S); return [200, f.s + K.map((k) => S[k].map((v) => dot(f.X(+k), f.Y(v), "muted", 2.2)).join("")).join("") + line(path(K.map((k) => f.X(+k)), K.map((k) => f.Y(mean(S[k])))), "f4") + K.map((k) => dot(f.X(+k), f.Y(mean(S[k])), +k === t.value ? "f1" : "f4", +k === t.value ? 6 : 4)).join("")]; });
  key(box, [["f4", "mean of ten draws"], ["muted", "one draw of samples", "dot"]]); const out = quiet(box), go = () => { p.redraw(); q.redraw(); say(out, `With ${t.value} groups, `, [percent(mean(DATA.stable[t.value]))], " of the samples get the same group from both halves."); };
  t.input.oninput = () => { t.put(); go(); }; go();
}

const FIGURES = { water, step, graph, many };
