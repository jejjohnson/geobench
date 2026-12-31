// ---- the stations off California in autumn 2012
const WAYS = { alone: ["f4", "Nitrate alone"], same: ["muted", "Shared, same places"], more: ["f3", "Shared, more places"], there: ["f2", "Shared, also at the hidden places"], inputs: ["f1", "The other two as inputs"] };
const SEEN = new Set(DATA.shown.seen), HID = [...new Set(DATA.shown.station)].sort((a, b) => DATA.lon[a] - DATA.lon[b]), chart = (W) => { const [w, e, s, n] = [-125.2, -116.9, 29.6, 35.6], k = Math.cos((32.6 * Math.PI) / 180), H = (W * (n - s)) / ((e - w) * k); return { H, X: (v) => ((v - w) / (e - w)) * W, Y: (v) => H - ((v - s) / (n - s)) * H }; };
const coast = (c) => DATA.land.map((r) => `<path d="M${range(0, r.length / 2 - 1, 1).map((i) => `${c.X(r[2 * i]).toFixed(1)},${c.Y(r[2 * i + 1]).toFixed(1)}`).join("L")}Z" fill="var(--rule)"/>`).join("");
const circle = (x, y, r, fill, edge = "none") => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="${edge}" stroke-width="2"/>`;

function where(box, alt) {
  const tools = make("div", box, "tools"), hidden = new Set(HID), TELL = { alone: "Only the nitrate of 6 stations", same: "All three at the same 6 stations", more: "Temperature and salinity at all stations but the hidden ones", there: "Temperature and salinity also at the hidden stations" }; let id = "alone";
  const p = plot(box, alt, (W) => { const c = chart(W); return [c.H, inside({ L: 0, R: 0, T: 2, B: 2 }, W, c.H, coast(c)) + DATA.lon.map((x, s) => { const X = c.X(x), Y = c.Y(DATA.lat[s]), ts = id === "there" || (id === "more" && !hidden.has(s)) || (id === "same" && SEEN.has(s)); return (hidden.has(s) ? circle(X, Y, 8, "none", "var(--ink)") : "") + circle(X, Y, ts ? 4.5 : 1.8, ts ? "var(--f3)" : "var(--muted)") + (SEEN.has(s) ? circle(X, Y, 8, "none", "var(--f1)") : ""); }).join("")]; });
  key(box, [["f1", "nitrate measured (ring)", "dot"], ["f3", "temperature and salinity measured", "dot"], ["ink", "nitrate wanted (ring)", "dot"]]); const out = quiet(box);
  choose(tools, Object.entries(TELL).map(([k]) => [k, WAYS[k][1]]), id, (k) => { id = k; p.redraw(); say(out, `${TELL[k]}. Error of the nitrate with 6 stations: `, [`${num(DATA.errors[k][6], 1)} µmol/kg`], "."); })();
}

// ---- one hidden station after the other, from west to east
function profiles(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "Hidden station", 1, HID.length, 1, 1, (v) => `${v} of ${HID.length}, ${num(-DATA.lon[HID[v - 1]], 1)}° W`), SHOW = ["alone", "there", "inputs"], D = DATA.shown;
  const rows = () => D.station.map((s, i) => i).filter((i) => D.station[i] === HID[t.value - 1]).sort((a, b) => D.depth[a] - D.depth[b]), off = (k, r) => Math.sqrt(r.reduce((a, i) => a + (D.guess[k][i] - D.truth[i]) ** 2, 0) / r.length);
  const p = plot(box, alt, (W) => { const r = rows(), f = frame(W, 330, [-4, 44], [-520, 12], { yticks: [0, 100, 200, 300, 400, 500].map((v) => -v), xticks: [0, 10, 20, 30, 40].map((v) => [v, `${v}`]), x: "nitrate, µmol/kg", y: "depth, m" }); return [330, f.s + inside(f, W, 330, SHOW.map((k) => line(path(r.map((i) => f.X(D.guess[k][i])), r.map((i) => f.Y(-D.depth[i]))), WAYS[k][0], 2.4)).join("")) + r.map((i) => dot(f.X(D.truth[i]), f.Y(-D.depth[i]), "ink", 3.4)).join("")]; });
  key(box, [["ink", "the bottles", "dot"], ...SHOW.map((k) => WAYS[k])]); const out = quiet(box), go = () => { const r = rows(); p.redraw(); say(out, "Error at this station: alone ", [`${num(off("alone", r), 1)}`], ", shared ", [`${num(off("there", r), 1)}`], ", as inputs ", [`${num(off("inputs", r), 1)} µmol/kg`], "."); }; t.input.oninput = () => { t.put(); go(); }; go();
}

// ---- how many stations
function curves(box, alt) {
  const M = [3, 6, 12, 24, 60], lx = (m) => Math.log2(m), p = plot(box, alt, (W) => { const f = frame(W, 300, [1.45, 6.05], [0, 6.9], { yticks: [0, 2, 4, 6], xticks: M.map((m) => [lx(m), `${m}`]), x: "stations with nitrate", y: "error, µmol/kg" }); return [300, f.s + Object.entries(WAYS).map(([k, [c]]) => line(path(M.map((m) => f.X(lx(m))), M.map((m) => f.Y(DATA.errors[k][m]))), c, 2.4, k === "same" ? 'stroke-dasharray="6 4"' : "") + M.map((m) => dot(f.X(lx(m)), f.Y(DATA.errors[k][m]), c, 3)).join("")).join("")]; });
  key(box, Object.values(WAYS)); const e = (k, m) => num(DATA.errors[k][m], 1); say(quiet(box), "With 6 stations: alone ", [`${e("alone", 6)}`], `, more places ${e("more", 6)}, also at the hidden places `, [`${e("there", 6)}`], ", as inputs ", [`${e("inputs", 6)} µmol/kg`], `. With 60: ${e("alone", 60)}, ${e("more", 60)}, ${e("there", 60)} and ${e("inputs", 60)}.`);
}

// ---- nitrate against temperature or salinity, all depths or one
function relation(box, alt) {
  const B = Object.fromEntries(Object.entries(DATA.bottles).map(([k, v]) => [k, Array.from(unpack(v, Int16Array))])), T = { temperature: ["temperature, °C", [2, 22], [5, 10, 15, 20]], salinity: ["salinity", [32.6, 34.8], [33, 33.5, 34, 34.5]] }, tools = make("div", box, "tools"), layer = make("div", box, "tools"); let id = "temperature", at = "all";
  const p = plot(box, alt, (W) => { const [x, dom, ticks] = T[id], f = frame(W, 300, dom, [-2, 45], { yticks: [0, 10, 20, 30, 40], xticks: ticks.map((v) => [v, `${v}`]), x, y: "nitrate, µmol/kg" }); return [300, f.s + inside(f, W, 300, B.depth.map((z, i) => (at === "all" || (z > 85 && z < 115) ? dot(f.X(B[id][i] / 100), f.Y(B.nitrate[i] / 100), at === "all" ? "f4" : "f1", at === "all" ? 1.7 : 3) : "")).join(""))]; });
  const out = quiet(box), like = () => { const q = B.depth.map((z, i) => i).filter((i) => at === "all" || (B.depth[i] > 85 && B.depth[i] < 115)), m = (k) => q.reduce((a, i) => a + B[k][i], 0) / q.length, a = m(id), b = m("nitrate"), c = (u, v, mu, mv) => q.reduce((s, i) => s + (B[u][i] - mu) * (B[v][i] - mv), 0); return [q.length, c(id, "nitrate", a, b) / Math.sqrt(c(id, id, a, a) * c("nitrate", "nitrate", b, b))]; };
  const go = () => { p.redraw(); const [n, r] = like(); say(out, `${count(n)} bottles. Correlation: `, [num(r, 2)], "."); }; choose(tools, [["temperature", "Temperature"], ["salinity", "Salinity"]], id, (k) => { id = k; go(); })(); choose(layer, [["all", "All depths"], ["100", "Only around 100 m"]], at, (k) => { at = k; go(); })();
}

const FIGURES = { where, profiles, curves, relation };
