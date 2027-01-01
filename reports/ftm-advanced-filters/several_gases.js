// ---- tutorial 13.7: several gases
const D = DATA, GASES = [["CH4", "CH₄", "f1", 1000], ["CO2", "CO₂", "f4", 50000], ["H2O", "H₂O", "f3", 50000], ["CO", "CO", "f2", 1000], ["N2O", "N₂O", "muted", 1000]];

// ---- the fingerprints
function prints(box, alt) {
  const T = (n, a) => D.targets[n].map((v) => 100 * (Math.exp(v * a) - 1));
  views(box, GASES.slice(1).map((v) => v[1]), 2, GASES.slice(1).map((other) => (host) => { const both = [GASES[0], other], lowest = Math.floor(Math.min(...both.flatMap(([n, , , a]) => T(n, a))) - 0.5);
    curves(host, alt, { x: D.nm, first: 57, ticks: [2050, 2150, 2250, 2350].map((v) => [v, String(v)]), xlab: "wavelength, nm", ylab: "change of the light, %", y: [lowest, 0.5], rows: range(0, -lowest, lowest < -12 ? 5 : 1).filter((v) => v <= -lowest).map((v) => [-v, num(-v, 0)]), lines: () => both.map(([n, , c, a]) => ({ y: T(n, a), colour: c })), keys: both.map(([, w, c, a]) => [c, `${count(a)} ppm m of ${w}`]), tell: (i) => [`At ${num(D.nm[i], 0)} nm, `, ...both.flatMap(([n, w, , a], k) => [k ? ` and ${w} by ` : `${w} changes the light by `, [`${num(T(n, a)[i], 1)} %`]]), "."] }); }));
}

// ---- mixing
function mixed(box, alt) {
  const tools = make("div", box, "tools"), s = ["CO2", "CO"].map((n, k) => slider(tools, `${["CO₂", "CO"][k]} in ppm m`, 0, [80000, 3000][k], [1000, 50][k], [33000, 0][k], about)), T = D.table, real = 1000; let f;
  const p = plot(box, alt, (W) => { const H = 190, [a, b] = [s[0].value, s[1].value], rows = [["methane by itself", real + a * T.taken.CO2 + b * T.taken.CO, T.alone.CH4, "f4"], ["five gases together", real, T.joint.CH4, "f1"]]; f = frame(W, H, [0, 1600], [0, 2], { yticks: [], left: 8, xticks: [0, 500, 1000, 1500].map((v) => [v, count(v)]), x: "what methane reads, ppm m", y: " " }); return [H, f.s + line(path([f.X(real), f.X(real)], [f.T, H - f.B]), "muted", 1.5, 'stroke-dasharray="5 4"') + rows.map(([w, v, n, c], k) => { const y = 55 + k * 62; return text(f.X(0) + 4, y - 20, w, "start", "ink") + `<line x1="${f.X(Math.max(v - n, 0))}" x2="${f.X(v + n)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="7" opacity="0.3" stroke-linecap="round"/>` + dot(f.X(v), y, c, 6); }).join("")]; });
  key(box, [["muted", "1,000 ppm m of methane is there"]]); const out = quiet(box), go = () => { p.redraw(); const v = real + s[0].value * T.taken.CO2 + s[1].value * T.taken.CO; say(out, "By itself, methane reads ", [`${about(v)} ppm m`], ` ± ${about(T.alone.CH4)} in one pixel. With five gases it reads 1,000 ± ${about(T.joint.CH4)}.`); }; s.forEach((v) => v.input.addEventListener("input", () => { v.put(); go(); })); go();
}

// ---- the real plumes, and made ones with methane alone
function real(box, alt) {
  const views_ = [["CO", "carbon monoxide", [-1500, 600], [-1500, -1000, -500, 0, 500]], ["CO2", "carbon dioxide", [-20000, 25000], [-20000, -10000, 0, 10000, 20000]]];
  views(box, ["CO", "CO₂"], 0, views_.map(([g, w, y, ticks]) => (host) => { const all = [...D.made.map((r) => ({ ...r, c: "muted" })), ...D.real.map((r) => ({ ...r, c: "f1" }))]; let i = all.length - 1, f; const p = plot(host, alt, (W) => { const H = 290; f = frame(W, H, [lg(500), lg(3600)], y, { yticks: [], left: 56, xticks: [500, 1000, 2000, 3000].map((v) => [lg(v), count(v)]), x: "methane in the plume, ppm m", y: `${w}, ppm m` }); return [H, f.s + rules(f, W, ticks.map((v) => [v, count(v)])) + all.map((r, k) => (k === i ? `<circle cx="${f.X(lg(r.CH4))}" cy="${f.Y(r[g])}" r="9" fill="none" stroke="var(--ink)"/>` : "") + dot(f.X(lg(r.CH4)), f.Y(r[g]), r.c, 4)).join("")]; });
    key(host, [["f1", "the 12 published plumes", "dot"], ["muted", "35 made plumes with methane alone", "dot"]]); const out = quiet(host), go = () => { p.redraw(); const r = all[i]; say(out, `${r.name ? `Plume ${r.name}` : "A made plume"}, ${count(r.pixels)} pixels: ${about(r.CH4)} ppm m of methane and `, [`${about(r[g])} ppm m`], ` of ${w}.`); };
    p.svg.style.touchAction = "pan-y"; const on = (e) => { const b = p.svg.getBoundingClientRect(), x = e.clientX - b.left, v = e.clientY - b.top; i = all.reduce((m, r, k) => { const q = Math.hypot(f.X(lg(r.CH4)) - x, f.Y(r[g]) - v); return q < m[0] ? [q, k] : m; }, [1e9, 0])[1]; go(); }; p.svg.addEventListener("pointermove", on); p.svg.addEventListener("pointerdown", on); arrows(p.svg, (d) => { i = (i + d + all.length) % all.length; go(); }); go(); }));
}

const FIGURES = { prints, mixed, real };
