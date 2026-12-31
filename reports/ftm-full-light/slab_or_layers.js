// ---- tutorial 9.3: layers against the slab
const NAMES = Object.keys(DATA.satellites), WAYS = [["slab", "f1", "a slab at the ground"], ["middle", "f2", "a slab at the middle of the air"], ["two", "f3", "the air at the middle, the plume at the ground"]];
const signed = (v, d = 1) => (Math.abs(v) < 0.5 * 10 ** (-d - 2) ? `${num(0, d)} %` : `${v > 0 ? "+" : "−"}${num(100 * Math.abs(v), d)} %`);

// ---- a piece of spectrum, three ways
function lines(box, alt) {
  const tools = make("div", box, "tools"), NU = DATA.nu, left = (t) => Math.exp(-DATA.air_mass * t); let i = DATA.layers.indexOf(Math.max(...DATA.layers)) + 12, f, way = "slab";
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [NU[0], NU.at(-1)], [0, 1.04], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, left: 40, xticks: range(Math.ceil(2 * NU[0]) / 2, NU.at(-1), 0.5).map((v) => [v, num(v, 1)]), x: "wavenumber, cm⁻¹ (the colour of the light)", y: "light that is left" }); const px = NU.map(f.X), y = (t) => t.map((v) => f.Y(left(v))); return [H, f.s + line(path(px, y(DATA.layers)), "f4", 2.6) + line(path(px, y(DATA[way])), way === "slab" ? "f1" : "f2", 1.8) + upright(f, H, px[i], "ink")]; });
  key(box, [["f4", "49 layers"], ["f1", "one slab at the ground"], ["f2", "one slab at the middle of the air"]]); const out = quiet(box);
  const go = () => { p.redraw(); say(out, `At ${num(NU[i], 2)} cm⁻¹ the layers leave `, [pc(left(DATA.layers[i]))], " of the light and the slab ", [pc(left(DATA[way][i]))], "."); };
  pick(tools, ["slab at the ground", "slab at the middle"], 0, (n) => { way = n ? "middle" : "slab"; go(); });
  hover(p.svg, (x) => { i = clamp(Math.round((f.back(x) - NU[0]) / (NU[1] - NU[0])), 0, NU.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 2 * d, 0, NU.length - 1); go(); }); go();
}

// ---- clean air, satellite by satellite
function clean(box, alt) {
  let at = 0, f; const S = NAMES.map((n) => DATA.satellites[n].gas_error), step = 38;
  const p = plot(box, alt, (W) => { const H = 8 + step * NAMES.length + 34, T = 8; const X = (v) => 104 + (v / 0.16) * (W - 116); let s = [0, 0.05, 0.1, 0.15].map((v) => `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 18, pc(v, 0))).join("") + text((104 + W) / 2, H - 2, "too much light taken by methane"); NAMES.forEach((n, i) => { const y = T + i * step; s += (i === at ? `<rect x="0" width="${W}" y="${y}" height="${step - 4}" fill="var(--f4)" opacity="0.1"/>` : "") + text(98, y + 21, n, "end", "ink") + [["slab", "f1"], ["middle", "f2"]].map(([w, c], k) => `<rect x="${X(0)}" y="${y + 4 + 13 * k}" height="11" width="${(X(S[i][w]) - X(0)).toFixed(1)}" fill="var(--${c})"/>`).join(""); }); f = { T }; return [H, s]; });
  key(box, [["f1", "a slab at the ground", "band"], ["f2", "a slab at the middle of the air", "band"]]); const out = quiet(box);
  const go = () => { p.redraw(); const s = DATA.satellites[NAMES[at]]; say(out, `${NAMES[at]}: methane takes `, [pc(s.gas.layers)], " of the light. The slab at the ground says ", [pc(s.gas.slab)], ", the one at the middle ", [pc(s.gas.middle)], "."); };
  hover(p.svg, (x, y) => { at = clamp(Math.floor((y - f.T) / step), 0, NAMES.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { at = clamp(at + d, 0, NAMES.length - 1); go(); }); go();
}

// ---- the plume that each way reads
function plume(box, alt) {
  const tools = make("div", box, "tools"), X = DATA.axis; let at = 2, i = 10, f;
  const p = plot(box, alt, (W) => { const H = 290, R = DATA.satellites[NAMES[at]].read; f = frame(W, H, [2, 5], [-0.15, 0.4], { yticks: [], left: 48, xticks: tens(2, 5).map(([v, w]) => [Math.min(v, 4.85), w]), x: "plume, ppm·m", y: "gas that is read, against the truth" }); const some = (r) => X.map((v, j) => [f.X(lg(v)), r[j]]).filter(([, v]) => v !== null); return [H, f.s + rules(f, W, [-0.1, 0, 0.1, 0.2, 0.3, 0.4].map((v) => [v, v ? signed(v, 0) : "right"])) + boxed("pl", f, W, H, WAYS.map(([w, c]) => { const q = some(R[w]); return line(path(q.map(([x]) => x), q.map(([, v]) => f.Y(v))), c, 2.4); }).join("")) + upright(f, H, f.X(lg(X[i])), "ink")]; });
  key(box, WAYS.map(([, c, w]) => [c, w])); const out = quiet(box);
  const go = () => { p.redraw(); const R = DATA.satellites[NAMES[at]].read, v = (w) => (R[w][i] === null ? "nothing" : signed(R[w][i])); say(out, `${NAMES[at]}, ${about(X[i])} ppm·m: the slab at the ground is off by `, [v("slab")], ", the slab at the middle by ", [v("middle")], ", and the two together by ", [v("two")], "."); };
  pick(tools, NAMES, at, (n) => { at = n; go(); });
  hover(p.svg, (x) => { i = clamp(nearest(X, 10 ** f.back(x)), 1, X.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 1, X.length - 1); go(); }); go();
}

// ---- how many layers
function needed(box, alt) {
  const tools = make("div", box, "tools"), e = slider(tools, "I accept an error of", -3.3, -1, 0.05, -2, (v) => pc(10 ** v, 10 ** v < 0.00995 ? 2 : 1)), step = 34, most = 10;
  const least = (rows) => { let best = most + 1; for (const [c, v] of [...rows].reverse()) { if (Math.abs(v) > 10 ** e.value) break; best = c; } return best; };
  const p = plot(box, alt, (W) => { const H = 8 + step * NAMES.length + 34, X = (v) => 104 + (v / (most + 1)) * (W - 116); let s = [0, 2, 4, 6, 8, 10].map((v) => `<line x1="${X(v)}" x2="${X(v)}" y1="8" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 18, v)).join("") + text((104 + W) / 2, H - 2, "layers of equal weight"); NAMES.forEach((n, i) => { const y = 8 + i * step, S = DATA.satellites[n]; s += text(98, y + 19, n, "end", "ink") + [["counts", "f4"], ["plume_counts", "f3"]].map(([w, c], k) => { const v = least(S[w]); return `<rect x="${X(0)}" y="${y + 3 + 13 * k}" height="11" width="${(X(Math.min(v, most + 0.6)) - X(0)).toFixed(1)}" fill="var(--${c})"/>` + (v > most ? text(X(most + 0.6) - 4, y + 13 + 13 * k, "more than 10", "end", "ink") : ""); }).join(""); }); return [H, s]; });
  key(box, [["f4", "for the light of the clean air", "band"], ["f3", "for the light that a plume takes", "band"]]); const out = quiet(box);
  e.input.oninput = () => { e.put(); p.redraw(); const all = NAMES.map((n) => Math.max(least(DATA.satellites[n].counts), least(DATA.satellites[n].plume_counts))), v = Math.max(...all); say(out, "For all six satellites, ", [v > most ? "more than 10 layers" : `${v} layer${v > 1 ? "s" : ""}`], ` ${v === 1 ? "is" : "are"} enough.`); }; e.input.oninput();
}

const FIGURES = { lines, clean, plume, needed };
