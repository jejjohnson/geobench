// ---- came minus expected, in cells
const NAMES = { etas: ["round clouds", "f4"], stretched: ["long clouds", "f1"] }, KIND = { residual: "Residual", came: "Came", expected: "Expected" };
function cells(box, alt) {
  let kind = "residual", which = "etas", size = "coarse", spot = null, map, show = false; const a = choose(box, Object.entries(KIND), kind, (k) => { kind = k; if (show) go(); }), b = choose(box, [["etas", "Round clouds"], ["stretched", "Long clouds"], ["made", "A made year"]], which, (k) => { which = k; if (show) go(); }), c = choose(box, [["coarse", "15 × 10 km"], ["fine", "5 × 5 km"]], size, (k) => { size = k; spot = null; if (show) go(); });
  const V = () => (which === "made" ? DATA.made : DATA.models[which].views)[size];
  const p = country(box, alt, (m) => { map = m; const v = V(), r = kind === "residual"; let s = tiles(m, v[kind], (q) => (r ? [q > 0 ? "f1" : "f4", Math.abs(q) / 5] : ["f2", q < 0.3 ? 0 : (Math.log10(q) + 0.6) / 3])); if (spot) { const w = (WX[1] - WX[0]) / v.came.length, h = (WY[1] - WY[0]) / v.came[0].length; s += `<rect x="${m.X(WX[0] + spot[0] * w)}" y="${m.Y(WY[0] + (spot[1] + 1) * h)}" width="${w * m.k}" height="${h * m.k}" fill="none" stroke="var(--ink)" stroke-width="2"/>`; } return s; });
  const legend = make("div", box), out = quiet(box), go = () => { legend.replaceChildren(); kind === "residual" ? key(legend, [["f1", "more came than expected", "band"], ["f4", "fewer came", "band"]]).querySelectorAll("span").forEach((e) => e.style.setProperty("--o", "0.8")) : key(legend, [["f2", "darker is more, on a log scale", "band"]]); p.redraw(); const v = V(); if (!spot) return say(out, "Touch a cell."); const [i, j] = spot; say(out, [count(v.came[i][j])], " came, ", [num(v.expected[i][j], 1)], " were expected, residual ", [num(v.residual[i][j], 1)], "."); };
  hover(p.svg, (x, y) => { const q = cellAt(map, V().came, x, y); if (q) { spot = q; go(); } }, () => {}); show = true; a(); b(); c();
}

// ---- how large χ² is, and how large it usually is
const VIEWS = [["fine", "map, 330 cells of 5 × 5 km"], ["coarse", "map, 55 cells of 15 × 10 km"], ["spans", "year, 12 spans"], ["sectors", "direction, 12 sectors"], ["rings", "distance, 7 rings"]];
function usual(box, alt) {
  let which = "etas", show = false; const pick = choose(box, [["etas", "Round clouds"], ["stretched", "Long clouds"]], which, (k) => { which = k; if (show) p.redraw(); });
  const p = plot(box, alt, (W) => { const H = 52 * VIEWS.length + 42, L = Math.log2, ts = [0.5, 1, 2, 4, 8], f = frame(W, H, [L(0.28), L(9)], [0, 1], { yticks: [], left: 8, top: 6, xticks: ts.map((v) => [L(v), v]), x: "χ², as a multiple of what is usual", y: " " }); let s = f.s + ts.map((v) => `<line x1="${f.X(L(v))}" x2="${f.X(L(v))}" y1="6" y2="${H - f.B}" stroke="var(--rule)"/>`).join(""); VIEWS.forEach(([k, w], i) => { const q = DATA.models[which].usual[k], y = 38 + 52 * i, z = (v) => f.X(L(v / q.range[1])); s += label(f.L, y - 16, w) + `<line x1="${z(q.range[0])}" x2="${z(q.range[2])}" y1="${y}" y2="${y}" stroke="var(--f3)" stroke-width="9" opacity="0.4"/>` + (q.textbook ? `<path d="M${z(q.textbook)} ${y - 9}V${y + 9}" stroke="var(--ink)" stroke-width="2"/>` : "") + dot(z(q.found), y, "f1", 5.5); }); return [H, s]; });
  key(box, [["f1", "the quakes", "dot"], ["f3", "90 % of made years", "band"], ["ink", "limit of the textbook"]]); show = true; pick();
}

// ---- the directions of the children of the strong quakes
function directions(box, alt) {
  let which = "etas", show = false; const pick = choose(box, [["etas", "Round clouds"], ["stretched", "Long clouds"]], which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const S = Math.min(W, 340), cx = W / 2, cy = S / 2 + 8, v = DATA.models[which].views.sectors, n = v.came.length, top = Math.max(...v.came, ...v.expected), R = S / 2 - 26; let s = [0.5, 1].map((q) => `<circle cx="${cx}" cy="${cy}" r="${R * q}" fill="none" stroke="var(--rule)"/>`).join("");
    const wedge = (i, r) => { const a = ((i - 0.5) / n) * Math.PI, b = ((i + 0.5) / n) * Math.PI, P = (t, q) => `${(cx + q * r * Math.sin(t)).toFixed(1)} ${(cy - q * r * Math.cos(t)).toFixed(1)}`; return [1, -1].map((q) => `M${cx} ${cy}L${P(a, q)}A${r} ${r} 0 0 1 ${P(b, q)}Z`).join(""); };
    v.came.forEach((c, i) => (s += `<path d="${wedge(i, R * Math.sqrt(c / top))}" fill="var(--f1)" opacity="0.45"/>`)); v.expected.forEach((c, i) => (s += `<path d="${wedge(i, R * Math.sqrt(c / top))}" fill="none" stroke="var(--ink)" stroke-width="1.6"/>`));
    s += [["N", 0, -1], ["E", 1, 0], ["S", 0, 1], ["W", -1, 0]].map(([w, x, y]) => label(cx + x * (R + 14), cy + y * (R + 14) + 4, w, "middle")).join(""); return [S + 16, s]; });
  key(box, [["f1", "came", "band"], ["ink", "expected"]]); const out = quiet(box), go = () => { p.redraw(); const m = DATA.models[which], u = m.usual.sectors; say(out, "χ² is ", [num(u.found, 0)], `, and in made years it's ${num(u.range[0], 0)} to ${num(u.range[2], 0)}.`); }; show = true; pick();
}

// ---- where the long clouds are better
function better(box, alt) {
  let spot = null, map; const V = DATA.better, p = country(box, alt, (m) => { map = m; return tiles(m, V, (q) => [q > 0 ? "f1" : "f4", Math.sqrt(Math.abs(q) / 14)]) + Q.m.map((v, i) => (v >= 5 ? circle(m.X(Q.x[i]), m.Y(Q.y[i]), radius(v), "ink", 0.55, "var(--ink)") : "")).join(""); });
  key(box, [["f1", "long clouds say it better", "band"], ["f4", "round clouds do", "band"], ["ink", "magnitude 5 or more", "dot"]]); const out = quiet(box), all = V.flat().reduce((a, b) => a + b, 0), go = () => { p.redraw(); spot ? say(out, "In this cell: ", [`${num(V[spot[0]][spot[1]], 1)} nats`], ".") : say(out, "The cells add up to ", [`${num(all, 0)} nats`], "."); }; hover(p.svg, (x, y) => { const q = cellAt(map, V, x, y); if (q) { spot = q; go(); } }, () => { spot = null; go(); }); go();
}

// ---- which view finds which mistake
const CASES = [["nothing", "nothing"], ["direction", "long clouds"], ["far", "a long tail"], ["sizes", "magnitudes"], ["blind", "lost quakes"]], LOOKS = [["fine", "fine"], ["coarse", "coarse"], ["spans", "year"], ["sectors", "direct."], ["rings", "dist."]];
function study(box, alt) {
  const p = plot(box, alt, (W) => { const L = 92, w = (W - L - 4) / LOOKS.length, h = 40, H = 30 + h * CASES.length; let s = LOOKS.map(([, n], j) => text(L + (j + 0.5) * w, 18, n)).join(""); CASES.forEach(([k, n], i) => { s += text(0, 30 + (i + 0.5) * h + 4, n, "start", "ink"); LOOKS.forEach(([v], j) => { const q = DATA.study[k][v]; s += `<rect x="${L + j * w + 1.5}" y="${30 + i * h + 1.5}" width="${w - 3}" height="${h - 3}" rx="3" fill="var(--f1)" fill-opacity="${(0.06 + 0.8 * q).toFixed(2)}"/>` + text(L + (j + 0.5) * w, 30 + (i + 0.5) * h + 4, pct(q), "middle", "ink"); }); }); return [H, s]; });
}

// ---- through the year
function year(box, alt) {
  let which = "etas", show = false; const pick = choose(box, [["etas", "Round clouds"], ["stretched", "Long clouds"]], which, (k) => { which = k; if (show) p.redraw(); });
  const p = plot(box, alt, (W) => { const m = DATA.models[which], r = m.views.spans.residual, n = r.length, H = 230, f = frame(W, H, [0, DATA.days], [-3.6, 3.6], { yticks: [], left: 28, xticks: everyMonths(2), x: "2016 to 2017", y: "residual" }), w = f.X(DATA.days / n) - f.X(0); return [H, f.s + rows(f, W, [[-2, "−2"], [0, "0"], [2, "2"]]) + r.map((v, i) => { const x = f.X((i * DATA.days) / n), [a, , b] = m.lines.spans.map((q) => q[i]); return `<rect x="${x + 2}" width="${w - 4}" y="${f.Y(b)}" height="${f.Y(a) - f.Y(b)}" fill="var(--f3)" opacity="0.3"/>` + dot(x + w / 2, f.Y(v), "f1", 4.5); }).join("")]; });
  key(box, [["f1", "the quakes", "dot"], ["f3", "90 % of made years", "band"]]); show = true; pick();
}

const FIGURES = { cells, usual, directions, year, better, study };
