// ---- tutorial 7.5: twenty indices, the winter rain of Seville, and scores that can and can't be trusted
const NAMES = { nao: "NAO", ao: "AO", ea: "East Atlantic", wp: "West Pacific", pna: "Pacific–N. America", scand: "Scandinavia", nina1: "Niño 1+2", nina3: "Niño 3", nina34: "Niño 3.4", nina4: "Niño 4", tni: "Trans-Niño", censo: "Two-part ENSO", noi: "Northern Osc.", pdo: "Pacific Decadal", pacwarm: "Pacific warm pool", qbo: "QBO", tna: "Tropical N. Atl.", tsa: "Tropical S. Atl.", amm: "Atl. Meridional", whwp: "W. warm pool" };
const [FIRST, LAST] = DATA.years, COUNT = LAST - FIRST + 1, YEARS = range(FIRST, LAST, 1), named = (k) => NAMES[k] ?? k, mm = (v) => `${num(v, 0)} mm`, plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const curve = (f, xs, ys, c, more = "") => line(path(xs.map(f.X), ys.map(f.Y)), c, 2.2, more) + xs.map((x, i) => dot(f.X(x), f.Y(ys[i]), c, 3)).join("");

// ---- the candidates: a strip for each index over the winters, under the maxima
function candidates(box, alt) {
  const C = DATA.columns, R = 15, L = 108; let j = 0, i = YEARS.indexOf(2010), f;
  const p = plot(box, alt, (W) => {
    const top = 150, H = top + C.length * R + 24; f = frame(W, H, [FIRST - 1, LAST + 1], [0, 185], { yticks: [0, 50, 100, 150], xticks: [], x: " ", y: "wettest five days of the winter, mm", left: L, bottom: H - top + 6 }); const w = f.X(1) - f.X(0); let s = f.s;
    s += YEARS.map((y, n) => dot(f.X(y), f.Y(DATA.rain[n]), n === i ? "f1" : "ink", n === i ? 4.5 : 2.4)).join("");
    C.forEach((c, k) => { const y = top + k * R; s += `<text x="${L - 6}" y="${y + 11}" text-anchor="end" style="font-weight:${k === j ? 700 : 400}">${named(DATA.names[k])}</text>` + c.map((v, n) => `<rect x="${(f.X(FIRST + n) - w / 2).toFixed(1)}" y="${y}" width="${(w + 0.4).toFixed(1)}" height="${R - 2}" shape-rendering="crispEdges" style="fill:${twoWays(v / 2.2)}"/>`).join(""); });
    s += `<rect x="${(f.X(FIRST + i) - w / 2 - 1).toFixed(1)}" y="${top + j * R - 1}" width="${(w + 2).toFixed(1)}" height="${R}" fill="none" stroke="var(--ink)" stroke-width="1.6"/>` + decades(FIRST, LAST, W - L).map(([v, t]) => text(f.X(v), H - 8, t)).join(""); f.top = top; return [H, s];
  });
  key(box, [["f4", "low"], ["f1", "high"], ["ink", "a winter", "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); say(out, `Winter of ${YEARS[i]}: `, [mm(DATA.rain[i])], `, and ${named(DATA.names[j])} at `, [signed(C[j][i])], " spreads from its mean."); };
  hover(p.svg, (x, y) => { i = clamp(Math.round(f.back(x)) - FIRST, 0, COUNT - 1); if (y > f.top) j = clamp(Math.floor((y - f.top) / R), 0, C.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, COUNT - 1); go(); }); go();
}

// ---- more and more columns: the fit, WAIC, LOO and the winters that were really left out
function ladder(box, alt) {
  const A = DATA.ladder, xs = A.map((a) => a.many), base = A[0], KINDS = [["fitted", "f4", "on the winters it was fitted to"], ["waic", "f3", "WAIC"], ["loo", "f1", "LOO"], ["exact", "ink", "each winter really left out"]], gain = (a, k) => a[k] - base[k]; let i = 1, f;
  const p = plot(box, alt, (W) => { const H = 310; f = frame(W, H, [-0.5, 20.5], [0, 22], { yticks: [0, 5, 10, 15, 20], xticks: [0, 5, 10, 15, 20].map((v) => [v, String(v)]), x: "indices in the model, the strongest first", y: "gain over a law without a driver, nats" }); return [H, f.s + inBox("ladder", f, W, H, upright(f, H, f.X(xs[i])) + KINDS.map(([k, c]) => curve(f, xs, A.map((a) => gain(a, k)), c)).join(""))]; });
  key(box, KINDS.map(([, c, t]) => [c, t])); const out = quiet(box), move = (n) => { i = clamp(n, 0, xs.length - 1); p.redraw(); const a = A[i]; say(out, `${xs[i] === 1 ? "1 index" : `${xs[i]} indices`}: fitted `, [signed(gain(a, "fitted"))], ", WAIC ", [signed(gain(a, "waic"))], ", LOO ", [signed(gain(a, "loo"))], ", really left out ", [signed(gain(a, "exact"))], " nats."); };
  hover(p.svg, (x) => { const v = f.back(x); move(xs.reduce((b, q, n) => (Math.abs(q - v) < Math.abs(xs[b] - v) ? n : b), 0)); }, () => {}); arrows(p.svg, (d) => move(i + d)); move(1);
}

// ---- winter by winter: where the gain of an index comes from
function winters(box, alt) {
  let k = "nao", i = YEARS.indexOf(2010), f; const show = choose(box, ["nao", "ao", "scand", "qbo"].map((n) => [n, named(n)]), k, (n) => { k = n; go(); }), of = () => DATA.single.find((s) => s.name === k), gains = () => of().each;
  const p = plot(box, alt, (W) => { const H = 260; f = frame(W, H, [FIRST - 1, LAST + 1], [-2, 2.2], { yticks: [-2, -1, 0, 1, 2], xticks: decades(FIRST, LAST, W), x: "winter", y: "gain on this winter when it is left out, nats" }); const w = 0.72 * (f.X(1) - f.X(0)); return [H, f.s + gains().map((v, n) => `<rect x="${(f.X(FIRST + n) - w / 2).toFixed(1)}" y="${f.Y(Math.max(v, 0)).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.abs(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${v < 0 ? "f4" : "f1"})" opacity="${n === i ? 1 : 0.6}"/>`).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const s = of(); say(out, `${named(k)}: `, [`${signed(s.gain)} nats`], ` in all, give or take ${num(s.error, 1)}. The winter of ${YEARS[i]} gives `, [signed(gains()[i], 2)], "."); }; key(box, [["f1", "the index helps", "band"], ["f4", "it hurts", "band"]]);
  const move = (n) => { i = clamp(n, 0, COUNT - 1); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x)) - FIRST), () => {}); arrows(p.svg, (d) => move(i + d)); show();
}

// ---- one index at a time, alone and next to the NAO
function each_one(box, alt) {
  let how = "single", i = 0, f; const R = 19, L = 118, show = choose(box, [["single", "Alone"], ["next_to", "Next to the NAO"]], how, (k) => { how = k; i = 0; go(); }), rows = () => DATA[how].slice().sort((a, b) => b.gain - a.gain);
  const p = plot(box, alt, (W) => { const a = rows(), H = 34 + DATA.single.length * R + 34; f = frame(W, H, [-6, 22], [0, 1], { yticks: [], xticks: [-5, 0, 5, 10, 15, 20].map((v) => [v, signed(v, 0)]), x: "gain by LOO, nats, with one standard error", y: " ", left: L }); return [H, f.s + line(`M${f.X(0)} ${f.T}V${H - f.B}`, "muted", 1.4) + a.map((s, n) => { const y = f.T + (n + 0.5) * R, c = s.gain > 4 ? "f1" : "ink"; return `<text x="${L - 6}" y="${y + 4}" text-anchor="end" style="font-weight:${n === i ? 700 : 400}">${named(s.name)}</text><line x1="${f.X(s.gain - s.error).toFixed(1)}" x2="${f.X(s.gain + s.error).toFixed(1)}" y1="${y}" y2="${y}" stroke="var(--${c})" stroke-width="${n === i ? 4 : 2.4}" opacity="0.6"/>` + dot(f.X(s.gain), y, c, n === i ? 5 : 3.6); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const s = rows()[i]; say(out, `${named(s.name)}${how === "single" ? "" : ", next to the NAO"}: `, [`${signed(s.gain)} nats`], `, give or take ${num(s.error, 1)}.`); }; const move = (n) => { i = clamp(n, 0, rows().length - 1); go(); };
  hover(p.svg, (_, y) => move(Math.floor((y - f.T) / R)), () => {}); arrows(p.svg, (d) => move(i + d)); show();
}

// ---- fishing: pick the strongest of many columns, then score them
function fishing(box, alt) {
  const F = DATA.fishing, ks = DATA.picks, W3 = [["f4", "on the winters it was fitted to"], ["f1", "hidden winters, columns picked with all winters"], ["ink", "hidden winters, columns picked without them"]]; let how = "made", i = ks.length - 1, f;
  const show = choose(box, [["made", "Winters in random order"], ["real", "The real winters"]], how, (k) => { how = k; go(); }), at3 = (q, n) => (how === "made" ? F.made[n].ranges[q] : [F.real[n][q]]);
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [0.5, ks.length + 0.5], [-20, 22], { yticks: [-20, -10, 0, 10, 20], xticks: ks.map((k) => [k, String(k)]), x: `columns picked, out of ${F.columns}`, y: "gain over a law without a driver, nats" }); const px = ks.map(f.X); return [H, f.s + line(`M${f.L} ${f.Y(0)}H${W - f.R}`, "muted", 1.4) + upright(f, H, f.X(ks[i])) + (how === "made" ? W3.map(([c], q) => fill(area(px, ks.map((_, n) => f.Y(at3(q, n)[1])), ks.map((_, n) => f.Y(at3(q, n)[2]))), c, 0.13)).join("") : "") + W3.map(([c], q) => curve(f, ks, ks.map((_, n) => at3(q, n)[0]), c)).join("")]; });
  const out = quiet(box); key(box, W3);
  const go = () => { p.redraw(); const t = [0, 1, 2].map((q) => signed(at3(q, i)[0])); say(out, `${plural(ks[i], "column")} picked: fitted `, [t[0]], ", hidden after picking ", [t[1]], ", hidden before picking ", [t[2]], how === "made" ? " nats, in the middle of the made-up records." : " nats."); };
  const move = (n) => { i = clamp(n, 0, ks.length - 1); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x)) - 1), () => {}); arrows(p.svg, (d) => move(i + d)); show();
}

// ---- neighbours: hide single values, or whole winters
function neighbours(box, alt) {
  const S = DATA.space, ROWS = 12, COLS = 24; let way = 0, q = S.columns.length - 1, f; const rnd = (r, c) => { const v = Math.sin(12.9898 * (r + 1) + 78.233 * (c + 1)) * 43758.5453; return v - Math.floor(v); };
  const show = choose(box, [["0", "Hide single values"], ["1", "Hide whole winters"]], "0", (k) => { way = +k; go(); });
  const p = plot(box, alt, (W) => {
    const g = 118, H = g + 210, w = (W - 60) / COLS, h = 84 / ROWS; let s = text(0, 11, "a table of rain: a row for each cell, a column for each winter", "start"); for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) { const hid = way ? c % 8 === 3 : rnd(r, c) < 1 / 8; s += `<rect x="${(30 + c * w).toFixed(1)}" y="${(20 + r * h).toFixed(1)}" width="${(w - 1.2).toFixed(1)}" height="${(h - 1.2).toFixed(1)}" style="fill:${hid ? "var(--ink)" : mix("f4", 0.25 + 0.35 * rnd(99, c))}"/>`; }
    f = frame(W, H, [-420, 420], [0, 1], { yticks: [], xticks: [-400, -200, 0, 200, 400].map((v) => [v, signed(v, 0)]), x: "gain of made-up columns on the hidden part, nats", y: " ", top: g, left: 84 }); const band = (H - f.B - g) / S.columns.length;
    s += f.s + line(`M${f.X(0)} ${g}V${H - f.B}`, "muted", 1.4) + S.columns.map((k, n) => { const y = g + (n + 0.5) * band; return text(76, y + 4, plural(k, "column"), "end") + S.gains[n].map((v, m) => { const x = v[way]; return `<circle cx="${f.X(clamp(x, -418, 418)).toFixed(1)}" cy="${(y + (rnd(m, n) - 0.5) * band * 0.6).toFixed(1)}" r="4" fill="var(--${x > 0 ? "f1" : "f4"})" opacity="0.7"/>`; }).join(""); }).join(""); return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "hidden", "band"], ["f1", "a made-up set that looks good", "dot"], ["f4", "one that doesn't", "dot"]]);
  const go = () => { p.redraw(); const r = S.ranges[q][way]; say(out, `${way ? "Whole winters" : "Single values"} hidden, ${S.columns[q]} columns that mean nothing: `, [`${signed(r[0], 0)} nats`], ` (${both(r, 0)}). ${num(100 * S.fooled[q][way], 0)} % of the sets look good.`); };
  hover(p.svg, (_, y) => { const n = Math.floor((y - 118) / ((210 - f.B) / S.columns.length)); if (n >= 0) { q = clamp(n, 0, S.columns.length - 1); go(); } }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 0, S.columns.length - 1); go(); }); show();
}

const FIGURES = { candidates, ladder, winters, each_one, fishing, neighbours };
