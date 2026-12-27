// ---- sea level maps of the western Gulf of Mexico: 44 x 30 cells of a quarter degree, from 98° W and 21° N
const COLS = 44, ROWS = 30, CELLS = Array.from(unpack(DATA.cells, Int16Array)), MAPS = DATA.maps.map((m) => Array.from(unpack(m, Int8Array))), DAYS = DATA.day, N = DAYS.length, dated = (d) => new Date(d * 864e5).toISOString().slice(0, 10), FROM = DAYS[0], SPAN = DAYS[N - 1] - FROM;
const byDate = (d) => mix(rgb("f4"), rgb("f1"), (d - FROM) / SPAN), WAYS = { shuffled: DATA.shuffled, PCA: DATA.PCA.map((z) => z[0]), RBF: DATA.RBF.map((z) => z[0]), graph: DATA.graph.map((z) => z[0]) };
const rankOf = (v) => { const o = v.map((_, i) => i).sort((a, b) => v[a] - v[b]), r = []; o.forEach((i, k) => (r[i] = k)); return r; }, likeness = (v) => { const r = rankOf(v), m = (r.length - 1) / 2; let t = 0, s = 0; r.forEach((x, i) => { t += (x - m) * (i - m); s += (i - m) ** 2; }); return Math.abs(t / s); };
const months = [["Apr", "2020-04-01"], ["Jun", "2020-06-01"], ["Aug", "2020-08-01"], ["Oct", "2020-10-01"]].map(([w, d]) => [Date.parse(d) / 864e5, w]);
function gulf(parent, alt, value) {
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "display:block;width:100%;max-width:460px"; const small = document.createElement("canvas"); small.width = COLS; small.height = ROWS;
  const redraw = () => { const W = c.clientWidth; if (!W) return; const H = (W * ROWS) / COLS / 0.91, d = Math.min(2, devicePixelRatio || 1), g = c.getContext("2d"), s = small.getContext("2d"), im = s.createImageData(COLS, ROWS), land = mix(rgb("paper"), rgb("muted"), 0.35); c.width = W * d; c.height = H * d; c.style.height = `${H}px`; g.scale(d, d);
    for (let i = 0; i < COLS * ROWS; i++) im.data.set([...land, 255], 4 * i);
    CELLS.forEach((cell, i) => { const v = clamp(value(i) / 60, -1, 1), y = Math.floor(cell / COLS); im.data.set([...mix(rgb("panel"), rgb(v < 0 ? "f4" : "f1"), Math.abs(v)), 255], 4 * ((ROWS - 1 - y) * COLS + (cell % COLS))); });
    s.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, W, H); g.fillStyle = `rgb(${rgb("ink")})`; g.font = "11px sans-serif"; g.textAlign = "center"; for (const lon of [96, 94, 92, 90, 88]) g.fillText(`${lon}° W`, ((98 - lon) / 11) * W, H - 4); };
  new ResizeObserver(redraw).observe(c); onTheme(redraw); return { redraw };
}

// ---- the maps as a film, in the order that a method gives
function film(box, alt) {
  const tools = make("div", box, "tools"); let way = "shuffled", order = []; const t = slider(tools, "Map", 1, N, 1, 1, (i) => `${i} of ${N}`), more = make("div", box, "tools"), now = () => order[t.value - 1];
  const m = gulf(box, alt, (i) => MAPS[now() ?? 0][i]); scale(box, "sea level −60 cm", "+60 cm", (u) => mix(rgb("panel"), rgb(u < 0.5 ? "f4" : "f1"), Math.abs(2 * u - 1)));
  const p = plot(box, "The true date of each map against its position", (W) => { const f = frame(W, 210, [0, N + 1], [FROM - 8, FROM + SPAN + 8], { left: 40, yticks: [], xticks: [1, 10, 20, 30, 40, 50].map((v) => [v, `${v}`]), x: "position in the film", y: "true date" }); return [210, f.s + months.map(([d, w]) => `<line x1="${f.X(0)}" x2="${W - 6}" y1="${f.Y(d)}" y2="${f.Y(d)}" stroke="var(--rule)"/>` + text(f.X(0) - 6, f.Y(d) + 4, w, "end")).join("") + order.map((i, k) => dot(f.X(k + 1), f.Y(DAYS[i]), k === t.value - 1 ? "f1" : "f4", k === t.value - 1 ? 6 : 3)).join("")]; });
  const out = quiet(box), go = () => { m.redraw(); p.redraw(); say(out, "This map is from ", [dated(DAYS[now()])], ". Rank correlation of the order with the dates: ", [num(likeness(WAYS[way]), 3)], "."); };
  t.input.oninput = () => { t.put(); go(); }; choose(more, [["shuffled", "Shuffled"], ["PCA", "PCA"], ["RBF", "RBF kernel PCA"], ["graph", "Neighbours"]], way, (k) => { way = k; order = WAYS[k].map((_, i) => i).sort((a, b) => WAYS[k][a] - WAYS[k][b]); go(); })();
}

// ---- the first two coordinates
function plane(box, alt) {
  const tools = make("div", box, "tools"); let way = "PCA"; const D = DATA.distances, K = DATA.k, edges = []; D.forEach((r, i) => r.map((d, j) => [d, j]).filter(([, j]) => j !== i).sort((a, b) => a[0] - b[0]).slice(0, K).forEach(([, j]) => edges.push([i, j])));
  const p = plot(box, alt, (W) => { const Z = DATA[way], fit = (v) => { const a = Math.min(...v), b = Math.max(...v), e = 0.06 * (b - a); return [a - e, b + e]; }, f = frame(W, 320, fit(Z.map((z) => z[0])), fit(Z.map((z) => z[1])), { left: 14, yticks: [], xticks: [], x: "first coordinate", y: "second coordinate" }); return [320, f.s + edges.map(([i, j]) => `<line x1="${f.X(Z[i][0]).toFixed(1)}" y1="${f.Y(Z[i][1]).toFixed(1)}" x2="${f.X(Z[j][0]).toFixed(1)}" y2="${f.Y(Z[j][1]).toFixed(1)}" stroke="var(--muted)" stroke-opacity="0.45"/>`).join("") + Z.map((z, i) => `<circle cx="${f.X(z[0]).toFixed(1)}" cy="${f.Y(z[1]).toFixed(1)}" r="4.5" fill="rgb(${byDate(DAYS[i])})"/>`).join("")]; });
  onTheme(() => p.redraw()); scale(box, "March 2020", "November", (t) => byDate(FROM + t * SPAN)); const out = quiet(box), TELL = { PCA: "The band turns back: on the first coordinate, maps of different months lie on top of each other.", RBF: "The same shape, only bent in another way.", graph: "The first coordinate follows the chain from one end to the other." };
  choose(tools, [["PCA", "PCA"], ["RBF", "RBF kernel PCA"], ["graph", "Neighbours"]], way, (k) => { way = k; p.redraw(); say(out, TELL[k]); })();
}

// ---- how many neighbours?
function neighbours(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "Neighbours", 1, DATA.by_k.length, 1, DATA.k, (k) => `${k}`), D = DATA.distances, near = D.map((r, i) => { const o = r.map((d, j) => [d, j]).filter(([, j]) => j !== i).sort((a, b) => a[0] - b[0]), at = Array(N).fill(99); o.forEach(([, j], k) => (at[j] = k)); return at; });
  make("div", box, "", "Which maps are joined? Both axes: the true order"); const p = plot(box, alt, (W) => { const S = Math.min(W, 300), c = S / N; let s = `<rect width="${S}" height="${S}" fill="var(--panel)"/>`; for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) if (i !== j && (near[i][j] < t.value || near[j][i] < t.value)) s += `<rect x="${(i * c).toFixed(1)}" y="${(S - (j + 1) * c).toFixed(1)}" width="${c.toFixed(1)}" height="${c.toFixed(1)}" fill="var(--f4)"/>`; return [S, s]; });
  const q = plot(box, "The coordinate against the true date", (W) => { const Y = DATA.by_k[t.value - 1], a = Math.min(...Y), b = Math.max(...Y), e = 0.05 * (b - a), f = frame(W, 220, [FROM - 5, FROM + SPAN + 5], [a - e, b + e], { left: 14, yticks: [], xticks: months, x: "true date", y: "coordinate" }); return [220, f.s + Y.map((v, i) => dot(f.X(DAYS[i]), f.Y(v), "f4", 3.4)).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); q.redraw(); const e = DATA.said_k[t.value - 1]; e.pieces > 1 ? say(out, "The graph falls into ", [`${e.pieces} pieces`], ", and there is no order between them.") : say(out, "One piece. Rank correlation with the dates: ", [num(e.order, 3)], "."); };
  t.input.oninput = () => { t.put(); go(); }; go();
}

// ---- new maps
function placed(box, alt) {
  const E = DATA.new, tools = make("div", box, "tools"), SETS = { mean: [E.coordinate, E.neighbours], l30: [...E.linear[30]], l10: [...E.linear[10]] }; let id = "mean";
  const p = plot(box, alt, (W) => { let [o, n] = SETS[id]; const s = o[N - 1] < o[0] ? -1 : 1, all = [...o, ...n].map((v) => s * v), a = Math.min(...all), b = Math.max(...all), e = 0.05 * (b - a), f = frame(W, 300, [FROM - 5, FROM + SPAN + 5], [a - e, b + e], { left: 14, yticks: [], xticks: months, x: "true date", y: "coordinate" }); return [300, f.s + E.day.map((d, i) => dot(f.X(d), f.Y(s * n[i]), "f1", 2.8)).join("") + o.map((v, i) => dot(f.X(DAYS[i]), f.Y(s * v), "f4", 3.8)).join("")]; });
  key(box, [["f4", "old maps, one every 5 days", "dot"], ["f1", "new maps, the days between", "dot"]]); const out = quiet(box);
  choose(tools, Object.entries({ mean: "Mean of neighbours", l30: "Linear, 30 components", l10: "Linear, 10" }), id, (k) => { id = k; p.redraw(); const e = DATA.placed[k]; say(out, "The date of a new map is off by ", [`${num(e.days, 1)} days`], " (median), and in the worst tenth by more than ", [`${num(e.worst, 0)} days`], "."); })();
}

const FIGURES = { film, plane, neighbours, placed };
