// ---- the data: 3,990 readings of seven satellites in a box of ocean, and the saved maps
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const X = unpack(DATA.x, Int16Array), Y = unpack(DATA.y, Int16Array), T = unpack(DATA.day, Int16Array), Z = unpack(DATA.height, Int16Array), SAT = unpack(DATA.sat, Uint8Array);
const N = X.length, WIDE = 500, HIGH = 400, NX = 81, NY = 65, P = { sd: 8.9, ell: 61, memory: 17, noise: 2.23 }, S2 = P.noise ** 2;
const km = (i) => [X[i] / 10, Y[i] / 10], day = (i) => T[i] / 1000, cm = (i) => Z[i] / 100;   // cm from the mean of the readings
const EXACT = Float32Array.from(unpack(DATA.exact, Int16Array), (v) => v / 100), SPREAD = Float32Array.from(unpack(DATA.spread, Int16Array), (v) => v / 100);
const wrong = (m) => (m.w ??= Float32Array.from(unpack(m.e, Int8Array), (v) => v * m.s));   // a map minus the exact one, cm
const SATELLITES = ["CryoSat-2", "Haiyang-2B", "Jason-3", "Sentinel-3A", "Sentinel-3B", "Sentinel-6", "SWOT"];
const matern = (d, ell) => { const a = (Math.sqrt(3) * Math.abs(d)) / ell; return (1 + a) * Math.exp(-a); };
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const backward = (L, b) => { const n = b.length, x = new Array(n); for (let i = n - 1; i >= 0; i--) { let v = b[i]; for (let k = i + 1; k < n; k++) v -= L[k][i] * x[k]; x[i] = v / L[i][i]; } return x; };
const dotted = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const compass = (e, n) => `${Math.abs(Math.round(e))} km ${e < 0 ? "west" : "east"} and ${Math.abs(Math.round(n))} km ${n < 0 ? "south" : "north"} of the centre`;

// ---- colours for a height: orange above the mean, blue below it
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
function palette() { const low = rgb("f4"), mid = rgb("paper"), high = rgb("f1"), deep = rgb("ink"); return (v) => { const t = clamp(v, -1, 1), a = Math.abs(t), end = t < 0 ? low : high; return mid.map((m, i) => { const c = m + (end[i] - m) * Math.min(1, a * 1.25); return a > 0.8 ? c + (deep[i] - c) * (a - 0.8) * 1.6 : c; }); }; }
const css = (c) => `rgb(${c.map(Math.round).join(",")})`;
function bar(parent, top, words) {
  const row = make("div", parent, "say"), c = make("canvas", row); c.width = 120; c.height = 8; c.style.cssText = "display:inline-block;width:120px;height:10px;vertical-align:-1px;margin:0 6px;border:1px solid var(--rule)";
  const draw = () => { const g = c.getContext("2d"), p = palette(); for (let i = 0; i < 120; i++) { g.fillStyle = css(p(i / 60 - 1)); g.fillRect(i, 0, 1, 8); } };
  row.prepend(`−${top}`); row.append(`+${top} cm, ${words}`); draw(); new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
}

// ---- a map of the box; `paint(g, m)` draws over it, `m.at(east, north)` gives the place on the canvas
function chart(parent, alt, paint, tap, view) {   // `view` zooms in: { e, n, wide } in km
  const c = make("canvas", parent); c.setAttribute("role", "img"); c.setAttribute("aria-label", alt);
  const wide = view ? view.wide : WIDE, high = 0.8 * wide, e0 = () => (view ? view.e : 0), n0 = () => (view ? view.n : 0), marks = view ? 100 : 400;
  const sizes = () => { const W = c.clientWidth, L = 34, k = (W - L - 4) / (2 * wide), H = 2 * high * k + 24; return { W, H, L, k, at: (e, n) => [L + (e - e0() + wide) * k, 3 + (high + n0() - n) * k], back: (px, py) => [(px - L) / k - wide + e0(), high + n0() - (py - 3) / k] }; };
  function draw() {
    const m = sizes(), q = window.devicePixelRatio || 1; if (!m.W) return;
    c.style.height = m.H + "px"; c.width = m.W * q; c.height = m.H * q;
    const g = c.getContext("2d"); g.setTransform(q, 0, 0, q, 0, 0); g.save(); g.beginPath(); g.rect(m.L, 3, 2 * wide * m.k, 2 * high * m.k); g.clip(); paint(g, m); g.restore();
    g.strokeStyle = ink("rule"); g.strokeRect(m.L, 3, 2 * wide * m.k, 2 * high * m.k); g.fillStyle = ink("muted"); g.font = "11px ui-sans-serif, system-ui, sans-serif";
    g.textAlign = "center"; const es = range(-5, 5, 1).map((i) => i * marks).filter((e) => Math.abs(e - e0()) <= wide * 0.9); for (const e of es) g.fillText(num(e, 0) + (e === es.at(-1) ? " km" : ""), m.at(e, 0)[0], m.H - 6);
    g.textAlign = "right"; for (const n of range(-5, 5, 1).map((i) => (i * marks * 3) / 4).filter((n) => Math.abs(n - n0()) <= high * 0.95)) g.fillText(num(n, 0), m.L - 4, m.at(0, n)[1] + 4);
  }
  new ResizeObserver(draw).observe(c); new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  if (tap) { c.style.touchAction = "pan-y"; const go = (e) => { const [px, py] = at(c, e), [a, b] = sizes().back(px, py); if (Math.abs(a) <= WIDE && Math.abs(b) <= HIGH && Math.abs(a - e0()) <= wide && Math.abs(b - n0()) <= high) tap(a, b, e.type); }; c.addEventListener("pointermove", go); c.addEventListener("pointerdown", go); }
  return { draw, canvas: c };
}
function field(g, m, value, top) {   // a grid of numbers, one pixel each, stretched over the box
  const small = document.createElement("canvas"); small.width = NX; small.height = NY;
  const s = small.getContext("2d"), image = s.createImageData(NX, NY), p = palette();
  for (let i = 0; i < NX * NY; i++) { const c = p(value(i) / top), o = 4 * ((NY - 1 - Math.floor(i / NX)) * NX + (i % NX)); image.data[o] = c[0]; image.data[o + 1] = c[1]; image.data[o + 2] = c[2]; image.data[o + 3] = 255; }
  s.putImageData(image, 0, 0); const step = (2 * WIDE * m.k) / (NX - 1), [a, b] = m.at(-WIDE, HIGH); g.imageSmoothingEnabled = true; g.drawImage(small, a - step / 2, b - step / 2, step * NX, step * NY);
}
const cell = (e, n) => Math.round((n + HIGH) / 12.5) * NX + Math.round((e + WIDE) / 12.5);
const spot = (g, x, y, r, colour, edge) => { g.beginPath(); g.arc(x, y, r, 0, 7); if (colour) { g.fillStyle = colour; g.fill(); } if (edge) { g.strokeStyle = edge; g.lineWidth = 1.5; g.stroke(); } };

// ---- the calculation, and the three places to cut it; the pictures are every third reading of one pass
const CUTS = `.cuts { display: grid; grid-template-columns: minmax(0, 1fr) 2.6rem minmax(0, 1fr) 2.6rem minmax(0, 1fr); }
.cuts > div { display: grid; grid-template-rows: subgrid; grid-row: 1 / span 5; justify-items: center; text-align: center; }
.cuts b { font-size: 0.9rem; } .cuts p { margin: 0; color: var(--muted); line-height: 1.4; } .cuts p b { color: var(--ink); font-size: inherit; }
.cuts > div > svg { max-width: 15rem; margin: 0.3rem 0; border: 1px solid var(--rule); border-radius: 6px; }
.cuts .sum { font: 1.05rem Georgia, "Times New Roman", serif; color: var(--ink); white-space: nowrap; } .cuts .sum sub { font-size: 0.65em; }
.cuts .drop { width: 2px; height: 2.4rem; margin: 0.5rem 0; background: var(--k); position: relative; }
.cuts .drop::after { content: ""; position: absolute; left: -5px; bottom: -2px; border: 6px solid transparent; border-top: 9px solid var(--k); border-bottom: 0; }
.cuts .then { grid-row: 2; align-self: center; justify-self: center; width: 1.8rem; height: 2px; background: var(--muted); position: relative; }
.cuts .then::after { content: ""; position: absolute; right: -2px; top: -5px; border: 6px solid transparent; border-left: 9px solid var(--muted); border-right: 0; }
@media (max-width: 640px) {
  .cuts { grid-template-columns: minmax(0, 1fr); }
  .cuts > div { grid-row: auto; grid-template: "name name" auto "picture words" 1fr "sum words" auto / 8.5rem minmax(0, 1fr); column-gap: 2.6rem; text-align: left; justify-items: start; align-items: center; }
  .cuts > div > b { grid-area: name; } .cuts > div > svg { grid-area: picture; } .cuts .sum { grid-area: sum; justify-self: center; } .cuts .words { grid-area: words; }
  .cuts .drop { grid-area: picture; justify-self: end; width: 1.7rem; height: 2px; margin: 0 -2.2rem 0 0; }
  .cuts .drop::after { left: auto; right: -2px; bottom: -5px; border: 6px solid transparent; border-left: 9px solid var(--k); border-right: 0; }
  .cuts .then { grid-row: auto; justify-self: start; width: 2px; height: 1.5rem; margin: 0.6rem 0 0.8rem 4.2rem; }
  .cuts .then::after { right: -5px; top: auto; bottom: -2px; border: 6px solid transparent; border-top: 9px solid var(--muted); border-bottom: 0; }
}`;
function cuts(box, alt) {
  const third = (_, i) => i % 3 === 0, at0 = DATA.pass.x.filter(third), y = DATA.pass.y.filter(third), end = at0.at(-1), k = (d) => P.sd ** 2 * matern(d, P.ell), W = 200, H = 116;
  const L = cholesky(at0.map((a, i) => at0.map((b, j) => k(a - b) + (i === j ? S2 : 0)))), z = forward(L, y), xs = range(0, Math.floor(end / 5) * 5, 5), px = xs.map((x) => 10 + (x / end) * (W - 20)), up = (v) => 72 - v * 1.05;
  const known = xs.map((x) => { const w = forward(L, at0.map((a) => k(a - x))); return [dotted(w, z), Math.sqrt(Math.max(P.sd ** 2 - dotted(w, w), 0))]; });
  const side = 96 / at0.length, away = range(0, 250, 5);
  const pictures = {
    bet: line(`M14,${H - 18}H${W - 10}`, "rule", 1) + line(path(away.map((d) => 14 + (d / 250) * (W - 24)), away.map((d) => H - 18 - 84 * matern(d, P.ell))), "ink", 2) + text(W - 10, H - 5, "distance", "end") + text(W - 10, 22, "how alike", "end"),
    sum: at0.flatMap((a, i) => at0.map((b, j) => `<rect x="${(52 + j * side).toFixed(1)}" y="${(10 + i * side).toFixed(1)}" width="${(side + 0.3).toFixed(1)}" height="${(side + 0.3).toFixed(1)}" fill="var(--ink)" opacity="${matern(a - b, P.ell).toFixed(2)}"/>`)).join("") + `<rect x="52" y="10" width="96" height="96" fill="none" stroke="var(--rule)"/>`,
    answer: fill(area(px, known.map(([m, s]) => up(m - 2 * s)), known.map(([m, s]) => up(m + 2 * s))), "ink") + line(path(px, known.map(([m]) => up(m))), "ink", 1.8) + at0.map((x, i) => dot(10 + (x / end) * (W - 20), up(y[i]), "ink", 2.2)).join(""),
  };
  make("style", box, "", CUTS); const all = make("div", box, "cuts"); all.setAttribute("role", "group"); all.setAttribute("aria-label", alt);
  const stage = (name, picture, sum, colour, cut, how, warns) => {
    if (all.children.length) make("i", all, "then"); const s = make("div", all); s.style.setProperty("--k", `var(--${colour})`); make("b", s, "", name);
    s.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">${pictures[picture]}</svg><span class="sum">${sum}</span>`); make("i", s, "drop");
    const w = make("div", s, "words"); make("b", w, "", cut); make("p", w, "", how); const p = make("p", w, "", "Who warns you: "); make("b", p, "", warns);
  };
  stage("The bet", "bet", "<i>k</i>(<b>x</b>, <b>x</b>′)", "f1", "Approximate the model", "Change the bet, then solve it exactly.", "nobody");
  stage("The calculation", "sum", "(<b>K</b> + <i>σ</i><sub>ε</sub>²<b>I</b>)⁻¹<b>y</b>", "f4", "Approximate the solver", "Keep the bet, stop when close enough.", "the residual, what is left to do");
  stage("The answer", "answer", "<i>p</i>(<b>f</b> ∣ <b>y</b>)", "f3", "Approximate the posterior", "Keep the bet, look for a simpler answer.", "the bound, how good the summary is");
}

// ---- ten days of tracks
function tracks(box, alt) {
  const order = [...Array(N).keys()].sort((a, b) => T[a] - T[b]), last = 9.92; let now = last, timer = 0;
  const holder = make("div", box), out = document.createElement("div");
  const m = chart(holder, alt, (g, s) => { const p = palette(); g.fillStyle = ink("panel"); g.globalAlpha = 0.5; g.fillRect(0, 0, s.W, s.H); g.globalAlpha = 1; for (const i of order) { if (day(i) > now) break; const [a, b] = s.at(...km(i)); spot(g, a, b, Math.max(1.6, 5.5 * s.k * 1.2), css(p(cm(i) / 35))); } },
    (e, n) => { let d = 25 ** 2, k = -1; for (let i = 0; i < N; i++) { if (day(i) > now) continue; const [a, b] = km(i), q = (a - e) ** 2 + (b - n) ** 2; if (q < d) { d = q; k = i; } } if (k < 0) out.textContent = "Point at a reading."; else say(out, `${SATELLITES[SAT[k]]}, day ${day(k).toFixed(1)}: `, [`${num(Math.abs(cm(k)))} cm`], ` ${cm(k) < 0 ? "below" : "above"} the mean`); });
  const tools = make("div", box, "tools");
  const play = button(tools, "Play the ten days", () => {
    if (timer) { cancelAnimationFrame(timer); timer = 0; play.textContent = "Play the ten days"; return; }
    if (now >= last || still()) now = still() ? last : 0; play.textContent = "Pause"; let before = performance.now();
    const go = (t) => { now = Math.min(last, now + (t - before) / 900); before = t; scrub.value = now; m.draw(); if (now < last) timer = requestAnimationFrame(go); else { timer = 0; play.textContent = "Play again"; } }; timer = requestAnimationFrame(go);
  });
  const scrub = slider(tools, "Day", 0, last, 0.01, last, (v) => `${v.toFixed(1)}, ${count(order.filter((i) => day(i) <= v).length)} readings`); scrub.input.oninput = () => { now = scrub.value; scrub.put(); m.draw(); };
  bar(box, 35, "from the mean of the readings"); box.append(out); out.className = "say"; out.textContent = "Point at a reading.";
}

// ---- the exact map, and how sure it is
function exact(box, alt) {
  const row = make("div", box, "row"), a = make("div", row), b = make("div", row), out = document.createElement("div");
  make("b", a, "", "The best guess, on day 5"); make("b", b, "", "How sure it is");
  const read = (e, n) => { const i = cell(e, n); say(out, `${compass(e, n)}: `, [`${num(EXACT[i])} cm`], ", give or take ", [`${num(SPREAD[i])} cm`]); };
  chart(a, alt, (g, m) => field(g, m, (i) => EXACT[i], 35), read);
  chart(b, "The standard deviation of the map: small along the tracks and large in the gaps between them", (g, m) => { field(g, m, (i) => SPREAD[i], 6); g.globalAlpha = 0.45; for (let i = 0; i < N; i++) spot(g, ...m.at(...km(i)), 0.8, ink("ink")); }, read);
  bar(a, 35, "from the mean"); make("div", b, "say", "The stronger the orange, the less sure, up to 6 cm. Dots: the readings."); box.append(out); out.className = "say"; out.textContent = "Point at either map to read it.";
}

// ---- one approximation, from little work to a lot: its map, what is wrong with it, and what it knows about that
function ways(box, alt, name) {
  const w = DATA.ways[name], tools = make("div", box, "tools"), out = document.createElement("div"); let way = w.start || "maps", k = w.first;
  const knob = slider(tools, w.words, 0, w.at.length - 1, 1, k, (v) => count(w.at[v]));
  if (name === "solver") { const g = make("div", tools, "group"), all = [["plain", "Plain steps"], ["ready", "Prepared first"]].map(([v, s]) => { const b = button(g, s, () => { way = v; all.forEach(([q, c]) => c.setAttribute("aria-pressed", q === v)); go(); }); b.setAttribute("aria-pressed", v === way); return [v, b]; }); }
  const row = make("div", box, "row"), a = make("div", row), b = make("div", row), here = () => w[way][k], colour = { solver: "f4", model: "f1", posterior: "f3" }[name];
  make("b", a, "", "The map it gives"); make("b", b, "", "What is wrong with it");
  const read = (e, n) => { const i = cell(e, n), d = wrong(here())[i]; say(out, `${compass(e, n)}: `, [`${num(EXACT[i] + d)} cm`], ", and the exact map says ", [`${num(EXACT[i])} cm`]); };
  const left = chart(a, alt, (g, m) => { const d = wrong(here()); field(g, m, (i) => EXACT[i] + d[i], 35); if (name === "posterior") for (let i = 0; i < Math.min(w.at[k], 400); i++) spot(g, ...m.at(...km(w.buoys[i])), 1.9, ink("ink"), ink("paper")); }, read);
  const right = chart(b, "The same map minus the exact one", (g, m) => { const d = wrong(here()); field(g, m, (i) => d[i], 12); }, read);
  bar(a, 35, "from the mean"); bar(b, 12, "from the exact map");
  const pair = make("div", box, "row"), c = make("div", pair), d = make("div", pair); make("b", c, "", w.knows); make("b", d, "", "What only the exact map can tell");
  const lg = Math.log10, x = w.at.map((v) => (name === "solver" ? v : lg(v))), xt = (name === "solver" ? [0, 20, 40, 60, 80] : [w.at[0], w.at[3], w.at.at(-1)]).map((v) => [name === "solver" ? v : lg(v), count(v)]), ends = [x[0], x.at(-1)];
  const curve = (f, xs, ys, on, col) => { const px = xs.map(f.X), py = ys.map((v) => f.Y(v)); return line(path(px, py), col, on ? 2.2 : 1.3, on ? "" : 'opacity="0.45"'); };
  const p = plot(c, w.knows, (W) => {
    const H = 170;
    if (name === "solver") { const f = frame(W, H, ends, [-6.3, 0.9], { yticks: [], xticks: xt, x: "steps", y: "what is left to explain, log scale", left: 46 }); let s = f.s; for (const [v, t] of [[0, "100 %"], [-2, "1 %"], [-4, "0.01 %"], [-6, "10⁻⁶"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(v) + 4, t, "end"); for (const q of ["plain", "ready"]) { const e = w[q + "Left"].slice(0, 81).map((v) => clamp(lg(v), -6.3, 0.9)); s += curve(f, range(0, 80, 1), e, q === way, colour); } return [H, s + dot(f.X(x[k]), f.Y(clamp(lg(w[way + "Left"][w.at[k]]), -6.3, 0.9)), "ink", 4.5)]; }
    const best = DATA.score, low = name === "model" ? -12500 : -70000, f = frame(W, H, ends, [low, name === "model" ? -10800 : -5000], { yticks: [], xticks: xt, x: w.words.toLowerCase() + ", log scale", y: name === "model" ? "its own score" : "the bound on the score", left: 52 }); let s = f.s;
    for (const v of name === "model" ? [-12000, -11500] : [-60000, -40000, -20000]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 5, f.Y(v) + 4, count(v), "end");
    s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(best)}" y2="${f.Y(best)}" stroke="var(--ink)" stroke-dasharray="5 4"/>` + text(f.L + 4, f.Y(best) - 5, "the exact score", "start", "ink");
    return [H, s + curve(f, x, w.score, true, colour) + dot(f.X(x[k]), f.Y(w.score[k]), "ink", 4.5)];
  });
  const q = plot(d, "How far the map is from the exact one", (W) => {
    const H = 170, f = frame(W, H, ends, [0, 12], { yticks: [0, 4, 8, 12], xticks: xt, x: name === "solver" ? "steps" : w.words.toLowerCase() + ", log scale", y: "typical error of the map, cm" }); let s = f.s;
    for (const v of name === "solver" ? ["plain", "ready"] : ["maps"]) s += curve(f, x, w[v].map((m) => m.off), v === way, colour);
    return [H, s + dot(f.X(x[k]), f.Y(here().off), "ink", 4.5)];
  });
  const told = make("div", box, "say"), cmOff = (v) => (v < 0.005 ? "less than 0.01 cm" : `${num(v, v < 0.095 ? 2 : 1)} cm`);
  box.append(out); out.className = "say"; out.textContent = "Point at a map to compare one place.";
  function go() {
    knob.put(); left.draw(); right.draw(); p.redraw(); q.redraw(); const off = [cmOff(here().off)];
    if (name === "solver") { const r = w[way + "Left"][w.at[k]] * 100; say(told, "After ", [count(w.at[k])], ` ${way === "plain" ? "plain" : "prepared"} steps the solver knows that `, [r >= 1 ? `${num(r, 0)} %` : `${+r.toPrecision(1)} %`], " of the readings is still unexplained. The map is off by ", off, "."); }
    if (name === "model") say(told, "With ", [count(w.at[k])], ` neighbour${w.at[k] > 1 ? "s" : ""} the method reports a score of `, [count(w.score[k])], " and nothing else. The map is off by ", off, ".");
    if (name === "posterior") say(told, "With ", [count(w.at[k])], " buoys the bound is ", [count(DATA.score - w.score[k])], " below the exact score, the map is off by ", off, ", and it says itself: give or take ", [`${num(w.spread[k])} cm`], w.at[k] > 400 ? ". The first 400 buoys are drawn." : ".");
  }
  knob.input.oninput = () => { k = knob.value; go(); }; go();
}

// ---- who a place listens to
function neighbours(box, alt) {
  const tools = make("div", box, "tools"), m = slider(tools, "Neighbours", 1, 40, 1, 12, count), when = slider(tools, "Day of the map", 0, 9.9, 0.1, 5, (v) => v.toFixed(1)), out = document.createElement("div"); const view = { e: 60, n: -20, wide: 130 }; let e = 60, n = -20, found = [], turn = 0;
  button(tools, "Go somewhere else", () => { const spots = [[-420, 40], [240, 110], [-150, -260], [330, -200], [60, -20]]; [e, n] = spots[turn++ % spots.length]; view.e = e; view.n = n; go(); });
  function listen() {
    const k = new Float64Array(N); for (let i = 0; i < N; i++) { const [a, b] = km(i); k[i] = P.sd ** 2 * matern(Math.hypot(a - e, b - n), P.ell) * Math.exp(-Math.abs(day(i) - when.value) / P.memory); }
    const near = [...k.keys()].sort((a, b) => k[b] - k[a]).slice(0, m.value), C = near.map((i) => near.map((j) => { const [a, b] = km(i), [c, d] = km(j); return P.sd ** 2 * matern(Math.hypot(a - c, b - d), P.ell) * Math.exp(-Math.abs(day(i) - day(j)) / P.memory) + (i === j ? S2 : 0); }));
    const L = cholesky(C), w = backward(L, forward(L, near.map((i) => k[i]))); found = near.map((i, r) => [i, w[r]]);
    const mean = near.reduce((t, i, r) => t + w[r] * cm(i), 0), v = P.sd ** 2 - near.reduce((t, i, r) => t + w[r] * k[i], 0), far = Math.max(...near.map((i) => Math.hypot(km(i)[0] - e, km(i)[1] - n)));
    say(out, "Best guess ", [`${num(mean)} cm`], ", give or take ", [`${num(Math.sqrt(Math.max(v, 0)))} cm`], Math.abs(when.value - 5) < 0.05 ? `. With all 3,990 readings: ${num(EXACT[cell(e, n)])} cm, give or take ${num(SPREAD[cell(e, n)])} cm` : "", `. The farthest neighbour is ${count(far)} km away.`);
  }
  const map = chart(make("div", box), alt, (g, s) => {
    const p = palette(), top = Math.max(...found.map(([, w]) => Math.abs(w)));
    for (let i = 0; i < N; i++) spot(g, ...s.at(...km(i)), 2.6, ink("rule"));
    const [x, y] = s.at(e, n); for (const [i, w] of found) { const [a, b] = s.at(...km(i)); g.strokeStyle = ink("muted"); g.lineWidth = 0.8; g.beginPath(); g.moveTo(x, y); g.lineTo(a, b); g.stroke(); }
    for (const [i, w] of found) spot(g, ...s.at(...km(i)), 4 + 7 * Math.sqrt(Math.abs(w) / top), css(p(cm(i) / 35)), ink("ink"));
    g.strokeStyle = ink("ink"); g.lineWidth = 2; g.beginPath(); g.moveTo(x - 7, y); g.lineTo(x + 7, y); g.moveTo(x, y - 7); g.lineTo(x, y + 7); g.stroke();
  }, (a, b, kind) => { if (kind === "pointerdown") { e = a; n = b; go(); } }, view);
  map.canvas.style.cursor = "crosshair"; bar(box, 35, "a reading, from the mean. Larger circles weigh more."); box.append(out); out.className = "say";
  const go = () => { m.put(); when.put(); listen(); map.draw(); }; m.input.oninput = when.input.oninput = go; go();
}

// ---- one pass of one satellite: the same buoys, with two meanings
function strip(box, alt) {
  const at0 = DATA.pass.x, y = DATA.pass.y, n = y.length, end = at0[n - 1], xs = range(0, Math.floor(end / 5) * 5, 5), tools = make("div", box, "tools"); let change = false;
  const M = slider(tools, "Buoys", 2, 30, 1, 9, count), ell = slider(tools, "Lengthscale of the sea", 30, 250, 1, 61, (v) => `${v} km`), g = make("div", tools, "group");
  const keep = button(g, "Keep the model (VFE)", () => set(false)), swap = button(g, "Change the model (FITC)", () => set(true)), k = (d) => P.sd ** 2 * matern(d, ell.value), LOG = n * Math.log(2 * Math.PI);
  function truth() { const L = cholesky(at0.map((a, i) => at0.map((b, j) => k(a - b) + (i === j ? S2 : 0)))), z = forward(L, y); const mean = [], sd = []; for (const x of xs) { const w = forward(L, at0.map((a) => k(a - x))); mean.push(dotted(w, z)); sd.push(Math.sqrt(Math.max(P.sd ** 2 - dotted(w, w), 0))); } return { mean, sd, score: -0.5 * (dotted(z, z) + 2 * L.reduce((t, r, i) => t + Math.log(r[i]), 0) + LOG) }; }
  function short() {
    const z = Array.from({ length: M.value }, (_, i) => (end * (i + 0.5)) / M.value), L = cholesky(z.map((a, i) => z.map((b, j) => k(a - b) + (i === j ? 1e-6 : 0)))), V = at0.map((x) => forward(L, z.map((a) => k(a - x))));
    const missed = V.map((v) => Math.max(P.sd ** 2 - dotted(v, v), 0)), d = missed.map((v) => (change ? v : 0) + S2), B = z.map((_, i) => z.map((__, j) => (i === j ? 1 : 0) + V.reduce((t, v, r) => t + (v[i] * v[j]) / d[r], 0))), LB = cholesky(B), c = forward(LB, z.map((_, i) => V.reduce((t, v, r) => t + (v[i] * y[r]) / d[r], 0)));
    let score = -0.5 * (y.reduce((t, v, r) => t + (v * v) / d[r] + Math.log(d[r]), 0) - dotted(c, c) + 2 * LB.reduce((t, r, i) => t + Math.log(r[i]), 0) + LOG); if (!change) score -= missed.reduce((t, v) => t + v, 0) / (2 * S2);
    const mean = [], sd = []; for (const x of xs) { const w = forward(L, z.map((a) => k(a - x))), u = forward(LB, w); mean.push(dotted(u, c)); sd.push(Math.sqrt(Math.max(P.sd ** 2 - dotted(w, w) + dotted(u, u), 0))); } return { z, mean, sd, score };
  }
  let e, s; const Yt = [-40, 62];
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [0, end], Yt, { yticks: [-30, 0, 30, 60], x: "distance along the pass, km" }), px = xs.map(f.X), c = change ? "f1" : "f3", lim = (v) => f.Y(clamp(v, ...Yt)); let o = f.s;
    o += fill(area(px, s.mean.map((v, i) => lim(v - 2 * s.sd[i])), s.mean.map((v, i) => lim(v + 2 * s.sd[i]))), c, 0.22) + line(path(px, s.mean.map(lim)), c, 2.4);
    for (const q of [-2, 2]) o += line(path(px, e.mean.map((v, i) => lim(v + q * e.sd[i]))), "ink", 1, 'stroke-dasharray="4 3"');
    at0.forEach((x, i) => { o += dot(f.X(x), f.Y(y[i]), "ink", 2.8); }); for (const z of s.z) { const x = f.X(z), b = H - f.B; o += `<path d="M${x - 5},${b - 1}L${x + 5},${b - 1}L${x},${b - 11}Z" fill="var(--${c})" stroke="var(--paper)"/>`; }
    return [H, o];
  });
  const marks = make("div", box), out = make("div", box, "say"); key(marks, [["ink", "a reading", "dot"], ["ink", "exact answer, two standard deviations"], ["muted", "coloured: with the buoys (triangles)", "band"]]);
  const go = () => { M.put(); ell.put(); e = truth(); s = short(); p.redraw(); const gap = s.score - e.score; say(out, "Exact score ", [num(e.score, 1)], change ? ". The changed model gives itself " : ". The bound is ", [num(s.score, 1)], `, which is ${num(Math.abs(gap), Math.abs(gap) < 0.095 ? 3 : 1)} ${gap > 0 ? "higher" : "lower"}. `, change ? "It can land on either side." : "It can never be higher."); };
  const set = (v) => { change = v; keep.setAttribute("aria-pressed", !v); swap.setAttribute("aria-pressed", v); go(); }; M.input.oninput = ell.input.oninput = go; set(false);
}

// ---- a report that is not a number
const phi = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
function tail(z) { if (z < -6) { const a = -z; return Math.log(phi(z)) - Math.log(a) + Math.log(1 - 1 / a ** 2 + 3 / a ** 4); } const t = 1 / (1 + 0.2316419 * Math.abs(z)), q = phi(z) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return Math.log(z > 0 ? 1 - q : q); }   // log Φ(z)
function believe(c, s = P.sd, e = P.noise) {   // f ~ 𝒩(0, s²), and the report "f + noise > c"
  const xs = range(-40, 60, 0.05), g = xs.map((f) => -0.5 * (f / s) ** 2 + tail((f - c) / e)), top = Math.max(...g), w = g.map((v) => Math.exp(v - top)), all = w.reduce((a, b) => a + b, 0);
  const mean = dotted(xs, w) / all, sd = Math.sqrt(xs.reduce((t, x, i) => t + w[i] * (x - mean) ** 2, 0) / all), ratio = (z) => Math.exp(Math.log(phi(z)) - tail(z));
  const slope = (f) => ratio((f - c) / e) / e, bend = (f) => { const z = (f - c) / e, r = ratio(z); return (r * (z + r)) / e ** 2; };
  let m = xs[g.indexOf(top)]; for (let i = 0; i < 30; i++) m += (slope(m) - m / s ** 2) / (bend(m) + 1 / s ** 2);
  const laplace = [m, 1 / Math.sqrt(bend(m) + 1 / s ** 2)], nodes = range(-5, 5, 0.1), pw = nodes.map((z) => phi(z) * 0.1); let a = mean, v = sd;
  for (let i = 0; i < 300; i++) { const G = nodes.reduce((t, z, j) => t + pw[j] * slope(a + v * z), 0), B = nodes.reduce((t, z, j) => t + pw[j] * bend(a + v * z), 0); a += 0.3 * v * v * (G - a / s ** 2); v += 0.3 * (1 / Math.sqrt(B + 1 / s ** 2) - v); }
  return { xs, density: w.map((q) => q / all / 0.05), exact: [mean, sd], laplace, moments: [mean, sd], variational: [a, v] };
}
function flag(box, alt) {
  const tools = make("div", box, "tools"), c = slider(tools, "The report says: higher than", -20, 30, 0.5, 10, (v) => `${num(v)} cm`), g = make("div", tools, "group"), names = { laplace: ["Laplace", "f2"], moments: ["Moment matching", "f3"], variational: ["Variational", "f1"] }, on = new Set(["laplace"]); let b;
  for (const [k, [w]] of Object.entries(names)) { const t = button(g, w, () => { on.has(k) ? on.delete(k) : on.add(k); t.setAttribute("aria-pressed", on.has(k)); p.redraw(); }); t.setAttribute("aria-pressed", on.has(k)); }
  b = believe(c.value);
  const p = plot(box, alt, (W) => {
    const top = 1.12 * Math.max(...b.density, ...[...on].map((k) => phi(0) / b[k][1])), H = 260, f = frame(W, H, [-25, 45], [0, top], { yticks: [], left: 6, xticks: [[-20, "−20"], [0, "0"], [20, "20"], [40, "40"]], x: "height of the sea, cm from the mean", y: "how plausible" }), use = b.xs.map((x, i) => i).filter((i) => b.xs[i] >= -25 && b.xs[i] <= 45 && i % 4 === 0), px = use.map((i) => f.X(b.xs[i])), zero = use.map(() => f.Y(0)), bell = (m, s) => use.map((i) => f.Y(phi((b.xs[i] - m) / s) / s)); let o = f.s;
    o += line(path(px, bell(0, P.sd)), "muted", 1.4, 'stroke-dasharray="5 4"') + fill(area(px, zero, use.map((i) => f.Y(b.density[i]))), "f4", 0.25) + line(path(px, use.map((i) => f.Y(b.density[i]))), "f4", 2);
    for (const k of on) o += line(path(px, bell(...b[k])), names[k][1], 2);
    return [H, o + `<line x1="${f.X(c.value)}" x2="${f.X(c.value)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="2 3"/>`];
  });
  key(box, [["muted", "before the report"], ["f4", "exact, after it", "band"], ["f2", "Laplace"], ["f3", "moment matching"], ["f1", "variational"]]);
  const out = make("div", box, "say"), show = ([m, s]) => [`${num(m)} ± ${num(s)} cm`], go = () => { c.put(); b = believe(c.value); p.redraw(); say(out, "Exact ", show(b.exact), ". Laplace ", show(b.laplace), ", moment matching ", show(b.moments), ", variational ", show(b.variational), "."); }; c.input.oninput = go; go();
}

// ---- when is it worth it
const last = (way) => DATA.times[way].at(-1)[1];
const WAYS = { exact: ["Exact", "ink", (n) => last("exact") * (n / 7980) ** 3, (n) => 8 * n * n], solver: ["Solver", "f4", (n) => last("solver") * (n / 7980) ** 2, (n) => 8 * 400 * n], neighbours: ["Neighbours", "f1", (n) => last("neighbours") * (n / 7980) ** 2, (n) => 8 * 12 * n], buoys: ["Buoys", "f3", (n) => (last("buoys") * n) / 7980, (n) => 8 * 400 * n] };
const seconds = (t) => (t < 1 ? `${+(t * 1e3).toPrecision(2)} ms` : t < 100 ? `${+t.toPrecision(2)} s` : t < 7200 ? `${count(t / 60)} min` : t < 172800 ? `${count(t / 3600)} hours` : t < 6e7 ? `${count(t / 86400)} days` : `${count(t / 3.15e7)} years`);
const bytes = (b) => (b < 1e9 ? `${+(b / 1e6).toPrecision(2)} MB` : b < 1e12 ? `${+(b / 1e9).toPrecision(2)} GB` : `${count(b / 1e12)} TB`);
function took(way, n) {   // between two measured sizes a straight line on the log axes, beyond them the law
  const t = DATA.times[way], i = t.findIndex((q) => q[0] >= n); if (i < 0) return WAYS[way][2](n);
  const [a, b] = i ? [t[i - 1], t[i]] : [t[0], t[1]]; return a[1] * (n / a[0]) ** (Math.log(b[1] / a[1]) / Math.log(b[0] / a[0]));
}
function clock(box, alt) {
  const lg = Math.log10, tools = make("div", box, "tools"), size = slider(tools, "Readings", 3, 6.6, 0.01, lg(3990), (v) => count(+(10 ** v).toPrecision(2)));
  const p = plot(box, alt, (W) => {
    const H = 300, f = frame(W, H, [3, 6.6], [-2.2, 8.2], { yticks: [], xticks: [[3, "1,000"], [4, "10,000"], [5, "100,000"], [6, "a million"]], x: "readings, log scale", y: "time, log scale", left: 56 }); let s = f.s;
    for (const [v, w] of [[-2, "10 ms"], [0, "1 s"], [lg(3600), "an hour"], [lg(86400), "a day"], [lg(3.15e7), "a year"]]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end");
    for (const [k, [, c, law]] of Object.entries(WAYS)) { const xs = range(lg(7980), 6.6, 0.1).filter((x) => lg(law(10 ** x)) < 8.2), t = DATA.times[k]; s += line(path(xs.map(f.X), xs.map((x) => f.Y(lg(law(10 ** x))))), c, 1.4, 'stroke-dasharray="5 4"') + line(path(t.map((q) => f.X(lg(q[0]))), t.map((q) => f.Y(lg(q[1])))), c, 2.2) + t.map((q) => dot(f.X(lg(q[0])), f.Y(lg(q[1])), c, 3.6)).join(""); }
    return [H, s + `<line x1="${f.X(size.value)}" x2="${f.X(size.value)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" stroke-dasharray="2 3"/>`];
  });
  key(box, Object.values(WAYS).map(([w, c]) => [c, w])); const list = make("div", box, "verdicts"); list.setAttribute("role", "status");
  const go = () => { size.put(); p.redraw(); const n = +(10 ** size.value).toPrecision(2); list.replaceChildren(); for (const [way, [w, c, law, room]] of Object.entries(WAYS)) { const big = room(n) > 1.6e10, r = make("div", list, big ? "no" : ""), mark = make("span", r, "", big ? "✗" : "✓"); mark.style.color = big ? "" : `var(--${c})`; make("b", r, "", w); make("span", r, "", big ? "does not fit in 16 GB" : `about ${seconds(took(way, n))}`); make("p", r, "", `Keeps ${bytes(room(n))} in memory.`); } };
  size.input.oninput = go; go();
}

const FIGURES = { cuts, tracks, exact, ways, neighbours, strip, flag, clock };
