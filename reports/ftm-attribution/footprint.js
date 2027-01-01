// ---- tutorial 24.1: particles that run backwards from a pixel, and the map that they leave
const D = DATA, SHAPE = D.maps.full, strip = (m) => opened(m), TOP = 300;

// ---- film: seen from the side
function film(box, alt) {
  const F = D.film, X = unpack(F.x, Int16Array), Z = unpack(F.z, Int16Array), n = F.count, last = F.frames - 1, touched = new Uint8Array(n); let k = 18, timer = 0; const LOW = D.low, far = 9000, tools = make("div", box, "tools");
  const play = button(tools, "Play", () => { if (timer) { clearInterval(timer); timer = 0; play.textContent = "Play"; return; } if (k >= last) k = 0; play.textContent = "Pause"; timer = setInterval(() => { k++; s.value = k; go(); if (k >= last) { clearInterval(timer); timer = 0; play.textContent = "Play again"; } }, still() ? 400 : 130); });
  const s = slider(tools, "Time before the picture", 0, last, 1, k, (v) => `${v} min`);
  const p = plot(box, alt, (W) => { const H = 290, f = frame(W, H, [-far, 300], [0, 1200], { yticks: [0, 400, 800, 1200], xticks: [-8, -6, -4, -2, 0].map((v) => [v * 1000, v ? `${-v}` : "pixel"]), x: "km upwind of the pixel", y: "height, m", left: 44 }); let o = f.s + `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(LOW)}" height="${f.Y(0) - f.Y(LOW)}" fill="var(--f1)" opacity="0.25"/>`;
    for (let t = 0; t <= k; t++) for (let i = 0; i < n; i++) { const a = t * n + i; if (Z[a] < LOW && X[a] > -far) o += `<path d="M${f.X(X[a]).toFixed(1)},${f.Y(0)}v7" stroke="var(--f1)" stroke-width="1.4" opacity="0.6"/>`; }
    for (let i = 0; i < n; i++) { const a = k * n + i; if (X[a] > -far) o += dot(f.X(X[a]), f.Y(Z[a]), Z[a] < LOW ? "f1" : "f4", 3); } return [H, o]; });
  key(box, [["f4", "a particle of air", "dot"], ["f1", `one within ${LOW} m of the ground, and the mark that it leaves`, "dot"]]); const out = quiet(box);
  const go = () => { p.redraw(); let hits = 0, low = 0; for (let t = 0; t <= k; t++) for (let i = 0; i < n; i++) if (Z[t * n + i] < LOW) { hits++; if (t === k) low++; } let m = 0; for (let i = 0; i < n; i++) m += X[k * n + i]; say(out, k ? `${k} minutes before the picture, this air was about ` : "At the moment of the picture, the air stands above the pixel", ...(k ? [[metres(-m / n)], ` upwind. ${low} of ${n} particles are near the ground now, and there are ${hits} marks so far.`] : [`, and ${low} of ${n} particles are near the ground.`])); };
  s.input.oninput = () => { k = s.value; s.put(); go(); }; go();
}

// ---- pixel: tap a pixel, and see which ground it listens to
function pixel(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "The wind blows to the", 0, 355, 5, 35, compass), u = slider(tools, "Wind", 1, 10, 0.5, 3, (v) => `${num(v)} m/s`); let at_ = [5600, 5300], V;
  // the ground at s puts into the pixel what a leak at s puts there
  const ground = () => { const back = plumeOf(at_, a.value + 180, u.value); V = back; };
  ground(); const go = square(box, alt, { value: (i) => 1000 * V[i], full: TOP, over: () => pads() + around(at_, "f3", 1.5, "") + word(at_, "pixel", 4.4) + breeze(a.value) + best().slice(0, 3).map(([i]) => around(SITES[i], "ink", 1)).join(""), point: (p) => { at_ = p; again(); } });
  const best = () => SITES.map((s, i) => { const c = Math.cos(rad(a.value)), q = Math.sin(rad(a.value)), x = at_[0] - s[0], y = at_[1] - s[1]; return [i, 1000 * gasAt(x * c + y * q, -x * q + y * c, u.value)]; }).filter((b) => b[1] > D.noise / 50).sort((x, y) => y[1] - x[1]);
  key(box, [["f1", "how much this ground counts for the pixel", "dot"], ["ink", "a site; the three that count most have a ring", "dot"]]); const out = quiet(box);
  const again = () => { a.put(); u.put(); ground(); go(); const b = best(); if (!b.length) { say(out, "No site of our map lies upwind of this pixel. If it holds gas, the gas came from somewhere else."); return; } const [i, v] = b[0]; say(out, `${b.length} of ${SITES.length} sites can reach this pixel. The one that counts most is ${metres(Math.hypot(at_[0] - SITES[i][0], at_[1] - SITES[i][1]))} away: a leak of 1,000 kg/h there puts `, [`${v < 10 ? num(v) : count(v)} mg/m²`], ` into it. One pixel's noise is ${D.noise}.`); };
  a.input.oninput = u.input.oninput = again; again();
}

// ---- noise
function noise(box, alt) {
  const C3 = ["f4", "f2", "f1"];
  curves(box, alt, { x: D.counts, log: true, first: 1, ticks: D.counts.map((v) => [v, count(v)]), xlab: "particles from each height", ylab: "error from chance", y: [0, D.top], rows: D.rows.map((v) => [v, pc(v, 0)]), lines: () => D.distances.map((_, j) => ({ y: D.errors.map((e) => e[j]), colour: C3[j], dots: true })), keys: D.distances.map((d, j) => [C3[j], `${metres(d)} upwind`]), tell: (i) => [`With ${count(D.counts[i])} particles from each height, two runs differ by about `, ...D.distances.flatMap((d, j) => [j ? ", " : "", [pc(D.errors[i][j], 0)], ` (${metres(d)})`]), "."] });
}

// a strip of ground: along the wind across, and both sides of it up and down
function strips(box, alt, entries, tell, words) {
  const tools = make("div", box, "tools"), V = entries.map(([m]) => strip(m)), { rows, columns } = SHAPE; let w = 0;
  const go = sheet(make("div", box), alt, rows, columns, (i) => V[w][i], D.full, () => stroke(2, rows - 2.5, 12, rows - 2.5, "ink", 0.6) + `<text x="7" y="${rows - 3.6}" text-anchor="middle" class="ink" style="font-size:2.6px;font-weight:600;paint-order:stroke;stroke:var(--paper);stroke-width:0.8px">2 km</text>`);
  key(box, [["f1", words, "dot"]]); const out = quiet(box); pick(tools, entries.map((e) => e[1]), 0, (k) => { w = k; go(); say(out, ...tell(k)); });
}

// ---- both: forwards and backwards give the same map
function both(box, alt) {
  const s = (k) => D.far.map((_, i) => D.along[k][i]);
  views(box, ["as maps", "as curves"], 0, [
    (h) => strips(h, alt, [[D.maps.full, "backwards, from the pixel"], [D.maps.forward, "forwards, from the leak"]], (k) => (k ? ["One leak, ", ["run forwards"], ": the gas that it puts above every pixel downwind of it. The leak is at the left end."] : ["One pixel, ", ["run backwards"], ": how much each patch of ground counts for it. The pixel is at the left end, and upwind is to the right."]), "gas above a pixel from a leak so far away"),
    (h) => curves(h, alt, { x: D.far, first: 19, ticks: [0, 4000, 8000, 12000].map((v) => [v, String(v / 1000)]), xlab: "km between the leak and the pixel", ylab: "gas on the middle line, mg/m² for 1,000 kg/h", y: [0, D.axisTop], rows: D.axisRows.map((v) => [v, count(v)]), lines: () => [{ y: s("full"), colour: "f4" }, { y: s("forward"), colour: "f1", dash: true }], keys: [["f4", "backwards"], ["f1", "forwards (dashed)"]], tell: (i) => [`At ${metres(D.far[i])}: backwards `, [`${count(D.along.full[i])}`], ", forwards ", [`${count(D.along.forward[i])}`], " mg/m²."] }),
  ]);
}

// ---- mast
function mast(box, alt) {
  curves(box, alt, { x: D.far, first: 9, ticks: [0, 4000, 8000, 12000].map((v) => [v, String(v / 1000)]), xlab: "km upwind", ylab: "share of the footprint that lies closer than this", y: [0, 1], rows: shareRows, lines: () => [{ y: D.near.mast, colour: "f1" }, { y: D.near.column, colour: "f4" }], keys: [["f1", "a sensor on a mast, 10 m above the ground"], ["f4", "a satellite, which sees all the air above the pixel"]], tell: (i) => [`Within ${metres(D.far[i])}: `, [pc(D.near.mast[i], 0)], " of what the mast hears, and ", [pc(D.near.column[i], 0)], " of what the satellite's pixel hears. Both only count 14 km."] });
}

// ---- torn
function torn(box, alt) {
  strips(box, alt, [[D.maps.one, "one torn plume"], [D.maps.mean, `the mean of ${D.torn}`], [D.maps.full, "the footprint"]], (k) => [["One torn plume in one world of eddies. This is what a satellite sees."], [`${D.torn} such worlds with a wind of 2.5 to 3.6 m/s, averaged. On the middle line, 2 km away, they hold `, [`${num(D.ratio, 2)} times`], " the gas of the footprint."], ["The footprint of 24.1, from particles: ", ["the mean of all worlds"], ", and never one of them."]][k], "gas for the same leak");
}

const FIGURES = { film, pixel, noise, both, mast, torn };
