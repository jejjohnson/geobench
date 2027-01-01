// ---- tutorial 22.1: what leaks, from above
const D = DATA, SITES = Object.keys(D.shots), NAMES = { pad: "well pad", tanks: "tanks", flare: "flare", plant: "gas plant", refinery: "refinery", mine: "coal mine", landfill: "landfill", feedlot: "feedlot", sewage: "sewage works" };
const LOOK = {
  pad: ["A bare, pale rectangle with a road to it.", "Three here, two of them with tanks. The wells and pumps are far too small to see."],
  tanks: ["Dark spots in a row on a pale pad.", "One spot is a whole row of tanks, each about 4.5 m wide. Hatches and valves on their roofs let gas out."],
  flare: ["Nothing in the visible. In the shortwave infrared it's the brightest thing for miles.", "This picture shows 2.2, 1.6 and 0.66 µm as red, green and blue. An unlit flare is just a pipe that lets gas out."],
  plant: ["A dense knot of pale yards with dark pipework, near a main road or a pipeline.", "Gas is cleaned and compressed here. Seals, valves and compressors leak."],
  refinery: ["Streets of pipes, and fat white or dark circles: tanks tens of metres wide.", "Big Spring, Texas. Tanks and units leak, and the flares aren't always lit."],
  mine: ["A pit in steps, heaps in rows, haul roads.", "Black Thunder, Wyoming, an open pit. A mine under the ground shows only its shafts, and it's their fans that blow out the most gas."],
  landfill: ["A bare hill in terraces, with a winding road, often beside a motorway.", "Sunshine Canyon, Los Angeles. Gas seeps from the cover, and most where waste is still being dumped."],
  feedlot: ["A dark quilt: pens in rows, and ponds at the low end.", "Coalinga, California. Cattle breathe out methane everywhere, and the ponds of manure bubble."],
  sewage: ["Rows of round or square basins by the water.", "Hyperion, Los Angeles. Closed tanks digest the sludge, and some of their gas gets out."],
};

function guide(box, alt) { let k = 0, p; const tools = make("div", box, "tools"), host = make("div", box), out = quiet(box); p = photo(host, alt, () => ({ shot: D.shots[SITES[k]] })); pick(tools, SITES.map((s) => NAMES[s]), 0, (j) => { k = j; p.redraw(); const [a, b] = LOOK[SITES[k]]; say(out, [a], " " + b); }); }

// the picture again, averaged into larger pixels on this page
function coarse(box, alt) {
  const tools = make("div", box, "tools"), sizes = [1, 2, 3, 6, 10], s = slider(tools, "A pixel is", 0, sizes.length - 1, 1, 2, (v) => `${sizes[v] * 10} m wide`), canvas = make("canvas", box), out = quiet(box); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", imageRendering: "pixelated" });
  let k = 0; const images = {};
  const go = () => { const q = D.shots[SITES[k]], m = images[k]; if (!m || !m.ready) return; const R = q.rows, C = q.columns, n = sizes[s.value]; canvas.width = C; canvas.height = R; canvas.style.aspectRatio = `${C} / ${R}`; const g = canvas.getContext("2d", { willReadFrequently: true }); g.drawImage(m, 0, 0, C, R); const d = g.getImageData(0, 0, C, R), a = d.data;
    for (let r = 0; r < R; r += n) for (let c = 0; c < C; c += n) { const t = [0, 0, 0]; let e = 0; for (let i = r; i < Math.min(r + n, R); i++) for (let j = c; j < Math.min(c + n, C); j++) { for (let b = 0; b < 3; b++) t[b] += a[4 * (i * C + j) + b] ** (1 / 0.7); e++; } for (let i = r; i < Math.min(r + n, R); i++) for (let j = c; j < Math.min(c + n, C); j++) for (let b = 0; b < 3; b++) a[4 * (i * C + j) + b] = (t[b] / e) ** 0.7; }
    g.putImageData(d, 0, 0); say(out, `The picture is ${metresOf(10 * C)} wide: `, [`${Math.ceil(C / n)} by ${Math.ceil(R / n)} pixels`], "."); };
  s.input.addEventListener("input", () => { s.put(); go(); }); const top = make("div", box, "tools"); box.insertBefore(top, tools);
  pick(top, SITES.map((v) => NAMES[v]), 1, (j) => { k = j; if (!images[j]) { const m = (images[j] = new Image()); m.onload = () => { m.ready = true; go(); }; m.src = D.shots[SITES[j]].src; } go(); });
}

// how wide things are, on an axis in powers of ten
function sizes(box, alt) {
  const tools = make("div", box, "tools"), P = [0.5, 3, 10, 30, 375, 750], WHO = ["a sharp commercial camera", "Planet's small satellites", "Sentinel-2", "Landsat, EMIT and Tanager-1 are near", "VIIRS, heat", "VIIRS, light at night"], s = slider(tools, "A pixel is", 0, P.length - 1, 1, 2, (v) => `${P[v]} m: ${WHO[v]}`);
  const ROWS = [["storage tank", D.sizes.tank], ["well pad", D.sizes.pad], ["quarry", D.sizes.quarry]], high = 44; let i = 1;
  const p = plot(box, alt, (W) => { const H = ROWS.length * high + 46, f = frame(W, H, [lg(0.4), lg(4000)], [0, 1], { yticks: [], left: 8, top: 6, xticks: [1, 10, 100, 1000].map((v) => [lg(v), `${count(v)} m`]), x: "width on the ground", y: " " }), x = f.X(lg(P[s.value]));
    return [H, f.s + `<line x1="${x}" x2="${x}" y1="0" y2="${H - f.B}" stroke="var(--f1)" stroke-width="2.5"/>` + ROWS.map(([w, r], k) => { const y = 6 + k * high + 30, [a, b, c] = r.sides.map((v) => f.X(lg(v))); return (k === i ? `<rect x="0" width="${W}" y="${y - 27}" height="${high - 2}" fill="var(--panel)" opacity="0.7"/>` + `<line x1="${x}" x2="${x}" y1="${y - 27}" y2="${y + 15}" stroke="var(--f1)" stroke-width="2.5"/>` : "") + text(8, y - 12, w, "start", "ink") + `<line x1="${a}" x2="${c}" y1="${y}" y2="${y}" stroke="var(--f4)" stroke-width="7" opacity="0.35" stroke-linecap="round"/>` + dot(b, y, "f4", 5); }).join("")]; });
  key(box, [["f1", "one pixel"], ["f4", "the middle one of its kind, and where 8 of 10 lie", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const [w, r] = ROWS[i], v = r.sides[1] / P[s.value], n = v * v; say(out, `${w[0].toUpperCase() + w.slice(1)}, about ${metresOf(r.sides[1])} wide: `, [v >= 1 ? `${v < 10 ? num(v, 1) : count(v)} pixels across` : `${num(100 * n, n < 0.01 ? 2 : 0)} % of one pixel`], "."); };
  s.input.addEventListener("input", () => { s.put(); go(); }); const on = (x, y) => { i = clamp(Math.floor((y - 6) / high), 0, ROWS.length - 1); go(); }; hover(p.svg, on, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, ROWS.length - 1); go(); }); go();
}

// a round tank in a pixel: the share it fills, and what the pixel then sends back
function mixed(box, alt) {
  const tools = make("div", box, "tools"), d = slider(tools, "The tank is", 2, 40, 0.5, 4.5, (v) => `${num(v, 1)} m wide`), q = slider(tools, "A pixel is", 1, 30, 1, 10, (v) => `${v} m wide`), PAD = 0.34, TANK = 0.1;
  const fills = (x, y, p, r) => { let n = 0; const m = 24; for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) if (Math.hypot(x + ((a + 0.5) / m) * p, y + ((b + 0.5) / m) * p) < r) n++; return n / m / m; };
  const p = plot(box, alt, (W) => { const H = Math.min(W * 0.62, 300), k = H / 60, w = q.value, r = d.value / 2; let s = ""; const g = (v) => { const c = Math.round(255 * clamp(v / 0.42, 0, 1) ** 0.7); return `rgb(${c},${c},${Math.round(0.94 * c)})`; }; const cells = Math.ceil(W / k / w / 2) + 1;
    for (let a = -cells; a < cells; a++) for (let b = -cells; b < cells; b++) { const x = (a - 0.5) * w, y = (b - 0.5) * w; if (Math.abs(y) > 30 + w || Math.abs(x) > W / k / 2 + w) continue; const u = fills(x, y, w, r); s += `<rect x="${(W / 2 + x * k).toFixed(1)}" y="${(H / 2 + y * k).toFixed(1)}" width="${(w * k + 0.6).toFixed(1)}" height="${(w * k + 0.6).toFixed(1)}" fill="${g(PAD * (1 - u) + TANK * u)}"/>`; }
    return [H, s + `<circle cx="${W / 2}" cy="${H / 2}" r="${r * k}" fill="none" stroke="var(--f1)" stroke-width="2.5"/>`]; }); p.svg.style.display = "block"; p.svg.style.overflow = "hidden"; key(box, [["f1", "the tank"]]); const out = quiet(box);
  const go = () => { p.redraw(); const u = fills(-q.value / 2, -q.value / 2, q.value, d.value / 2), v = PAD * (1 - u) + TANK * u; say(out, "The tank fills ", [pc(u, 0)], ` of its pixel, and the pixel sends back ${num(100 * v, 0)} % of the light. The pad round it sends back 34 %, and the tank 10 %.`); }; for (const e of [d, q]) e.input.addEventListener("input", () => { e.put(); go(); }); go();
}

const WAVES = [0.49, 0.56, 0.665, 0.842, 1.61, 2.19], HUES = { pad: ["f1", "pad"], tank: ["ink", "pixel with a tank"], ground: ["f3", "ground around"] };
function light(box, alt) { const show = D.lights, words = show.map((l) => l.where.replace(", Delaware Basin", " (Delaware)").replace(", Midland Basin", " (Midland)")); views(box, words, 0, show.map((l) => (h) => { const ks = Object.keys(HUES).filter((k) => l.of[k]); curves(h, `${alt}. Shown: ${l.where}`, { x: WAVES, first: 2, ticks: [[0.5, "0.5"], [1, "1"], [1.5, "1.5"], [2, "2"]], xlab: "wavelength, µm", ylab: "light sent back", y: [0, 0.72], rows: [0, 0.2, 0.4, 0.6].map((v) => [v, pc(v, 0)]), lines: () => ks.map((k) => ({ y: l.of[k], colour: HUES[k][0], dots: true })), keys: ks.map((k) => HUES[k]), tell: (i) => [`${l.where}, at ${WAVES[i]} µm: `, ...ks.flatMap((k, j) => [j ? ", " : "", HUES[k][1] + " ", [pc(l.of[k][i], 0)]]), "."] }); })); }

const FIGURES = { guide, coarse, sizes, mixed, light };
