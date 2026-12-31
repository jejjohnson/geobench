// ---- tutorial 8.3: the way of the light
const HERE = DATA.present, rad = Math.PI / 180, sec = (d) => 1 / Math.cos(d * rad), ofBand = (s) => between(DATA.slant, DATA.curve, s);
const dark = (a, extra, there) => 1 - ofBand(a * (there + extra)) / ofBand(a * there);

// ---- down from the Sun and up to the satellite
function path_(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "The Sun, from straight up", 0, 75, 1, 35, (v) => `${v}°`), V = slider(tools, "The satellite, from straight up", 0, 60, 1, 0, (v) => `${v}°`);
  const p = plot(box, alt, (W) => {
    const H = 178, g = H - 34, h = 54, top = g - h, x0 = W * 0.62, arrow = (a, b, c, d, col) => { const l = Math.hypot(c - a, d - b), u = (c - a) / l, w = (d - b) / l; return `<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="var(--${col})" stroke-width="3"/><path d="M${c},${d}L${c - 10 * u + 5 * w},${d - 10 * w - 5 * u}L${c - 10 * u - 5 * w},${d - 10 * w + 5 * u}Z" fill="var(--${col})"/>`; };
    const end = (deg, side) => { const dx = side * h * Math.tan(deg * rad), full = h * sec(deg) + 34, lim = Math.min(full, ((side < 0 ? x0 : W - x0) - 14) / Math.max(Math.sin(deg * rad), 1e-6)); return [x0 + side * lim * Math.sin(deg * rad), g - lim * Math.cos(deg * rad), dx]; };
    const [sx, sy] = end(S.value, -1), [vx, vy] = end(V.value, 1);
    return [H, `<rect x="0" y="${top}" width="${W}" height="${h}" fill="var(--f4)" opacity="0.14"/><line x1="0" x2="${W}" y1="${g}" y2="${g}" stroke="var(--ink)" stroke-width="2"/><line x1="${x0}" x2="${x0}" y1="${top}" y2="${g}" stroke="var(--rule)" stroke-dasharray="4 4"/>` + arrow(sx, sy, x0 - 2, g - 3, "f1") + arrow(x0 + 2, g - 3, vx, vy, "f2") + `<circle cx="${clamp(sx, 12, W - 12)}" cy="${sy - 8}" r="9" fill="var(--f1)"/><rect x="${clamp(vx, 14, W - 14) - 10}" y="${vy - 13}" width="20" height="9" fill="var(--f2)"/>` + text(6, g - 7, "the air, as one slab", "start") + text(6, g + 18, "the ground", "start") + text(W - 6, g + 18, `A = ${num(sec(S.value) + sec(V.value), 2)}`, "end")];
  });
  key(box, [["f1", "down from the Sun"], ["f2", "up to the satellite"]]); const out = quiet(box);
  const go = () => { S.put(); V.put(); p.redraw(); const a = sec(S.value) + sec(V.value); say(out, `Down it's ${num(sec(S.value), 2)} slabs and up ${num(sec(V.value), 2)}, so `, [`A = ${num(a, 2)}`], `. The light meets `, [`${num(1000 * a * HERE, 0)} g`], " of methane per m², and the band keeps ", [pc(ofBand(a * HERE))], "."); };
  S.input.oninput = V.input.oninput = go; go();
}

// ---- the air mass through the year
function year(box, alt) {
  const tools = make("div", box, "tools"), P = Object.keys(DATA.year), V = slider(tools, "The satellite, from straight up", 0, 60, 1, 0, (v) => `${v}°`), top = 8, D = DATA.year.here.map((_, i) => i), most = 80, months = ["Jan", "Apr", "Jul", "Oct"].map((w, i) => [[0, 90, 181, 273][i], w]); let of = 0, i = 171, f;
  const mass = (z) => (z > most ? NaN : sec(z) + sec(V.value)), curve = (n) => { let d = "", on = false; D.forEach((k) => { const m = mass(DATA.year[P[n]][k]); if (m <= top) { d += `${on ? "L" : "M"}${f.X(k).toFixed(1)},${f.Y(m).toFixed(1)}`; on = true; } else on = false; }); return d; };
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [0, D.length - 1], [2, top], { yticks: [2, 3, 4, 5, 6, 7, 8], left: 26, xticks: months, x: "day of the year", y: "air mass A" }); const m = mass(DATA.year[P[of]][i]); return [H, f.s + P.map((_, n) => (n === of ? "" : line(curve(n), "muted", 1.1))).join("") + line(curve(of), "f4", 2.8) + upright(f, H, f.X(i), "ink") + (m <= top ? dot(f.X(i), f.Y(m), "f4", 5) : "")]; });
  const out = quiet(box), date = (k) => new Date(Date.UTC(DATA.first, 0, 1 + k)).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" });
  const go = () => { V.put(); p.redraw(); const z = DATA.year[P[of]][i], a = mass(z); if (a) say(out, `On ${date(i)} the Sun is ${num(z, 0)}° from straight up, so `, [`A = ${num(a, 2)}`], ". A plume of ", `${count(DATA.plume)} ppm·m darkens the band by `, [pc(dark(a, DATA.plume * DATA.ppm_m, HERE), 2)], "."); else say(out, `On ${date(i)} the Sun is ${z > 90 ? "below the horizon" : `${num(z, 0)}° from straight up, which is too low for a flat slab`}.`); };
  pick(tools, DATA.places, 0, (n) => { of = n; go(); }); V.input.oninput = go;
  hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, D.length - 1); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + 7 * d, 0, D.length - 1); go(); }); go();
}

// ---- the same plume with and without the methane that is in the air anyway
function there(box, alt) {
  const tools = make("div", box, "tools"), T = slider(tools, "Methane in the air", 0, 2, 0.05, 1, (v) => `${num(v, 2)} × today's`), z = range(0, 70, 1), extra = DATA.plume * DATA.ppm_m; let i = 35, f;
  const p = plot(box, alt, (W) => { const H = 270, b = z.map((s) => dark(sec(s) + 1, extra, T.value * HERE)); f = frame(W, H, [0, 70], [0, 0.04], { yticks: [], left: 38, xticks: [0, 15, 30, 45, 60].map((v) => [v, `${v}°`]), x: "the Sun, from straight up", y: "how much the plume darkens the band" }); const px = z.map(f.X); return [H, f.s + rules(f, W, [0, 0.01, 0.02, 0.03, 0.04].map((v) => [v, pc(v, 0)])) + line(path(px, z.map((s) => f.Y(dark(sec(s) + 1, extra, 0)))), "f1", 2, 'stroke-dasharray="5 4"') + line(path(px, b.map(f.Y)), "f4", 2.8) + upright(f, H, px[i], "ink") + dot(px[i], f.Y(b[i]), "f4", 5)]; });
  key(box, [["f4", "in the air that is there"], ["f1", "in air without methane (dashed)"]]); const out = quiet(box);
  const go = () => { T.put(); p.redraw(); const a = sec(z[i]) + 1, b = dark(a, extra, T.value * HERE), e = dark(a, extra, 0); say(out, `With the Sun at ${z[i]}° the plume of ${count(DATA.plume)} ppm·m darkens the band by `, [pc(b, 2)], ". In empty air it would be ", [pc(e, 2)], `, ${num(e / b, 2)} times as much.`); };
  T.input.oninput = go; hover(p.svg, (x) => { i = clamp(Math.round(f.back(x)), 0, 70); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, 70); go(); }); go();
}

// ---- one plume, crossed twice, at two places
function twice(box, alt) {
  const tools = make("div", box, "tools"), S = slider(tools, "The Sun, from straight up", 0, 70, 1, 45, (v) => `${v}°`), Z = slider(tools, "The plume is", 5, 300, 5, 100, (v) => `${v} m up`);
  const p = plot(box, alt, (W) => {
    const H = 230, g = H - 36, k = (g - 30) / 320, x0 = W * 0.66, h = Z.value * k, y = g - h, back = Z.value * Math.tan(S.value * rad), xs = x0 - back * k, up = 26, X = x0 + (y - up) * Math.tan(S.value * rad), far = Math.min(X, W - 8), yy = y - (far - x0) / Math.max(Math.tan(S.value * rad), 1e-9), sun = S.value ? [far, Math.max(yy, up)] : [x0, up];
    let s = `<line x1="0" x2="${W}" y1="${g}" y2="${g}" stroke="var(--ink)" stroke-width="2"/>`; const pix = DATA.pixel * k; for (let q = x0 % pix; q < W; q += pix) s += `<line x1="${q}" x2="${q}" y1="${g}" y2="${g + 5}" stroke="var(--muted)"/>`;
    s += `<line x1="${sun[0]}" y1="${sun[1]}" x2="${Math.max(xs, -400)}" y2="${g}" stroke="var(--f1)" stroke-width="2.4"/><line x1="${xs}" y1="${g}" x2="${xs}" y2="${up}" stroke="var(--f1)" stroke-width="1.2" stroke-dasharray="4 4"/><line x1="${x0}" y1="${g}" x2="${x0}" y2="${up}" stroke="var(--f2)" stroke-width="2.4"/><ellipse cx="${x0}" cy="${y}" rx="20" ry="9" fill="var(--f4)" opacity="0.75"/>`;
    if (xs > -10) s += `<rect x="${xs - 20}" y="${g - 3}" width="40" height="6" fill="var(--f1)"/>`; s += `<rect x="${x0 - 20}" y="${g - 3}" width="40" height="6" fill="var(--f2)" opacity="0.85"/>`;
    return [H, s + text(6, g + 22, `the ground, in pixels of ${DATA.pixel} m`, "start")];
  });
  key(box, [["f1", "crossed on the way down"], ["f2", "crossed on the way up"], ["f4", "the plume"]]); const out = quiet(box);
  const go = () => { S.put(); Z.put(); p.redraw(); const d = Z.value * Math.tan(S.value * rad); say(out, "The two dark places are ", [`${num(d, 0)} m`], " apart, which is ", [`${num(d / DATA.pixel, 1)} pixels`], "."); };
  S.input.oninput = Z.input.oninput = go; go();
}

// ---- the plume that is read, with its two shadows, from above
function shadows(box, alt) {
  const tools = make("div", box, "tools"), M = Object.fromEntries(Object.entries(DATA.maps).map(([n, v]) => [n, unpack(v, Uint16Array)])), [nx, ny] = DATA.size, H = DATA.heights, S = DATA.suns; let h = 1, s = 2;
  const now = () => M[s < 0 ? `h${H[h]}_true` : `h${H[h]}_s${S[s]}`], ppm = (i) => (now()[i] / 65535) * DATA.most, shade = (i) => ["f4", ppm(i) < 15 ? 0 : Math.sqrt(ppm(i) / 2500)];
  let at = -1; const go = pixelMap(box, alt, nx, ny, shade, (i) => { at = i; tell(); }), out = quiet(box);
  const tell = () => { if (at >= 0 && ppm(at) > 1) return say(out, "This pixel reads ", [`${about(ppm(at))} ppm·m`], "."); if (s < 0) return say(out, "The gas that is there. The wind blows up the picture."); const r = DATA.rows.find((q) => q.height === H[h] && q.sun === S[s]); say(out, "The whole plume reads ", [`${num(100 * (1 + r.mass), 1)} %`], " of its gas, the richest pixel ", [`${num(100 * (1 + r.top), 0)} %`], " of what the richest pixel holds, and ", [String(r.area)], ` pixels are above ${count(DATA.seen)} ppm·m (it should be ${r.true_area}).`); };
  const draw = () => { at = -1; go(); tell(); };
  pick(tools, H.map((v) => `released at ${v} m`), h, (n) => { h = n; draw(); }); pick(tools, ["the truth", ...S.map((v) => `Sun at ${v}°`)], s + 1, (n) => { s = n - 1; draw(); }); draw();
}

const FIGURES = { path: path_, year, there, twice, shadows };
