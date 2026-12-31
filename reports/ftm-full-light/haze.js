// ---- tutorial 9.4: air and haze that scatter
const SKIES = ["city haze", "desert dust"], EX = DATA.examples, D = DATA;
const signedPpb = (v) => `${v > 0 ? "+" : ""}${num(v, 0)} ppb`;
const mix = (a, b, w) => a + (b - a) * w;
// a sky with `amount` times its haze, read between the skies that were computed
function skyOf(name, amount) {
  const R = D.skies[name]; let j = 0; while (j < R.length - 2 && R[j + 1].amount < amount) j++;
  const a = R[j], b = R[j + 1], w = (amount - a.amount) / (b.amount - a.amount), pick2 = (k) => (Array.isArray(a[k]) ? a[k].map((v, i) => mix(v, b[k][i], w)) : mix(a[k], b[k], w));
  return Object.fromEntries(["depth", "path", "way", "again", "air", "plume"].map((k) => [k, pick2(k)]));
}
const LG = D.grounds.map(lg), over = (ys, g) => between(LG, ys, lg(g));

// ---- photons
function photons(box, alt) {
  const tools = make("div", box, "tools"), P = D.photons; let show = 0, f;
  const landed = (t) => t.some(([, z]) => z < 1e-6), all = P.trail.filter((t) => t.length > 1), sets = [all, all.filter(landed), all.filter((t) => !landed(t))];
  const p = plot(box, alt, (W) => { const H = 260, half = 6; f = frame(W, H, [-half + 1, half + 1], [0, 4.8], { yticks: [0, 1, 2, 3, 4], left: 26, bottom: 34, xticks: [-4, -2, 0, 2, 4, 6].map((v) => [v, num(v, 0)]), x: "along the ground, km", y: "altitude, km" });
    let s = f.s + `<rect x="${f.L}" width="${W - f.L - f.R}" y="${f.Y(D.top)}" height="${f.Y(0) - f.Y(D.top)}" fill="var(--f1)" opacity="0.1"/><line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)" stroke-width="2"/>`;
    return [H, s + boxed("ph", f, W, H, sets[show].map((t) => line(path(t.map(([x]) => f.X(x)), t.map(([, z]) => f.Y(z))), landed(t) ? "f4" : "f1", 1.1, 'opacity="0.7"')).join(""))]; });
  key(box, [["f4", "touched the ground"], ["f1", "turned back in the dust"]]); const out = quiet(box);
  pick(tools, ["all of them", "touched the ground", "never did"], 0, (n) => { show = n; p.redraw(); say(out, [`${sets[1].length} of ${all.length}`], " photons reach the ground at least once. Of the light that goes straight up into the satellite, ", [pc(P.light[1] / P.light[0])], " never did, and its way through the air was ", [`${num(P.mean[1], 2)} times`], " the straight one. For the rest it was ", [`${num(P.mean[0], 2)} times`], "."); });
}

// ---- the sky, colour by colour
function colours(box, alt) {
  const X = D.nm, C = D.colours, inks = { "clear air": "f4", "city haze": "muted", "desert dust": "f1" }; let i = nearest(X, 2317), f; const path0 = (n) => C[n][2];
  const p = plot(box, alt, (W) => { const H = 290; f = frame(W, H, [lg(X[0]), lg(X.at(-1))], [-4, -0.5], { yticks: [], left: 48, xticks: [400, 550, 1000, 1600, 2300].map((v) => [lg(v), `${count(v)}`]), x: "wavelength, nm", y: "light from the sky itself, as a brightness of the ground" }); return [H, f.s + rules(f, W, [[-4, "0.01 %"], [-3, "0.1 %"], [-2, "1 %"], [-1, "10 %"]]) + boxed("co", f, W, H, Object.keys(inks).map((n) => line(path(X.map((v) => f.X(lg(v))), path0(n).map((v) => f.Y(lg(v)))), inks[n], 2.4)).join("")) + upright(f, H, f.X(lg(X[i])), "ink")]; });
  key(box, Object.entries(inks).map(([n, c]) => [c, n])); const out = quiet(box), v = (n) => pc(path0(n)[i], path0(n)[i] < 0.00095 ? 3 : path0(n)[i] < 0.0095 ? 2 : 1);
  const go = () => { p.redraw(); say(out, `At ${count(X[i])} nm clear air sends up as much light as a ground that reflects `, [v("clear air")], ". With city haze it's ", [v("city haze")], " and with desert dust ", [v("desert dust")], "."); };
  hover(p.svg, (x) => { i = nearest(X, 10 ** f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, X.length - 1); go(); }); go();
}

// ---- three ways into the satellite
function three(box, alt) {
  const tools = make("div", box, "tools"), g = slider(tools, "The ground reflects", lg(0.005), lg(0.7), 0.01, lg(0.08), (v) => pc(10 ** v, 10 ** v < 0.0995 ? 1 : 0)); let name = "desert dust";
  const p = plot(box, alt, (W) => { const H = 96, r = 10 ** g.value, s = skyOf(name, 1), once = r * s.way, more = once / (1 - r * s.again) - once, all = s.path + once + more; let x = 0; return [H, [[s.path, "f1"], [once, "f4"], [more, "f2"]].map(([v, c]) => { const w = (v / all) * W, m = `<rect x="${x.toFixed(1)}" y="18" width="${w.toFixed(1)}" height="42" fill="var(--${c})"/>` + (w > 44 ? text(x + w / 2, 78, pc(v / all), "middle", "ink") : ""); x += w; return m; }).join("") + text(0, 11, "all the light that reaches the satellite", "start")]; });
  key(box, [["f1", "from the haze, never touched the ground", "dot"], ["f4", "down, off the ground, up", "dot"], ["f2", "bounced between ground and haze first", "dot"]]); const out = quiet(box);
  const clear = D.skies["city haze"][0].way;
  const tell = () => { g.put(); p.redraw(); const r = 10 ** g.value, s = skyOf(name, 1), t = s.path + (r * s.way) / (1 - r * s.again); say(out, `A ground that reflects ${pc(r)} looks from above as if it reflected `, [pc(t / clear)], "."); };
  pick(tools, SKIES, 1, (n) => { name = SKIES[n]; tell(); }); g.input.oninput = tell; tell();
}

// ---- the methane that is misread
function misread(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "Haze, against a normal hazy day", 0, 2, 0.05, 1, (v) => `${num(v, 2)} times`); let name = "desert dust", i = nearest(D.grounds, 0.25), f, s;
  const p = plot(box, alt, (W) => { const H = 300; s = skyOf(name, a.value); f = frame(W, H, [LG[0], LG.at(-1)], [-150, 180], { yticks: [-150, -100, -50, 0, 50, 100, 150], left: 40, xticks: [0.01, 0.03, 0.1, 0.3, 0.6].map((v) => [lg(v), pc(v, 0)]), x: "how much the ground reflects", y: "methane, ppb" }); const px = LG.map(f.X); return [H, f.s + `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(0)}" y2="${f.Y(0)}" stroke="var(--ink)"/>` + boxed("mi", f, W, H, line(path(px, s.plume.map(f.Y)), "f3", 2.2) + line(path(px, s.air.map(f.Y)), "f1", 2.8)) + upright(f, H, px[i], "ink") + dot(px[i], f.Y(s.air[i]), "f1", 4.5)]; });
  key(box, [["f1", "methane that isn't there (or is missed)"], ["f3", `a real plume of ${num(D.clean[1], 0)} ppb, as it is read`]]); const out = quiet(box);
  const go = () => { a.put(); p.redraw(); say(out, `Over a ground that reflects ${pc(D.grounds[i])} the haze looks like `, [signedPpb(s.air[i])], " of methane, and the plume like ", [signedPpb(s.plume[i])], "."); };
  pick(tools, SKIES, 1, (n) => { name = SKIES[n]; go(); }); a.input.oninput = go;
  hover(p.svg, (x) => { i = nearest(LG, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, LG.length - 1); go(); }); go();
}

// ---- Madrid
function city(box, alt) {
  const tools = make("div", box, "tools"), B = unpack(D.city, Uint16Array), [nx, ny] = D.size, [row, col] = D.leak.source, sr = ny - 1 - row; let show = 3, leak = false, at = -1; const ground = (i) => clamp(B[i] / 65535, D.grounds[0], D.grounds.at(-1));
  // a steady plume that drifts to the right: rate / (wind × width) times a bell curve
  const gas = (i) => { const x = ((i % nx) - col + 0.5) * D.pixel, y = (Math.floor(i / nx) - sr) * D.pixel; if (!leak || x <= 0) return 0; const w = Math.hypot((D.grow[0] * x) / Math.sqrt(1 + D.grow[1] * x), D.pixel / 2); return (D.leak.rate / 3600 / D.leak.wind / Math.sqrt(2 * Math.PI) / w) * Math.exp(-(y * y) / (2 * w * w)) / D.per_ppb; };
  const states = [null, ["city haze", 0], ["city haze", 1], ["desert dust", 1]].map((s) => s && skyOf(...s)); let read = [], mid = 0;
  const work = () => { const s = states[show]; if (!s) return; read = Array.from({ length: nx * ny }, (_, i) => over(s.air, ground(i)) + (gas(i) * over(s.plume, ground(i))) / D.plume_ppb); const sorted = [...read].sort((x, y) => x - y); mid = sorted[sorted.length >> 1]; };
  const shade = (i) => { if (!show) return ["ink", 1 - ground(i) / 0.55]; const v = read[i] - mid; return [v > 0 ? "f1" : "f4", Math.abs(v) / 80]; };
  const paint = pixelMap(box, alt, nx, ny, shade, (i) => { at = i; tell(); }), hint = quiet(box), out = quiet(box);
  const tell = () => { if (at < 0) { const far = read.filter((v) => Math.abs(v - mid) > 25).length / read.length; show ? say(out, [pc(far, 0)], " of the pixels are more than 25 ppb away from the typical one.") : say(out, "Point at a pixel."); return; } const g = pc(B[at] / 65535, 0); show ? say(out, `This ground reflects ${g}. The reader finds `, [signedPpb(read[at])], ` too much or too little, `, [signedPpb(read[at] - mid)], " against the typical pixel.") : say(out, "This ground reflects ", [g], "."); };
  const go = () => { work(); paint(); show ? say(hint, "Orange: more methane than in the typical pixel, up to 80 ppb. Blue: less.") : say(hint, "How bright the ground is near 2.2 µm, black for none, white for more than half."); tell(); };
  pick(tools, ["the ground", "clean air", "city haze", "desert dust"], 3, (n) => { show = n; at = -1; go(); });
  const b = button(make("div", box, "tools"), `Open a leak of ${count(D.leak.rate)} kg an hour`, () => { leak = !leak; b.setAttribute("aria-pressed", leak); go(); }); go();
}

const FIGURES = { photons, colours, three, misread, city };
