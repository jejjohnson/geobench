// ---- tutorial 14.3: a city that is made up
const [NX, NY] = D.size, WIN = D.nm.map((v, i) => i).filter((i) => D.nm[i] > 2000), WX = WIN.map((i) => D.nm[i]), NMT = [2100, 2200, 2300].map((v) => [v, count(v)]);

// ---- one pixel
function build(box, alt) {
  const tools = make("div", box, "tools"); let who = 1, step = 3;
  const light = (q, s) => WIN.map((i) => Math.exp(D.sun[i] + (s > 1 ? q.surface[i] : 0) + (s > 2 ? q.air[i] : 0)));
  const p = plot(box, alt, (W) => { const q = D.pixel[who], H = 290, y = light(q, step), real = WIN.map((i) => Math.exp(q.real[i])), top = Math.max(...y, ...real) * 1.08, s = [0.5, 1, 2, 5, 10, 20].find((v) => top / v < 7), f = frame(W, H, [WX[0], WX.at(-1)], [0, top], { yticks: range(0, Math.floor(top / s) * s, s), digits: s < 1 ? 1 : 0, left: 32, xticks: NMT, x: "wavelength, nm", y: "light, mW m⁻² nm⁻¹ sr⁻¹" }), px = WX.map(f.X), cut = f.X(2192); return [H, f.s + `<rect x="${f.L}" y="${f.T}" width="${(cut - f.L).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--f4)" opacity="0.08"/>` + (step > 2 ? line(path(px, real.map(f.Y)), "ink", 2) : "") + line(path(px, y.map(f.Y)), "f3", 2.6)]; });
  key(box, [["f3", "made up"], ["ink", "what the camera saw"], ["f4", "the bands that are fitted", "band"]]); const out = quiet(box);
  const go = () => { p.redraw(); const q = D.pixel[who], e = (part) => { const k = WIN.filter((i) => part[i]); return Math.sqrt(k.reduce((t, i) => t + (q.surface[i] + q.air[i] + D.sun[i] - q.real[i]) ** 2, 0) / k.length); }; step === 3 ? say(out, "In the bands that were fitted the copy is off by ", [pc(e(D.know))], ". In the bands of methane, which it hasn't seen, by ", [pc(e(D.feels))], ".") : say(out, step === 1 ? "The Sun, on a ground that reflects everything, with no air above it." : "Now the ground takes its share, most of it in some bands and less in others."); };
  pick(tools, ["a dark pixel", "a typical one", "a bright one"], 1, (n) => { who = n; go(); });
  pick(make("div", box, "tools"), ["the Sun", "times the ground", "times the air"], 2, (n) => { step = n + 1; go(); });
}

// ---- the city and its copies
function pictures(box, alt) {
  const tools = make("div", box, "tools"), P = D.pictures.map(photo); let show = 0; const words = ["the real city", ...D.names];
  const m = scene(box, alt, NX, NY, (i, c) => { const q = P[show](i); return q[0] + q[1] + q[2] ? q : c.out; }, () => {}), out = quiet(box);
  const told = ["Light at 1,600, 2,100 and 2,250 nm, as red, green and blue. The west is left out, because a landfill's gas lies over it.", "Each pixel is as bright as the real one, with a surface drawn from the library. The city is still there, but it glitters.", "Now each pixel gets the mix of surfaces that fits its free bands.", "And the camera's errors, a number for each band and detector column.", "And noise.", "And what the library can't say, drawn at random with the right size and shape."];
  pick(tools, words, 0, (n) => { show = n; m.go(); say(out, told[n]); });
}

// ---- the judges, and a reader of methane
function judge(box, alt) {
  const tools = make("div", box, "tools"), L = D.names, gas = (n) => D.faked[n].sd, top = 1.15 * Math.max(...L.map(gas), gas("real")), named = (n, i) => (n === "any surface" ? "any surface, under the light model" : (i > 1 ? "+ " : "") + n); let who = "trees";
  const p = plot(box, alt, (W) => {
    if (who === "gas") { const R = ["real", ...L], X = (v) => (v / top) * (W - 60); return [40 * R.length + 16, R.map((n, i) => { const y = 14 + 40 * i; return text(0, y + 9, i ? named(n, i - 1) : "the real city", "start", "ink") + `<rect x="0" y="${y + 14}" width="${Math.max(X(gas(n)), 1).toFixed(1)}" height="12" fill="var(--${i ? "f3" : "ink"})"/>` + text(X(gas(n)) + 5, y + 25, count(gas(n)), "start", "ink"); }).join("")]; }
    const H = 40 * L.length + 40, X = (v) => ((v - 0.45) / 0.55) * (W - 60);
    return [H, `<line x1="${X(0.5)}" x2="${X(0.5)}" y1="14" y2="${H - 22}" stroke="var(--ink)" stroke-dasharray="4 3"/>` + text(X(0.5), H - 6, "a coin", "middle") + text(X(1), H - 6, "always right", "middle") + L.map((n, i) => { const v = D.judge[n][who], y = 14 + 40 * i; return text(X(0.5) + 6, y + 9, named(n, i), "start", "ink") + `<rect x="${X(0.5)}" y="${y + 14}" width="${Math.max(X(v) - X(0.5), 1).toFixed(1)}" height="12" fill="var(--f1)"/>` + text(X(v) + 5, y + 25, pc(v, 0), "start", "ink"); }).join("")];
  }), out = quiet(box);
  choose(tools, [["trees", "boosted trees"], ["gaussians", "two Gaussians"], ["gas", "a reader of methane"]], "trees", (k) => { who = k; p.redraw(); if (k === "gas") return say(out, "False gas in a pixel, ppm·m. In the real city a reader sees ", [gasWords(gas("real"))], ", and in the last copy ", [gasWords(gas(L.at(-1)))], "."); say(out, "Shown a real pixel and the last copy of one, the judge picks the right one in ", [pc(D.judge[L.at(-1)][k], 0)], " of the pairs. A coin is right in half of them."); })();
}

// ---- the error of each band
function camera(box, alt) {
  let i = nearest(WX, 2300), f; const C = WIN.map((k) => 100 * D.band[k]), A = WIN.map((k) => 100 * D.away[k]), B = WIN.map((k) => 100 * D.without[k]);
  const p = plot(box, alt, (W) => { const H = 270; f = frame(W, H, [WX[0], WX.at(-1)], [-5, 15], { yticks: [-5, 0, 5, 10, 15], left: 32, xticks: NMT, x: "wavelength, nm", y: "real light minus made-up light, %" }); const px = WX.map(f.X); return [H, f.s + zero(f, W) + boxed("ca", f, W, H, line(path(px, B.map(f.Y)), "muted", 1.8, 'stroke-dasharray="5 4"') + line(path(px, A.map(f.Y)), "f4", 2.2) + line(path(px, C.map(f.Y)), "f1", 2.6)) + upright(f, H, px[i], "ink")]; });
  key(box, [["f1", "Buenos Aires, March"], ["f4", "Flevoland, April"], ["muted", "Buenos Aires, if water took nothing between its lines"]]); const out = quiet(box), sg = (v) => `${v > 0 ? "+" : ""}${num(v, 1)} %`;
  const go = () => { p.redraw(); say(out, `At ${count(WX[i])} nm: `, [sg(C[i])], " over the city and ", [sg(A[i])], " over the fields, half a world away."); };
  hover(p.svg, (x) => { i = nearest(WX, f.back(x)); go(); }, () => {}); arrows(p.svg, (d) => { i = clamp(i + d, 0, WX.length - 1); go(); }); go();
}

// ---- the wrong Sun, the wrong water
function wrong(box, alt) {
  const tools = make("div", box, "tools"), K = Object.keys(D.wrong), X = D.nm.filter((_, i) => D.feels[i]); let k = K[1];
  const p = plot(box, alt, (W) => { const y = D.wrong[k].change.map((v) => 100 * v), lo = Math.min(-2, ...y) * 1.1, hi = Math.max(2, ...y) * 1.1, s = [1, 2, 5, 10, 20, 50].find((v) => (hi - lo) / v < 7), H = 240, f = frame(W, H, [X[0], X.at(-1)], [lo, hi], { yticks: range(Math.ceil(lo / s) * s, Math.floor(hi / s) * s, s), left: 34, xticks: [2200, 2250, 2300, 2350].map((v) => [v, count(v)]), x: "wavelength, nm", y: "change of the made-up light, %" }); return [H, f.s + zero(f, W) + line(path(X.map(f.X), y.map(f.Y)), "f1", 2.6)]; }), out = quiet(box);
  choose(tools, K.map((n) => [n, n]), K[1], (n) => { k = n; p.redraw(); say(out, "The largest change is ", [pc(D.wrong[n].most)], ", and the mean change ", [pc(Math.abs(D.wrong[n].mean))], "."); })();
}

const FIGURES = { build, pictures, judge, camera, wrong };
