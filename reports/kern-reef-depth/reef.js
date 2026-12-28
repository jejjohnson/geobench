// ---- page 9.3: a small network in front of a kernel
const average = (v) => v.reduce((a, b) => a + b, 0) / v.length, DEEP = 14, STOPS = [[250, 226, 160], [120, 200, 160], [38, 130, 165], [28, 52, 110]];
const sea = (t) => { const q = clamp(t, 0, 1) * 3, i = Math.min(2, Math.floor(q)); return mix(STOPS[i], STOPS[i + 1], q - i); };   // sand to dark blue
const DEPTH = Array.from(unpack(DATA.depth, Int16Array), (v) => v / 1000), LIGHT = Array.from(unpack(DATA.light, Int16Array), (v) => v / 100);   // m, %
const NAMES = { lengths: ["colours, four lengths", "f4"], network: ["colours, a network", "f1"], log_lengths: ["logarithms, four lengths", "f3"], log_network: ["logarithms, a network", "f2"], seen: ["a network, no hidden squares", "ink"], line: ["logarithms, a straight line", "muted"] };
const spots = (f, xs, ys) => xs.map((x, i) => `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(ys[i]).toFixed(1)}" r="3" fill="rgb(${sea(DEPTH[i] / DEEP)})" stroke="var(--muted)" stroke-width="0.4"/>`).join("");
const legend = (parent) => scale(parent, "0 m", `${DEEP} m deep`, sea);

function water(parent, alt) {
  const [HIGH, WIDE] = DATA.shape, M = Object.fromEntries(Object.entries(DATA.maps).map(([k, v]) => [k, unpack(v, Uint8Array)])), two = halves(parent, ["Sentinel-2, 26 January 2020", "Depth"]);
  two[0].parentNode.style.gap = "0.8rem"; const im = make("img", two[0]); im.src = `data:image/jpeg;base64,${DATA.photo}`; im.alt = "The sea off Key Largo in natural colours"; im.style.cssText = "width:100%;display:block";
  const c = make("canvas", two[1]); c.width = WIDE; c.height = HIGH; c.setAttribute("role", "img"); c.setAttribute("aria-label", alt); c.style.cssText = "width:100%;display:block;image-rendering:pixelated"; legend(two[1]);
  const tools = make("div", parent, "tools"), out = quiet(parent); let id = "survey";
  const draw = () => { const g = c.getContext("2d"), m = g.createImageData(WIDE, HIGH), none = mix(rgb("paper"), rgb("muted"), 0.15), V = M[id]; for (let i = 0; i < V.length; i++) m.data.set([...(V[i] ? sea((V[i] - 1) / 10 / DEEP) : none), 255], 4 * i); g.putImageData(m, 0, 0); };
  onTheme(draw);
  choose(tools, [["survey", "Surveyed"], ["lengths", "Colours, four lengths"], ["network", "Colours, a network"], ["log_lengths", "Logarithms, four lengths"]], id, (a) => { id = a; draw(); let s = 0, n = 0; M[a].forEach((v, i) => { if (v) { s += ((v - M.survey[i]) / 10) ** 2; n++; } }); say(out, ...(a === "survey" ? ["The depth that NOAA surveyed, in cells of 120 m. Grey: land, the bay in the west, and water of more than 25 m or less than half a metre."] : ["From the colours of the image and 300 soundings. Error over the whole map: ", [`${num(Math.sqrt(s / n), 2)} m`], "."])); })();
}

// ---- what the kernel sees
function sees(parent, alt) {
  const V = DATA.sees.map((v) => Array.from(unpack(v, Int16Array), (q) => q / 1000)), two = halves(parent, ["The image: blue and green", "The network: two numbers"]); let k = V.length - 1;
  const column = (v, j, n) => range(0, v.length / n - 1, 1).map((i) => v[n * i + j]), blue = column(LIGHT, 1, 4), green = column(LIGHT, 2, 4), top = (v) => Math.max(...v);
  plot(two[0], "Green against blue reflectance of 300 cells, coloured by depth. Shallow and deep cells overlap", (W) => { const f = frame(W, 300, [0, top(blue) * 1.03], [0, top(green) * 1.03], { left: 26, yticks: [5, 10, 15, 20], xticks: [5, 10, 15, 20].filter((v) => v < top(blue)).map((v) => [v, `${v}`]), x: "blue, % of the light", y: "green, %" }); return [300, f.s + spots(f, blue, green)]; });
  const p = plot(two[1], alt, (W) => { const x = column(V[k], 0, 2), y = column(V[k], 1, 2), mid = (v) => (top(v) - top(v.map((q) => -q))) / 2, inner = [W - 32, 248], unit = Math.min(inner[0] / (top(x) + top(x.map((q) => -q))), inner[1] / (top(y) + top(y.map((q) => -q)))) * 0.94, hx = inner[0] / unit / 2, hy = inner[1] / unit / 2, f = frame(W, 300, [mid(x) - hx, mid(x) + hx], [mid(y) - hy, mid(y) + hy], { left: 26, yticks: [], xticks: [], x: "first number", y: "second number" });
    return [300, f.s + spots(f, x, y) + `<line x1="34" x2="${34 + unit}" y1="258" y2="258" stroke="var(--ink)" stroke-width="3"/>` + text(34, 250, "one length", "start")]; });
  legend(parent); const s = slider(parent, "Steps of training", 0, V.length - 1, 1, k, (v) => count(DATA.steps[v])), out = quiet(parent);
  const go = () => { k = s.value; p.redraw(); say(out, "Error in the hidden squares: ", [`${num(DATA.curves.network[k][1], 2)} m`], ". The bar is one length of the kernel: points that are closer are alike."); };
  s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- two trainings
function seen(parent, alt) {
  const two = halves(parent, ["Hide squares in training", "Look only at the known soundings"]), S = DATA.steps, X0 = S.map((_, i) => i);
  ["network", "seen"].forEach((way, j) => plot(two[j], alt, (W) => { const f = frame(W, 250, [-0.15, S.length - 0.85], [0, 2.6], { left: 28, yticks: [0, 0.5, 1, 1.5, 2, 2.5], digits: 1, xticks: S.map((v, i) => [i, count(v)]), x: "steps", y: "error, m" }), C = DATA.curves[way]; return [250, f.s + [1, 0].map((q) => line(path(X0.map(f.X), C.map((v) => f.Y(v[q]))), q ? "f1" : "muted", 2.4) + C.map((v, i) => dot(f.X(i), f.Y(v[q]), q ? "f1" : "muted", 3)).join("")).join("") + text(f.X(S.length - 1) - 2, f.Y(C.at(-1)[1]) - 9, num(C.at(-1)[1], 2), "end") + text(f.X(S.length - 1) - 2, f.Y(C.at(-1)[0]) + 16, num(C.at(-1)[0], 2), "end")]; }));
  key(parent, [["f1", "error in squares that nobody saw"], ["muted", "error at the 300 soundings"]]);
}

// ---- how many samples
function samples(parent, alt) {
  const tools = make("div", parent, "tools"); let id = "network"; const N = DATA.counts, X0 = N.map((_, i) => i), M = (k) => DATA.errors[k].map(average);
  const p = plot(parent, alt, (W0) => { const W = Math.min(W0, 620), f = frame(W, 300, [-0.2, N.length - 0.8], [0.4, 1.85], { left: 34, yticks: [0.5, 1, 1.5], digits: 1, xticks: N.map((v, i) => [i, count(v)]), x: "soundings that we learn from", y: "error, m" }), c = NAMES[id][1];
    const base = ["line", "lengths", "log_lengths"].filter((k) => k !== id).map((k) => line(path(X0.map(f.X), M(k).map(f.Y)), NAMES[k][1], 1.6, 'stroke-dasharray="5 4"')).join("");
    return [300, f.s + inside(f, W, 300, base + range(0, DATA.errors[id][0].length - 1, 1).map((j) => `<g opacity="0.35">${line(path(X0.map(f.X), DATA.errors[id].map((v) => f.Y(v[j]))), c, 1.2)}</g>`).join("") + line(path(X0.map(f.X), M(id).map(f.Y)), c, 4))]; });
  key(parent, [["muted", "dashed: a straight line"], ["f4", "dashed: colours, four lengths"], ["f3", "dashed: logarithms, four lengths"]]); const out = quiet(parent);
  choose(tools, ["lengths", "network", "log_lengths", "log_network", "seen"].map((k) => [k, NAMES[k][0][0].toUpperCase() + NAMES[k][0].slice(1)]), id, (a) => { id = a; p.redraw(); const m = M(a); say(out, "Thick: the mean of ten draws. ", ...N.flatMap((n, i) => [i ? ", " : "", [`${num(m[i], 2)} m`], ` with ${count(n)}`]), "."); })();
}

const FIGURES = { water, sees, seen, samples };
