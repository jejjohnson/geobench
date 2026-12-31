// ---- the island: two pictures, and masks of 0 to 3, on cells of 40 m
const [HIGH, WIDE] = DATA.shape, four = (s, n) => { const b = unpack(s, Uint8Array); return Uint8Array.from({ length: n }, (_, i) => (b[i >> 2] >> (2 * (i & 3))) & 3); };
const LAND = four(DATA.land, HIGH * WIDE), LAVA = four(DATA.lava, HIGH * WIDE), PLACE = []; LAND.forEach((v, i) => v && PLACE.push(i));
const photo = (k) => `data:image/jpeg;base64,${DATA[k]}`, percent = (v) => `${num(100 * v, 0)} %`;
const WAYS = { "after alone": "After alone", difference: "Difference", line: "Line", prediction: "Kernel prediction", "normal pair": "Pair, normal", "pair score": "Pair, kernel", "real or shuffled": "Real or shuffled" };
// a picture of the cells where `on` is true, in one colour
function paint(on, [r, g, b, a]) { const c = document.createElement("canvas"); c.width = WIDE; c.height = HIGH; const x = c.getContext("2d"), m = x.createImageData(WIDE, HIGH); for (let i = 0; i < HIGH * WIDE; i++) if (on(i)) m.data.set([r, g, b, a], 4 * i); x.putImageData(m, 0, 0); return c.toDataURL(); }
const EDGE = () => paint((i) => LAVA[i] && [1, -1, WIDE, -WIDE].some((d) => !LAVA[i + d]), [255, 255, 255, 255]);
const show = (href, x, y, w, h, more = "") => `<image href="${href}" x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" preserveAspectRatio="none" style="image-rendering:pixelated" ${more}/>`;
const bar = (x, y, w) => { const km = (w / WIDE) * 25 * 2; return `<rect x="${(x + 10).toFixed(1)}" y="${(y - 16).toFixed(1)}" width="${km.toFixed(1)}" height="3" fill="#fff"/><text x="${(x + 10).toFixed(1)}" y="${(y - 21).toFixed(1)}" style="fill:#fff">2 km</text>`; };

function views(box, alt) {
  const edge = EDGE(); let on = false;
  const p = plot(box, alt, (W) => { const w = Math.min((W - 8) / 2, 330), h = (w * HIGH) / WIDE, L = (W - 2 * w - 8) / 2; return [h + 20, ["before", "after"].map((k, j) => { const x = L + j * (w + 8); return text(x, 12, ["21 August 2021", "18 April 2022"][j], "start") + show(photo(k), x, 18, w, h) + (on ? show(edge, x, 18, w, h) : "") + bar(x, 18 + h, w); }).join("")]; });
  const tools = make("div", box, "tools"); button(tools, "Outline of the new lava", () => { on = !on; p.redraw(); });
}

// ---- pairs of pixels: a vegetation index before and after
function pairs(box, alt) {
  const read = (k) => { const v = Array.from(unpack(DATA.pairs[k], Int16Array), (q) => (q / 1e4) ** 2), green = (r, n) => (n - r) / (n + r); return range(0, v.length / 10 - 1, 1).map((i) => [green(v[10 * i + 1], v[10 * i + 2]), green(v[10 * i + 6], v[10 * i + 7])]); };
  const REAL = read("rest").slice(0, 1000), FALSE = read("planted"), tools = make("div", box, "tools"); let id = "real";
  const spots = (f, P, colour) => P.map(([a, b]) => `<circle cx="${f.X(clamp(a, 0, 1)).toFixed(1)}" cy="${f.Y(clamp(b, 0, 1)).toFixed(1)}" r="2.4" fill="var(--${colour})" fill-opacity="0.5"/>`).join("");
  // how often each value comes, along the two axes
  const side = (f, P, colour) => [0, 1].map((k) => { const n = Array(25).fill(0); P.forEach((q) => n[clamp(Math.floor(q[k] * 25), 0, 24)]++); const xs = n.map((_, i) => (i + 0.5) / 25), tall = (c) => (260 * c) / P.length; return k ? line(path(n.map((c) => f.X(1) - 2 - tall(c)), xs.map(f.Y)), colour, 1.8) : line(path(xs.map(f.X), n.map((c) => f.Y(1) + 2 + tall(c))), colour, 1.8); }).join("");
  const p = plot(box, alt, (W0) => { const W = Math.min(W0, 480), f = frame(W, 420, [0, 1], [0, 1], { yticks: [0, 0.2, 0.4, 0.6, 0.8, 1], digits: 1, xticks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => [v, num(v, 1)]), x: "vegetation index before", y: "vegetation index after" }); return [420, f.s + line(path([f.X(0), f.X(1)], [f.Y(0), f.Y(1)]), "muted", 1.2, 'stroke-dasharray="4 3"') + (id !== "planted" ? spots(f, REAL, "f1") : "") + (id !== "real" ? spots(f, FALSE, "f4") : "") + (id !== "planted" ? side(f, REAL, "f1") : "") + (id !== "real" ? side(f, FALSE, "f4") : "")]; });
  key(box, [["f1", "real pairs", "dot"], ["f4", "planted changes", "dot"]]); const out = quiet(box);
  choose(tools, [["real", "Real pairs"], ["planted", "Planted changes"], ["both", "Both"]], id, (a) => { id = a; p.redraw(); say(out, a === "real" ? `${percent(REAL.filter(([u, v]) => v > u).length / REAL.length)} of the places are greener in April than in August. They lie above the dashed line.` : a === "planted" ? "The after of each point comes from another place. The pairs are all over the picture." : "The lines at the top and at the right show how often each value comes. They are nearly the same for both."); })();
}

// ---- how many are found, ten draws
function found(box, alt) {
  const SETS = { planted: ["Planted changes", DATA.planted], lava: ["The lava", DATA.found.all], clean: ["The lava, learned without it", DATA.found.clean] }, tools = make("div", box, "tools"), KEYS = Object.keys(WAYS); let id = "planted", at = 1;
  const mean = (k) => { const v = SETS[id][1][k].map((d) => d[at]); return v.reduce((a, b) => a + b) / v.length; };
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [0, 1], [-0.5, KEYS.length - 0.5], { left: 128, yticks: [], xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, percent(v)]), x: "share found", y: " " }); return [300, f.s + plumb(f.X(at ? 0.05 : 0.01), f.Y(KEYS.length - 0.5), f.Y(-0.5), "muted") + KEYS.map((k, i) => { const y = f.Y(KEYS.length - 1 - i); return text(f.L - 8, y + 4, WAYS[k], "end") + SETS[id][1][k].map((d) => dot(f.X(d[at]), y, "muted", 3)).join("") + dot(f.X(mean(k)), y, k === "real or shuffled" || k.startsWith("pair") || k === "prediction" ? "f4" : "f1", 6); }).join("")]; });
  key(box, [["f1", "without a kernel, mean", "dot"], ["f4", "with a kernel, mean", "dot"], ["muted", "one draw", "dot"]]); const out = quiet(box), more = make("div", box, "tools"), go = () => { p.redraw(); const best = KEYS.reduce((a, b) => (mean(b) > mean(a) ? b : a)); say(out, "Best here: ", [WAYS[best]], ", with ", [percent(mean(best))], ". The dashed line is guessing."); };
  choose(tools, Object.entries(SETS).map(([k, [w]]) => [k, w]), id, (a) => { id = a; go(); })(); choose(more, [["1", "5 % false alarms"], ["0", "1 %"]], "1", (a) => { at = +a; go(); })();
}

// ---- maps of what is flagged
function flagged(box, alt) {
  const tools = make("div", box, "tools"), edge = EDGE(); let id = "difference", least = 2, over = "", share = [0, 0];
  const p = plot(box, alt, (W) => { const w = Math.min(W, 400), h = (w * HIGH) / WIDE, x = (W - w) / 2; return [h, show(photo("after"), x, 0, w, h, 'opacity="0.55"') + show(over, x, 0, w, h) + show(edge, x, 0, w, h) + bar(x, h, w)]; });
  const swatch = key(box, [["f3", "flagged", "dot"], ["ink", "white line: the new lava"]]).children; swatch[0].style.setProperty("--k", "rgb(255 200 0)"); swatch[1].style.setProperty("--k", "#999"); const out = quiet(box), more = make("div", box, "tools");
  const go = () => { const v = four(DATA.levels[id], PLACE.length), m = new Uint8Array(HIGH * WIDE); let a = 0, b = 0; PLACE.forEach((i, j) => { m[i] = v[j]; if (v[j] >= least) LAVA[i] ? a++ : b++; }); over = paint((i) => m[i] >= least, [255, 200, 0, 255]); share = [a / LAVA.reduce((s, q) => s + (q ? 1 : 0), 0), b]; p.redraw(); say(out, "Flagged: ", [percent(share[0])], " of the lava, and ", [num((b * 0.04 * 0.04), 1)], " km² elsewhere."); };
  choose(tools, Object.entries(WAYS), id, (a) => { id = a; go(); })(); choose(more, [["1", "10 % false alarms"], ["2", "5 %"], ["3", "1 %"]], "2", (a) => { least = +a; go(); })();
}

const FIGURES = { views, pairs, found, flagged };
