// ---- tutorial 17.5: shrink, grow, open, close
const D = DATA;
const near = (on, R, C, grow) => Uint8Array.from(on, (_, i) => { const r = Math.floor(i / C), c = i % C; for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const q = r + a, p = c + b, v = q < 0 || p < 0 || q >= R || p >= C ? 0 : on[q * C + p]; if (grow ? v : !v) return grow ? 1 : 0; } return grow ? 0 : 1; });
const FIRST = ["................", "..##............", "..####......#...", "...######.......", "...##.#####.....", "....#########...", ".....##.######..", "......########..", ".......######...", "..#......###....", "................", "....##......#...", "................"];

// ---- a small mask that the reader can paint on
function stamp(box, alt) {
  const R = FIRST.length, C = FIRST[0].length, start = () => Uint8Array.from(FIRST.join(""), (v) => (v === "#" ? 1 : 0)); let on = start(), was = on.slice(), told = "";
  const k = 30, host = make("div", box), canvas = make("canvas", host); canvas.width = C * k; canvas.height = R * k; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", alt); Object.assign(canvas.style, { width: "100%", height: "auto", display: "block", cursor: "pointer", touchAction: "manipulation" });
  const go = () => { const g = canvas.getContext("2d"); g.globalAlpha = 1; g.fillStyle = ink("panel"); g.fillRect(0, 0, C * k, R * k); for (let i = 0; i < on.length; i++) { const x = (i % C) * k, y = Math.floor(i / C) * k; if (on[i] || was[i]) { g.globalAlpha = on[i] ? 1 : 0.25; g.fillStyle = ink(on[i] && !was[i] ? "f3" : "f1"); g.fillRect(x + 1, y + 1, k - 2, k - 2); } } g.globalAlpha = 1; say(out, told || "Tap a pixel to switch it on or off. ", [`${sum(on)} pixels`], ` in ${some(groups(on, R, C).sizes.length - 1, "piece")}.`); };
  const tools = make("div", box, "tools"), row = spaced(tools), E = (m) => near(m, R, C, false), G = (m) => near(m, R, C, true), act = (w, f) => button(row, w, () => { was = on; on = f(on); told = `${w}: `; go(); }); act("shrink", E); act("grow", G); act("open", (m) => G(E(m))); act("close", (m) => E(G(m))); button(row, "start again", () => { on = start(); was = on.slice(); told = ""; go(); });
  key(box, [["f1", "on", "dot"], ["f3", "just added", "dot"], ["muted", "pale: just removed"]]); const out = quiet(box);
  canvas.addEventListener("click", (e) => { const b = canvas.getBoundingClientRect(), i = clamp(Math.floor(((e.clientY - b.top) / b.height) * R), 0, R - 1) * C + clamp(Math.floor(((e.clientX - b.left) / b.width) * C), 0, C - 1); was = on.slice(); on = on.slice(); on[i] = 1 - on[i]; told = ""; go(); }); new MutationObserver(go).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] }); go();
}

// ---- the blowout
function blowout(box, alt) {
  const tools = make("div", box, "tools"), M = opened(D.map), W = D.masks.map((m) => ({ ...m, on: bits(m.mask), line: bits(m.spine) })); let j = 1; const host = make("div", box), go = plate(host, alt, D.map.rows, D.map.columns, () => ({ value: M, full: 4, layers: [{ on: W[0].on, colour: "ink", wide: 2 }, ...(j ? [{ on: W[j].on, colour: "f2", wide: 1.5, shade: 0.35 }] : [])], tint: (i) => (W[j].line[i] ? ["f4", 1] : null) })); key(box, [["ink", "the true plume"], ["f2", "the largest drawn piece"], ["f4", "its centreline"]]); const out = quiet(box);
  pick(tools, W.map((m) => ({ truth: "the truth" })[m.words] || m.words), 1, (i) => { j = i; go(); const m = W[j]; say(out, [`${count(m.pixels)} pixels`], ", overlap ", [num(m.overlap, 2)], ". The centreline is ", [`${num(m.long, 1)} km`], " long, and the square root of the area is ", [`${num(m.root, 1)} km`], "."); });
}

function small(box, alt) { views(box, ["not blurred", "blurred"], 0, ["raw", "calm"].map((n) => (h) => rowsOf(h, `${alt}. Shown: ${n}`, D.small[n].map((r, i) => ({ ...r, colour: i ? "f1" : "f4" })), { x: [180, 460], first: 1, ticks: [200, 300, 400].map((v) => [v, count(v)]), xlab: "leak that is found half of the time, kg/h", tell: leaks }))); }

const FIGURES = { stamp, blowout, small };
