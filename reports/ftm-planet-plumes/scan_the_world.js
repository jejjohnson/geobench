// ---- tutorial 34.1: a network reads every tile of a year
const D = DATA;

// ---- tiles to judge by eye
function tiles(box, alt) {
  const wrap = make("div", box), out = quiet(box), V = D.pictures.map((p) => opened(p.map)), names = { plumes: "a plume", empty: "no plume" }; let seen = 0, right = 0;
  Object.assign(wrap.style, { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(8.5rem, 1fr))", gap: "0.7rem" });
  D.pictures.forEach((p, k) => { const cell = make("div", wrap), go = picture(cell, alt, p.map.rows, p.map.columns, (i) => { const v = V[k][i]; if (v < -120) return rgb("panel"); const t = clamp(v / 50, -1, 1), a = rgb("paper"), b = rgb(t > 0 ? "f1" : "f4"); return a.map((c, j) => c + (b[j] - c) * Math.abs(t)); }, (i) => { const v = V[k][i]; say(out, v < -120 ? "No reading here." : `${num(v, 0)} ppb over the middle of the tile.`); }); go();
    const answers = make("div", cell, "group"); answers.style.marginTop = "0.3rem"; const buttons = ["plumes", "empty"].map((w) => button(answers, names[w].replace("a ", "").replace("no plume", "nothing"), () => { if (cell.done) return; cell.done = true; seen++; const ok = w === p.kind; right += ok; buttons.forEach((b) => (b.disabled = true)); make("div", cell, "say", `${ok ? "Yes" : "No"}: people said ${names[p.kind]}.`); say(out, [`${right} of ${seen} as people said`], "."); })); });
  key(box, [["f1", "more methane", "dot"], ["f4", "less", "dot"], ["panel", "no reading", "dot"]]); say(out, "Press a button under each tile. Orange is methane over the middle of the tile, full colour at 50 ppb.");
}

// ---- the world
function world(box, alt) {
  const tools = make("div", box, "tools"), L = opened(D.looks), F = opened(D.finds), { rows, columns } = D.looks, host = make("div", box), out = quiet(box); let which = 0, hit = null;
  const go = picture(host, alt, rows, columns, (i) => { const sea = rgb("paper"), land = rgb("panel"); if (!L[i]) return sea; const t = which ? clamp(L[i] / 150, 0, 1) : clamp(Math.log2(1 + F[i]) / 6, 0, 1), b = rgb(which ? "f4" : "f1"); return land.map((c, j) => c + (b[j] - c) * t); }, (i) => { hit = i; tell(); });
  const where = (i) => { const lat = 76 - 2 * Math.floor(i / columns) - 1, lon = -180 + 2 * (i % columns) + 1; return `${Math.abs(lat)}° ${lat < 0 ? "S" : "N"}, ${Math.abs(lon)}° ${lon < 0 ? "W" : "E"}`; };
  const tell = () => (hit == null ? say(out, which ? "Blue: days with a clear look, full colour at 150." : "Orange: what the network calls a plume in 2021, full colour at 63 finds in a square of 2 degrees.") : say(out, `${where(hit)}: `, [`${count(F[hit])} find${F[hit] === 1 ? "" : "s"}`], L[hit] ? `, ${count(L[hit])} days with a clear look.` : ", no clear look."));
  pick(tools, ["what the network finds", "how often it can look"], 0, (k) => { which = k; go(); tell(); });
}

// ---- the chance to see a leak of our own
function curve(box, alt) {
  const Q = D.rates.slice(1).map((v, k) => Math.sqrt(v * D.rates[k])), W = D.winds, words = [`under ${W[0]} m/s`, ...W.slice(1).map((v, k) => `${W[k]} to ${v}`), `over ${W.at(-1)}`], C = D.chance;
  views(box, words, 1, words.map((w, b) => (h) => curves(h, alt, { x: Q, log: true, first: 4, ticks: [3, 6, 11, 23, 45, 91, 160].map((v) => [v, String(v)]), xlab: "leak, t/h", ylab: "chance that it's found", y: [0, 1], rows: shareRows, lines: () => [{ y: C.loud.share[b], colour: "f4", dots: true }, { y: C.eye.share[b], colour: "f1", dots: true }], keys: [["f1", "the network"], ["f4", "the loudest spot"]], tell: (i) => [`Leaks of ${D.rates[i]} to ${D.rates[i + 1]} t/h, wind ${w}${b % W.length ? " m/s" : ""}: `, [`the network finds ${pc(C.eye.share[b][i], 0)}`], `, the loudest-spot rule ${pc(C.loud.share[b][i], 0)}.`] })));
}

const FIGURES = { tiles, world, curve };
