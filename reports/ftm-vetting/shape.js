// ---- tutorial 18.5: is it shaped like a plume
const D = DATA, KINDS = [["published outline", "f3", "published outlines"], ["published, as the filter sees it", "f4", "published, as the filter sees them"], ["leak", "f1", "our leaks"], ["false find", "f2", "false finds"]];
function shapes(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box); pick(tools, KINDS.map((k) => k[2]), 0, (k) => { host.replaceChildren(); const P = D.pictures[KINDS[k][0]], grid = make("div", host), out = quiet(host); Object.assign(grid.style, { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.5rem", alignItems: "center" });
    const tell = (p) => say(out, `${p.area} pixels. The skeleton is `, [`${num(p.skeleton, 0)} pixels`], ` long and the long axis ${num(p.major, 0)}, so their ratio is `, [num(p.ratio, 2)], `. Area over skeleton gives a width of ${num(p.width, 1)}.`);
    P.forEach((p, j) => { const cell = make("div", grid), side = Math.max(p.rows, p.columns); cell.style.padding = `0 ${50 * (1 - p.columns / side)}%`; cell.addEventListener("pointerdown", () => tell(p)); cell.addEventListener("pointerenter", () => tell(p)); tiles(cell, `${KINDS[k][0]} ${j + 1}`, p.rows, p.columns, (i) => [[KINDS[k][1], p.mask[i] === "1" ? 0.45 : 0], ["ink", p.bone[i] === "1" ? 1 : 0]], null, () => tell(p))(); }); tell(P[0]); });
}
function numbers(box, alt) {
  const P = KINDS.flatMap(([k, c]) => D.numbers[k].map(([a, s, r]) => ({ x: lg(a), y: lg(s), colour: c, k, a, s }))), tools = make("div", box, "tools"), host = make("div", box); let k = "published outline";
  const go = points(host, alt, { x: [0.6, 4.3], y: [0, 1.05], xticks: [5, 20, 100, 1000, 10000].map((v) => [lg(v), count(v)]), rows: [1, 2, 4, 8].map((v) => [lg(v), count(v)]), xlab: "pixels", ylab: "stretch: long axis over short axis", points: () => [...P.filter((p) => p.k === "false find"), ...P.filter((p) => p.k === k)], first: 0, keys: [["f2", "false finds", "dot"], ["ink", "the others: pick above", "dot"]], tell: (p) => [`${p.k === "false find" ? "A false find" : KINDS.find((x) => x[0] === p.k)[2][0].toUpperCase() + KINDS.find((x) => x[0] === p.k)[2].slice(1) + ": one"} of `, [`${count(p.a)} pixels`], `, ${num(p.s, 1)} times as long as it is wide.`] });
  pick(tools, KINDS.slice(0, 3).map((x) => x[2]), 2, (j) => { k = KINDS[j][0]; go(); });
}
function gate(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), G = Object.keys(D.gates); let g = G[0]; const go = bars(host, alt, { rows: () => KINDS.map(([k, c, w]) => ({ words: w, k, bars: [[D.gates[g][k][0] / D.gates[g][k][1], c]] })), xlab: "share that the gate lets through", tell: (r) => [`${r.words[0].toUpperCase() + r.words.slice(1)}: `, [`${D.gates[g][r.k][0]} of ${D.gates[g][r.k][1]}`], " pass."] }); pick(tools, G, 0, (j) => { g = G[j]; go(); });
}
function chances(box, alt) {
  const N = [["area", "pixels"], ["major", "length of the long axis"], ["skeleton", "length of the skeleton"], ["stretch", "stretch: long over short axis"], ["ratio", "skeleton over long axis"], ["width", "area over skeleton"], ["solid", "how filled the outline is"]], tools = make("div", box, "tools"), host = make("div", box), V = [["our leaks", () => D.chances.leak], ["our leaks, 5 to 25 pixels", () => D.alike], ["published, as the filter sees them", () => D.chances["published, as the filter sees it"]]]; let v = 0;
  const go = bars(host, alt, { rows: () => N.map(([k, w]) => ({ words: w, bars: [[V[v][1]()[k], "f1"]] })), mark: 0.5, xlab: "chance that it ranks the plume higher", tell: (r) => [`Take a plume and a false find. By ${r.words}, the plume has more with a chance of `, [pc(r.bars[0][0], 0)], ". A coin gives 50 %."] }); pick(tools, V.map((x) => x[0]), 0, (j) => { v = j; go(); });
}
const FIGURES = { shapes, numbers, gate, chances };
