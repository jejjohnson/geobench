// ---- tutorial 13.3: local windows and detector columns
const D = DATA;

// ---- the same fields, read in five ways
function maps(box, alt) {
  const P = opened(D.photo), host = make("div", box), { rows, columns } = D.photo; picture(host, "the same fields from above", rows, columns, (i) => grey(P[i]), () => {})(); make("div", box).style.height = "10px";
  const T = { "one filter": "Stripes along the flight, and fields that read gas.", "a zero for each column": "The stripes are gone. The fields stay.", window: "The fields fade and their edges stay, since a window on an edge sees two fields.", "a filter for each kind": "The fields are gone, and faint stripes stay inside them.", "a filter for each kind, a zero for each kind and column": "Fields and stripes are gone." };
  mapsOf(box, alt, D.maps, [["one filter", "one filter"], ["a zero for each column", "zeros"], ["window", "window"], ["a filter for each kind", "kinds"], ["a filter for each kind, a zero for each kind and column", "kinds, zeros"]], { full: 5, fullWords: "5 noises", tell: (w) => [T[w]], pixel: (v) => `This pixel reads ${num(v, 1)} noises.` });
}

// ---- the width of the window
function window_(box, alt) {
  const base = { x: D.windows, log: true, first: 2, ticks: D.windows.map((v) => [v, String(v)]), xlab: "width of the window, pixels", keys: [["f1", "all neighbours"], ["f4", "without the 9 by 9 pixels in the middle"]] };
  views(box, ["gas that is left", "leak that is found"], 0, [
    (h) => curves(h, alt, { ...base, ylab: "share of a plume's gas that is left", y: [0, 1.05], rows: shareRows, lines: () => [{ y: D.kept, colour: "f1", dots: true }, { y: D.guarded, colour: "f4", dots: true }], tell: (i) => [`A window of ${D.windows[i]} by ${D.windows[i]} pixels leaves `, [pc(D.kept[i], 0)], " of the gas", D.guarded[i] == null ? "." : `, and ${pc(D.guarded[i], 0)} without its middle.`] }),
    (h) => curves(h, alt, { ...base, ylab: "leak that is found half of the time, kg/h", y: [0, 800], rows: [0, 200, 400, 600, 800].map((v) => [v, count(v)]), lines: () => [{ y: D.windows.map(() => D.zeros), colour: "muted", dash: true }, { y: D.half, colour: "f1", dots: true }, { y: D.half_guarded, colour: "f4", dots: true }], keys: [...base.keys, ["muted", "no window: one average for the scene"]], tell: (i) => [`${D.windows[i]} by ${D.windows[i]} pixels: half of the leaks of `, [`${about(D.half[i])} kg/h`], ` are found. Without a window it is ${about(D.zeros)}.`] }),
  ]);
}

// ---- every way
function ways(box, alt) { rowsOf(box, alt, D.rows.map((r) => ({ ...r, colour: /kind/.test(r.words) ? "f1" : "f4" })), { x: [200, 850], first: 1, ticks: [200, 400, 600, 800].map((v) => [v, count(v)]), xlab: "leak that is found half of the time, kg/h", none: "none found", tell: (r) => (r.half == null ? [`${r.words[0].toUpperCase() + r.words.slice(1)}: no leak up to 3,000 kg/h is found half of the time.`] : leaks(r)) }); }

const FIGURES = { maps, window: window_, ways };
