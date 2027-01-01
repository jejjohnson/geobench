// ---- tutorial 13.2: how many clusters
const D = DATA, WAYS = [["hard", "f1", "a filter for each cluster"], ["shared", "f3", "small clusters lean on the rest"], ["soft", "f4", "every pixel belongs a little to each"]], KT = [1, 2, 4, 8, 16, 32].map((v) => [v, String(v)]);

// ---- the gas that is left when the plume sits in its own background
function eaten(box, alt) {
  views(box, ["plume of 15 pixels", "of 45"], 0, [15, 45].map((plume) => (host) => { const r = D.small.filter((s) => s.plume === plume);
    curves(host, alt, { x: r.map((s) => s.pixels), log: true, first: r.findIndex((s) => s.pixels === 150), ticks: [[100], [300], [1000], [3000], [10000]], xlab: "pixels in the cluster", ylab: "share of the gas that is left", y: [0, 1.05], rows: shareRows, lines: () => [{ y: r.map((s) => s.law), colour: "muted", dash: true }, { y: r.map((s) => s.own), colour: "f1", dots: true }, { y: r.map((s) => s.common), colour: "f3", dots: true }], keys: [["f1", "covariance from the cluster"], ["muted", "the law on this page"], ["f3", "covariance from the whole city"]],
      tell: (i) => [`In a cluster of ${count(r[i].pixels)} pixels, `, [pc(r[i].own, 0)], " of the gas is left when the cluster makes its own covariance, and ", [pc(r[i].common, 0)], " when it borrows the city's."] }); }));
}

// ---- the two scores that don't need a leak
function number(box, alt) {
  const x = D.clusters, base = { x, log: true, first: 3, ticks: KT, xlab: "clusters" };
  views(box, ["BIC", "noise on other pixels"], 0, [
    (host) => curves(host, alt, { ...base, left: 56, y: [420000, 560000], ylab: "BIC, lower is better", rows: [440000, 480000, 520000, 560000].map((v) => [v, count(v)]), lines: () => [{ y: D.bic, colour: "f2", dots: true }], tell: (i) => [`${x[i]} cluster${x[i] > 1 ? "s" : ""}: BIC `, [about(D.bic[i])], `. The smallest cluster has about ${about(D.smallest[i])} pixels.`] }),
    (host) => curves(host, alt, { ...base, y: [200, 340], ylab: "noise, ppm m, on pixels that weren't used", rows: [200, 250, 300].map((v) => [v, count(v)]), lines: () => WAYS.map(([w, c]) => ({ y: D.middle[w], colour: c, dots: true })), keys: WAYS.map(([, c, t]) => [c, t]), tell: (i) => [`${x[i]} cluster${x[i] > 1 ? "s" : ""}: `, [`${about(D.middle.hard[i])} ppm m`], ` with a filter for each, ${about(D.middle.shared[i])} when small ones lean on the rest, ${about(D.middle.soft[i])} when pixels are shared out.`] }),
  ]);
}

// ---- the score that counts
function leak(box, alt) {
  const x = D.judged; let w = 0; const tools = make("div", box, "tools"); let go;
  const host = make("div", box); go = curves(host, alt, { x, log: true, first: 2, ticks: KT, xlab: "clusters", ylab: "leak that is found half of the time, kg/h", y: [200, 500], rows: [200, 300, 400, 500].map((v) => [v, count(v)]), lines: () => WAYS.map(([n, c], k) => ({ y: D.half[n], colour: c, dots: k === w, width: k === w ? 2.6 : 1.3, ...(k === w ? { lo: D.likely[n].map((v) => v[0]), hi: D.likely[n].map((v) => v[1]) } : {}) })), keys: WAYS.map(([, c, t]) => [c, t]), tell: (i) => [`${x[i]} cluster${x[i] > 1 ? "s" : ""}, ${WAYS[w][2]}: `, [`${about(D.half[WAYS[w][0]][i])} kg/h`], `, 8 of 10 redraws of the leaks give ${about(D.likely[WAYS[w][0]][i][0])} to ${about(D.likely[WAYS[w][0]][i][1])}.`] });
  pick(tools, ["own filter", "lean", "shared out"], 0, (k) => { w = k; go(); });
}

const FIGURES = { eaten, number, leak };
