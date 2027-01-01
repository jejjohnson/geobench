// ---- tutorial 13.5: few pixels hold gas, and the ground is bright here and dark there
const D = DATA, after = (v, price, set) => { if (!set) return Math.max(v - price, 0); let o = Math.max(v, 0); for (let k = 0; k < 30; k++) o = Math.max(v - price / (o + 1), 0); return o; };

// ---- reading in, reading out
function rule(box, alt) {
  const x = range(-4, 10, 0.1), s = slider(make("div", box, "tools"), "Price, in noises", 0, 4, 0.1, 1, (v) => num(v, 1)); let go; const host = make("div", box);
  go = curves(host, alt, { x, first: 90, ticks: [-4, -2, 0, 2, 4, 6, 8, 10].map((v) => [v, num(v, 0)]), xlab: "what the filter reads, in noises", ylab: "what is kept, in noises", y: [-4, 10], rows: [-4, 0, 4, 8].map((v) => [v, num(v, 0)]), lines: () => [{ y: x, colour: "muted", dash: true }, { y: x.map((v) => after(v, s.value)), colour: "f1" }, { y: x.map((v) => after(v, s.value, true)), colour: "f4" }], keys: [["muted", "the reading"], ["f1", "one price for all"], ["f4", "price set again"]], tell: (i) => [`A reading of ${num(x[i], 1)} noises becomes `, [num(after(x[i], s.value), 1)], " with one price, and ", [num(after(x[i], s.value, true), 1)], " when the price is set again from what was read."] }); s.input.addEventListener("input", () => { s.put(); go(); });
}

// ---- the mass of a leak
function mass(box, alt) {
  const ways = [["as it is", "muted"], ["not below zero", "f3"], ["price 1", "f1"], ["price 3", "f2"], ["price set again", "f4"]], words = { "price 1": "price of 1 noise", "price 3": "price of 3 noises" }; let w = 2; const tools = make("div", box, "tools"), host = make("div", box);
  const go = curves(host, alt, { x: D.rates, log: true, first: 2, ticks: [[100], [300], [1000], [3000]], xlab: "leak, kg/h", ylab: "share of the gas that is read", y: [0, 2], rows: [0, 0.5, 1, 1.5, 2].map((v) => [v, pc(v, 0)]), lines: () => ways.map(([n, c], k) => ({ y: D.mass[n].map((v) => v[0]), colour: c, dots: k === w, width: k === w ? 2.6 : 1.3, ...(k === w ? { lo: D.mass[n].map((v) => v[1]), hi: D.mass[n].map((v) => v[2]) } : {}) })), keys: ways.map(([n, c]) => [c, words[n] || n]), tell: (i) => { const n = ways[w][0]; return [`${about(D.rates[i])} kg/h, ${words[n] || n}: `, [pc(D.mass[n][i][0], 0)], ` of the gas is read. Clean pixels read ${about(D.clean[n].mean)} ppm m on average, and the error of a pixel is ${about(D.error[n][i])}.`]; } });
  pick(tools, ["as it is", "above zero", "price 1", "price 3", "set again"], 2, (k) => { w = k; go(); });
}

// ---- the maps
function maps(box, alt) { const A = opened(D.maps["as it is"]); mapsOf(box, alt, D.maps, [["as it is", "as it is"], ["not below zero", "above zero"], ["price 1", "price 1"], ["price 3", "price 3"], ["price set again", "set again"]], { full: 1000, fullWords: "1,000 ppm m", tell: (w) => [`Plumes H to K, ${w === "price 1" ? "price of 1 noise" : w === "price 3" ? "price of 3 noises" : w}.`], pixel: (v, i) => `This pixel reads ${about(v)} ppm m, and ${about(A[i])} without a price.` }); }

// ---- bright and dark ground
function ground(box, alt) {
  const W = [["the light", "f1"], ["with its brightness", "f3"], ["its logarithm", "f4"]], ticks = [0.8, 0.9, 1, 1.1].map((v) => [v, pc(v, 0)]), base = { x: D.bright, first: 0, ticks, xlab: "brightness of the ground, of the average", keys: W.map(([n, c]) => [c, n === "with its brightness" ? "the light over its brightness" : n]) }, tell = (T, e) => (i) => [`Ground at ${pc(D.bright[i], 0)} of the average light: ${e} `, [about(T["the light"][i])], ` with the light, ${about(T["with its brightness"][i])} over its brightness, ${about(T["its logarithm"][i])} with the logarithm, all in ppm m.`];
  views(box, ["reading of 1,000", "noise"], 0, [
    (h) => curves(h, alt, { ...base, ylab: "what 1,000 ppm m reads, ppm m", y: [700, 1200], rows: [800, 1000, 1200].map((v) => [v, count(v)]), lines: () => W.map(([n, c]) => ({ y: D.gas[n], colour: c, dots: true })), tell: tell(D.gas, "1,000 ppm m reads") }),
    (h) => curves(h, alt, { ...base, ylab: "noise of a clean pixel, ppm m", y: [0, 420], rows: [0, 200, 400].map((v) => [v, count(v)]), lines: () => W.map(([n, c]) => ({ y: D.spread[n], colour: c, dots: true })), tell: tell(D.spread, "the noise is") }),
  ]);
}

const FIGURES = { rule, mass, maps, ground };
