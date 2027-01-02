// ---- what the figures of chapter 34 share: shares on an axis, and ticks for classes
const tenths = (a, b, step = 0.2) => range(a, b, step).map((v) => [v, pc(v, 0)]);
const named = (words) => words.map((w, k) => [k, w]);
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
