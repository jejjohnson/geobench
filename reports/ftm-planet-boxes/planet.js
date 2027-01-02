// ---- what the figures of chapter 31 share: years, Tg, ppb, and a likely range in words
const D = DATA, yearsAt = (...v) => v.map((y) => [y, String(y)]), every = (a, b, s, f = (v) => num(v, 0)) => range(a, b, s).map((v) => [v, f(v)]);
const tg = (v) => `${num(v, 0)} Tg`, ppb = (v, d = 0) => `${num(v, d)} ppb`, more = (v, d = 0) => `${v < 0 ? "−" : "+"}${num(Math.abs(v), d)}`, permil = (v, d = 2) => `${num(v, d)} ‰`;
const dotsOf = (f, xs, ys, c, r = 2.6) => xs.map((x, k) => (ys[k] == null ? "" : dot(f.X(x), f.Y(ys[k]), c, r))).join("");
const spread = (r, d = 0) => `${num(r.low, d)} to ${num(r.high, d)}`;
// a level that runs to its rest: what is left of the gap after so many years
const toward = (from, rest, time, t) => rest + (from - rest) * Math.exp(-t / time);
// a figure that is redrawn by its sliders
const moved = (sliders, go) => { sliders.forEach((s) => s.input.addEventListener("input", () => { s.put(); go(); })); go(); };
