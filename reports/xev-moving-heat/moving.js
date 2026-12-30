// ---- what the figures of chapter 8 share: the years as dots, and curves with a band over them
const signed = (v, d = 1) => (v < 0 ? "−" : "+") + num(Math.abs(v), d);
const yearAxis = (a, b, W) => range(1900, 2100, W < 480 && b - a > 90 ? 40 : 20).filter((v) => v >= a && v <= b).map((v) => [v, String(v)]);
const dots = (f, near = -1) => TOP.map((v, i) => dot(f.X(FIRST + i), f.Y(v), i === near ? "f1" : "ink", i === near ? 6 : 3)).join("");
const rings = (f, [when, tops]) => when.map((t, i) => `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(tops[i]).toFixed(1)}" r="3.4" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>`).join("");
// a list of [middle, low, high], one for each x
const band = (f, xs, rows, colour, o = 0.22) => fill(area(xs.map(f.X), rows.map((q) => f.Y(q[1])), rows.map((q) => f.Y(q[2]))), colour, o);
const middle = (f, xs, rows, colour, w = 2.2, more = "") => line(path(xs.map(f.X), rows.map((q) => f.Y(q[0]))), colour, w, more);
const beyond = (f, W, H, from, words = "no data yet") => `<rect x="${f.X(from).toFixed(1)}" y="${f.T}" width="${(W - f.R - f.X(from)).toFixed(1)}" height="${H - f.T - f.B}" fill="var(--panel)" opacity="0.6"/>` + text(f.X(from) + 6, H - f.B - 8, words, "start");
