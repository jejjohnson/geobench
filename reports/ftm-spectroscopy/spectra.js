// ---- what the figures of chapter 7 share: powers of ten, a curve read from its table, and heights
const RAISED = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" }, raised = (e) => String(e).replace(/./g, (c) => RAISED[c]);
const sci = (v, d = 1) => { let e = Math.floor(Math.log10(v)), m = v / 10 ** e; if (+m.toFixed(d) >= 10) { e += 1; m /= 10; } return `${num(m, d)} × 10${raised(e)}`; };
const shorter = (v, n = 2) => (v >= 1000 ? count(+v.toPrecision(n)) : String(+v.toPrecision(n)));
const between = (xs, ys, x) => { let a = 0, b = xs.length - 1; if (x <= xs[a]) return ys[a]; if (x >= xs[b]) return ys[b]; while (b - a > 1) { const m = (a + b) >> 1; xs[m] <= x ? (a = m) : (b = m); } return ys[a] + ((ys[b] - ys[a]) * (x - xs[a])) / (xs[b] - xs[a]); };
const boxed = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const rules = (f, W, ticks) => ticks.map(([v, w]) => across(f, W, v, "rule", "") + text(f.L - 5, f.Y(v) + 4, w, "end")).join("");
const height = (z) => (z ? `${num(z, 0)} km` : "ground"), upTo = (z) => (z ? `at ${num(z, 0)} km` : "at the ground");
