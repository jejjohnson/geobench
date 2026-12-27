// ---- what the figures of the kernel tutorials share: a little linear algebra, and a clipped group of lines
const backward = (L, b) => { const n = b.length, x = new Array(n); for (let i = n - 1; i >= 0; i--) { let v = b[i]; for (let k = i + 1; k < n; k++) v -= L[k][i] * x[k]; x[i] = v / L[i][i]; } return x; };
const solveWith = (L, b) => backward(L, forward(L, b));
const dotted = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; };
const table = (a, b, k) => a.map((p) => b.map((q) => k(p, q)));
const plusRidge = (K, c) => K.map((r, i) => r.map((v, j) => (i === j ? v + c : v)));
const least = (P, y, c) => { const T = P[0].map((_, j) => P.map((r) => r[j])); return solveWith(cholesky(plusRidge(T.map((r) => T.map((q) => dotted(r, q))), c)), T.map((r) => dotted(r, y))); };   // ridge regression on the columns of P
const small = (v) => { if (v >= 0.0095) return num(v, 2); const [m, e] = Math.max(v, 1e-18).toExponential(0).split("e-"); return +e < 4 ? v.toFixed(+e) : `${m} × 10${[...e].map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("").replace(/^/, "⁻")}`; };
let clips = 0; const inside = (f, W, H, s) => { const id = `k${++clips}`; return `<clipPath id="${id}"><rect x="${f.L}" y="${f.T - 2}" width="${W - f.L - f.R}" height="${H - f.T - f.B + 4}"/></clipPath><g clip-path="url(#${id})">${s}</g>`; };
const upright = (x, a, b, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${a.toFixed(1)}" y2="${b.toFixed(1)}" stroke="var(--${colour})" ${more}/>`;
const level = (f, W, y, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(y).toFixed(1)}" y2="${f.Y(y).toFixed(1)}" stroke="var(--${colour})" ${more}/>`;
