// ---- what the figures of chapter 13 share: places in space, a Gaussian process over them, and dots on a map of cells
const RAD = Math.PI / 180, ball = (la, lo) => [6371 * Math.cos(la * RAD) * Math.cos(lo * RAD), 6371 * Math.cos(la * RAD) * Math.sin(lo * RAD), 6371 * Math.sin(la * RAD)];
const gap = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
const smooth = (d, length) => { const a = (Math.sqrt(3) * d) / length; return (1 + a) * Math.exp(-a); };   // Matérn-3/2
// the lower root of a positive matrix, row by row, and the two solves with it
function root(A) { const n = A.length, L = A.map((r) => Float64Array.from(r)); for (let j = 0; j < n; j++) { for (let k = 0; k < j; k++) for (let i = j; i < n; i++) L[i][j] -= L[i][k] * L[j][k]; const d = Math.sqrt(L[j][j]); for (let i = j; i < n; i++) L[i][j] /= d; } return L; }
function solveWith(L, b) { const n = L.length, x = Float64Array.from(b); for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= L[i][k] * x[k]; x[i] /= L[i][i]; } for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= L[k][i] * x[k]; x[i] /= L[i][i]; } return x; }
const cellPlaces = (M) => { const r = unpack(M.row, Uint8Array), c = unpack(M.column, Uint8Array); return Array.from(r, (v, i) => ball(M.corner[0] + v / 4, M.corner[1] + c[i] / 4)); };
// where a place lies on a `chart`
const spot = (f, M, la, lo) => { const rows = Math.max(...unpack(M.row, Uint8Array)) + 1; return [((lo - M.corner[1]) * 4 + 0.5) * f.w, f.T + (rows - (la - M.corner[0]) * 4 - 0.5) * f.h]; };
const bead = (x, y, r, more) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}" ${more}/>`;
// colours on a scale of logarithms: from `low` to `high`
const inLogs = (low, high) => (v) => (2 * Math.log(v / low)) / Math.log(high / low) - 1;
