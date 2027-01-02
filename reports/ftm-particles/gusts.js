// ---- what the figures of chapter 5 share: random gusts, and how wide a cloud gets in them
const normals = (seed) => { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; const n = () => Math.sqrt(-2 * LN(1 - u())) * Math.cos(2 * Math.PI * u()); n.even = u; return n; };
const spread = (t, s, m) => s * Math.sqrt(2 * m * m * (t / m < 1e-3 ? (t / m) ** 2 / 2 : t / m - 1 + Math.exp(-t / m)));   // Taylor 1921
const sliding = (q, act) => q.forEach((v) => v.input.addEventListener("input", () => { v.put(); act(); }));
const metres = (a, b, s) => range(a, b, s).map((v) => [v, num(v, 0)]), times = (v) => (v < 10 ? num(v, 1) : num(v, 0));
