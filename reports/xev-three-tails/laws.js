// ---- what the figures of chapter 4 share: Seville's yearly maxima in °C, and the axis on which a Gumbel law is a straight line
const degrees = (v, d = 1) => `${num(v, d)} °C`;
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const TYPES = { weibull: { colour: "f4", words: "Weibull, ξ < 0" }, gumbel: { colour: "f3", words: "Gumbel, ξ = 0" }, frechet: { colour: "f1", words: "Fréchet, ξ > 0" } };
const typeOf = (xi) => (Math.abs(xi) < 0.005 ? "gumbel" : xi < 0 ? "weibull" : "frechet");
const flat = (T) => -Math.log(-Math.log1p(-1 / T));   // where a return period is on that axis
const bent = (x, m, s, xi) => (Math.abs(xi) < 1e-6 ? m + s * x : m + (s / xi) * Math.expm1(xi * x));   // the level there
const yearTicks = (W, most = 1000) => [2, 5, 10, 20, 50, 100, 200, 500, 1000, 10000].filter((T) => T <= most && (W > 480 || [2, 10, 100, 1000, 10000].includes(T))).map((T) => [flat(T), count(T)]);
const ranked = (tops) => [...tops].sort((a, b) => a - b).map((v, i) => [flat((tops.length + 1) / (tops.length - i)), v]);   // each maximum at its return period, (n + 1) / rank
const both = (b, d = 1) => `${num(b[1], d)} to ${num(b[2], d)}`;
