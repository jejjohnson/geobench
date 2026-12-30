// ---- what the figures of chapter 5 share: València's storms, mm, and the generalised Pareto law of their excess
const mm = (v, d = 0) => `${num(v, d)} mm`;
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const both = (b, d = 0) => `${num(b[1], d)} to ${num(b[2], d)}`;
const passes = (e, s, xi) => (Math.abs(xi) < 1e-6 ? Math.exp(-e / s) : Math.max(1 + (xi * e) / s, 0) ** (-1 / xi));   // the chance that an excess passes e
const thick = (e, s, xi) => (1 + (xi * e) / s <= 0 ? 0 : passes(e, s, xi) / (s * (1 + (xi * e) / s)));   // its density
const quantileOf = (sorted, q) => { const at = q * (sorted.length - 1), i = Math.floor(at); return sorted[i] + (at - i) * ((sorted[i + 1] ?? sorted[i]) - sorted[i]); };
const rangeOf = (values) => { const s = Float64Array.from(values).sort(); return [0.5, 0.05, 0.95].map((q) => quantileOf(s, q)); };   // median, and the two ends of 90 %
const logTicks = (all, f = count) => all.map((v) => [Math.log10(v), f(v)]);
// every day of the record: its value, when it was, and its name
const DAY = 86400000;
const days = () => { const [first] = DATA.record.years, begin = Date.UTC(first, 0, 1), x = Float64Array.from(unpack(DATA.record.rain, Int16Array), (v) => (v === -999 ? NaN : v / 10)), when = (i) => new Date(begin + i * DAY), year = (i) => when(i).getUTCFullYear(); return { x, year, at: (i) => { const y = year(i), a = Date.UTC(y, 0, 1); return y + (when(i) - a) / (Date.UTC(y + 1, 0, 1) - a); }, named: (i) => `${when(i).getUTCDate()} ${MONTHS[when(i).getUTCMonth()]} ${year(i)}` }; };
const cloud = (f, D, low) => { let d = ""; D.x.forEach((v, i) => { if (v > low) d += `M${f.X(D.at(i)).toFixed(1)} ${f.Y(v).toFixed(1)}h0`; }); return `<path d="${d}" stroke="var(--muted)" stroke-width="1.8" stroke-linecap="round" opacity="0.4"/>`; };
