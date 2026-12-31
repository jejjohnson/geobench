// ---- what the figures of chapter 23 share: colours in logarithms, names of places, and sums over the cells
const NC = unpack(DATA.map.row, Uint8Array).length, mm = (v, d = 0) => `${num(v, d)} mm`, pc = (v, d = 0) => `${num(100 * v, d)} %`;
const onLine = (low, high) => (v) => (2 * (v - low)) / (high - low) - 1;
const field = (s, scale, Kind = Int16Array) => Float32Array.from(unpack(s, Kind), (v) => v / scale);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dayOf = (n) => { const d = new Date(Date.UTC(1950, 0, 1) + n * 86400000); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; };
const bars = (f, x, w, v, colour, o = 1) => `<rect x="${x.toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(0, f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--${colour})" opacity="${o}"/>`;
