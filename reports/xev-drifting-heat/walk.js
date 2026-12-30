// ---- what the figures of chapter 10 share
const SPAN = [FIRST - 1, LAST + 1], YEARS = range(FIRST, LAST, 1), axisOf = (W, H, [a, b] = SPAN, [lo, hi] = [37, 48], y = "hottest day of the year, °C") => frame(W, H, [a, b], [lo, hi], { yticks: range(38, hi - 2, W < 480 && hi - lo > 14 ? 4 : 2), xticks: yearAxis(a, b, W), x: "year", y });
const marked = (f, x, q) => `<line x1="${f.X(x)}" x2="${f.X(x)}" y1="${f.Y(q[1])}" y2="${f.Y(q[2])}" stroke="var(--f1)" stroke-width="3.5"/>` + dot(f.X(x), f.Y(q[0]), "f1", 5.5);
