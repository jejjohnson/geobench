// ---- what the figures of chapter 9 share: every day of a record with the hottest one of each year, chances in words
const DAY = 86400000, begins = (y) => Date.UTC(y, 0, 1), dated = (ms) => { const d = new Date(ms); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; };
const decimalYear = (ms) => { const y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); };
const twoDigits = (v) => { if (v < 10) return num(v, 1); const k = 10 ** (Math.floor(Math.log10(v)) - 1); return count(Math.round(v / k) * k); };
const inYears = (p) => (p <= DATA.never ? "practically never" : p > 0.4 ? `in ${num(100 * p, 0)} % of the years` : `once in ${twoDigits(1 / p)} years`);
const times = (r) => (r === null || r >= 1 / DATA.never ? "no limit" : `${twoDigits(r)} times`);
// the standard plot of yearly maxima (docs/apps/plots, `block-maxima`): `highs` in tenths of a degree from the first of January of the year `first`, −999 where there is none; `colour(year)` of the dot of a year; `over(f, W)` goes on top, and `mark` draws it again
function yearly(box, alt, highs, first, last, o) {
  const xs = Array.from(highs, (_, i) => decimalYear(begins(first) + i * DAY)), best = Array(last - first + 1).fill(-1), f = {};
  highs.forEach((v, i) => { const n = Math.floor(xs[i]) - first; if (v > -999 && (best[n] < 0 || v > highs[best[n]])) best[n] = i; });
  const top = (year) => highs[best[year - first]] / 10, day = (year) => begins(first) + best[year - first] * DAY;
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 300 : 340; Object.assign(f, frame(W, H, [first - 0.5, last + 1.5], o.range, { yticks: o.yticks, xticks: decades(first, last, W), x: "year", y: "highest temperature of the day, °C" })); let d = "";
    highs.forEach((v, i) => { if (v > -999) d += `M${f.X(xs[i]).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; });
    return [H, f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + best.map((i, n) => { const k = o.colour(first + n); return dot(f.X(xs[i]), f.Y(highs[i] / 10), k, k === "ink" ? 3.2 : 4.6); }).join("") + `<g class="now">${o.over(f, W)}</g>`];
  });
  return { ...p, f, top, day, at: (year) => [f.X(xs[best[year - first]]), f.Y(top(year))], mark: () => { const g = p.svg.querySelector(".now"); if (g) g.innerHTML = o.over(f, p.svg.clientWidth); } };
}
