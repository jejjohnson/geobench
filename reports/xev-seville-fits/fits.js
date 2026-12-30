// ---- what the figures of chapter 6 share
const FIRST = DATA.first, TOP = DATA.maxima, LAST = FIRST + TOP.length - 1, HOT = TOP.indexOf(Math.max(...TOP));
const logDensity = (v, m, s, xi) => { const z = (v - m) / s, u = 1 + xi * z; if (u <= 0) return -Infinity; const w = Math.abs(xi) < 1e-6 ? z : Math.log(u) / xi; return -Math.log(s) - (1 + xi) * w - Math.exp(-w); };
const rule = (f, x0, x1, y, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x0}" x2="${x1}" y1="${f.Y(y)}" y2="${f.Y(y)}" stroke="var(--${colour})" stroke-width="1.2" ${more}/>`;

// ---- the standard plot of yearly maxima (docs/apps/plots, `block-maxima`): point at a year, and `words(i)` says something about it
function yearly(box, alt, words, entries = []) {
  let n = HOT, f; const DAY = 86400000, highs = unpack(DATA.highs, Int16Array), START = FIRST - 0.5, END = LAST + 1.5, begins = (y) => Date.UTC(y, 0, 1);
  const when = (i) => { const ms = begins(FIRST) + i * DAY, y = new Date(ms).getUTCFullYear(); return y + (ms - begins(y)) / (begins(y + 1) - begins(y)); };
  const p = plot(box, alt, (W) => {
    const H = W < 480 ? 320 : 380; f = frame(W, H, [START, END], [0, 49], { yticks: [0, 10, 20, 30, 40], xticks: decades(START, END, W), x: "year", y: "highest temperature of the day, °C" });
    let d = ""; highs.forEach((v, i) => { if (v !== -999) d += `M${f.X(when(i)).toFixed(1)} ${f.Y(v / 10).toFixed(1)}h0`; });
    return [H, `<g class="now"></g>` + f.s + `<path d="${d}" stroke="var(--muted)" stroke-width="${W < 480 ? 1.3 : 1.5}" stroke-linecap="round" opacity="0.5"/>` + TOP.map((v, i) => dot(f.X(when(DATA.at[i])), f.Y(v), "ink", 3.4)).join("")];
  });
  const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"], ...entries]);
  const go = () => { const now = p.svg.querySelector(".now"); if (now) now.innerHTML = `<rect x="${f.X(FIRST + n).toFixed(1)}" y="${f.T}" width="${(f.X(1) - f.X(0)).toFixed(1)}" height="${f.Y(0) - f.T}" fill="var(--f1)" opacity="0.25"/>`; say(out, ...words(n)); };
  new ResizeObserver(go).observe(p.svg); const move = (v) => { n = clamp(v, 0, TOP.length - 1); go(); };
  hover(p.svg, (x) => move(Math.floor(f.back(x)) - FIRST), () => {}); arrows(p.svg, (d) => move(n + d)); go();
}
