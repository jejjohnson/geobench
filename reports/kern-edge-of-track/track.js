// ---- what the pages of chapter 8 share: maps of the box in the Pacific, and shares
const WEST = 180, EAST = 225, SOUTH = 0, NORTH = 40, percent = (v, d = 0) => `${num(100 * v, d)} %`, DEGREES = 52.7, average = (v) => v.reduce((a, b) => a + b, 0) / v.length;
// a map on a canvas from cells of half a degree; `colour(i)` gives a cell its [r, g, b], or null where nothing was seen
function box(parent, alt, colour) {
  const [HIGH, WIDE] = DATA.shape, c = make("canvas", parent); c.width = WIDE; c.height = HIGH; c.style.cssText = "width:100%;image-rendering:pixelated;display:block;border:1px solid var(--rule)"; c.setAttribute("role", "img"); c.setAttribute("aria-label", alt);
  const redraw = () => { const g = c.getContext("2d"), m = g.createImageData(WIDE, HIGH), none = mix(rgb("paper"), rgb("muted"), 0.12); for (let i = 0; i < HIGH * WIDE; i++) m.data.set([...(colour(i) || none), 255], 4 * i); g.putImageData(m, 0, 0); };
  redraw(); onTheme(redraw); make("div", parent, "say", "180 to 135° W, 0 to 40° N"); return redraw;
}
const ramp = (t) => mix(mix(rgb("paper"), rgb("f4"), 0.08), mix(rgb("f4"), rgb("ink"), 0.35), t);   // light to dark blue
const angles = [[-1, "−53°"], [-0.5, "−26°"], [0, "0°"], [0.5, "26°"], [1, "53°"]];
const both = (t) => mix(rgb("paper"), rgb(t < 0 ? "f4" : "f1"), Math.abs(t));   // −1 blue, 0 paper, 1 orange
const shares = (f, W, ticks = [0, 0.25, 0.5, 0.75, 1], words = percent) => ticks.map((v) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, words(v), "end")).join("");
