// Make `data/land.json`: the coast of Natural Earth (1:50 million), cut to the box of the map and rounded to 0.1°.
//     npm install topojson-client world-atlas && node cut_coast.js node_modules/world-atlas/land-50m.json data/land.json
// One flat list [lon, lat, lon, lat, …] per piece of land. A download, run once.
const { feature } = require("topojson-client"), fs = require("fs"), [from, to] = process.argv.slice(2), world = JSON.parse(fs.readFileSync(from));
const [WEST, EAST, SOUTH, NORTH] = [-70, 0, 35, 65], land = feature(world, world.objects.land);
const pieces = (land.features || [land]).flatMap((f) => (f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates));
function cut(ring) {   // Sutherland and Hodgman, one side of the box after the other
  for (const [axis, side, sign] of [[0, WEST - 0.5, 1], [0, EAST + 0.5, -1], [1, SOUTH - 0.5, 1], [1, NORTH + 0.5, -1]]) {
    const kept = [];
    ring.forEach((b, i) => { const a = ring.at(i - 1), was = sign * (a[axis] - side) >= 0, is = sign * (b[axis] - side) >= 0; if (was !== is) { const k = (side - a[axis]) / (b[axis] - a[axis]); kept.push([a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])]); } if (is) kept.push(b); });
    ring = kept; if (!ring.length) break;
  }
  return ring;
}
const span = (v) => Math.max(...v) - Math.min(...v), out = [];
for (const [ring] of pieces) {
  const c = cut(ring); if (c.length < 4 || span(c.map((q) => q[0])) * span(c.map((q) => q[1])) < 0.12) continue;   // no tiny islands
  const thin = []; for (const [x, y] of c) { const b = [Math.round(x * 10) / 10, Math.round(y * 10) / 10], last = thin.at(-1); if (!last || Math.hypot(last[0] - b[0], last[1] - b[1]) > 0.15) thin.push(b); }
  if (thin.length > 3) out.push(thin.flat());
}
fs.writeFileSync(to, JSON.stringify(out));
