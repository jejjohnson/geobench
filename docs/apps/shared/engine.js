/* The drawing engine behind every plot on the page. No library.

   Data       load(name), unpack(array)
   Axes       axis({from, to, kind, ...}): linear, log, sqrt or time; swap from and to to reverse it
   Fields     field(...), field.at(x, y), paint(panel, field, scale), contours(field, levels),
              labelContour(...), land(panel, rings)
   Scales     colourScale(json) even, log or with a centre; stepScale(json), colourBar(...)
   Drawing    Panel: grid, frame, line, band, area, points, spans, cross, ring, dots, nearest; arrow
   Canvas     Plot: size, sharpness, theme, pointer, touch, keys, handles
   Globe      a panel on a projection: Equal Earth (EE) or the north pole (polar)
   Movement   Flow: particles in a current; path(...): where one of them goes
   Controls   player, dial, choice, seriesTable, table, bars, readout, shared (one value, many plots)

   Sizes are CSS pixels, dates are days since 1970, and a missing value is NaN.
   The colours and rules are those of the plot standards kit (geoplots/style.py). */
"use strict";

const Geo = (() => {
  const INK = "#191919"; // on a map, in both themes: the map's own colours do not change
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (v, low, high) => Math.min(high, Math.max(low, v));

  /* ---------- data ---------- */

  /** Read data/<name>.json, with every packed array unpacked. */
  async function load(name) {
    const reply = await fetch(`data/${name}.json`);
    if (!reply.ok) throw new Error(`data/${name}.json: ${reply.status}`);
    return unpackAll(await reply.json());
  }

  async function unpackAll(value) {
    if (Array.isArray(value)) {
      return value.length && typeof value[0] === "object" ? Promise.all(value.map(unpackAll)) : value;
    }
    if (!value || typeof value !== "object") return value;
    if (value.packed) return unpack(value);
    const names = Object.keys(value);
    const parts = await Promise.all(names.map((name) => unpackAll(value[name])));
    return Object.fromEntries(names.map((name, i) => [name, parts[i]]));
  }

  /** Undo `pack` of export.py: inflate, add the differences up again, scale. */
  async function unpack({ packed, shape, step, low, along }) {
    const text = atob(packed);
    const bytes = Uint8Array.from(text, (c) => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    const raw = new Uint8Array(await new Response(stream).arrayBuffer());
    const size = raw.length / 2;
    const whole = new Uint16Array(size); // sums run modulo 2^16, as in export.py
    for (let i = 0; i < size; i++) {
      const z = raw[i] | (raw[size + i] << 8);
      whole[i] = z & 1 ? -(z + 1) / 2 : z / 2;
    }
    let stride = size;
    shape.forEach((length, k) => {
      const block = stride;
      stride /= length;
      for (let times = 0; times < along[k]; times++) {
        for (let i = 0; i < size; i++) if (i % block >= stride) whole[i] += whole[i - stride];
      }
    });
    const values = new Float32Array(size);
    for (let i = 0; i < size; i++) values[i] = whole[i] ? low + (whole[i] - 1) * step : NaN;
    values.shape = shape;
    return values;
  }

  /* ---------- axes ---------- */

  // how each kind of axis stretches, and back; "sqrt" gives more room to small values
  const SHAPES = {
    linear: [(v) => v, (v) => v],
    log: [Math.log, Math.exp],
    sqrt: [(v) => Math.sqrt(Math.max(v, 0)), (v) => v * v],
  };

  /** One axis. `from` is at the left or the bottom, `to` at the right or the top. */
  function axis({ from, to, kind = "linear", ticks, minors, format, label = "" }) {
    const [f, back] = SHAPES[kind] ?? SHAPES.linear;
    const [a, b] = [f(from), f(to)];
    const [low, high] = from < to ? [from, to] : [to, from];
    return {
      from, to, low, high, kind, label,
      at: (v) => (f(v) - a) / (b - a),
      value: (share) => back(a + share * (b - a)),
      /** Major and minor ticks for this many pixels, and how to print the major ones. */
      ticks(pixels, apart = 70) {
        const most = Math.max(2, Math.floor(pixels / apart));
        const found = ({ log: logTicks, time: timeTicks }[kind] ?? linearTicks)(low, high, most);
        return {
          major: (ticks ?? found.major).filter((v) => v >= low - 1e-9 && v <= high + 1e-9),
          minor: (minors ?? found.minor).filter((v) => v >= low - 1e-9 && v <= high + 1e-9),
          format: format ?? found.format,
        };
      },
    };
  }

  const multiples = (low, high, step) => {
    const found = [];
    for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i++) found.push(i * step);
    return found;
  };
  const digits = (step) => Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const minus = (text) => text.replace("-", "−");

  function linearTicks(low, high, most) {
    const rough = (high - low) / most;
    const ten = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 5, 10].map((m) => m * ten).find((s) => s >= rough * 0.999);
    const parts = /^[15]/.test(step.toExponential()) ? 5 : 4;
    return {
      major: multiples(low, high, step),
      minor: multiples(low, high, step / parts),
      format: (v) => minus((Math.abs(v) < step * 1e-6 ? 0 : v).toFixed(digits(step))),
    };
  }

  function logTicks(low, high, most) {
    const decades = multiples(Math.log10(low), Math.log10(high), 1).map((e) => 10 ** e);
    const wide = high / low > 1e6; // past six decades, a line for each decade is enough
    const minor = [];
    for (let e = Math.floor(Math.log10(low)); e <= Math.log10(high); e++) {
      for (let m = 1; m < (wide ? 2 : 10); m++) minor.push(m * 10 ** e);
    }
    const every = Math.max(1, Math.ceil(decades.length / most));
    if (decades.length < 3 && low >= 0.01) {
      const more = [1, 2, 5].flatMap((m) => [...decades, decades[0] / 10].map((v) => m * v)).filter((v) => v >= low && v <= high);
      return { major: more.length <= most ? more : decades, minor, format: (v) => String(+v.toPrecision(2)) };
    }
    return {
      major: decades.filter((v) => Math.round(Math.log10(v)) % every === 0),
      minor,
      format: (v) => power(Math.round(Math.log10(v))),
    };
  }
  const RAISED = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const power = (e) => (e === 0 ? "1" : "10" + [...String(e)].map((c) => RAISED[c]).join(""));

  const DAY = 86400000;
  const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
  const dayOf = (year, month = 0, day = 1) => Date.UTC(year, month, day) / DAY;
  /** "15 June 2017", or with `short` "15 Jun 2017". */
  function date(day, style = "long") {
    return new Date(Math.round(day) * DAY).toLocaleDateString("en-GB", {
      timeZone: "UTC", day: "numeric", month: style, year: "numeric",
    });
  }

  function timeTicks(low, high, most) {
    // a step, and the finer one for the minor lines: [months, days]
    const steps = [
      [0, 1, 0, 1], [0, 2, 0, 1], [0, 5, 0, 1], [0, 10, 0, 2], [1, 0, 0, 10], [2, 0, 1, 0], [3, 0, 1, 0],
      [6, 0, 1, 0], [12, 0, 3, 0], [24, 0, 6, 0], [48, 0, 12, 0], [60, 0, 12, 0], [120, 0, 24, 0],
    ];
    const every = (months, days) => {
      const found = [];
      const start = new Date(low * DAY);
      if (months >= 1) {
        let m = Math.floor((start.getUTCFullYear() * 12 + start.getUTCMonth()) / months) * months;
        for (let d = dayOf(0, 0); d <= high; m += months) {
          d = new Date(0).setUTCFullYear(Math.floor(m / 12), m % 12, 1) / DAY;
          if (d >= low && d <= high) found.push(d);
        }
        return found;
      }
      // steps in days start again each month, so that they fall on round dates
      for (let d = Math.ceil(low); d <= high; d++) {
        const n = new Date(d * DAY).getUTCDate();
        if ((days === 1 || n % days === 1 || (n === 1)) && !(days > 1 && n + days / 2 > 31)) found.push(d);
      }
      return found;
    };
    const step = steps.find(([m, d]) => (high - low) / (m * 30.4 + d) <= most) ?? steps.at(-1);
    return {
      major: every(step[0], step[1]),
      minor: every(step[2], step[3]),
      format(v) {
        const d = new Date(v * DAY);
        if (d.getUTCDate() !== 1 || step[1] === 1) return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`;
        return d.getUTCMonth() ? MONTHS[d.getUTCMonth()] : String(d.getUTCFullYear());
      },
    };
  }

  const longitude = (v, n) => `${n === undefined ? +Math.abs(v).toFixed(2) : Math.abs(v).toFixed(n)}°${v < 0 ? "W" : "E"}`;
  const latitude = (v, n) => `${n === undefined ? +Math.abs(v).toFixed(2) : Math.abs(v).toFixed(n)}°${v < 0 ? "S" : "N"}`;

  /* ---------- fields ---------- */

  /** Values on a grid, first row at the first `y`. `x` and `y` are the first and last centre of
      an even grid, or every centre of an uneven one. With `log`, the grid is even in log x, log y.
      kernel: "cubic" for a predicted map, "linear", or "nearest" to keep observed pixels.
      A missing value stays a hole of its own cell, whatever the kernel. */
  function field(values, x, y, { kernel = "cubic", log = false } = {}) {
    const [ny, nx] = values.shape.slice(-2);
    const [f, back] = log ? SHAPES.log : SHAPES.linear;
    const even = ([first, last], n) => [
      (v) => ((f(v) - f(first)) / (f(last) - f(first))) * (n - 1),
      (i) => back(f(first) + (i / (n - 1)) * (f(last) - f(first))),
    ];
    const uneven = (all, n) => [
      (v) => {
        let [a, b] = [0, n - 1];
        while (b - a > 1) all[(a + b) >> 1] <= v ? (a = (a + b) >> 1) : (b = (a + b) >> 1);
        return a + (v - all[a]) / (all[b] - all[a]);
      },
      (i) => {
        const a = clamp(Math.floor(i), 0, n - 2);
        return all[a] + (i - a) * (all[a + 1] - all[a]);
      },
    ];
    const [column, across] = (x.length > 2 ? uneven : even)(x, nx);
    const [row, up] = (y.length > 2 ? uneven : even)(y, ny);
    const self = { values, nx, ny, x, y, kernel, column, row, across, up };
    if (kernel !== "nearest" && values.some((v) => v !== v)) {
      self.holes = values;
      self.values = filled(values, nx, ny);
    }
    self.hole = (c, r) => self.holes && Number.isNaN(self.holes[clamp(Math.round(r), 0, ny - 1) * nx + clamp(Math.round(c), 0, nx - 1)]);
    self.at = (px, py) => {
      const [i0, j0] = [column(px), row(py)];
      if (self.hole(i0, j0)) return NaN;
      const [c, r] = [weights(i0, nx, kernel), weights(j0, ny, kernel)];
      let sum = 0;
      for (let j = 0; j < 4; j++) {
        for (let i = 0; i < 4; i++) {
          const w = r[4 + j] * c[4 + i];
          if (w) sum += w * self.values[r[j] * nx + c[i]];
        }
      }
      return sum;
    };
    return self;
  }

  /** Holes filled from their neighbours, only so that the cells around a hole can be smoothed. */
  function filled(values, nx, ny) {
    let now = values;
    for (let pass = 0; pass < nx + ny && now.some((v) => v !== v); pass++) {
      const next = now.slice();
      for (let k = 0; k < now.length; k++) {
        if (now[k] === now[k]) continue;
        const i = k % nx;
        const near = [i ? now[k - 1] : NaN, i < nx - 1 ? now[k + 1] : NaN, now[k - nx] ?? NaN, now[k + nx] ?? NaN].filter((v) => v === v);
        if (near.length) next[k] = near.reduce((a, b) => a + b) / near.length;
      }
      now = next;
    }
    return now;
  }

  /** Four neighbours of a place between grid points, and their weights. */
  function weights(place, n, kernel, out = new Float64Array(8), o = 0) {
    const i = clamp(Math.floor(place), 0, n - 2);
    const t = clamp(place - i, 0, 1);
    for (let k = 0; k < 4; k++) out[o + k] = clamp(i - 1 + k, 0, n - 1);
    if (kernel === "nearest") {
      out[o + 4] = out[o + 7] = 0;
      out[o + 5] = t < 0.5 ? 1 : 0;
      out[o + 6] = t < 0.5 ? 0 : 1;
    } else if (kernel === "linear") {
      out[o + 4] = out[o + 7] = 0;
      out[o + 5] = 1 - t;
      out[o + 6] = t;
    } else {
      // Catmull-Rom: smooth, and equal to the data at every grid point
      out[o + 4] = ((2 - t) * t - 1) * t * 0.5;
      out[o + 5] = ((3 * t - 5) * t * t + 2) * 0.5;
      out[o + 6] = ((4 - 3 * t) * t + 1) * t * 0.5;
      out[o + 7] = (t - 1) * t * t * 0.5;
    }
    return out;
  }

  /** The field at `columns` × `rows` places given in grid units, first along rows, then down. */
  function resample({ values, nx, ny, kernel }, columns, rows) {
    const [w, h] = [columns.length, rows.length];
    const along = new Float32Array(ny * w);
    const c = new Float64Array(8);
    for (let i = 0; i < w; i++) {
      weights(columns[i], nx, kernel, c);
      for (let j = 0; j < ny; j++) {
        const o = j * nx;
        let sum = 0;
        for (let k = 0; k < 4; k++) if (c[4 + k]) sum += c[4 + k] * values[o + c[k]];
        along[j * w + i] = sum;
      }
    }
    const out = new Float32Array(w * h);
    for (let j = 0; j < h; j++) {
      weights(rows[j], ny, kernel, c);
      const [r0, r1, r2, r3, w0, w1, w2, w3] = c;
      const [o0, o1, o2, o3] = [r0 * w, r1 * w, r2 * w, r3 * w];
      if (w0 || w3) {
        for (let i = 0; i < w; i++) {
          out[j * w + i] = w0 * along[o0 + i] + w1 * along[o1 + i] + w2 * along[o2 + i] + w3 * along[o3 + i];
        }
      } else {
        const [a, b] = w1 === 1 ? [o1, o1] : w2 === 1 ? [o2, o2] : [o1, o2];
        for (let i = 0; i < w; i++) out[j * w + i] = w1 * along[a + i] + w2 * along[b + i];
      }
    }
    return out;
  }

  /** Fill a panel with a field. `detail` below 1 draws fewer pixels, for a map that moves. */
  function paint(panel, one, scale, { detail = 1 } = {}) {
    const { ctx, left, top, width, height, x, y } = panel;
    const sharp = ctx.getTransform().a * detail;
    const [w, h] = [Math.round(width * sharp), Math.round(height * sharp)];
    const columns = Float64Array.from({ length: w }, (_, i) => one.column(x.value((i + 0.5) / w)));
    const rows = Float64Array.from({ length: h }, (_, j) => one.row(y.value(1 - (j + 0.5) / h)));
    const values = resample(one, columns, rows);
    const canvas = new OffscreenCanvas(w, h);
    const image = new ImageData(w, h);
    const pixels = new Uint32Array(image.data.buffer);
    const { table, low, high, share } = scale;
    const [last, per] = [table.length - 1, table.length / (high - low)];
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (v !== v) continue; // a gap keeps the grey behind it
      if (one.holes && one.hole(columns[i % w], rows[(i / w) | 0])) continue;
      const t = share ? share(v) * table.length : (v - low) * per;
      pixels[i] = t < 0 ? scale.under : t > last ? (v > high ? scale.over : table[last]) : table[t | 0];
    }
    canvas.getContext("2d").putImageData(image, 0, 0);
    ctx.save();
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(canvas, left, top, width, height);
    ctx.restore();
  }

  /** Lines of equal value, as pieces `[x0, y0, x1, y1]` in grid units, one list per level. */
  function contours(one, levels, refine = 3) {
    const [w, h] = [(one.nx - 1) * refine + 1, (one.ny - 1) * refine + 1];
    const even = (n) => Float64Array.from({ length: n }, (_, i) => i / refine);
    const v = refine === 1 ? one.holes ?? one.values : resample(one, even(w), even(h));
    if (one.holes && refine > 1) v.forEach((_, k) => { if (one.hole((k % w) / refine, ((k / w) | 0) / refine)) v[k] = NaN; });
    const found = levels.map(() => []);
    const step = levels.length > 1 ? levels[1] - levels[0] : 1;
    const cut = (a, b, level) => (level - a) / (b - a);
    for (let j = 0; j < h - 1; j++) {
      for (let i = 0; i < w - 1; i++) {
        const o = j * w + i;
        const [a, b, c, d] = [v[o], v[o + 1], v[o + w + 1], v[o + w]];
        const [low, high] = [Math.min(a, b, c, d), Math.max(a, b, c, d)];
        const first = Math.max(0, Math.ceil((low - levels[0]) / step));
        for (let n = first; n < levels.length && levels[n] <= high; n++) {
          const level = levels[n];
          const sides = [];
          if (a < level !== b < level) sides.push(i + cut(a, b, level), j);
          if (b < level !== c < level) sides.push(i + 1, j + cut(b, c, level));
          if (d < level !== c < level) sides.push(i + cut(d, c, level), j + 1);
          if (a < level !== d < level) sides.push(i, j + cut(a, d, level));
          for (let k = 0; k + 3 < sides.length; k += 4) found[n].push(sides.slice(k, k + 4));
        }
      }
    }
    return found.map((pieces) => pieces.map((p) => p.map((q) => q / refine)));
  }

  /** Draw contour pieces of a field on a panel. */
  function drawContours(panel, one, pieces, { colour = INK, width = 1, alpha = 1 } = {}) {
    const { ctx } = panel;
    const x = (i) => panel.px(one.across(i));
    const y = (j) => panel.py(one.up(j));
    ctx.save();
    ctx.beginPath();
    for (const [a, b, c, d] of pieces) {
      ctx.moveTo(x(a), y(b));
      ctx.lineTo(x(c), y(d));
    }
    Object.assign(ctx, { strokeStyle: colour, lineWidth: width, globalAlpha: alpha, lineCap: "round" });
    ctx.stroke();
    ctx.restore();
  }
  /** Write a contour's value on it, on a patch of its own, at the piece nearest to `x`, `y`. */
  function labelContour(panel, one, pieces, text, x, y, colours = {}) {
    let best = null;
    for (const [a, b, c, d] of pieces) {
      const [px, py] = [panel.px(one.across((a + c) / 2)), panel.py(one.up((b + d) / 2))];
      const away = Math.hypot(px - x, (py - y) * (y === null ? 0 : 1));
      if (panel.holds(px, py, -12) && (!best || away < best.away)) best = { px, py, away };
    }
    if (best) panel.plot.write(text, best.px, best.py, { align: "center", middle: true, weight: 600, colour: INK, halo: "rgba(255,255,255,.8)", ...colours });
  }

  /** Land over a map: outlines `[x, y, x, y, …]` from `land_of` in export.py. */
  function land(panel, rings, turns = [0]) {
    panel.clip((ctx) => {
      ctx.beginPath();
      for (const more of turns) {
        for (const ring of rings) {
          for (let i = 0; i < ring.length; i += 2) ctx[i ? "lineTo" : "moveTo"](panel.px(ring[i] + more), panel.py(ring[i + 1]));
          ctx.closePath();
        }
      }
      Object.assign(ctx, { fillStyle: panel.plot.colour("land"), strokeStyle: panel.plot.colour("soft"), lineWidth: 0.7 });
      ctx.fill();
      ctx.stroke();
    });
  }

  /* ---------- colour scales ---------- */

  const pixel = (hex) => {
    const [r, g, b] = [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
    return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
  };

  /** 256 colours between two limits, from `colours_of`, `log_scale` or `scale_with_centre` in
      export.py. With `log` they are even in the logarithm; with `centre`, that value takes the
      middle colour although the two sides are not equally wide. */
  function colourScale({ low, high, colours, title = "", unit = "", extend = "both", log = false, centre }) {
    const table = Uint32Array.from(colours, pixel);
    let line = axis({ from: low, to: high, kind: log ? "log" : "linear" });
    if (centre !== undefined) {
      line = {
        ...line,
        at: (v) => (v < centre ? (0.5 * (v - low)) / (centre - low) : 0.5 + (0.5 * (v - centre)) / (high - centre)),
        value: (t) => (t < 0.5 ? low + 2 * t * (centre - low) : centre + (2 * t - 1) * (high - centre)),
      };
    }
    return {
      low, high, table, extend, title, unit, colours, line,
      share: log || centre !== undefined ? line.at : null,
      under: table[0], over: table.at(-1),
      name: unit ? `${title} [${unit}]` : title,
      colour: (v) => "#" + colours[clamp(Math.floor(line.at(v) * 256), 0, 255)],
    };
  }

  /** Flat colours between levels, from `steps_of` in export.py. */
  function stepScale({ levels, colours, extend }, title = "") {
    const [low, high] = [levels[0], levels.at(-1)];
    const all = [...colours];
    const under = extend === "min" || extend === "both" ? all.shift() : all[0];
    const over = extend === "max" || extend === "both" ? all.pop() : all.at(-1);
    const index = (v) => clamp(levels.findLastIndex((l) => v >= l), 0, all.length - 1);
    const table = Uint32Array.from({ length: 4096 }, (_, i) => pixel(all[index(low + ((i + 0.5) / 4096) * (high - low))]));
    return {
      low, high, table, extend, title, name: title, levels,
      under: pixel(under), over: pixel(over), beyond: ["#" + under, "#" + over],
      colours: Array.from(table, (_, i) => i).filter((i) => i % 16 === 0).map((i) => all[index(low + ((i + 8) / 4096) * (high - low))]),
      colour: (v) => "#" + (v < low ? under : v > high ? over : all[index(v)]),
    };
  }

  /** A thin colour bar in the box, upright or flat, with arrows where values go past its ends.
      Returns where a value lies on it, for `markBar`. */
  function colourBar(plot, scale, { left, top, width, height, ticks, format, down = false }) {
    const { ctx } = plot;
    const upright = height > width;
    const thick = upright ? width : height;
    const [start, end] = [scale.extend === "both" || scale.extend === "min", scale.extend === "both" || scale.extend === "max"];
    const length = (upright ? height : width) - (start + end) * thick;
    const along = scale.line ?? axis({ from: scale.low, to: scale.high });
    const at = (v) => {
      const share = clamp(along.at(v), -0.6 * (thick / length), 1 + 0.6 * (thick / length));
      return upright ? (down ? top + start * thick + share * length : top + height - start * thick - share * length) : left + start * thick + share * length;
    };
    const way = down ? -1 : 1; // an upright bar for depth has its low end on top
    const n = scale.colours.length;
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = "#" + scale.colours[i];
      const size = length / n + 0.6;
      if (upright) ctx.fillRect(left, at(along.value((i + !down) / n)) - 0.3, width, size);
      else ctx.fillRect(at(along.value(i / n)) - 0.3, top, size, height);
    }
    const tip = (value, sign, colour) => {
      const base = at(value);
      ctx.fillStyle = colour;
      ctx.beginPath();
      if (upright) {
        ctx.moveTo(left, base);
        ctx.lineTo(left + width, base);
        ctx.lineTo(left + width / 2, base - way * sign * thick);
      } else {
        ctx.moveTo(base, top);
        ctx.lineTo(base, top + height);
        ctx.lineTo(base + sign * thick, top + height / 2);
      }
      ctx.fill();
    };
    if (start) tip(scale.low, -1, scale.beyond?.[0] ?? "#" + scale.colours[0]);
    if (end) tip(scale.high, 1, scale.beyond?.[1] ?? "#" + scale.colours.at(-1));
    // a hairline, or the dark end of a map would vanish on a dark page
    const [p, q, tipA, tipB] = [at(scale.low), at(scale.high), start * thick, end * thick];
    ctx.beginPath();
    const corners = upright
      ? [[left, p], [left + width / 2, p + way * tipA], [left + width, p], [left + width, q], [left + width / 2, q - way * tipB], [left, q]]
      : [[p, top], [p - tipA, top + height / 2], [p, top + height], [q, top + height], [q + tipB, top + height / 2], [q, top]];
    corners.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](x, y));
    ctx.closePath();
    Object.assign(ctx, { strokeStyle: plot.colour("soft"), lineWidth: 0.7 });
    ctx.stroke();
    const found = along.ticks(length, upright ? 60 : 44);
    const print = format ?? found.format;
    if (along.kind === "log") {
      ctx.fillStyle = plot.colour("soft");
      for (const v of found.minor) upright ? ctx.fillRect(left + width, at(v) - 0.5, 2, 1) : ctx.fillRect(at(v) - 0.5, top + height, 1, 2);
    }
    ctx.fillStyle = ctx.strokeStyle = plot.colour("soft");
    ctx.font = plot.font();
    for (const v of ticks ?? found.major) {
      if (upright) {
        ctx.fillRect(left + width, at(v) - 0.5, 4, 1);
        plot.write(print(v), left + width + 7, at(v), { align: "left", middle: true });
      } else {
        ctx.fillRect(at(v) - 0.5, top + height, 1, 4);
        plot.write(print(v), at(v), top + height + 6, { align: "center" });
      }
    }
    if (upright) plot.write(scale.name, left + width + (plot.narrow ? 38 : 48), top + height / 2, { align: "center", turn: true, colour: "ink" });
    else plot.write(scale.name, left + width / 2, top + height + 23, { align: "center", colour: "ink" });
    return { at, upright, left, top, width, height };
  }

  /** Show on a colour bar where the value under the cursor lies. */
  function markBar(plot, bar, value) {
    if (!Number.isFinite(value)) return;
    const { ctx } = plot;
    const p = bar.at(value);
    ctx.fillStyle = plot.colour("ink");
    ctx.beginPath();
    if (bar.upright) {
      ctx.moveTo(bar.left - 1, p);
      ctx.lineTo(bar.left - 9, p - 5);
      ctx.lineTo(bar.left - 9, p + 5);
    } else {
      ctx.moveTo(p, bar.top - 1);
      ctx.lineTo(p - 5, bar.top - 9);
      ctx.lineTo(p + 5, bar.top - 9);
    }
    ctx.fill();
  }

  /* ---------- one set of axes ---------- */

  class Panel {
    constructor(plot, name, { left, top, width, height }, x, y) {
      Object.assign(this, { plot, name, left, top, width, height, x, y, ctx: plot.ctx });
      this.right = left + width;
      this.bottom = top + height;
    }
    px(v) { return this.left + this.x.at(v) * this.width; }
    py(v) { return this.bottom - this.y.at(v) * this.height; }
    holds(px, py, near = 0) {
      return px >= this.left - near && px <= this.right + near && py >= this.top - near && py <= this.bottom + near;
    }
    /** The values under a pixel, kept inside the axes. */
    values(px, py) {
      return [
        this.x.value(clamp((px - this.left) / this.width, 0, 1)),
        this.y.value(clamp((this.bottom - py) / this.height, 0, 1)),
      ];
    }
    clip(draw) {
      this.ctx.save();
      this.ctx.beginPath();
      this.ctx.rect(this.left, this.top, this.width, this.height);
      this.ctx.clip();
      draw(this.ctx);
      this.ctx.restore();
    }
    fill(colour) {
      this.ctx.fillStyle = colour;
      this.ctx.fillRect(this.left, this.top, this.width, this.height);
    }
    marks() {
      this.found ??= [this.x.ticks(this.width, this.apartX ?? 70), this.y.ticks(this.height, this.apartY ?? 44)];
      return this.found;
    }
    /** Major and minor lines. Every panel has them; over an image they are half-transparent grey. */
    grid({ over = false } = {}) {
      const { ctx, plot } = this;
      const [x, y] = this.marks();
      const rule = (at, upright) => {
        const p = Math.round(at) + 0.5;
        if (upright) ctx.moveTo(p, this.top), ctx.lineTo(p, this.bottom);
        else ctx.moveTo(this.left, p), ctx.lineTo(this.right, p);
      };
      this.clip(() => {
        for (const kind of ["minor", "major"]) {
          ctx.beginPath();
          x[kind].forEach((v) => rule(this.px(v), true));
          y[kind].forEach((v) => rule(this.py(v), false));
          ctx.strokeStyle = over ? `rgba(128,128,128,${kind === "major" ? 0.65 : 0.32})` : plot.colour(kind === "major" ? "grid" : "faint");
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      });
    }
    /** The edge, tick labels and axis labels. Leave a side out with `x: false` or `y: false`. */
    frame({ x = true, y = true, box = true, top = false } = {}) {
      const { ctx, plot } = this;
      const [mx, my] = this.marks();
      ctx.strokeStyle = plot.colour("soft");
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (box) ctx.rect(this.left + 0.5, this.top + 0.5, this.width - 1, this.height - 1);
      else {
        ctx.moveTo(this.left + 0.5, this.top);
        ctx.lineTo(this.left + 0.5, this.bottom - 0.5);
        ctx.lineTo(this.right, this.bottom - 0.5);
      }
      for (const v of mx.major) {
        const p = Math.round(this.px(v)) + 0.5;
        if (x) ctx.moveTo(p, this.bottom), ctx.lineTo(p, this.bottom + 5);
      }
      for (const v of my.major) {
        const p = Math.round(this.py(v)) + 0.5;
        if (y) ctx.moveTo(this.left, p), ctx.lineTo(this.left - 5, p);
      }
      ctx.stroke();
      if (x) {
        for (const v of mx.major) plot.write(mx.format(v), this.px(v), this.bottom + 8, { align: "center", keep: true });
        if (this.x.label) plot.write(this.x.label, this.left + this.width / 2, this.bottom + 26, { align: "center", colour: "ink", keep: true });
      }
      if (y) {
        for (const v of my.major) plot.write(my.format(v), this.left - 8, this.py(v), { align: "right", middle: true });
        if (this.y.label) plot.write(this.y.label, this.labelAt ?? 0, this.top + this.height / 2, { align: "center", turn: true, start: true, colour: "ink" });
      }
    }
    /** A line that breaks at every missing value. */
    line(x, y, { colour, width = 2, alpha = 1, dash = [] }) {
      const { ctx } = this;
      ctx.save();
      ctx.beginPath();
      let drawing = false;
      for (let i = 0; i < y.length; i++) {
        const known = y[i] === y[i] && y[i] !== null;
        if (known) ctx[drawing ? "lineTo" : "moveTo"](this.px(x[i]), this.py(y[i]));
        drawing = known;
      }
      Object.assign(ctx, { strokeStyle: colour, lineWidth: width, globalAlpha: alpha, lineJoin: "round", lineCap: dash.length ? "butt" : "round" });
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.restore();
    }
    band(x, low, high, { colour, alpha = 1 }) {
      const { ctx } = this;
      ctx.save();
      ctx.beginPath();
      x.forEach((v, i) => ctx[i ? "lineTo" : "moveTo"](this.px(v), this.py(high[i])));
      for (let i = x.length - 1; i >= 0; i--) ctx.lineTo(this.px(x[i]), this.py(low[i]));
      Object.assign(ctx, { fillStyle: colour, globalAlpha: alpha });
      ctx.fill();
      ctx.restore();
    }
    /** What lies between a curve and `base`, on one side of it only: 1 is above, -1 below. */
    area(x, y, { base = 0, side = 1, colour, alpha = 1 }) {
      const { ctx } = this;
      const zero = this.py(base);
      ctx.save();
      ctx.beginPath();
      ctx.rect(this.left, side > 0 ? this.top : zero, this.width, side > 0 ? zero - this.top : this.bottom - zero);
      ctx.clip();
      ctx.beginPath();
      let last = null;
      for (let i = 0; i < y.length; i++) {
        const known = y[i] === y[i] && y[i] !== null;
        if (known && last === null) ctx.moveTo(this.px(x[i]), zero);
        if (known) ctx.lineTo(this.px(x[i]), this.py(y[i]));
        else if (last !== null) ctx.lineTo(this.px(x[last]), zero);
        last = known ? i : null;
      }
      if (last !== null) ctx.lineTo(this.px(x[last]), zero);
      Object.assign(ctx, { fillStyle: colour, globalAlpha: alpha });
      ctx.fill();
      ctx.restore();
    }
    points(x, y, { fill, edge, size = 3, width = 1.2 }) {
      const { ctx } = this;
      ctx.beginPath();
      for (let i = 0; i < y.length; i++) {
        if (y[i] === null || y[i] !== y[i]) continue;
        const [px, py] = [this.px(x[i]), this.py(y[i])];
        ctx.moveTo(px + size, py);
        ctx.arc(px, py, size, 0, 7);
      }
      if (fill) (ctx.fillStyle = fill), ctx.fill();
      if (edge) (ctx.strokeStyle = edge), (ctx.lineWidth = width), ctx.stroke();
    }
    /** Many dots, each with its own colour (a CSS colour) and size (a radius); later ones on top.
        `x`, `y`, `size`, `colour` and `edge` are functions of the index or arrays. */
    dots({ count, x, y, size = 1.5, colour, edge, alpha = 1, keep }) {
      const { ctx } = this;
      const get = (v, i) => (typeof v === "function" ? v(i) : typeof v === "object" ? v[i] : v);
      ctx.save();
      ctx.globalAlpha = alpha;
      for (let i = 0; i < count; i++) {
        if (keep && !keep(i)) continue;
        const [px, py, r] = [this.px(get(x, i)), this.py(get(y, i)), get(size, i)];
        if (px !== px || py !== py) continue;
        ctx.fillStyle = get(colour, i);
        const rim = get(edge, i);
        if (r < 2 && !rim) {
          ctx.fillRect(px - r, py - r, 2 * r, 2 * r); // a square this small looks round, and is faster
          continue;
        }
        ctx.beginPath();
        ctx.arc(px, py, r, 0, 7);
        ctx.fill();
        if (rim) (ctx.strokeStyle = rim), (ctx.lineWidth = 0.7), ctx.stroke();
      }
      ctx.restore();
    }
    /** The dot nearest to a pixel, within `reach` pixels of its rim, or -1. Small dots win ties. */
    nearest({ count, x, y, size = 1.5, keep }, px, py, reach = 24) {
      const get = (v, i) => (typeof v === "function" ? v(i) : typeof v === "object" ? v[i] : v);
      let [best, least] = [-1, reach];
      for (let i = 0; i < count; i++) {
        if (keep && !keep(i)) continue;
        const away = Math.hypot(this.px(get(x, i)) - px, this.py(get(y, i)) - py) - 0.5 * get(size, i);
        if (away <= least) [best, least] = [i, away];
      }
      return best;
    }
    /** Shaded stretches of the horizontal axis. */
    spans(pairs, colour) {
      this.ctx.fillStyle = colour;
      for (const [a, b] of pairs) {
        const [p, q] = [this.px(a), this.px(b)];
        this.ctx.fillRect(p, this.top, Math.max(1, q - p), this.height);
      }
    }
    /** Lines through the cursor. On an image: white with a dark edge, so that both ends show it. */
    cross(x, y, { over = false } = {}) {
      const { ctx, plot } = this;
      const draw = (colour, width) => {
        ctx.beginPath();
        if (x !== null && x !== undefined) ctx.moveTo(this.px(x), this.top), ctx.lineTo(this.px(x), this.bottom);
        if (y !== null && y !== undefined) ctx.moveTo(this.left, this.py(y)), ctx.lineTo(this.right, this.py(y));
        ctx.strokeStyle = colour;
        ctx.lineWidth = width;
        ctx.stroke();
      };
      this.clip(() => {
        if (over) draw("rgba(12,29,51,.55)", 3), draw("#fff", 1.2);
        else draw(plot.colour("ink"), 1);
      });
    }
    ring(x, y, { colour = "#fff", size = 5, over = true } = {}) {
      const { ctx } = this;
      ctx.beginPath();
      ctx.arc(this.px(x), this.py(y), size, 0, 7);
      if (over) (ctx.strokeStyle = "rgba(12,29,51,.75)"), (ctx.lineWidth = 4.5), ctx.stroke();
      ctx.strokeStyle = colour;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  /* ---------- maps on a projection ---------- */

  const RAD = Math.PI / 180;
  const EARTH = [1.340264, -0.081106, 0.000893, 0.003796]; // the constants of Equal Earth
  const EE = {
    /** x and y of a place, `east` degrees from the middle of the map. */
    to(east, lat) {
      const t = Math.asin(Math.sin(lat * RAD) * Math.sqrt(0.75));
      const [a, b, c, d] = EARTH;
      const [t2, t6] = [t * t, t ** 6];
      return [(2 * Math.sqrt(3) * east * RAD * Math.cos(t)) / (3 * (9 * d * t6 * t2 + 7 * c * t6 + 3 * b * t2 + a)), t * (a + b * t2 + t6 * (c + d * t2))];
    },
    back(x, y) {
      const [a, b, c, d] = EARTH;
      let t = y / a;
      for (let i = 0; i < 5; i++) {
        const [t2, t6] = [t * t, t ** 6];
        t -= (t * (a + b * t2 + t6 * (c + d * t2)) - y) / (a + 3 * b * t2 + t6 * (7 * c + 9 * d * t2));
      }
      const [t2, t6] = [t * t, t ** 6];
      const east = (3 * x * (9 * d * t6 * t2 + 7 * c * t6 + 3 * b * t2 + a)) / (2 * Math.sqrt(3) * Math.cos(t)) / RAD;
      const lat = Math.asin(clamp(Math.sin(t) / Math.sqrt(0.75), -1, 1)) / RAD;
      return Math.abs(east) <= 180 && Math.abs(y) <= 1.3173 ? [east, lat] : null;
    },
    size: [2.7066, 1.3173],
    edge: () => [1, -1].flatMap((side) => Array.from({ length: 91 }, (_, i) => EE.to(180 * side, side * (90 - 2 * i)))),
  };
  /** The north pole from above, down to the latitude `south`. The middle meridian points down. */
  const polar = (south) => {
    const rim = Math.tan(((90 - south) * RAD) / 2);
    return {
      to(east, lat) {
        const r = Math.tan(((90 - Math.max(lat, -60)) * RAD) / 2);
        return [r * Math.sin(east * RAD), -r * Math.cos(east * RAD)];
      },
      back(x, y) {
        const r = Math.hypot(x, y);
        return r <= rim ? [Math.atan2(x, -y) / RAD, 90 - (2 * Math.atan(r)) / RAD] : null;
      },
      size: [rim, rim],
      edge: () => Array.from({ length: 181 }, (_, i) => [rim * Math.sin(2 * i * RAD), rim * Math.cos(2 * i * RAD)]),
      south,
    };
  };

  /** A panel whose places are longitude and latitude on a projection: `EE` keeps areas true,
      `polar(south)` looks at the north pole. `centre` is the meridian in the middle. */
  class Globe extends Panel {
    constructor(plot, name, { left, top, width }, projection, centre) {
      const unit = axis({ from: 0, to: 1 });
      super(plot, name, { left, top, width, height: (width * projection.size[1]) / projection.size[0] }, unit, unit);
      Object.assign(this, { projection, centre, scale: width / 2 / projection.size[0] });
      this.middle = [left + width / 2, this.top + this.height / 2];
    }
    /** The pixel of a place that is `east` degrees from the middle; it may lie past the edge. */
    at(east, lat) {
      const [x, y] = this.projection.to(east, lat);
      return [this.middle[0] + x * this.scale, this.middle[1] - y * this.scale];
    }
    to(lon, lat) { return this.at(turn(lon - this.centre), lat); }
    from(px, py) {
      const found = this.projection.back((px - this.middle[0]) / this.scale, (this.middle[1] - py) / this.scale);
      return found && [turn(found[0] + this.centre), found[1]];
    }
    holds(px, py) { return !!this.from(px, py); }
    /** NaN off the globe, which a finger may reach while it drags. */
    values(px, py) { return this.from(px, py) ?? [NaN, NaN]; }
    outline() {
      const { ctx } = this;
      ctx.beginPath();
      this.projection.edge().forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](this.middle[0] + x * this.scale, this.middle[1] - y * this.scale));
      ctx.closePath();
    }
    clip(draw) {
      this.ctx.save();
      this.outline();
      this.ctx.clip();
      draw(this.ctx);
      this.ctx.restore();
    }
    fill(colour) {
      this.outline();
      this.ctx.fillStyle = colour;
      this.ctx.fill();
    }
    /** The cells of a grid that goes round the world, as they are, without smoothing. */
    cells(one, scale, detail = 1) {
      const sharp = Math.min(this.ctx.getTransform().a, 2) * detail;
      const [w, h] = [Math.round(this.width * sharp), Math.round(this.height * sharp)];
      const { projection } = this;
      // where each pixel lies does not depend on how the globe is turned, so it is kept
      const key = `${w} ${h}`;
      if (projection.kept?.key !== key) {
        const [east, lat] = [new Float32Array(w * h), new Float32Array(w * h)];
        for (let j = 0, k = 0; j < h; j++) {
          for (let i = 0; i < w; i++, k++) {
            const found = projection.back(((2 * (i + 0.5)) / w - 1) * projection.size[0], (1 - (2 * (j + 0.5)) / h) * projection.size[1]);
            [east[k], lat[k]] = found ?? [NaN, NaN];
          }
        }
        projection.kept = { key, east, lat };
      }
      const { east, lat } = projection.kept;
      const canvas = new OffscreenCanvas(w, h);
      const image = new ImageData(w, h);
      const pixels = new Uint32Array(image.data.buffer);
      const { nx, ny, x, y, values } = one;
      const [dx, dy] = [(x[1] - x[0]) / (nx - 1), (y[1] - y[0]) / (ny - 1)];
      const start = this.centre - x[0] + dx / 2;
      const { table, low, high } = scale;
      const per = table.length / (high - low);
      for (let k = 0; k < pixels.length; k++) {
        if (lat[k] !== lat[k]) continue;
        const row = Math.round((lat[k] - y[0]) / dy);
        if (row < 0 || row >= ny) continue;
        const column = Math.floor(((((east[k] + start) % 360) + 360) % 360) / dx) % nx;
        const v = values[row * nx + column];
        if (v !== v) continue;
        pixels[k] = table[clamp(((v - low) * per) | 0, 0, table.length - 1)];
      }
      canvas.getContext("2d").putImageData(image, 0, 0);
      this.ctx.drawImage(canvas, this.left, this.top, this.width, this.height);
    }
    /** Land from rings of `[lon, lat, …]`. A ring is followed without a jump at the edge, and
        drawn again one turn to each side, so that both edges of the map get their part. */
    coast(rings) {
      const round = this.projection.south === undefined ? [-360, 0, 360] : [0];
      this.clip((ctx) => {
        ctx.beginPath();
        for (const ring of rings) {
          let east = turn(ring[0] - this.centre);
          const places = [];
          for (let i = 0; i < ring.length; i += 2) {
            east += turn(ring[i] - this.centre - east);
            places.push([east, ring[i + 1]]);
          }
          if (this.projection.south !== undefined && Math.max(...places.map(([, lat]) => lat)) < this.projection.south) continue;
          for (const more of round) {
            places.forEach(([e, lat], i) => ctx[i ? "lineTo" : "moveTo"](...this.at(e + more, lat)));
            ctx.closePath();
          }
        }
        Object.assign(ctx, { fillStyle: this.plot.colour("land"), strokeStyle: this.plot.colour("soft"), lineWidth: 0.7 });
        ctx.fill();
        ctx.stroke();
      });
    }
    /** Meridians and parallels every 30° and, fainter, every 10°. */
    grid() {
      const south = this.projection.south ?? -90;
      this.clip((ctx) => {
        for (const [step, alpha] of [[10, 0.3], [30, 0.65]]) {
          ctx.beginPath();
          for (let lon = -180; lon < 180; lon += step) {
            const east = turn(lon - this.centre);
            for (let lat = south; lat <= 90; lat += 5) ctx[lat === south ? "moveTo" : "lineTo"](...this.at(east, lat));
          }
          for (let lat = Math.ceil((south + 0.1) / step) * step; lat < 90; lat += step) {
            for (let east = -180; east <= 180; east += 4) ctx[east === -180 ? "moveTo" : "lineTo"](...this.at(east, lat));
          }
          ctx.strokeStyle = `rgba(128,128,128,${alpha})`;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      });
    }
    frame() {
      this.outline();
      Object.assign(this.ctx, { strokeStyle: this.plot.colour("soft"), lineWidth: 1 });
      this.ctx.stroke();
    }
    /** Contour pieces of a field, on the projection. */
    trace(one, pieces, { colour, width }) {
      this.clip((ctx) => {
        ctx.beginPath();
        for (const [a, b, c, d] of pieces) {
          ctx.moveTo(...this.to(one.across(a), one.up(b)));
          ctx.lineTo(...this.to(one.across(c), one.up(d)));
        }
        Object.assign(ctx, { strokeStyle: colour, lineWidth: width, lineCap: "round" });
        ctx.stroke();
      });
    }
    ring(lon, lat, look) {
      const [px, py] = this.to(lon, lat);
      const flat = { ctx: this.ctx, px: () => px, py: () => py };
      Panel.prototype.ring.call(flat, 0, 0, look);
    }
  }
  /** An angle between -180 and 180. */
  const turn = (v) => ((((v + 180) % 360) + 360) % 360) - 180;

  /** An arrow from a place, `dx, dy` pixels long. */
  function arrow(ctx, x, y, dx, dy, colour, width = 1.3) {
    const length = Math.hypot(dx, dy);
    ctx.fillStyle = ctx.strokeStyle = colour;
    if (length < 2) {
      ctx.beginPath();
      ctx.arc(x, y, 0.9, 0, 7);
      ctx.fill();
      return;
    }
    const head = Math.min(6.5, length * 0.75);
    const [ux, uy] = [dx / length, dy / length];
    const [tx, ty] = [x + dx, y + dy];
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(tx - ux * head * 0.7, ty - uy * head * 0.7);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - ux * head - uy * head * 0.38, ty - uy * head + ux * head * 0.38);
    ctx.lineTo(tx - ux * head + uy * head * 0.38, ty - uy * head - ux * head * 0.38);
    ctx.fill();
  }

  /* ---------- canvas ---------- */

  const plots = new Set();
  const redrawAll = () => plots.forEach((plot) => plot.redraw());
  new MutationObserver(redrawAll).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);
  document.fonts.ready.then(redrawAll);

  /** Two canvases on top of each other: the drawing, and the cursor, which changes often.

      The spec holds: `height(width)`, `draw(plot)`, `over(plot)`, and what the reader can do:
      `point(panel, x, y)` hover, tap or drag; `step(dx, dy)` arrow keys; `handles()` places to
      grab, `{px, py, move(x, y)}`; `drag` and `press`, `wheel`, `twice` for a plot that zooms. */
  class Plot {
    constructor(holder, spec) {
      Object.assign(this, { holder, spec, panels: {}, visible: false });
      const make = () => holder.appendChild(document.createElement("canvas"));
      [this.base, this.top] = [make(), make()];
      Object.assign(this.top, { tabIndex: 0 });
      this.top.setAttribute("role", "img");
      this.top.setAttribute("aria-label", spec.label);
      if (spec.zooms) this.top.style.touchAction = "pan-y";
      this.contexts = [this.base.getContext("2d"), this.top.getContext("2d")];
      this.ctx = this.contexts[0];
      this.probe = holder.appendChild(document.createElement("i"));
      this.probe.hidden = true;
      this.listen();
      plots.add(this);
      new ResizeObserver(() => this.resize()).observe(holder);
      new IntersectionObserver(([seen]) => {
        this.visible = seen.isIntersecting;
        spec.seen?.(this.visible);
      }).observe(holder);
    }
    get narrow() { return this.width < 520; }
    /** A colour of the page's theme, as it is where this plot stands. */
    colour(name) {
      this.colours ??= {};
      if (!this.colours[name]) {
        this.probe.style.color = `var(--${name})`;
        this.colours[name] = getComputedStyle(this.probe).color;
      }
      return this.colours[name];
    }
    font(weight = 450) { return `${weight} ${this.narrow ? 12 : 13.5}px "Red Hat Text", system-ui, sans-serif`; }
    write(text, x, y, { align = "left", colour = "soft", weight, middle = false, turn = false, start = false, halo, keep = false } = {}) {
      const { ctx } = this;
      ctx.save();
      ctx.font = this.font(weight);
      ctx.textAlign = align;
      ctx.textBaseline = turn ? (start ? "top" : "middle") : middle ? "middle" : "top";
      ctx.fillStyle = /^[a-z]+$/.test(colour) ? this.colour(colour) : colour;
      if (keep) {
        // a label at the edge moves in rather than being cut
        const half = ctx.measureText(text).width / 2;
        x = clamp(x, half, Math.max(half, this.width - half));
      }
      ctx.translate(x, y);
      if (turn) ctx.rotate(-Math.PI / 2);
      if (halo) {
        Object.assign(ctx, { strokeStyle: halo, lineWidth: 4, lineJoin: "round" });
        ctx.strokeText(text, 0, 0);
      }
      ctx.fillText(text, 0, 0);
      ctx.restore();
    }
    resize() {
      const width = this.holder.clientWidth;
      const sharp = Math.min(3, devicePixelRatio || 1);
      if (!width || (width === this.width && sharp === this.sharp)) return;
      Object.assign(this, { width, sharp });
      const height = this.spec.height(width);
      this.height = Math.round(this.spec.stretch ? clamp(beside(this.holder), height, 1.3 * height) : height);
      for (const canvas of [this.base, this.top]) {
        canvas.width = Math.round(width * sharp);
        canvas.height = Math.round(this.height * sharp);
        canvas.style.height = `${this.height}px`;
      }
      this.holder.style.minHeight = `${this.height}px`;
      this.paint();
    }
    /** Draw again before the next frame, once, however often it is asked for. */
    redraw() {
      this.colours = null;
      this.stale = true;
      this.redrawOver();
    }
    redrawOver() {
      this.waiting ??= requestAnimationFrame(() => {
        this.waiting = null;
        if (this.width) this.stale ? this.paint() : this.paintOver();
      });
    }
    paint() {
      this.stale = false;
      this.start(0);
      this.panels = {};
      this.spec.draw(this);
      this.paintOver();
    }
    paintOver() {
      this.start(1);
      for (const panel of Object.values(this.panels)) panel.ctx = this.ctx;
      this.spec.over?.(this);
    }
    start(which) {
      this.ctx = this.contexts[which];
      this.ctx.setTransform(this.sharp, 0, 0, this.sharp, 0, 0);
      this.ctx.clearRect(0, 0, this.width, this.height);
    }
    panel(name, box, x, y, more = {}) {
      return (this.panels[name] = Object.assign(new Panel(this, name, box, x, y), more));
    }

    listen() {
      const { top, spec } = this;
      const place = (e) => {
        const box = top.getBoundingClientRect();
        return [e.clientX - box.left, e.clientY - box.top];
      };
      const under = (px, py) => Object.values(this.panels).find((p) => p.holds(px, py, 1));
      // a finger is wide: just outside a panel still counts, and the values stay inside the axes
      const closest = (px, py, reach) => {
        const near = Object.values(this.panels).filter((p) => p.holds(px, py, reach));
        const away = (p) => Math.hypot(Math.max(p.left - px, px - p.right, 0), Math.max(p.top - py, py - p.bottom, 0));
        return near.sort((a, b) => away(a) - away(b))[0];
      };
      const grab = (px, py, reach) => {
        let best = null;
        for (const h of spec.handles?.(this) ?? []) {
          const away = Math.hypot(h.px - px, h.py - py);
          if (away < reach && (!best || away < best.away)) best = { ...h, away };
        }
        return best;
      };
      const fingers = new Map();
      let held = null; // a handle, or a panel that is being dragged

      top.addEventListener("pointerdown", (e) => {
        const [px, py] = place(e);
        fingers.set(e.pointerId, px);
        if (fingers.size === 2) return void (held = { pinch: Math.abs([...fingers.values()].reduce((a, b) => a - b)) });
        const handle = grab(px, py, e.pointerType === "mouse" ? 14 : 28);
        const panel = under(px, py) ?? (e.pointerType === "mouse" ? null : closest(px, py, 24));
        if (!handle && !panel) return;
        top.setPointerCapture(e.pointerId);
        held = handle ? { handle } : { panel, px, py };
        if (!handle) spec.press?.(panel, ...panel.values(px, py), px);
        this.move(held, panel, px, py, e);
      });
      top.addEventListener("pointerenter", () => spoken(this)?.setAttribute("aria-live", "off"));
      top.addEventListener("pointermove", (e) => {
        const [px, py] = place(e);
        if (fingers.has(e.pointerId)) fingers.set(e.pointerId, px);
        if (held?.pinch) {
          const [a, b] = [...fingers.values()];
          const now = Math.max(12, Math.abs(a - b));
          spec.pinch?.(held.pinch / now, (a + b) / 2);
          held.pinch = now;
          return;
        }
        this.move(held, held?.panel ?? under(px, py), px, py, e);
        top.style.cursor = held?.handle || grab(px, py, 14) ? "grab" : under(px, py) ? "crosshair" : "";
      });
      const release = (e) => {
        fingers.delete(e.pointerId);
        held = null;
        spec.release?.();
      };
      top.addEventListener("pointerup", release);
      top.addEventListener("pointercancel", release);
      // the page scrolls up and down under a finger, except when the finger holds a handle
      top.addEventListener("touchstart", (e) => {
        const [px, py] = place(e.touches[0]);
        if (grab(px, py, 28)) e.preventDefault();
      }, { passive: false });
      top.addEventListener("wheel", (e) => {
        const panel = under(...place(e));
        if (panel && spec.wheel?.(panel, e, place(e)[0])) e.preventDefault();
      }, { passive: false });
      top.addEventListener("dblclick", (e) => {
        const [px, py] = place(e);
        const panel = under(px, py);
        if (panel) spec.twice?.(panel, ...panel.values(px, py));
      });
      top.addEventListener("keydown", (e) => {
        // read the values out for a screen reader, but only when the keys move the cursor
        spoken(this)?.setAttribute("aria-live", "polite");
        const size = e.shiftKey ? 10 : 1;
        const [dx, dy] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key] ?? [0, 0];
        if (dx || dy ? spec.step?.(dx * size, dy * size) !== false : spec.key?.(e.key)) {
          e.preventDefault();
          this.redrawOver();
        }
      });
    }
    move(held, panel, px, py, e) {
      if (held?.handle) {
        const on = this.panels[held.handle.panel];
        held.handle.move(...on.values(px, py));
      } else if (panel) {
        panel = this.panels[panel.name]; // the axes may have moved since the finger went down
        if (held) this.spec.drag?.(panel, px - held.px, px);
        this.spec.point?.(panel, ...panel.values(px, py), e);
      } else return;
      this.redrawOver();
    }
  }

  /** How tall a drawing may be to end level with the words beside it; 0 if none stand there. */
  function beside(holder) {
    const inner = holder.closest(".inner");
    if (!inner || inner.closest(".wide") || getComputedStyle(inner).display !== "grid") return 0;
    const words = inner.querySelector(".words").lastElementChild;
    return words.getBoundingClientRect().bottom - holder.getBoundingClientRect().top;
  }

  const spoken = (plot) => plot.holder.closest("section")?.querySelector(".read");

  /* ---------- moving water ---------- */

  const METRES = 111195; // in a degree of latitude, as in the kit

  /** How fast a place on the map moves, in degrees per day, between the grid points. */
  function drift({ east, north, lon, lat }) {
    const [ny, nx] = east.shape;
    const [sx, sy] = [(nx - 1) / (lon[1] - lon[0]), (ny - 1) / (lat[1] - lat[0])];
    return (x, y, out) => {
      const [c, r] = [(x - lon[0]) * sx, (y - lat[0]) * sy];
      if (!(c >= 0 && r >= 0 && c <= nx - 1 && r <= ny - 1)) return false;
      const [i, j] = [Math.min(c | 0, nx - 2), Math.min(r | 0, ny - 2)];
      const [s, t] = [c - i, r - j];
      const o = j * nx + i;
      const mix = (a) => (a[o] * (1 - s) + a[o + 1] * s) * (1 - t) + (a[o + nx] * (1 - s) + a[o + nx + 1] * s) * t;
      const [u, v] = [mix(east), mix(north)];
      out[0] = (u * 86400) / (METRES * Math.cos((y * Math.PI) / 180));
      out[1] = (v * 86400) / METRES;
      out[2] = Math.hypot(u, v);
      return true;
    };
  }

  /** Where water at one place goes if the current stays as it is: a point every hour. */
  function path(flow, x, y, days) {
    const [a, b] = [[0, 0, 0], [0, 0, 0]];
    const found = [[x, y]];
    for (let hour = 0; hour < days * 24; hour++) {
      if (!flow(x, y, a) || !flow(x + a[0] / 48, y + a[1] / 48, b)) break;
      x += b[0] / 24;
      y += b[1] / 24;
      found.push([x, y]);
    }
    return found;
  }

  /** Particles that drift with a current and leave a short trail.

      One second on the screen is `pace` days. Each particle keeps its last places, so the trails
      are redrawn sharp in every frame. `colours` are for rising speed, `bin(speed)` picks one. */
  class Flow {
    constructor(flow, { lon, lat, colours, bin, pace = 1, trail = 14, width = 1.5, dense = 190 }) {
      Object.assign(this, { flow, lon, lat, colours, bin, pace, trail, width, dense, count: 0, since: 0 });
      this.speed = [0, 0, 0];
    }
    /** Take as many particles as suit a panel of this size. */
    fit(width, height) {
      const count = Math.round(clamp((width * height) / this.dense, 200, 2600));
      if (count === this.count) return;
      this.count = count;
      this.x = new Float32Array(count * this.trail);
      this.y = new Float32Array(count * this.trail);
      this.tone = new Uint8Array(count * this.trail);
      this.age = new Float32Array(count);
      for (let p = 0; p < count; p++) this.birth(p, Math.random() * 6);
      for (let i = 0; i < this.trail * 2; i++) this.move(0.05);
    }
    birth(p, age = 0) {
      const x = this.lon[0] + Math.random() * (this.lon[1] - this.lon[0]);
      const y = this.lat[0] + Math.random() * (this.lat[1] - this.lat[0]);
      for (let k = 0; k < this.trail; k++) {
        this.x[p * this.trail + k] = x;
        this.y[p * this.trail + k] = y;
      }
      this.age[p] = age;
    }
    /** Let this many seconds pass. The head is place 0 of each trail. */
    move(seconds) {
      const { x, y, tone, trail, speed } = this;
      this.since += seconds;
      const shift = this.since >= 0.045; // a new trail point about twenty times a second
      if (shift) this.since = 0;
      for (let p = 0; p < this.count; p++) {
        const o = p * trail;
        if (shift) {
          for (let k = trail - 1; k > 0; k--) (x[o + k] = x[o + k - 1]), (y[o + k] = y[o + k - 1]), (tone[o + k] = tone[o + k - 1]);
        }
        this.age[p] += seconds;
        const inside = this.flow(x[o], y[o], speed) && x[o] >= this.lon[0] && x[o] <= this.lon[1] && y[o] >= this.lat[0] && y[o] <= this.lat[1];
        if (!inside || this.age[p] > 6) this.birth(p, Math.random());
        else {
          x[o] += speed[0] * this.pace * seconds;
          y[o] += speed[1] * this.pace * seconds;
          tone[o] = this.bin(speed[2]);
        }
      }
    }
    draw(ctx, px, py) {
      const { x, y, tone, trail } = this;
      ctx.save();
      ctx.lineCap = "butt";
      ctx.lineWidth = this.width;
      for (let c = 0; c < this.colours.length; c++) {
        ctx.strokeStyle = this.colours[c];
        for (let k = 0; k < trail - 1; k++) {
          ctx.globalAlpha = (1 - k / (trail - 1)) ** 1.3;
          ctx.beginPath();
          for (let p = 0; p < this.count; p++) {
            const o = p * trail + k;
            if (tone[o] !== c || (x[o] === x[o + 1] && y[o] === y[o + 1])) continue;
            ctx.moveTo(px(x[o]), py(y[o]));
            ctx.lineTo(px(x[o + 1]), py(y[o + 1]));
          }
          ctx.stroke();
        }
      }
      ctx.restore();
    }
  }

  /** Call `step(seconds)` in every frame while `going()`. Restart it with the returned function. */
  function frames(step, going) {
    let last = 0;
    let running = false;
    const tick = (now) => {
      if (!going()) return void (running = false);
      step(Math.min(0.05, (now - last) / 1000));
      last = now;
      requestAnimationFrame(tick);
    };
    return () => {
      if (running || !going()) return;
      running = true;
      last = performance.now();
      requestAnimationFrame(tick);
    };
  }

  /* ---------- controls and words beside a plot ---------- */

  function element(tag, { text, ...rest } = {}, ...children) {
    const made = document.createElement(tag);
    if (text !== undefined) made.textContent = text;
    for (const [name, value] of Object.entries(rest)) {
      if (name.startsWith("on")) made.addEventListener(name.slice(2), value);
      else if (value !== undefined && value !== false) made.setAttribute(name, value);
    }
    made.append(...children);
    return made;
  }

  let ids = 0;
  /** A play button and a slider over `count` steps. `change(index, playing)` is told each move. */
  function player(home, { count, first, name, print, change, pause = 450, visible = () => true, loop = true }) {
    const id = `slider-${++ids}`;
    let timer = null;
    const button = element("button", { type: "button", class: "play", "aria-label": "Play", onclick: () => (timer ? stop() : start()) });
    const slider = element("input", { type: "range", id, min: 0, max: count - 1, step: 1, value: first });
    const shown = element("output", { for: id });
    const show = (index, playing) => {
      slider.value = index;
      shown.textContent = print(index);
      slider.setAttribute("aria-valuetext", print(index));
      slider.style.setProperty("--done", `${(index / (count - 1)) * 100}%`);
      change(index, playing);
    };
    function start() {
      button.setAttribute("aria-label", "Pause");
      button.classList.add("on");
      const next = () => {
        if (visible() && !document.hidden) {
          const index = +slider.value + 1;
          if (index >= count && !loop) return stop();
          show(index % count, true);
        }
        timer = setTimeout(next, pause);
      };
      timer = setTimeout(next, 0);
    }
    function stop() {
      clearTimeout(timer);
      timer = null;
      button.setAttribute("aria-label", "Play");
      button.classList.remove("on");
    }
    slider.addEventListener("input", () => (stop(), show(+slider.value, false)));
    home.append(element("div", { class: "player" }, button, element("div", {}, element("label", { for: id, text: name }), shown, slider)));
    slider.style.setProperty("--done", `${(first / (count - 1)) * 100}%`);
    shown.textContent = print(first);
    return { stop, show: (index) => show(index, false) };
  }

  /** A slider for one number. */
  function dial(home, { name, low, high, step, value, print, change }) {
    const id = `slider-${++ids}`;
    const slider = element("input", { type: "range", id, min: low, max: high, step, value });
    const shown = element("output", { for: id, text: print(value) });
    const show = (v) => {
      slider.value = v;
      shown.textContent = print(v);
      slider.setAttribute("aria-valuetext", print(v));
      slider.style.setProperty("--done", `${((clamp(v, low, high) - low) / (high - low)) * 100}%`);
    };
    show(value);
    slider.addEventListener("input", () => (show(+slider.value), change(+slider.value)));
    home.append(element("div", { class: "player" }, element("div", {}, element("label", { for: id, text: name }), shown, slider)));
    return show;
  }

  /** Buttons of which one is chosen. */
  function choice(home, name, options, chosen, change) {
    const group = element("div", { class: "choice", role: "group", "aria-label": name });
    const mark = (value) => [...group.children].forEach((b, i) => b.setAttribute("aria-pressed", options[i][0] === value));
    for (const [value, text] of options) {
      group.append(element("button", { type: "button", text, onclick: () => (mark(value), change(value)) }));
    }
    mark(chosen);
    home.append(group);
    return mark;
  }

  /** A legend that is a table: a row per line of the plot, with its values at the cursor.
      With `toggle`, the name of a row is a button that hides or shows the line. */
  function seriesTable(home, { caption, columns, rows, toggle }) {
    const body = element("tbody");
    const cells = {};
    for (const { name, colour, mark = "" } of rows) {
      const key = element("i", { class: `key ${mark}` }); // "" is a line; or "band", "band pale", "ring"
      const paint = () => (key.style.color = onGround(colour, home));
      paint();
      watchers.add(paint);
      const label = toggle
        ? element("button", { type: "button", "aria-pressed": "true", onclick: (e) => {
            const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
            e.currentTarget.setAttribute("aria-pressed", on);
            e.currentTarget.closest("tr").classList.toggle("off", !on);
            toggle(name, on);
          } }, key, name)
        : element("span", {}, key, name);
      cells[name] = columns.map(() => element("td"));
      body.append(element("tr", {}, element("th", { scope: "row" }, label), ...cells[name]));
    }
    const head = element("thead", {}, element("tr", {}, element("th", { scope: "col", text: rows.heading ?? "Map" }), ...columns.map((text) => element("th", { scope: "col", text }))));
    home.append(element("table", { class: "series" }, element("caption", { text: caption }), head, body));
    return (name, values) => values.forEach((text, i) => (cells[name][i].textContent = text));
  }

  /** Shares as bars: `[[name, colour], …]`. Returns a function that sets them, from 0 to 1. */
  function bars(home, caption, names) {
    const rows = names.map(([name, colour]) => {
      const [bar, value] = [element("i"), element("b")];
      const paint = () => (bar.style.background = onGround(colour, home));
      paint();
      watchers.add(paint);
      home.append(element("div", { class: "bar" }, element("span", { text: name }), value, element("div", {}, bar)));
      return (share) => ((bar.style.width = `${100 * share}%`), (value.textContent = `${(100 * share).toFixed(share < 0.1 ? 1 : 0)} %`));
    });
    home.prepend(element("p", { class: "label", text: caption }));
    return (shares) => shares.forEach((share, i) => rows[i](share));
  }

  /** A value that several plots share, such as the depth of a cursor. `listen` hears each change. */
  const stores = {};
  function shared(name, first) {
    return (stores[name] ??= {
      value: first,
      ears: [],
      listen(ear) { this.ears.push(ear); },
      set(value) {
        this.value = { ...this.value, ...value };
        this.ears.forEach((ear) => ear(this.value));
      },
    });
  }

  /** A plain table: a heading row, then rows of text. */
  function table(home, caption, columns, rows) {
    const cell = (text, i) => (i ? element("td", { text }) : element("th", { scope: "row", text }));
    home.append(
      element("table", {}, element("caption", { text: caption }),
        element("thead", {}, element("tr", {}, ...columns.map((text) => element("th", { scope: "col", text })))),
        element("tbody", {}, ...rows.map((row) => element("tr", {}, ...row.map(cell))))),
    );
  }

  /** The value under the cursor in large type, and where it is. */
  function readout(home) {
    const [value, where] = [element("b"), element("span")];
    home.append(value, where);
    return (large, small) => {
      // a number and its unit stay on one line
      const joined = (text) => text.replace(/(\d) (%|°C|cm|m|km|Sv|kg\/h)(?![\w/])/g, "$1\u00a0$2");
      value.textContent = joined(large);
      where.textContent = joined(small);
    };
  }

  /* Lines that cross must differ for every reader, colour-blind ones too. These steps passed the
     dataviz validator, all pairs, on white and on the dark ground: [on light, on dark]. */
  const STEPS = {
    "#257de0": ["#257de0", "#4b9bf5"], "#6a4ce2": ["#5b33df", "#8557f2"],
    "#d95f02": ["#d95f02", "#e8731a"], "#b0227f": ["#b0227f", "#d85aa6"], "#1b6fb8": ["#1b6fb8", "#4f9fe6"],
    "#191919": ["#0c1d33", "#eef2f7"], "#666666": ["#666666", "#aebccd"], "#b2182b": ["#b2182b", "#f0587a"], "#c0392b": ["#c0392b", "#f0705f"],
    // three steps of blue, from faint to strong on either ground
    "#9ec5f4": ["#8bb8ef", "#3f7ac0"], "#3987e5": ["#3987e5", "#6fb0fb"], "#0d366b": ["#0d366b", "#d6e8fd"],
  };
  const watchers = new Set();
  const recolour = () => watchers.forEach((paint) => paint());
  new MutationObserver(recolour).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", recolour);
  /** The step of a line's colour for the ground it stands on. */
  function onGround(colour, where) {
    const probe = where.appendChild(document.createElement("i"));
    probe.style.color = "light-dark(#000,#fff)";
    const dark = getComputedStyle(probe).color === "rgb(255, 255, 255)";
    probe.remove();
    return STEPS[colour]?.[+dark] ?? colour;
  }

  return {
    INK, still, clamp, load, axis, linearTicks, longitude, latitude, date, minus, field, paint, contours, drawContours,
    colourScale, stepScale, colourBar, markBar, arrow, Plot, drift, path, Flow, frames, element, player, dial,
    choice, seriesTable, table, bars, readout, onGround, shared, labelContour, land,
    Globe, EE, polar, turn,
  };
})();
