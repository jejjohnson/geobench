/* What the plots share: the space around a map, its axes, colours of methods, and small words.
   Each file in this folder adds its plots to PLOTS: a function that reads its data, makes its
   canvas and its controls, and is called once, when the reader scrolls near it. Its argument
   `at` holds the places it may fill: stage (the drawing), read (the value under the cursor),
   controls, table and more (tables), when (a title). */
"use strict";

const PLOTS = {};

const Common = (() => {
  const { clamp, load, axis, longitude, latitude, minus } = Geo;

  const cache = {};
  const read = (name) => (cache[name] ??= load(name));

  /** The space around a map, and the box of its colour bar: beside it, or below on a phone. */
  function mapBox(width, { lon, lat }, above = 8) {
    const narrow = width < 520;
    const [left, right, below] = narrow ? [42, 10, 86] : [54, 92, 32];
    // one kilometre is as long eastward as northward
    const tall = (lat[1] - lat[0]) / ((lon[1] - lon[0]) * Math.cos((((lat[0] + lat[1]) / 2) * Math.PI) / 180));
    const most = clamp(innerHeight * 0.9, 560, 900) - above - below;
    const height = Math.round(Math.min((width - left - right) * tall, most));
    const box = { left, top: above, width: Math.round(height / tall), height };
    const bar = narrow
      ? { left: left, top: above + height + 38, width: box.width, height: 11 }
      : { left: left + box.width + 20, top: above + height * 0.08, width: 13, height: height * 0.84 };
    return { box, bar, height: above + height + below };
  }
  /** Degrees on both axes: a tick every `step`, and minor lines at a quarter of it, or a fifth.
      `east`: other ticks for the longitude, where two small maps would run into each other. */
  const mapAxes = ({ lon, lat }, step = 2, east) => {
    const minor = step / (step === 1 || step === 5 ? 5 : 4);
    const every = (step) => ([a, b]) => Array.from({ length: Math.floor(b / step) - Math.ceil(a / step) + 1 }, (_, i) => (Math.ceil(a / step) + i) * step);
    return [
      axis({ from: lon[0], to: lon[1], ticks: east || every(step)(lon), minors: every(minor)(lon), format: (v) => longitude(v) }),
      axis({ from: lat[0], to: lat[1], ticks: every(step)(lat), minors: every(minor)(lat), format: (v) => latitude(v) }),
    ];
  };
  const place = (x, y) => `${latitude(y, 1)} ${longitude(x, 1)}`;

  /** The boxes of two maps with one frame, side by side or one above the other, each with a flat
      colour bar below it (or one bar for both, `one`). */
  function pairBox(width, { lon, lat }, { stacked = false, one = false } = {}) {
    const narrow = width < 520;
    const [left, right, gap, above] = [narrow ? 42 : 54, narrow ? 8 : 12, narrow ? 10 : 34, 28];
    const tall = (lat[1] - lat[0]) / ((lon[1] - lon[0]) * Math.cos((((lat[0] + lat[1]) / 2) * Math.PI) / 180));
    let each = stacked ? width - left - right : (width - left - right - gap) / 2;
    if (!stacked) each = Math.min(each, clamp(innerHeight * 0.68, 420, 640) / tall);
    const height = Math.round(each * tall);
    const row = height + above + 104;
    const boxes = [0, 1].map((i) => ({ left: left + (stacked ? 0 : i * (each + gap)), top: above + (stacked ? i * row : 0), width: each, height }));
    const bars = boxes.map((b) => ({ left: b.left, top: b.top + height + 36, width: stacked ? Math.min(each, 420) : each, height: 11 }));
    return { boxes, bar: one ? [{ ...bars[0], width: 2 * each + gap }] : bars, height: above + height + 84 + (stacked ? row : 0) };
  }
  /** The cell of a map under a place, as its row-by-column index. */
  const cellOf = (one, x, y) => clamp(Math.round(one.row(y)), 0, one.ny - 1) * one.nx + clamp(Math.round(one.column(x)), 0, one.nx - 1);
  /** Arrow keys on a map: a step of the grid. */
  const walker = (cursor, { lon, lat }, step = 0.1) => (dx, dy) => {
    cursor.x = clamp(cursor.x + dx * step, ...lon);
    cursor.y = clamp(cursor.y + dy * step, ...lat);
  };
  const signed = (v, digits) => {
    const text = v.toFixed(digits);
    return +text ? minus(`${v > 0 ? "+" : ""}${text}`) : text.replace("-", ""); // zero has no sign
  };

  /** Currents as arrows every `every` degrees; `metre` is the length of 1 m/s in pixels. */
  function quiver(panel, { east, north, lon, lat }, every, metre) {
    for (let y = Math.ceil(lat[0]) + every / 2; y < lat[1]; y += every) {
      for (let x = Math.ceil(lon[0]) + every / 2; x < lon[1]; x += every) {
        const [u, v] = [east.at(x, y), north.at(x, y)];
        if (u === u && v === v) Geo.arrow(panel.ctx, panel.px(x), panel.py(y), u * metre, -v * metre, Geo.INK, 1.4);
      }
    }
  }
  /** The arrow of known length, above the right end of a map. */
  function quiverKey(panel, metre) {
    const { plot } = panel;
    plot.write("1 m/s", panel.right, panel.top - 20, { align: "right" });
    Geo.arrow(plot.ctx, panel.right - 44 - metre, panel.top - 13, metre, 0, plot.colour("ink"), 1.4);
  }
  const BLUE = "#257de0";
  const COLOURS = { DUACS: "#257de0", MIOST: "#f47230", NeurOST: "#00b894", "4DVarNet": "#6a4ce2" };
  const RAISED = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];
  /** 0.000123 as "1.2 × 10⁻⁴", and plain numbers from 0.1 to 1000. */
  function small(v) {
    if (v >= 0.1 && v < 1000) return String(+v.toPrecision(2));
    const e = Math.floor(Math.log10(v));
    return `${(v / 10 ** e).toFixed(1)} × 10${e < 0 ? "⁻" : ""}${[...String(Math.abs(e))].map((c) => RAISED[c]).join("")}`;
  }

  /** The index of the value nearest to `v` in a sorted list, or in any list; `of` maps both first. */
  const nearestIn = (list, v, of = (a) => a) => list.reduce((best, one, i) => (Math.abs(of(one) - of(v)) < Math.abs(of(list[best]) - of(v)) ? i : best), 0);
  /** A score and its unit, if it has one. A small score keeps two digits that count. */
  const amount = (v, unit) => `${v.toFixed(Math.abs(v) < 0.1 ? 3 : 2)}${unit ? ` ${unit}` : ""}`;
  const monthOf = (day) => new Date(day * 86400000).toLocaleDateString("en-GB", { timeZone: "UTC", month: "long", year: "numeric" });

  /** Red above zero, blue below it, and darker past a threshold on either side. */
  function departures(panel, x, y, mark) {
    panel.clip(() => {
      for (const [side, pale, dark] of [[1, "#e9b3a5", "#b2182b"], [-1, "#a9c6e6", "#2166ac"]]) {
        panel.area(x, y, { side, colour: pale });
        // cut at the threshold, so that only what lies past it is dark
        panel.ctx.save();
        panel.ctx.beginPath();
        const edge = panel.py(side * mark);
        side > 0 ? panel.ctx.rect(panel.left, panel.top, panel.width, edge - panel.top) : panel.ctx.rect(panel.left, edge, panel.width, panel.bottom - edge);
        panel.ctx.clip();
        panel.area(x, y, { side, colour: dark });
        panel.ctx.restore();
      }
    });
    panel.line([x[0], x.at(-1)], [0, 0], { colour: panel.plot.colour("ink"), width: 1 });
  }

  /** What the maps of the whole world share: their size, and a globe that turns under the
      pointer or with a slider. While it turns, the cells are drawn coarser. */
  function spinning(at, { centre, coarse }) {
    const boxes = (width) => {
      const most = Math.min(width - 4, clamp(innerHeight * 0.74, 420, 760) / 0.4867);
      const left = (width - most) / 2;
      const tall = most * 0.4867;
      const bar = Math.min(most * 0.62, 520);
      return { globe: { left, top: 4, width: most }, bar: { left: (width - bar) / 2, top: tall + 24, width: bar, height: 11 }, height: tall + 78 };
    };
    let [plot, set, was, rest] = [null, null, null, 0];
    const turning = {
      centre, detail: 1, moving: false,
      to(next) {
        turning.centre = Geo.turn(next);
        turning.detail = coarse;
        clearTimeout(rest);
        rest = setTimeout(() => ((turning.detail = 1), plot.redraw()), 180);
        plot.redraw();
      },
      drag(moved) {
        const before = was ?? 0;
        was = moved;
        if (moved === before) return;
        turning.moving = true;
        turning.to(turning.centre - ((moved - before) / plot.panels.globe.width) * 360);
        set(Math.round((turning.centre + 360) % 360));
      },
      release() {
        was = null;
        turning.moving = false;
      },
      start(on) {
        plot = on;
        plot.top.style.touchAction = "pan-y";
        const print = (v) => (v % 180 ? longitude(Geo.turn(v)) : `${v % 360}°`);
        set = Geo.dial(at.controls, { name: "Longitude in the middle", low: 0, high: 360, step: 5, value: centre, print, change: turning.to });
      },
    };
    return { boxes, turning };
  }

  /** The inverse of a panel's axis, along its top: a wavelength over a wavenumber, or a period
      over a frequency. */
  function inverseAxis(panel, values, label) {
    const { plot, ctx } = panel;
    ctx.fillStyle = plot.colour("soft");
    ctx.fillRect(panel.left, panel.top, panel.width, 1);
    let last = -99;
    for (const v of values) {
      const x = panel.px(1 / v);
      if (x > panel.right + 1 || x < panel.left - 1) continue;
      ctx.fillRect(Math.round(x), panel.top - 5, 1, 5);
      if (x - last < 30) continue;
      last = x;
      plot.write(String(v), x, panel.top - 22, { align: "center", keep: true });
    }
    plot.write(label, panel.left + panel.width / 2, panel.top - 44, { align: "center", colour: "ink" });
  }

  /** Lines over one shared axis, in one panel or more below each other, with one cursor through
      all of them and a table of the lines. `colours` names the lines. Each panel holds
      `lines: { name: values }`, and may draw `under` its lines and `above` them; `over` draws with
      the cursor. `cells(name, i)` fills the table, and `read(i)` the large value.
      Returns the plot, and the index under the cursor. */
  function linePlot(at, { label, xs, x, inverse, panels, colours, dashed = [], caption, columns, heading, cells, read, first, small = 440, tall = 0.76, dots = false }) {
    const names = Object.keys(colours);
    const hidden = new Set();
    const now = { i: first, plot: null, hidden };
    const show = Geo.readout(at.read);
    const of = x({ narrow: false }).kind === "log" ? Math.log : undefined;
    const known = (v) => v === v && v !== null && v !== undefined;
    const fill = cells && Geo.seriesTable(at.controls, {
      caption, columns,
      rows: Object.assign(names.map((name) => ({ name, colour: colours[name], mark: dashed.includes(name) ? "dash" : "" })), { heading }),
      toggle: names.length > 1 && ((name, on) => (hidden[on ? "delete" : "add"](name), now.plot.redraw())),
    });
    const tone = (name) => Geo.onGround(colours[name], at.stage);
    now.plot = new Geo.Plot(at.stage, {
      label, stretch: true,
      height: (width) => (width < 520 ? small : clamp(innerHeight * tall, 480, 720)),
      draw(plot) {
        const left = plot.narrow ? 50 : 68;
        const start = inverse ? 52 : panels[0].title ? 28 : 10;
        const gap = panels.some(({ title }) => title) ? 46 : 26;
        const room = plot.height - start - 54 - gap * (panels.length - 1);
        let top = start;
        panels.forEach((one, k) => {
          const height = room * (one.share ?? 1 / panels.length);
          const panel = plot.panel(`panel${k}`, { left, top, width: plot.width - left - 14, height }, x(plot), one.y(plot), { apartY: 36 });
          panel.grid();
          panel.clip(() => {
            one.under?.(panel);
            for (const width of [5.5, 2.5]) {
              for (const name of [...names].reverse()) {
                if (!one.lines[name] || hidden.has(name)) continue;
                const dash = dashed.includes(name) ? [7, 5] : [];
                if (width > 5 && dash.length) continue;
                panel.line(xs, one.lines[name], { colour: width > 5 ? plot.colour("ground") : tone(name), width, dash });
                if (dots && width < 5 && !dash.length) panel.points(xs, one.lines[name], { fill: tone(name), size: 3.6 });
              }
            }
          });
          one.above?.(panel);
          panel.frame({ box: false, x: k === panels.length - 1 });
          if (one.title) plot.write(one.title, left, top - 21, { colour: "ink", weight: 650 });
          if (!k && inverse) inverseAxis(panel, inverse.ticks, inverse.label);
          top += height + gap;
        });
      },
      over(plot) {
        const { i } = now;
        panels.forEach((one, k) => {
          const panel = plot.panels[`panel${k}`];
          panel.cross(xs[i]);
          one.over?.(panel, i);
          for (const name of names) {
            const v = one.lines[name]?.[i];
            if (known(v) && !hidden.has(name) && v >= panel.y.low && v <= panel.y.high) panel.points([xs[i]], [v], { fill: tone(name), edge: plot.colour("ground"), size: 5.5, width: 2 });
          }
        });
        if (cells) for (const name of names) fill(name, cells(name, i));
        show(...read(i));
      },
      point: (_, v) => { now.i = nearestIn(xs, v, of); },
      step(dx) {
        if (!dx) return false;
        now.i = clamp(now.i + dx, 0, xs.length - 1);
      },
    });
    return now;
  }

  /** Slanted lines over a shape: what they cover should not be trusted. */
  function hatch(panel, outline) {
    panel.clip((ctx) => {
      ctx.beginPath();
      outline(ctx);
      ctx.clip();
      ctx.fillStyle = "rgba(255,255,255,.6)";
      ctx.fillRect(panel.left, panel.top, panel.width, panel.height);
      ctx.beginPath();
      for (let x = panel.left - panel.height; x < panel.right; x += 14) ctx.moveTo(x, panel.bottom), ctx.lineTo(x + panel.height, panel.top);
      Object.assign(ctx, { strokeStyle: "rgba(80,88,100,.6)", lineWidth: 1 });
      ctx.stroke();
    });
  }

  /** A dot on each cell of a world map for which `marked(k)` is true. */
  function cellDots(globe, one, size, marked) {
    const { ctx } = globe;
    ctx.fillStyle = Geo.INK;
    for (let k = 0; k < one.values.length; k++) {
      if (!marked(k)) continue;
      const [px, py] = globe.to(one.across(k % one.nx), one.up(Math.floor(k / one.nx)));
      ctx.fillRect(px - size, py - size, 2 * size, 2 * size);
    }
  }

  /** A log scale for a field that holds the logarithms: one scale to paint with, one for the bar. */
  const logScale = (scale) => [Geo.colourScale({ ...scale, log: false, low: Math.log10(scale.low), high: Math.log10(scale.high) }), Geo.colourScale(scale)];

  /** Boxes for small maps or sections of one size, in rows, each with a flat colour bar below it
      (or one bar for all of them, `one`). `tall` is the height of a box over its width. */
  function tiles(width, count, { columns, tall, one = false, most = 0.6 }) {
    const narrow = width < 520;
    const [left, right, gap, above] = [narrow ? 42 : 54, 8, narrow ? 10 : 24, 28];
    const rows = Math.ceil(count / columns);
    const each = Math.min((width - left - right - gap * (columns - 1)) / columns, clamp(innerHeight * most, 300, 640) / tall);
    const height = Math.round(each * tall);
    const row = height + above + (one ? 4 : 86);
    const boxes = Array.from({ length: count }, (_, i) => ({ left: left + (i % columns) * (each + gap), top: above + Math.floor(i / columns) * row, width: each, height }));
    const all = columns * each + gap * (columns - 1);
    const bars = one ? [{ left, top: rows * row + 34, width: all, height: 11 }] : boxes.map((b) => ({ left: b.left, top: b.top + height + 34, width: each, height: 11 }));
    return { boxes, bars, height: rows * row + (one ? 88 : 0), lowest: (i) => i + columns >= count, first: (i) => i % columns === 0 };
  }
  /** The height of a map over its width, with a kilometre as long eastward as northward. */
  const tallness = ({ lon, lat }) => (lat[1] - lat[0]) / ((lon[1] - lon[0]) * Math.cos((((lat[0] + lat[1]) / 2) * Math.PI) / 180));

  /** The two words of every calibration plot, at the right side of a panel. */
  function verdicts(panel) {
    const { plot } = panel;
    const halo = plot.colour("ground");
    plot.write("too cautious", panel.right - 10, panel.top + 10, { align: "right", colour: "cautious", weight: 700, halo });
    plot.write("overconfident", panel.right - 10, panel.bottom - 26, { align: "right", colour: "overconfident", weight: 700, halo });
  }

  return { read, mapBox, mapAxes, place, pairBox, cellOf, walker, signed, small, quiver, quiverKey, nearestIn, monthOf, departures, spinning, inverseAxis,
    linePlot, hatch, cellDots, logScale, tiles, tallness, verdicts, amount, BLUE, COLOURS };
})();
