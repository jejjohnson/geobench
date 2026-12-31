/* The section Ridge plots. */
"use strict";

{
  const {
    clamp, axis, longitude, date, minus, Plot, player, dial, seriesTable, readout, onGround, read, signed,
    nearestIn, turn, BLUE,
  } = { ...Geo, ...Common };

  /** Ridges on one panel, the first at the top. Each row hides a little of the one behind it. */
  function ridges(panel, { curves, grid, quarters, colours, behind, names }) {
    const { ctx, plot } = panel;
    const n = curves.shape[1];
    const x = Array.from({ length: n }, (_, k) => grid[0] + (k * (grid[1] - grid[0])) / (n - 1));
    const [ground, ink] = [plot.colour("ground"), plot.colour("ink")];
    panel.clip(() => names.forEach((_, row) => {
      const top = Float32Array.from(curves.subarray(row * n, (row + 1) * n), (v) => v - row);
      const [low, middle, high] = quarters[row];
      panel.area(x, top, { base: -row, colour: ground, alpha: 0.78 });
      panel.area(x, top, { base: -row, colour: colours[row], alpha: 0.45 });
      ctx.save();
      ctx.beginPath();
      ctx.rect(panel.px(low), panel.top, panel.px(high) - panel.px(low), panel.height);
      ctx.clip();
      panel.area(x, top, { base: -row, colour: colours[row], alpha: 0.75 });
      ctx.restore();
      const k = clamp(Math.round(((middle - grid[0]) / (grid[1] - grid[0])) * (n - 1)), 0, n - 1);
      panel.line([middle, middle], [-row, top[k]], { colour: ground, width: 2 });
      panel.line(x, top, { colour: ink, width: 1.5 });
      if (behind) panel.line(x, Float32Array.from(behind.subarray(row * n, (row + 1) * n), (v) => v - row), { colour: ink, width: 1.4, dash: [5, 4] });
    }));
  }
  /** Curves that already have a zero line, filled above it and, with `below`, under it. */
  function stacked(panel, x, curves, { overlap, above, below }) {
    const n = curves.shape[1];
    const rows = curves.shape[0];
    const ground = panel.plot.colour("ground");
    panel.clip(() => {
      for (let row = 0; row < rows; row++) {
        const top = Float32Array.from(curves.subarray(row * n, (row + 1) * n), (v) => overlap * v - row);
        for (const [side, colour] of [[1, above], [-1, below]]) {
          if (!colour) continue;
          panel.area(x, top, { base: -row, side, colour: ground, alpha: 0.8 });
          panel.area(x, top, { base: -row, side, colour, alpha: 0.5 });
        }
        panel.line(x, top, { colour: panel.plot.colour("ink"), width: 1.3 });
      }
    });
  }
  /** The vertical axis: a named line for each row, and room for the first ridge. */
  const rowAxis = (names, overlap, more = 0.35) => axis({ from: -(names.length - 1) - more, to: overlap + 0.1, ticks: names.map((_, i) => -i), minors: [], format: (v) => names[Math.round(-v)].replace("-", "–") });
  const rowAt = (y, names) => clamp(Math.round(-y + 0.35), 0, names.length - 1);
  /** The outline of one row again, for the row at the cursor. */
  function outline(panel, { curves, grid }, row, colour) {
    const n = curves.shape[1];
    const x = Array.from({ length: n }, (_, k) => grid[0] + (k * (grid[1] - grid[0])) / (n - 1));
    panel.clip(() => panel.line(x, Float32Array.from(curves.subarray(row * n, (row + 1) * n), (v) => v - row), { colour, width: 3.2 }));
  }
  /** A line through every ridge with a grip on it. */
  function grip(panel, x) {
    const { ctx, plot } = panel;
    const p = panel.px(x);
    ctx.fillStyle = plot.colour("hot");
    ctx.fillRect(p - 1, panel.top, 2, panel.height);
    ctx.beginPath();
    ctx.roundRect(p - 5, panel.top + 8, 10, 28, 5);
    ctx.fill();
  }

  /** Ridges with a threshold to drag, and the share past it at the end of each row. */
  function withThreshold(at, data, { label, head, unit, digits, low, high, step, words }) {
    let mark = data.mark;
    let row = data.names.length - 1;
    const show = readout(at.read);
    const share = (i) => data.above[i][nearestIn(data.marks, mark)];
    const plot = new Plot(at.stage, {
      label, stretch: true,
      height: (width) => (width < 520 ? 470 : clamp(innerHeight * 0.84, 560, 740)),
      draw(plot) {
        const [left, right] = plot.narrow ? [52, 52] : [64, 74];
        const panel = plot.panel("main", { left, top: 12, width: plot.width - left - right, height: plot.height - 64 }, axis({ from: data.xlim[0], to: data.xlim[1], label: data.label }), rowAxis(data.names, data.overlap), { apartX: 45 });
        panel.grid();
        ridges(panel, data);
        panel.frame({ box: false });
        head.forEach((text, i) => plot.write(text, panel.right + 10, panel.py(1) - 16 + 17 * i));
      },
      over(plot) {
        const { main } = plot.panels;
        outline(main, data, row, plot.colour("hot"));
        grip(main, mark);
        const late = main.px(mark) > main.right - 62; // no room for the number on the right
        plot.write(`${mark > 0 && unit.plus ? "+" : ""}${minus(mark.toFixed(digits))} °C`, main.px(mark) + (late ? -10 : 10), main.top + 12, { align: late ? "right" : "left", colour: "ink", weight: 650, halo: plot.colour("ground") });
        data.names.forEach((_, i) => plot.write(`${share(i).toFixed(0)} %`, main.right + 10, main.py(-i), { middle: true, colour: i === row ? "hot" : "ink", weight: i === row ? 700 : 500 }));
        const [a, middle, b] = data.quarters[row];
        show(`${share(row).toFixed(0)} %`, words(data.names[row], minus(mark.toFixed(digits)), ...[middle, a, b].map((v) => minus(v.toFixed(1))), row));
      },
      handles: (plot) => [{ panel: "main", px: plot.panels.main.px(mark), py: plot.panels.main.top + 22, move: (x) => set(x) }],
      point: (_, x, y) => { row = rowAt(y, data.names); },
      step(dx, dy) {
        if (dx) set(mark + dx * step);
        row = clamp(row - Math.sign(dy), 0, data.names.length - 1);
      },
    });
    const set = (v) => {
      mark = clamp(Math.round(v / step) * step, low, high);
      move(mark);
      plot.redrawOver();
    };
    const move = dial(at.controls, { name: "Threshold", low, high, step, value: mark, print: (v) => `${unit.plus && v > 0 ? "+" : ""}${minus(v.toFixed(digits))} °C`, change: set });
  }

  PLOTS["ridge-decades"] = async (at) => {
    const data = await read("ridge-decades");
    withThreshold(at, data, {
      label: "The spread of summer daily highs in Madrid for each decade, with a threshold", head: ["Days", "above"], unit: {}, digits: 1, low: 26, high: 40, step: 0.5,
      words: (name, mark, middle, a, b, row) => `of the summer days of the ${name} were hotter than ${mark} °C. The middle day had ${middle} °C, and half of all days lay between ${a} and ${b} °C, from ${data.days[row].toLocaleString("en")} days.`,
    });
  };

  PLOTS["ridge-ocean"] = async (at) => {
    withThreshold(at, await read("ridge-ocean"), {
      label: "The spread of ocean temperature against 1951 to 1980 for each decade, with a threshold", head: ["Ocean", "above"], unit: { plus: true }, digits: 1, low: -1, high: 3, step: 0.1,
      words: (name, mark, middle, a, b) => `of the ocean in the ${name} was more than ${mark} °C above the mean of 1951 to 1980. The middle value was ${middle} °C, and half lay between ${a} and ${b} °C.`,
    });
  };

  /* ---------- ridges by season ---------- */

  PLOTS["ridge-seasons"] = async (at) => {
    const { seasons } = await read("ridge-seasons");
    const { names, overlap } = seasons[0];
    let row = names.length - 1;
    const show = readout(at.read);
    const boxes = (width) => {
      const columns = width < 760 ? 2 : 4;
      const [left, gap] = [52, width < 520 ? 14 : 24];
      const each = (width - left - 10 - gap * (columns - 1)) / columns;
      const tall = columns === 2 ? 300 : clamp(innerHeight * 0.58, 400, 520);
      const step = tall + 74;
      return { columns, height: (4 / columns) * step, boxes: seasons.map((_, i) => ({ left: left + (i % columns) * (each + gap), top: 24 + Math.floor(i / columns) * step, width: each, height: tall })) };
    };
    const plot = new Plot(at.stage, {
      label: "The spread of daily highs in Madrid for each decade, in winter, spring, summer and autumn",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        seasons.forEach((season, i) => {
          const panel = plot.panel(`season${i}`, size.boxes[i], axis({ from: season.xlim[0], to: season.xlim[1], label: "Daily high [°C]" }), rowAxis(names, overlap), { apartX: 40 });
          panel.grid();
          ridges(panel, season);
          panel.frame({ box: false, y: i % size.columns === 0 });
          plot.write(season.name, panel.left, panel.top - 21, { colour: "ink", weight: 650 });
        });
      },
      over(plot) {
        const middles = seasons.map((season, i) => {
          const panel = plot.panels[`season${i}`];
          outline(panel, season, row, plot.colour("hot"));
          const middle = season.quarters[row][1];
          plot.write(`${middle.toFixed(1)}°`, panel.right, panel.top - 21, { align: "right", colour: "hot", weight: 700 });
          return middle;
        });
        show(names[row], `The middle day had ${middles.map((m, i) => `${m.toFixed(1)} °C in ${seasons[i].name.toLowerCase()}`).join(", ").replace(/, ([^,]*)$/, " and $1")}.`);
      },
      point: (_, x, y) => { row = rowAt(y, names); },
      step(dx, dy) { row = clamp(row + dx - dy, 0, names.length - 1); },
    });
  };

  /* ---------- ridges by month ---------- */

  PLOTS["ridge-months"] = async (at) => {
    const data = await read("ridge-months");
    const long = "January February March April May June July August September October November December".split(" ");
    let row = 5;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "Daily highs in the month at the cursor, in °C", columns: ["Middle day", "Middle half"],
      rows: Object.assign([{ name: "1995–2024", colour: BLUE, mark: "band" }, { name: "1950–1979", colour: "#191919", mark: "dash" }], { heading: "Years" }),
    });
    const plot = new Plot(at.stage, {
      label: "The spread of daily highs in Madrid for each month, now and before", stretch: true,
      height: (width) => (width < 520 ? 520 : clamp(innerHeight * 0.88, 600, 780)),
      draw(plot) {
        const [left, right] = plot.narrow ? [38, 56] : [48, 74];
        const panel = plot.panel("main", { left, top: 12, width: plot.width - left - right, height: plot.height - 64 }, axis({ from: data.xlim[0], to: data.xlim[1], label: "Daily high in Madrid [°C]" }), rowAxis(data.names, data.overlap));
        panel.grid();
        ridges(panel, { ...data, colours: data.colours.map((c) => onGround(c, at.stage)) });
        panel.frame({ box: false });
        ["Median", "change"].forEach((text, i) => plot.write(text, panel.right + 10, panel.py(1) - 16 + 17 * i));
      },
      over(plot) {
        const { main } = plot.panels;
        outline(main, data, row, plot.colour("hot"));
        data.notes.forEach((note, i) => plot.write(note, main.right + 10, main.py(-i), { middle: true, colour: i === row ? "hot" : "ink", weight: i === row ? 700 : 500 }));
        const put = (name, [a, middle, b]) => fill(name, [minus(middle.toFixed(1)), minus(`${a.toFixed(1)} to ${b.toFixed(1)}`)]);
        put("1995–2024", data.quarters[row]);
        put("1950–1979", data.before[row]);
        show(`${data.notes[row]} °C`, `is how much the middle day of ${long[row]} has changed`);
      },
      point: (_, x, y) => { row = rowAt(y, data.names); },
      step(dx, dy) { row = clamp(row + dx - dy, 0, 11); },
    });
  };

  /* ---------- errors by lead time ---------- */

  PLOTS["ridge-errors"] = async (at) => {
    const data = await read("ridge-errors");
    let row = 4;
    let mark = 3;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "The spread of forecast errors for each lead time, and the spread that the forecast stated", stretch: true,
      height: (width) => (width < 520 ? 480 : clamp(innerHeight * 0.84, 560, 740)),
      draw(plot) {
        const [left, right] = plot.narrow ? [58, 46] : [74, 66];
        const panel = plot.panel("main", { left, top: 12, width: plot.width - left - right, height: plot.height - 64 }, axis({ from: data.xlim[0], to: data.xlim[1], label: data.label }), rowAxis(data.names, data.overlap));
        panel.spans([[-mark, mark]], plot.colour("warm"));
        panel.grid();
        ridges(panel, { ...data, colours: data.colours.map((c) => onGround(c, at.stage)) });
        panel.line([0, 0], [panel.y.low, panel.y.high], { colour: plot.colour("ink"), width: 1.4, dash: [2, 4] });
        panel.frame({ box: false });
        plot.write("RMSE", panel.right + 10, panel.py(1) - 6);
        data.notes.forEach((note, i) => plot.write(note, panel.right + 10, panel.py(-i), { middle: true, colour: "ink" }));
      },
      over(plot) {
        const { main } = plot.panels;
        outline(main, data, row, plot.colour("hot"));
        for (const x of [-mark, mark]) (plot.ctx.fillStyle = plot.colour("hot")), plot.ctx.fillRect(main.px(x) - 1, main.top, 2, main.height);
        grip(main, mark);
        const k = nearestIn(data.marks, mark);
        const [real, stated] = [data.within.measured[row][k], data.within.stated[row][k]];
        fill("Measured", [data.rmse.measured[row].toFixed(2), `${real.toFixed(0)} %`]);
        fill("Stated", [data.rmse.stated[row].toFixed(2), `${stated.toFixed(0)} %`]);
        show(`${real.toFixed(0)} % within ${mark.toFixed(1)} Sv`, `of the forecasts ${data.names[row]} ahead. The forecast itself expected ${stated.toFixed(0)} %.`);
      },
      handles: (plot) => [{ panel: "main", px: plot.panels.main.px(mark), py: plot.panels.main.top + 22, move: (x) => set(Math.abs(x)) }],
      point: (_, x, y) => { row = rowAt(y, data.names); },
      step(dx, dy) {
        if (dx) set(mark + dx / 2);
        row = clamp(row - Math.sign(dy), 0, data.names.length - 1);
      },
    });
    const set = (v) => {
      mark = clamp(Math.round(v * 2) / 2, 0.5, 8);
      move(mark);
      plot.redraw();
    };
    const move = dial(at.controls, { name: "Count errors smaller than", low: 0.5, high: 8, step: 0.5, value: mark, print: (v) => `${v.toFixed(1)} Sv`, change: set });
    const fill = seriesTable(at.controls, {
      caption: "At the lead time at the cursor: the typical error (RMSE) in Sv, and the share between the two orange lines", columns: ["RMSE", "Between"],
      rows: Object.assign([{ name: "Measured", colour: BLUE, mark: "band" }, { name: "Stated", colour: "#191919", mark: "dash" }], { heading: "Errors" }),
    });
  };

  /* ---------- stacked spectra ---------- */

  PLOTS["ridge-spectra"] = async (at) => {
    const data = await read("ridge-spectra");
    const { period, names, inertial, overlap, curves } = data;
    const n = period.length;
    let row = 6;
    let column = nearestIn(period, inertial[row]);
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Spectra of currents that turn clockwise for twelve bands of latitude, with the inertial period", stretch: true,
      height: (width) => (width < 520 ? 500 : clamp(innerHeight * 0.86, 580, 760)),
      draw(plot) {
        const left = plot.narrow ? 62 : 78;
        const panel = plot.panel("main", { left, top: 12, width: plot.width - left - 14, height: plot.height - 64 },
          axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: [0.6, 1, 2, 5, 10, 20], minors: [0.7, 0.8, 0.9, 3, 4, 6, 7, 8, 9, 30], format: String, label: data.label }), rowAxis(names, overlap));
        panel.grid();
        stacked(panel, period, curves, { overlap, above: onGround(BLUE, at.stage) });
        panel.points(inertial, inertial.map((_, i) => -i), { fill: "#f47230", edge: plot.colour("ink"), size: 5.5, width: 1.5 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const line = Float32Array.from(curves.subarray(row * n, (row + 1) * n), (v) => overlap * v - row);
        main.cross(period[column]);
        main.clip(() => main.line(period, line, { colour: plot.colour("hot"), width: 3.2 }));
        main.points([period[column]], [line[column]], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5, width: 2 });
        const part = 100 * curves[row * n + column];
        show(`${period[column].toFixed(period[column] < 3 ? 2 : 1)} days`, `at ${names[row].replace("-", "–")}. The energy there is ${part.toFixed(0)} % of that row's peak. The Earth's rotation alone would turn the water once in ${inertial[row].toFixed(2)} days.`);
      },
      point(_, x, y) {
        row = rowAt(y, names);
        column = nearestIn(period, x, Math.log);
      },
      step(dx, dy) {
        // the periods may run down the list, and right is always longer
        column = clamp(column + dx * Math.sign(period.at(-1) - period[0]), 0, n - 1);
        row = clamp(row - Math.sign(dy), 0, names.length - 1);
      },
    });
  };

  /* ---------- stacked sections ---------- */

  PLOTS["ridge-lines"] = async (at) => {
    const data = await read("ridge-lines");
    const { curves, names, overlap, height, lon, days } = data;
    const [rows, n] = curves.shape;
    const x = Array.from({ length: n }, (_, k) => lon[0] + (k * (lon[1] - lon[0])) / (n - 1));
    const scaled = Object.assign(curves.map((v) => v / height), { shape: curves.shape });
    let row = 18;
    let spot = -62;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Sea level along 34 degrees north, one curve a week from April to October 2017", stretch: true,
      height: (width) => (width < 520 ? 520 : clamp(innerHeight * 0.88, 600, 780)),
      draw(plot) {
        const [left, right] = plot.narrow ? [54, 56] : [64, 66];
        const panel = plot.panel("main", { left, top: 8, width: plot.width - left - right, height: plot.height - 60 },
          axis({ from: lon[0], to: lon[1], ticks: [-64, -62, -60, -58, -56], minors: Array.from({ length: 19 }, (_, i) => -64.5 + i / 2), format: (v) => longitude(v), label: data.label }),
          axis({ from: -rows - 1.5, to: overlap + 0.1, ticks: names.flatMap((name, i) => (name ? [-i] : [])), minors: [], format: (v) => names[Math.round(-v)] }));
        panel.grid();
        stacked(panel, x, scaled, { overlap, above: onGround(data.colours[0], at.stage), below: onGround(data.colours[1], at.stage) });
        panel.frame({ box: false });
        // a bar of known height in place of a vertical axis
        const { ctx } = plot;
        ctx.fillStyle = plot.colour("ink");
        ctx.fillRect(panel.right + 10, panel.py(0), 2.5, panel.py(-overlap) - panel.py(0));
        plot.write(`${height} m`, panel.right + 17, panel.py(-overlap / 2), { middle: true, colour: "ink" });
      },
      over(plot) {
        const { main } = plot.panels;
        const line = Float32Array.from(scaled.subarray(row * n, (row + 1) * n), (v) => overlap * v - row);
        const k = clamp(Math.round(((spot - lon[0]) / (lon[1] - lon[0])) * (n - 1)), 0, n - 1);
        const v = curves[row * n + k];
        main.clip(() => {
          main.line(x, line, { colour: plot.colour("ground"), width: 6 });
          main.line(x, line, { colour: plot.colour("hot"), width: 3.2 });
        });
        main.points([x[k]], [line[k]], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5.5, width: 2 });
        show(`${signed(v, 2)} m`, `${v >= 0 ? "above" : "below"} the mean of the year at ${longitude(x[k], 1)}, ${date(days[row])}`);
      },
      point(_, lon0, y) {
        spot = lon0;
        const next = clamp(Math.round(-y + 0.3), 0, rows - 1);
        if (next !== row) (row = next), move.show(row);
      },
      step(dx, dy) {
        spot = clamp(spot + dx / 10, ...lon);
        if (dy) move.show(clamp(row - Math.sign(dy), 0, rows - 1));
      },
    });
    const move = player(at.controls, { name: "Week", count: rows, first: row, pause: 330, visible: () => plot.visible, print: (i) => date(days[i]), change(i) { row = i; plot.redrawOver(); } });
  };
}
