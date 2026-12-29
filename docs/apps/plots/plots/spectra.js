/* The section Spectra. */
"use strict";

{
  const {
    INK, clamp, axis, latitude, minus, field, paint, contours, drawContours, colourScale, stepScale,
    colourBar, markBar, arrow, Plot, dial, table, readout, onGround, read, signed, small, nearestIn,
    monthOf, linePlot, hatch, logScale, BLUE, COLOURS,
  } = { ...Geo, ...Common };

  const long = (v) => (v < 10 ? v.toFixed(1) : v.toFixed(0));
  const wavenumber = (data) => () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: [0.002, 0.003, 0.005, 0.01, 0.02], minors: [0.004, 0.006, 0.007, 0.008, 0.009, 0.015, 0.03], format: String, label: "Wavenumber [cycles/km]" });

  /* ---------- frequency spectrum ---------- */

  PLOTS["frequency-spectrum"] = async (at) => {
    const data = await read("frequency-spectrum");
    const { frequency, power, interval, slope } = data;
    const [low, high] = interval;
    let steep = slope.slope;
    const now = linePlot(at, {
      label: "Power of the Florida Current by frequency, with a 95 % bar and a reference slope",
      xs: frequency, first: nearestIn(frequency, 0.13, Math.log), colours: { Transport: "#191919" },
      x: () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", label: "Frequency [cycles/day]" }),
      inverse: { ticks: data.periods, label: "Period [days]" },
      panels: [{
        y: () => axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", label: data.label }),
        lines: { Transport: power },
        above(panel) {
          const { plot } = panel;
          const ends = [slope.start, slope.end];
          const heights = ends.map((f) => slope.power * (f / slope.start) ** steep);
          panel.clip(() => panel.line(ends, heights, { colour: plot.colour("soft"), width: 1.8, dash: [6, 5] }));
          plot.write(`slope ${minus(String(steep))}`, (panel.px(ends[0]) + panel.px(ends[1])) / 2 + 10, (panel.py(heights[0]) + panel.py(heights[1])) / 2, { middle: true, halo: plot.colour("ground") });
          bar(panel, ...data.bar);
          plot.write("95 %", panel.px(data.bar[0]) + 10, panel.py(data.bar[1]), { middle: true, colour: "ink" });
        },
        over: (panel, i) => bar(panel, frequency[i], power[i], panel.plot.colour("hot")),
      }],
      read: (i) => [`${long(1 / frequency[i])} days`, `hold a power of ${small(power[i])} Sv² per cycle a day. With 95 % confidence the true power lies between ${small(power[i] * low)} and ${small(power[i] * high)}, the orange bar.`],
    });
    /** The 95 % range: on a log axis it has the same length everywhere. */
    function bar(panel, x, y, colour = panel.plot.colour("ink")) {
      const { ctx } = panel;
      const [px, top, bottom] = [panel.px(x), panel.py(y * high), panel.py(y * low)];
      Object.assign(ctx, { strokeStyle: colour, lineWidth: 2.4 });
      ctx.beginPath();
      ctx.moveTo(px, top), ctx.lineTo(px, bottom);
      for (const end of [top, bottom]) ctx.moveTo(px - 5, end), ctx.lineTo(px + 5, end);
      ctx.stroke();
      panel.points([x], [y], { fill: colour, size: 4 });
    }
    dial(at.controls, { name: "Slope of the dashed line", low: -5, high: 0, step: 0.5, value: steep, print: (v) => minus(String(v)), change(v) { steep = v; now.plot.redraw(); } });
  };

  /* ---------- effective resolution ---------- */

  PLOTS["effective-resolution"] = async (at) => {
    const data = await read("effective-resolution");
    const { k, levels, maps } = data;
    const names = Object.keys(maps);
    let level = levels.indexOf(50);
    const size = (name) => maps[name].size[level];
    const now = linePlot(at, {
      label: "Score of four sea level maps by wavelength, and where each crosses the level asked for",
      xs: k, first: nearestIn(k, 0.007), colours: Object.fromEntries(names.map((name) => [name, COLOURS[name]])),
      x: wavenumber(data), inverse: { ticks: data.wavelengths, label: "Wavelength [km]" },
      panels: [{
        y: () => axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }),
        lines: Object.fromEntries(names.map((name) => [name, maps[name].score])),
        above(panel) {
          const { plot } = panel;
          const y = levels[level] / 100;
          panel.line(data.xlim, [y, y], { colour: plot.colour("ink"), width: 1.4 });
          for (const name of names) if (size(name) && !now?.hidden.has(name)) panel.points([1 / size(name)], [y], { fill: onGround(COLOURS[name], at.stage), edge: plot.colour("ground"), size: 7, width: 2 });
        },
      }],
      caption: "The score at the cursor, and the finest wavelength at which each map still reaches the level.", columns: ["Score", "Resolves"], heading: "Map",
      cells: (name, i) => [maps[name].score[i].toFixed(2), size(name) ? `${size(name).toFixed(0)} km` : "never"],
      read(i) {
        const best = names.filter(size).reduce((a, b) => (size(b) < size(a) ? b : a), names[0]);
        return [size(best) ? `${size(best).toFixed(0)} km` : "None", size(best) ? `is the finest wavelength that reaches a score of ${(levels[level] / 100).toFixed(2)}, by ${best}. The cursor is at ${(1 / k[i]).toFixed(0)} km.` : `of the maps reaches a score of ${(levels[level] / 100).toFixed(2)}`];
      },
    });
    dial(at.controls, { name: "Call it right from a score of", low: 0, high: levels.length - 1, step: 1, value: level, print: (i) => (levels[i] / 100).toFixed(2), change(i) { level = i; now.plot.redraw(); } });
  };

  /* ---------- space-time spectrum ---------- */

  PLOTS["space-time-spectrum"] = async (at) => {
    const data = await read("space-time-spectrum");
    // the axes count waves for each km and day, so that long and slow lie at the lower left
    const grid = [data.k, data.f];
    const power = field(data.power, ...grid, { kernel: "linear" });
    const held = field(data.held, ...grid, { kernel: "linear" });
    const steps = stepScale({ ...data.steps, levels: data.steps.levels.map(Math.log10) }, data.label);
    const cursor = { x: 1 / 200, y: 1 / 12 };
    const inside = ([a, b]) => [1 / a, 1 / b];
    const [xs, ys] = [inside(data.xlim), inside(data.ylim)];
    const show = readout(at.read);
    const over = (list) => list.map((v) => 1 / v);
    const plot = new Plot(at.stage, {
      label: "Power of the simulated sea surface height by wavelength and period", stretch: true,
      height: (width) => (width < 520 ? 440 : clamp(innerHeight * 0.76, 480, 660)),
      draw(plot) {
        const { left, right, below } = plot.narrow ? { left: 44, right: 10, below: 116 } : { left: 60, right: 96, below: 54 };
        const box = { left, top: 10, width: plot.width - left - right, height: plot.height - below - 10 };
        const panel = plot.panel("main", box,
          axis({ from: xs[0], to: xs[1], kind: "log", ticks: over([300, 100, 30, 10]), minors: over([800, 700, 600, 500, 400, 200, 90, 80, 70, 60, 50, 40, 20]), format: (v) => (1 / v).toFixed(0), label: "Wavelength [km]" }),
          axis({ from: ys[0], to: ys[1], kind: "log", ticks: over([20, 10, 5]), minors: over([40, 30, 9, 8, 7, 6, 4, 3]), format: (v) => (1 / v).toFixed(0), label: "Period [days]" }));
        paint(panel, power, steps);
        panel.grid({ over: true });
        panel.frame();
        const look = { ticks: steps.levels.filter((v) => !plot.narrow || v % 3 === 0), format: (v) => small10(v) };
        this.bar = colourBar(plot, steps, plot.narrow ? { left, top: panel.bottom + 56, width: box.width, height: 11, ...look } : { left: panel.right + 18, top: 30, width: 13, height: box.height - 40, ...look });
      },
      over(plot) {
        const { main } = plot.panels;
        const { ctx } = plot;
        // what is at least as long and as slow
        ctx.fillStyle = "rgba(255,255,255,.18)";
        ctx.fillRect(main.left, main.py(cursor.y), main.px(cursor.x) - main.left, main.bottom - main.py(cursor.y));
        main.cross(cursor.x, cursor.y, { over: true });
        main.ring(cursor.x, cursor.y);
        const v = power.at(cursor.x, cursor.y);
        markBar(plot, this.bar, v);
        const [size, pace] = [1 / cursor.x, 1 / cursor.y];
        show(`${size.toFixed(0)} km, ${long(pace)} days`, `Power ${small(10 ** v)} m² km day. Motion at least this large and this slow, the pale corner, holds ${held.at(cursor.x, cursor.y).toFixed(0)} % of the variance.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step(dx, dy) {
        cursor.x = clamp(cursor.x * 1.03 ** dx, ...xs);
        cursor.y = clamp(cursor.y * 1.03 ** dy, ...ys);
      },
    });
  };
  const small10 = (e) => `10${[...String(Math.round(e))].map((c) => ({ "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" })[c]).join("")}`;

  /* ---------- which way the waves go ---------- */

  PLOTS["wavenumber-frequency"] = async (at) => {
    const data = await read("wavenumber-frequency");
    const [scale, barScale] = logScale(data.scale);
    const power = field(data.power, data.k.map((v) => v / 1e6), data.f);
    const [far, top] = [data.xlim[1], data.ylim[1]];
    let speed = 4; // km a day to the west
    const cursor = { x: -0.0025, y: 0.012 };
    const show = readout(at.read);
    /** The far end of the line of one speed, where it leaves the plot. */
    const end = () => {
      const k = Math.min(far, top / Math.max(Math.abs(speed), 1e-9));
      return [-Math.sign(speed || 1) * k, Math.abs(speed) * k];
    };
    const grip = () => end().map((v) => 0.72 * v);
    const plot = new Plot(at.stage, {
      label: "Power of sea level by wavenumber and frequency, westward motion on the left and eastward on the right", stretch: true,
      height: (width) => (width < 520 ? 450 : clamp(innerHeight * 0.76, 480, 660)),
      draw(plot) {
        const { left, right, below } = plot.narrow ? { left: 48, right: 10, below: 116 } : { left: 66, right: 96, below: 54 };
        const box = { left, top: 10, width: plot.width - left - right, height: plot.height - below - 10 };
        const panel = plot.panel("main", box, axis({ from: -far, to: far, ticks: [-0.01, -0.005, 0, 0.005, 0.01], minors: Array.from({ length: 23 }, (_, i) => (i - 11) / 1000), format: (v) => minus(String(+v.toFixed(3))), label: data.xlabel }), axis({ from: data.ylim[0], to: top, label: data.ylabel }));
        paint(panel, power, scale);
        panel.grid({ over: true });
        panel.line([0, 0], data.ylim, { colour: INK, width: 1.2 });
        plot.write("← west", panel.left + 12, panel.top + 10, { colour: INK, weight: 650 });
        plot.write("east →", panel.right - 12, panel.top + 10, { align: "right", colour: INK, weight: 650 });
        panel.frame();
        this.bar = colourBar(plot, barScale, plot.narrow ? { left, top: panel.bottom + 56, width: box.width, height: 11 } : { left: panel.right + 20, top: 30, width: 13, height: box.height - 40 });
      },
      over(plot) {
        const { main } = plot.panels;
        const [x, y] = end();
        const [gx, gy] = grip();
        main.clip(() => {
          main.line([0, x], [0, y], { colour: "#fff", width: 4.5, alpha: 0.75 });
          main.line([0, x], [0, y], { colour: INK, width: 1.8, dash: [7, 5] });
        });
        main.points([gx], [gy], { fill: "#f9b13c", edge: INK, size: 7, width: 1.6 });
        plot.write(`${Math.abs(speed)} km/day`, main.px(gx) + 14 * (speed < 0 ? 1 : -1), main.py(gy), { align: speed < 0 ? "left" : "right", middle: true, colour: INK, weight: 650, halo: "rgba(255,255,255,.85)" });
        main.cross(cursor.x, cursor.y, { over: true });
        main.ring(cursor.x, cursor.y);
        const v = power.at(cursor.x, cursor.y);
        markBar(plot, this.bar, 10 ** v);
        const share = data.west[clamp(Math.round(power.row(cursor.y)), 0, data.west.length - 1)];
        const k = Math.abs(cursor.x);
        show(k < 1e-4 ? "Standing still" : `${(cursor.y / k).toFixed(1)} km/day ${cursor.x < 0 ? "west" : "east"}`,
          `for waves of ${k < 1e-4 ? "endless length" : `${(1 / k).toFixed(0)} km`} that repeat every ${(1 / cursor.y).toFixed(0)} days. ${share.toFixed(0)} % of the power at that period moves west, and ${data.west_all.toFixed(0)} % in the whole plot.`);
      },
      handles: (plot) => [{ panel: "main", px: plot.panels.main.px(grip()[0]), py: plot.panels.main.py(grip()[1]), move: (x, y) => set(-y / (Math.abs(x) < 4e-4 ? 4e-4 * Math.sign(x || -1) : x)) }],
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step(dx, dy) {
        cursor.x = clamp(cursor.x + dx * 2e-4, -far, far);
        cursor.y = clamp(cursor.y + dy * 1e-3, ...data.ylim);
      },
    });
    const set = (v) => {
      speed = clamp(Math.round(v * 2) / 2, -20, 20);
      move(-speed);
      plot.redrawOver();
    };
    const move = dial(at.controls, { name: "Speed of the dashed line", low: -20, high: 20, step: 0.5, value: -speed, print: (v) => (v ? `${Math.abs(v)} km/day ${v < 0 ? "west" : "east"}` : "0 km/day"), change: (v) => set(-v) });
  };

  /* ---------- wavelets ---------- */

  /** A field by date and period, with a line where it passes chance, slanted lines where the ends
      of the record interfere, and the series themselves above. */
  function waves(at, data, { label, field: one, scale, bar, line, colours, mark = () => {}, read: words, start }) {
    const { months, trusted, series } = data;
    const [first, last] = data.period.map(Math.log2);
    const cursor = { ...start };
    const show = readout(at.read);
    const step = (last - first) / (one.ny - 1);
    return new Plot(at.stage, {
      label, stretch: true,
      height: (width) => (width < 520 ? 560 : clamp(innerHeight * 0.84, 560, 740)),
      draw(plot) {
        const { left, right, below } = plot.narrow ? { left: 44, right: 10, below: 98 } : { left: 62, right: 92, below: 34 };
        const width = plot.width - left - right;
        const x = axis({ from: months[0], to: months.at(-1), kind: "time" });
        const above = plot.panel("series", { left, top: 28, width, height: plot.narrow ? 80 : 110 }, x, axis({ from: -3.4, to: 3.4, ticks: [-2, 0, 2], minors: [-3, -1, 1, 3] }));
        above.grid();
        series.forEach(({ values }, k) => above.clip(() => above.line(months, values, { colour: onGround(colours[k], at.stage), width: k ? 1.6 : 1.9 })));
        above.frame({ box: false, x: false });
        series.reduce((from, { name }, k) => {
          plot.write(name, from, 6, { colour: onGround(colours[k], at.stage), weight: 700 });
          return from + plot.ctx.measureText(name).width * 1.08 + 24;
        }, left);
        const top = above.bottom + 18;
        const main = plot.panel("main", { left, top, width, height: plot.height - top - below }, x,
          axis({ from: last, to: first, ticks: [-1, 0, 1, 2, 3, 4, 5], minors: [0.75, 1.5, 3, 6, 12, 24].map(Math.log2), format: (v) => String(2 ** v), label: "Period [years]" }));
        paint(main, one, scale);
        main.grid({ over: true });
        main.clip(() => drawContours(main, line, contours(line, [0], 1)[0], { width: 1.6 }));
        mark(main);
        hatch(main, (ctx) => {
          ctx.moveTo(main.left, main.bottom);
          months.forEach((day, i) => ctx.lineTo(main.px(day), main.py(clamp(Math.log2(Math.max(trusted[i], 1e-3)), first, last))));
          ctx.lineTo(main.right, main.bottom);
        });
        main.frame();
        this.bar = colourBar(plot, bar, plot.narrow ? { left, top: main.bottom + 38, width, height: 11 } : { left: main.right + 20, top: main.top + 14, width: 13, height: main.height - 28 });
      },
      over(plot) {
        const { series: above, main } = plot.panels;
        const i = nearestIn(months, cursor.x);
        const row = clamp(Math.round((cursor.y - first) / step), 0, one.ny - 1);
        above.cross(months[i]);
        series.forEach(({ values }, k) => above.points([months[i]], [values[i]], { fill: onGround(colours[k], at.stage), edge: plot.colour("ground"), size: 5, width: 2 }));
        main.cross(months[i], cursor.y, { over: true });
        main.ring(months[i], cursor.y);
        const v = one.values[row * one.nx + i];
        markBar(plot, this.bar, bar.share && scale !== bar ? 10 ** v : v);
        const years = 2 ** cursor.y;
        show(...words({ v, i, k: row * one.nx + i, row, years, sure: years <= trusted[i], beyond: line.values[row * one.nx + i] > 0, when: monthOf(months[i]) }));
      },
      point(panel, x, y) {
        cursor.x = x;
        if (panel.name === "main") cursor.y = y;
      },
      step(dx, dy) {
        cursor.x = clamp(cursor.x + dx * 30.44, months[0], months.at(-1));
        cursor.y = clamp(cursor.y - dy * step, first, last);
      },
    });
  }
  const edgeWords = (sure) => (sure ? "" : " The end of the record interferes here, so do not trust it.");

  PLOTS.wavelet = async (at) => {
    const data = await read("wavelet");
    const [scale, bar] = logScale(data.scale);
    const grid = [[data.months[0], data.months.at(-1)], data.period.map(Math.log2)];
    const one = field(data.field, ...grid);
    const past = field(Object.assign(data.field.map((v, k) => v - data.red[Math.floor(k / one.nx)]), { shape: data.field.shape }), ...grid, { kernel: "linear" });
    waves(at, data, {
      label: "Power of El Niño by date and period, with its monthly index above", field: one, scale, bar, line: past, colours: ["#191919"], start: { x: 10200, y: 2 },
      read: ({ v, years, when, beyond, sure }) => [`${years.toFixed(1)} years`, `is the rhythm at the cursor, in ${when}. Its power is ${small(10 ** v)} times the variance, ${beyond ? "more than red noise gives in 19 of 20 cases" : "which red noise can give too"}.${edgeWords(sure)}`],
    });
  };

  PLOTS["wavelet-coherence"] = async (at) => {
    const data = await read("wavelet-coherence");
    const scale = colourScale(data.scale);
    const grid = [[data.months[0], data.months.at(-1)], data.period.map(Math.log2)];
    const one = field(data.field, ...grid);
    const { nx, ny } = one;
    const past = field(Object.assign(data.field.map((v, k) => v - data.level[Math.floor(k / nx)]), { shape: data.field.shape }), ...grid, { kernel: "linear" });
    const [first, last] = grid[1];
    const [across, down] = data.every;
    waves(at, data, {
      label: "Coherence of El Niño and the Pacific Decadal Oscillation by date and period, with both indices above", field: one, scale, bar: scale, line: past, colours: ["#f47230", BLUE], start: { x: 13500, y: Math.log2(6) },
      mark(panel) {
        for (let j = 2; j < ny; j += down) {
          const y = first + (j * (last - first)) / (ny - 1);
          for (let i = across / 2; i < nx; i += across) {
            const k = j * nx + i;
            if (past.values[k] <= 0 || 2 ** y >= data.trusted[i]) continue;
            const [dx, dy] = [Math.cos(data.phase[k]), -Math.sin(data.phase[k])].map((v) => v * (panel.plot.narrow ? 14 : 22));
            // white, because the field is dark wherever the link is strong
            arrow(panel.ctx, panel.px(data.months[i]) - dx / 2, panel.py(y) - dy / 2, dx, dy, "#fff", 1.9);
          }
        }
      },
      read({ v, k, years, when, beyond, sure }) {
        const lead = (data.phase[k] / (2 * Math.PI)) * years * 12;
        const order = Math.abs(lead) < 0.5 ? "The two move in step" : `${lead > 0 ? "El Niño" : "The Pacific Decadal Oscillation"} is ${Math.abs(lead).toFixed(0)} ${Math.abs(lead) < 1.5 ? "month" : "months"} ahead`;
        return [v.toFixed(2), `is the coherence at a period of ${years.toFixed(1)} years in ${when}, ${beyond ? "stronger than chance" : "which chance can give too"}. ${order}.${edgeWords(sure)}`];
      },
    });
  };

  /* ---------- coherence and gain ---------- */

  PLOTS.coherence = async (at) => {
    const data = await read("coherence");
    const { k, maps } = data;
    const names = Object.keys(maps);
    const pick = (what) => Object.fromEntries(names.map((name) => [name, maps[name][what]]));
    linePlot(at, {
      label: "Coherence and gain of two sea level maps against a satellite, by wavelength",
      xs: k, first: nearestIn(k, 0.007), colours: Object.fromEntries(names.map((name) => [name, COLOURS[name]])), small: 500, tall: 0.84,
      x: wavenumber(data), inverse: { ticks: data.wavelengths, label: "Wavelength [km]" },
      panels: [
        { y: () => axis({ from: 0, to: data.ylim[0][1], label: "Coherence²" }), lines: pick("coherence"), under: (panel) => panel.band(data.xlim, [0, 0], [data.chance, data.chance], { colour: panel.plot.colour("shade") }) },
        { y: () => axis({ from: 0, to: data.ylim[1][1], label: "Gain" }), lines: pick("gain"), under: (panel) => panel.line(data.xlim, [1, 1], { colour: panel.plot.colour("ink"), width: 1.4 }) },
      ],
      caption: `At the cursor. Unrelated series stay below a coherence of ${data.chance.toFixed(2)} in 19 of 20 cases, the grey band.`, columns: ["Coherence²", "Gain"], heading: "Map",
      cells: (name, i) => [maps[name].coherence[i].toFixed(2), maps[name].gain[i].toFixed(2)],
      read(i) {
        const [a, b] = names.map((name) => 100 * maps[name].gain[i]);
        return [`${(1 / k[i]).toFixed(0)} km`, `is the wavelength at the cursor. There ${names[0]} keeps ${a.toFixed(0)} % of the height of the waves and ${names[1]} ${b.toFixed(0)} %.`];
      },
    });
  };

  /* ---------- rotary spectrum ---------- */

  PLOTS["rotary-spectrum"] = async (at) => {
    const data = await read("rotary-spectrum");
    const { frequency, latitudes, turn: turns } = data;
    let lat = 38;
    const inertial = () => turns[latitudes.indexOf(lat)];
    const now = linePlot(at, {
      label: "Power of currents that turn clockwise and anticlockwise by frequency, with the inertial band",
      xs: frequency, first: nearestIn(frequency, 1.15), colours: { Clockwise: "#c0392b", Anticlockwise: BLUE },
      x: () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", label: "Frequency [cycles/day]" }),
      inverse: { ticks: data.periods, label: "Period [days]" },
      panels: [{
        y: () => axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", label: data.label }),
        lines: { Clockwise: data.clockwise, Anticlockwise: data.anticlockwise },
        under(panel) {
          panel.spans([data.inertial], panel.plot.colour("warm"));
        },
        above(panel) {
          const { plot } = panel;
          const f = 1 / inertial();
          panel.clip(() => panel.line([f, f], data.ylim, { colour: plot.colour("hot"), width: 2, dash: [6, 4] }));
          plot.write(`${lat}°N turns in ${inertial().toFixed(1)} days`, panel.px(f) - 8, panel.top + 8, { align: "right", colour: "ink", weight: 600, halo: plot.colour("ground") });
        },
      }],
      caption: `Power at the cursor. The shaded band holds the inertial periods of the latitudes measured, 33 to 43°N.`, columns: ["Power"], heading: "Turning",
      cells: (name, i) => [small(data[name.toLowerCase()][i])],
      read(i) {
        const ratio = data.clockwise[i] / data.anticlockwise[i];
        const more = ratio >= 1 ? ratio : 1 / ratio;
        return [`${more.toFixed(more < 10 ? 1 : 0)} times`, `more power turns ${ratio >= 1 ? "clockwise than anticlockwise" : "anticlockwise than clockwise"} at a period of ${(1 / frequency[i]).toFixed(1 / frequency[i] < 3 ? 2 : 1)} days`];
      },
    });
    dial(at.controls, { name: "One inertial turn at a latitude of", low: latitudes[0], high: latitudes.at(-1), step: 1, value: lat, print: (v) => `${v}°N`, change(v) { lat = v; now.plot.redraw(); } });
  };

  /* ---------- rotary spectra by latitude ---------- */

  PLOTS["rotary-latitude"] = async (at) => {
    const data = await read("rotary-latitude");
    const [scale, bar] = logScale(data.scale);
    const names = ["Clockwise", "Anticlockwise"];
    const halves = data.power.map((values, i) => field(values, data.f[i], data.latitude));
    const { ny } = halves[0];
    const lats = Array.from({ length: ny }, (_, j) => halves[0].up(j));
    const cursor = { side: 0, x: 1.05, y: 31 };
    const show = readout(at.read);
    const ticks = [0.05, 0.1, 0.2, 0.5, 1, 2];
    const minors = [30, 9, 8, 7, 6, 4, 3, 0.9, 0.8, 0.7, 0.6].map((d) => 1 / d);
    const plot = new Plot(at.stage, {
      label: "Power of clockwise and anticlockwise currents by period and latitude, and a cut along one latitude", stretch: true,
      height: (width) => (width < 520 ? 620 : clamp(innerHeight * 0.92, 640, 820)),
      draw(plot) {
        const left = plot.narrow ? 44 : 64;
        const gap = plot.narrow ? 8 : 20;
        const each = (plot.width - left - 8 - gap) / 2;
        const cut = plot.narrow ? 110 : 140;
        const tall = plot.height - 28 - cut - 152;
        names.forEach((name, i) => {
          const [near, far] = i ? data.xlim : [...data.xlim].reverse();
          const x = (label) => axis({ from: near, to: far, kind: "log", ticks: plot.narrow ? [0.1, 0.5, 1] : ticks, minors, format: (v) => String(+(1 / v).toFixed(1)), label });
          const box = { left: left + i * (each + gap), top: 28, width: each, height: tall };
          const panel = plot.panel(name, box, x(""), axis({ from: data.ylim[0], to: data.ylim[1], ticks: [-60, -40, -20, 0, 20, 40, 60], minors: [-50, -30, -10, 10, 30, 50], format: (v) => (v ? latitude(v) : "0°") }));
          panel.fill("#e9e9e9");
          paint(panel, halves[i], scale);
          panel.grid({ over: true });
          // the line exists only where free currents turn this way
          const turning = lats.map((y, j) => ((i ? y < 0 : y > 0) ? 1 / data.turn[j] : null));
          panel.clip(() => {
            const pairs = turning.flatMap((f, j) => (f ? [[f, lats[j]]] : []));
            panel.line(pairs.map(([f]) => f), pairs.map(([, y]) => y), { colour: "#f47230", width: 2.6, dash: [8, 5] });
          });
          panel.frame({ y: !i });
          plot.write(name, box.left, 6, { colour: "ink", weight: 700 });
          const below = plot.panel(`cut${i}`, { ...box, top: 28 + tall + 34, height: cut }, x("Period [days]"), axis({ from: bar.low / 4, to: bar.high * 3, kind: "log", label: i ? "" : "Power" }), { apartY: 30 });
          below.grid();
          below.frame({ y: !i });
        });
        this.bar = colourBar(plot, bar, { left: left + (plot.narrow ? 0 : 60), top: plot.height - 54, width: plot.width - left - (plot.narrow ? 10 : 130), height: 11 });
      },
      over(plot) {
        const j = clamp(Math.round(halves[0].row(cursor.y)), 0, ny - 1);
        const y = lats[j];
        names.forEach((name, i) => {
          const [panel, below] = [plot.panels[name], plot.panels[`cut${i}`]];
          const n = data.f[i].length;
          const values = Array.from(data.power[i].subarray(j * n, (j + 1) * n), (v) => 10 ** v);
          panel.cross(i === cursor.side ? cursor.x : null, y, { over: true });
          if (i === cursor.side) panel.ring(cursor.x, y), below.cross(cursor.x);
          below.clip(() => {
            if (y && y > 0 === !i) below.line([1 / data.turn[j], 1 / data.turn[j]], [bar.low / 4, bar.high * 3], { colour: "#f47230", width: 2.4, dash: [7, 4] });
            below.line(data.f[i], values, { colour: onGround(BLUE, at.stage), width: 2.4 });
          });
        });
        const v = halves[cursor.side].at(cursor.x, y);
        markBar(plot, this.bar, 10 ** v);
        const where = y ? latitude(y) : "the equator";
        show(where, `is the band of the cut below. Free water turns there once in ${y ? `${data.turn[j].toFixed(data.turn[j] < 10 ? 1 : 0)} days, ${y > 0 ? "clockwise" : "anticlockwise"}` : "no time at all: nothing makes it turn"}. At a period of ${long(1 / cursor.x)} days, the power of ${names[cursor.side].toLowerCase()} motion is ${small(10 ** v)}.`);
      },
      point(panel, x, y) {
        cursor.side = panel.name === names[1] || panel.name === "cut1" ? 1 : 0;
        cursor.x = x;
        if (names.includes(panel.name)) cursor.y = clamp(y, ...data.latitude);
      },
      step(dx, dy) {
        cursor.x = clamp(cursor.x * 1.04 ** (cursor.side ? dx : -dx), ...data.xlim);
        cursor.y = clamp(cursor.y + dy * (lats[1] - lats[0]), ...data.latitude);
      },
    });
  };

  /* ---------- signal over noise ---------- */

  PLOTS["signal-to-noise"] = async (at) => {
    const data = await read("signal-to-noise");
    const { k, filters, levels, ocean } = data;
    const names = Object.keys(filters);
    let level = 0;
    const size = (name) => filters[name].size[level];
    const now = linePlot(at, {
      label: "Spectra of the ocean and of the error each filter leaves, and their ratio, by wavelength",
      xs: k, first: nearestIn(k, 1 / 40, Math.log), small: 600, tall: 0.92,
      colours: { "The ocean": "#191919", ...Object.fromEntries(names.map((name) => [name, filters[name].colour])) },
      x: () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", label: "Wavenumber [cycles/km]" }),
      inverse: { ticks: data.wavelengths, label: "Wavelength [km]" },
      panels: [
        { y: () => axis({ from: data.ylim[0][0], to: data.ylim[0][1], kind: "log", label: data.labels[0] }), lines: { "The ocean": ocean, ...Object.fromEntries(names.map((name) => [name, filters[name].error])) } },
        {
          y: () => axis({ from: data.ylim[1][0], to: data.ylim[1][1], kind: "log", label: data.labels[1] }),
          lines: Object.fromEntries(names.map((name) => [name, filters[name].ratio])),
          above(panel) {
            const { plot } = panel;
            const y = levels[level];
            panel.line(data.xlim, [y, y], { colour: plot.colour("ink"), width: 1.4 });
            for (const name of names) if (size(name) && !now?.hidden.has(name)) panel.points([1 / size(name)], [y], { fill: onGround(filters[name].colour, at.stage), edge: plot.colour("ground"), size: 7, width: 2 });
            plot.write("signal", panel.right - 6, panel.py(y) - 20, { align: "right", halo: plot.colour("ground") });
            plot.write("noise", panel.right - 6, panel.py(y) + 5, { align: "right", halo: plot.colour("ground") });
          },
        },
      ],
      caption: "Signal over noise at the cursor, and the smallest size at which it still reaches the level.", columns: ["Signal / noise", "Seen down to"], heading: "Line",
      cells: (name, i) => (filters[name] ? [small(filters[name].ratio[i]), size(name) ? `${size(name).toFixed(0)} km` : "never"] : ["", ""]),
      read(i) {
        const good = names.filter((name) => filters[name].ratio[i] >= levels[level]).length;
        return [`${long(1 / k[i])} km`, `is the size at the cursor. ${["None", "One", "Two", "Three", "All four"][good]} of the lines ${good < 2 ? "shows" : "show"} the ocean there at least ${levels[level] === 1 ? "as strongly as" : `${levels[level]} times as strongly as`} the noise.`];
      },
    });
    dial(at.controls, { name: "Ask the signal to exceed the noise by", low: 0, high: levels.length - 1, step: 1, value: 0, print: (i) => `${levels[i]} ×`, change(i) { level = i; now.plot.redraw(); } });
  };

  /* ---------- energy flux ---------- */

  PLOTS["energy-flux"] = async (at) => {
    const data = await read("energy-flux");
    const names = Object.keys(data.maps);
    linePlot(at, {
      label: "Flux of kinetic energy past each wavelength, in four sea level maps",
      xs: data.k, first: nearestIn(data.k, 1 / 290, Math.log), colours: Object.fromEntries(names.map((name) => [name, COLOURS[name]])),
      x: wavenumber(data), inverse: { ticks: data.wavelengths, label: "Wavelength [km]" },
      panels: [{
        y: () => axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }), lines: data.maps,
        under: (panel) => panel.line(data.xlim, [0, 0], { colour: panel.plot.colour("ink"), width: 1.4 }),
        above({ plot, right, top, bottom }) {
          plot.write("above zero: to smaller scales", right - 6, top + 8, { align: "right", halo: plot.colour("ground") });
          plot.write("below zero: to larger scales", right - 6, bottom - 24, { align: "right", halo: plot.colour("ground") });
        },
      }],
      caption: "Flux at the cursor, in 10⁻⁹ m²/s³", columns: ["Flux", "Energy goes to"], heading: "Map",
      cells: (name, i) => [signed(data.maps[name][i], 1), Math.abs(data.maps[name][i]) < 0.05 ? "neither" : data.maps[name][i] > 0 ? "smaller scales" : "larger scales"],
      read(i) {
        const larger = names.filter((name) => data.maps[name][i] < -0.05).length;
        return [`${(1 / data.k[i]).toFixed(0)} km`, `is the wavelength at the cursor. In ${["none of the four maps", "one of the four maps", "two of the four maps", "three of the four maps", "all four maps"][larger]}, energy moves past it to larger scales.`];
      },
    });
  };

  /* ---------- variogram ---------- */

  PLOTS.variogram = async (at) => {
    const data = await read("variogram");
    const { distance, gamma, lengths } = data;
    const n = data.fit.length;
    const line = Array.from({ length: n }, (_, i) => (i * distance.at(-1)) / (n - 1));
    let chosen = null; // the fit itself, until the reader slides
    let cursor = nearestIn(distance, 100);
    const show = readout(at.read);
    const best = nearestIn(lengths, data.length);
    const plot = new Plot(at.stage, {
      label: "Half the mean squared difference of two readings by their distance, with a fitted curve", stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.72, 460, 620)),
      draw(plot) {
        const left = plot.narrow ? 48 : 66;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 64 }, axis({ from: 0, to: data.xlim[1], label: "Distance [km]" }), axis({ from: 0, to: data.ylim[1], label: data.label }));
        // only this part was used for the fit
        panel.spans([[0, 200]], plot.colour("warm"));
        panel.grid();
        const red = onGround("#c0392b", at.stage);
        panel.line([0, data.xlim[1]], [data.top, data.top], { colour: plot.colour("soft"), width: 1.4, dash: [6, 5] });
        if (chosen !== null) panel.line(line, data.curves.subarray(chosen * n, (chosen + 1) * n), { colour: onGround(BLUE, at.stage), width: 2.8 });
        panel.line(line, data.fit, { colour: red, width: chosen === null ? 2.8 : 1.8, dash: chosen === null ? [] : [7, 5] });
        panel.points(distance, gamma, { fill: plot.colour("ink"), size: 3.4 });
        panel.frame({ box: false });
        plot.write("fitted here", panel.px(200) - 6, panel.bottom - 24, { align: "right" });
      },
      over(plot) {
        const { main } = plot.panels;
        main.cross(distance[cursor]);
        main.points([distance[cursor]], [gamma[cursor]], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 6, width: 2 });
        const miss = data.miss[chosen ?? best];
        show(`${lengths[chosen] ?? data.length.toFixed(0)} km`, `${chosen === null ? "is the lengthscale of the best fit" : `of lengthscale misses the dots below 200 km by ${miss.toFixed(0)} cm², the best fit by ${data.miss[best].toFixed(0)}`}. Readings ${distance[cursor].toFixed(0)} km apart differ by ${Math.sqrt(2 * gamma[cursor]).toFixed(0)} cm as a rule.`);
      },
      point: (_, x) => { cursor = nearestIn(distance, x); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, distance.length - 1);
      },
    });
    dial(at.controls, { name: "Try another lengthscale", low: lengths[0], high: lengths.at(-1), step: 2, value: lengths[best], print: (v) => `${v} km`, change(v) { chosen = lengths.indexOf(v); plot.redraw(); } });
    table(at.controls, "What the best fit says", ["Setting", "Value"], [["Noise", `${data.noise.toFixed(1)} cm`], ["Size of the field", `${data.field.toFixed(0)} cm`], ["Lengthscale", `${data.length.toFixed(0)} km`]]);
  };
}
