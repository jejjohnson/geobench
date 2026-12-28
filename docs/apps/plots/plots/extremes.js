/* The section Extremes. */
"use strict";

{
  const {
    INK, clamp, axis, date, minus, land, colourScale, colourBar, markBar, Plot, element,
    dial, choice, seriesTable, table, readout, onGround, read, mapAxes, pairBox, signed, nearestIn,
    linePlot, BLUE,
  } = { ...Geo, ...Common };

  const RED = "#c0392b";
  const years = (from, to, more = {}) => axis({ from, to, format: String, ...more });
  const RARE = { ticks: [2, 5, 10, 20, 50, 100, 200, 500], minors: [1, 3, 4, 6, 7, 8, 9, 30, 40, 60, 70, 80, 90, 300, 400] };
  const period = (plot, [from, to]) => axis({ from, to, kind: "log", ...RARE, ticks: plot.narrow ? [2, 5, 10, 50, 100, 500] : RARE.ticks, format: String, label: "Return period [years]" });
  const upright = (panel, x, low, high, colour, width, alpha = 1) => panel.line([x, x], [low, high], { colour, width, alpha });

  /* ---------- yearly maxima ---------- */

  PLOTS["block-maxima"] = async (at) => {
    const data = await read("block-maxima");
    const { high, first, years: all } = data;
    const [days, top] = data.top;
    const start = (year) => Date.UTC(year, 0, 1) / 86400000;
    const measured = all.map((year) => high.subarray(Math.max(0, start(year) - first), start(year + 1) - first).reduce((n, v) => n + (v === v), 0));
    let cursor = all.indexOf(2022);
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Every daily high in Madrid since 1985, with the hottest day of each year in black", stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.72, 460, 640)),
      draw(plot) {
        const left = plot.narrow ? 40 : 58;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 }, axis({ from: start(all[0]) - 60, to: start(all.at(-1) + 1) + 60, kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1] + 1.5, label: data.label }));
        panel.grid();
        panel.dots({ count: high.length, x: (i) => first + i, y: (i) => high[i], size: 0.9, colour: plot.colour("soft"), alpha: 0.45, keep: (i) => high[i] === high[i] });
        panel.points(days, top, { fill: plot.colour("ink"), edge: plot.colour("ground"), size: 4.6, width: 1.2 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const year = all[cursor];
        const [a, b] = [main.px(start(year)), main.px(start(year + 1))];
        plot.ctx.fillStyle = plot.colour("hot");
        plot.ctx.globalAlpha = 0.16;
        plot.ctx.fillRect(a, main.top, b - a, main.height);
        plot.ctx.globalAlpha = 1;
        main.points([days[cursor]], [top[cursor]], { fill: plot.colour("hot"), edge: plot.colour("ground"), size: 6.5, width: 2 });
        const missing = start(year + 1) - start(year) - measured[cursor];
        show(`${top[cursor].toFixed(1)} °C`, `on ${date(days[cursor])} was the hottest day of ${year}, and the only one of that year in the fit. ${missing ? `${missing} ${missing === 1 ? "day is" : "days are"} missing.` : "No day is missing."}`);
      },
      point: (_, x) => { cursor = clamp(all.findLastIndex((year) => start(year) <= x), 0, all.length - 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + Math.sign(dx), 0, all.length - 1);
      },
    });
  };

  /* ---------- peaks over a threshold ---------- */

  PLOTS["peaks-over-threshold"] = async (at) => {
    const data = await read("peaks-over-threshold");
    const { days, high, thresholds, gaps } = data;
    let limit = thresholds.indexOf(data.threshold);
    let gap = gaps.indexOf(data.gap);
    let cursor = high.indexOf(Math.max(...high));
    const show = readout(at.read);
    const kept = () => data.chosen[gap][limit];
    const grip = (panel) => panel.right - 26;
    const plot = new Plot(at.stage, {
      label: "Daily highs in Madrid in the summer of 2022, a threshold, and the peak of each spell above it", stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.7, 450, 620)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 }, axis({ from: days[0] - 2, to: days.at(-1) + 2, kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1] + 0.4, label: data.label }));
        panel.grid();
        panel.line(days, high, { colour: plot.colour("soft"), width: 1.6 });
        const [red, line] = [onGround(RED, at.stage), thresholds[limit]];
        panel.line([panel.x.low, panel.x.high], [line, line], { colour: red, width: 2, dash: [7, 5] });
        const above = high.flatMap((v, i) => (v > line ? [i] : []));
        const pick = (list) => [list.map((i) => days[i]), list.map((i) => high[i])];
        panel.points(...pick(above.filter((i) => !kept().includes(i))), { fill: plot.colour("ground"), edge: red, size: 4.4, width: 1.8 });
        panel.points(...pick(kept()), { fill: plot.colour("ink"), edge: plot.colour("ground"), size: 6, width: 1.4 });
        panel.frame({ box: false });
        plot.ctx.fillStyle = plot.colour("hot");
        plot.ctx.beginPath();
        plot.ctx.roundRect(grip(panel) - 14, panel.py(line) - 5, 28, 10, 5);
        plot.ctx.fill();
      },
      over(plot) {
        const { main } = plot.panels;
        const v = high[cursor];
        main.cross(days[cursor]);
        main.points([days[cursor]], [v], { fill: plot.colour("ground"), edge: plot.colour("hot"), size: 6.5, width: 2.4 });
        const above = high.filter((v) => v > thresholds[limit]).length;
        const what = v <= thresholds[limit] ? "stayed below the threshold" : kept().includes(cursor) ? "counts as an event" : "belongs to a spell whose peak counts";
        show(`${kept().length} ${kept().length === 1 ? "event" : "events"}`, `from ${above} days above ${thresholds[limit]} °C. ${date(days[cursor])}, at ${v.toFixed(1)} °C, ${what}.`);
      },
      handles: (plot) => [{ panel: "main", px: grip(plot.panels.main), py: plot.panels.main.py(thresholds[limit]), move: (_, y) => set(nearestIn(thresholds, y)) }],
      point: (_, x) => { cursor = nearestIn(days, x); },
      step(dx, dy) {
        if (dy) set(clamp(limit + Math.sign(dy), 0, thresholds.length - 1));
        cursor = clamp(cursor + dx, 0, days.length - 1);
      },
    });
    const set = (i) => {
      limit = i;
      move(i);
      plot.redraw();
    };
    const move = dial(at.controls, { name: "Threshold", low: 0, high: thresholds.length - 1, step: 1, value: limit, print: (i) => `${thresholds[i]} °C`, change: set });
    dial(at.controls, { name: "A spell ends after", low: 0, high: gaps.length - 1, step: 1, value: gap, print: (i) => `${gaps[i]} ${gaps[i] === 1 ? "day" : "days"} below`, change(i) { gap = i; plot.redraw(); } });
  };

  /* ---------- threshold choice ---------- */

  PLOTS["threshold-choice"] = async (at) => {
    const { label, thresholds, chosen, events, panels } = await read("threshold-choice");
    const range = ({ best, low, high }, i, digits) => `${minus(best[i].toFixed(digits))} (${minus(low[i].toFixed(digits))} to ${minus(high[i].toFixed(digits))})`;
    linePlot(at, {
      label: "Mean excess over a threshold and the shape of the tail, for thresholds from 33 to 38.5 degrees",
      xs: thresholds, first: thresholds.indexOf(chosen), colours: { "Best fit": BLUE }, small: 480, tall: 0.84, dots: true,
      x: () => axis({ from: thresholds[0] - 0.25, to: thresholds.at(-1) + 0.25, label }),
      panels: panels.map((one, k) => ({
        y: () => axis({ from: one.ylim[0], to: Math.max(one.ylim[1], k ? 0.1 : 0), label: one.label }),
        lines: { "Best fit": one.best },
        under(panel) {
          panel.band(thresholds, one.low, one.high, { colour: onGround(BLUE, at.stage), alpha: 0.2 });
          if (k) panel.line([panel.x.low, panel.x.high], [0, 0], { colour: panel.plot.colour("ink"), width: 1.4 });
          panel.line([chosen, chosen], one.ylim, { colour: onGround(RED, at.stage), width: 2, dash: [7, 5] });
          if (!k) panel.plot.write("chosen", panel.px(chosen) + 8, panel.top + 8, { halo: panel.plot.colour("ground") });
        },
      })),
      read: (i) => [`${thresholds[i]} °C`, `leaves ${events[i]} events. They pass it by ${range(panels[0], i, 2)} °C on average, and the shape of the tail is ${range(panels[1], i, 2)}.`],
    });
  };

  /* ---------- fit check ---------- */

  PLOTS["fit-check"] = async (at) => {
    const data = await read("fit-check");
    const { fitted, observed, low, high, bars, edges } = data;
    const n = fitted.length;
    let cursor = n - 1;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "The fitted law over the histogram of yearly maxima, and each maximum against its fitted value", stretch: true,
      height: (width) => (width < 520 ? 654 : clamp(innerHeight * 0.66, 430, 560)),
      draw(plot) {
        const left = plot.narrow ? 46 : 60;
        const [ink, blue] = [plot.colour("ink"), onGround(BLUE, at.stage)];
        const each = plot.narrow ? { width: plot.width - left - 10, height: 260 } : { width: (plot.width - 2 * left - 24) / 2, height: plot.height - 64 };
        const one = plot.panel("law", { left, top: 10, ...each }, axis({ from: data.xlim[0], to: data.xlim[1], label: data.label }), axis({ from: 0, to: data.ylim[1], label: "Density" }));
        one.grid();
        const { ctx } = plot;
        ctx.fillStyle = plot.colour("missing");
        bars.forEach((v, i) => ctx.fillRect(one.px(edges[i]), one.py(v), one.px(edges[i + 1]) - one.px(edges[i]) - 1, one.bottom - one.py(v)));
        one.line(...data.law, { colour: blue, width: 2.8 });
        one.frame({ box: false });
        const box = plot.narrow ? { left, top: 10 + 260 + 72, ...each } : { left: 2 * left + each.width + 14, top: 10, ...each };
        const two = plot.panel("check", box, axis({ from: data.limits[0][0], to: data.limits[0][1], label: "Fitted by the law [°C]" }), axis({ from: data.limits[1][0], to: data.limits[1][1], label: "Observed [°C]" }), { labelAt: plot.narrow ? 0 : box.left - left });
        two.band(fitted, low, high, { colour: plot.colour("shade") });
        two.grid();
        two.line([fitted[0], fitted.at(-1)], [fitted[0], fitted.at(-1)], { colour: ink, width: 1.4 });
        two.points(fitted, observed, { fill: blue, size: 3.6 });
        two.frame({ box: false });
      },
      over(plot) {
        const { law, check } = plot.panels;
        const [v, f] = [observed[cursor], fitted[cursor]];
        const hot = plot.colour("hot");
        law.cross(v);
        upright(check, f, low[cursor], high[cursor], hot, 5, 0.55);
        check.points([f], [v], { fill: hot, edge: plot.colour("ground"), size: 6.5, width: 2 });
        const inside = v >= low[cursor] && v <= high[cursor];
        show(`${v.toFixed(1)} °C`, `in ${data.years[cursor]}, number ${n - cursor} of ${n} from the top. The law expects ${f.toFixed(1)} °C there, and chance alone gives ${low[cursor].toFixed(1)} to ${high[cursor].toFixed(1)}, so this point is ${inside ? "no surprise" : "a surprise"}.`);
      },
      point: (panel, x) => { cursor = panel.name === "law" ? nearestIn(observed, x) : nearestIn(fitted, x); },
      step(dx, dy) { cursor = clamp(cursor + dx + dy, 0, n - 1); },
    });
  };

  /* ---------- kinds of tail ---------- */

  PLOTS["tail-types"] = async (at) => {
    const data = await read("tail-types");
    const { laws, count, years: xs, events } = data;
    const names = Object.keys(laws);
    const tones = [BLUE, "#00a383", "#f47230"];
    linePlot(at, {
      label: "Wettest day of the year in Valencia by how rarely it comes, under three laws",
      xs, first: nearestIn(xs, 1000, Math.log), colours: Object.fromEntries(names.map((name, i) => [name, tones[i]])),
      x: () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: [2, 10, 100, 1000], minors: [1, 3, 4, 5, 6, 7, 8, 9, 20, 30, 40, 50, 60, 70, 80, 90, 200, 300, 400, 500, 600, 700, 800, 900], format: (v) => v.toLocaleString("en").replace(",", " "), label: "Return period [years]" }),
      panels: [{
        y: () => axis({ from: 0, to: data.ylim[1], label: data.label }), lines: laws,
        under(panel) {
          panel.spans([[count, data.xlim[1]]], panel.plot.colour("shade"));
          panel.grid();
        },
        above(panel) {
          panel.points(events[0], events[1], { fill: panel.plot.colour("ink"), size: 3.4 });
          panel.plot.write("longer than the record", panel.right - 8, panel.bottom - 24, { align: "right" });
        },
      }],
      caption: "The level that each law expects once in the period at the cursor", columns: ["Level"], heading: "Law",
      cells: (name, i) => [`${laws[name][i].toFixed(0)} mm`],
      read(i) {
        const found = names.map((name) => laws[name][i]);
        const [low, high] = [Math.min(...found), Math.max(...found)];
        const t = xs[i];
        return [`${low.toFixed(0)} to ${high.toFixed(0)} mm`, `in a day, once in ${t < 10 ? t.toFixed(1) : `${+t.toPrecision(2)}`} years: the laws differ by a factor of ${(high / low).toFixed(1)}. ${t > count ? `The record is ${count} years long, so this is a choice of tail, not a measurement.` : "The record reaches this far."}`];
      },
    });
  };

  /* ---------- shape of the tail ---------- */

  PLOTS["shape-of-tail"] = async (at) => {
    const data = await read("shape-of-tail");
    const { panels, shapes } = data;
    const n = panels[0].below.length;
    const shapeOf = (i) => shapes[0] + (i / (n - 1)) * (shapes[1] - shapes[0]);
    let cursor = (n - 1) / 2;
    const show = readout(at.read);
    const names = ["Heat in Zaragoza", "Rain in Valencia"];
    const plot = new Plot(at.stage, {
      label: "How sure the shape of the tail is, for heat in Zaragoza and rain in Valencia", stretch: true,
      height: (width) => (width < 520 ? 520 : clamp(innerHeight * 0.82, 540, 700)),
      draw(plot) {
        const left = plot.narrow ? 36 : 54;
        const each = (plot.height - 28 - 46 - 54) / 2;
        panels.forEach((one, k) => {
          const panel = plot.panel(`panel${k}`, { left, top: 28 + k * (each + 46), width: plot.width - left - 14, height: each }, axis({ from: -0.45, to: 0.45, label: data.label }), axis({ from: 0, to: one.ylim[1], label: "Density" }), { apartY: 34 });
          panel.grid();
          const xs = one.curve.map((_, i) => one.grid[0] + (i / (one.curve.length - 1)) * (one.grid[1] - one.grid[0]));
          panel.clip(() => {
            for (const [colour, side] of [[BLUE, -1], ["#f47230", 1]]) {
              const some = xs.flatMap((x, i) => (x * side >= -0.003 ? [i] : []));
              panel.area(some.map((i) => xs[i]), some.map((i) => one.curve[i]), { colour: onGround(colour, at.stage), alpha: 0.4 });
            }
            panel.line(xs, one.curve, { colour: plot.colour("ink"), width: 2 });
          });
          panel.line([0, 0], [0, one.ylim[1]], { colour: plot.colour("ink"), width: 1.4 });
          const share = one.below[(n - 1) / 2];
          const look = { colour: "ink", weight: 700, halo: plot.colour("ground") };
          for (const [text, y] of [["Has an upper limit", 10], [`${share.toFixed(0)} %`, 28]]) plot.write(text, panel.left + 10, panel.top + y, look);
          for (const [text, y] of [["Has none", 10], [`${(100 - share).toFixed(0)} %`, 28]]) plot.write(text, panel.right - 10, panel.top + y, { ...look, align: "right" });
          panel.frame({ box: false, x: k === 1 });
          plot.write(one.title, left, panel.top - 22, { colour: "ink", weight: 650 });
        });
      },
      over(plot) {
        const x = shapeOf(cursor);
        panels.forEach((_, k) => plot.panels[`panel${k}`].cross(x));
        const text = Math.abs(x) < 0.001 ? "0" : minus(x.toFixed(2));
        show(`ξ = ${text}`, `is at the cursor. Of the fits redrawn by chance, ${panels.map(({ below }, k) => `${below[cursor].toFixed(0)} % ${k ? "for" : "lie below it for"} ${names[k].replace("Heat", "heat").replace("Rain", "rain")}`).join(" and ")}.`);
      },
      point: (_, x) => { cursor = clamp(Math.round(((x - shapes[0]) / (shapes[1] - shapes[0])) * (n - 1)), 0, n - 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, n - 1);
      },
    });
    table(at.controls, "The middle fit and the central 90 % of the fits", ["Record", "ξ", "90 %"], panels.map(({ middle, range }, k) => [names[k], minus(middle.toFixed(2)), range.map((v) => minus(v.toFixed(2))).join(" to ")]));
  };

  /* ---------- maxima against warming ---------- */

  PLOTS["warming-maxima"] = async (at) => {
    const data = await read("warming-maxima");
    const { grid, edges, median, warming, maxima, years: all } = data;
    let cursor = grid.length - 1;
    let near = null;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Hottest day of the year in Madrid against global temperature, with the median of the law and its bands", stretch: true,
      height: (width) => (width < 520 ? 410 : clamp(innerHeight * 0.72, 460, 640)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const blue = onGround(BLUE, at.stage);
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 64 }, axis({ from: data.xlim[0], to: data.xlim[1], label: plot.narrow ? "Global temperature, 1991-2020 = 0 [°C]" : data.labels[0] }), axis({ from: data.ylim[0], to: data.ylim[1], label: data.labels[1] }));
        panel.grid();
        panel.band(grid, edges[0], edges[3], { colour: blue, alpha: 0.17 });
        panel.band(grid, edges[1], edges[2], { colour: blue, alpha: 0.27 });
        panel.line(grid, median, { colour: blue, width: 2.8 });
        panel.points(warming, maxima, { fill: plot.colour("ink"), edge: plot.colour("ground"), size: 4, width: 1 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const x = grid[cursor];
        const hot = plot.colour("hot");
        upright(main, x, edges[0][cursor], edges[3][cursor], hot, 3);
        upright(main, x, edges[1][cursor], edges[2][cursor], hot, 7);
        main.points([x], [median[cursor]], { fill: hot, edge: plot.colour("ground"), size: 6, width: 2 });
        if (near !== null) {
          main.points([warming[near]], [maxima[near]], { fill: plot.colour("ground"), edge: hot, size: 6.5, width: 2.4 });
          plot.write(String(all[near]), main.px(warming[near]) - 11, main.py(maxima[near]) - 20, { align: "right", colour: "ink", weight: 700, halo: plot.colour("ground") });
        }
        const list = (a, b) => `${edges[a][cursor].toFixed(1)} and ${edges[b][cursor].toFixed(1)} °C`;
        show(`${median[cursor].toFixed(1)} °C`, `is the middle of the law at a global temperature of ${signed(x, 2)} °C. Half of the years lie between ${list(1, 2)}, nine in ten between ${list(0, 3)}.${near === null ? "" : ` The marked year, ${all[near]}, reached ${maxima[near].toFixed(1)} °C.`}`);
      },
      point(panel, x, y) {
        cursor = nearestIn(grid, x);
        const i = panel.nearest({ count: all.length, x: warming, y: maxima }, panel.px(x), panel.py(y), 26);
        near = i < 0 ? null : i;
      },
      step(dx) {
        if (!dx) return false;
        near = null;
        cursor = clamp(cursor + dx, 0, grid.length - 1);
      },
    });
    const [slope, low, high] = data.slope;
    table(at.controls, "For each degree of global warming", ["Hottest day", "Best", "90 %"], [["Rises by", `${slope.toFixed(1)} °C`, `${low.toFixed(1)} to ${high.toFixed(1)}`]]);
  };

  /* ---------- two climates ---------- */

  PLOTS["two-climates"] = async (at) => {
    const data = await read("two-climates");
    const { periods, years: all, laws, own, maxima } = data;
    const [, , n] = laws.shape;
    const law = (year, what) => laws.subarray((3 * year + what) * n, (3 * year + what + 1) * n);
    const scale = colourScale(data.scale);
    let second = all.length - 1;
    let cursor = 100;
    // a level between two of the periods that were computed
    const between = (values, t) => {
      const i = clamp(periods.findLastIndex((v) => v <= t), 0, n - 2);
      return values[i] + clamp(Math.log(t / periods[i]) / Math.log(periods[i + 1] / periods[i]), 0, 1) * (values[i + 1] - values[i]);
    };
    let near = null;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, { caption: "Level at the cursor", columns: ["Level", "90 %"], rows: Object.assign([{ name: `${all[0]}`, colour: BLUE }, { name: "Chosen year", colour: RED }], { heading: "Climate of" }) });
    const lines = () => [[0, BLUE], [second, RED]];
    const plot = new Plot(at.stage, {
      label: "Return levels of the hottest day in Madrid in the climate of 1920 and in a chosen year", stretch: true,
      height: (width) => (width < 520 ? 470 : clamp(innerHeight * 0.82, 540, 700)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 124 }, period(plot, data.xlim), axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }));
        panel.grid();
        panel.clip(() => {
          for (const [year, colour] of lines()) panel.band(periods, law(year, 1), law(year, 2), { colour: onGround(colour, at.stage), alpha: 0.18 });
          for (const [year, colour] of lines()) panel.line(periods, law(year, 0), { colour: onGround(colour, at.stage), width: 2.8 });
          own.forEach((t, i) => panel.points([t], [maxima[i]], { fill: scale.colour(all[i]), edge: INK, size: 4.4, width: 0.8 }));
        });
        panel.frame({ box: false });
        this.bar = colourBar(plot, scale, { left, top: plot.height - 52, width: Math.min(panel.width, 420), height: 11, format: String });
      },
      over(plot) {
        const { main } = plot.panels;
        const t = cursor;
        main.cross(t);
        const [a, b] = lines().map(([year, colour]) => {
          const [v, low, high] = [0, 1, 2].map((what) => between(law(year, what), t));
          main.points([t], [v], { fill: onGround(colour, at.stage), edge: plot.colour("ground"), size: 6, width: 2 });
          fill(year ? "Chosen year" : `${all[0]}`, [`${v.toFixed(1)} °C`, `${low.toFixed(1)} to ${high.toFixed(1)}`]);
          return v;
        });
        if (near !== null) {
          main.points([own[near]], [maxima[near]], { fill: scale.colour(all[near]), edge: plot.colour("hot"), size: 6.5, width: 2.6 });
          markBar(plot, this.bar, all[near]);
        }
        const once = t < 10 ? t.toFixed(1) : t.toFixed(0);
        show(`${signed(b - a, 1)} °C`, `from ${all[0]} to ${all[second]}, for the level passed once in ${once} years.${near === null ? "" : ` The marked maximum, ${maxima[near].toFixed(1)} °C in ${all[near]}, came once in ${own[near] < 10 ? own[near].toFixed(1) : own[near].toFixed(0)} years in its own climate.`}`);
      },
      point(panel, x, y) {
        cursor = clamp(x, periods[0], periods[n - 1]);
        const i = panel.nearest({ count: all.length, x: own, y: maxima }, panel.px(x), panel.py(y), 22);
        near = i < 0 ? null : i;
      },
      step(dx) {
        if (!dx) return false;
        near = null;
        cursor = periods[clamp(nearestIn(periods, cursor, Math.log) + dx, 0, n - 1)];
      },
    });
    dial(at.controls, { name: "Red line: the climate of", low: 1, high: all.length - 1, step: 1, value: second, print: (i) => String(all[i]), change(i) { second = i; plot.redraw(); } });
  };

  /* ---------- moving return level ---------- */

  PLOTS["moving-level"] = async (at) => {
    const data = await read("moving-level");
    const { years: all, maxima, levels } = data;
    const n = all.length;
    let once = 100;
    const [still, moves] = ["Same climate throughout", "Follows the warming"];
    const row = (what) => Array.from(levels[once].moving.subarray(what * n, (what + 1) * n));
    const flat = (what) => all.map(() => levels[once].fixed[what]);
    const top = Math.max(...Object.values(levels).flatMap(({ moving }) => Array.from(moving))) + 0.3;
    const now = linePlot(at, {
      label: "A return level that ignores warming and one that follows it, with the hottest day of each year",
      xs: all, first: n - 1, colours: { [still]: "#f47230", [moves]: BLUE },
      x: () => years(data.xlim[0], data.xlim[1]),
      panels: [{
        y: () => axis({ from: 32.5, to: top, label: data.label }),
        get lines() { return { [still]: flat(0), [moves]: row(0) }; },
        under(panel) {
          for (const [name, part, colour] of [[still, flat, "#f47230"], [moves, row, BLUE]]) if (!now?.hidden.has(name)) panel.band(all, part(1), part(2), { colour: onGround(colour, at.stage), alpha: 0.2 });
          panel.points(all, maxima, { fill: panel.plot.colour("ink"), size: 3.4 });
        },
      }],
      caption: "Level in the year at the cursor", columns: ["Level", "90 %"], heading: "Law",
      cells: (name, i) => [0, 1, 2].map((what) => (name === still ? flat : row)(what)[i].toFixed(1)).reduce((all, v, k) => (k ? [all[0], all[1] ? `${all[1]} to ${v}` : v] : [`${v} °C`, ""]), []),
      read(i) {
        const gap = levels[once].fixed[0] - row(0)[i];
        return [`${Math.abs(gap).toFixed(1)} °C`, `too ${gap > 0 ? "high" : "low"} is the level that ignores warming, in ${all[i]}. The hottest day of that year reached ${maxima[i].toFixed(1)} °C.`];
      },
    });
    at.controls.append(element("p", { class: "label", text: "The level passed once in" }));
    choice(at.controls, "The level passed once in", Object.keys(levels).map((y) => [+y, `${y} years`]), once, (y) => {
      once = y;
      now.plot.redraw();
    });
  };

  /* ---------- then and now ---------- */

  PLOTS["changed-period"] = async (at) => {
    const { edges, heats, climates } = await read("changed-period");
    const tones = [BLUE, RED];
    const names = Object.keys(climates);
    let heat = heats.indexOf(39);
    let cursor = nearestIn(edges, 500, Math.log);
    const last = edges.length - 2;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, { caption: "Years between two summers that reach this heat", columns: ["Middle", "90 %"], rows: Object.assign(names.map((name, i) => ({ name, colour: tones[i], mark: "patch" })), { heading: "Climate of" }) });
    const about = (v) => (v < 10 ? v.toFixed(1) : (+v.toPrecision(2)).toLocaleString("en").replace(",", " "));
    const plot = new Plot(at.stage, {
      label: "Years between two events in the climates of 1920 and 2024, over all redrawn fits", stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.7, 450, 620)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const most = Math.max(...names.flatMap((name) => climates[name][heat].bars));
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 22, height: plot.height - 66 },
          axis({ from: 0.8, to: 11000, kind: "log", ticks: [1, 10, 100, 1000, 10000], format: (v) => (v === 10000 ? "10 000+" : v.toLocaleString("en").replace(",", " ")), label: "Years between two events" }), axis({ from: 0, to: 1.06 * most, label: "Share of the fits [%]" }));
        panel.grid();
        const { ctx } = plot;
        names.forEach((name, k) => {
          ctx.fillStyle = onGround(tones[k], at.stage);
          ctx.globalAlpha = 0.55;
          climates[name][heat].bars.forEach((v, i) => ctx.fillRect(panel.px(edges[i]), panel.py(v), panel.px(edges[i + 1]) - panel.px(edges[i]) - 0.5, panel.bottom - panel.py(v)));
          ctx.globalAlpha = 1;
        });
        panel.frame({ box: false });
        names.forEach((name, k) => {
          panel.points([climates[name][heat].middle], [0], { fill: onGround(tones[k], at.stage), edge: plot.colour("ink"), size: 7, width: 1.6 });
          fill(name, [climates[name][heat].words[0], climates[name][heat].words.slice(1).join(" to ")]);
        });
      },
      over(plot) {
        const { main } = plot.panels;
        const [a, b] = [main.px(edges[cursor]), main.px(edges[cursor + 1])];
        Object.assign(plot.ctx, { strokeStyle: plot.colour("hot"), lineWidth: 2 });
        const v = Math.max(...names.map((name) => climates[name][heat].bars[cursor]));
        plot.ctx.strokeRect(a, main.py(v), b - a, main.bottom - main.py(v));
        const shares = names.map((name) => `${climates[name][heat].bars[cursor].toFixed(0)} % of the fits for ${name}`).join(" and ");
        const often = climates[names[1]][heat].words[0];
        show(+often === 1 ? "Every year" : `Once in ${often} years`, `is how often a summer now reaches ${heats[heat]} °C, against once in ${climates[names[0]][heat].words[0]} in ${names[0]}. The marked bar, ${cursor === last ? "about 10 000 years or more" : `${about(edges[cursor])} to ${about(edges[cursor + 1])} years`}, holds ${shares}.`);
      },
      point: (_, x) => { cursor = clamp(edges.findLastIndex((e) => e <= x), 0, last); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, last);
      },
    });
    dial(at.controls, { name: "A year that reaches", low: 0, high: heats.length - 1, step: 1, value: heat, print: (i) => `${heats[i]} °C`, change(i) { heat = i; plot.redraw(); } });
  };

  /* ---------- events against a steady rate ---------- */

  PLOTS["events-since"] = async (at) => {
    const { start, end, limits } = await read("events-since");
    const n = limits[36].path.length;
    const xs = Array.from({ length: n }, (_, i) => start + (i / (n - 1)) * (end - start));
    let limit = 36;
    const name = "Hot spells";
    const now = linePlot(at, {
      label: "Hot spells in Madrid counted since 1920, minus a steady rate, with the range of chance",
      xs, first: nearestIn(xs, 1985), colours: { [name]: BLUE },
      x: () => years(start - 3, end + 3),
      panels: [{
        y: () => {
          const { path, low, high } = limits[limit];
          return axis({ from: 1.08 * Math.min(...path, ...low), to: 1.3 * Math.max(...path, ...high), label: "Events more than a steady rate gives" });
        },
        get lines() { return { [name]: limits[limit].path }; },
        under(panel) {
          panel.band(xs, limits[limit].low, limits[limit].high, { colour: panel.plot.colour("shade") });
          panel.grid({ over: false });
          panel.line([start, end], [0, 0], { colour: panel.plot.colour("ink"), width: 1.4 });
        },
        above: (panel) => panel.plot.write("grey: what chance gives", panel.right - 8, panel.top + 8, { align: "right", halo: panel.plot.colour("ground") }),
      }],
      read(i) {
        const { path, low, high, count } = limits[limit];
        const v = path[i];
        const beyond = v < low[i] || v > high[i];
        const soFar = Math.round(v + (count * i) / (n - 1));
        return [Math.abs(v) < 0.5 ? "As many as steady" : `${Math.abs(v).toFixed(0)} ${v < 0 ? "fewer" : "more"}`, `spells above ${limit} °C by ${Math.floor(xs[i])} than a steady rate gives: ${soFar} of the ${count} had come. ${beyond ? "Chance alone would not give that." : "Chance alone could give that."}`];
      },
    });
    at.controls.append(element("p", { class: "label", text: "Count the spells above" }));
    choice(at.controls, "Count the spells above", Object.keys(limits).map((v) => [+v, `${v} °C`]), limit, (v) => {
      limit = v;
      now.plot.redraw();
    });
  };

  /* ---------- stations ---------- */

  PLOTS["station-levels"] = async (at) => {
    const data = await read("station-levels");
    const { x, y, names, levels } = data;
    let once = 50;
    let cursor = names.findIndex((name) => /val.ncia/i.test(name));
    const wide = (i) => levels[once].range[1][i] - levels[once].range[0][i];
    const values = [(i) => levels[once].level[i], wide];
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Heaviest daily rain expected at stations in Spain, and how wide its interval is",
      height: (width) => pairBox(width, data, { stacked: width < 700 }).height,
      draw(plot) {
        const size = pairBox(plot.width, data, { stacked: plot.width < 700 });
        this.bars = data.scales.map((one, k) => {
          const scale = colourScale({ ...one, high: levels[once].tops[k] });
          const panel = plot.panel(`map${k}`, size.boxes[k], ...mapAxes(data, 4));
          panel.fill(plot.colour("ground"));
          land(panel, data.land);
          panel.grid({ over: true });
          panel.clip(() => x.forEach((_, i) => panel.points([x[i]], [y[i]], { fill: scale.colour(values[k](i)), edge: INK, size: plot.narrow ? 5 : 6, width: 0.9 })));
          panel.frame({ y: !k || plot.width < 700 });
          plot.write(k ? "Width of its 90 % interval" : `Once in ${once} years`, panel.left, panel.top - 22, { colour: "ink", weight: 650 });
          return colourBar(plot, { ...scale, name: k ? "Width [mm]" : "Rain in a day [mm]" }, size.bar[k]);
        });
      },
      over(plot) {
        [0, 1].forEach((k) => {
          plot.panels[`map${k}`].ring(x[cursor], y[cursor], { size: 9 });
          markBar(plot, this.bars[k], values[k](cursor));
        });
        const { level, range } = levels[once];
        show(`${level[cursor].toFixed(0)} mm`, `in a day, once in ${once} years, at ${names[cursor]}. The 90 % interval runs from ${range[0][cursor].toFixed(0)} to ${range[1][cursor].toFixed(0)} mm, a width of ${wide(cursor).toFixed(0)}.`);
      },
      point(panel, a, b) {
        const i = panel.nearest({ count: x.length, x, y }, panel.px(a), panel.py(b), 60);
        if (i >= 0) cursor = i;
      },
      step(dx, dy) { cursor = (cursor + Math.sign(dx + dy) + x.length) % x.length; },
    });
    choice(at.controls, "How rare a day", Object.keys(levels).map((t) => [+t, `Once in ${t} years`]), once, (t) => {
      once = t;
      plot.redraw();
    });
  };

  PLOTS["sorted-stations"] = async (at) => {
    const { names, panels } = await read("sorted-stations");
    const orders = panels.map(({ best }) => best.map((_, i) => i).sort((a, b) => best[a] - best[b]));
    const ranks = orders.map((order) => order.reduce((all, station, rank) => ((all[station] = rank), all), []));
    let cursor = orders[0].at(-1);
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Location and shape of the law of heavy rain at 101 stations, each sorted by its value", stretch: true,
      height: (width) => (width < 520 ? 540 : clamp(innerHeight * 0.86, 560, 740)),
      draw(plot) {
        const left = plot.narrow ? 46 : 64;
        const each = (plot.height - 10 - 26 - 54) / 2;
        panels.forEach((one, k) => {
          const panel = plot.panel(`panel${k}`, { left, top: 10 + k * (each + 26), width: plot.width - left - 14, height: each }, axis({ from: -2, to: names.length + 1, label: "Stations, from lowest to highest" }), axis({ from: one.ylim[0], to: one.ylim[1], label: one.label }), { apartY: 34 });
          plot.ctx.fillStyle = plot.colour("shade");
          plot.ctx.fillRect(panel.left, panel.py(one.noise[1]), panel.width, panel.py(one.noise[0]) - panel.py(one.noise[1]));
          panel.grid();
          const blue = onGround(BLUE, at.stage);
          panel.clip(() => orders[k].forEach((s, rank) => upright(panel, rank, one.low[s], one.high[s], blue, 2, 0.45)));
          panel.points(orders[k].map((_, i) => i), orders[k].map((s) => one.best[s]), { fill: blue, size: 3.2 });
          plot.write("noise alone", panel.left + 8, panel.py(one.noise[1]) + 5);
          panel.frame({ box: false, x: k === 1 });
        });
      },
      over(plot) {
        const hot = plot.colour("hot");
        panels.forEach(({ best, low, high }, k) => {
          const panel = plot.panels[`panel${k}`];
          const rank = ranks[k][cursor];
          panel.clip(() => upright(panel, rank, low[cursor], high[cursor], hot, 3.4));
          panel.points([rank], [best[cursor]], { fill: hot, edge: plot.colour("ground"), size: 6.5, width: 2 });
        });
        const words = ({ best, low, high }, digits) => `${minus(best[cursor].toFixed(digits))} (${minus(low[cursor].toFixed(digits))} to ${minus(high[cursor].toFixed(digits))})`;
        const outside = panels.map(({ best, noise }) => best.filter((v) => v < noise[0] || v > noise[1]).length);
        show(names[cursor], `has a location of ${words(panels[0], 0)} mm and a shape of ${words(panels[1], 2)}. In all, ${outside[0]} of ${names.length} stations lie outside the noise in location, and ${outside[1]} in shape.`);
      },
      point(panel, x) {
        const k = +panel.name.at(-1);
        cursor = orders[k][clamp(Math.round(x), 0, names.length - 1)];
        last = k;
      },
      step(dx) {
        if (!dx) return false;
        cursor = orders[last][clamp(ranks[last][cursor] + dx, 0, names.length - 1)];
      },
    });
    let last = 0; // the panel that the arrow keys follow
  };
}
