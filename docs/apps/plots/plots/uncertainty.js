/* The section Uncertainty. */
"use strict";

{
  const {
    clamp, axis, longitude, date, minus, field, paint, contours, drawContours, colourScale, stepScale,
    colourBar, markBar, Plot, path, element, player, dial, choice, seriesTable, table, bars, readout,
    onGround, read, mapBox, mapAxes, place, cellOf, walker, small, nearestIn, linePlot, tiles, tallness,
    verdicts, BLUE,
  } = { ...Geo, ...Common };

  const percent = (v) => `${Math.round(100 * v)} %`;
  const shareDial = (at, shares, value, change, name = "The interval should hold") => dial(at.controls, { name, low: 0, high: shares.length - 1, step: 1, value, print: (i) => percent(shares[i]), change });
  /** The first of the two words for a stated error that is `ratio` times too small. */
  const honesty = (ratio) => (ratio > 1.05 ? "overconfident" : ratio < 0.95 ? "too cautious" : "about honest");
  const bin = (value, [first, last], n) => clamp(Math.round(((value - first) / (last - first)) * (n - 1)), 0, n - 1);

  /* ---------- recalibration ---------- */

  PLOTS.recalibration = async (at) => {
    const { stated, parts, ylim, maps, colours } = await read("recalibration");
    const n = stated.length;
    let part = parts.indexOf(100);
    const extra = (name, k) => stated.map((s, i) => maps[name].inside[k * n + i] - 100 * s);
    const names = Object.keys(maps);
    const now = linePlot(at, {
      label: "Truth inside each interval minus the share stated, before and after one factor on the spread",
      xs: stated, first: stated.indexOf(0.5), colours,
      x: () => axis({ from: 0, to: 1, format: percent, label: "Stated share of the interval" }),
      panels: [{
        y: () => axis({ from: ylim[0], to: ylim[1] + 2, format: (v) => minus(v.toFixed(0)), label: "Truly inside, minus stated [points]" }),
        get lines() { return Object.fromEntries(names.map((name) => [name, extra(name, part)])); },
        under(panel) {
          panel.line([0, 1], [0, 0], { colour: panel.plot.colour("ink"), width: 1.5 });
          for (const name of names) if (!now?.hidden.has(name)) panel.line(stated, extra(name, 0), { colour: onGround(colours[name], at.stage), width: 1.8, dash: [7, 5] });
        },
        above: verdicts,
      }],
      caption: "Truth inside the interval at the cursor. Dashed lines are as stated, full lines after the factor.", columns: ["As stated", "Corrected", "Spread ×"], heading: "Satellites",
      cells: (name, i) => [`${maps[name].inside[i].toFixed(0)} %`, `${maps[name].inside[part * n + i].toFixed(0)} %`, maps[name].factors[part].toFixed(2)],
      read: (i) => [`${percent(stated[i])} stated`, `should hold ${percent(stated[i])} of the truth. The full factor comes from the first three weeks, and the lines from the next three.`],
    });
    dial(at.controls, { name: "How much of the correction to apply", low: 0, high: parts.length - 1, step: 1, value: part, print: (i) => `${parts[i]} %`, change(i) { part = i; now.plot.redraw(); } });
  };

  /* ---------- spread against error ---------- */

  PLOTS["spread-error"] = async (at) => {
    const { top, maps, colours } = await read("spread-error");
    const names = Object.keys(maps);
    let most = top;
    const cursor = { name: "4 altimeters", i: 3 };
    const show = readout(at.read);
    choice(at.controls, "How much of the plot to show", [[top, "All"], [26, "Up to 26 cm"]], top, (chosen) => {
      most = chosen;
      plot.redraw();
    });
    const fill = seriesTable(at.controls, { caption: "The same twelfth of each map, from the surest places to the least sure", columns: ["Stated", "True"], rows: Object.assign(names.map((name) => ({ name, colour: colours[name] })), { heading: "Satellites" }) });
    const plot = new Plot(at.stage, {
      label: "Stated error against true error for maps from three sets of satellites",
      height: (width) => Math.min(width, clamp(innerHeight * 0.82, 480, 700)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const size = Math.min(plot.width - left - 14, plot.height - 64);
        const panel = plot.panel("main", { left, top: 10, width: size, height: size }, axis({ from: 0, to: most, label: "Stated error [cm]" }), axis({ from: 0, to: most, label: "True error [cm]" }));
        const { ctx } = plot;
        ctx.globalAlpha = 0.14;
        for (const [tone, corner] of [["overconfident", [0, most]], ["cautious", [most, 0]]]) {
          ctx.fillStyle = plot.colour(tone);
          ctx.beginPath();
          for (const [x, y] of [[0, 0], [most, most], corner]) ctx.lineTo(panel.px(x), panel.py(y));
          ctx.fill();
        }
        ctx.globalAlpha = 1;
        panel.grid();
        panel.line([0, most], [0, most], { colour: plot.colour("ink"), width: 1.5 });
        panel.clip(() => {
          for (const name of names) {
            const { stated, true: real } = maps[name];
            panel.line(stated, real, { colour: onGround(colours[name], at.stage), width: 2.4 });
            panel.points(stated, real, { fill: onGround(colours[name], at.stage), edge: plot.colour("ground"), size: 5, width: 1.2 });
          }
        });
        plot.write("overconfident", panel.left + 10, panel.top + 10, { colour: "overconfident", weight: 700 });
        plot.write("too cautious", panel.right - 10, panel.bottom - 26, { align: "right", colour: "cautious", weight: 700 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const { i } = cursor;
        main.clip(() => names.forEach((name) => main.ring(maps[name].stated[i], maps[name].true[i], { size: name === cursor.name ? 9 : 6, over: false, colour: plot.colour(name === cursor.name ? "hot" : "ink") })));
        names.forEach((name) => fill(name, [`${maps[name].stated[i].toFixed(1)} cm`, `${maps[name].true[i].toFixed(1)} cm`]));
        const [stated, real] = [maps[cursor.name].stated[i], maps[cursor.name].true[i]];
        show(`${(real / stated).toFixed(2)} times`, `the stated error is the true one for ${cursor.name}, in twelfth ${i + 1} of 12: ${honesty(real / stated)}.`);
      },
      point(panel, x, y) {
        let best = 30;
        for (const name of names) {
          maps[name].stated.forEach((s, i) => {
            const away = Math.hypot(panel.px(s) - panel.px(x), panel.py(maps[name].true[i]) - panel.py(y));
            if (away < best) (best = away), Object.assign(cursor, { name, i });
          });
        }
      },
      step(dx, dy) {
        cursor.i = clamp(cursor.i + Math.sign(dx), 0, 11);
        if (dy) cursor.name = names[(names.indexOf(cursor.name) - Math.sign(dy) + names.length) % names.length];
      },
    });
  };

  /* ---------- sharpness ---------- */

  PLOTS.sharpness = async (at) => {
    const { shares, edges, maps, colours } = await read("sharpness");
    const names = Object.keys(maps);
    let share = shares.indexOf(0.9);
    let cursor = nearestIn(edges, 50);
    const show = readout(at.read);
    const fill = seriesTable(at.controls, { caption: "Width of the intervals, and how much truth they hold", columns: ["Mean width", "Truth inside", "Narrower than the cursor"], rows: Object.assign(names.map((name) => ({ name, colour: colours[name], mark: "patch" })), { heading: "Satellites" }) });
    const plot = new Plot(at.stage, {
      label: "How wide the intervals of three maps are", stretch: true,
      height: (width) => (width < 520 ? 480 : clamp(innerHeight * 0.8, 520, 680)),
      draw(plot) {
        const each = (plot.height - 28 - 2 * 40 - 54) / 3;
        names.forEach((name, k) => {
          const { bars, mean } = maps[name];
          const panel = plot.panel(name, { left: 6, top: 28 + k * (each + 40), width: plot.width - 20, height: each }, axis({ from: 0, to: edges.at(-1), label: `Width of the ${percent(shares[share])} interval [cm]` }), axis({ from: 0, to: 1.06 * Math.max(...bars[share]), ticks: [], minors: [] }));
          panel.grid();
          plot.ctx.fillStyle = onGround(colours[name], at.stage);
          plot.ctx.globalAlpha = 0.78;
          bars[share].forEach((v, i) => plot.ctx.fillRect(panel.px(edges[i]), panel.py(v), panel.px(edges[i + 1]) - panel.px(edges[i]) - 0.5, panel.bottom - panel.py(v)));
          plot.ctx.globalAlpha = 1;
          panel.line([mean[share], mean[share]], [0, panel.y.high], { colour: plot.colour("ink"), width: 2 });
          panel.frame({ box: false, x: k === 2, y: false });
          plot.write(name, panel.left, panel.top - 21, { colour: "ink", weight: 650 });
          plot.write(`${plot.narrow ? "mean" : "mean width"} ${mean[share].toFixed(0)} cm, ${plot.narrow ? "" : "truth "}inside ${maps[name].inside[share].toFixed(0)} %`, panel.right, panel.top - 21, { align: "right" });
        });
      },
      over(plot) {
        for (const name of names) {
          plot.panels[name].cross(edges[cursor]);
          const { mean, inside, narrower } = maps[name];
          fill(name, [`${mean[share].toFixed(0)} cm`, `${inside[share].toFixed(0)} %`, `${narrower[share][cursor].toFixed(0)} %`]);
        }
        const best = names.reduce((a, b) => (maps[b].mean[share] < maps[a].mean[share] ? b : a));
        show(`${edges[cursor].toFixed(0)} cm`, `is the width at the cursor. The narrowest map, from ${best}, holds ${maps[best].inside[share].toFixed(0)} % of the truth where it promises ${percent(shares[share])}.`);
      },
      point: (_, x) => { cursor = nearestIn(edges, x); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, edges.length - 1);
      },
    });
    shareDial(at, shares, share, (i) => ((share = i), plot.redraw()));
  };

  /* ---------- ordered intervals ---------- */

  PLOTS["ordered-intervals"] = async (at) => {
    const data = await read("ordered-intervals");
    const { mean, sd, truth, shares, half, misses } = data;
    const n = mean.length;
    let share = shares.indexOf(0.9);
    let cursor = 75;
    const show = readout(at.read);
    const missed = (i) => Math.abs(truth[i] - mean[i]) > half[share] * sd[i];
    const plot = new Plot(at.stage, {
      label: "Intervals of 81 places, sorted by the true height, with those that miss in red", stretch: true,
      height: (width) => (width < 520 ? 420 : clamp(innerHeight * 0.74, 470, 640)),
      draw(plot) {
        const left = plot.narrow ? 46 : 62;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 64 }, axis({ from: -1, to: n, label: "Places, sorted by the truth" }), axis({ from: data.ylim[0], to: data.ylim[1], label: "Sea surface height [cm]" }));
        panel.grid();
        const wide = clamp((0.62 * panel.width) / n, 2, 7);
        panel.clip(() => mean.forEach((m, i) => {
          const colour = plot.colour(missed(i) ? "overconfident" : "cautious");
          panel.line([i, i], [m - half[share] * sd[i], m + half[share] * sd[i]], { colour, width: wide, alpha: 0.5 });
          panel.line([i - 0.4, i + 0.4], [m, m], { colour, width: 1.8 });
        }));
        panel.points(truth.map((_, i) => i), truth, { fill: plot.colour("ink"), size: 3 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        main.cross(cursor);
        main.points([cursor], [truth[cursor]], { fill: plot.colour("ink"), edge: plot.colour("hot"), size: 6, width: 2.4 });
        const [m, w] = [mean[cursor], half[share] * sd[cursor]];
        show(`${misses[share]} of ${n} miss`, `where ${((1 - shares[share]) * n).toFixed(0)} should. At ${place(data.lon[cursor], data.lat[cursor])} the interval runs from ${minus((m - w).toFixed(0))} to ${minus((m + w).toFixed(0))} cm and the truth, ${minus(truth[cursor].toFixed(0))} cm, is ${missed(cursor) ? "outside" : "inside"}.`);
      },
      point: (_, x) => { cursor = clamp(Math.round(x), 0, n - 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, n - 1);
      },
    });
    shareDial(at, shares, share, (i) => ((share = i), plot.redraw()));
  };

  /* ---------- worst block ---------- */

  PLOTS["worst-block"] = async (at) => {
    const { sizes, blocks, intervals } = await read("worst-block");
    const shares = intervals.map(({ stated }) => stated);
    let share = shares.indexOf(0.9);
    let cursor = 3;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Truth inside the interval in the worst and the best block, as the blocks shrink", stretch: true,
      height: (width) => (width < 520 ? 410 : clamp(innerHeight * 0.72, 460, 620)),
      draw(plot) {
        const left = plot.narrow ? 44 : 62;
        const { truth, chance, stated } = intervals[share];
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 84 }, axis({ from: -0.3, to: 3.3, ticks: [0, 1, 2, 3], minors: [], format: () => "" }), axis({ from: 0, to: 103, label: `Truth inside the ${percent(stated)} interval [%]` }));
        panel.band([0, 1, 2, 3], ...chance, { colour: plot.colour("shade") });
        panel.grid();
        panel.line([-0.3, 3.3], [100 * stated, 100 * stated], { colour: plot.colour("ink"), width: 1.5 });
        sizes.forEach((words, i) => {
          panel.line([i, i], [truth[0][i], truth[1][i]], { colour: plot.colour("soft"), width: 1.6 });
          words.forEach((text, k) => plot.write(text, panel.px(i), panel.bottom + 8 + 17 * k, { align: "center" }));
        });
        panel.points([0, 1, 2, 3], truth[1], { fill: plot.colour("cautious"), edge: plot.colour("ground"), size: 7.5, width: 1.6 });
        panel.points([0, 1, 2, 3], truth[0], { fill: plot.colour("overconfident"), edge: plot.colour("ground"), size: 7.5, width: 1.6 });
        panel.frame({ box: false, x: false });
        plot.write("Size of one block", panel.left + panel.width / 2, panel.bottom + 48, { align: "center", colour: "ink" });
      },
      over(plot) {
        const { main } = plot.panels;
        const { truth, chance, stated } = intervals[share];
        main.ring(cursor, truth[0][cursor], { size: 11, over: false, colour: plot.colour("hot") });
        main.ring(cursor, truth[1][cursor], { size: 11, over: false, colour: plot.colour("hot") });
        const [low, high] = truth.map((t) => t[cursor].toFixed(0));
        const least = chance[0][cursor];
        show(cursor ? `${low} % in the worst` : `${low} % in all`, `${cursor ? `of ${blocks[cursor]} blocks of ${sizes[cursor].join(" and ")}, and ${high} % in the best, where` : "of the field, where"} ${percent(stated)} is stated. ${truth[0][cursor] < least ? `Chance alone seldom goes below ${least.toFixed(0)} %, so the worst is really overconfident.` : `Chance alone goes down to ${least.toFixed(0)} %, so the worst is no proof.`}`);
      },
      point: (_, x) => { cursor = clamp(Math.round(x), 0, 3); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + Math.sign(dx), 0, 3);
      },
    });
    shareDial(at, shares, share, (i) => ((share = i), plot.redraw()));
  };

  /* ---------- error of averages ---------- */

  PLOTS["error-of-averages"] = async (at) => {
    const data = await read("error-of-averages");
    const lines = { "True error": data.true, "Stated, neighbours alike": data.stated, "Stated, pixels independent": data.alone };
    linePlot(at, {
      label: "Error of the average of a box by its size, true and stated in two ways",
      xs: data.side, first: data.side.length - 1, colours: { "True error": "#191919", "Stated, neighbours alike": BLUE, "Stated, pixels independent": "#c0392b" }, dashed: ["Stated, pixels independent"], dots: true,
      x: () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: [20, 50, 100, 200, 500], minors: [30, 40, 60, 70, 80, 90, 300, 400], format: String, label: "Side of the averaged box [km]" }),
      panels: [{ y: () => axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", ticks: [0.5, 1, 2, 5, 10], minors: [0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 3, 4, 6, 7, 8, 9], format: String, label: data.label }), lines }],
      caption: "Error of the average of one box at the cursor", columns: ["Error"], heading: "Line",
      cells: (name, i) => [`${lines[name][i].toFixed(1)} cm`],
      read: (i) => [`${(data.true[i] / data.alone[i]).toFixed(1)} times`, `the error stated for independent pixels is the true one, for a box of ${data.side[i].toFixed(0)} km. If neighbours count as alike, it is ${(data.true[i] / data.stated[i]).toFixed(1)} times.`],
    });
  };

  /* ---------- reliability ---------- */

  PLOTS.reliability = async (at) => {
    const { count, methods } = await read("reliability");
    let now = methods.GP;
    let cursor = 0.6;
    const show = readout(at.read);
    /** A staircase or a band, between its points. */
    const along = (xs, ys, x) => {
      const i = clamp(xs.findLastIndex((v) => v <= x), 0, xs.length - 2);
      const wide = xs[i + 1] - xs[i];
      return ys[i] + (wide ? clamp((x - xs[i]) / wide, 0, 1) : 0) * (ys[i + 1] - ys[i]);
    };
    choice(at.controls, "Which forecast", [["GP", "Gaussian process"], ["Neighbours", "Neighbours"]], "GP", (name) => {
      now = methods[name];
      plot.redraw();
    });
    const parts = ["Miscalibration", "Discrimination", "Uncertainty", "Brier score"];
    const home = at.controls.appendChild(element("div"));
    const fillParts = () => {
      home.replaceChildren();
      table(home, "The first, minus the second, plus the third gives the Brier score. Lower is better.", ["Part", "Value"], parts.map((name, i) => [name, now.parts[i].toFixed(4)]));
    };
    const plot = new Plot(at.stage, {
      label: "How often it rained against the forecast chance, and how often each chance was given",
      height: (width) => (width < 520 ? Math.min(width - 68, 400) + 160 : clamp(innerHeight * 0.88, 560, 760)),
      draw(plot) {
        const left = plot.narrow ? 54 : 64;
        const below = plot.narrow ? 70 : 100;
        const size = Math.min(plot.width - left - 14, plot.height - below - 90);
        const x = axis({ from: 0, to: 1, format: percent, label: "Forecast chance of rain" });
        const panel = plot.panel("main", { left, top: 10, width: size, height: size }, x, axis({ from: 0, to: 1, format: percent, label: "How often it rained" }));
        const grid = now.low.map((_, i) => now.at[0] + (i / (now.low.length - 1)) * (now.at[1] - now.at[0]));
        panel.band(grid, now.low, now.high, { colour: plot.colour("shade") });
        panel.grid();
        panel.line([0, 1], [0, 1], { colour: plot.colour("ink"), width: 1.4 });
        panel.line(...now.line, { colour: onGround(BLUE, at.stage), width: 2.8 });
        plot.write("happens more often than stated", panel.left + 10, panel.top + 10, { halo: plot.colour("ground") });
        plot.write("less often", panel.right - 10, panel.bottom - 26, { align: "right", halo: plot.colour("ground") });
        panel.frame({ box: false, x: false });
        const bars = plot.panel("bars", { left, top: panel.bottom + 24, width: size, height: below }, x, axis({ from: 0, to: 1.08 * Math.max(...now.bars), label: "Forecasts" }), { apartY: 30 });
        bars.grid();
        plot.ctx.fillStyle = onGround(BLUE, at.stage);
        now.bars.forEach((v, i) => plot.ctx.fillRect(bars.px(i / 40), bars.py(v), bars.width / 40 - 1, bars.bottom - bars.py(v)));
        bars.frame({ box: false });
        fillParts();
      },
      over(plot) {
        const { main, bars } = plot.panels;
        main.cross(cursor);
        bars.cross(cursor);
        const real = along(...now.line, cursor);
        const grid = now.low.map((_, i) => now.at[0] + (i / (now.low.length - 1)) * (now.at[1] - now.at[0]));
        const [low, high] = [along(grid, now.low, cursor), along(grid, now.high, cursor)];
        main.points([cursor], [real], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 6.5, width: 2 });
        const verdict = real > high ? "more often than an honest forecast would allow" : real < low ? "less often than an honest forecast would allow" : "as an honest forecast would";
        show(`${percent(real)} of the time`, `it rained where the forecast said ${percent(cursor)}, ${verdict}. Chances within its bar were given ${now.bars[clamp(Math.floor(cursor * 40), 0, 39)].toLocaleString("en")} times out of ${count.toLocaleString("en")}.`);
      },
      point: (_, x) => { cursor = clamp(x, 0, 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx * 0.01, 0, 1);
      },
    });
  };

  /* ---------- Murphy diagram ---------- */

  PLOTS["murphy-diagram"] = async (at) => {
    const { limits, loss, brier, colours, ylim } = await read("murphy-diagram");
    linePlot(at, {
      label: "Mean loss of users who act at different chances, for three forecasts of rain",
      xs: limits, first: nearestIn(limits, 0.95), colours, dashed: ["Always the mean"],
      x: () => axis({ from: 0, to: 1, format: percent, label: "Acts when the chance is above" }),
      panels: [{ y: () => axis({ from: 0, to: ylim[1], label: "Mean loss" }), lines: loss }],
      caption: "Loss of the user at the cursor, and the area under each line", columns: ["Loss", "Brier score"], heading: "Forecast",
      cells: (name, i) => [loss[name][i].toFixed(3), brier[name].toFixed(3)],
      read(i) {
        const [a, b] = [loss.GP[i], loss.Neighbours[i]];
        const [best, other] = a < b ? ["Gaussian process", "neighbours"] : ["neighbours", "Gaussian process"];
        const less = 100 * (1 - Math.min(a, b) / Math.max(a, b));
        return [`Acts above ${percent(limits[i])}`, less < 2 ? "is this user, whom the Gaussian process and the neighbours serve equally well." : `is this user, who loses ${less.toFixed(0)} % less with the ${best} than with the ${other}.`];
      },
    });
  };

  /* ---------- miscalibration against discrimination ---------- */

  PLOTS["score-plane"] = async (at) => {
    const data = await read("score-plane");
    const { methods, colours, unknown, scores, xlim, ylim } = data;
    const names = Object.keys(methods);
    const dots = names.flatMap((name) => [{ name, fold: null, x: methods[name].whole[1], y: methods[name].whole[0] }, ...methods[name].folds[0].map((y, fold) => ({ name, fold, x: methods[name].folds[1][fold], y }))]);
    let cursor = 0;
    const show = readout(at.read);
    const brier = ({ x, y }) => y - x + unknown;
    table(at.controls, "All folds together. Miscalibration minus discrimination, plus 0.25 for rain itself, is the Brier score.", ["Forecast", "Miscal.", "Discrim.", "Brier"], names.map((name) => [name, methods[name].whole[0].toFixed(4), Math.abs(methods[name].whole[1]).toFixed(3), brier({ x: methods[name].whole[1], y: methods[name].whole[0] }).toFixed(3)]));
    const plot = new Plot(at.stage, {
      label: "Miscalibration against discrimination of three forecasts of rain, for all stations and for five folds", stretch: true,
      height: (width) => (width < 520 ? 420 : clamp(innerHeight * 0.74, 470, 640)),
      draw(plot) {
        const left = plot.narrow ? 56 : 72;
        const panel = plot.panel("main", { left, top: 30, width: plot.width - left - 14, height: plot.height - 84 }, axis({ from: xlim[0], to: xlim[1], label: data.labels[0] }), axis({ from: ylim[0], to: ylim[1], format: (v) => (v ? v.toFixed(3) : "0"), label: data.labels[1] }));
        panel.grid();
        let last = 1e9;
        for (const score of scores) {
          const at = (y) => y + unknown - score;
          panel.clip(() => panel.line([at(ylim[0]), at(ylim[1])], ylim, { colour: plot.colour("raw"), width: 1.3 }));
          const px = panel.px(at(ylim[1]));
          if (px < panel.left + 12 || px > panel.right - 4 || last - px < 34) continue;
          last = px;
          plot.write(score.toFixed(2), px, panel.top - 20, { align: "center" });
        }
        for (const { name, fold, x, y } of [...dots].sort((a, b) => (a.fold === null) - (b.fold === null))) {
          panel.points([x], [y], { fill: onGround(colours[name], at.stage), edge: plot.colour("ground"), size: fold === null ? 9 : 5, width: fold === null ? 2 : 1 });
        }
        for (const name of names) {
          const [y, x] = methods[name].whole;
          const right = x < 0.02;
          plot.write(name, panel.px(x) + (right ? 14 : 0), panel.py(y) + (right ? 0 : 20), { align: right ? "left" : "center", middle: true, colour: "ink", weight: 700, halo: plot.colour("ground") });
        }
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const one = dots[cursor];
        const same = (y) => y + unknown - brier(one);
        main.clip(() => main.line([same(ylim[0]), same(ylim[1])], ylim, { colour: plot.colour("hot"), width: 1.8 }));
        // the same fold for the other forecasts
        for (const other of dots) if (other.fold === one.fold) main.ring(other.x, other.y, { size: other.fold === null ? 12 : 8, over: false, colour: plot.colour(other === one ? "hot" : "ink") });
        show(`Brier ${brier(one).toFixed(3)}`, `for ${one.name}, ${one.fold === null ? "all stations together" : `test fold ${one.fold + 1} of 5`}: miscalibration ${one.y.toFixed(4)}, discrimination ${Math.abs(one.x).toFixed(3)}. The orange line holds every forecast with that score.`);
      },
      point(panel, x, y) {
        const i = panel.nearest({ count: dots.length, x: dots.map((d) => d.x), y: dots.map((d) => d.y) }, panel.px(x), panel.py(y), 60);
        if (i >= 0) cursor = i;
      },
      step(dx, dy) { cursor = (cursor + Math.sign(dx + dy) + dots.length) % dots.length; },
    });
  };

  /* ---------- tail calibration ---------- */

  PLOTS["tail-calibration"] = async (at) => {
    const { at: xs, laws, count, ylim } = await read("tail-calibration");
    const limits = Object.keys(count);
    const names = Object.keys(laws);
    const tones = ["#9ec5f4", "#3987e5", "#0d366b"];
    const last = xs.length - 1;
    linePlot(at, {
      label: "Extremes seen over extremes stated, by their place in the stated tail, for two laws",
      xs, first: last, colours: Object.fromEntries(limits.map((name, i) => [name, tones[i]])), small: 540, tall: 0.88,
      x: () => axis({ from: 0, to: 1, ticks: [0, 0.5, 1], minors: [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], format: (v) => ({ 0: "just above", 0.5: "", 1: "far out" })[v], label: "Place in the stated tail" }),
      panels: names.map((name) => ({
        title: name, lines: laws[name],
        y: () => axis({ from: ylim[0], to: ylim[1], label: "Extremes seen / stated" }),
        under: (panel) => panel.line([0, 1], [0, 1], { colour: panel.plot.colour("ink"), width: 1.4 }),
      })),
      caption: "Extremes seen so far over those stated, at the cursor", columns: [...names.map((name) => name.replace("Extreme value (GEV)", "Extreme value")), "Seen"], heading: "Above",
      cells: (limit, i) => [...names.map((name) => laws[name][limit][i].toFixed(2)), count[limit].toLocaleString("en")],
      read(i) {
        const worst = limits.at(-1);
        const [a, b] = names.map((name) => laws[name][worst][i]);
        return i === last
          ? [`${b.toFixed(2)} and ${a.toFixed(2)}`, `are the extremes above ${worst} seen for each one stated, by the extreme value law and by the Gaussian. 1 is honest, and less means that too many were stated.`]
          : [`${percent(xs[i])} of the tail`, `is at the cursor. An honest forecast has seen ${xs[i].toFixed(2)} by here. Above ${worst}, the Gaussian has ${a.toFixed(2)} and the extreme value law ${b.toFixed(2)}.`];
      },
    });
  };

  /* ---------- possible futures ---------- */

  PLOTS["possible-futures"] = async (at) => {
    const data = await read("possible-futures");
    const { days, mean, sd, half, truth, paths, lowest, past } = data;
    const [count, n] = paths.shape;
    const path = (k) => Array.from(paths.subarray(k * n, (k + 1) * n));
    let shown = 12;
    let [chosen, cursor] = [lowest.slice(0, 12).indexOf(Math.min(...lowest.slice(0, 12))), 9];
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Transport of the Florida Current before Hurricane Sandy, possible futures, and what came", stretch: true,
      height: (width) => (width < 520 ? 420 : clamp(innerHeight * 0.74, 470, 640)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const blue = onGround(BLUE, at.stage);
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 }, axis({ from: past[0][0] - 2, to: days.at(-1) + 2, kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }));
        panel.grid();
        panel.clip(() => {
          panel.band(days, mean.map((m, i) => m - half * sd[i]), mean.map((m, i) => m + half * sd[i]), { colour: blue, alpha: 0.2 });
          for (let k = 0; k < shown; k++) panel.line(days, path(k), { colour: blue, width: 1.2, alpha: 0.7 });
          panel.line(past[0], past[1], { colour: plot.colour("ink"), width: 2.4 });
          panel.line([days[0], days[0]], data.ylim, { colour: plot.colour("ink"), width: 1.4, dash: [6, 4] });
        });
        panel.points(days, truth, { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 4, width: 1.6 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const own = path(chosen);
        main.clip(() => main.line(days, own, { colour: plot.colour("hot"), width: 3 }));
        main.cross(days[cursor]);
        main.points([days[cursor]], [own[cursor]], { fill: plot.colour("hot"), edge: plot.colour("ground"), size: 6, width: 2 });
        const least = Math.min(...lowest.slice(0, shown));
        show(`${own[cursor].toFixed(1)} Sv`, `on ${date(days[cursor])} in the orange future, whose lowest day has ${lowest[chosen].toFixed(1)} Sv. The lowest of the ${shown} futures reaches ${least.toFixed(1)}, and the hurricane brought ${data.came[0].toFixed(1)}.`);
      },
      point(panel, x, y) {
        cursor = nearestIn(days, x);
        const away = (k) => Math.abs(paths[k * n + cursor] - y);
        chosen = Array.from({ length: shown }, (_, k) => k).reduce((a, b) => (away(b) < away(a) ? b : a));
      },
      step(dx, dy) {
        cursor = clamp(cursor + dx, 0, n - 1);
        chosen = (chosen + Math.sign(dy) + shown) % shown;
      },
    });
    dial(at.controls, { name: "Futures to draw", low: 1, high: count, step: 1, value: shown, print: String, change(v) { shown = v; chosen = Math.min(chosen, v - 1); plot.redraw(); } });
    table(at.controls, "What came, in the 30 days", ["", "Lowest day", "Average"], [["Transport", `${data.came[0].toFixed(1)} Sv`, `${data.came[1].toFixed(1)} Sv`]]);
  };

  /* ---------- stated error, true error, ratio ---------- */

  PLOTS["spread-error-maps"] = async (at) => {
    const data = await read("spread-error-maps");
    const fields = data.fields.map((values) => field(values, data.lon, data.lat));
    const scales = data.scales.map(colourScale);
    const cursor = { x: -59.4, y: 36.6 };
    const show = readout(at.read);
    const size = (width) => tiles(width, 3, { columns: width < 520 ? 2 : 3, tall: tallness(data) });
    const plot = new Plot(at.stage, {
      label: "Maps of the stated error, of the true error, and of their ratio",
      height: (width) => size(width).height,
      draw(plot) {
        const { boxes, bars, first } = size(plot.width);
        this.bars = fields.map((one, k) => {
          const panel = plot.panel(`map${k}`, boxes[k], ...mapAxes(data, 4, plot.width < 700 && [-64, -58]));
          paint(panel, one, scales[k]);
          panel.grid({ over: true });
          panel.frame({ y: first(k) });
          plot.write(scales[k].title, panel.left, panel.top - 22, { colour: "ink", weight: 650 });
          const look = k === 2 ? { ticks: [-2, -1, 0, 1, 2], format: (v) => ({ "-2": "¼", "-1": "½", 0: "1", 1: "2", 2: "4" })[v] } : { ticks: [0, 10, 20] };
          return colourBar(plot, { ...scales[k], name: k === 2 ? "times" : "cm" }, { ...bars[k], ...look });
        });
      },
      over(plot) {
        const found = fields.map((one) => one.at(cursor.x, cursor.y));
        found.forEach((v, k) => {
          plot.panels[`map${k}`].cross(cursor.x, cursor.y, { over: true });
          plot.panels[`map${k}`].ring(cursor.x, cursor.y);
          markBar(plot, this.bars[k], v);
        });
        const ratio = 2 ** found[2];
        show(`${ratio.toFixed(1)} times`, `the stated error is the true one at ${place(cursor.x, cursor.y)}: ${found[1].toFixed(0)} cm against ${found[0].toFixed(0)} cm stated, so the map is ${honesty(ratio)} there.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.2),
    });
  };

  /* ---------- possible maps ---------- */

  PLOTS["possible-maps"] = async (at) => {
    const data = await read("possible-maps");
    const { best, truth, draws } = data;
    const [count, ny, nx] = draws.shape;
    const scale = colourScale(data.scale);
    const levels = Array.from({ length: 34 }, (_, i) => +((i - 14) * data.contour).toFixed(1));
    const ready = (values) => {
      const one = field(values, data.lon, data.lat);
      return { one, lines: contours(one, levels, 3) };
    };
    const possible = Array.from({ length: count }, () => null);
    const draw = (k) => (possible[k] ??= ready(Object.assign(draws.subarray(k * nx * ny, (k + 1) * nx * ny), { shape: [ny, nx] })));
    const fixed = [ready(best), ready(truth)];
    let four = 0;
    const cursor = { x: -59, y: 38.4 };
    const show = readout(at.read);
    const size = (width) => tiles(width, 6, { columns: width < 700 ? 2 : 3, tall: tallness(data), one: true, most: 0.42 });
    const plot = new Plot(at.stage, {
      label: "The best estimate of sea surface height, the truth, and four other maps that agree with the readings",
      height: (width) => size(width).height,
      draw(plot) {
        const { boxes, bars, first, lowest } = size(plot.width);
        [...fixed, ...[0, 1, 2, 3].map((k) => draw(4 * four + k))].forEach(({ one, lines }, k) => {
          const panel = plot.panel(`map${k}`, boxes[k], ...mapAxes(data, 4, plot.width < 700 && [-64, -58]));
          paint(panel, one, scale);
          panel.clip(() => lines.forEach((pieces, i) => drawContours(panel, one, pieces, { width: levels[i] ? 0.7 : 1.8, alpha: 0.75 })));
          panel.grid({ over: true });
          panel.frame({ x: lowest(k), y: first(k) });
          plot.write(["Best estimate", "Truth"][k] ?? `Possible ${4 * four + k - 1}`, panel.left, panel.top - 22, { colour: "ink", weight: 650 });
        });
        this.bar = colourBar(plot, scale, bars[0]);
      },
      over(plot) {
        for (const panel of Object.values(plot.panels)) panel.cross(cursor.x, cursor.y, { over: true }), panel.ring(cursor.x, cursor.y);
        const [a, b] = fixed.map(({ one }) => one.at(cursor.x, cursor.y));
        markBar(plot, this.bar, a);
        const all = Array.from({ length: count }, (_, k) => draw(k).one.at(cursor.x, cursor.y));
        const two = (v) => minus(v.toFixed(2));
        show(`${two(a)} m`, `is the best estimate at ${place(cursor.x, cursor.y)}. The ${count} possible maps run from ${two(Math.min(...all))} to ${two(Math.max(...all))} m, and the truth is ${two(b)} m.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.2),
    });
    player(at.controls, { count: count / 4, first: 0, name: "Four of the 40 possible maps", print: (i) => `${4 * i + 1} to ${4 * i + 4}`, pause: 1100, visible: () => plot.visible, change(i) { four = i; plot.redraw(); } });
  };

  /* ---------- value and doubt in one map ---------- */

  PLOTS["map-with-doubt"] = async (at) => {
    const data = await read("map-with-doubt");
    const { limits, steps, fan } = data;
    const starts = fan.map((_, i) => fan.slice(0, i).flat().length); // where each ring begins in the table
    const flat = stepScale({ levels: Array.from({ length: fan.flat().length + 1 }, (_, i) => i), colours: fan.flat(), extend: "neither" });
    /** The place in the fan of a value and its doubt: ring, and part of the ring. */
    const classOf = (value, doubt) => {
      const ring = steps.filter((s) => doubt >= s).length;
      const parts = fan[ring].length;
      return [ring, Math.floor(clamp((value - limits[0]) / (limits[1] - limits[0]), 0, 1 - 1e-9) * parts)];
    };
    const side = 401;
    const maps = {};
    const ready = (name) => (maps[name] ??= (() => {
      const [value, doubt] = ["value", "doubt"].map((what) => field(data.maps[name][what], data.lon, data.lat, { kernel: "linear" }));
      const classes = Object.assign(new Float32Array(side * side), { shape: [side, side] });
      const one = field(classes, data.lon, data.lat, { kernel: "nearest" });
      for (let k = 0; k < classes.length; k++) {
        const [x, y] = [one.across(k % side), one.up(Math.floor(k / side))];
        const [ring, part] = classOf(value.at(x, y), doubt.at(x, y));
        classes[k] = starts[ring] + part + 0.5;
      }
      return { value, doubt, one };
    })());
    let name = "1 altimeter";
    const cursor = { x: -58.4, y: 38.2 };
    const show = readout(at.read);
    const box = (width) => {
      const size = mapBox(width, data).box;
      const reach = Math.min(size.width * 0.3, 128);
      return { size, reach, height: size.top + size.height + 50 + reach + 34 };
    };
    const wedge = (ctx, x, y, reach, ring, part) => {
      const parts = fan[ring].length;
      const angle = (share) => ((-150 + 120 * share) * Math.PI) / 180;
      ctx.beginPath();
      ctx.arc(x, y, (reach * (4 - ring)) / 4, angle(part / parts), angle((part + 1) / parts));
      ctx.arc(x, y, (reach * (3 - ring)) / 4, angle((part + 1) / parts), angle(part / parts), true);
      ctx.closePath();
    };
    const key = (plot) => {
      const { size, reach, height } = box(plot.width);
      return [size.left + size.width / 2, height - 14, reach];
    };
    const plot = new Plot(at.stage, {
      label: "Sea surface height in colours that merge and fade to grey where the map is unsure",
      height: (width) => box(width).height,
      draw(plot) {
        const { size } = box(plot.width);
        const panel = plot.panel("map", size, ...mapAxes(data));
        paint(panel, ready(name).one, flat);
        panel.grid({ over: true });
        panel.frame();
        const { ctx } = plot;
        const [x, y, reach] = key(plot);
        fan.forEach((colours, ring) => colours.forEach((colour, part) => {
          wedge(ctx, x, y, reach, ring, part);
          Object.assign(ctx, { fillStyle: `#${colour}`, strokeStyle: plot.colour("ground"), lineWidth: 1.4 });
          ctx.fill();
          ctx.stroke();
        }));
        const spot = (share, r) => [x + r * Math.cos(((-150 + 120 * share) * Math.PI) / 180), y + r * Math.sin(((-150 + 120 * share) * Math.PI) / 180)];
        [limits[0], (limits[0] + limits[1]) / 2, limits[1]].forEach((v, i) => plot.write(minus(String(+v.toFixed(1))), ...spot(i / 2, reach + 14), { align: "center", middle: true }));
        steps.forEach((v, i) => plot.write(String(v), spot(1, (reach * (3 - i)) / 4)[0] + 7, spot(1, (reach * (3 - i)) / 4)[1] + 7, { middle: true }));
        plot.write("Height [m]", x - reach - 12, y - reach * 0.82, { align: "center", colour: "ink" });
        plot.write("Doubt [m]", x + reach * 0.62 + 20, y - 6, { colour: "ink", middle: true });
      },
      over(plot) {
        const { map } = plot.panels;
        map.cross(cursor.x, cursor.y, { over: true });
        map.ring(cursor.x, cursor.y);
        const { value, doubt } = ready(name);
        const [v, s] = [value.at(cursor.x, cursor.y), doubt.at(cursor.x, cursor.y)];
        const [ring, part] = classOf(v, s);
        wedge(plot.ctx, ...key(plot), ring, part);
        Object.assign(plot.ctx, { strokeStyle: plot.colour("hot"), lineWidth: 3.4 });
        plot.ctx.stroke();
        show(`${minus(v.toFixed(2))} ± ${s.toFixed(2)} m`, `at ${place(cursor.x, cursor.y)}, as height and standard deviation. Such doubt leaves ${["all eight colours", "four colours", "two colours", "one colour, which says nothing"][ring]}.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.2),
    });
    choice(at.controls, "Satellites", Object.keys(data.maps).map((one) => [one, one.replace(" (SWOT)", "")]), name, (chosen) => {
      name = chosen;
      plot.redraw();
    });
  };

  /* ---------- a line with doubt ---------- */

  PLOTS["front-with-doubt"] = async (at) => {
    const data = await read("front-with-doubt");
    const { mean, sd, edges, chance } = data;
    const [middle, truth] = [mean, data.truth].map((values) => field(values, data.lon, data.lat));
    // nothing is painted where the line is unlikely
    const band = { low: edges[0], high: edges[3], table: Uint32Array.from({ length: 2048 }, (_, i) => {
      const z = edges[0] + ((i + 0.5) / 2048) * (edges[3] - edges[0]);
      return z > edges[1] && z < edges[2] ? 0xffecb07f : 0xfff6dcc9;
    }) };
    let level = data.level;
    let now;
    const set = (v) => {
      level = v;
      // how many standard deviations the estimate lies above the level
      const away = field(Object.assign(mean.map((m, k) => (m - level) / sd[k]), { shape: mean.shape }), data.lon, data.lat);
      now = { away, best: contours(middle, [level], 4)[0], real: contours(truth, [level], 1)[0] };
    };
    set(level);
    const cursor = { x: -61.4, y: 34.4 };
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Where a line of equal height could lie: the best estimate, its doubt, and the true line",
      height: (width) => mapBox(width, data).height - (width < 520 ? 52 : 0),
      draw(plot) {
        const panel = plot.panel("map", mapBox(plot.width, data).box, ...mapAxes(data));
        panel.fill("#fff");
        paint(panel, now.away, band);
        panel.grid({ over: true });
        panel.clip(() => {
          drawContours(panel, middle, now.best, { colour: BLUE, width: 2.8 });
          drawContours(panel, truth, now.real, { width: 2.4 });
        });
        panel.frame();
      },
      over(plot) {
        const { map } = plot.panels;
        map.cross(cursor.x, cursor.y, { over: true });
        map.ring(cursor.x, cursor.y);
        const z = now.away.at(cursor.x, cursor.y);
        const above = chance[bin(z, data.z, chance.length)];
        const word = z > edges[0] && z < edges[3] ? (z > edges[1] && z < edges[2] ? "The line could well run here." : "The line could just run here.") : "The line hardly runs here.";
        show(above > 99.5 ? "Above 99 %" : above < 0.5 ? "Under 1 %" : `${above.toFixed(0)} %`, `is the chance that the height at ${place(cursor.x, cursor.y)} is above ${(level / 100).toFixed(1)} m. ${word} The truth there is ${minus((truth.at(cursor.x, cursor.y) / 100).toFixed(2))} m.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.2),
    });
    dial(at.controls, { name: "The line at a height of", low: -20, high: 100, step: 10, value: level, print: (v) => `${minus((v / 100).toFixed(1))} m`, change(v) { set(v); plot.redraw(); } });
  };

  /* ---------- spectrum of the errors ---------- */

  PLOTS["spread-by-scale"] = async (at) => {
    const data = await read("spread-by-scale");
    const lines = { "The ocean": data.ocean, "True error": data.true, "Stated error": data.stated };
    linePlot(at, {
      label: "Power of the ocean, of the true error and of the stated error by wavelength",
      xs: data.k, first: nearestIn(data.k, 1 / 80, Math.log), colours: { "The ocean": "#191919", "True error": "#c0392b", "Stated error": BLUE },
      x: () => axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", label: "Wavenumber [cycles/km]" }), inverse: { ticks: data.wavelengths, label: "Wavelength [km]" },
      panels: [{
        y: () => axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", label: data.label }), lines,
        under: (panel) => panel.band(data.k, ...data.chance, { colour: onGround(BLUE, at.stage), alpha: 0.25 }),
      }],
      caption: "Power at the cursor. The pale band is the range of the stated error by chance.", columns: ["Power"], heading: "Line",
      cells: (name, i) => [small(lines[name][i])],
      read(i) {
        const share = data.amplitude[i];
        return [`${(1 / data.k[i]).toFixed(0)} km`, `is the size at the cursor. The stated error there has ${share < 0.01 ? "under 1" : (100 * share).toFixed(0)} % of the height of the true one, so the map is ${honesty(1 / share)}.`];
      },
    });
  };

  /* ---------- skill map ---------- */

  PLOTS["skill-map"] = async (at) => {
    const data = await read("skill-map");
    const make = (values) => field(values, data.lon, data.lat);
    const scores = data.scores.map((one) => ({ ...one, map: make(one.skill), each: one.each.map(make) }));
    const scale = colourScale(data.scale);
    let now = scores[0];
    const cursor = { x: -59.4, y: 36.6 };
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Where one wide swath gives a better forecast than four altimeters",
      height: (width) => mapBox(width, data).height,
      draw(plot) {
        const size = mapBox(plot.width, data);
        const panel = plot.panel("map", size.box, ...mapAxes(data));
        paint(panel, now.map, scale);
        panel.grid({ over: true });
        panel.frame();
        this.bar = colourBar(plot, { ...scale, name: `${now.name} lower with SWOT [%]` }, { ...size.bar, ticks: [-100, -50, 0, 50, 100] });
      },
      over(plot) {
        const { map } = plot.panels;
        map.cross(cursor.x, cursor.y, { over: true });
        map.ring(cursor.x, cursor.y);
        const [four, swath] = now.each.map((one) => one.at(cursor.x, cursor.y));
        markBar(plot, this.bar, now.map.at(cursor.x, cursor.y));
        show(`${swath.toFixed(1)} against ${four.toFixed(1)} cm`, `is the ${now.name} of the wide swath and of the four altimeters at ${place(cursor.x, cursor.y)}. The swath is better in ${now.better.toFixed(0)} % of the places, and scores ${now.whole[1].toFixed(1)} against ${now.whole[0].toFixed(1)} cm over the whole map.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.2),
    });
    choice(at.controls, "What to score", [[0, "Error and bands (CRPS)"], [1, "Error alone (RMSE)"]], 0, (i) => {
      now = scores[i];
      plot.redraw();
    });
  };

  /* ---------- sections over longitude and time ---------- */

  const along = ({ lon }, step) => mapAxes({ lon, lat: [0, 1] }, step)[0];

  PLOTS["coverage-section"] = async (at) => {
    const data = await read("coverage-section");
    const { days, latitudes } = data;
    const ready = data.intervals.map((one) => {
      const shape = { shape: one.count.shape };
      const [low, high] = one.chance.map((c) => c * latitudes);
      // the limits are rounded, so allow for that
      const flags = field(Object.assign(one.count.map((c) => +(c < low - 0.01 || c > high + 0.01)), shape), data.lon, days, { kernel: "linear" });
      return { ...one, low, high, flags, outline: contours(flags, [0.5], 1)[0], map: field(Object.assign(one.count.map((c) => (100 * c) / latitudes), shape), data.lon, days, { kernel: "linear" }), scale: colourScale({ ...data.scale, centre: 100 * one.stated }) };
    });
    let now = ready.find(({ stated }) => stated === 0.9);
    const cursor = { x: -61.2, y: days[0] + 25 };
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Share of latitudes on which the truth lay inside the interval, by longitude and day", stretch: true,
      height: (width) => (width < 520 ? 500 : clamp(innerHeight * 0.8, 520, 700)),
      draw(plot) {
        const { left, right, below } = plot.narrow ? { left: 52, right: 10, below: 96 } : { left: 66, right: 92, below: 34 };
        const box = { left, top: 10, width: plot.width - left - right, height: plot.height - below - 10 };
        const panel = plot.panel("main", box, along(data, 2), axis({ from: days[1], to: days[0], kind: "time" }));
        paint(panel, now.map, now.scale);
        panel.grid({ over: true });
        panel.clip(() => drawContours(panel, now.flags, now.outline, { width: 2.2 }));
        panel.frame();
        const s = 100 * now.stated;
        const ticks = [0, s / 3, (2 * s) / 3, s, 50 + s / 2, 100];
        this.bar = colourBar(plot, { ...now.scale, name: `Latitudes inside the ${percent(now.stated)} interval [%]` }, { ...(plot.narrow ? { left, top: panel.bottom + 38, width: box.width, height: 11 } : { left: panel.right + 20, top: 40, width: 13, height: box.height - 60 }), ticks, format: (v) => v.toFixed(0) });
      },
      over(plot) {
        const { main } = plot.panels;
        main.cross(cursor.x, cursor.y, { over: true });
        main.ring(cursor.x, cursor.y);
        const count = now.count[cellOf(now.map, cursor.x, cursor.y)];
        markBar(plot, this.bar, (100 * count) / latitudes);
        const verdict = count < now.low - 0.01 ? "fewer than chance explains, so overconfident" : count > now.high + 0.01 ? "more than chance explains, so too cautious" : "which chance alone could give";
        show(`${count} of ${latitudes}`, `latitudes lie inside at ${longitude(cursor.x, 1)} on ${date(cursor.y)}, ${verdict}. Over the whole section it is ${percent(now.overall)}, where ${percent(now.stated)} is stated.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y: clamp(Math.round(y), ...days) }),
      step(dx, dy) {
        cursor.x = clamp(cursor.x + 0.2 * dx, ...data.lon);
        cursor.y = clamp(cursor.y - dy, ...days);
      },
    });
    shareDial(at, ready.map(({ stated }) => stated), ready.indexOf(now), (i) => ((now = ready[i]), plot.redraw()));
  };

  PLOTS["doubt-sections"] = async (at) => {
    const data = await read("doubt-sections");
    const { days, latitudes } = data;
    const scales = data.scales.map(colourScale);
    const [, ny, nx] = data.error.shape;
    const cut = (all, k) => Object.assign(all.slice(k * nx * ny, (k + 1) * nx * ny), { shape: [ny, nx] });
    let now;
    let chosen = data.shown;
    const set = (k) => {
      chosen = k;
      const [error, sd] = [cut(data.error, k), cut(data.sd, k)];
      const shape = { shape: [ny, nx] };
      now = [Object.assign(error.map(Math.abs), shape), sd, Object.assign(error.map((e, i) => e / sd[i]), shape)].map((values) => field(values, data.lon, days, { kernel: "linear" }));
    };
    set(chosen);
    const cursor = { x: -59.2, y: days[0] + 25 };
    const show = readout(at.read);
    const size = (width) => tiles(width, 3, { columns: 3, tall: width < 520 ? 3.4 : 1.7, most: 0.62 });
    const plot = new Plot(at.stage, {
      label: "Error, stated error and their ratio by longitude and day along one latitude",
      height: (width) => size(width).height,
      draw(plot) {
        const { boxes, bars } = size(plot.width);
        this.bars = now.map((one, k) => {
          const panel = plot.panel(`part${k}`, boxes[k], plot.narrow ? axis({ from: data.lon[0], to: data.lon[1], ticks: [-60], minors: [-64, -62, -58, -56], format: (v) => longitude(v) }) : along(data, 4), axis({ from: days[1], to: days[0], kind: "time" }));
          paint(panel, one, scales[k]);
          panel.grid({ over: true });
          panel.frame({ y: !k });
          plot.write(plot.narrow ? ["Error", "Stated", "Ratio"][k] : scales[k].title, panel.left, panel.top - 22, { colour: "ink", weight: 650 });
          return colourBar(plot, { ...scales[k], name: k === 2 ? "times" : "cm" }, { ...bars[k], ticks: k === 2 ? [-2, 0, 2] : plot.narrow ? [0, 30] : [0, 20, 40] });
        });
      },
      over(plot) {
        const found = now.map((one) => one.values[cellOf(one, cursor.x, cursor.y)]);
        found.forEach((v, k) => {
          plot.panels[`part${k}`].cross(cursor.x, cursor.y, { over: true });
          plot.panels[`part${k}`].ring(cursor.x, cursor.y);
          markBar(plot, this.bars[k], v);
        });
        const times = Math.abs(found[2]);
        show(`${found[0].toFixed(0)} cm off`, `where ${found[1].toFixed(0)} cm is stated, at ${longitude(cursor.x, 1)} on ${date(cursor.y)}. The map is ${found[2] > 0 ? "too high" : "too low"} by ${times.toFixed(1)} times the stated error${times > 1.645 ? ", outside its 90 % interval" : ""}.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y: clamp(Math.round(y), ...days) }),
      step(dx, dy) {
        cursor.x = clamp(cursor.x + 0.2 * dx, ...data.lon);
        cursor.y = clamp(cursor.y - dy, ...days);
      },
    });
    dial(at.controls, { name: "Along the latitude", low: 0, high: latitudes.length - 1, step: 1, value: chosen, print: (k) => `${latitudes[k]}°N`, change(k) { set(k); plot.redraw(); } });
  };

  /* ---------- error by distance ---------- */

  PLOTS["error-by-distance"] = async (at) => {
    const { distance, maps, colours, xlim, ylim, label } = await read("error-by-distance");
    const names = Object.keys(maps);
    const cm = (v) => (v === null ? "none" : `${v.toFixed(1)} cm`);
    const now = linePlot(at, {
      label: "Stated error as lines and true error as dots, by distance to the nearest reading",
      xs: distance, first: distance.indexOf(0.7), colours,
      x: (plot) => axis({ from: 0, to: xlim[1], label: plot.narrow ? "Distance to a reading (1 = 1° or 7 days)" : label }),
      panels: [{
        y: () => axis({ from: 0, to: ylim[1], label: "Error [cm]" }), lines: Object.fromEntries(names.map((name) => [name, maps[name].stated])),
        above(panel) {
          for (const name of names) if (!now?.hidden.has(name)) panel.points(distance, maps[name].true, { fill: onGround(colours[name], at.stage), edge: panel.plot.colour("ground"), size: 5.5, width: 1.4 });
          panel.plot.write("lines: stated, dots: true", panel.left + 10, panel.top + 8, { halo: panel.plot.colour("ground") });
        },
        over(panel, i) {
          for (const name of names) if (maps[name].true[i] !== null && !now.hidden.has(name)) panel.ring(distance[i], maps[name].true[i], { size: 8, over: false, colour: panel.plot.colour("hot") });
        },
      }],
      caption: "At this distance from the nearest reading", columns: ["Stated", "True"], heading: "Satellites",
      cells: (name, i) => [cm(maps[name].stated[i]), cm(maps[name].true[i])],
      read(i) {
        const far = names.filter((name) => maps[name].true[i] !== null);
        const worst = far.reduce((a, b) => (Math.abs(Math.log(maps[b].stated[i] / maps[b].true[i])) > Math.abs(Math.log(maps[a].stated[i] / maps[a].true[i])) ? b : a));
        const ratio = maps[worst].stated[i] / maps[worst].true[i];
        return [`${ratio.toFixed(1)} times`, `the true error is what ${worst} states at a distance of ${distance[i].toFixed(1)}, the least honest of the maps there: ${honesty(1 / ratio)}.`];
      },
    });
  };
}
