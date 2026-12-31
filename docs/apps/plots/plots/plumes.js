/* Plumes and rare events. */
"use strict";

{
  const {
    INK, clamp, axis, longitude, latitude, colourScale, colourBar, markBar, Plot, dial, seriesTable, bars,
    readout, onGround, read, mapBox, mapAxes,
  } = { ...Geo, ...Common };


  const kg = (v) => `${Math.round(v).toLocaleString("en")} kg/h`;
  const percent = (share) => (share > 0 && share < 0.0005 ? "less than 0.1 %" : share > 0 && share < 0.1 ? `${(100 * share).toFixed(1)} %` : `${(100 * share).toFixed(0)} %`);
  /** 1st, 2nd, 3rd, 4th, 11th, 21st. */
  const rank = (n) => `${n.toLocaleString("en")}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] ?? "th"}`;

  /* ---------- source map ---------- */

  PLOTS["source-map"] = async (at) => {
    const data = await read("sources");
    const n = data.rate.length;
    const scale = colourScale(data.scale);
    const [west, east, south, north] = data.box;
    const box = { lon: [west, east], lat: [south, north] };
    const least = [0, 50, 100, 200, 500, 1000, 2000, 5000]; // steps of the slider   [kg/h]
    let floor = 0;
    let cursor = 0; // sources are sorted, the largest first
    let dots;
    const show = readout(at.read);
    const tones = data.rate.map(scale.colour);

    const plot = new Plot(at.stage, {
      label: "Map of methane sources in the Permian Basin as circles, larger and darker for a larger emission rate",
      height: (width) => mapBox(width, box).height,
      draw(plot) {
        const size = mapBox(plot.width, box);
        const panel = plot.panel("map", size.box, ...mapAxes(box, 1));
        panel.grid();
        // the kit gives an area in square points on a map of a known width
        const pixels = panel.width / data.map_inches / data.points_per_inch;
        const radius = data.rate.map((r) => Math.max(0.9, (Math.sqrt((data.biggest * r) / data.rate[0]) / 2) * pixels));
        dots = { count: n, x: data.lon, y: data.lat, size: radius };
        // white around the large ones, on dark ground too; the small ones only stand apart
        const edge = (i) => (radius[i] > 2.5 ? "#fff" : plot.colour("ground"));
        panel.clip(() => {
          panel.dots({ ...dots, colour: tones, edge, alpha: floor ? 0.12 : 1 });
          if (floor) panel.dots({ ...dots, colour: tones, edge, keep: (i) => data.rate[i] >= floor });
        });
        panel.frame();
        this.bar = colourBar(plot, scale, size.bar);
      },
      over(plot) {
        const { map: panel } = plot.panels;
        panel.ring(data.lon[cursor], data.lat[cursor], { size: dots.size[cursor] + 4, colour: "#f9b13c" });
        markBar(plot, this.bar, data.rate[cursor]);
        const kept = floor ? data.rate.filter((r) => r >= floor).length : n;
        const own = data.emitted[cursor] - (cursor ? data.emitted[cursor - 1] : 0);
        show(kg(data.rate[cursor]), `the ${cursor ? `${rank(cursor + 1)} largest` : "largest"} of ${n.toLocaleString("en")} sources, ${percent(own)} of all that they emit, at ${latitude(data.lat[cursor], 2)} ${longitude(data.lon[cursor], 2)}.${floor ? ` ${kept.toLocaleString("en")} sources emit ${kg(floor)} or more.` : ""}`);
      },
      point(panel, x, y) {
        const i = panel.nearest({ ...dots, keep: (k) => data.rate[k] >= floor }, panel.px(x), panel.py(y), 40);
        if (i >= 0) cursor = i;
      },
      step(dx, dy) {
        cursor = clamp(cursor + dx - dy, 0, n - 1);
      },
    });
    dial(at.controls, {
      name: "Show sources from", low: 0, high: least.length - 1, step: 1, value: 0, print: (i) => (i ? kg(least[i]) : "all sizes"),
      change(i) {
        floor = least[i];
        plot.redraw();
      },
    });
  };

  /* ---------- exceedance curve ---------- */

  PLOTS.exceedance = async (at) => {
    const data = await read("sources");
    const n = data.rate.length;
    let cursor = data.cut - 1; // the smallest source that still counts as large
    const show = readout(at.read);
    const set = bars(at.controls, "The sources to the right of the line", [["Their share of all sources", INK], ["Their share of all methane", "#d95f02"]]);

    const plot = new Plot(at.stage, {
      label: "Share of methane sources at least as large as each emission rate, on log axes",
      stretch: true,
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.74, 460, 620)),
      draw(plot) {
        const left = plot.narrow ? 50 : 70;
        const panel = plot.panel("main", { left, top: 12, width: plot.width - left - 14, height: plot.height - 12 - 52 },
          axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: [100, 1000, 10000], format: (v) => v.toLocaleString("en"), label: "Emission rate [kg/h]" }),
          axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", ticks: [1, 0.1, 0.01, 0.001], format: (v) => `${+(100 * v).toPrecision(1)} %`, label: "Share of sources at least this large" }));
        panel.grid();
        panel.line(data.rate, data.exceed, { colour: plot.colour("ink"), width: 2.6 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const { ctx } = plot;
        const [rate, share, part] = [data.rate[cursor], data.exceed[cursor], data.emitted[cursor]];
        ctx.save();
        ctx.globalAlpha = 0.2;
        ctx.fillStyle = plot.colour("hot");
        ctx.fillRect(main.px(rate), main.top, main.px(data.rate[0]) - main.px(rate), main.height);
        ctx.restore();
        const x = main.px(rate);
        ctx.fillStyle = plot.colour("hot");
        ctx.fillRect(x - 1, main.top, 2, main.height);
        ctx.beginPath();
        ctx.roundRect(x - 5, main.top + main.height / 2 - 14, 10, 28, 5);
        ctx.fill();
        main.points([rate], [share], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5.5, width: 2.2 });
        const words = [`The largest ${percent(share)}`, `emit ${percent(part)}`, "of the total"];
        const wide = 128;
        const inward = x + wide > main.right;
        words.forEach((text, i) => plot.write(text, inward ? x - 12 : x + 12, main.top + 12 + i * 19, { align: inward ? "right" : "left", colour: "ink", weight: 600, halo: inward ? plot.colour("ground") : undefined }));
        set([share, part]);
        show(`${percent(part)} from ${percent(share)}`, `${(cursor + 1).toLocaleString("en")} of ${n.toLocaleString("en")} sources emit ${kg(rate)} or more. Together they emit ${percent(part)} of the total.`);
      },
      point(_, x) {
        // the last source, from the largest down, that is at least this large
        const next = data.rate.findIndex((r) => r < x);
        cursor = clamp((next < 0 ? n : next) - 1, 0, n - 1);
      },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor - dx * 5, 0, n - 1);
      },
    });
  };

  /* ---------- ROC and precision-recall ---------- */

  PLOTS.roc = async (at) => {
    const data = await read("roc");
    const names = Object.keys(data.methods);
    const base = data.happened / data.all;
    let level = 50; // warn when the stated chance is at least this   [%]
    const show = readout(at.read);
    let set;

    const boxes = (width) => {
      const stacked = width < 520;
      const [left, right, gap] = [stacked ? 46 : 58, 14, 84];
      const size = stacked ? width - left - right : Math.min((width - left - right - gap) / 2, clamp(innerHeight * 0.66, 400, 600));
      const step = stacked ? size + 88 : 0;
      return { boxes: [0, 1].map((i) => ({ left: left + (stacked ? 0 : i * (size + gap)), top: 32 + i * step, width: size, height: size })), height: 32 + size + 56 + step };
    };
    const plot = new Plot(at.stage, {
      label: "Hit rate against false alarm rate, and precision against hit rate, for two forecasts of rain",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width).boxes;
        const unit = (label, top = 1) => axis({ from: 0, to: top, ticks: [0, 0.25, 0.5, 0.75, 1], minors: Array.from({ length: 21 }, (_, i) => i / 20), format: (v) => String(v).replace("0.", "."), label });
        const left = plot.panel("roc", size[0], unit("False alarm rate"), unit("Hit rate", 1.01));
        const right = plot.panel("precision", size[1], unit("Hit rate (recall)"), unit("Precision", 1.01), { labelAt: size[1].left - size[0].left });
        left.grid();
        right.grid();
        // the dashed lines are guessing
        left.line([0, 1], [0, 1], { colour: plot.colour("ink"), width: 1.4, dash: [6, 5] });
        right.line([0, 1], [base, base], { colour: plot.colour("ink"), width: 1.4, dash: [6, 5] });
        for (const name of names) {
          const { curve, colour } = data.methods[name];
          const style = { colour: onGround(colour, at.stage), width: 2.4 };
          left.line([0, ...curve.false], [0, ...curve.hits], style);
          right.line(curve.hits, curve.precision, style);
        }
        left.frame();
        right.frame();
        plot.write("ROC", left.left, left.top - 24, { colour: "ink", weight: 650 });
        plot.write("Precision and recall", right.left, right.top - 24, { colour: "ink", weight: 650 });
        plot.write("guessing", left.px(0.62), left.py(0.55), { halo: plot.colour("ground") });
        plot.write("guessing", right.px(0.06), right.py(base) + 6, { halo: plot.colour("ground") });
      },
      over(plot) {
        const { roc: left, precision: right } = plot.panels;
        for (const name of [...names].reverse()) {
          const { warned, colour, area } = data.methods[name];
          const [hits, false_, precision] = [warned.hits[level], warned.false[level], warned.precision[level]];
          const dot = { fill: onGround(colour, at.stage), edge: plot.colour("ground"), size: 7, width: 2.4 };
          left.points([false_], [hits], dot);
          if (precision !== null) right.points([hits], [precision], dot);
          fill(name, [percent(hits), percent(false_), precision === null ? "no warnings" : percent(precision), area.toFixed(3)]);
        }
        const { hits, precision } = data.methods[names[0]].warned;
        show(`${percent(hits[level])} caught`, `by the ${names[0]}, if it warns whenever the chance of rain is ${level} % or more. ${precision[level] === null ? "It never warns at this level." : `Of its warnings, ${percent(1 - precision[level])} are false.`}`);
      },
      point(panel, x, y) {
        // the warning level whose dot, on either line, is nearest to the pointer
        const [px, py] = [panel.px(x), panel.py(y)];
        let least = Infinity;
        for (const name of names) {
          const { warned } = data.methods[name];
          for (let k = 0; k <= 100; k++) {
            const [a, b] = panel.name === "roc" ? [warned.false[k], warned.hits[k]] : [warned.hits[k], warned.precision[k]];
            const away = b === null ? Infinity : Math.hypot(panel.px(a) - px, panel.py(b) - py);
            if (away < least) [least, level] = [away, k];
          }
        }
        set(level);
      },
      step(dx, dy) {
        level = clamp(level + dx + dy, 0, 100);
        set(level);
      },
    });
    set = dial(at.controls, {
      name: "Warn when the chance of rain is at least", low: 0, high: 100, step: 1, value: level, print: (v) => `${v} %`,
      change(v) {
        level = v;
        plot.redrawOver();
      },
    });
    const fill = seriesTable(at.table, {
      caption: `At this warning level, for ${data.all.toLocaleString("en")} stations and days, of which ${percent(base)} had rain. The area under the ROC curve does not depend on the level.`,
      columns: ["Caught", "False alarms", "Right warnings", "Area"],
      rows: Object.assign(names.map((name) => ({ name, colour: data.methods[name].colour })), { heading: "Method" }),
    });
  };
}
