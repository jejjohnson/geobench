/* Profiles: one Argo float, and points against points. */
"use strict";

{
  const {
    clamp, axis, date, minus, field, paint, contours, drawContours, labelContour, colourScale, colourBar,
    markBar, Plot, element, dial, choice, seriesTable, readout, onGround, shared, read, COLOURS,
  } = { ...Geo, ...Common };


  /* The three plots of the float share one depth, and two of them one profile. */
  const float = shared("float", { depth: 405, profile: 40 });

  /* ---------- depth section ---------- */

  PLOTS["depth-section"] = async (at) => {
    const data = await read("argo");
    const [profiles, all] = data.temperature.shape;
    const depths = Array.from({ length: all }, (_, i) => data.depth[0] + (i * (data.depth[1] - data.depth[0])) / (all - 1));
    const rows = depths.findIndex((d) => d >= data.shown) + 1;
    // time runs across, so turn the profiles on their side
    const turned = new Float32Array(rows * profiles);
    for (let p = 0; p < profiles; p++) for (let k = 0; k < rows; k++) turned[k * profiles + p] = data.temperature[p * all + k];
    turned.shape = [rows, profiles];
    const section = field(turned, data.days, [depths[0], depths[rows - 1]], { kernel: "nearest" });
    const lines = contours(section, data.contours, 1);
    const scale = colourScale(data.scale);
    const show = readout(at.read);
    const profileOf = (day) => data.days.reduce((best, d, i) => (Math.abs(d - day) < Math.abs(data.days[best] - day) ? i : best), 0);

    const boxes = (width) => {
      const narrow = width < 520;
      const [left, side, gap] = narrow ? [42, 66, 10] : [60, 190, 22];
      const height = narrow ? 300 : clamp(innerHeight * 0.56, 360, 500);
      const main = { left, top: 20, width: width - left - side - gap - 8, height };
      return { main, side: { left: left + main.width + gap, top: 20, width: side, height }, height: 20 + height + 88 };
    };
    const plot = new Plot(at.stage, {
      label: "Temperature under an Argo float over two years, by depth, and one profile beside it",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        const y = axis({ from: depths[rows - 1], to: 0, ticks: [0, 200, 400, 600, 800], minors: Array.from({ length: 20 }, (_, i) => 50 * i), label: "Depth [m]" });
        const main = plot.panel("main", size.main, axis({ from: data.days[0], to: data.days.at(-1), kind: "time" }), y);
        main.fill("#e9e9e9");
        paint(main, section, scale);
        main.grid({ over: true });
        main.clip(() => lines.forEach((pieces, i) => {
          drawContours(main, section, pieces, { width: 1.2 });
          for (const share of [0.18, 0.72]) labelContour(main, section, pieces, `${data.contours[i]}°`, main.left + share * main.width, main.top + main.height * (i ? 0.45 : 0.85));
        }));
        main.frame();
        const { ctx } = plot;
        ctx.fillStyle = plot.colour("ink");
        for (const day of data.days) ctx.fillRect(main.px(day) - 0.5, main.top - 8, 1, 7); // a tick for each real profile
        const side = plot.panel("side", size.side, axis({ from: 0, to: 30, ticks: plot.narrow ? [10, 20] : [0, 10, 20, 30], minors: [5, 15, 25], format: (v) => `${v}°`, label: plot.narrow ? "" : "Temperature [°C]" }), y);
        side.grid();
        side.frame({ y: false });
        this.bar = colourBar(plot, scale, { left: main.left, top: main.bottom + 38, width: main.width, height: 11 });
      },
      over(plot) {
        const { main, side } = plot.panels;
        const { depth, profile } = float.value;
        const k = clamp(Math.round((Math.min(depth, data.shown) - depths[0]) / (depths[1] - depths[0])), 0, rows - 1);
        const temperature = depths.slice(0, rows).map((_, i) => turned[i * profiles + profile]);
        main.cross(data.days[profile], depths[k], { over: true });
        main.ring(data.days[profile], depths[k]);
        side.clip(() => temperature.forEach((t, i) => {
          if (t !== t) return;
          plot.ctx.fillStyle = scale.colour(temperature[i]);
          plot.ctx.fillRect(side.left + 1, side.py(depths[i] + 5), side.px(temperature[i]) - side.left - 1, side.height / rows + 0.8);
        }));
        side.line(temperature, depths.slice(0, rows).map((d, i) => (temperature[i] === temperature[i] ? d : NaN)), { colour: plot.colour("ink"), width: 1.8 });
        side.cross(null, depths[k]);
        const value = temperature[k];
        if (value === value) side.points([value], [depths[k]], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 4.5, width: 2 });
        markBar(plot, this.bar, value);
        show(value === value ? `${value.toFixed(1)} °C` : "No reading", `at ${depths[k]} m under the float, ${date(data.days[profile])}`);
      },
      point(panel, x, y) {
        if (panel.name === "main") float.set({ depth: y, profile: profileOf(x) });
        else float.set({ depth: y });
      },
      step: (dx, dy) => float.set({ depth: clamp(float.value.depth - 10 * dy, depths[0], depths[rows - 1]), profile: clamp(float.value.profile + dx, 0, profiles - 1) }),
    });
    float.listen(() => plot.redrawOver());
  };

  /* ---------- temperature-salinity diagram ---------- */

  PLOTS["ts-diagram"] = async (at) => {
    const data = await read("argo");
    const [profiles, all] = data.temperature.shape;
    const step = (data.depth[1] - data.depth[0]) / (all - 1);
    const depthOf = (i) => data.depth[0] + (i % all) * step;
    const scale = colourScale(data.depth_scale);
    const density = field(data.density, data.xlim, data.ylim);
    const levels = Array.from({ length: 21 }, (_, i) => 20 + i * data.density_step);
    const lines = contours(density, levels, 2);
    // the deepest first, so that the few warm readings near the surface lie on top
    const known = Array.from({ length: data.salinity.length }, (_, i) => i).filter((i) => data.salinity[i] === data.salinity[i] && data.temperature[i] === data.temperature[i]);
    known.sort((a, b) => (b % all) - (a % all));
    const tones = Array.from({ length: all }, (_, k) => scale.colour(data.depth[0] + k * step));
    const dots = { count: known.length, x: (n) => data.salinity[known[n]], y: (n) => data.temperature[known[n]] };
    const near = 25; // metres on each side of the cursor's depth
    let layer = false;
    const show = readout(at.read);

    const plot = new Plot(at.stage, {
      label: "Temperature against salinity for every reading of the float, coloured by depth, over lines of equal density",
      stretch: true,
      height: (width) => (width < 520 ? 440 : clamp(innerHeight * 0.8, 500, 700)),
      draw(plot) {
        const left = plot.narrow ? 40 : 60;
        const right = plot.narrow ? 12 : 90;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - right, height: plot.height - 10 - (plot.narrow ? 104 : 52) },
          axis({ from: data.xlim[0], to: data.xlim[1], label: "Absolute salinity [g/kg]" }), axis({ from: data.ylim[0], to: data.ylim[1], label: "Conservative temperature [°C]" }));
        panel.grid();
        panel.clip(() => {
          for (const pieces of lines) drawContours(panel, density, pieces, { colour: "#8fa3b8", width: 1.1 });
          const size = plot.narrow ? 1 : 1.3;
          const within = (n) => Math.abs(depthOf(known[n]) - float.value.depth) <= near;
          panel.dots({ ...dots, colour: (n) => tones[known[n] % all], size, alpha: layer ? 0.13 : 1 });
          if (layer) panel.dots({ ...dots, colour: (n) => tones[known[n] % all], size: 3.4, edge: plot.colour("ground"), keep: within });
          lines.forEach((pieces, i) => labelContour(panel, density, pieces, levels[i].toFixed(1), panel.right - 26, null, { colour: "soft", halo: plot.colour("ground") }));
        });
        panel.frame({ box: false });
        // depth runs downwards on the bar too
        const upright = !plot.narrow;
        this.bar = colourBar(plot, scale, upright
          ? { left: panel.right + 18, top: panel.top + 20, width: 13, height: panel.height - 40, down: true }
          : { left, top: panel.bottom + 54, width: panel.width, height: 11 });
      },
      over(plot) {
        const { main } = plot.panels;
        const { depth, profile } = float.value;
        const k = clamp(Math.round((depth - data.depth[0]) / step), 0, all - 1);
        const cut = (v) => v.subarray(profile * all, (profile + 1) * all);
        const [salinity, temperature] = [cut(data.salinity), cut(data.temperature)];
        const measured = salinity.some((v) => v === v);
        main.clip(() => {
          main.line(salinity, temperature.map((t, i) => (salinity[i] === salinity[i] ? t : NaN)), { colour: plot.colour("ground"), width: 6 });
          main.line(salinity, temperature.map((t, i) => (salinity[i] === salinity[i] ? t : NaN)), { colour: plot.colour("hot"), width: 2.4 });
        });
        markBar(plot, this.bar, data.depth[0] + k * step);
        const [s, t] = [salinity[k], temperature[k]];
        const when = `${data.depth[0] + k * step} m deep on ${date(data.days[profile])}`;
        if (s === s && t === t) {
          main.ring(s, t, { size: 6 });
          show(`σ₀ ${density.at(s, t).toFixed(2)}`, `kg/m³, the density above 1000, for ${s.toFixed(2)} g/kg and ${t.toFixed(1)} °C, ${when}`);
        } else show("No salinity", `${when}${measured ? "" : ". This profile has no good salinity at all"}`);
      },
      point(panel, x, y) {
        const n = panel.nearest(dots, panel.px(x), panel.py(y), 40);
        if (n >= 0) float.set({ depth: depthOf(known[n]), profile: Math.floor(known[n] / all) });
      },
      step: (dx, dy) => float.set({ depth: clamp(float.value.depth - 10 * dy, ...data.depth), profile: clamp(float.value.profile + dx, 0, profiles - 1) }),
    });
    const set = dial(at.controls, {
      name: "Depth", low: data.depth[0], high: data.depth[1], step, value: Math.round((float.value.depth - 5) / 10) * 10 + 5, print: (v) => `${Math.round(v)} m`,
      change: (v) => float.set({ depth: v }),
    });
    const home = element("div");
    choice(home, "Which readings to show", [["all", "All depths"], ["layer", "Only near this depth"]], "all", (chosen) => {
      layer = chosen === "layer";
      plot.redraw();
    });
    at.controls.append(home);
    float.listen(({ depth }) => {
      set(clamp(depth, ...data.depth));
      layer ? plot.redraw() : plot.redrawOver();
    });
  };

  /* ---------- density scatter ---------- */

  PLOTS["density-scatter"] = async (at) => {
    const { maps } = await read("density-scatter");
    const names = Object.keys(maps);
    const scales = Object.fromEntries(names.map((name) => [name, colourScale(maps[name].scale)]));
    let name = "NeurOST";
    let near = 10;
    const show = readout(at.read);
    const cursor = { x: 0.62, y: 0.6 };
    const readings = maps[name].scores.find(([word]) => word === "n")[1];
    let fill;

    const cell = () => {
      const { limits: [low, high], counts } = maps[name];
      const n = counts.shape[0];
      const at = (v) => clamp(Math.floor(((v - low) / (high - low)) * n), 0, n - 1);
      return { count: counts[at(cursor.y) * n + at(cursor.x)], middle: (v) => low + ((at(v) + 0.5) / n) * (high - low), size: (high - low) / n };
    };
    const plot = new Plot(at.stage, {
      label: "Predicted against observed sea surface height, as counts per cell, with the line of perfect agreement",
      height: (width) => Math.min(width - (width < 520 ? 0 : 40), clamp(innerHeight * 0.86, 520, 760)) + (width < 520 ? 60 : 0),
      draw(plot) {
        const { limits, counts } = maps[name];
        const left = plot.narrow ? 48 : 66;
        const below = plot.narrow ? 104 : 52;
        const size = Math.min(plot.width - left - (plot.narrow ? 12 : 92), plot.height - 10 - below);
        const every = plot.narrow ? 0.5 : 0.25;
        const from = Math.ceil(limits[0] / 0.05);
        const minors = Array.from({ length: Math.floor(limits[1] / 0.05) - from + 1 }, (_, i) => (from + i) * 0.05);
        const ticks = minors.filter((v) => Math.abs(v / every - Math.round(v / every)) < 1e-6);
        const line = (label) => axis({ from: limits[0], to: limits[1], ticks, minors, format: (v) => minus(v.toFixed(plot.narrow ? 1 : 2)), label }); // the same steps on both
        const panel = plot.panel("main", { left, top: 10, width: size, height: size }, line("Observed height [m]"), line("Predicted height [m]"));
        panel.grid();
        const half = (limits[1] - limits[0]) / counts.shape[0] / 2;
        const range = [limits[0] + half, limits[1] - half];
        paint(panel, field(counts, range, range, { kernel: "nearest" }), scales[name]);
        panel.line(limits, limits, { colour: plot.colour("ink"), width: 1.6 });
        // the readings between these two lines are off by less than the reader allows
        panel.clip(() => [-1, 1].forEach((sign) => panel.line(limits, limits.map((v) => v + (sign * near) / 100), { colour: plot.colour("hot"), width: 1.6 })));
        panel.frame();
        this.bar = colourBar(plot, { ...scales[name], name: "Readings per cell" }, plot.narrow
          ? { left, top: panel.bottom + 54, width: size, height: 11 }
          : { left: panel.right + 18, top: panel.top + size * 0.08, width: 13, height: size * 0.84 });
      },
      over(plot) {
        const { main } = plot.panels;
        const { count, middle, size } = cell();
        const [x, y] = [middle(cursor.x), middle(cursor.y)];
        main.cross(x, y);
        const { ctx } = plot;
        ctx.strokeStyle = plot.colour("ink");
        ctx.lineWidth = 2;
        const side = main.px(size) - main.px(0);
        ctx.strokeRect(main.px(x) - side / 2 - 2, main.py(y) - side / 2 - 2, side + 4, side + 4);
        markBar(plot, this.bar, count);
        for (const one of names) {
          const { scores, within } = maps[one];
          const read = (word) => minus(scores.find(([w]) => w === word)[1]);
          fill(one, [read("RMSE"), read("bias"), read("r"), `${(100 * within[near - 1]).toFixed(0)} %`]);
        }
        const off = Math.round(100 * (y - x));
        show(`${count === count ? count.toLocaleString("en") : "No"} reading${count === 1 ? "" : "s"}`,
          `where CryoSat-2 saw ${minus(x.toFixed(2))} m and ${name} said ${minus(y.toFixed(2))} m, ${off ? `${Math.abs(off)} cm too ${off > 0 ? "high" : "low"}` : "which agree"}`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step(dx, dy) {
        const { limits } = maps[name];
        const { size } = cell();
        cursor.x = clamp(cursor.x + dx * size, ...limits);
        cursor.y = clamp(cursor.y + dy * size, ...limits);
      },
    });
    choice(at.controls, "Which map", names.map((one) => [one, one]), name, (chosen) => {
      name = chosen;
      plot.redraw();
    });
    dial(at.controls, {
      name: "Accept an error of up to", low: 1, high: 30, step: 1, value: near, print: (v) => `${v} cm`,
      change(v) {
        near = v;
        plot.redraw();
      },
    });
    fill = seriesTable(at.controls, {
      caption: `All ${readings} readings. RMSE and bias in metres. “Near” is the share between the two orange lines.`,
      columns: ["RMSE", "Bias", "r", "Near"],
      rows: names.map((one) => ({ name: one, colour: COLOURS[one] })),
    });
  };

  /* ---------- error by depth ---------- */

  PLOTS["error-by-depth"] = async (at) => {
    const data = await read("error-by-depth");
    const names = Object.keys(data.methods);
    const { edges, depth: middles, ticks } = data;
    const layerAt = (depth) => clamp(edges.findLastIndex((e) => depth >= e), 0, middles.length - 1);
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "In the layer at the cursor: the true error, the error that the method states, and the share of the truth in its 90 % interval",
      columns: ["True", "Stated", "Inside"],
      rows: Object.assign(names.map((name) => ({ name, colour: data.methods[name].colour })), { heading: "Method" }),
    });

    const plot = new Plot(at.stage, {
      label: "Error in salinity by depth for two methods, true and stated, and the share of truth inside their intervals",
      stretch: true,
      height: (width) => (width < 520 ? 470 : clamp(innerHeight * 0.8, 520, 680)),
      draw(plot) {
        const [left, gap] = plot.narrow ? [48, 14] : [66, 26];
        const wide = plot.width - left - gap - 16;
        const tall = plot.height - 30 - 52;
        // the depth axis is stretched near the surface, where the error changes most
        const y = axis({ from: ticks.at(-1), to: 0, kind: "sqrt", ticks, minors: ticks.slice(1).flatMap((b, i) => [1, 2, 3].map((k) => ticks[i] + (k * (b - ticks[i])) / 4)), format: String, label: "Depth [m]" });
        const main = plot.panel("main", { left, top: 30, width: wide * 0.6, height: tall }, axis({ from: 0, to: data.xlim[1], label: plot.narrow ? "Salinity error" : data.label }), y);
        const side = plot.panel("side", { left: left + wide * 0.6 + gap, top: 30, width: wide * 0.4, height: tall }, axis({ from: 0, to: 100, label: plot.narrow ? "Inside 90 % [%]" : "Inside the 90 % interval [%]" }), y);
        main.grid();
        side.grid();
        side.line([100 * data.stated, 100 * data.stated], [0, ticks.at(-1)], { colour: plot.colour("ink"), width: 1.2 });
        for (const name of names) {
          const one = data.methods[name];
          const colour = onGround(one.colour, at.stage);
          const { ctx } = plot;
          ctx.save();
          ctx.globalAlpha = 0.24;
          ctx.fillStyle = colour;
          ctx.beginPath();
          middles.forEach((d, i) => ctx[i ? "lineTo" : "moveTo"](main.px(one.range[1][i]), main.py(d)));
          for (let i = middles.length - 1; i >= 0; i--) ctx.lineTo(main.px(one.range[0][i]), main.py(middles[i]));
          ctx.fill();
          ctx.restore();
          main.line(one.true, middles, { colour, width: 2.6 });
          main.line(one.stated, middles, { colour, width: 2, dash: [7, 5] });
          side.line(one.inside, middles, { colour, width: 2 });
          side.points(one.inside, middles, { fill: colour, size: 3.2 });
        }
        main.frame({ box: false });
        side.frame({ box: false, y: false });
        // how solid and dashed read, once for both colours
        const key = (x, text, dash) => {
          plot.ctx.save();
          plot.ctx.setLineDash(dash);
          Object.assign(plot.ctx, { strokeStyle: plot.colour("soft"), lineWidth: 2.2 });
          plot.ctx.beginPath();
          plot.ctx.moveTo(x, 13);
          plot.ctx.lineTo(x + 26, 13);
          plot.ctx.stroke();
          plot.ctx.restore();
          plot.write(text, x + 32, 13, { middle: true, colour: "ink" });
        };
        key(left, "true error", []);
        key(left + (plot.narrow ? 104 : 122), "stated error", [6, 4]);
      },
      over(plot) {
        const { main, side } = plot.panels;
        const i = layerAt(float.value.depth);
        const { ctx } = plot;
        // the whole layer, since the numbers belong to all of it
        ctx.save();
        ctx.fillStyle = plot.colour("hot");
        ctx.globalAlpha = 0.16;
        for (const panel of [main, side]) panel.clip(() => ctx.fillRect(panel.left, panel.py(edges[i]), panel.width, panel.py(edges[i + 1]) - panel.py(edges[i])));
        ctx.restore();
        for (const name of names) {
          const one = data.methods[name];
          const dot = { fill: onGround(one.colour, at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 };
          main.points([one.true[i]], [middles[i]], dot);
          main.points([one.stated[i]], [middles[i]], { ...dot, fill: plot.colour("ground"), edge: dot.fill, size: 4.5 });
          side.points([one.inside[i]], [middles[i]], dot);
          fill(name, [one.true[i].toFixed(3), one.stated[i].toFixed(3), `${one.inside[i].toFixed(0)} %`]);
        }
        const best = names.reduce((a, b) => (data.methods[a].true[i] <= data.methods[b].true[i] ? a : b));
        const { true: error, stated } = data.methods[best];
        const ratio = error[i] / stated[i];
        show(`${edges[i]} to ${edges[i + 1]} m`, `${best} has the smaller error here. ${ratio > 0.9 && ratio < 1.1 ? "The error is as large as the method states." : ratio > 1 ? `It is ${ratio.toFixed(1)} times what the method states, so the method is overconfident.` : `The method states ${(1 / ratio).toFixed(1)} times more, so it is too cautious.`}`);
      },
      point: (_, x, y) => float.set({ depth: y }),
      step(dx, dy) {
        if (!dy) return false;
        float.set({ depth: middles[clamp(layerAt(float.value.depth) - Math.sign(dy), 0, middles.length - 1)] });
      },
    });
    float.listen(() => plot.redrawOver());
  };
}
