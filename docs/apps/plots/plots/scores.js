/* The section Scores. */
"use strict";

{
  const {
    clamp, axis, date, field, land, colourScale, stepScale, colourBar, markBar, Plot, dial, choice,
    seriesTable, readout, onGround, read, place, cellOf, signed, nearestIn, spinning, linePlot, cellDots,
    Globe, EE, turn, BLUE, COLOURS,
  } = { ...Geo, ...Common };

  const methods = (names) => Object.fromEntries(names.map((name) => [name, COLOURS[name]]));

  /* ---------- Taylor diagram ---------- */

  PLOTS["taylor-diagram"] = async (at) => {
    const { top, least, maps, spread } = await read("taylor-diagram");
    const names = Object.keys(maps);
    const widest = Math.acos(least);
    const spots = names.map((name) => [maps[name].ratio * maps[name].r, maps[name].ratio * Math.sqrt(1 - maps[name].r ** 2)]);
    // the words along the arc need more room on a phone
    const views = { whole: [-0.03, at.stage.clientWidth < 520 ? 1.32 : 1.21, -0.13, 0.76], close: [0.84, 1.14, -0.045, 0.335] };
    let view = "whole";
    const cursor = { x: spots[0][0], y: spots[0][1] };
    const show = readout(at.read);
    choice(at.controls, "How much of the diagram to show", [["whole", "Whole diagram"], ["close", "Close up"]], view, (chosen) => {
      view = chosen;
      plot.redraw();
    });
    const fill = seriesTable(at.controls, {
      caption: `Spread and error are shares of the altimeter's own spread, ${spread.toFixed(1)} cm.`, columns: ["Correlation", "Spread", "Error"],
      rows: Object.assign(names.map((name) => ({ name, colour: COLOURS[name] })), { heading: "Map" }),
    });
    names.forEach((name) => fill(name, [maps[name].r.toFixed(3), maps[name].ratio.toFixed(2), maps[name].error.toFixed(2)]));
    const shape = () => (views[view][3] - views[view][2]) / (views[view][1] - views[view][0]);
    const plot = new Plot(at.stage, {
      label: "Taylor diagram of four sea level maps: correlation as an angle, spread as a distance from the corner",
      height: (width) => Math.min(width * 0.86, clamp(innerHeight * 0.8, 480, 680)),
      draw(plot) {
        const [west, east, south, north] = views[view];
        const width = Math.min(plot.width - 4, (plot.height - 4) / shape());
        const panel = plot.panel("main", { left: (plot.width - width) / 2, top: 2, width, height: width * shape() }, axis({ from: west, to: east }), axis({ from: south, to: north }));
        const { ctx } = plot;
        const size = panel.width / (east - west);
        const corner = [panel.px(0), panel.py(0)];
        const stroke = (tone, width, dash = []) => {
          Object.assign(ctx, { strokeStyle: plot.colour(tone), lineWidth: width });
          ctx.setLineDash(dash);
          ctx.stroke();
          ctx.setLineDash([]);
        };
        const spoke = (r, length = top) => [panel.px(length * r), panel.py(length * Math.sqrt(1 - r * r))];
        const wedge = () => {
          ctx.beginPath();
          ctx.moveTo(...corner);
          ctx.arc(...corner, top * size, 0, -widest, true);
          ctx.closePath();
        };
        panel.clip(() => {
          ctx.save();
          wedge();
          ctx.clip();
          for (const [tone, rings, angles] of [["faint", [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.05], [0.98, 0.97, 0.96, 0.94, 0.92, 0.85]], ["grid", [0.2, 0.4, 0.6, 0.8, 1], [0.99, 0.95, 0.9]]]) {
            ctx.beginPath();
            for (const r of rings) ctx.moveTo(corner[0] + r * size, corner[1]), ctx.arc(...corner, r * size, 0, -widest, true);
            for (const r of angles) ctx.moveTo(...corner), ctx.lineTo(...spoke(r));
            stroke(tone, 1);
          }
          // rings of equal error around the altimeter
          ctx.beginPath();
          for (const e of [0.1, 0.2, 0.3, 0.4, 0.5]) ctx.moveTo(panel.px(1 + e), corner[1]), ctx.arc(panel.px(1), corner[1], e * size, 0, -Math.PI, true);
          stroke("soft", 1.2, [5, 4]);
          ctx.restore();
          wedge();
          stroke("soft", 1.3);
        });
        const inside = (x, y, text, look) => panel.holds(x, y, 4) && plot.write(text, x, y, look);
        for (const e of [0.1, 0.2, 0.3, 0.4, 0.5]) {
          const angle = (150 * Math.PI) / 180;
          inside(panel.px(1 + e * Math.cos(angle)), panel.py(e * Math.sin(angle)), e.toFixed(1), { align: "center", middle: true, halo: plot.colour("ground") });
        }
        for (const r of view === "whole" ? [0, 0.2, 0.4, 0.6, 0.8, 1] : [0.9, 0.95, 1, 1.05]) inside(panel.px(r), corner[1] + 8, String(r), { align: "center" });
        plot.write("Spread / observed spread", panel.px(view === "whole" ? 0.55 : 1), corner[1] + 27, { align: "center", colour: "ink" });
        for (const r of [1, 0.99, 0.95, 0.9, 0.8]) {
          const [x, y] = spoke(r, top + 16 / size);
          inside(x, y, String(r), { align: r > 0.97 ? "left" : "center", middle: true });
        }
        if (view === "whole") {
          ctx.save();
          ctx.translate(...spoke(0.945, top + (plot.narrow ? 40 : 52) / size));
          ctx.rotate(1.22);
          plot.write("Correlation", 0, 0, { align: "center", middle: true, colour: "ink" });
          ctx.restore();
        }
      },
      over(plot) {
        const { main } = plot.panels;
        main.line([1, cursor.x], [0, cursor.y], { colour: plot.colour("hot"), width: 2.4 });
        main.points([1], [0], { fill: plot.colour("ink"), size: 8 });
        if (view === "close") plot.write("altimeter", main.px(1) + 13, main.py(0) - 20, { colour: "ink", weight: 650, halo: plot.colour("ground") });
        names.forEach((name, i) => main.points([spots[i][0]], [spots[i][1]], { fill: onGround(COLOURS[name], at.stage), edge: plot.colour("ground"), size: view === "close" ? 9 : 7, width: 1.6 }));
        const near = spots.findIndex(([x, y]) => Math.hypot(x - cursor.x, y - cursor.y) < 1e-9);
        if (near < 0) main.ring(cursor.x, cursor.y);
        const length = Math.hypot(cursor.x, cursor.y);
        const error = Math.hypot(1 - cursor.x, cursor.y);
        const who = near < 0 ? "A map at the cursor" : names[near];
        show(`Error ${error.toFixed(2)}`, `is the length of the orange line. ${who} has a correlation of ${(cursor.x / length).toFixed(3)} with the altimeter and ${length.toFixed(2)} of its spread.`);
      },
      point(panel, x, y) {
        const away = spots.map((spot) => Math.hypot(panel.px(spot[0]) - panel.px(x), panel.py(spot[1]) - panel.py(y)));
        const i = away.indexOf(Math.min(...away));
        if (away[i] < 14) return void Object.assign(cursor, { x: spots[i][0], y: spots[i][1] });
        // stay inside the wedge
        const [r, angle] = [clamp(Math.hypot(x, y), 0.02, top), clamp(Math.atan2(y, x), 0, widest)];
        Object.assign(cursor, { x: r * Math.cos(angle), y: r * Math.sin(angle) });
      },
      step(dx, dy) {
        const i = spots.findIndex(([x, y]) => Math.hypot(x - cursor.x, y - cursor.y) < 1e-9);
        const [x, y] = spots[(i + Math.sign(dx + dy) + names.length) % names.length];
        Object.assign(cursor, { x, y });
      },
    });
  };

  /* ---------- score through time ---------- */

  PLOTS["score-through-time"] = async (at) => {
    const data = await read("score-through-time");
    const { days, maps } = data;
    const names = Object.keys(maps);
    const worst = days.map((_, i) => Math.max(...names.map((name) => maps[name][i])));
    const place = (name) => 1 + maps[name].findIndex((v) => v === Math.max(...maps[name]));
    linePlot(at, {
      label: "Error of four sea level maps in each two weeks of 2017",
      xs: days, first: worst.indexOf(Math.max(...worst)), colours: methods(names),
      x: () => axis({ from: days[0], to: days.at(-1), kind: "time" }),
      panels: [{ y: () => axis({ from: 0, to: data.ylim[1], label: data.label }), lines: maps }],
      caption: "Error (RMSE) in the two weeks at the cursor, and the worst two weeks of each map", columns: ["Error", "Worst from"], heading: "Map",
      cells: (name, i) => [`${maps[name][i].toFixed(1)} cm`, date(days[place(name) - 1], "short").replace(/ \d{4}$/, "")],
      read(i) {
        const order = [...names].sort((a, b) => maps[a][i] - maps[b][i]);
        return [`${maps[order[0]][i].toFixed(1)} to ${maps[order.at(-1)][i].toFixed(1)} cm`, `from the best map, ${order[0]}, to the worst, ${order.at(-1)}, in the two weeks from ${date(days[i])}`];
      },
    });
  };

  /* ---------- world maps of scores ---------- */

  /** What the world maps of scores share: a globe that turns, a colour bar, and one cursor. */
  function scoreGlobe(at, { label, one, scale, cursor, over, words }) {
    const { boxes, turning } = spinning(at, { centre: 200, coarse: 0.6 });
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label,
      height: (width) => boxes(width).height,
      draw(plot) {
        const { globe: box, bar } = boxes(plot.width);
        const globe = (plot.panels.globe = new Globe(plot, "globe", box, EE, turning.centre));
        globe.fill("#e9e9e9");
        globe.clip(() => {
          globe.cells(one, scale, turning.detail);
          over(globe, turning.detail);
        });
        globe.coast(world.rings);
        globe.grid();
        globe.frame();
        this.bar = colourBar(plot, scale, bar);
      },
      over(plot) {
        plot.panels.globe.ring(cursor.x, cursor.y);
        const lon = (cursor.x + 360) % 360;
        const v = one.at(lon, cursor.y);
        markBar(plot, this.bar, v);
        show(...words(v, cellOf(one, lon, cursor.y), place(cursor.x, cursor.y)));
      },
      point: (_, x, y) => x === x && !turning.moving && Object.assign(cursor, { x, y }),
      drag: (_, moved) => turning.drag(moved),
      release: () => turning.release(),
      step(dx, dy) {
        cursor.x = turn(cursor.x + dx);
        cursor.y = clamp(cursor.y + dy, -88, 88);
      },
    });
    turning.start(plot);
    return plot;
  }
  let world; // the coasts, read once

  PLOTS["resolution-map"] = async (at) => {
    let data;
    [data, world] = await Promise.all([read("resolution-map"), read("land")]);
    const one = field(data.field, data.lon, data.lat, { kernel: "nearest" });
    const { sizes, share } = data;
    let asked = sizes.length - 1;
    // white over the cells that do not resolve the size asked for
    const veil = { table: Uint32Array.of(0, 0xd8ffffff), low: 0, high: 1 };
    let missed = null;
    const plot = scoreGlobe(at, {
      label: "The smallest size that the DUACS map resolves, for each cell of 5 degrees", one, scale: colourScale(data.scale), cursor: { x: -150, y: 0 },
      over: (globe, detail) => missed && globe.cells(missed, veil, detail),
      words: (v, _, where) => (v === v ? [`${v.toFixed(0)} km`, `is the smallest size that is right at ${where}. ${sizes[asked]} km or finer is reached in ${share[asked].toFixed(0)} % of the scored ocean.`] : ["No value", `at ${where}: land, or too few pieces of track`]),
    });
    dial(at.controls, {
      name: "Show where this size is right", low: 0, high: sizes.length - 1, step: 1, value: asked, print: (i) => `${sizes[i]} km`,
      change(i) {
        asked = i;
        missed = { ...one, values: one.values.map((v) => (v === v ? +(v > sizes[i]) : NaN)) };
        plot.redraw();
      },
    });
  };

  PLOTS["gain-map"] = async (at) => {
    let data;
    [data, world] = await Promise.all([read("gain-map"), read("land")]);
    const one = field(data.field, data.lon, data.lat, { kernel: "nearest" });
    const { levels, doubts, better, worse, known } = data;
    let level = 2; // 5 %, as in the standard
    // a cell with n doubts could be chance at the n strictest levels
    const unsure = (k) => doubts[k] > level;
    const plot = scoreGlobe(at, {
      label: "Change of the error from DUACS to MIOST in each cell, with dots where it could be chance", one, scale: colourScale(data.scale), cursor: { x: 150, y: 36 },
      over: (globe) => cellDots(globe, one, globe.plot.narrow ? 0.35 : 0.8, unsure),
      words: (v, k, where) => (v === v ? [`${signed(v, 0)} %`, `is the change of the error from DUACS to MIOST at ${where}${unsure(k) ? ", but this could be chance" : ""}. Beyond chance, MIOST is better in ${better[level].toLocaleString("en")} of ${known.toLocaleString("en")} cells and worse in ${worse[level].toLocaleString("en")}.`] : ["No value", `at ${where}: land, or too few readings`]),
    });
    dial(at.controls, { name: "Risk of a false alarm", low: 0, high: levels.length - 1, step: 1, value: level, print: (i) => `${+(100 * levels[i]).toFixed(1)} % a cell`, change(i) { level = i; plot.redraw(); } });
  };

  /* ---------- scores by region ---------- */

  PLOTS["scores-by-region"] = async (at) => {
    let data;
    [data, world] = await Promise.all([read("scores-by-region"), read("land")]);
    const { regions, colours, maps, area } = data;
    const names = Object.keys(maps);
    const one = field(data.field, data.lon, data.lat, { kernel: "nearest" });
    const scale = stepScale({ levels: Array.from({ length: regions.length + 1 }, (_, i) => i - 0.5), colours: colours.map((c) => c.slice(1)), extend: "neither" });
    const veil = { table: Uint32Array.of(0, 0xc8ffffff), low: 0, high: 1 };
    let region = 1;
    let others = null; // after the first touch, the other regions fade
    const { turning } = spinning(at, { centre: 200, coarse: 0.6 });
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "Error (RMSE) in the chosen region, in cm", columns: ["Error", "95 % interval"],
      rows: Object.assign(names.map((name) => ({ name, colour: COLOURS[name] })), { heading: "Map" }),
    });
    const boxes = (width) => {
      const globe = { left: 2, top: 4, width: width - 4 };
      const tall = globe.width * 0.4867;
      return { globe, rows: { left: width < 520 ? 14 : 176, top: tall + 30, width: width - (width < 520 ? 24 : 190), height: width < 520 ? 270 : 260 }, height: tall + (width < 520 ? 356 : 346) };
    };
    const pick = (i) => {
      if (i === region && others) return;
      region = i;
      others = { ...one, values: one.values.map((v) => (v === v ? +(v !== i) : NaN)) };
      plot.redraw();
    };
    const plot = new Plot(at.stage, {
      label: "Five kinds of ocean on a world map, and the error of two sea level maps in each of them",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        const globe = (plot.panels.globe = new Globe(plot, "globe", size.globe, EE, turning.centre));
        globe.fill("#e9e9e9");
        globe.clip(() => {
          globe.cells(one, scale, turning.detail);
          if (others) globe.cells(others, veil, turning.detail);
        });
        globe.coast(world.rings);
        globe.grid();
        globe.frame();
        const row = (i) => regions.length - 1 - i;
        const panel = plot.panel("rows", size.rows, axis({ from: data.xlim[0], to: data.xlim[1], label: data.label }), axis({ from: data.ylim[0], to: data.ylim[1], ticks: regions.map((_, i) => row(i)), minors: [], format: () => "" }));
        const { ctx } = plot;
        if (others) (ctx.fillStyle = plot.colour("warm")), ctx.fillRect(panel.left, panel.py(row(region) + 0.5), panel.width, panel.py(0) - panel.py(1));
        panel.grid();
        regions.forEach((name, i) => {
          const y = row(i);
          const [px, py] = plot.narrow ? [panel.left + 4, panel.py(y) - 23] : [panel.left - 26, panel.py(y) - 8];
          ctx.fillStyle = colours[i];
          ctx.fillRect(px, py, 16, 16);
          plot.write(name, plot.narrow ? px + 23 : px - 9, py + 8, { align: plot.narrow ? "left" : "right", middle: true, colour: "ink", weight: i === region && others ? 700 : 450, halo: plot.narrow ? plot.colour("ground") : undefined });
          const values = names.map((name) => maps[name].rmse[i]);
          panel.line(values, [y, y], { colour: plot.colour("soft"), width: 1.8 });
          for (const name of names) {
            const [low, high] = maps[name].interval.map((edge) => edge[i]);
            panel.line([low, high], [y, y], { colour: onGround(COLOURS[name], at.stage), width: 8, alpha: 0.35 });
          }
          for (const name of names) panel.points([maps[name].rmse[i]], [y], { fill: onGround(COLOURS[name], at.stage), edge: plot.colour("ground"), size: 6.5, width: 1.6 });
        });
        panel.frame({ box: false, y: false });
      },
      over() {
        const [a, b] = names.map((name) => maps[name].rmse[region]);
        const change = 100 * (b / a - 1);
        names.forEach((name) => fill(name, [maps[name].rmse[region].toFixed(2), maps[name].interval.map((edge) => edge[region].toFixed(2)).join(" to ")]));
        show(`${signed(change, 1)} %`, `is the change of the error from ${names[0]} to ${names[1]} in the region “${regions[region]}”, which covers ${area[region].toFixed(0)} % of the ocean`);
      },
      point(panel, x, y) {
        if (panel.name === "rows") return pick(clamp(regions.length - 1 - Math.round(y), 0, regions.length - 1));
        if (x !== x || turning.moving) return;
        const v = one.at((x + 360) % 360, y);
        if (v === v) pick(v);
      },
      drag: (panel, moved) => panel.name === "globe" && turning.drag(moved),
      release: () => turning.release(),
      step: (dx, dy) => pick((region + Math.sign(dx - dy) + regions.length) % regions.length),
    });
    turning.start(plot);
  };

  /* ---------- drift forecasts ---------- */

  PLOTS["drift-error"] = async (at) => {
    const data = await read("drift-error");
    const { lead, stay, maps } = data;
    const names = Object.keys(maps);
    const all = { "No current": stay, ...maps };
    let part = false; // as a share of the error of staying put
    const shown = (name) => all[name].map((v, i) => (!part ? v : i ? (100 * v) / stay[i] : null));
    const panel = {
      y: () => (part ? axis({ from: 0, to: 105, label: "Share of the error of staying put [%]" }) : axis({ from: 0, to: data.ylim[1], label: data.label })),
      get lines() { return Object.fromEntries(Object.keys(all).map((name) => [name, shown(name)])); },
    };
    choice(at.controls, "How to show the error", [[false, "Distance"], [true, "Against staying put"]], false, (chosen) => {
      part = chosen;
      now.plot.redraw();
    });
    const now = linePlot(at, {
      label: "Mean distance between forecast and real buoys after up to five days, for four maps and for no current",
      xs: lead, first: lead.length - 1, colours: { "No current": "#191919", ...methods(names) }, dashed: ["No current"], dots: true,
      x: () => axis({ from: 0, to: lead.at(-1), ticks: [0, 1, 2, 3, 4, 5], minors: Array.from({ length: 21 }, (_, i) => i / 4), label: "Days ahead" }),
      panels: [panel],
      caption: "Mean distance to the buoy at the cursor, and its share of the error of staying put", columns: ["Distance", "Share"], heading: "Forecast",
      cells: (name, i) => [`${all[name][i].toFixed(0)} km`, i ? `${((100 * all[name][i]) / stay[i]).toFixed(0)} %` : ""],
      read(i) {
        const best = names.reduce((a, b) => (maps[b][i] < maps[a][i] ? b : a));
        return [`${maps[best][i].toFixed(0)} km`, `from the real buoy after ${lead[i]} ${lead[i] === 1 ? "day" : "days"}, with ${best}, the best map. Staying put is off by ${stay[i].toFixed(0)} km.`];
      },
    });
  };

  /* ---------- error across the swath ---------- */

  PLOTS["across-swath"] = async (at) => {
    const data = await read("across-swath");
    const { distance, panels, colours } = data;
    const names = Object.keys(colours);
    const ticks = [0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30];
    linePlot(at, {
      label: "Error of height and of vorticity by distance from the middle of the swath, before and after filtering",
      xs: distance, first: nearestIn(distance, 50), colours, small: 540, tall: 0.86,
      x: () => axis({ from: distance[0], to: distance.at(-1), label: "Distance from the middle of the swath [km]" }),
      panels: panels.map((one) => ({
        y: () => axis({ from: one.ylim[0], to: one.ylim[1], kind: "log", ticks, minors: [0.4, 0.6, 0.7, 0.8, 0.9, 4, 6, 7, 8, 9], format: String, label: one.label }),
        lines: one.errors,
        under: (panel) => panel.spans([[-10, 10]], panel.plot.colour("missing")),
        above: ({ plot, px, left, width, top, height }) => plot.write("no data", left + width / 2, top + height / 2, { align: "center", turn: true }),
      })),
      caption: "Error (RMSE) at the cursor", columns: ["Height", "Vorticity / f"], heading: "Filter",
      cells: (name, i) => panels.map(({ errors }, k) => (errors[name][i] ? `${errors[name][i].toFixed(2)}${k ? "" : " cm"}` : "none")),
      read(i) {
        const [raw, best] = [panels[0].errors[names[0]][i], names.at(-1)];
        const side = `${Math.abs(distance[i]).toFixed(0)} km from the middle`;
        if (!raw) return ["No data", `${side}: the instrument sees nothing right below the satellite, nor past its outer edges`];
        return [`${(raw / panels[0].errors[best][i]).toFixed(1)} times`, `smaller is the height error with the ${best.toLowerCase()} than without a filter, ${side}`];
      },
    });
  };

  /* ---------- distribution of values ---------- */

  PLOTS["value-distribution"] = async (at) => {
    const { panels } = await read("value-distribution");
    const looks = { Raw: "#191919", "Noise filtered": BLUE, "Normal law": "#666666" };
    const names = Object.keys(looks);
    const mark = panels.map(({ marks }) => Math.round(marks.length * 0.42));
    let on = 1;
    const show = readout(at.read);
    const share = (v) => (v >= 10 ? `${v.toFixed(0)} %` : v >= 0.01 ? `${+v.toPrecision(2)} %` : v > 0 ? "under 0.01 %" : "none");
    const fill = seriesTable(at.controls, {
      caption: "Share of all values that lie beyond the two orange lines", columns: ["Height", "Vorticity"],
      rows: Object.assign(names.map((name) => ({ name, colour: looks[name], mark: name === "Normal law" ? "dash" : "" })), { heading: "Values" }),
    });
    const plot = new Plot(at.stage, {
      label: "How often each height and each vorticity occurs, raw and filtered, on log axes", stretch: true,
      height: (width) => (width < 520 ? 560 : clamp(innerHeight * 0.88, 600, 780)),
      draw(plot) {
        const left = plot.narrow ? 50 : 68;
        const each = (plot.height - 28 - 54 - 80) / 2;
        panels.forEach((one, k) => {
          const end = one.value.at(-1);
          const panel = plot.panel(`panel${k}`, { left, top: 28 + k * (each + 80), width: plot.width - left - 14, height: each },
            axis({ from: -end, to: end, label: one.label }), axis({ from: one.ylim[0], to: one.ylim[1], kind: "log", label: "Probability density" }), { apartY: 34 });
          const m = one.marks[mark[k]];
          panel.spans([[-end, -m], [m, end]], plot.colour("warm"));
          panel.grid();
          panel.clip(() => {
            for (const name of [...names].reverse()) panel.line(one.value, one.density[name], { colour: onGround(looks[name], at.stage), width: name === "Raw" && !k ? 5 : 2.5, dash: name === "Normal law" ? [7, 5] : [] });
          });
          // the two lines of heights lie on each other: the filtered one is drawn thin on the raw one
          if (!k) panel.clip(() => panel.line(one.value, one.density["Noise filtered"], { colour: onGround(looks["Noise filtered"], at.stage), width: 2.2 }));
          panel.frame({ box: false });
          plot.write(one.title, left, panel.top - 21, { colour: "ink", weight: 650 });
        });
      },
      over(plot) {
        panels.forEach((one, k) => {
          const panel = plot.panels[`panel${k}`];
          const m = one.marks[mark[k]];
          const { ctx } = plot;
          ctx.fillStyle = plot.colour("hot");
          for (const x of [-m, m]) ctx.fillRect(panel.px(x) - 1, panel.top, 2, panel.height);
          ctx.beginPath();
          ctx.roundRect(panel.px(m) - 5, panel.top + 8, 10, 28, 5);
          ctx.fill();
        });
        names.forEach((name) => fill(name, panels.map(({ beyond }, k) => share(beyond[name][mark[k]]))));
        const { marks, beyond } = panels[on];
        const m = marks[mark[on]];
        show(share(beyond["Noise filtered"][mark[on]]), `of the filtered values of ${on ? "vorticity" : "height"} lie beyond ±${m.toFixed(2)}${on ? " f" : " m"}, and ${share(beyond.Raw[mark[on]])} of the raw ones. A normal law would have ${share(beyond["Normal law"][mark[on]])}.`);
      },
      handles: (plot) => panels.map(({ marks }, k) => ({ panel: `panel${k}`, px: plot.panels[`panel${k}`].px(marks[mark[k]]), py: plot.panels[`panel${k}`].top + 22, move: (x) => set(k, x) })),
      point(panel, x) { set(+panel.name.at(-1), x); },
      step(dx, dy) {
        if (dy) on = dy > 0 ? 0 : 1;
        if (dx) (mark[on] = clamp(mark[on] + dx, 0, panels[on].marks.length - 1)), plot.redraw();
      },
    });
    const set = (k, x) => {
      const next = nearestIn(panels[k].marks, Math.abs(x));
      if (on === k && mark[k] === next) return;
      [on, mark[k]] = [k, next];
      plot.redraw();
    };
  };

  /* ---------- rank histogram ---------- */

  PLOTS["rank-histogram"] = async (at) => {
    const data = await read("rank-histogram");
    const { factors, heights, inside, chance, count } = data;
    const n = heights.shape[1];
    let factor = factors.indexOf(100);
    let bin = 8;
    const show = readout(at.read);
    const tall = (i) => heights[factor * n + i];
    const plot = new Plot(at.stage, {
      label: "How often readings fell in each twentieth of their forecast, against what an honest forecast gives", stretch: true,
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.68, 440, 580)),
      draw(plot) {
        const left = plot.narrow ? 46 : 64;
        const most = Math.max(data.ylim[1], ...Array.from({ length: n }, (_, i) => 1.05 * tall(i)));
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 64 }, axis({ from: 0, to: 1, label: data.xlabel }), axis({ from: 0, to: most, label: data.ylabel }));
        panel.grid();
        const { ctx } = plot;
        for (let i = 0; i < n; i++) {
          ctx.fillStyle = onGround(BLUE, at.stage);
          ctx.globalAlpha = 0.85;
          ctx.fillRect(panel.px((i + 0.04) / n), panel.py(tall(i)), (0.92 * panel.width) / n, panel.bottom - panel.py(tall(i)));
        }
        ctx.globalAlpha = 1;
        for (const edge of chance) panel.line([0, 1], [edge, edge], { colour: plot.colour("ink"), width: 1.6, dash: [7, 5] });
        plot.write("honest forecasts stay between the dashed lines", panel.right - 6, panel.top + 8, { align: "right", colour: "ink", halo: plot.colour("ground") });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        Object.assign(plot.ctx, { strokeStyle: plot.colour("hot"), lineWidth: 3 });
        plot.ctx.strokeRect(main.px((bin + 0.04) / n), main.py(tall(bin)), (0.92 * main.width) / n, main.bottom - main.py(tall(bin)));
        const v = tall(bin);
        const word = v > chance[1] ? "more often than an honest forecast would allow" : v < chance[0] ? "less often than an honest forecast would allow" : "about as often as they should";
        show(`${v.toFixed(2)} times`, `the expected count fell between ${(bin / n).toFixed(2)} and ${((bin + 1) / n).toFixed(2)}, ${word}. The 90 % band holds ${inside[factor].toFixed(1)} % of the ${count.toLocaleString("en")} readings.`);
      },
      point: (_, x) => { bin = clamp(Math.floor(x * n), 0, n - 1); },
      step(dx) {
        if (!dx) return false;
        bin = clamp(bin + dx, 0, n - 1);
      },
    });
    dial(at.controls, { name: "Make all error bars", low: 0, high: factors.length - 1, step: 1, value: factor, print: (i) => (factors[i] === 100 ? "as stated" : `${factors[i]} % as wide`), change(i) { factor = i; plot.redraw(); } });
  };

  /* ---------- return levels ---------- */

  PLOTS["return-levels"] = async (at) => {
    const data = await read("return-levels");
    const { years, level, low, high } = data;
    const [periods, reached, when] = data.events;
    let cursor = 100; // years
    /** A curve at the cursor, between two computed points. */
    const now = (values) => {
      const at = (Math.log(cursor / years[0]) / Math.log(years.at(-1) / years[0])) * (years.length - 1);
      const i = Math.min(Math.floor(at), years.length - 2);
      return values[i] + (at - i) * (values[i + 1] - values[i]);
    };
    let near = null; // a year of the record under the pointer
    const show = readout(at.read);
    const mark = choice(at.controls, "Read the level that comes once in", [10, 50, 100, 500].map((y) => [y, `${y} years`]), 100, (y) => {
      cursor = y;
      near = null;
      plot.redrawOver();
    });
    const plot = new Plot(at.stage, {
      label: "Hottest day of the year in Madrid by how rarely it comes, with a fitted curve and its interval", stretch: true,
      height: (width) => (width < 520 ? 420 : clamp(innerHeight * 0.74, 470, 640)),
      draw(plot) {
        const left = plot.narrow ? 44 : 62;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 64 },
          axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: plot.narrow ? [2, 5, 10, 50, 100, 500] : [2, 5, 10, 20, 50, 100, 500], minors: [1, 3, 4, 6, 7, 8, 9, 30, 40, 60, 70, 80, 90, 200, 300, 400], format: String, label: "Return period [years]" }), axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }));
        const blue = onGround(BLUE, at.stage);
        panel.band(years, low, high, { colour: blue, alpha: 0.2 });
        panel.grid();
        panel.line(years, level, { colour: blue, width: 2.8 });
        panel.points(periods, reached, { fill: plot.colour("ink"), size: 3.6 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const [x, y] = [cursor, now(level)];
        const hot = plot.colour("hot");
        // up from the period, then across to the level
        main.line([x, x, main.x.low], [main.y.low, y, y], { colour: hot, width: 2 });
        main.line([x, x], [now(low), now(high)], { colour: hot, width: 5, alpha: 0.6 });
        main.points([x], [y], { fill: hot, edge: plot.colour("ground"), size: 6.5, width: 2 });
        if (near !== null) {
          main.points([periods[near]], [reached[near]], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 6, width: 2.4 });
          plot.write(String(when[near]), main.px(periods[near]) - 10, main.py(reached[near]) - 18, { align: "right", colour: "ink", weight: 700, halo: plot.colour("ground") });
        }
        const tail = near === null ? "" : ` The marked year, ${when[near]}, reached ${reached[near].toFixed(1)} °C.`;
        show(`${y.toFixed(1)} °C`, `is reached or passed once in ${x < 10 ? x.toFixed(1) : x.toFixed(0)} years on average. The interval runs from ${now(low).toFixed(1)} to ${now(high).toFixed(1)} °C.${tail}`);
      },
      point(panel, x, y) {
        cursor = clamp(x, years[0], years.at(-1));
        const i = panel.nearest({ count: periods.length, x: periods, y: reached }, panel.px(x), panel.py(y), 26);
        near = i < 0 ? null : i;
        mark(null);
      },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor * 1.05 ** dx, years[0], years.at(-1));
        near = null;
        mark(null);
      },
    });
  };
}
