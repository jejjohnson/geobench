/* The section Maps. */
"use strict";

{
  const {
    INK, clamp, axis, date, minus, field, paint, contours, drawContours, linearTicks, land, colourScale,
    colourBar, markBar, Plot, player, choice, readout, onGround, read, mapBox, mapAxes, place, pairBox,
    walker, signed, quiver, quiverKey, spinning, Globe, EE, turn, COLOURS,
  } = { ...Geo, ...Common };

  /* ---------- height, speed, vorticity, strain ---------- */

  PLOTS["derived-maps"] = async (at) => {
    const [data, height, flow] = await Promise.all(["derived-maps", "ssh-map", "currents"].map(read));
    const names = ["ssh", "speed", "vorticity", "strain"];
    const values = { ssh: height.ssh, speed: flow.speed, vorticity: data.vorticity, strain: data.strain };
    const maps = names.map((name) => field(values[name], data.lon, data.lat));
    const scales = names.map((name) => colourScale(data.scales[name]));
    const [east, north] = [flow.east, flow.north].map((v) => field(v, data.lon, data.lat, { kernel: "linear" }));
    const levels = Array.from({ length: 30 }, (_, i) => (i - 10) * data.contour_step);
    const lines = contours(maps[0], levels, 3);
    const digits = [2, 2, 2, 2];
    const show = readout(at.read);
    const cursor = { x: -61.8, y: 36.5 };

    const boxes = (width) => {
      const columns = width < 760 ? 2 : 4;
      const [left, gap] = [width < 520 ? 42 : 50, width < 520 ? 14 : 22];
      const each = (width - left - 8 - gap * (columns - 1)) / columns;
      const tall = each * ((data.lat[1] - data.lat[0]) / ((data.lon[1] - data.lon[0]) * Math.cos((38 * Math.PI) / 180)));
      const row = tall + 30 + 88;
      return { columns, row, boxes: names.map((_, i) => ({ left: left + (i % columns) * (each + gap), top: 30 + Math.floor(i / columns) * row, width: each, height: tall })), height: (4 / columns) * row };
    };
    const plot = new Plot(at.stage, {
      label: "Four maps of the Gulf Stream: height, and its derivatives speed, vorticity and strain",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        this.bars = maps.map((map, i) => {
          const box = size.boxes[i];
          const panel = plot.panel(names[i], box, ...mapAxes(data, 4, plot.narrow && [-62, -58]));
          paint(panel, map, scales[i]);
          panel.grid({ over: true });
          if (i === 0) panel.clip(() => lines.forEach((pieces, k) => drawContours(panel, map, pieces, { width: Math.abs(levels[k]) < 1e-9 ? 1.8 : 0.7, alpha: 0.7 })));
          if (i === 1) {
            panel.clip(() => quiver(panel, { east, north, ...data }, 1, box.width * 0.1));
            if (!plot.narrow) quiverKey(panel, box.width * 0.1);
          }
          panel.frame({ y: i % size.columns === 0 });
          plot.write(scales[i].title, box.left, box.top - 22, { colour: "ink", weight: 650 });
          return colourBar(plot, { ...scales[i], name: scales[i].unit || "times f" }, { left: box.left, top: box.top + box.height + 36, width: box.width, height: 10 });
        });
      },
      over(plot) {
        const found = maps.map((map) => map.at(cursor.x, cursor.y));
        names.forEach((name, i) => {
          const panel = plot.panels[name];
          panel.cross(cursor.x, cursor.y, { over: true });
          panel.ring(cursor.x, cursor.y);
          markBar(plot, this.bars[i], found[i]);
        });
        const [h, v, turning, strain] = found.map((f, i) => minus(f.toFixed(digits[i])));
        show(`${h} m`, `high, and the water moves at ${v} m/s. Vorticity is ${turning} f, ${found[2] > 0 ? "a turn against the clock" : "a turn with the clock"}, and strain ${strain} f, at ${place(cursor.x, cursor.y)}`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data),
    });
  };

  /* ---------- two products side by side ---------- */

  PLOTS["compare-maps"] = async (at) => {
    const data = await read("compare-maps");
    const [first, second] = data.products;
    const scales = { ssh: colourScale(data.scales.ssh), speed: colourScale(data.scales.speed) };
    const products = data.products.map((one) => {
      const speed = Object.assign(one.east.map((u, i) => Math.hypot(u, one.north[i])), { shape: one.east.shape });
      const flow = Object.fromEntries(["east", "north"].map((k) => [k, field(one[k], one.lon, one.lat, { kernel: "linear" })]));
      return { ...one, ssh: field(one.ssh, one.lon, one.lat), speed: field(speed, one.lon, one.lat), flow: { ...flow, lon: one.lon, lat: one.lat } };
    });
    const levels = Array.from({ length: 30 }, (_, i) => (i - 10) * data.contour_step);
    const lines = products.map(({ ssh }) => contours(ssh, levels, 4));
    const frame = { lon: second.lon, lat: second.lat };
    let what = "ssh";
    let laid = false; // one map laid over the other, with a line to drag
    let line = -60;
    const show = readout(at.read);
    const cursor = { x: -58, y: 37 };

    const layer = (panel, i) => {
      const one = products[i][what];
      panel.fill("#e9e9e9");
      paint(panel, one, scales[what]);
      if (what === "ssh") panel.clip(() => lines[i].forEach((pieces, k) => drawContours(panel, one, pieces, { width: Math.abs(levels[k]) < 1e-9 ? 2 : 0.8, alpha: 0.7 })));
      else panel.clip(() => quiver(panel, products[i].flow, 1, Math.min(panel.width * 0.1, 44)));
    };
    const plot = new Plot(at.stage, {
      label: "The same day in the maps of DUACS and NeurOST",
      height: (width) => pairBox(width, frame, { one: true }).height,
      draw(plot) {
        const size = pairBox(plot.width, frame, { one: true });
        const axes = mapAxes(frame, 4, !laid && plot.narrow && [-62, -58]);
        const metre = Math.min(size.boxes[0].width * 0.1, 44);
        if (laid) {
          const { width } = size.boxes[0];
          const box = { ...size.boxes[0], left: size.boxes[0].left + (size.boxes[1].left - size.boxes[0].left) / 2, width };
          const panel = plot.panel("map0", box, ...axes);
          layer(panel, 1);
          const { ctx } = plot;
          ctx.save();
          ctx.beginPath();
          ctx.rect(panel.left, panel.top, panel.px(line) - panel.left, panel.height);
          ctx.clip();
          layer(panel, 0);
          ctx.restore();
          panel.grid({ over: true });
          panel.frame();
          plot.write(`${first.name} left of the line`, panel.left, panel.top - 22, { colour: onGround(COLOURS[first.name], at.stage), weight: 700 });
          plot.write(second.name, panel.right, panel.top - 22, { align: "right", colour: onGround(COLOURS[second.name], at.stage), weight: 700 });
        } else {
          products.forEach(({ name }, i) => {
            const panel = plot.panel(`map${i}`, size.boxes[i], ...axes);
            layer(panel, i);
            panel.grid({ over: true });
            panel.frame({ y: i === 0 });
            plot.write(name, panel.left, panel.top - 22, { colour: onGround(COLOURS[name], at.stage), weight: 700 });
            if (what === "speed") quiverKey(panel, metre);
          });
        }
        this.bar = colourBar(plot, scales[what], size.bar[0]);
      },
      over(plot) {
        const found = products.map((one) => one[what].at(cursor.x, cursor.y));
        for (const panel of Object.values(plot.panels)) {
          if (laid) {
            const x = panel.px(line);
            const { ctx } = plot;
            ctx.fillStyle = "#fff";
            ctx.strokeStyle = INK;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.rect(x - 1.5, panel.top, 3, panel.height);
            ctx.roundRect(x - 7, panel.top + panel.height / 2 - 22, 14, 44, 7);
            ctx.stroke();
            ctx.fill();
          } else panel.cross(cursor.x, cursor.y, { over: true });
          panel.ring(cursor.x, cursor.y);
        }
        const [unit, word] = what === "ssh" ? ["m", "Height"] : ["m/s", "Speed"];
        const [a, b] = found.map((v) => (v === v ? minus(v.toFixed(2)) : "no value"));
        found.forEach((v) => markBar(plot, this.bar, v));
        show(`${a} and ${b} ${unit}`, `${word} in ${first.name} and in ${second.name}, at ${place(cursor.x, cursor.y)}`);
      },
      handles: (plot) => (laid ? [{ panel: "map0", px: plot.panels.map0.px(line), py: plot.panels.map0.top + plot.panels.map0.height / 2, move: slide }] : []),
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step(dx, dy) {
        if (laid && dx) slide(line + dx * 0.1);
        else walker(cursor, frame)(dx, dy);
      },
    });
    const slide = (x) => {
      line = clamp(x, frame.lon[0], frame.lon[1]);
      plot.redraw();
    };
    choice(at.controls, "What to compare", [["ssh", "Height"], ["speed", "Currents"]], what, (chosen) => {
      what = chosen;
      plot.redraw();
    });
    choice(at.controls, "How to compare", [[false, "Side by side"], [true, "One over the other"]], false, (chosen) => {
      laid = chosen;
      plot.redraw();
    });
  };

  /* ---------- scene with gaps ---------- */

  PLOTS["cloud-gaps"] = async (at) => {
    const data = await read("cloud-gaps");
    const scale = colourScale(data.scale);
    const pixels = (values) => field(values, data.lon, data.lat, { kernel: "nearest" });
    let map = pixels(data.sst);
    let day = data.first;
    const show = readout(at.read);
    const cursor = { x: -61.5, y: 35 };

    const plot = new Plot(at.stage, {
      label: "Sea surface temperature of one satellite pass, with grey where clouds hid the sea",
      height: (width) => mapBox(width, data).height,
      draw(plot) {
        const size = mapBox(plot.width, data);
        const panel = plot.panel("map", size.box, ...mapAxes(data));
        panel.fill("#e9e9e9");
        paint(panel, map, scale);
        panel.grid({ over: true });
        panel.frame();
        this.bar = colourBar(plot, scale, size.bar);
      },
      over(plot) {
        const { map: panel } = plot.panels;
        const v = map.at(cursor.x, cursor.y);
        panel.cross(cursor.x, cursor.y, { over: true });
        panel.ring(cursor.x, cursor.y);
        markBar(plot, this.bar, v);
        show(v === v ? `${v.toFixed(1)} °C` : "No reading", `at ${place(cursor.x, cursor.y)}. On ${date(data.days[day])}, ${(100 * data.missing[day]).toFixed(0)} % of the pixels have no good reading.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, (data.lon[1] - data.lon[0]) / 239),
    });
    // the other days are read after the first drawing
    const week = (await read("cloud-gaps-week")).sst;
    const size = data.sst.length;
    player(at.controls, {
      name: "Day", count: data.days.length, first: day, pause: 1100, visible: () => plot.visible, print: (i) => date(data.days[i]),
      change(i) {
        day = i;
        map = pixels(Object.assign(week.subarray(i * size, (i + 1) * size), { shape: data.sst.shape }));
        at.when.textContent = `One satellite pass, ${date(data.days[i])}`;
        plot.redraw();
      },
    });
  };

  /* ---------- wide swath, raw and filtered ---------- */

  PLOTS.swath = async (at) => {
    const data = await read("swath");
    const names = Object.keys(data.fields);
    const [across, along] = data.fields[names[0]].raw.shape;
    const half = [data.step / 2, along * data.step - data.step / 2];
    const side = (across * data.step) / 2;
    const grid = (values) => field(values, half, [-side + data.step / 2, side - data.step / 2], { kernel: "nearest" });
    const strips = names.map((name) => ({ name, raw: grid(data.fields[name].raw), filtered: grid(data.fields[name].filtered), scale: colourScale(data.fields[name].scale) }));
    let line = 455;
    let on = names[0];
    const cursor = { x: 440, y: 25 };
    const show = readout(at.read);
    const slide = (x) => {
      line = clamp(x, 0, along * data.step);
      plot.redraw();
    };

    const boxes = (width) => {
      const [left, right] = width < 520 ? [40, 48] : [58, 92];
      const wide = width - left - right;
      // true to scale, except on a phone, where the strips would be too thin to touch
      const tall = Math.max((wide * 2 * side) / (along * data.step), 78);
      return { left, wide, tall, row: tall + 38, height: 3 * (tall + 38) + 34 };
    };
    const plot = new Plot(at.stage, {
      label: "One pass of a wide swath altimeter: height, speed and vorticity, raw to the left of a line and filtered to the right",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        this.bars = strips.map(({ name, raw, filtered, scale }, i) => {
          const panel = plot.panel(name, { left: size.left, top: 28 + i * size.row, width: size.wide, height: size.tall },
            axis({ from: 0, to: along * data.step, label: i === 2 ? "Distance along the pass [km]" : "" }),
            axis({ from: -side, to: side, ticks: [-50, 0, 50], minors: [-60, -40, -30, -20, -10, 10, 20, 30, 40, 60], label: i === 1 ? (plot.narrow ? "From the middle [km]" : "Distance from the middle [km]") : "" }));
          panel.fill("#e9e9e9");
          paint(panel, raw, scale);
          const { ctx } = plot;
          ctx.save();
          ctx.beginPath();
          ctx.rect(panel.px(line), panel.top, panel.right - panel.px(line), panel.height);
          ctx.clip();
          panel.fill("#e9e9e9");
          paint(panel, filtered, scale);
          ctx.restore();
          panel.grid({ over: true });
          panel.frame({ x: i === 2 });
          plot.write(plot.narrow && scale.unit ? `${scale.title} [${scale.unit}]` : scale.title, panel.left, panel.top - 21, { colour: "ink", weight: 650 });
          return colourBar(plot, { ...scale, name: (!plot.narrow && scale.unit) || "" }, { left: panel.right + 14, top: panel.top + 2, width: plot.narrow ? 9 : 12, height: size.tall - 4, ticks: linearTicks(scale.low, scale.high, plot.narrow ? 2 : 4).major });
        });
      },
      over(plot) {
        const { ctx } = plot;
        const [top, bottom] = [plot.panels[names[0]].top, plot.panels[names[2]].bottom];
        const panel = plot.panels[on];
        const x = panel.px(line);
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = INK;
        ctx.lineWidth = 1;
        for (const name of names) {
          const { top, height } = plot.panels[name];
          ctx.beginPath();
          ctx.rect(x - 1.5, top, 3, height);
          ctx.roundRect(x - 6, top + height / 2 - 15, 12, 30, 6);
          ctx.stroke();
          ctx.fill();
        }
        const free = panel.left + 160; // where the title of the first strip ends
        if (x > free + 40) plot.write("raw", x - 12, top - 21, { align: "right", colour: "hot", weight: 650, halo: plot.colour("ground") });
        if (x < panel.right - 60) plot.write("filtered", Math.max(x + 12, free), top - 21, { colour: "hot", weight: 650, halo: plot.colour("ground") });
        for (const name of names) plot.panels[name].ring(cursor.x, cursor.y);
        const { raw, filtered, scale } = strips[names.indexOf(on)];
        const [a, b] = [raw, filtered].map((one) => one.at(cursor.x, cursor.y));
        const print = (v) => (v === v ? minus(v.toFixed(2)) : "nothing");
        markBar(plot, this.bars[names.indexOf(on)], cursor.x < line ? a : b);
        show(a === a || b === b ? `${print(a)} raw, ${print(b)} filtered` : "No reading", `${scale.title}${scale.unit ? ` in ${scale.unit}` : ""}, ${cursor.x.toFixed(0)} km along the pass and ${Math.abs(cursor.y).toFixed(0)} km from its middle`);
      },
      handles: (plot) => names.map((name) => ({ panel: name, px: plot.panels[name].px(line), py: plot.panels[name].top + plot.panels[name].height / 2, move: slide })),
      point(panel, x, y) {
        on = panel.name;
        Object.assign(cursor, { x, y });
      },
      step(dx, dy) {
        if (dx) slide(line + 5 * dx);
        else cursor.y = clamp(cursor.y + 2 * dy, -side + 1, side - 1);
      },
    });
    choice(at.controls, "What to show", [["both", "Both"], ["raw", "All raw"], ["filtered", "All filtered"]], "both", (chosen) => slide({ both: 455, raw: along * data.step, filtered: 0 }[chosen]));
  };

  /* ---------- tracks ---------- */

  PLOTS["track-map"] = async (at) => {
    const data = await read("track-map");
    const scale = colourScale(data.scale);
    const [west, east, south, north] = data.box;
    const box = { lon: [west, east], lat: [south, north] };
    // all satellites in one list, in the order in which they measured
    const all = Object.entries(data.satellites).flatMap(([name, one]) => Array.from(one.minute, (minute, i) => ({ name, minute, x: one.lon[i], y: one.lat[i], sla: one.sla[i] })));
    all.sort((a, b) => a.minute - b.minute);
    const dots = { count: all.length, x: (i) => all[i].x, y: (i) => all[i].y };
    const tones = all.map(({ sla }) => scale.colour(sla));
    const step = 3; // hours between two pictures
    let hours = data.days * 24;
    let shown = all.length;
    let cursor = all.findIndex(({ x, y }) => Math.hypot(x + 62, y - 39) < 0.3);
    const show = readout(at.read);

    const plot = new Plot(at.stage, {
      label: "Sea level measured along the ground tracks of five altimeters in five days",
      height: (width) => mapBox(width, box).height,
      draw(plot) {
        const size = mapBox(plot.width, box);
        const panel = plot.panel("map", size.box, ...mapAxes(box, 5));
        panel.grid();
        panel.clip(() => panel.dots({ ...dots, count: shown, colour: (i) => tones[i], size: plot.narrow ? 1 : 1.5 }));
        land(panel, data.land);
        panel.frame();
        this.bar = colourBar(plot, scale, size.bar);
      },
      over(plot) {
        const { map: panel } = plot.panels;
        const { name, minute, x, y, sla } = all[Math.min(cursor, shown - 1)];
        panel.ring(x, y, { size: 6, colour: "#f9b13c" });
        markBar(plot, this.bar, sla);
        const clock = new Date((data.start * 1440 + minute) * 60000).toISOString().slice(11, 16);
        show(`${signed(sla, 2)} m`, `read by ${name} on ${date(data.start + Math.floor(minute / 1440))} at ${clock} UTC, ${place(x, y)}. ${shown.toLocaleString("en")} readings are on the map.`);
      },
      point(panel, x, y) {
        const i = panel.nearest({ ...dots, count: shown }, panel.px(x), panel.py(y), 60);
        if (i >= 0) cursor = i;
      },
      step(dx, dy) { cursor = clamp(cursor + dx + dy * 20, 0, shown - 1); },
    });
    player(at.controls, {
      name: "Since 15 June 2017", count: (data.days * 24) / step + 1, first: hours / step, pause: 130, visible: () => plot.visible,
      print: (i) => `${((i * step) / 24).toFixed(1)} days`,
      change(i) {
        hours = i * step;
        const next = all.findIndex(({ minute }) => minute > hours * 60);
        shown = Math.max(1, next < 0 ? all.length : next);
        plot.redraw();
      },
    });
  };

  /* ---------- global map ---------- */

  PLOTS["global-map"] = async (at) => {
    const [data, world] = await Promise.all([read("global-map"), read("land")]);
    const scale = colourScale(data.scale);
    const one = field(data.field, data.lon, data.lat, { kernel: "nearest" });
    const { boxes, turning } = spinning(at, { centre: 200, coarse: 0.5 });
    const show = readout(at.read);
    const cursor = { x: -120, y: 0 };
    const value = () => one.at((cursor.x + 360) % 360, cursor.y);

    const plot = new Plot(at.stage, {
      label: "Sea surface temperature against normal on an equal-area map of the world",
      height: (width) => boxes(width).height,
      draw(plot) {
        const { globe: box, bar } = boxes(plot.width);
        const globe = (plot.panels.globe = new Globe(plot, "globe", box, EE, turning.centre));
        globe.fill("#e9e9e9");
        globe.clip(() => globe.cells(one, scale, turning.detail));
        globe.coast(world.rings);
        globe.grid();
        globe.frame();
        this.bar = colourBar(plot, scale, bar);
      },
      over(plot) {
        plot.panels.globe.ring(cursor.x, cursor.y);
        const v = value();
        markBar(plot, this.bar, v);
        show(v === v ? `${signed(v, 1)} °C` : "No sea here", `${v === v ? `${v > 0 ? "warmer" : "colder"} than normal for the date, ` : ""}at ${place(cursor.x, cursor.y)}`);
      },
      point: (_, x, y) => x === x && !turning.moving && Object.assign(cursor, { x, y }),
      drag: (_, moved) => turning.drag(moved),
      release: () => turning.release(),
      step(dx, dy) {
        cursor.x = turn(cursor.x + dx);
        cursor.y = clamp(cursor.y + dy, -89, 89);
      },
    });
    turning.start(plot);
  };

  /* ---------- drifter paths ---------- */

  PLOTS["drifter-paths"] = async (at) => {
    const data = await read("drifter-paths");
    const scale = colourScale(data.scale);
    const map = field(data.ssh, data.lon, data.lat);
    const levels = Array.from({ length: 30 }, (_, i) => (i - 10) * data.contour_step);
    const lines = contours(map, levels, 4);
    const steps = data.days * 4; // a place every six hours
    let now = data.days;
    let chosen = 0;
    const show = readout(at.read);
    /** The last place of a buoy up to now, or -1 if it is not there yet. */
    const last = ({ time }) => time.findLastIndex((t) => t <= now + 1e-6);

    const plot = new Plot(at.stage, {
      label: "Paths of 14 drifting buoys over a map of sea surface height",
      height: (width) => mapBox(width, data).height,
      draw(plot) {
        const size = mapBox(plot.width, data);
        const panel = plot.panel("map", size.box, ...mapAxes(data));
        paint(panel, map, scale);
        panel.clip(() => lines.forEach((pieces, k) => drawContours(panel, map, pieces, { width: Math.abs(levels[k]) < 1e-9 ? 2 : 0.8, alpha: 0.7 })));
        panel.grid({ over: true });
        panel.frame();
        this.bar = colourBar(plot, scale, size.bar);
      },
      over(plot) {
        const { map: panel } = plot.panels;
        panel.clip(() => {
          data.buoys.forEach((buoy, i) => {
            const end = last(buoy) + 1;
            if (!end) return;
            const [x, y] = [buoy.lon.slice(0, end), buoy.lat.slice(0, end)];
            const tone = i === chosen ? "#f9b13c" : "#fff";
            panel.line(x, y, { colour: INK, width: i === chosen ? 6 : 4 });
            panel.line(x, y, { colour: tone, width: i === chosen ? 3.4 : 2 });
            panel.points([x.at(-1)], [y.at(-1)], { fill: tone, edge: INK, size: i === chosen ? 6 : 4.5, width: 1.2 });
          });
        });
        const buoy = data.buoys[chosen];
        const end = last(buoy);
        const day = date(data.start + Math.floor(now));
        if (end < 0) show("Not here yet", `This buoy enters the map after ${day}`);
        else {
          const [x, y] = [buoy.lon[end], buoy.lat[end]];
          markBar(plot, this.bar, map.at(x, y));
          show(`${buoy.speed[end].toFixed(2)} m/s`, `the speed of the amber buoy on ${date(data.start + Math.floor(buoy.time[end]))}, at ${place(x, y)}, where the map is ${minus(map.at(x, y).toFixed(2))} m high`);
        }
      },
      point(panel, x, y) {
        const [px, py] = [panel.px(x), panel.py(y)];
        let least = 60;
        data.buoys.forEach((buoy, i) => {
          for (let k = 0; k <= last(buoy); k++) {
            const away = Math.hypot(panel.px(buoy.lon[k]) - px, panel.py(buoy.lat[k]) - py);
            if (away < least) [least, chosen] = [away, i];
          }
        });
      },
      step(dx, dy) { chosen = (chosen + dx + dy + data.buoys.length * 10) % data.buoys.length; },
    });
    player(at.controls, {
      name: "Paths up to", count: steps + 1, first: steps, pause: 90, visible: () => plot.visible, print: (i) => date(data.start + Math.floor(i / 4)),
      change(i) {
        now = i / 4;
        plot.redrawOver();
      },
    });
  };
}
