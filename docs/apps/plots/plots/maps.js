/* 2D maps. */
"use strict";

{
  const {
    still, clamp, axis, longitude, latitude, date, minus, field, paint, contours, drawContours, land,
    colourScale, colourBar, markBar, arrow, Plot, drift, path, Flow, frames, player, dial, choice,
    seriesTable, readout, onGround, read, mapBox, mapAxes, place, pairBox, walker, signed, small, COLOURS,
  } = { ...Geo, ...Common };

  /* ---------- field map with contours ---------- */

  PLOTS["ssh-map"] = async (at) => {
    const data = await read("ssh-map");
    const scale = colourScale(data.scale);
    const step = data.contour_step;
    const show = readout(at.read);
    const cursor = { x: -61.8, y: 36.4 };
    let map = field(data.ssh, data.lon, data.lat);
    let bar;
    let moving = false;

    const plot = new Plot(at.stage, {
      label: "Map of sea surface height in the Gulf Stream, with a contour every 10 centimetres",
      height: (width) => mapBox(width, data).height,
      draw(plot) {
        const size = mapBox(plot.width, data);
        const panel = plot.panel("map", size.box, ...mapAxes(data));
        paint(panel, map, scale, { detail: moving ? 0.5 : 1 });
        const levels = Array.from({ length: 40 }, (_, i) => (i - 15) * step);
        const lines = contours(map, levels, moving ? 2 : 4);
        panel.clip(() => lines.forEach((pieces, i) => {
          const zero = levels[i] === 0;
          drawContours(panel, map, pieces, { width: zero ? 2 : 0.8, alpha: 0.75 });
        }));
        panel.grid({ over: true });
        panel.frame();
        bar = colourBar(plot, scale, size.bar);
      },
      over(plot) {
        const { map: panel } = plot.panels;
        const value = map.at(cursor.x, cursor.y);
        panel.cross(cursor.x, cursor.y, { over: true });
        panel.ring(cursor.x, cursor.y);
        markBar(plot, bar, value);
        show(minus(`${value.toFixed(2)} m`), place(cursor.x, cursor.y));
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: (dx, dy) => {
        cursor.x = clamp(cursor.x + dx / 10, ...data.lon);
        cursor.y = clamp(cursor.y + dy / 10, ...data.lat);
      },
    });

    // the other weeks: one real map a week, blended only while one gives way to the next
    const year = (await read("ssh-map-year")).ssh;
    const size = data.ssh.length;
    const week = (i) => (i === data.first ? data.ssh : year.subarray(i * size, (i + 1) * size));
    let change = null;
    const run = frames((seconds) => {
      change.share = Math.min(1, change.share + seconds / 0.32);
      const s = change.share;
      const mixed = change.share < 1 ? change.from.map((v, i) => v + (change.to[i] - v) * s) : change.to;
      mixed.shape = data.ssh.shape;
      map = field(mixed, data.lon, data.lat);
      moving = change.share < 1;
      if (!moving) change = null;
      plot.redraw();
    }, () => change && plot.visible);
    player(at.controls, {
      name: "Day", count: data.days.length, first: data.first, pause: 420,
      print: (i) => date(data.days[i]),
      visible: () => plot.visible,
      change(i) {
        const to = week(i);
        at.when.textContent = date(data.days[i]);
        change = { from: Float32Array.from(map.values), to, share: still.matches ? 1 : 0 };
        run();
      },
    });
  };

  /* ---------- currents ---------- */

  const COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];

  PLOTS.currents = async (at) => {
    const data = await read("currents");
    const scale = colourScale(data.scale);
    const speed = field(data.speed, data.lon, data.lat);
    const [east, north] = [data.east, data.north].map((v) => field(v, data.lon, data.lat, { kernel: "linear" }));
    const flow = drift(data);
    const show = readout(at.read);
    const cursor = { x: -61.9, y: 39.2 };
    let mode = still.matches ? "arrows" : "water";
    let bar;
    let clock = 0;
    // dark marks on the pale, slow water and pale marks on the dark, fast water
    const [dark, pale] = ["#10301d", "#fffdd6"];
    const contrast = (v) => (v > 0.85 ? pale : dark);
    const water = new Flow(flow, { lon: data.lon, lat: data.lat, colours: [dark, pale], bin: (v) => (v > 0.85 ? 1 : 0), pace: 1 });

    const plot = new Plot(at.stage, {
      label: "Map of current speed in the Gulf Stream, with particles or arrows that show the direction",
      height: (width) => mapBox(width, data, 38).height,
      seen: (on) => on && run(),
      draw(plot) {
        const size = mapBox(plot.width, data, 38);
        const panel = plot.panel("map", size.box, ...mapAxes(data));
        paint(panel, speed, scale);
        panel.grid({ over: true });
        if (mode === "arrows") panel.clip(() => arrows(plot, panel));
        panel.frame();
        bar = colourBar(plot, scale, size.bar);
        water.fit(panel.width, panel.height);
      },
      over(plot) {
        const { map: panel } = plot.panels;
        if (mode === "water") panel.clip((ctx) => water.draw(ctx, (x) => panel.px(x), (y) => panel.py(y)));
        key(plot, panel);
        track(panel);
        const v = speed.at(cursor.x, cursor.y);
        const [u, w] = [east.at(cursor.x, cursor.y), north.at(cursor.x, cursor.y)];
        const bearing = ((Math.atan2(u, w) * 180) / Math.PI + 360) % 360;
        markBar(plot, bar, v);
        show(`${v.toFixed(2)} m/s`, `toward the ${COMPASS[Math.round(bearing / 45) % 8]}, at ${place(cursor.x, cursor.y)}`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: (dx, dy) => {
        cursor.x = clamp(cursor.x + dx / 10, ...data.lon);
        cursor.y = clamp(cursor.y + dy / 10, ...data.lat);
      },
    });

    function arrows(plot, panel) {
      const [ny, nx] = data.speed.shape;
      const long = data.arrow * panel.width;
      for (let j = data.every >> 1; j < ny; j += data.every) {
        for (let i = data.every >> 1; i < nx; i += data.every) {
          const o = j * nx + i;
          const x = panel.left + (i / (nx - 1)) * panel.width;
          const y = panel.bottom - (j / (ny - 1)) * panel.height;
          arrow(plot.ctx, x, y, data.east[o] * long, -data.north[o] * long, contrast(data.speed[o]), 1.5);
        }
      }
    }
    /** The key: an arrow of known length, or a drop that moves at a known speed. */
    function key(plot, panel) {
      const { ctx } = plot;
      const y = 18;
      const right = panel.right - 46;
      const ink = plot.colour("ink");
      plot.write(`${data.reference} m/s`, right + 8, y, { middle: true, colour: "ink" });
      if (mode === "arrows") return arrow(ctx, right - data.arrow * panel.width * data.reference, y, data.arrow * panel.width * data.reference, 0, ink, 1.5);
      const degrees = [0, 0, 0];
      degrees[0] = (data.reference * 86400) / (111195 * Math.cos((38 * Math.PI) / 180));
      const second = panel.px(data.lon[0] + degrees[0] * water.pace) - panel.left; // pixels in one second
      const length = second * 1.5;
      const head = right - length + ((clock * second) % length);
      ctx.fillStyle = plot.colour("grid");
      ctx.fillRect(right - length, y - 0.5, length, 1);
      const tail = Math.max(right - length, head - second * 0.6);
      const fade = ctx.createLinearGradient(tail, 0, head, 0);
      fade.addColorStop(0, "transparent");
      fade.addColorStop(1, ink);
      ctx.fillStyle = fade;
      ctx.fillRect(tail, y - 1, head - tail, 2);
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.arc(head, y, 2.5, 0, 7);
      ctx.fill();
    }
    /** Where the water under the cursor goes in ten days, with a dot for each day. */
    function track(panel) {
      const places = path(flow, cursor.x, cursor.y, 10);
      const { ctx } = panel;
      panel.clip(() => {
        for (const [colour, width] of [["rgba(12,29,51,.9)", 5], ["#f9b13c", 2.4]]) {
          ctx.beginPath();
          places.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](panel.px(x), panel.py(y)));
          Object.assign(ctx, { strokeStyle: colour, lineWidth: width, lineJoin: "round", lineCap: "round" });
          ctx.stroke();
        }
        for (let i = 24; i < places.length; i += 24) {
          ctx.beginPath();
          ctx.arc(panel.px(places[i][0]), panel.py(places[i][1]), 3.4, 0, 7);
          Object.assign(ctx, { fillStyle: "#f9b13c", strokeStyle: "#0c1d33", lineWidth: 1.4 });
          ctx.fill();
          ctx.stroke();
        }
        panel.ring(...places[0]);
      });
    }

    const run = frames((seconds) => {
      clock += seconds;
      water.move(seconds);
      plot.redrawOver();
    }, () => mode === "water" && plot.visible);
    choice(at.controls, "How to draw the direction", [["water", "Moving water"], ["arrows", "Arrows"]], mode, (chosen) => {
      mode = chosen;
      plot.redraw();
      run();
    });
    run();
  };

  /** The same currents behind the title of the page, for as wide as the screen is. */
  PLOTS.title = async (at) => {
    const data = await read("currents");
    const water = new Flow(drift(data), {
      lon: data.lon, lat: [36.2, 42.6], pace: 0.8, trail: 20, width: 1.7, dense: 150,
      colours: ["#5a4a9c", "#a2456f", "#e0673f", "#f9b13c"],
      bin: (v) => (v < 0.35 ? 0 : v < 0.8 ? 1 : v < 1.3 ? 2 : 3),
    });
    const [west, eastEnd] = data.lon;
    const plot = new Plot(at.stage, {
      label: "",
      height: () => at.stage.parentElement.clientHeight,
      seen: (on) => on && run(),
      draw: (plot) => water.fit(plot.width, plot.height),
      over(plot) {
        // fill the strip, keep true proportions, centre on the jet
        const each = Math.max(plot.width / (eastEnd - west), (plot.height * Math.cos((39.4 * Math.PI) / 180)) / 6.4);
        const up = each / Math.cos((39.4 * Math.PI) / 180);
        water.draw(plot.ctx, (x) => plot.width / 2 + (x + 59.95) * each, (y) => plot.height / 2 - (y - 39.4) * up);
      },
    });
    plot.top.tabIndex = -1;
    const run = frames((seconds) => (water.move(seconds), plot.redrawOver()), () => plot.visible && !still.matches);
    run();
  };

  /* ---------- prediction and its spread ---------- */

  PLOTS["mean-and-spread"] = async (at) => {
    const data = await read("mean-and-spread");
    const scales = data.scales.map(colourScale);
    const [mean, sd] = [data.mean, data.sd].map((v) => field(v, data.lon, data.lat));
    const show = readout(at.read);
    const cursor = { x: 228, y: 2 };
    const most = 3; // no fading at the end of the slider
    let limit = most;
    // longitude counts eastward across the date line, so 200 is 160°W
    const east = (v) => (v === 180 ? "180°" : longitude(v > 180 ? v - 360 : v));
    const axes = (narrow) => [
      axis({ from: data.lon[0], to: data.lon[1], ticks: [150, 180, 210, 240, 270], minors: Array.from({ length: 21 }, (_, i) => 135 + 7.5 * i), format: east }),
      axis({ from: data.lat[0], to: data.lat[1], ticks: narrow ? [-10, 0, 10] : [-20, -10, 0, 10, 20], minors: Array.from({ length: 21 }, (_, i) => -20 + 2 * i), format: (v) => (v ? latitude(v) : "0°") }),
    ];
    const names = ["Predicted sea level, October to December 2015", "How unsure it is (one standard deviation)"];

    const plot = new Plot(at.stage, {
      label: "Two maps of the tropical Pacific: predicted sea level, and its standard deviation",
      height: (width) => pairBox(width, data, { stacked: true }).height,
      draw(plot) {
        const size = pairBox(plot.width, data, { stacked: true });
        this.bars = [mean, sd].map((one, i) => {
          const panel = plot.panel(i ? "sd" : "mean", size.boxes[i], ...axes(plot.narrow));
          paint(panel, one, scales[i]);
          if (!i && limit < most) {
            // a veil over the places that are less sure than the reader asks for
            const veil = 0xe6e9e9e9;
            paint(panel, sd, { low: limit, high: 100, table: new Uint32Array(1).fill(veil), under: 0, over: veil });
          }
          land(panel, data.land);
          panel.grid({ over: true });
          panel.frame();
          plot.write(names[i], panel.left, panel.top - 22, { colour: "ink", weight: 650 });
          return colourBar(plot, scales[i], size.bar[i]);
        });
      },
      over(plot) {
        const values = [mean, sd].map((one) => one.at(cursor.x, cursor.y));
        [plot.panels.mean, plot.panels.sd].forEach((panel, i) => {
          panel.cross(cursor.x, cursor.y, { over: true });
          panel.ring(cursor.x, cursor.y);
          markBar(plot, this.bars[i], values[i]);
        });
        const where = `${latitude(cursor.y, 1)} ${longitude(cursor.x > 180 ? cursor.x - 360 : cursor.x, 1)}`;
        show(`${signed(values[0], 1)} ± ${values[1].toFixed(1)} cm`, `the best estimate and one standard deviation, at ${where}${values[1] > limit && limit < most ? ", which is less sure than you asked for" : ""}`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.5),
    });
    dial(at.controls, {
      name: "Cover places less sure than", low: 0.4, high: most, step: 0.1, value: most,
      print: (v) => (v >= most ? "cover nothing" : `${v.toFixed(1)} cm`),
      change(v) {
        limit = v;
        plot.redraw();
      },
    });
  };

  /* ---------- difference map, two types ---------- */

  PLOTS["difference-maps"] = async (at) => {
    const data = await read("difference-maps");
    const scales = data.scales.map(colourScale);
    const [one, two, signs] = [data.one, data.two, data.difference].map((v) => field(v, data.lon, data.lat));
    const sizes = field(Object.assign(data.difference.map(Math.abs), { shape: data.difference.shape }), data.lon, data.lat);
    const levels = Array.from({ length: 20 }, (_, i) => (i - 7) * data.contour_step);
    const lines = contours(one, levels, 4);
    const show = readout(at.read);
    const cursor = { x: -61.6, y: 39.7 };
    const names = ["Difference", "Size of difference"];

    const plot = new Plot(at.stage, {
      label: "Two maps of NeurOST minus DUACS: with its sign in red and blue, and its size in reds",
      height: (width) => pairBox(width, data).height,
      draw(plot) {
        const size = pairBox(plot.width, data);
        this.bars = [signs, sizes].map((which, i) => {
          const panel = plot.panel(i ? "size" : "sign", size.boxes[i], ...mapAxes(data, 4, plot.narrow && [-62, -58]));
          panel.fill("#e9e9e9");
          paint(panel, which, scales[i]);
          panel.clip(() => lines.forEach((pieces, k) => drawContours(panel, one, pieces, { width: Math.abs(levels[k]) < 1e-9 ? 2.2 : 0.8, alpha: 0.7 })));
          panel.grid({ over: true });
          panel.frame({ y: i === 0 });
          plot.write(names[i], panel.left, panel.top - 22, { colour: "ink", weight: 650 });
          return colourBar(plot, { ...scales[i], name: i || plot.narrow ? "Metres" : "NeurOST minus DUACS [m]" }, plot.narrow ? { ...size.bar[i], ticks: i ? [0, 0.1, 0.2] : [-0.2, 0, 0.2], format: (v) => minus(String(v)) } : size.bar[i]);
        });
      },
      over(plot) {
        const v = signs.at(cursor.x, cursor.y);
        [plot.panels.sign, plot.panels.size].forEach((panel, i) => {
          panel.cross(cursor.x, cursor.y, { over: true });
          panel.ring(cursor.x, cursor.y);
          markBar(plot, this.bars[i], i ? Math.abs(v) : v);
        });
        const [first, second] = [one, two].map((map) => minus(`${map.at(cursor.x, cursor.y).toFixed(3)} m`));
        show(v === v ? `${signed(v, 3)} m` : "No value", v === v ? `${data.names[1]} (${second}) is ${(100 * Math.abs(v)).toFixed(1)} cm ${v >= 0 ? "higher" : "lower"} than ${data.names[0]} (${first}), at ${place(cursor.x, cursor.y)}` : `DUACS has no map at ${place(cursor.x, cursor.y)}`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data),
    });
  };

  /* ---------- isotropic wavenumber spectrum ---------- */
  PLOTS["wavenumber-spectrum"] = async (at) => {
    const data = await read("wavenumber-spectrum");
    const names = Object.keys(data.maps);
    const hidden = new Set();
    const cursor = { k: 1 / 60 };
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "Power at the cursor, in m² per cycle/km. Select a name to hide or show its line.",
      columns: ["Power", "Finest wavelength"],
      rows: names.map((name) => ({ name, colour: COLOURS[name] })),
      toggle(name, on) {
        hidden[on ? "delete" : "add"](name);
        plot.redraw();
      },
    });
    /** The bin of a map nearest to the cursor on the log axis, if the map reaches that far. */
    const nearest = ({ k }) => {
      let best = 0;
      k.forEach((v, i) => { if (Math.abs(Math.log(v / cursor.k)) < Math.abs(Math.log(k[best] / cursor.k))) best = i; });
      return cursor.k > k.at(-1) * 1.03 || cursor.k < k[0] * 0.8 ? -1 : best;
    };

    const plot = new Plot(at.stage, {
      label: "Power spectra of four sea level maps against wavenumber, on log axes",
      stretch: true,
      height: (width) => (width < 520 ? 420 : clamp(innerHeight * 0.76, 480, 640)),
      draw(plot) {
        const left = plot.narrow ? 48 : 66;
        const panel = plot.panel("main", { left, top: 52, width: plot.width - left - 14, height: plot.height - 52 - 52 },
          axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", label: "Wavenumber [cycles/km]" }),
          axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", label: data.label }));
        panel.grid();
        panel.frame({ box: false });
        // the same axis as a wavelength, on top
        const { ctx } = plot;
        ctx.fillStyle = plot.colour("soft");
        ctx.fillRect(panel.left, panel.top, panel.width, 1);
        for (const length of data.wavelengths) {
          const x = panel.px(1 / length);
          if (x > panel.right + 1) continue;
          ctx.fillRect(Math.round(x), panel.top - 5, 1, 5);
          plot.write(String(length), x, panel.top - 22, { align: "center", keep: true });
        }
        plot.write("Wavelength [km]", panel.left + panel.width / 2, 2, { align: "center", colour: "ink" });
        for (const { name, k, power } of data.slopes) {
          panel.line(k, power, { colour: plot.colour("soft"), width: 1.6, dash: [6, 5] });
        }
        for (const name of [...names].reverse()) {
          if (hidden.has(name)) continue;
          const { k, power } = data.maps[name];
          panel.line(k, power, { colour: plot.colour("ground"), width: 5.5 });
          panel.line(k, power, { colour: onGround(COLOURS[name], at.stage), width: 2.6 });
        }
      },
      over(plot) {
        const { main } = plot.panels;
        main.cross(cursor.k);
        // beyond the low end of each line, on their own ground, so that the cursor passes behind
        for (const { name, k, power } of data.slopes) {
          const text = `slope ${minus(name)}`;
          const [x, y] = [main.px(k.at(-1)) + 5, main.py(power.at(-1)) - 8];
          plot.ctx.font = plot.font();
          plot.ctx.fillStyle = plot.colour("ground");
          plot.ctx.fillRect(x, y, plot.ctx.measureText(text).width + 8, 20);
          plot.write(text, x + 4, y + 2);
        }
        for (const name of names) {
          const one = data.maps[name];
          const i = nearest(one);
          fill(name, [i < 0 ? "beyond its grid" : small(one.power[i]), `${(1 / one.k.at(-1)).toFixed(0)} km`]);
          if (i >= 0 && !hidden.has(name)) main.points([one.k[i]], [one.power[i]], { fill: onGround(COLOURS[name], at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
        }
        const length = 1 / cursor.k;
        show(`${length.toFixed(length < 20 ? 1 : 0)} km`, `wavelength, which is ${cursor.k.toFixed(4)} cycles per km`);
      },
      point: (_, k) => { cursor.k = k; },
      step(dx) {
        if (!dx) return false;
        cursor.k = clamp(cursor.k * 1.02 ** dx, ...data.xlim);
      },
    });
  };
}
