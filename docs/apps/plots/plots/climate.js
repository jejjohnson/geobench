/* The section Climate and atmosphere. */
"use strict";

{
  const {
    INK, clamp, axis, longitude, latitude, minus, field, paint, contours, land, colourScale, colourBar,
    markBar, Plot, element, dial, choice, seriesTable, readout, onGround, read, place, signed, nearestIn,
    monthOf, departures, spinning, Globe, EE, polar, turn, BLUE,
  } = { ...Geo, ...Common };

  /* ---------- seasonal range ---------- */

  PLOTS["seasonal-range"] = async (at) => {
    const data = await read("seasonal-range");
    const months = Array.from({ length: 12 }, (_, i) => i + 1);
    const long = "January February March April May June July August September October November December".split(" ");
    const row = (year) => Array.from(data.table.subarray((year - data.years[0]) * 12, (year - data.years[0] + 1) * 12));
    const marked = Object.keys(data.highlight);
    let other = 1998;
    let cursor = 7;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Monthly temperature of the North Atlantic in 2023 and 2024 over the range of 1981 to 2010",
      stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.72, 460, 620)),
      draw(plot) {
        const left = plot.narrow ? 44 : 62;
        const y = [Math.min(data.ylim[0], ...data.table) - 0.1, data.ylim[1]];
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 },
          axis({ from: 0.8, to: 12.2, ticks: months, minors: [], format: (m) => long[m - 1].slice(0, plot.narrow ? 1 : 3) }), axis({ from: y[0], to: y[1], label: data.label }));
        const blue = onGround(BLUE, at.stage);
        panel.band(months, ...data.full, { colour: blue, alpha: 0.13 });
        panel.band(months, ...data.usual, { colour: blue, alpha: 0.24 });
        panel.grid();
        panel.line(months, data.median, { colour: plot.colour("soft"), width: 1.6, dash: [7, 5] });
        panel.line(months, row(other), { colour: plot.colour("ink"), width: 2 });
        for (const year of marked) {
          const colour = onGround(data.highlight[year], at.stage);
          panel.line(months, row(+year), { colour, width: 2.6 });
          panel.points(months, row(+year), { fill: colour, size: 3.4 });
        }
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        main.cross(cursor + 1);
        const years = [...marked, other];
        years.forEach((year, i) => {
          const v = row(+year)[cursor];
          main.points([cursor + 1], [v], { fill: i < 2 ? onGround(data.highlight[year], at.stage) : plot.colour("ink"), edge: plot.colour("ground"), size: 6, width: 2 });
          fill(i < 2 ? year : "Chosen", [v === v ? `${v.toFixed(2)} °C` : "no value", v === v ? `${signed(v - data.median[cursor], 2)} °C` : ""]);
        });
        const top = row(+marked.at(-1))[cursor];
        const [low, high] = data.full.map((edge) => edge[cursor]);
        show(`${top.toFixed(2)} °C`, `in ${long[cursor]} ${marked.at(-1)}. From ${data.normal[0]} to ${data.normal[1]}, every ${long[cursor]} lay between ${low.toFixed(2)} and ${high.toFixed(2)} °C.`);
      },
      point: (_, x) => { cursor = clamp(Math.round(x), 1, 12) - 1; },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, 11);
      },
    });
    dial(at.controls, { name: "Another year, in black or white", low: data.years[0], high: data.years.at(-1), step: 1, value: other, print: String, change(v) { other = v; plot.redraw(); } });
    const fill = seriesTable(at.controls, {
      caption: "In the month at the cursor", columns: ["Temperature", "Against the median"],
      rows: Object.assign([...marked.map((year) => ({ name: year, colour: data.highlight[year] })), { name: "Chosen", colour: "#191919" }], { heading: "Year" }),
    });
  };

  /* ---------- trend, season and rest ---------- */

  PLOTS["series-parts"] = async (at) => {
    const data = await read("series-parts");
    const { months, parts } = data;
    const whole = [months[0], months.at(-1)];
    const close = [months.at(-121), months.at(-1)];
    let view = whole;
    let cursor = months.length - 40;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "The sum in the month at the cursor", columns: [data.unit],
      rows: Object.assign(parts.map(({ name, colour }) => ({ name, colour })), { heading: "Part" }),
    });
    const plot = new Plot(at.stage, {
      label: "Carbon dioxide at Mauna Loa, and its three parts: trend, season and what is left",
      stretch: true,
      height: (width) => (width < 520 ? 620 : clamp(innerHeight * 0.86, 600, 780)),
      draw(plot) {
        const left = plot.narrow ? 44 : 60;
        const each = (plot.height - 30 - 4 * 28) / 4;
        const [a, b] = view.map((day) => months.indexOf(day));
        parts.forEach(({ name, colour, values, ylim }, i) => {
          const seen = values.subarray(a, b + 1).filter((v) => v === v);
          const room = [Math.min(...seen), Math.max(...seen)];
          const more = 0.06 * (room[1] - room[0]);
          const y = view === whole ? ylim : [room[0] - more, room[1] + more];
          const panel = plot.panel(`part${i}`, { left, top: 24 + i * (each + 28), width: plot.width - left - 14, height: each },
            axis({ from: view[0], to: view[1], kind: "time" }), axis({ from: y[0], to: y[1], label: data.unit }), { apartY: 34 });
          panel.grid();
          panel.clip(() => panel.line(months, values, { colour: onGround(colour, at.stage), width: 1.8 }));
          panel.frame({ box: false, x: i === 3 });
          plot.write(name, left, panel.top - 21, { colour: "ink", weight: 650 });
        });
      },
      over(plot) {
        parts.forEach(({ name, colour, values }, i) => {
          const panel = plot.panels[`part${i}`];
          const v = values[cursor];
          panel.cross(months[cursor]);
          if (v === v) panel.points([months[cursor]], [v], { fill: onGround(colour, at.stage), edge: plot.colour("ground"), size: 5, width: 2 });
          fill(name, [v === v ? (i < 2 ? v.toFixed(2) : signed(v, 2)) : "no value"]);
        });
        const [all, trend, season, rest] = parts.map(({ values }) => values[cursor]);
        show(`${all.toFixed(1)} ppm`, trend === trend ? `in ${monthOf(months[cursor])}. The trend gives ${trend.toFixed(1)}, the season ${signed(season, 1)} and the rest ${signed(rest, 1)}.` : `in ${monthOf(months[cursor])}. The trend needs six months on each side, so the first and the last half year have none.`);
      },
      point: (_, x) => { cursor = nearestIn(months, x); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, months.indexOf(view[0]), months.length - 1);
      },
    });
    const home = element("div");
    choice(home, "How much of the record to show", [["whole", "Whole record"], ["close", "Last ten years"]], "whole", (chosen) => {
      view = chosen === "whole" ? whole : close;
      cursor = Math.max(cursor, months.indexOf(view[0]));
      plot.redraw();
    });
    at.controls.prepend(home);
  };

  /* ---------- lagged correlation ---------- */

  PLOTS["lagged-correlation"] = async (at) => {
    const data = await read("lagged-correlation");
    const { lags, r, chance, months, names } = data;
    const best = r.reduce((b, v, i) => (Math.abs(v) > Math.abs(r[b]) ? i : b), 0);
    const from = months.findIndex((day) => day >= 9131); // 1995, so that single events can be seen
    const colours = ["#f47230", BLUE];
    let cursor = best;
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Correlation of El Niño with the tropical North Atlantic by lag, and the two series laid over each other at that lag",
      stretch: true,
      height: (width) => (width < 520 ? 520 : clamp(innerHeight * 0.8, 540, 700)),
      draw(plot) {
        const left = plot.narrow ? 46 : 64;
        const width = plot.width - left - 14;
        const tall = (plot.height - 112) * 0.54;
        const above = plot.panel("above", { left, top: 10, width, height: tall },
          axis({ from: lags[0], to: lags.at(-1), label: plot.narrow ? "Lag [months]" : `← ${names[1]} first      Lag [months]      ${names[0]} first →` }), axis({ from: data.ylim[0], to: data.ylim[1], label: "Correlation" }));
        above.band([lags[0], lags.at(-1)], [-chance, -chance], [chance, chance], { colour: plot.colour("shade") });
        above.grid();
        above.line([lags[0], lags.at(-1)], [0, 0], { colour: plot.colour("ink"), width: 1.2 });
        above.line([0, 0], data.ylim, { colour: plot.colour("ink"), width: 1.2 });
        above.line(lags, r, { colour: onGround(BLUE, at.stage), width: 2.6 });
        above.points([lags[best]], [r[best]], { fill: onGround(BLUE, at.stage), size: 4 });
        above.frame({ box: false });
        const below = plot.panel("below", { left, top: 10 + tall + 74, width, height: plot.height - tall - 114 },
          axis({ from: months[from], to: months.at(-1), kind: "time" }), axis({ from: -3.4, to: 3.4, label: plot.narrow ? "Standard dev." : "Standard deviations" }));
        below.grid();
        below.frame({ box: false });
        plot.write(names[0], left, below.top - 21, { colour: onGround(colours[0], at.stage), weight: 700 });
        plot.write(`${names[1]}, moved`, left + 70, below.top - 21, { colour: onGround(colours[1], at.stage), weight: 700 });
      },
      over(plot) {
        const { above, below } = plot.panels;
        const lag = lags[cursor];
        above.cross(lag);
        above.points([lag], [r[cursor]], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 6.5, width: 2 });
        below.clip(() => data.series.forEach((values, k) => {
          // the second series moves back by the lag, so that what belongs together stands together
          const shift = k ? lag : 0;
          const y = months.map((_, i) => values[i + shift] ?? NaN);
          below.line(months.slice(from), y.slice(from), { colour: onGround(colours[k], at.stage), width: k ? 1.8 : 2.2 });
        }));
        const word = lag === 0 ? "with both in the same month" : lag > 0 ? `with ${names[0]} ${lag} ${lag === 1 ? "month" : "months"} earlier` : `with the ${names[1]} ${-lag} ${lag === -1 ? "month" : "months"} earlier`;
        show(`r = ${minus(r[cursor].toFixed(2))}`, `${word}. ${Math.abs(r[cursor]) > chance ? "More than two unrelated series would give." : "Two unrelated series could give this too."}`);
      },
      point: (panel, x) => { if (panel.name === "above") cursor = clamp(Math.round(x) - lags[0], 0, lags.length - 1); set(lags[cursor]); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, lags.length - 1);
        set(lags[cursor]);
      },
    });
    const set = dial(at.controls, { name: `Move the ${names[1]} by`, low: lags[0], high: lags.at(-1), step: 1, value: lags[cursor], print: (v) => minus(`${v} months`), change(v) { cursor = v - lags[0]; plot.redrawOver(); } });
  };

  /* ---------- EOF ---------- */

  PLOTS.eof = async (at) => {
    const [data, world] = await Promise.all([read("eof"), read("land")]);
    const base = field(data.pattern, data.lon, data.lat, { kernel: "nearest" });
    const scale = colourScale(data.scale);
    const top = Math.max(...data.strength.map(Math.abs));
    const wider = colourScale({ ...data.scale, low: -3, high: 3 });
    let cursor = data.strength.indexOf(Math.max(...data.strength));
    let timed = false;
    let map = base;
    const spot = { x: 230, y: 0 };
    const show = readout(at.read);
    const east = (v) => (v === 180 ? "180°" : longitude(turn(v)));
    const where = () => `${Math.round(spot.y) ? latitude(Math.round(spot.y)) : "the equator,"} ${east(Math.round(spot.x))}`;
    const make = () => {
      map = timed ? field(Object.assign(data.pattern.map((v) => v * data.strength[cursor]), { shape: data.pattern.shape }), data.lon, data.lat, { kernel: "nearest" }) : base;
    };
    const boxes = (width) => {
      const [left, right] = width < 520 ? [44, 12] : [60, 14];
      const wide = width - left - right;
      const tall = (wide * 61) / 171;
      return { left, wide, tall, height: 10 + tall + 86 + (width < 520 ? 150 : 210) + 32 };
    };
    const plot = new Plot(at.stage, {
      label: "The leading pattern of sea surface temperature in the tropical Pacific, and its strength each month",
      height: (width) => boxes(width).height,
      draw(plot) {
        const { left, wide, tall } = boxes(plot.width);
        const panel = plot.panel("map", { left, top: 10, width: wide, height: tall },
          axis({ from: 119.5, to: 290.5, ticks: [120, 150, 180, 210, 240, 270], minors: Array.from({ length: 17 }, (_, i) => 130 + 10 * i), format: east }), axis({ from: -30.5, to: 30.5, ticks: [-30, -15, 0, 15, 30], minors: [-20, -10, 10, 20], format: (v) => (v ? latitude(v) : "0°") }));
        panel.fill("#e9e9e9");
        paint(panel, map, timed ? wider : scale);
        land(panel, world.rings, [0, 360]);
        panel.grid({ over: true });
        panel.frame();
        this.bar = colourBar(plot, timed ? wider : scale, { left, top: panel.bottom + 38, width: Math.min(wide, 440), height: 11 });
        const below = plot.panel("below", { left, top: panel.bottom + 96, width: wide, height: plot.height - panel.bottom - 128 },
          axis({ from: data.months[0], to: data.months.at(-1), kind: "time" }), axis({ from: -top * 1.05, to: top * 1.05, label: plot.narrow ? "Strength [std]" : data.label }), { apartY: 28 });
        below.grid();
        departures(below, data.months, data.strength, data.threshold);
        below.frame({ box: false });
      },
      over(plot) {
        const { map: panel, below } = plot.panels;
        const v = map.at(spot.x, spot.y);
        panel.cross(spot.x, spot.y, { over: true });
        panel.ring(spot.x, spot.y);
        markBar(plot, this.bar, v);
        below.cross(data.months[cursor]);
        below.points([data.months[cursor]], [data.strength[cursor]], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5, width: 2 });
        const strong = `${signed(data.strength[cursor], 1)} standard deviations in ${monthOf(data.months[cursor])}`;
        show(v === v ? `${signed(v, 2)} °C` : "Land", timed ? `is this pattern's part at ${where()}: it stood at ${strong}` : `per standard deviation of its strength, at ${where()}. The strength was ${strong}.`);
      },
      point(panel, x, y) {
        if (panel.name === "map") return void Object.assign(spot, { x, y });
        cursor = nearestIn(data.months, x);
        if (timed) make(), plot.redraw();
      },
      step(dx, dy) {
        spot.y = clamp(spot.y + 2 * dy, -30, 30);
        cursor = clamp(cursor + dx, 0, data.months.length - 1);
        if (timed) make(), plot.redraw();
      },
    });
    choice(at.controls, "What the map shows", [["pattern", "The pattern"], ["month", "Its part in one month"]], "pattern", (chosen) => {
      timed = chosen === "month";
      make();
      plot.redraw();
    });
  };

  /* ---------- regression map ---------- */

  PLOTS["regression-map"] = async (at) => {
    const [data, world] = await Promise.all([read("regression-map"), read("land")]);
    const scale = colourScale(data.scale);
    const slope = field(data.slope, data.lon, data.lat, { kernel: "nearest" });
    const { boxes, turning } = spinning(at, { centre: 200, coarse: 0.6 });
    let rate = 3; // 10 %, as in the standard
    const cursor = { x: -150, y: 40 };
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "How much the sea surface warms per degree of the Niño 3.4 box in winter, with dots where the link passes the test",
      height: (width) => boxes(width).height,
      draw(plot) {
        const { globe: box, bar } = boxes(plot.width);
        const globe = (plot.panels.globe = new Globe(plot, "globe", box, EE, turning.centre));
        globe.fill("#e9e9e9");
        globe.clip((ctx) => {
          globe.cells(slope, scale, turning.detail);
          ctx.fillStyle = INK;
          const size = plot.narrow ? 0.6 : 1;
          for (let i = 0; i < data.passes.length; i++) {
            if (data.passes[i] > rate) continue;
            const [px, py] = globe.to(slope.across(i % slope.nx), slope.up(Math.floor(i / slope.nx)));
            ctx.fillRect(px - size, py - size, 2 * size, 2 * size);
          }
        });
        globe.coast(world.rings);
        globe.grid();
        globe.frame();
        this.bar = colourBar(plot, scale, bar);
      },
      over(plot) {
        plot.panels.globe.ring(cursor.x, cursor.y);
        const lon = (cursor.x + 360) % 360;
        const v = slope.at(lon, cursor.y);
        const k = clamp(Math.round(slope.row(cursor.y)), 0, slope.ny - 1) * slope.nx + (Math.round(slope.column(lon)) % slope.nx);
        markBar(plot, this.bar, v);
        show(v === v ? `${signed(v, 2)} °C` : "No sea here", v === v ? `per °C in the Niño 3.4 box, at ${place(cursor.x, cursor.y)}. ${data.passes[k] <= rate ? "This cell passes the test" : "This could be chance"}. ${data.count[rate].toLocaleString("en")} cells pass.` : `at ${place(cursor.x, cursor.y)}`);
      },
      point: (_, x, y) => x === x && !turning.moving && Object.assign(cursor, { x, y }),
      drag: (_, moved) => turning.drag(moved),
      release: () => turning.release(),
      step(dx, dy) {
        cursor.x = turn(cursor.x + 2 * dx);
        cursor.y = clamp(cursor.y + 2 * dy, -88, 88);
      },
    });
    turning.start(plot);
    dial(at.controls, {
      name: "False alarms allowed", low: 0, high: data.rates.length - 1, step: 1, value: rate,
      print: (i) => `${Math.round(100 * data.rates[i])} %`,
      change(i) {
        rate = i;
        plot.redraw();
      },
    });
  };

  /* ---------- polar map ---------- */

  PLOTS["polar-map"] = async (at) => {
    const [data, world] = await Promise.all([read("polar-map"), read("land")]);
    const scale = colourScale(data.scale);
    const { ice } = data;
    const [ny, nx] = ice.shape;
    const cells = field(ice, data.lon, data.lat, { kernel: "nearest" });
    // for the line: no ice counts as zero, and the first meridian comes again at the end
    const closed = new Float32Array(ny * (nx + 1));
    for (let j = 0; j < ny; j++) for (let i = 0; i <= nx; i++) closed[j * (nx + 1) + i] = ice[j * nx + (i % nx)] || 0;
    closed.shape = [ny, nx + 1];
    const round = field(closed, [data.lon[0], data.lon[0] + 360], data.lat, { kernel: "linear" });
    const view = polar(data.south);
    let edge = data.edge;
    let line = contours(round, [edge], 1)[0];
    const cursor = { x: 170, y: 84 };
    const show = readout(at.read);
    const boxes = (width) => {
      const narrow = width < 520;
      const size = Math.min(width - (narrow ? 4 : 100), clamp(innerHeight * 0.84, 460, 760));
      return { globe: { left: 2, top: 4, width: size }, bar: narrow ? { left: 20, top: size + 22, width: size - 40, height: 11 } : { left: size + 24, top: 4 + size * 0.1, width: 13, height: size * 0.8 }, height: size + (narrow ? 72 : 10) };
    };
    const plot = new Plot(at.stage, {
      label: "Arctic sea ice from above the pole, with a line at the ice edge",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        const globe = (plot.panels.globe = new Globe(plot, "globe", size.globe, view, data.centre));
        globe.fill("#16344f");
        globe.clip(() => globe.cells(cells, scale));
        globe.trace(round, line, { colour: "#f9b13c", width: 2.2 });
        globe.coast(world.rings);
        globe.grid();
        globe.frame();
        this.bar = colourBar(plot, scale, size.bar);
      },
      over(plot) {
        plot.panels.globe.ring(cursor.x, cursor.y);
        const v = cells.at((cursor.x + 360) % 360, cursor.y);
        markBar(plot, this.bar, v);
        const area = data.area[data.edges.indexOf(edge)];
        show(v === v ? `${v.toFixed(0)} % ice` : "No ice", `at ${place(cursor.x, cursor.y)}. Places with at least ${edge} % ice add up to ${area.toFixed(1)} million km².`);
      },
      point: (_, x, y) => x === x && Object.assign(cursor, { x, y }),
      step(dx, dy) {
        cursor.x = turn(cursor.x + 2 * dx);
        cursor.y = clamp(cursor.y + dy, data.south + 1, 89);
      },
    });
    dial(at.controls, {
      name: "Call it ice where it covers at least", low: data.edges[0], high: data.edges.at(-1), step: 5, value: edge, print: (v) => `${v} %`,
      change(v) {
        edge = v;
        line = contours(round, [edge], 1)[0];
        plot.redraw();
      },
    });
  };

  /* ---------- wind rose ---------- */

  PLOTS["wind-rose"] = async (at) => {
    const data = await read("wind-rose");
    const names = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split(" ");
    const words = "north, north-north-east, north-east, east-north-east, east, east-south-east, south-east, south-south-east, south, south-south-west, south-west, west-south-west, west, west-north-west, north-west, north-north-west".split(", ");
    const top = Math.max(...Object.values(data.seasons).map((one) => one.top));
    let season = "Whole year";
    let sector = 8;
    const show = readout(at.read);
    choice(at.controls, "Which part of the year", Object.keys(data.seasons).map((name) => [name, name]), season, (chosen) => {
      season = chosen;
      plot.redraw();
    });
    const fill = seriesTable(at.controls, {
      caption: `How often each speed [${data.unit}] comes from the direction at the cursor`, columns: ["Share of all hours"],
      rows: Object.assign(data.classes.map((name, i) => ({ name, colour: data.colours[i], mark: "patch" })), { heading: "Speed" }),
    });
    const plot = new Plot(at.stage, {
      label: "How often the wind blows from each of 16 directions, by speed",
      height: (width) => Math.min(width, clamp(innerHeight * 0.82, 460, 700)),
      draw(plot) {
        const { ctx } = plot;
        const size = plot.height;
        const middle = [Math.min(plot.width / 2, size / 2 + 20), size / 2];
        const out = size / 2 - 34;
        const r = (share) => (out * (share + 0.12 * top)) / (1.12 * top); // calms get the hole in the middle
        this.rose = { middle, out, r };
        const unit = axis({ from: -1, to: 1 });
        plot.panel("rose", { left: middle[0] - out, top: middle[1] - out, width: 2 * out, height: 2 * out }, unit, unit);
        const spoke = (deg, radius) => [middle[0] + radius * Math.sin((deg * Math.PI) / 180), middle[1] - radius * Math.cos((deg * Math.PI) / 180)];
        for (let share = 2.5; share <= top; share += 2.5) {
          ctx.beginPath();
          ctx.arc(...middle, r(share), 0, 7);
          ctx.strokeStyle = plot.colour(share % 5 ? "faint" : "grid");
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        for (let deg = 0; deg < 360; deg += 22.5) {
          ctx.beginPath();
          ctx.moveTo(...spoke(deg + 11.25, r(0)));
          ctx.lineTo(...spoke(deg + 11.25, out));
          ctx.strokeStyle = plot.colour("faint");
          ctx.stroke();
          if (deg % 45) continue;
          ctx.beginPath();
          ctx.moveTo(...spoke(deg, r(0)));
          ctx.lineTo(...spoke(deg, out));
          ctx.strokeStyle = plot.colour("grid");
          ctx.stroke();
          plot.write(names[deg / 22.5], ...spoke(deg, out + 18), { align: "center", middle: true, colour: "ink", weight: 600 });
        }
        const bottom = new Array(16).fill(0);
        data.seasons[season].share.forEach((shares, c) => {
          shares.forEach((share, i) => {
            wedge(ctx, middle, r(bottom[i]), r(bottom[i] + share), i);
            ctx.fillStyle = data.colours[c];
            ctx.fill();
            // the darkest class would vanish on a dark page
            ctx.strokeStyle = plot.colour("soft");
            ctx.lineWidth = 0.6;
            if (share) ctx.stroke();
            bottom[i] += share;
          });
        });
        this.total = bottom;
        for (let share = plot.narrow ? 10 : 5; share <= top; share += plot.narrow ? 10 : 5) plot.write(`${share} %`, ...spoke(292, r(share)), { align: "center", middle: true, halo: plot.colour("ground") });
        const { calm } = data.seasons[season];
        plot.write(`${calm} %`, middle[0], middle[1] - 8, { align: "center", middle: true, colour: "ink", weight: 650 });
        plot.write("calm", middle[0], middle[1] + 8, { align: "center", middle: true });
      },
      over(plot) {
        const { middle, r } = this.rose;
        wedge(plot.ctx, middle, r(0), r(this.total[sector]) + 3, sector);
        Object.assign(plot.ctx, { strokeStyle: plot.colour("hot"), lineWidth: 3 });
        plot.ctx.stroke();
        data.classes.forEach((name, c) => fill(name, [`${data.seasons[season].share[c][sector].toFixed(1)} %`]));
        show(`${this.total[sector].toFixed(1)} %`, `of the hours, the wind comes from the ${words[sector]}. ${season === "Whole year" ? "All of 2019" : `${season} 2019`}, ${data.seasons[season].hours.toLocaleString("en")} hours.`);
      },
      point: (_, x, y) => { sector = Math.round(((Math.atan2(x, y) / Math.PI) * 8 + 16) % 16) % 16; },
      step: (dx, dy) => { sector = (sector + dx - dy + 160) % 16; },
    });
    /** One bar of the rose: nine tenths of a sector wide. */
    function wedge(ctx, middle, inner, outer, i) {
      const [a, b] = [-0.45, 0.45].map((s) => ((i + s) * Math.PI) / 8 - Math.PI / 2);
      ctx.beginPath();
      ctx.arc(...middle, outer, a, b);
      ctx.arc(...middle, inner, b, a, true);
      ctx.closePath();
    }
  };

  /* ---------- skew-T sounding ---------- */

  PLOTS.sounding = async (at) => {
    const data = await read("sounding");
    const { pressure, temperature, dew_point: dew } = data;
    let which = data.usual;
    let cursor = pressure.findIndex((p) => p <= 500);
    const show = readout(at.read);
    const tones = { air: "#c0392b", dew: BLUE };
    const plot = new Plot(at.stage, {
      label: "Skew-T diagram of the air over Midland: temperature, dew point and a lifted parcel",
      stretch: true,
      height: (width) => (width < 520 ? 480 : clamp(innerHeight * 0.9, 600, 800)),
      draw(plot) {
        const left = plot.narrow ? 46 : 64;
        const right = plot.narrow ? 34 : 60;
        const width = plot.width - left - right;
        const panel = plot.panel("main", { left, top: 10, width, height: plot.height - 62 },
          axis({ from: data.xlim[0], to: data.xlim[1], label: "Temperature [°C]" }),
          axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", ticks: [100, 200, 300, 400, 500, 600, 700, 800, 900], minors: [150, 250, 350, 450, 550, 650, 750, 850], format: String, label: "Pressure [hPa]" }), { apartX: 40 });
        const { ctx } = plot;
        // lines of equal temperature lean to the right by 45°, or a little less on a narrow panel
        const lean = Math.min(panel.height, 1.22 * panel.width);
        const to = (t, p) => [panel.px(t) + ((panel.bottom - panel.py(p)) / panel.height) * lean, panel.py(p)];
        this.to = to;
        const trace = (t, p, look) => {
          ctx.save();
          ctx.beginPath();
          t.forEach((v, i) => ctx[i ? "lineTo" : "moveTo"](...to(v, p[i])));
          ctx.setLineDash(look.dash ?? []);
          Object.assign(ctx, { strokeStyle: look.colour, lineWidth: look.width, lineJoin: "round", globalAlpha: look.alpha ?? 1 });
          ctx.stroke();
          ctx.restore();
        };
        const { major, minor } = panel.marks()[1];
        panel.clip(() => {
          for (const [levels, tone] of [[minor, "faint"], [major, "grid"]]) for (const p of levels) (ctx.fillStyle = plot.colour(tone)), ctx.fillRect(panel.left, Math.round(panel.py(p)), panel.width, 1);
          for (let t = -120; t <= 50; t += 5) trace([t, t], data.ylim, { colour: plot.colour(t % 10 ? "faint" : "grid"), width: 1 });
          data.guides.forEach((lines, k) => lines.forEach((flat) => {
            const [t, p] = [0, 1].map((o) => flat.filter((_, i) => i % 2 === o));
            trace(t, p, { colour: ["#d9a08f", "#8fb8a0", "#9fb3cc"][k], width: 1, alpha: 0.8, dash: k === 2 ? [2, 4] : [] });
          }));
          const { parcel, base, base_t } = data.parcels[which];
          // where the lifted air is warmer than the air around it
          ctx.beginPath();
          for (let i = 1; i < pressure.length; i++) {
            const gap = [i - 1, i].map((k) => parcel[k] - temperature[k]);
            if (gap[0] <= 0 && gap[1] <= 0) continue;
            const cut = gap[0] * gap[1] < 0 ? gap[0] / (gap[0] - gap[1]) : null;
            const between = (v, s) => v[i - 1] + s * (v[i] - v[i - 1]);
            const lifted = (s) => [between(parcel, s), between(pressure, s)];
            const around = (s) => [between(temperature, s), between(pressure, s)];
            const [s0, s1] = cut === null ? [0, 1] : gap[0] > 0 ? [0, cut] : [cut, 1];
            ctx.moveTo(...to(...lifted(s0)));
            for (const point of [lifted(s1), around(s1), around(s0)]) ctx.lineTo(...to(...point));
            ctx.closePath();
          }
          Object.assign(ctx, { fillStyle: "#f0a184", globalAlpha: 0.55 });
          ctx.fill();
          ctx.globalAlpha = 1;
          trace(dew, pressure, { colour: onGround(tones.dew, at.stage), width: 2.6 });
          trace(temperature, pressure, { colour: onGround(tones.air, at.stage), width: 2.6 });
          trace(parcel, pressure, { colour: plot.colour("ink"), width: 2, dash: [7, 5] });
          const [bx, by] = to(base_t, base);
          ctx.beginPath();
          ctx.arc(bx, by, 4.5, 0, 7);
          ctx.fillStyle = plot.colour("ink");
          ctx.fill();
          plot.write("cloud base", bx - 11, by, { align: "right", middle: true, colour: "ink", weight: 600, halo: plot.colour("ground") });
        });
        panel.frame();
        for (const i of data.barbs) barb(ctx, panel.right + (plot.narrow ? 18 : 30), panel.py(pressure[i]), data.speed[i], data.from[i], plot.colour("ink"), plot.narrow ? 17 : 22);
      },
      over(plot) {
        const { main } = plot.panels;
        const { ctx } = plot;
        const p = pressure[cursor];
        const { parcel, cape, cin, base } = data.parcels[which];
        const hold = Math.round(Math.abs(cin));
        ctx.fillStyle = plot.colour("ink");
        ctx.fillRect(main.left, main.py(p) - 0.5, main.width, 1);
        main.clip(() => [[dew, onGround(tones.dew, at.stage)], [temperature, onGround(tones.air, at.stage)], [parcel, plot.colour("ink")]].forEach(([line, colour]) => {
          const [px, py] = this.to(line[cursor], p);
          ctx.beginPath();
          ctx.arc(px, py, 5.5, 0, 7);
          Object.assign(ctx, { fillStyle: colour, strokeStyle: plot.colour("ground"), lineWidth: 2 });
          ctx.fill();
          ctx.stroke();
        }));
        const gap = parcel[cursor] - temperature[cursor];
        fill("Temperature", [`${minus(temperature[cursor].toFixed(1))} °C`]);
        fill("Dew point", [`${minus(dew[cursor].toFixed(1))} °C`]);
        fill("Lifted parcel", [`${minus(parcel[cursor].toFixed(1))} °C`]);
        show(`${cape.toLocaleString("en")} J/kg`, `of energy for rising (CAPE)${hold ? `, after a push of ${hold} J/kg` : ""}. Clouds begin at ${base.toFixed(0)} hPa. At ${p.toFixed(0)} hPa, lifted air is ${Math.abs(gap).toFixed(1)} °C ${gap > 0 ? "warmer" : "colder"} than its surroundings, and the wind is ${data.speed[cursor].toFixed(0)} m/s from ${data.from[cursor].toFixed(0)}°.`);
      },
      point: (_, x, p) => { cursor = nearestIn(pressure, p); },
      step(dx, dy) {
        if (!dy) return false;
        cursor = clamp(cursor + dy, 0, pressure.length - 1);
      },
    });
    dial(at.controls, {
      name: "Air at the ground", low: 0, high: data.parcels.length - 1, step: 1, value: which,
      print: (i) => `${data.parcels[i].ground.toFixed(1)} °C${i === data.usual ? ", as measured" : ""}`,
      change(i) {
        which = i;
        plot.redraw();
      },
    });
    const fill = seriesTable(at.controls, {
      caption: "At the height of the cursor", columns: ["Value"],
      rows: Object.assign([{ name: "Temperature", colour: tones.air }, { name: "Dew point", colour: tones.dew }, { name: "Lifted parcel", colour: "#191919", mark: "dash" }], { heading: "Line" }),
    });
  };

  /** A wind barb: the staff points to where the wind comes from. Half a feather is 5 knots, a
      whole one 10, a flag 50; a ring is calm. */
  function barb(ctx, x, y, speed, from, colour, length) {
    let knots = Math.round((speed * 1.94384) / 5) * 5;
    ctx.save();
    ctx.translate(x, y);
    Object.assign(ctx, { strokeStyle: colour, fillStyle: colour, lineWidth: 1.2 });
    ctx.beginPath();
    if (!knots) {
      ctx.arc(0, 0, 3, 0, 7);
      ctx.stroke();
      return ctx.restore();
    }
    ctx.rotate((from * Math.PI) / 180);
    ctx.moveTo(0, 0);
    ctx.lineTo(0, -length);
    ctx.stroke();
    let at = -length;
    const gap = length / 6.5;
    for (; knots >= 50; knots -= 50, at += 1.6 * gap) {
      ctx.beginPath();
      ctx.moveTo(0, at);
      ctx.lineTo(length * 0.42, at - gap * 0.2);
      ctx.lineTo(0, at + 1.3 * gap);
      ctx.fill();
    }
    ctx.beginPath();
    for (; knots >= 10; knots -= 10, at += gap) ctx.moveTo(0, at), ctx.lineTo(length * 0.42, at - gap);
    if (knots >= 5) {
      if (at === -length) at += gap; // a single half feather stands a little below the tip
      ctx.moveTo(0, at);
      ctx.lineTo(length * 0.21, at - gap / 2);
    }
    ctx.stroke();
    ctx.restore();
  }
}
