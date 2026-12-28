/* Fields in space and time. */
"use strict";

{
  const {
    INK, clamp, axis, longitude, latitude, date, minus, field, paint, contours, drawContours, colourScale,
    stepScale, colourBar, markBar, Plot, element, dial, choice, seriesTable, readout, onGround, read,
    mapBox, mapAxes, place, pairBox, cellOf, walker, small, COLOURS,
  } = { ...Geo, ...Common };

  /* ---------- Hovmöller diagram ---------- */

  PLOTS.hovmoller = async (at) => {
    const data = await read("hovmoller");
    const scale = colourScale(data.scale);
    const [first, last] = data.days;
    const map = field(data.field, data.lon, data.days, { kernel: "linear" });
    const show = readout(at.read);
    const cursor = { x: -62.5, y: Date.UTC(2017, 7, 25) / 86400000 };
    const { line } = data;
    // the two ends of the reference line
    const ends = [
      { x: line.lon, y: line.start },
      { x: line.lon + (line.speed * line.days) / line.km_per_degree, y: line.start + line.days },
    ];
    const speed = () => ((ends[1].x - ends[0].x) * line.km_per_degree) / (ends[1].y - ends[0].y);
    const words = (v) => `${Math.abs(v).toFixed(1)} km/day ${v < 0 ? "west" : "east"}`;
    const most = 0.6; // both cross-sections share this range   [m]
    let bar;
    let set;

    const boxes = (width) => {
      const narrow = width < 520;
      const [left, side, gap, low] = narrow ? [40, 62, 10, 84] : [50, 132, 16, 118];
      const height = narrow ? 370 : clamp(innerHeight * 0.62, 400, 560);
      const main = { left, top: 26, width: width - left - side - gap - 8, height };
      return {
        main,
        side: { left: main.left + main.width + gap, top: 26, width: side, height },
        below: { left, top: 26 + height + gap, width: main.width, height: low },
        height: 26 + height + gap + low + 34 + 58,
      };
    };

    const plot = new Plot(at.stage, {
      label: "Sea level anomaly along 34 degrees north, with time running downwards through 2017",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        const x = axis({ from: data.lon[0], to: data.lon[1], ticks: [-64, -62, -60, -58, -56], minors: Array.from({ length: 21 }, (_, i) => -65 + i / 2), format: (v) => longitude(v) });
        const y = axis({ from: last, to: first, kind: "time" });
        const value = (label) => axis({ from: -most, to: most, ticks: plot.narrow ? [-0.5, 0.5] : [-0.5, 0, 0.5], minors: [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4], format: (v) => minus(String(v)), label });
        const main = plot.panel("main", size.main, x, y, { apartY: 60 });
        paint(main, map, scale);
        main.grid({ over: true });
        main.frame({ x: false });
        const side = plot.panel("side", size.side, value(), y, { apartY: 60 });
        side.grid();
        side.frame({ y: false });
        const below = plot.panel("below", size.below, x, value());
        below.grid();
        below.frame();
        bar = colourBar(plot, scale, { left: size.below.left, top: size.below.top + size.below.height + 40, width: size.below.width, height: 11 });
      },
      over(plot) {
        const { main, side, below } = plot.panels;
        const { ctx } = plot;
        const value = map.at(cursor.x, cursor.y);
        // the cross-sections, filled from zero in the colours of the map
        for (let p = 0; p < side.height; p++) {
          const v = map.at(cursor.x, side.y.value(1 - (p + 0.5) / side.height));
          ctx.fillStyle = scale.colour(v);
          ctx.fillRect(Math.min(side.px(0), side.px(v)), side.top + p, Math.abs(side.px(v) - side.px(0)), 1.2);
        }
        for (let p = 0; p < below.width; p++) {
          const v = map.at(below.x.value((p + 0.5) / below.width), cursor.y);
          ctx.fillStyle = scale.colour(v);
          ctx.fillRect(below.left + p, Math.min(below.py(0), below.py(v)), 1.2, Math.abs(below.py(v) - below.py(0)));
        }
        const days = Array.from({ length: last - first + 1 }, (_, i) => first + i);
        const places = Array.from({ length: map.nx }, (_, i) => data.lon[0] + (i * (data.lon[1] - data.lon[0])) / (map.nx - 1));
        const ink = { colour: plot.colour("ink"), width: 1.5 };
        side.line(days.map((d) => map.at(cursor.x, d)), days, ink);
        below.line(places, places.map((x) => map.at(x, cursor.y)), ink);
        side.cross(0);
        below.cross(null, 0);
        side.cross(null, cursor.y);
        below.cross(cursor.x);
        plot.write(longitude(cursor.x, 1), side.left + side.width / 2, 4, { align: "center", colour: "ink", weight: 600 });
        plot.write(date(cursor.y), below.left + 8, below.top + 6, { colour: "ink", weight: 600, halo: plot.colour("ground") });

        main.cross(cursor.x, cursor.y, { over: true });
        // the reference line and its grips
        main.clip(() => {
          for (const [colour, width] of [["rgba(255,255,255,.85)", 6], [INK, 2.6]]) main.line(ends.map((e) => e.x), ends.map((e) => e.y), { colour, width });
        });
        for (const e of [...ends, middle()]) main.points([e.x], [e.y], { fill: "#f9b13c", edge: INK, size: 7, width: 2 });
        const right = Math.max(ends[0].x, ends[1].x) < -57.5;
        const top = ends[0].y < ends[1].y ? ends[0] : ends[1];
        plot.write(words(speed()), main.px(top.x) + (right ? 14 : -14), main.py(top.y) - 22, { align: right ? "left" : "right", colour: INK, weight: 650, halo: "rgba(255,255,255,.85)" });
        markBar(plot, bar, value);
        show(minus(`${value > 0 ? "+" : ""}${value.toFixed(2)} m`), `${date(cursor.y)}, at ${longitude(cursor.x, 1)}`);
      },
      handles: (plot) => {
        const { main } = plot.panels;
        const grip = (e, move) => ({ panel: "main", px: main.px(e.x), py: main.py(e.y), move });
        return [
          grip(ends[0], (x, y) => pull(0, x, y)),
          grip(ends[1], (x, y) => pull(1, x, y)),
          grip(middle(), (x, y) => {
            const m = middle();
            const dx = clamp(x - m.x, data.lon[0] - Math.min(ends[0].x, ends[1].x), data.lon[1] - Math.max(ends[0].x, ends[1].x));
            const dy = clamp(y - m.y, first - ends[0].y, last - ends[1].y);
            for (const e of ends) (e.x += dx), (e.y += dy);
          }),
        ];
      },
      point(panel, x, y) {
        if (panel.name !== "side") cursor.x = x;
        if (panel.name !== "below") cursor.y = clamp(Math.round(y), first, last);
      },
      step: (dx, dy) => {
        cursor.x = clamp(cursor.x + dx / 10, ...data.lon);
        cursor.y = clamp(cursor.y - dy, first, last);
      },
    });
    const middle = () => ({ x: (ends[0].x + ends[1].x) / 2, y: (ends[0].y + ends[1].y) / 2 });
    /** Move one end, and keep the upper end at least five days before the lower one. */
    function pull(which, x, y) {
      ends[which].x = x;
      ends[which].y = which ? Math.max(y, ends[0].y + 5) : Math.min(y, ends[1].y - 5);
      set(speed());
    }
    set = dial(at.controls, {
      name: "Speed of the reference line", low: -15, high: 15, step: 0.5, value: line.speed, print: words,
      change(v) {
        // turn the line about its middle, and shorten it where it would leave the map
        const m = middle();
        const room = Math.min(m.x - data.lon[0], data.lon[1] - m.x);
        const half = Math.min(30, m.y - first, last - m.y, v ? (room * line.km_per_degree) / Math.abs(v) : 30);
        ends.forEach((e, i) => {
          const days = i ? half : -half;
          e.y = m.y + days;
          e.x = m.x + (v * days) / line.km_per_degree;
        });
        plot.redrawOver();
      },
    });
  };

  /* ---------- space-time score ---------- */

  PLOTS["space-time-score"] = async (at) => {
    const data = await read("space-time-score");
    const options = { kernel: "linear", log: true };
    const place = [data.wavelength, data.period];
    const power = field(data.power, ...place, options);
    const greys = stepScale({ ...data.power_steps, levels: data.power_steps.levels.map((v) => Math.log10(v)) });
    const shades = stepScale(data.score_steps, "Score");
    const maps = data.maps.map((one) => {
      const score = field(one.score, ...place, options);
      return { ...one, score, limit: contours(score, [0.5], 1)[0] };
    });
    const cursor = { x: 200, y: 20 };
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "The score at the cursor, and the shortest wavelength and period on each line, where the score is 0.5.",
      columns: ["Score here", "Shortest wave", "Shortest period"],
      rows: Object.assign(maps.map(({ name, colour }) => ({ name, colour })), { heading: "Satellites" }),
    });

    const boxes = (width) => {
      const narrow = width < 520;
      const [left, right, gap] = narrow ? [36, 8, 8] : [54, 10, 18];
      const wide = width - left - right;
      const top = { left, top: 8, width: wide, height: Math.round(wide * (narrow ? 0.72 : 0.5)) };
      const each = (wide - 2 * gap) / 3;
      const start = top.top + top.height + (narrow ? 88 : 80);
      const small = maps.map((_, i) => ({ left: left + i * (each + gap), top: start, width: each, height: Math.round(each * (narrow ? 1.7 : 1.15)) }));
      return { top, small, bar: { left, top: start + small[0].height + 52, width: wide, height: 11 }, height: start + small[0].height + 52 + 52 };
    };

    const plot = new Plot(at.stage, {
      label: "Which wavelengths and periods each set of satellites resolves, and the score behind each line",
      height: (width) => boxes(width).height,
      draw(plot) {
        const size = boxes(plot.width);
        const minors = [600, 500, 400, 300, 200, 100, 90, 80, 70, 60, 700, 800, 900];
        const x = axis({ from: data.xlim[0], to: data.xlim[1], kind: "log", ticks: [300, 100], minors, format: String, label: "Wavelength [km]" });
        const y = axis({ from: data.ylim[0], to: data.ylim[1], kind: "log", ticks: [20, 10, 5], minors: [40, 30, 20, 10, 9, 8, 7, 6, 5], format: String, label: "Period [days]" });
        const top = plot.panel("top", size.top, x, y);
        paint(top, power, greys);
        top.grid({ over: true });
        top.clip(() => {
          for (const { score, limit, colour } of maps) {
            drawContours(top, score, limit, { colour: "#fff", width: 6, alpha: 0.7 });
            drawContours(top, score, limit, { colour, width: 3.4 });
          }
          // each name at the left end of its line: above it, or below when another line is close
          let above = -99;
          for (const { score, limit, colour, name } of [...maps].reverse()) {
            const start = limit.flatMap(([a, b, c, d]) => [[a, b], [c, d]]).reduce((p, q) => (q[0] < p[0] ? q : p));
            const py = top.py(Math.exp(Math.log(data.period[0]) + (start[1] / (score.ny - 1)) * Math.log(data.period[1] / data.period[0])));
            plot.write(name, top.left + 10, py - above < 34 ? py + 9 : py - (plot.narrow ? 19 : 23), { colour, weight: 700, halo: "rgba(226,229,234,.85)" });
            above = py;
          }
        });
        top.frame();
        maps.forEach(({ name, score, limit, colour }, i) => {
          const panel = plot.panel(`map${i}`, size.small[i], x, i ? { ...y, label: "" } : y);
          paint(panel, score, shades);
          panel.grid({ over: true });
          panel.clip(() => drawContours(panel, score, limit, { width: 2.6 }));
          panel.frame({ y: i === 0 });
          // a long name takes two lines
          const words = plot.narrow ? name.replace("wide swath (SWOT)", "wide|swath").replace(" alt", "|alt").split("|") : [name];
          words.forEach((text, j) => plot.write(text, panel.left, panel.top - (plot.narrow ? 16 : 22) - 15 * (words.length - 1 - j), { colour: onGround(colour, at.stage), weight: 700 }));
        });
        const bar = colourBar(plot, shades, { ...size.bar, ticks: [0.1, 0.3, 0.5, 0.7, 0.9], format: (v) => v.toFixed(1) });
        plot.ctx.fillStyle = INK;
        plot.ctx.fillRect(bar.at(0.5) - 1.5, bar.top, 3, bar.height);
      },
      over(plot) {
        for (const panel of Object.values(plot.panels)) {
          panel.cross(cursor.x, cursor.y, { over: true });
          panel.ring(cursor.x, cursor.y, { size: 4 });
        }
        for (const { name, score, resolved } of maps) {
          const v = score.at(cursor.x, cursor.y);
          fill(name, [v < -4.9 ? "under −4.9" : minus(v.toFixed(2)), `${resolved[0].toFixed(0)} km`, `${resolved[1].toFixed(0)} days`]);
        }
        const right = maps.filter(({ score }) => score.at(cursor.x, cursor.y) >= 0.5).length;
        show(`${cursor.x.toFixed(0)} km, ${cursor.y.toFixed(cursor.y < 10 ? 1 : 0)} days`,
          `wavelength and period, resolved by ${right === 0 ? "none" : right === 3 ? "all" : right} of the three maps`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step(dx, dy) {
        cursor.x = clamp(cursor.x * 0.985 ** dx, data.xlim[1], data.xlim[0]);
        cursor.y = clamp(cursor.y * 0.985 ** dy, data.ylim[1], data.ylim[0]);
      },
    });
  };

  /* ---------- error map ---------- */

  PLOTS["error-maps"] = async (at) => {
    const data = await read("error-maps");
    const scale = colourScale(data.scale);
    const smooth = data.maps.map(({ rmse }) => field(rmse, data.lon, data.lat));
    const cells = data.maps.map(({ rmse }) => field(rmse, data.lon, data.lat, { kernel: "nearest" }));
    let shown = smooth;
    const show = readout(at.read);
    const cursor = { x: -62.5, y: 38.5 };

    const plot = new Plot(at.stage, {
      label: "Maps of the error of DUACS and of NeurOST against a satellite that neither has seen",
      height: (width) => pairBox(width, data, { one: true }).height,
      draw(plot) {
        const size = pairBox(plot.width, data, { one: true });
        shown.forEach((one, i) => {
          const panel = plot.panel(`map${i}`, size.boxes[i], ...mapAxes(data, 4, plot.narrow && [-62, -58]));
          panel.fill("#e9e9e9");
          paint(panel, one, scale);
          panel.grid({ over: true });
          panel.frame({ y: i === 0 });
          plot.write(data.maps[i].name, panel.left, panel.top - 22, { colour: onGround(COLOURS[data.maps[i].name], at.stage), weight: 700 });
        });
        this.bar = colourBar(plot, scale, size.bar[0]);
      },
      over(plot) {
        // the numbers belong to cells of one degree, so the cursor marks a cell
        const k = cellOf(cells[0], cursor.x, cursor.y);
        const [x, y] = [cells[0].across(k % cells[0].nx), cells[0].up(Math.floor(k / cells[0].nx))];
        const values = data.maps.map(({ rmse }) => rmse[k]);
        data.maps.forEach((_, i) => {
          const panel = plot.panels[`map${i}`];
          panel.clip((ctx) => {
            const box = [panel.px(x - 0.5), panel.py(y + 0.5), panel.px(x + 0.5) - panel.px(x - 0.5), panel.py(y - 0.5) - panel.py(y + 0.5)];
            for (const [colour, width] of [["rgba(12,29,51,.75)", 5], ["#fff", 2.2]]) (ctx.strokeStyle = colour), (ctx.lineWidth = width), ctx.strokeRect(...box);
          });
          markBar(plot, this.bar, values[i]);
        });
        const count = data.readings[k];
        const where = `in the 1° cell around ${latitude(y, 1)} ${longitude(x, 1)}, from ${count === count ? count : 0} readings`;
        const known = values.every((v) => v === v);
        const best = values[0] < values[1] ? 0 : 1;
        show(known ? `${values[best].toFixed(1)} cm` : "Too few readings", known ? `is the typical error of ${data.maps[best].name}, against ${values[1 - best].toFixed(1)} cm of ${data.maps[1 - best].name}, ${where}` : where);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 1),
    });
    choice(at.controls, "How to draw the cells", [["smooth", "Smooth"], ["cells", "Cells as counted"]], "smooth", (chosen) => {
      shown = chosen === "smooth" ? smooth : cells;
      plot.redraw();
    });
  };

  /* ---------- coverage map ---------- */

  PLOTS["coverage-map"] = async (at) => {
    const data = await read("coverage-map");
    // -1 for fewer days than chance explains, 1 for more; the limits are rounded, so allow for that
    const outsideOf = (days, [low, high]) => (days < low * data.days - 0.01 ? -1 : days > high * data.days + 0.01 ? 1 : 0);
    const intervals = data.intervals.map(({ stated, days, chance, overall }) => {
      const shape = { shape: days.shape };
      const share = Object.assign(days.map((d) => (100 * d) / data.days), shape);
      const outside = Object.assign(days.map((d) => +(outsideOf(d, chance) !== 0)), shape);
      const flags = field(outside, data.lon, data.lat, { kernel: "linear" });
      return {
        stated, days, chance, overall, flags,
        map: field(share, data.lon, data.lat),
        outline: contours(flags, [0.5], 1)[0],
        // white stands for the stated share
        scale: colourScale({ ...data.scale, centre: 100 * stated }),
        ticks: [0, 1 / 3, 2 / 3, 1].map((s) => 100 * stated * s).concat([50 + 50 * stated, 100]),
      };
    });
    let now = intervals.find(({ stated }) => stated === 0.9);
    const show = readout(at.read);
    const cursor = { x: -57, y: 39.6 };

    const plot = new Plot(at.stage, {
      label: "Map of the share of days on which the truth lay inside the interval",
      height: (width) => mapBox(width, data).height,
      draw(plot) {
        const size = mapBox(plot.width, data);
        const panel = plot.panel("map", size.box, ...mapAxes(data));
        paint(panel, now.map, now.scale);
        panel.grid({ over: true });
        panel.clip(() => drawContours(panel, now.flags, now.outline, { width: 2.2 }));
        panel.frame();
        this.bar = colourBar(plot, { ...now.scale, name: `Days inside the ${Math.round(100 * now.stated)} % interval [%]` }, { ...size.bar, ticks: now.ticks, format: (v) => String(+v.toFixed(plot.narrow ? 0 : 1)) });
      },
      over(plot) {
        const { map: panel } = plot.panels;
        panel.cross(cursor.x, cursor.y, { over: true });
        panel.ring(cursor.x, cursor.y);
        const k = cellOf(now.map, cursor.x, cursor.y);
        const days = now.days[k];
        markBar(plot, this.bar, (100 * days) / data.days);
        const verdict = { "-1": "fewer than chance explains, so overconfident here", 0: "which chance alone could give", 1: "more than chance explains, so too cautious here" }[outsideOf(days, now.chance)];
        show(`${days} of ${data.days} days`, `inside the ${Math.round(100 * now.stated)} % interval at ${place(cursor.x, cursor.y)}, ${verdict}. Over the whole map it is ${(100 * now.overall).toFixed(0)} %.`);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, data, 0.2),
    });
    at.controls.append(element("p", { class: "label", text: "Stated share of the interval" }));
    choice(at.controls, "Stated share of the interval", intervals.map(({ stated }) => [stated, `${Math.round(100 * stated)} %`]), 0.9, (chosen) => {
      now = intervals.find(({ stated }) => stated === chosen);
      plot.redraw();
    });
  };
}
