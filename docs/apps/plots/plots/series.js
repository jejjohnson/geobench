/* Every method, and 1D series. */
"use strict";

{
  const {
    INK, clamp, axis, date, minus, Plot, element, player, choice, seriesTable, table, readout, onGround,
    read, signed, small, BLUE,
  } = { ...Geo, ...Common };

  /* ---------- calibration curve ---------- */

  PLOTS["calibration-curve"] = async (at) => {
    const data = await read("calibration-curve");
    const names = Object.keys(data.maps);
    const over = (inside, i) => 100 * (inside[i] - data.stated[i]);
    const hidden = new Set();
    let cursor = 25;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "The share of the truth that lies inside the interval at the cursor. Select a name to hide or show its line.",
      columns: ["Truly inside", "Minus stated", "Chance alone?"],
      rows: Object.assign(names.map((name) => ({ name, colour: data.maps[name].colour })), { heading: "Satellites" }),
      toggle(name, on) {
        hidden[on ? "delete" : "add"](name);
        plot.redraw();
      },
    });

    const plot = new Plot(at.stage, {
      label: "How much more truth than stated each interval holds, for maps from three sets of satellites",
      stretch: true,
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.72, 440, 600)),
      draw(plot) {
        const left = plot.narrow ? 40 : 62;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 20, height: plot.height - 10 - 52 },
          axis({ from: 0, to: 1, format: (v) => `${Math.round(v * 100)} %`, label: "Stated share of the interval" }),
          axis({ from: data.ylim[0], to: data.ylim[1], format: (v) => minus(v.toFixed(0)), label: "Truly inside, minus stated [points]" }));
        panel.band(data.stated, ...data.chance.map((c) => data.stated.map((_, i) => over(c, i))), { colour: plot.colour("shade") });
        panel.grid();
        const { ctx } = plot;
        ctx.fillStyle = plot.colour("ink");
        ctx.fillRect(panel.left, panel.py(0) - 0.75, panel.width, 1.5);
        plot.write("range of chance", panel.px(0.63), panel.py(-2.5), { align: "center", middle: true });
        for (const name of names) {
          if (hidden.has(name)) continue;
          const { inside, colour } = data.maps[name];
          panel.line(data.stated, data.stated.map((_, i) => over(inside, i)), { colour: onGround(colour, at.stage), width: 2.8 });
        }
        const halo = plot.colour("ground");
        plot.write("too cautious", panel.right - 10, panel.top + 10, { align: "right", colour: "cautious", weight: 700, halo });
        plot.write("overconfident", panel.right - 10, panel.bottom - 26, { align: "right", colour: "overconfident", weight: 700, halo });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const stated = data.stated[cursor];
        main.cross(stated);
        const range = data.chance.map((c) => over(c, cursor));
        for (const name of names) {
          const { inside, colour } = data.maps[name];
          const extra = over(inside, cursor);
          const chance = extra >= range[0] - 1e-9 && extra <= range[1] + 1e-9;
          fill(name, [`${(100 * inside[cursor]).toFixed(0)} %`, minus(`${extra > 0 ? "+" : ""}${extra.toFixed(1)}`), chance ? "possible" : "no"]);
          if (!hidden.has(name)) main.points([stated], [extra], { fill: onGround(colour, at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
        }
        show(`${(100 * stated).toFixed(0)} % stated`, minus(`Chance alone would give ${range[0].toFixed(1)} to ${range[1] >= 0 ? "+" : ""}${range[1].toFixed(1)} points.`));
      },
      point: (_, x) => { cursor = Math.round(x * (data.stated.length - 1)); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, data.stated.length - 1);
      },
    });
  };

  /* ---------- series with gaps ---------- */

  PLOTS["gappy-series"] = async (at) => {
    const data = await read("gappy-series");
    const n = data.daily.length;
    const time = Array.from({ length: n }, (_, i) => data.start + i);
    const [first, last] = [data.start, data.start + n - 1];
    const view = { from: first, to: last };
    const cursor = { day: Date.UTC(1998, 1, 1) / 86400000 };
    const show = readout(at.read);
    let brush = null;
    let marked;

    const whole = () => view.to - view.from > (last - first) * 0.98;
    /** Move the view, at least 30 days wide and inside the record. */
    const look = (from, to) => {
      const span = clamp(to - from, 30, last - first);
      view.from = clamp(from, first, last - span);
      view.to = view.from + span;
      marked(null);
      plot.redraw();
    };
    const zoom = (by, about = (view.from + view.to) / 2) => look(about - (about - view.from) * by, about + (view.to - about) * by);

    const strip = 58;
    const plot = new Plot(at.stage, {
      label: "Daily transport of the Florida Current from 1995 to 2008, with its 30-day mean and its gaps",
      zooms: true,
      height: (width) => (width < 520 ? 400 : 510),
      draw(plot) {
        const left = plot.narrow ? 38 : 58;
        const width = plot.width - left - 12;
        const box = { left, top: 8, width, height: plot.height - 8 - strip - 66 };
        const panel = plot.panel("main", box, axis({ from: view.from, to: view.to, kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }));
        curves(plot, panel, 1);
        panel.frame({ box: false });
        const below = plot.panel("strip", { left, top: plot.height - strip - 26, width, height: strip },
          axis({ from: first, to: last, kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1] }));
        curves(plot, below, 0);
        below.frame({ y: false });
      },
      over(plot) {
        const { main, strip: small } = plot.panels;
        const { ctx } = plot;
        // the part of the record that is on show
        const [a, b] = [small.px(view.from), small.px(view.to)];
        ctx.fillStyle = plot.colour("veil");
        ctx.fillRect(small.left, small.top, a - small.left, small.height);
        ctx.fillRect(b, small.top, small.right - b, small.height);
        ctx.strokeStyle = plot.colour("hot");
        ctx.lineWidth = 2;
        ctx.strokeRect(a, small.top, b - a, small.height);
        for (const x of [a, b]) {
          ctx.fillStyle = plot.colour("hot");
          ctx.beginPath();
          ctx.roundRect(x - 5, small.top + small.height / 2 - 13, 10, 26, 5);
          ctx.fill();
        }
        const i = clamp(Math.round(cursor.day) - first, 0, n - 1);
        const [day, value, mean] = [first + i, data.daily[i], data.mean[i]];
        if (day >= view.from && day <= view.to) {
          main.cross(day);
          main.clip(() => {
            main.points([day], [mean], { fill: plot.colour("ink"), edge: plot.colour("ground"), size: 5, width: 2 });
            main.points([day], [value], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 4, width: 1.8 });
          });
        }
        if (value === value) {
          show(`${value.toFixed(1)} Sv`, `${date(day)}. ${mean === mean ? `The 30-day mean is ${mean.toFixed(1)} Sv.` : "Too few readings nearby for a 30-day mean."}`);
        } else {
          let [from, to] = [i, i];
          while (from > 0 && Number.isNaN(data.daily[from - 1])) from--;
          while (to < n - 1 && Number.isNaN(data.daily[to + 1])) to++;
          const long = to - from + 1;
          show("No reading", `${date(day)}, ${long === 1 ? "a single missing day." : `in a gap of ${long} days, ${date(first + from, "short")} to ${date(first + to, "short")}.`}`);
        }
      },
      handles: (plot) => ["from", "to"].map((end) => {
        const panel = plot.panels.strip;
        return {
          panel: "strip", px: panel.px(view[end]), py: panel.top + panel.height / 2,
          move: (x) => (end === "from" ? look(Math.min(x, view.to - 30), view.to) : look(view.from, Math.max(x, view.from + 30))),
        };
      }),
      point: (panel, x) => { if (panel.name === "main") cursor.day = x; },
      press(panel, x) {
        brush = null;
        if (panel.name !== "strip") return;
        const span = view.to - view.from;
        if (whole()) brush = x;
        else if (x < view.from || x > view.to) look(x - span / 2, x + span / 2);
      },
      drag(panel, moved, px) {
        const x = panel.x.value((px - panel.left) / panel.width);
        if (panel.name === "strip" && brush !== null) return look(Math.min(brush, x), Math.max(brush, x));
        const before = (this.held ??= { from: view.from, moved: 0 });
        const by = ((moved - before.moved) / panel.width) * (panel.x.to - panel.x.from);
        before.moved = moved;
        if (whole()) return;
        if (panel.name === "strip") look(view.from + by, view.to + by);
        else look(view.from - by, view.to - by);
      },
      release() { this.held = null; },
      pinch: (by, px) => zoom(by, plot.panels.main.x.value((px - plot.panels.main.left) / plot.panels.main.width)),
      wheel(panel, e, px) {
        // a plain wheel still scrolls the page
        if (e.ctrlKey || e.metaKey) zoom(Math.exp(clamp(e.deltaY, -60, 60) / 120), panel.x.value((px - panel.left) / panel.width));
        else if (Math.abs(e.deltaX) > Math.abs(e.deltaY) && !whole()) {
          const by = (e.deltaX / panel.width) * (view.to - view.from);
          look(view.from + by, view.to + by);
        } else return false;
        return true;
      },
      twice: (panel, x) => panel.name === "main" && zoom(0.4, x),
      step(dx) {
        if (!dx) return false;
        cursor.day = clamp(Math.round(cursor.day) + dx, first, last);
        const span = view.to - view.from;
        if (cursor.day < view.from) look(cursor.day, cursor.day + span);
        if (cursor.day > view.to) look(cursor.day - span, cursor.day);
      },
      key: (key) => (key === "+" || key === "=" ? (zoom(0.5, cursor.day), true) : key === "-" ? (zoom(2, cursor.day), true) : false),
    });

    function curves(plot, panel, main) {
      const day = panel.width / (panel.x.to - panel.x.from); // pixels
      // only the days on show, and one more on each side
      const [a, b] = [clamp(Math.floor(panel.x.from) - first - 1, 0, n), clamp(Math.ceil(panel.x.to) - first + 2, 0, n)];
      const [t, daily, mean] = [time.slice(a, b), data.daily.subarray(a, b), data.mean.subarray(a, b)];
      panel.clip(() => panel.spans(data.gaps, plot.colour("missing")));
      panel.grid();
      panel.clip(() => {
        panel.line(t, daily, { colour: plot.colour("raw"), width: main ? clamp(day * 0.6, 0.8, 1.6) : 0.5 });
        if (main && day > 4) panel.points(t, daily, { fill: plot.colour("soft"), size: Math.min(3, day / 3) });
        panel.line(t, mean, { colour: plot.colour("ink"), width: main ? 2.2 : 1 });
      });
    }

    const spans = [["1", "1 year", 365], ["5", "5 years", 1826], ["all", "All 14 years", 1e6]];
    marked = choice(at.controls, "How much of the record to show", spans, "all", (chosen) => {
      const span = spans.find(([value]) => value === chosen)[2];
      look(cursor.day - span / 2, cursor.day + span / 2);
      marked(chosen);
    });
    table(at.more, `The ${data.gaps.length} gaps of ${data.smooth_days} days or more. ${data.missing} of ${n} days have no reading.`, ["From", "To", "Days"],
      data.gaps.map(([a, b]) => [date(a, "short"), date(b, "short"), String(b - a + 1)]));
  };

  /* ---------- forecast with bands ---------- */

  PLOTS["forecast-band"] = async (at) => {
    const data = await read("forecast-band");
    const { co2, current } = data;
    const show = readout(at.read);
    const weeks = current.mean.shape[0];
    const ahead = current.mean.shape[1];
    const known = current.record.filter((v) => v === v);
    const room = [Math.floor(Math.min(...known)) - 1, Math.ceil(Math.max(...known)) + 1];
    let which = "co2";
    let week = 90; // a usual one
    let cursor = co2.days.length - 1;

    /** What to draw: the last known readings, the forecast, and what came next. */
    const scene = () => {
      if (which === "co2") {
        return { ...co2, unit: "ppm", past: co2.known, print: (d) => new Date(d * 86400000).toLocaleDateString("en-GB", { timeZone: "UTC", month: "long", year: "numeric" }) };
      }
      const day = current.first + week * current.every; // the last day that the forecast knows
      const o = day - current.record_start;
      const days = Array.from({ length: ahead }, (_, i) => day + 1 + i);
      const past = Array.from({ length: current.past + 1 }, (_, i) => day - current.past + i);
      return {
        label: current.label, unit: "Sv", print: (d) => date(d),
        past: { days: past, values: current.record.subarray(o - current.past, o + 1) },
        days, truth: current.record.subarray(o + 1, o + 1 + ahead),
        mean: current.mean.subarray(week * ahead, (week + 1) * ahead), sd: current.sd.subarray(week * ahead, (week + 1) * ahead),
        xlim: [day - current.past - 1, day + ahead + 1], ylim: room, inside: current.inside[week],
      };
    };
    const half = (one, share, i) => data.half[share] * one.sd[i];

    const fill = seriesTable(at.controls, {
      caption: "At the cursor",
      columns: ["Value"],
      rows: Object.assign([
        { name: "Forecast", colour: BLUE }, { name: "50 % band", colour: BLUE, mark: "band" },
        { name: "90 % band", colour: BLUE, mark: "band pale" }, { name: "What came next", colour: INK, mark: "ring" },
      ], { heading: "Drawn as" }),
    });

    const plot = new Plot(at.stage, {
      label: "A forecast with its 50 and 90 percent bands, and the readings that came afterwards",
      stretch: true,
      height: (width) => (width < 520 ? 360 : clamp(innerHeight * 0.68, 420, 580)),
      draw(plot) {
        const one = scene();
        const left = plot.narrow ? 40 : 60;
        const panel = plot.panel("main", { left, top: 26, width: plot.width - left - 12, height: plot.height - 26 - 32 },
          axis({ from: one.xlim[0], to: one.xlim[1], kind: "time" }), axis({ from: one.ylim[0], to: one.ylim[1], label: one.label }));
        const blue = onGround(BLUE, at.stage);
        panel.grid();
        panel.clip(() => {
          for (const [share, alpha] of [["0.9", 0.18], ["0.5", 0.3]]) {
            const [low, high] = [-1, 1].map((sign) => one.days.map((_, i) => one.mean[i] + sign * half(one, share, i)));
            panel.band(one.days, low, high, { colour: blue, alpha });
          }
          panel.line(one.days, one.mean, { colour: blue, width: 2.6 });
          panel.line(one.past.days, one.past.values, { colour: plot.colour("ink"), width: 2 });
          panel.points(one.days, one.truth, { fill: plot.colour("ground"), edge: plot.colour("ink"), size: plot.narrow && which === "co2" ? 1.8 : which === "co2" ? 2.7 : 3.4, width: 1.3 });
          const x = panel.px(which === "co2" ? one.days[0] : one.past.days.at(-1));
          const { ctx } = plot;
          ctx.save();
          ctx.setLineDash([6, 5]);
          Object.assign(ctx, { strokeStyle: plot.colour("ink"), lineWidth: 1.4 });
          ctx.beginPath();
          ctx.moveTo(x, panel.top);
          ctx.lineTo(x, panel.bottom);
          ctx.stroke();
          ctx.restore();
        });
        const x = panel.px(which === "co2" ? one.days[0] : one.past.days.at(-1));
        plot.write("known", x - 10, 4, { align: "right", colour: "ink", weight: 600 });
        plot.write("forecast", x + 10, 4, { colour: blue, weight: 600 });
        panel.frame({ box: false });
      },
      over(plot) {
        const one = scene();
        const { main } = plot.panels;
        const i = clamp(cursor, 0, one.days.length - 1);
        const [mean, truth] = [one.mean[i], one.truth[i]];
        const figure = (v) => v.toFixed(1);
        const range = (share) => `${figure(mean - half(one, share, i))} to ${figure(mean + half(one, share, i))} ${one.unit}`;
        main.cross(one.days[i]);
        main.points([one.days[i]], [mean], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
        main.points([one.days[i]], [truth], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5.5, width: 2.2 });
        const known = truth === truth && truth !== null;
        fill("Forecast", [`${figure(mean)} ${one.unit}`]);
        fill("50 % band", [range("0.5")]);
        fill("90 % band", [range("0.9")]);
        fill("What came next", [known ? `${figure(truth)} ${one.unit}` : "no reading"]);
        const off = Math.abs(truth - mean);
        const verdict = !known ? "No reading" : off <= half(one, "0.5", i) ? "Inside 50 %" : off <= half(one, "0.9", i) ? "Inside 90 %" : "Outside both";
        const [in50, in90, all] = one.inside;
        show(verdict, `${one.print(one.days[i])}, ${which === "co2" ? `month ${i + 1}` : `day ${i + 1}`} of the forecast. Of the ${all} readings that came next, the 50 % band holds ${in50} and the 90 % band ${in90}.${which === "co2" ? "" : ` Over all weeks they hold ${Math.round(100 * current.overall[0])} % and ${Math.round(100 * current.overall[1])} %.`}`);
      },
      point(_, x) {
        const { days } = scene();
        cursor = days.reduce((best, d, i) => (Math.abs(d - x) < Math.abs(days[best] - x) ? i : best), 0);
      },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, scene().days.length - 1);
      },
    });

    const slider = element("div");
    const start = player(slider, {
      name: "Last known day", count: weeks, first: week, pause: 500,
      print: (i) => date(current.first + i * current.every),
      visible: () => plot.visible,
      change(i) {
        week = i;
        plot.redraw();
      },
    });
    const words = {
      co2: "Mauna Loa, forecast from 2003",
      current: "Florida Current, a forecast from every week",
    };
    choice(at.controls, "Which record", [["co2", "Carbon dioxide"], ["current", "Florida Current"]], which, (chosen) => {
      which = chosen;
      cursor = which === "co2" ? co2.days.length - 1 : 13;
      slider.hidden = which === "co2";
      at.when.textContent = words[which];
      start.stop();
      plot.redraw();
    });
    slider.hidden = true;
    at.controls.prepend(at.controls.lastChild, slider);
  };

  /* ---------- fitted curve with its band ---------- */

  PLOTS["fitted-curve"] = async (at) => {
    const data = await read("fitted-curve");
    const n = data.readings.length;
    const time = Array.from({ length: n }, (_, i) => data.start + i);
    const doubtful = new Set(data.doubtful);
    const whole = [data.start, data.start + n - 1];
    // the months with doubtful readings, and two weeks on each side
    const close = [data.start + data.doubtful[0] - 14, data.start + data.doubtful.at(-1) + 14];
    let view = whole;
    let cursor = data.doubtful[Math.floor(data.doubtful.length / 2)];
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "The curve on the day at the cursor, in °C",
      columns: ["Curve", "90 % band"],
      rows: Object.assign(data.fits.map(({ name }) => ({ name, colour: BLUE })), { heading: "Fit" }),
    });

    const plot = new Plot(at.stage, {
      label: "Daily temperature differences with two fitted curves, one with Gaussian and one with Student-t noise",
      stretch: true,
      height: (width) => (width < 520 ? 480 : clamp(innerHeight * 0.8, 520, 680)),
      draw(plot) {
        const left = plot.narrow ? 40 : 60;
        const each = (plot.height - 30 - 2 * 28) / 2;
        data.fits.forEach((fit, i) => {
          const panel = plot.panel(`fit${i}`, { left, top: 26 + i * (each + 30), width: plot.width - left - 12, height: each },
            axis({ from: view[0], to: view[1], kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }));
          const blue = onGround(BLUE, at.stage);
          panel.grid();
          panel.clip(() => {
            panel.band(time, fit.low, fit.high, { colour: blue, alpha: 0.28 });
            const [sure, doubt] = [true, false].map((want) => time.map((_, k) => (doubtful.has(k) !== want ? data.readings[k] : NaN)));
            panel.points(time, sure, { fill: plot.colour("ink"), size: view === whole ? 1.5 : 2.4 });
            panel.line(time, fit.curve, { colour: blue, width: 2.2 });
            panel.points(time, doubt, { fill: plot.colour("ground"), edge: plot.colour("overconfident"), size: 3, width: 1.4 });
          });
          panel.frame({ box: false, x: i === 1 });
          plot.write(fit.name, left, panel.top - 21, { colour: "ink", weight: 650 });
        });
      },
      over(plot) {
        const day = time[cursor];
        const value = data.readings[cursor];
        data.fits.forEach((fit, i) => {
          const panel = plot.panels[`fit${i}`];
          panel.cross(day);
          panel.points([day], [fit.curve[cursor]], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 5, width: 2 });
          panel.points([day], [value], { fill: plot.colour("ground"), edge: plot.colour(doubtful.has(cursor) ? "overconfident" : "ink"), size: 5, width: 2 });
          fill(fit.name, [minus(fit.curve[cursor].toFixed(1)), minus(`${fit.low[cursor].toFixed(1)} to ${fit.high[cursor].toFixed(1)}`)]);
        });
        show(value === value ? `${signed(value, 1)} °C` : "No reading", `${date(day)}${doubtful.has(cursor) ? ", a doubtful reading" : value === value ? ", a reading that nobody doubts" : ""}`);
      },
      point: (_, x) => { cursor = clamp(Math.round(x) - data.start, 0, n - 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, view[0] - data.start, view[1] - data.start);
      },
    });
    const home = element("div");
    choice(home, "How much of the record to show", [["whole", "Whole record"], ["close", "The doubtful months"]], "whole", (chosen) => {
      view = chosen === "whole" ? whole : close;
      cursor = clamp(cursor, view[0] - data.start, view[1] - data.start);
      plot.redraw();
    });
    at.controls.prepend(home);
  };

  /* ---------- honesty and score by lead time ---------- */

  PLOTS["scores-by-lead"] = async (at) => {
    const data = await read("scores-by-lead");
    const names = Object.keys(data.scores);
    let cursor = 6;
    const show = readout(at.read);
    const inside = seriesTable(at.controls, {
      caption: "How much of the truth the bands hold on the day at the cursor",
      columns: ["Truth inside", "By chance"],
      rows: Object.assign(data.bands.map(({ share }) => ({ name: `${100 * share} % band`, colour: BLUE })), { heading: "Band" }),
    });
    const error = seriesTable(at.controls, {
      caption: "The error score (CRPS) on that day, in Sv. Lower is better.",
      columns: ["CRPS"],
      rows: Object.assign(names.map((name) => ({ name, colour: data.scores[name].colour })), { heading: "Forecast" }),
    });

    const plot = new Plot(at.stage, {
      label: "Above, the share of truth inside two bands by day ahead. Below, the error score of the forecast and two rivals",
      stretch: true,
      height: (width) => (width < 520 ? 480 : clamp(innerHeight * 0.8, 520, 680)),
      draw(plot) {
        const left = plot.narrow ? 40 : 60;
        const each = (plot.height - 8 - 26 - 52) / 2;
        const x = axis({ from: 0, to: data.lead.at(-1) + 0.5, label: "Days ahead" });
        const box = (i) => ({ left, top: 8 + i * (each + 26), width: plot.width - left - 12, height: each });
        const above = plot.panel("above", box(0), x, axis({ from: data.ylim[0][0], to: data.ylim[0][1], label: "Truth inside [%]" }));
        const below = plot.panel("below", box(1), x, axis({ from: data.ylim[1][0], to: data.ylim[1][1], label: data.label }));
        const blue = onGround(BLUE, at.stage);
        for (const { chance_at, chance } of data.bands) above.band(chance_at, ...chance, { colour: plot.colour("shade") });
        above.grid();
        for (const { share, inside } of data.bands) {
          above.line([x.from, x.to], [100 * share, 100 * share], { colour: plot.colour("ink"), width: 1.2 });
          above.line(data.lead, inside, { colour: blue, width: 2 });
          above.points(data.lead, inside, { fill: blue, size: 3 });
          plot.write(`${100 * share} % band`, above.right - 8, above.py(100 * share) + 14, { align: "right", halo: plot.colour("ground") });
        }
        above.frame({ box: false, x: false });
        below.grid();
        for (const name of names) {
          const { score, colour } = data.scores[name];
          below.line(data.lead, score, { colour: onGround(colour, at.stage), width: 2.6, dash: name === "Always the mean" ? [8, 5] : [] });
        }
        below.frame({ box: false });
      },
      over(plot) {
        const { above, below } = plot.panels;
        const day = data.lead[cursor];
        above.cross(day);
        below.cross(day);
        const ranges = data.bands.map(({ share, inside: held, chance_at, chance }) => {
          above.points([day], [held[cursor]], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
          // the range of chance is known for some leads and drawn straight between them
          const k = Math.max(1, chance_at.findIndex((d) => d >= day));
          const s = (day - chance_at[k - 1]) / (chance_at[k] - chance_at[k - 1]);
          const range = chance.map((c) => c[k - 1] + s * (c[k] - c[k - 1]));
          inside(`${100 * share} % band`, [`${held[cursor].toFixed(1)} %`, `${range[0].toFixed(0)} to ${range[1].toFixed(0)} %`]);
          return held[cursor] >= range[0] && held[cursor] <= range[1];
        });
        for (const name of names) {
          const { score, colour } = data.scores[name];
          below.points([day], [score[cursor]], { fill: onGround(colour, at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
          error(name, [score[cursor].toFixed(2)]);
        }
        const both = ranges.every(Boolean);
        show(`${day} ${day === 1 ? "day" : "days"} ahead`, both ? "Both bands hold as much truth as chance allows." : `The ${data.bands.filter((_, i) => !ranges[i]).map(({ share }) => `${100 * share} %`).join(" and the ")} band is off by more than chance explains.`);
      },
      point: (_, x) => { cursor = clamp(Math.round(x), 1, data.lead.length) - 1; },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, data.lead.length - 1);
      },
    });
  };

  /* ---------- coverage along a series ---------- */

  PLOTS["coverage-series"] = async (at) => {
    const data = await read("coverage-series");
    const n = data.observed.length;
    const time = Array.from({ length: n }, (_, i) => data.start + i);
    const [first, last] = data.xlim;
    const low = data.mean.map((m, i) => m - data.half * data.sd[i]);
    const high = data.mean.map((m, i) => m + data.half * data.sd[i]);
    const out = data.observed.map((v, i) => (v < low[i] || v > high[i] ? v : NaN));
    const seen = [...data.observed, ...low, ...high].filter((v) => v === v);
    const room = [Math.floor(seen.reduce((a, b) => Math.min(a, b))) - 1, Math.ceil(seen.reduce((a, b) => Math.max(a, b))) + 1];
    let view = [...data.window];
    let cursor = time.indexOf(Date.UTC(2012, 9, 29) / 86400000);
    let marked;
    let was = null;
    const show = readout(at.read);
    const look = (from, to) => {
      const span = clamp(to - from, 60, 1500);
      const start = clamp(from, first, last - span);
      view = [start, start + span];
      marked?.(null);
      plot.redraw();
    };

    const plot = new Plot(at.stage, {
      label: "Forecasts of the Florida Current 7 days ahead with their misses, and the share inside the band over a moving year",
      zooms: true,
      stretch: true,
      height: (width) => (width < 520 ? 520 : clamp(innerHeight * 0.78, 520, 660)),
      draw(plot) {
        const left = plot.narrow ? 40 : 60;
        const width = plot.width - left - 12;
        const tall = Math.round((plot.height - 100) * 0.58);
        const above = plot.panel("above", { left, top: 8, width, height: tall }, axis({ from: view[0], to: view[1], kind: "time" }), axis({ from: room[0], to: room[1], label: data.label }));
        const [a, b] = [Math.floor(view[0]) - data.start - 1, Math.ceil(view[1]) - data.start + 2].map((i) => clamp(i, 0, n));
        const cut = (v) => v.slice(a, b);
        const blue = onGround(BLUE, at.stage);
        above.grid();
        above.clip(() => {
          above.band(cut(time), cut(low), cut(high), { colour: blue, alpha: 0.28 });
          above.line(cut(time), cut(data.observed), { colour: plot.colour("ink"), width: 1.6 });
          above.points(cut(time), cut(out), { fill: plot.colour("overconfident"), edge: plot.colour("ground"), size: 4, width: 1 });
        });
        above.frame({ box: false });
        const below = plot.panel("below", { left, top: 8 + tall + 46, width, height: plot.height - tall - 8 - 46 - 30 }, axis({ from: first, to: last, kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1], label: plot.narrow ? "Inside [%]" : "Inside, over 1 year [%]" }), { apartY: 32 });
        below.clip(() => below.band(time, ...data.chance, { colour: plot.colour("shade") }));
        below.grid();
        below.clip(() => {
          below.line([first, last], [90, 90], { colour: plot.colour("ink"), width: 1.2 });
          below.line(time, data.running, { colour: blue, width: 2.2 });
        });
        below.frame({ box: false });
      },
      over(plot) {
        const { above, below } = plot.panels;
        const { ctx } = plot;
        const [a, b] = view.map((v) => below.px(v));
        ctx.save();
        ctx.fillStyle = plot.colour("hot");
        ctx.globalAlpha = 0.13;
        ctx.fillRect(a, below.top, b - a, below.height);
        ctx.restore();
        ctx.strokeStyle = plot.colour("hot");
        ctx.lineWidth = 2;
        ctx.strokeRect(a, below.top, b - a, below.height);
        const day = time[cursor];
        const [value, lo, hi, share] = [data.observed[cursor], low[cursor], high[cursor], data.running[cursor]];
        above.cross(day);
        below.cross(day);
        const miss = value < lo || value > hi;
        above.clip(() => above.points([day], [value], { fill: plot.colour(miss ? "overconfident" : "ground"), edge: plot.colour("ink"), size: 5, width: 2 }));
        below.clip(() => below.points([day], [share], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 5, width: 2 }));
        const [from, to] = data.chance.map((c) => c[cursor]);
        show(value !== value ? "No reading" : miss ? "Outside the band" : "Inside the band",
          `${date(day)}${value === value ? `: ${value.toFixed(1)} Sv, and the 90 % band runs from ${lo.toFixed(1)} to ${hi.toFixed(1)} Sv` : ""}. ${share === share ? `In the year around it ${share.toFixed(0)} % lay inside. Chance alone gives ${from.toFixed(0)} to ${to.toFixed(0)} %.` : "Too few readings for the share over a year."}`);
      },
      handles: (plot) => {
        const { below } = plot.panels;
        return view.map((v, i) => ({ panel: "below", px: below.px(v), py: below.top + below.height / 2, move: (x) => (i ? look(view[0], Math.max(x, view[0] + 60)) : look(Math.min(x, view[1] - 60), view[1])) }));
      },
      point(panel, x, _, e) {
        if (panel.name === "above" || e.type === "pointermove") cursor = clamp(Math.round(x) - data.start, 0, n - 1);
      },
      press(panel, x) {
        was = null;
        if (panel.name === "below" && (x < view[0] || x > view[1])) look(x - (view[1] - view[0]) / 2, x + (view[1] - view[0]) / 2);
      },
      drag(panel, moved) {
        const before = was ?? 0;
        was = moved;
        const by = ((moved - before) / panel.width) * (panel.x.to - panel.x.from);
        if (panel.name === "below") look(view[0] + by, view[1] + by);
        else look(view[0] - by, view[1] - by);
      },
      release() { was = null; },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, n - 1);
        const span = view[1] - view[0];
        if (time[cursor] < view[0]) look(time[cursor], time[cursor] + span);
        if (time[cursor] > view[1]) look(time[cursor] - span, time[cursor]);
      },
    });
    const extreme = (sign) => data.running.reduce((best, v, i) => (v === v && !(sign * v >= sign * data.running[best]) ? i : best), data.running.findIndex((v) => v === v));
    marked = choice(at.controls, "Which part to look at", [["storm", "Hurricane Sandy"], ["low", "The worst year"], ["high", "The most cautious year"]], "storm", (chosen) => {
      if (chosen === "storm") {
        look(...data.window);
        cursor = time.indexOf(Date.UTC(2012, 9, 29) / 86400000);
      } else {
        cursor = extreme(chosen === "low" ? 1 : -1);
        look(time[cursor] - 182, time[cursor] + 182);
      }
      marked(chosen);
    });
  };
}
