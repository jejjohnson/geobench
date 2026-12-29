/* The plots of a bench. Each is a function of PLOTS (../shared/common.js) under the name that
   the bench's record gives it, and fills the places in `at`: stage (the drawing), read (the
   value under the cursor), controls, and bench (the record with its scores in `metrics`).
   Maps, a filled record and a calibration curve read data/<bench>/*.json, which
   scripts/score_bench.py writes (for a report, its own scripts); the others need only the
   scores. */
"use strict";

{
  const { clamp, axis, field, paint, colourScale, colourBar, markBar, player, choice, readout, seriesTable, onGround, date, Plot } = Geo;
  const { read, mapAxes, place, cellOf, walker, linePlot, tallness, nearestIn, signed, verdicts } = Common;

  // a result that is `like` another one takes its colour, dashed
  const COLOURS = ["#257de0", "#d95f02", "#b0227f", "#6a4ce2"];
  function looks(bench) {
    const own = bench.results.filter((r) => !r.like).map((r) => r.id);
    const colours = Object.fromEntries(bench.results.map((r) => [r.short, COLOURS[own.indexOf(r.like ?? r.id) % COLOURS.length]]));
    return { colours, dashed: bench.results.filter((r) => r.like).map((r) => r.short) };
  }

  /** Maps of one box beside each other with one colour bar, and on a phone one at a time.
      `views` lists [title, () => field, name of its button]; `say(x, y)` gives the text for a place. */
  function mapRow(at, { label, box, scale, views, say, visible }) {
    const { lon, lat } = box;
    const cursor = { x: (lon[0] + lon[1]) / 2, y: (lat[0] + lat[1]) / 2 };
    const show = readout(at.read);
    const tall = tallness(box);
    const narrow = (width) => width < 620;
    const across = (width) => {
      const count = narrow(width) ? 1 : views.length;
      return Math.min((width - 54 - 12 - 18 * (count - 1)) / count, clamp(innerHeight * 0.72, 380, 600) / tall);
    };
    const phone = at.controls.appendChild(document.createElement("div"));
    let [one, bar] = [views.length > 2 ? 1 : 0, null];
    choice(phone, "Which map", views.map(([title, , name], i) => [i, name ?? title()]), one, (i) => ((one = i), plot.redraw()));
    const plot = new Plot(at.stage, {
      label,
      height: (width) => across(width) * tall + 116,
      seen: visible,
      draw(plot) {
        const alone = narrow(plot.width);
        phone.hidden = !alone;
        const width = across(plot.width);
        const shown = alone ? [views[one]] : views;
        shown.forEach(([title, get], i) => {
          const left = 54 + i * (width + 18);
          const panel = plot.panel(`map${i}`, { left, top: 28, width, height: width * tall }, ...mapAxes(box, 2, width < 300 ? [-64, -60, -56].filter((v) => v > lon[0] && v < lon[1]) : undefined), { field: get() });
          panel.fill(plot.colour("missing"));
          paint(panel, panel.field, scale);
          panel.grid({ over: true });
          panel.frame({ y: !i });
          plot.write(title(), left, 4, { colour: "ink", weight: 650 });
        });
        bar = colourBar(plot, scale, { left: 54, top: 28 + width * tall + 36, width: Math.min(420, plot.width - 70), height: 11 });
      },
      over(plot) {
        for (const panel of Object.values(plot.panels)) panel.ring(cursor.x, cursor.y);
        const [large, small, value] = say(cursor.x, cursor.y);
        markBar(plot, bar, value);
        show(large, small);
      },
      point: (_, x, y) => Object.assign(cursor, { x, y }),
      step: walker(cursor, box, (lon[1] - lon[0]) / 39),
    });
    return plot;
  }

  const unitOf = (bench) => bench.score.unit;

  /** A day's map as the method got it, as it answered, and the truth. */
  PLOTS["fill-maps"] = async (at) => {
    const { bench } = at;
    const data = await read(`${bench.id}/maps`);
    const [count, ny, nx] = data.truth.shape;
    const size = ny * nx;
    const { lon, lat } = data;
    const scale = colourScale(data.scale);
    const cut = (values, day) => Object.assign(values.slice(day * size, (day + 1) * size), { shape: [ny, nx] });
    const file = (id) => read(`${bench.id}/fill-${id}`);
    const start = bench.shown.day ?? 0;
    const now = { day: start, result: bench.results[0], fill: (await file(bench.results[0].id)).fill, on: true };
    const maps = {};
    const redo = () => {
      const [truth, seen] = [cut(data.truth, now.day), cut(data.seen, now.day)];
      const [given, answer] = [truth.slice(), cut(now.fill, now.day)];
      let [squares, hidden] = [0, 0];
      for (let i = 0; i < size; i++) {
        if (seen[i] === 1) answer[i] = truth[i];
        else {
          given[i] = NaN;
          squares += (answer[i] - truth[i]) ** 2;
          hidden++;
        }
      }
      Object.assign(given, { shape: [ny, nx] });
      maps.given = field(given, lon, lat, { kernel: "nearest" });
      maps.answer = field(answer, lon, lat);
      maps.truth = field(truth, lon, lat);
      Object.assign(maps, { seen, error: hidden ? Math.sqrt(squares / hidden) : NaN, share: hidden / size });
    };
    redo();
    const unit = unitOf(bench);
    const plot = mapRow(at, {
      label: "The day’s map with its holes, the method’s answer and the truth",
      box: { lon, lat }, scale,
      visible: (on) => (now.on = on),
      views: [
        [() => "What the method got", () => maps.given],
        [() => `Answer: ${now.result.short}`, () => maps.answer, "The answer"],
        [() => "The truth", () => maps.truth],
      ],
      say(x, y) {
        const i = cellOf(maps.truth, x, y);
        const [truth, guess] = [maps.truth.values[i], maps.answer.values[i]];
        const day = `On ${date(data.days[now.day])}, ${Math.round(100 * maps.share)} % of the cells were hidden, and the method is off by ${maps.error.toFixed(2)} ${unit} there (RMSE).`;
        return maps.seen[i] === 1
          ? [`${truth.toFixed(1)} ${unit}, seen`, `${place(x, y)}. The method got this cell. ${day}`, truth]
          : [`Off by ${Math.abs(guess - truth).toFixed(1)} ${unit}`, `${place(x, y)}. The method says ${guess.toFixed(1)} ${unit}, and it was ${truth.toFixed(1)} ${unit}. ${day}`, truth];
      },
    });
    player(at.controls, {
      count, first: start, name: "Day", print: (i) => date(data.days[i]), visible: () => now.on && at.stage.isConnected,
      change: (day) => ((now.day = day), redo(), plot.redraw()),
    });
    choice(at.controls, "Method", bench.results.map((r) => [r.id, r.short]), now.result.id, async (id) => {
      const { fill } = await file(id);
      Object.assign(now, { result: bench.results.find((r) => r.id === id), fill });
      redo();
      plot.redraw();
    });
  };

  /** Where on the map the error sits, for the rival and one other method. */
  PLOTS["error-map"] = async (at) => {
    const { bench } = at;
    const data = await read(`${bench.id}/errors`);
    const { lon, lat } = data;
    const fields = Object.fromEntries(Object.entries(data.rmse).map(([id, values]) => [id, field(values, lon, lat)]));
    const [rival, ...others] = bench.results;
    let other = others[0];
    const unit = unitOf(bench);
    const plot = mapRow(at, {
      label: "Error of each cell over all the days, for two methods",
      box: { lon, lat }, scale: colourScale(data.scale),
      views: [[() => rival.short, () => fields[rival.id]], [() => other.short, () => fields[other.id], "The other method"]],
      say(x, y) {
        const [a, b] = [rival, other].map((r) => fields[r.id].values[cellOf(fields[r.id], x, y)]);
        const better = a <= b ? [rival, a, other, b] : [other, b, rival, a];
        return [`${a.toFixed(2)} and ${b.toFixed(2)} ${unit}`, `${place(x, y)}, over all days on which this cell was hidden. ${better[0].short} is closer here: ${better[1].toFixed(2)} ${unit} against ${better[3].toFixed(2)} ${unit} for ${better[2].short}.`, b];
      },
    });
    choice(at.controls, "The other method", others.map((r) => [r.id, r.short]), other.id, (id) => ((other = others.find((r) => r.id === id)), plot.redraw()));
  };

  /** A gap of a record with what every method put in it, the range of one of them, and what
      was read there. */
  PLOTS["filled-gap"] = async (at) => {
    const { bench } = at;
    const [record, ...fills] = await Promise.all(["record", ...bench.results.map((r) => `fill-${r.id}`)].map((name) => read(`${bench.id}/${name}`)));
    const { start, readings, seen, gaps, share, half } = record;
    const { gap: first, around, axis: quantity } = bench.shown;
    const unit = unitOf(bench);
    const { colours, dashed } = looks(bench);
    const names = bench.results.map((r) => r.short);
    const ranged = names.filter((_, k) => fills[k].spread);
    const now = { on: true, cursor: 0, range: ranged[0] };
    const known = readings.filter((v) => v === v);
    const [low, high] = [known.reduce((a, b) => Math.min(a, b)), known.reduce((a, b) => Math.max(a, b))];
    const percent = `${Math.round(100 * share)} %`;
    const redo = (k) => {
      const [a, b] = gaps[k];
      const [from, to] = [Math.max(a - around, 0), Math.min(b + around, readings.length - 1)];
      const at = Array.from({ length: to - from + 1 }, (_, i) => from + i);
      const given = at.map((i) => (seen[i] === 1 ? readings[i] : NaN));
      const hidden = at.map((i) => (seen[i] === 1 || i < a || i > b ? NaN : readings[i]));
      // a method keeps the readings it was given, so its line starts and ends on one
      const lines = Object.fromEntries(names.map((name, m) => [name, at.map((i, j) => (seen[i] === 1 ? given[j] : fills[m].fill[i]))]));
      const spread = Object.fromEntries(ranged.map((name) => [name, at.map((i) => (seen[i] === 1 ? 0 : fills[names.indexOf(name)].spread[i]))]));
      const errors = Object.fromEntries(names.map((name) => {
        const squares = lines[name].map((v, j) => (v - hidden[j]) ** 2).filter((v) => v === v);
        return [name, Math.sqrt(squares.reduce((x, y) => x + y, 0) / squares.length)];
      }));
      Object.assign(now, { days: at.map((i) => start + i), given, hidden, lines, spread, errors, length: b - a + 1, cursor: a - from + Math.floor((b - a) / 2) });
    };
    redo(first);
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "On the day at the cursor, and over the hidden days of this gap",
      columns: [`That day [${unit}]`, `${percent} range`, `${bench.score.name} in this gap`],
      rows: Object.assign([...names.map((name) => ({ name, colour: colours[name], mark: dashed.includes(name) ? "dash" : "" })), { name: "What was read", colour: "#191919", mark: "ring" }], { heading: "Method" }),
    });
    const plot = new Plot(at.stage, {
      label: "One gap of the record: the readings on both sides, what each method put in it, and what was read there", stretch: true,
      seen: (on) => (now.on = on),
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.6, 420, 560)),
      draw(plot) {
        const { days, given, hidden, lines, spread } = now;
        const left = plot.narrow ? 42 : 58;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 }, axis({ from: days[0], to: days.at(-1), kind: "time" }), axis({ from: low - 1, to: high + 1, label: `${quantity} [${unit}]` }));
        panel.grid();
        const tone = (name) => onGround(colours[name], at.stage);
        panel.clip(() => {
          const [mean, sd] = [lines[now.range], spread[now.range]];
          // the band covers the days that nobody gave, with a reading at each end
          const inside = days.map((_, j) => j).filter((j) => sd[j] > 0 || sd[j - 1] > 0 || sd[j + 1] > 0);
          const edge = (side) => inside.map((j) => mean[j] + side * half * sd[j]);
          panel.band(inside.map((j) => days[j]), edge(-1), edge(1), { colour: tone(now.range), alpha: 0.22 });
          panel.line(days, given, { colour: plot.colour("soft"), width: 1.4 });
          // a dashed line last, since it may lie on another one
          for (const name of [...names].sort((a, b) => dashed.includes(a) - dashed.includes(b))) {
            const own = days.map((_, j) => (inside.includes(j) ? lines[name][j] : NaN));
            panel.line(days, own, { colour: tone(name), width: 2.4, dash: dashed.includes(name) ? [7, 5] : [] });
          }
          panel.points(days, given, { fill: plot.colour("ink"), size: 2.8 });
          panel.points(days, hidden, { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 3.4, width: 1.6 });
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { cursor: j, days, given, hidden, lines, spread, errors, range, length } = now;
        plot.panels.main.cross(days[j]);
        const truth = given[j] === given[j] ? given[j] : hidden[j];
        for (const name of names) {
          const reach = half * (spread[name]?.[j] ?? 0);
          fill(name, [lines[name][j].toFixed(1), reach ? `${(lines[name][j] - reach).toFixed(1)} to ${(lines[name][j] + reach).toFixed(1)}` : "none", errors[name].toFixed(2)]);
        }
        fill("What was read", [truth === truth ? truth.toFixed(1) : "none", "", ""]);
        const day = date(days[j]);
        const tail = `${length} days are hidden here.`;
        if (given[j] === given[j]) return show(`${truth.toFixed(1)} ${unit}, given`, `On ${day}. Every method got this reading. ${tail}`);
        if (truth !== truth) return show("Nobody measured", `On ${day}. The instrument itself was silent. ${tail}`);
        const off = lines[range][j] - truth;
        const inside = Math.abs(off) <= half * spread[range][j];
        show(`Off by ${Math.abs(off).toFixed(1)} ${unit}`, `On ${day}, ${range} says ${lines[range][j].toFixed(1)} ${unit}, and ${truth.toFixed(1)} ${unit} was read. Its ${percent} range ${inside ? "holds" : "misses"} the reading. ${tail}`);
      },
      point: (_, x) => { now.cursor = nearestIn(now.days, x); },
      step(dx) {
        if (!dx) return false;
        now.cursor = clamp(now.cursor + dx, 0, now.days.length - 1);
      },
    });
    player(at.controls, {
      count: gaps.length, first, name: "Gap", pause: 1200, print: (k) => `${k + 1} of ${gaps.length}, ${date(start + gaps[k][0])}`, visible: () => now.on && at.stage.isConnected,
      change: (k) => (redo(k), plot.redraw()),
    });
    if (ranged.length > 1) choice(at.controls, "Whose range", ranged.map((name) => [name, `Range: ${name}`]), now.range, (name) => ((now.range = name), plot.redraw()));
  };

  /** How much more than it states the range of each method holds. */
  PLOTS["calibration"] = async (at) => {
    const { bench } = at;
    const { stated, inside } = await read(`${bench.id}/calibration`);
    const { colours, dashed } = looks(bench);
    const ranged = bench.results.filter((r) => inside[r.id]);
    const names = ranged.map((r) => r.short);
    const over = Object.fromEntries(ranged.map((r) => [r.short, stated.map((p, i) => 100 * (inside[r.id][i] - p))]));
    const values = Object.values(over).flat();
    const [low, high] = [Math.min(-10, ...values) - 9, Math.max(10, ...values) + 3];
    const rest = bench.results.filter((r) => !inside[r.id]).map((r) => r.short);
    linePlot(at, {
      label: "How much more of the readings than stated each range holds", xs: stated, first: stated.indexOf(0.9),
      x: () => axis({ from: 0, to: 1, format: (v) => `${Math.round(100 * v)} %`, label: "What the range promises to hold" }),
      colours: Object.fromEntries(names.map((name) => [name, colours[name]])), dashed: dashed.filter((name) => names.includes(name)), tall: 0.6, small: 360,
      panels: [{
        lines: over,
        y: () => axis({ from: low, to: high, label: "Held minus promised [points]" }),
        under: (panel) => panel.line([0, 1], [0, 0], { colour: panel.plot.colour("ink"), width: 1.4 }),
        above: verdicts,
      }],
      caption: "For the range at the cursor", columns: ["Held", "Minus promised"], heading: "Method",
      cells: (name, i) => [`${(over[name][i] + 100 * stated[i]).toFixed(0)} %`, signed(over[name][i], 1)],
      read: (i) => [`${Math.round(100 * stated[i])} % promised`, `${ranged.map((r) => `${r.short}: ${(100 * inside[r.id][i]).toFixed(0)} % of the hidden readings are inside`).join(". ")}.${rest.length ? ` Without a range: ${rest.join(", ")}.` : ""}`],
    });
  };

  /** Lines of one score for each method, over the ages of a hole or over the splits. */
  function scoreLines(at, { label, xs, x, key, title, from = 0, one, caption, column, where, first }) {
    const { bench } = at;
    const lines = Object.fromEntries(bench.results.map((r) => [r.short, xs.map((_, i) => bench.metrics[key(r, i)] ?? NaN)]));
    const top = Math.max(one ?? 0, ...Object.values(lines).flat().filter(Number.isFinite));
    const { colours, dashed } = looks(bench);
    let drawn = null;
    drawn = linePlot(at, {
      label, xs, x, first, colours, dashed, dots: true, tall: 0.6, small: 360,
      panels: [{
        lines,
        y: () => axis({ from, to: top + 0.06 * (top - from), label: title }),
        under: one === undefined ? undefined : (panel) => panel.line([panel.x.low, panel.x.high], [one, one], { colour: panel.plot.colour("ink"), width: 1.4 }),
        // a dashed line again on top, since it may lie on another one
        above: (panel) => dashed.filter((name) => !drawn?.hidden.has(name)).forEach((name) => panel.line(xs, lines[name], { colour: onGround(colours[name], at.stage), width: 2.5, dash: [7, 5] })),
      }],
      caption, columns: [column], heading: "Method",
      cells: (name, i) => [lines[name][i].toFixed(2)],
      read: (i) => where(i, lines),
    });
  }
  const best = (lines, i, near = (v) => v) => Object.keys(lines).filter((name) => Number.isFinite(lines[name][i])).sort((a, b) => near(lines[a][i]) - near(lines[b][i]))[0];

  /** The error by groups of days, such as [3, 4], drawn in the middle of each group. `open`: the
      last group has no end. `key(from, to)` names the metrics of a group, and `say(days, count)`
      what the smallest error is of. */
  function byGroup(at, { label, title, key, say, open }) {
    const { bench } = at;
    const last = bench.ages.length - 1;
    const endless = (i) => open && i === last;
    const xs = bench.ages.map(([a, b], i) => (endless(i) ? 1.35 * a : Math.sqrt(a * b)));
    const name = ([a, b], i) => (endless(i) ? `${a}+` : a === b ? `${a}` : `${a}–${b}`);
    const days = ([a, b], i) => (endless(i) ? `${a} days or more` : a === b ? `${a} ${a === 1 ? "day" : "days"}` : `${a} to ${b} days`);
    const unit = unitOf(bench);
    scoreLines(at, {
      label, xs, first: 3,
      x: () => axis({ from: 0.85 * xs[0], to: 1.15 * xs[last], kind: "log", ticks: xs, minors: [], format: (v) => name(bench.ages[xs.indexOf(v)], xs.indexOf(v)), label: title }),
      key: (r, i) => `${r.id}.${key(...bench.ages[i])}.rmse`,
      title: `${bench.score.name} [${unit}]`, caption: "For the group at the cursor", column: `${bench.score.name} [${unit}]`,
      where: (i, lines) => {
        const lead = best(lines, i);
        const count = bench.metrics[`${key(...bench.ages[i])}.cells`].toLocaleString("en-GB");
        return [`${lines[lead][i].toFixed(2)} ${unit}`, `The smallest error ${say(days(bench.ages[i], i), lead, count)}`];
      },
    });
  }

  PLOTS["error-by-age"] = async (at) => byGroup(at, {
    label: "Error by how many days in a row a cell stayed hidden", title: "Days in a row that a cell was hidden", open: true,
    key: (a, b) => `hidden_${a}_to_${b}_days`,
    say: (days, lead, count) => `in cells hidden for ${days}: ${lead}. There were ${count} such cells.`,
  });

  PLOTS["error-by-distance"] = async (at) => byGroup(at, {
    label: "Error by how many days a hidden day lies from the nearest reading", title: "Days to the nearest reading",
    key: (a, b) => `away_${a}_to_${b}_days`,
    say: (days, lead, count) => `${days} away from a reading: ${lead}. There were ${count} such days.`,
  });

  /** The readings of one case, the ones a method was given and the ones it was asked for, with
      what every method said. curves.json lists the cases: `at` and `read`, and for each of its
      `looks` how many readings were `seen` and the `lines` of the methods. */
  PLOTS["next-readings"] = async (at) => {
    const { bench } = at;
    const cases = await read(`${bench.id}/curves`);
    const { along, axis: quantity, unit, every } = bench.shown;
    const { colours, dashed } = looks(bench);
    const shown = new Set(["readings", ...bench.results.map((r) => r.id)]);
    const now = { on: true, one: cases[bench.shown.case], look: bench.shown.look, cursor: 0 };
    const start = () => { now.cursor = now.one.looks[now.look].seen; };
    start();
    const show = readout(at.read);
    /** What a line says at one place, between the places it was saved at. */
    const says = ({ at: xs, says: ys }, x) => {
      const j = xs.findIndex((v) => v >= x);
      if (j < 0 || x < xs[0]) return NaN;
      return j ? ys[j - 1] + ((ys[j] - ys[j - 1]) * (x - xs[j - 1])) / (xs[j] - xs[j - 1]) : ys[0];
    };
    const byName = Object.fromEntries(bench.results.map((r) => [r.short, r.id]));
    const fill = seriesTable(at.controls, {
      caption: "At the reading under the cursor", columns: [`Said [${unit}]`, "Minus the reading"],
      rows: Object.assign([...bench.results.map((r) => ({ name: r.short, colour: colours[r.short], mark: r.like ? "dash" : "" })), { name: "What was read", colour: "#191919", mark: "ring" }], { heading: "Method" }),
      toggle: (name, on) => (shown[on ? "add" : "delete"](byName[name] ?? "readings"), plot.redraw()),
    });
    const plot = new Plot(at.stage, {
      label: "One case: the readings that were given, those that came later, and what each method said", stretch: true,
      seen: (on) => (now.on = on),
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.6, 420, 560)),
      draw(plot) {
        const { at: xs, read: ys, looks: all } = now.one;
        const { seen, lines } = all[now.look];
        const left = plot.narrow ? 46 : 60;
        const drawn = bench.results.filter((r) => shown.has(r.id));
        const top = Math.max(...ys, ...drawn.flatMap((r) => lines[r.id].says).map((v) => Math.min(v, 2.5 * Math.max(...ys))));
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 54 }, axis({ from: xs[0] - 0.02 * xs.at(-1), to: 1.02 * xs.at(-1), label: along }), axis({ from: 0, to: 1.06 * top, label: quantity }));
        panel.grid();
        panel.clip(() => {
          const border = (xs[seen - 1] + xs[seen]) / 2;
          panel.line([border, border], [0, 1.06 * top], { colour: plot.colour("soft"), width: 1.4, dash: [3, 4] });
          for (const r of [...drawn].reverse()) {
            panel.line(lines[r.id].at, lines[r.id].says, { colour: onGround(colours[r.short], at.stage), width: 2.5, dash: dashed.includes(r.short) ? [7, 5] : [] });
          }
          if (!shown.has("readings")) return;
          panel.points(xs.slice(0, seen), ys.slice(0, seen), { fill: plot.colour("ink"), size: 3.4 });
          panel.points(xs.slice(seen), ys.slice(seen), { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 3.8, width: 1.6 });
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { at: xs, read: ys, looks: all, name } = now.one;
        const { seen, lines } = all[now.look];
        const [i, x, truth] = [now.cursor, xs[now.cursor], ys[now.cursor]];
        plot.panels.main.cross(x);
        const said = Object.fromEntries(bench.results.map((r) => [r.short, i < seen ? NaN : says(lines[r.id], x)]));
        for (const [method, v] of Object.entries(said)) fill(method, v === v ? [v.toFixed(1), signed(v - truth, 1)] : ["", ""]);
        fill("What was read", [truth.toFixed(1), ""]);
        const where = `${name}, ${along.toLowerCase()}: ${+x.toFixed(1)}.`;
        if (i < seen) return show(`${truth.toFixed(1)} ${unit}, given`, `${where} Every method saw this reading.`);
        const known = Object.keys(said).filter((method) => said[method] === said[method]);
        if (!known.length) return show(`${truth.toFixed(1)} ${unit}`, `${where} Later than what was asked.`);
        const close = known.sort((a, b) => Math.abs(said[a] - truth) - Math.abs(said[b] - truth))[0];
        show(`${truth.toFixed(1)} ${unit}, hidden`, `${where} The closest is ${close}, with ${said[close].toFixed(1)} ${unit}.`);
      },
      point: (_, x) => { now.cursor = nearestIn(now.one.at, x); },
      step(dx) {
        if (!dx) return false;
        now.cursor = clamp(now.cursor + dx, 0, now.one.at.length - 1);
      },
    });
    // the lines to leave out at first are switched off, as a reader would
    [...at.controls.querySelectorAll("tbody button")].forEach((button, i) => bench.results[i] && !bench.shown.lines.includes(bench.results[i].id) && button.click());
    player(at.controls, {
      count: cases.length, first: bench.shown.case, name: "Case", pause: 1200, print: (k) => `${k + 1} of ${cases.length}, ${cases[k].name}`, visible: () => now.on && at.stage.isConnected,
      change: (k) => ((now.one = cases[k]), start(), plot.redraw()),
    });
    if (now.one.looks.length > 1) choice(at.controls, `How many ${every}`, now.one.looks.map(({ seen }, k) => [k, `${seen} ${every}`]), now.look, (k) => ((now.look = k), start(), plot.redraw()));
  };

  /** The error by how far ahead the reading lies; `leads` of the bench names the part of each. */
  PLOTS["error-by-lead"] = async (at) => {
    const { bench } = at;
    const { title, each } = bench.leads;
    const unit = unitOf(bench);
    const xs = each.map((lead) => lead.at);
    const reach = 0.04 * (xs.at(-1) - xs[0]);
    scoreLines(at, {
      label: `Error by ${title.toLowerCase()}`, xs, first: 0,
      x: () => axis({ from: xs[0] - reach, to: xs.at(-1) + reach, ticks: xs, minors: [], format: String, label: title }),
      key: (r, i) => `${r.id}.${each[i].part}.rmse`,
      title: `${bench.score.name} [${unit}]`, caption: "At the cursor", column: `${bench.score.name} [${unit}]`,
      where: (i, lines) => {
        const lead = best(lines, i);
        return [`${lines[lead][i].toFixed(2)} ${unit}`, `The smallest error, ${title.toLowerCase()}: ${xs[i]}. It is of ${lead}, over ${bench.metrics[`${each[i].part}.cells`]} readings.`];
      },
    });
  };

  const bySplit = (at, more) => {
    const { bench } = at;
    const xs = bench.splits.map((_, i) => i);
    scoreLines(at, {
      xs, first: (bench.shown.split ?? 1) - 1,
      x: (plot) => axis({ from: -0.3, to: xs.length - 0.7, ticks: xs, minors: [], format: (v) => (plot.narrow ? String(bench.splits[v]).replace(/^([A-Z])\w+ \d\d/, "$1 ’") : String(bench.splits[v])), label: bench.split_axis }),
      caption: `For the ${bench.split_name} at the cursor`, ...more,
    });
  };

  PLOTS["error-by-split"] = async (at) => {
    const { bench } = at;
    const [unit, part] = [unitOf(bench), bench.parts[0].id];
    bySplit(at, {
      label: `Error in each ${bench.split_name}`,
      key: (r, i) => `${r.id}.${part}.rmse_split_${i + 1}`,
      title: `${bench.score.name} [${unit}]`, column: `${bench.score.name} [${unit}]`,
      where: (i, lines) => {
        const [rival, ...others] = bench.results.map((r) => r.short);
        const ahead = others.map((name) => [name, lines[name].filter((v, k) => v < lines[rival][k]).length]);
        return [`${best(lines, i)} leads`, `${bench.split_says ?? `In the ${bench.split_name} from`} ${bench.splits[i]}, with ${lines[best(lines, i)][i].toFixed(2)} ${unit}. ${rival} is beaten in ${ahead.map(([name, k]) => `${k} of ${lines[rival].length} by ${name}`).join(", ")}.`];
      },
    });
  };

  /** A share of the truth that a method keeps, best at 1, in each split. */
  const keptBySplit = (at, { metric, label, title, from, say }) => {
    const { bench } = at;
    bySplit(at, {
      label: `${label}, in each ${bench.split_name}`,
      key: (r, i) => `${r.id}.${metric}_split_${i + 1}`, from, one: 1, title, column: title,
      where: (i, lines) => {
        const lead = best(lines, i, (v) => Math.abs(v - 1));
        return [`${lines[lead][i].toFixed(2)} by ${lead}`, `The closest to 1 in the ${bench.split_name} from ${bench.splits[i]}. ${say}`];
      },
    });
  };

  PLOTS["slope-kept"] = async (at) => keptBySplit(at, {
    metric: "slope_kept", label: "Slope of the answer along the front over the true slope", title: "Slope kept", from: 0.4,
    say: "At 1 the front is as steep as the true one. Below 1 it is blurred, and an RMSE can hide that.",
  });

  PLOTS["movement-kept"] = async (at) => keptBySplit(at, {
    metric: "movement_kept", label: "Movement of the guess inside the gaps over that of the readings", title: "Movement kept", from: 0,
    say: "At 1 the guess goes up and down as much as the readings did. Below 1 its peaks are too flat, and an RMSE can hide that.",
  });
}
