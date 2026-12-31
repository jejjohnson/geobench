/* The plots of a bench. Each is a function of PLOTS (../shared/common.js) under the name that
   the bench's record gives it, and fills the places in `at`: stage (the drawing), read (the
   value under the cursor), controls, and bench (the record with its scores in `metrics`).
   Maps, a filled record and a calibration curve read data/<bench>/*.json, which
   scripts/score_bench.py writes (for a report, its own scripts); the others need only the
   scores. */
"use strict";

{
  const { clamp, axis, field, paint, colourScale, colourBar, markBar, player, choice, dial, readout, seriesTable, onGround, date, Plot } = Geo;
  const { read, mapAxes, place, cellOf, walker, linePlot, tallness, nearestIn, signed, verdicts, amount, logScale } = Common;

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
  const scoreIn = (bench, result, part) => bench.metrics[`${result.id}.${part.id}.${bench.score.name.toLowerCase()}`];
  // a quantity without a unit gets no empty brackets
  const labelled = (text, unit) => (unit ? `${text} [${unit}]` : text);

  /** Buttons that choose whose answer a plot shows. An answer that arrives after another
      method was chosen is dropped, so a plot never shows one under the other's name. */
  function methodChoice(at, now, answer, change, results = at.bench.results) {
    let asked = now.result.id;
    choice(at.controls, "Method", results.map((r) => [r.id, r.short]), asked, async (id) => {
      asked = id;
      const result = results.find((r) => r.id === id);
      const values = await answer(result);
      if (asked !== id) return;
      Object.assign(now, { result, values });
      change();
    });
  }
  /** A day's map as the method got it, as it answered, the truth, and what the rival answered. */
  PLOTS["fill-maps"] = async (at) => {
    const { bench } = at;
    const data = await read(`${bench.id}/maps`);
    const [count, ny, nx] = data.truth.shape;
    const size = ny * nx;
    const { lon, lat } = data;
    const scale = colourScale(data.scale);
    const cut = (values, day) => Object.assign(values.slice(day * size, (day + 1) * size), { shape: [ny, nx] });
    const file = async (r) => (await read(`${bench.id}/fill-${r.id}`)).fill;
    const start = bench.shown.day ?? 0;
    const [rival, ...others] = bench.results;
    const now = { day: start, result: others[0], on: true };
    const rivalFill = await file(rival);
    now.values = await file(now.result);
    const maps = {};
    const redo = () => {
      const [truth, seen] = [cut(data.truth, now.day), cut(data.seen, now.day)];
      const [given, answer, beside] = [truth.slice(), cut(now.values, now.day), cut(rivalFill, now.day)];
      let [squares, hidden] = [0, 0];
      for (let i = 0; i < size; i++) {
        if (seen[i] === 1) answer[i] = beside[i] = truth[i];
        else {
          given[i] = NaN;
          squares += (answer[i] - truth[i]) ** 2;
          hidden++;
        }
      }
      Object.assign(given, { shape: [ny, nx] });
      maps.given = field(given, lon, lat, { kernel: "nearest" });
      maps.answer = field(answer, lon, lat);
      maps.rival = field(beside, lon, lat);
      maps.truth = field(truth, lon, lat);
      Object.assign(maps, { seen, error: hidden ? Math.sqrt(squares / hidden) : NaN, share: hidden / size });
    };
    redo();
    const unit = unitOf(bench);
    const plot = mapRow(at, {
      label: "The day’s map with its holes, the method’s answer, the truth and the rival’s answer",
      box: { lon, lat }, scale,
      visible: (on) => (now.on = on),
      views: [
        [() => "What the method got", () => maps.given],
        [() => `Answer: ${now.result.short}`, () => maps.answer, "The answer"],
        [() => "The truth", () => maps.truth],
        [() => `Rival: ${rival.short}`, () => maps.rival, "The rival"],
      ],
      say(x, y) {
        const i = cellOf(maps.truth, x, y);
        const [truth, guess, beside] = [maps.truth.values[i], maps.answer.values[i], maps.rival.values[i]];
        const day = `On ${date(data.days[now.day])}, ${Math.round(100 * maps.share)} % of the cells were hidden, and the method is off by ${maps.error.toFixed(2)} ${unit} there (RMSE).`;
        return maps.seen[i] === 1
          ? [`${truth.toFixed(1)} ${unit}, seen`, `${place(x, y)}. The method got this cell. ${day}`, truth]
          : [`Off by ${Math.abs(guess - truth).toFixed(1)} ${unit}`, `${place(x, y)}. ${now.result.short} says ${guess.toFixed(1)} ${unit}, ${rival.short} ${beside === beside ? `${beside.toFixed(1)} ${unit}` : "nothing"}, and it was ${truth.toFixed(1)} ${unit}. ${day}`, truth];
      },
    });
    player(at.controls, {
      count, first: start, name: "Day", print: (i) => date(data.days[i]), visible: () => now.on && at.stage.isConnected,
      change: (day) => ((now.day = day), redo(), plot.redraw()),
    });
    methodChoice(at, now, file, () => (redo(), plot.redraw()), others);
  };

  /** Where on the map the error sits, for the rival and one other method. */
  PLOTS["error-map"] = async (at) => {
    const { bench } = at;
    const data = await read(`${bench.id}/errors`);
    const { lon, lat } = data;
    const fields = Object.fromEntries(Object.entries(data.rmse).map(([id, values]) => [id, field(values, lon, lat, { kernel: data.kernel })]));
    const [rival, ...others] = bench.results;
    // a map of a few sections shows each as a column, as wide as the space between them
    const side = data.kernel ? (lon[1] - lon[0]) / (data.rmse[rival.id].shape[1] - 1) / 2 : 0;
    const row = data.kernel ? (lat[1] - lat[0]) / (data.rmse[rival.id].shape[0] - 1) / 2 : 0;
    let other = others[0];
    const unit = unitOf(bench);
    const plot = mapRow(at, {
      label: "Error of each cell over all the days, for two methods",
      box: { lon: [lon[0] - side, lon[1] + side], lat: [lat[0] - row, lat[1] + row] }, scale: colourScale(data.scale),
      views: [[() => rival.short, () => fields[rival.id]], [() => other.short, () => fields[other.id], "The other method"]],
      say(x, y) {
        const [a, b] = [rival, other].map((r) => fields[r.id].values[cellOf(fields[r.id], x, y)]);
        const better = a <= b ? [rival, a, other, b] : [other, b, rival, a];
        return [`${a.toFixed(2)} and ${b.toFixed(2)} ${unit}`, `${place(x, y)}, ${data.kernel ? "over all cycles and tries of the section drawn here as a column" : "over all days on which this cell was hidden"}. ${better[0].short} is closer here: ${better[1].toFixed(2)} ${unit} against ${better[3].toFixed(2)} ${unit} for ${better[2].short}.`, b];
      },
    });
    choice(at.controls, "The other method", others.map((r) => [r.id, r.short]), other.id, (id) => ((other = others.find((r) => r.id === id)), plot.redraw()));
  };

  /** A record with its gaps, and what the plots of one gap share: the days around it, the
      panel, the readings and the player that goes from gap to gap. */
  async function gapsOf(bench) {
    const record = await read(`${bench.id}/record`);
    const { start, readings, seen, gaps } = record;
    const { gap: first, around, axis: quantity } = bench.shown;
    const known = readings.filter((v) => v === v);
    const [low, high] = [known.reduce((a, b) => Math.min(a, b)), known.reduce((a, b) => Math.max(a, b))];
    return {
      ...record, first,
      windowOf(k) {
        const [a, b] = gaps[k];
        const [from, to] = [Math.max(a - around, 0), Math.min(b + around, readings.length - 1)];
        const at = Array.from({ length: to - from + 1 }, (_, i) => from + i);
        return {
          at, days: at.map((i) => start + i), length: b - a + 1, cursor: a - from + Math.floor((b - a) / 2),
          given: at.map((i) => (seen[i] === 1 ? readings[i] : NaN)),
          hidden: at.map((i) => (seen[i] === 1 || i < a || i > b ? NaN : readings[i])),
        };
      },
      panelOf(plot, days) {
        const left = plot.narrow ? 42 : 58;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 }, axis({ from: days[0], to: days.at(-1), kind: "time" }), axis({ from: low - 1, to: high + 1, label: labelled(quantity, unitOf(bench)) }));
        panel.grid();
        return panel;
      },
      markReadings(plot, panel, { days, given, hidden }) {
        panel.points(days, given, { fill: plot.colour("ink"), size: 2.8 });
        panel.points(days, hidden, { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 3.4, width: 1.6 });
      },
      playerOf: (at, now, change) => player(at.controls, {
        count: gaps.length, first, name: "Gap", pause: 1200, change, visible: () => now.on && at.stage.isConnected,
        print: (k) => `${k + 1} of ${gaps.length}, ${date(start + gaps[k][0])}`,
      }),
    };
  }

  /** A gap of a record with what every method put in it, the range of one of them, and what
      was read there. */
  PLOTS["filled-gap"] = async (at) => {
    const { bench } = at;
    const [record, ...fills] = await Promise.all([gapsOf(bench), ...bench.results.map((r) => read(`${bench.id}/fill-${r.id}`))]);
    const { seen, share, half } = record;
    const unit = unitOf(bench);
    const { colours, dashed } = looks(bench);
    const names = bench.results.map((r) => r.short);
    const ranged = names.filter((_, k) => fills[k].spread);
    const now = { on: true, range: ranged[0] };
    const percent = `${Math.round(100 * share)} %`;
    const redo = (k) => {
      const cut = record.windowOf(k);
      const { at, given, hidden } = cut;
      // a method keeps the readings it was given, so its line starts and ends on one
      const lines = Object.fromEntries(names.map((name, m) => [name, at.map((i, j) => (seen[i] === 1 ? given[j] : fills[m].fill[i]))]));
      const spread = Object.fromEntries(ranged.map((name) => [name, at.map((i) => (seen[i] === 1 ? 0 : fills[names.indexOf(name)].spread[i]))]));
      const errors = Object.fromEntries(names.map((name) => {
        const squares = lines[name].map((v, j) => (v - hidden[j]) ** 2).filter((v) => v === v);
        return [name, Math.sqrt(squares.reduce((x, y) => x + y, 0) / squares.length)];
      }));
      Object.assign(now, cut, { lines, spread, errors });
    };
    redo(record.first);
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
        const { days, given, lines, spread } = now;
        const panel = record.panelOf(plot, days);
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
          record.markReadings(plot, panel, now);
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
    record.playerOf(at, now, (k) => (redo(k), plot.redraw()));
    if (ranged.length > 1) choice(at.controls, "Whose range", ranged.map((name) => [name, `Range: ${name}`]), now.range, (name) => ((now.range = name), plot.redraw()));
  };

  /** One gap again, with whole paths that a method holds possible: each should go up and down
      as the readings did, which their mean does not. */
  PLOTS["possible-paths"] = async (at) => {
    const { bench } = at;
    const drawn = bench.results.filter((r) => Number.isFinite(bench.metrics[`${r.id}.draws_movement_kept`]));
    const record = await gapsOf(bench);
    const { gaps, readings, seen } = record;
    const size = readings.length;
    const unit = unitOf(bench);
    const { colours } = looks(bench);
    const load = async (r) => {
      const [{ fill }, { paths }] = await Promise.all([read(`${bench.id}/fill-${r.id}`), read(`${bench.id}/paths-${r.id}`)]);
      return { fill, paths };
    };
    const now = { result: drawn[0], gap: record.first, count: 5, on: true, chosen: 0 };
    now.values = await load(now.result);
    const most = now.values.paths.shape[0];
    const redo = () => {
      const [a, b] = gaps[now.gap];
      const cut = record.windowOf(now.gap);
      const { fill, paths } = now.values;
      // a path starts and ends on the readings at both sides of the gap
      const inside = (i) => i >= a - 1 && i <= b + 1;
      const line = (values, shift = 0) => cut.at.map((i) => (inside(i) ? (seen[i] === 1 ? readings[i] : values[shift + i]) : NaN));
      Object.assign(now, cut, { mean: line(fill), paths: Array.from({ length: most }, (_, k) => line(paths, k * size)) });
    };
    redo();
    const show = readout(at.read);
    const spanOf = (line) => {
      const own = line.filter((v, j) => now.hidden[j] === now.hidden[j]);
      return Math.max(...own) - Math.min(...own);
    };
    const plot = new Plot(at.stage, {
      label: "One gap of the record with paths that the method holds possible, their mean, and what was read", stretch: true,
      seen: (on) => (now.on = on),
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.6, 420, 560)),
      draw(plot) {
        const { days, given, mean, paths, count, result } = now;
        const panel = record.panelOf(plot, days);
        const tone = onGround(colours[result.short], at.stage);
        panel.clip(() => {
          for (let k = 0; k < count; k++) panel.line(days, paths[k], { colour: tone, width: 1.3, alpha: 0.65 });
          panel.line(days, given, { colour: plot.colour("soft"), width: 1.4 });
          panel.line(days, mean, { colour: tone, width: 3.2 });
          record.markReadings(plot, panel, now);
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { cursor: j, days, given, hidden, mean, paths, chosen, length, result } = now;
        const { main } = plot.panels;
        const own = paths[chosen];
        main.clip(() => main.line(days, own, { colour: plot.colour("hot"), width: 3 }));
        main.cross(days[j]);
        const truth = given[j] === given[j] ? given[j] : hidden[j];
        const read = truth === truth ? `${truth.toFixed(1)} ${unit} was read` : "nobody measured";
        const kept = (name) => `${Math.round(100 * bench.metrics[`${result.id}.${name}`])} %`;
        const values = own[j] === own[j] ? `the marked path has ${own[j].toFixed(1)} ${unit}, the mean ${mean[j].toFixed(1)} ${unit}, and ` : "";
        show(`${spanOf(own).toFixed(1)} ${unit} up and down`, `On ${date(days[j])}, ${values}${read}. In the ${length} days of this gap the marked path covers ${spanOf(own).toFixed(1)} ${unit} from its lowest to its highest day, the mean ${spanOf(mean).toFixed(1)}, and the readings ${spanOf(hidden).toFixed(1)}. Over all gaps, a path of this method moves ${kept("draws_movement_kept")} as much as the readings, and the mean ${kept("movement_kept")}.`);
      },
      point(_, x, y) {
        now.cursor = nearestIn(now.days, x);
        const away = (k) => Math.abs(now.paths[k][now.cursor] - y);
        if (away(0) === away(0)) now.chosen = Array.from({ length: now.count }, (_, k) => k).reduce((a, b) => (away(b) < away(a) ? b : a));
      },
      step(dx, dy) {
        now.cursor = clamp(now.cursor + dx, 0, now.days.length - 1);
        now.chosen = (now.chosen + Math.sign(dy) + now.count) % now.count;
      },
    });
    record.playerOf(at, now, (k) => ((now.gap = k), redo(), plot.redraw()));
    dial(at.controls, { name: "Paths to draw", low: 1, high: most, step: 1, value: now.count, print: String, change: (v) => (Object.assign(now, { count: v, chosen: Math.min(now.chosen, v - 1) }), plot.redraw()) });
    if (drawn.length > 1) methodChoice(at, now, load, () => (redo(), plot.redraw()), drawn);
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
  function scoreLines(at, { label, xs, x, key, title, from = 0, one, caption, column, where, first, results = at.bench.results, print = (v) => amount(v) }) {
    const { bench } = at;
    const lines = {};
    let top = 0;
    const redo = () => {
      for (const r of results) lines[r.short] = xs.map((_, i) => bench.metrics[key(r, i)] ?? NaN);
      top = Math.max(one ?? 0, ...Object.values(lines).flat().filter(Number.isFinite));
    };
    redo();
    const all = looks(bench);
    const names = results.map((r) => r.short);
    const colours = Object.fromEntries(names.map((name) => [name, all.colours[name]]));
    const dashed = all.dashed.filter((name) => names.includes(name));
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
      cells: (name, i) => [Number.isFinite(lines[name][i]) ? print(lines[name][i]) : "not run"],
      read: (i) => where(i, lines),
    });
    // for a plot whose `key` depends on a choice
    return () => (redo(), drawn.plot.redraw());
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
      title: labelled(bench.score.name, unit), caption: "For the group at the cursor", column: labelled(bench.score.name, unit),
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
    const { along, axis: quantity, unit, every, digits = 1 } = bench.shown;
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
        const low = 1.06 * Math.min(0, ...ys, ...drawn.flatMap((r) => lines[r.id].says));
        const margin = 0.02 * (xs.at(-1) - xs[0]);
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 54 }, axis({ from: xs[0] - margin, to: xs.at(-1) + margin, label: along }), axis({ from: low, to: 1.06 * top, label: quantity }));
        panel.grid();
        panel.clip(() => {
          const border = (xs[seen - 1] + xs[seen]) / 2;
          panel.line([border, border], [low, 1.06 * top], { colour: plot.colour("soft"), width: 1.4, dash: [3, 4] });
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
        for (const [method, v] of Object.entries(said)) fill(method, v === v ? [v.toFixed(digits), signed(v - truth, digits)] : ["", ""]);
        fill("What was read", [truth.toFixed(digits), ""]);
        const where = `${name}, ${along.toLowerCase()}: ${+x.toFixed(1)}.`;
        if (i < seen) return show(`${truth.toFixed(digits)} ${unit}, given`, `${where} Every method saw this reading.`);
        const known = Object.keys(said).filter((method) => said[method] === said[method]);
        if (!known.length) return show(`${truth.toFixed(digits)} ${unit}`, `${where} Later than what was asked.`);
        const close = known.sort((a, b) => Math.abs(said[a] - truth) - Math.abs(said[b] - truth))[0];
        show(`${truth.toFixed(digits)} ${unit}, hidden`, `${where} The closest is ${close}, with ${said[close].toFixed(digits)} ${unit}.`);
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

  /** One dot for each reading and method: what was said against what was read. curves.json
      lists the readings: their `name`, `read`, and what each method `says`. A method that is
      `like` another one has open dots. For records of some hundred readings; `predicted-against-read` counts the answers of large ones. */
  PLOTS["answers-one-by-one"] = async (at) => {
    const { bench } = at;
    const readings = await read(`${bench.id}/curves`);
    const { axis: quantity, unit, digits = 0 } = bench.shown;
    const { colours, dashed } = looks(bench);
    const byName = Object.fromEntries(bench.results.map((r) => [r.short, r.id]));
    const shown = new Set(bench.results.map((r) => r.id));
    const show = readout(at.read);
    const by = readings.map((_, i) => i).sort((a, b) => readings[a].read - readings[b].read);
    let k = by.length >> 1;
    const fill = seriesTable(at.controls, {
      caption: "At the reading under the cursor. Select a method to hide or show it.", columns: [`Said [${unit}]`, "Minus the reading"],
      rows: Object.assign(bench.results.map((r) => ({ name: r.short, colour: colours[r.short], mark: dashed.includes(r.short) ? "ring" : "dot" })), { heading: "Method" }),
      toggle: (name, on) => (shown[on ? "add" : "delete"](byName[name]), plot.redraw()),
    });
    const side = (width) => Math.min(width - (width < 520 ? 52 : 70) - 14, clamp(innerHeight * 0.66, 380, 580));
    const plot = new Plot(at.stage, {
      label: "What each method said against what was read, a dot for each reading",
      height: (width) => side(width) + 60,
      draw(plot) {
        const box = side(plot.width);
        const drawn = bench.results.filter((r) => shown.has(r.id));
        const all = [...readings.map((one) => one.read), ...drawn.flatMap((r) => readings.map((one) => one.says[r.id]))];
        const [least, most] = [Math.min(...all), Math.max(...all)];
        const room = 0.04 * (most - least);
        const line = (label) => axis({ from: least - room, to: most + room, label });
        const panel = plot.panel("main", { left: plot.narrow ? 52 : 70, top: 10, width: box, height: box }, line(`Read: ${quantity}`), line("Said by the method"));
        panel.grid();
        panel.line([least - room, most + room], [least - room, most + room], { colour: plot.colour("ink"), width: 1.6 });
        for (const r of [...drawn].reverse()) panel.points(readings.map((one) => one.read), readings.map((one) => one.says[r.id]), dashed.includes(r.short) ? { fill: plot.colour("ground"), edge: onGround(colours[r.short], at.stage), size: 3.2, width: 1.4 } : { fill: onGround(colours[r.short], at.stage), edge: plot.colour("ground"), size: 3.6, width: 0.8 });
        panel.frame({ box: false });
      },
      over(plot) {
        const { name, read: truth, says } = readings[by[k]];
        const { main } = plot.panels;
        main.cross(truth);
        for (const r of bench.results) {
          fill(r.short, [says[r.id].toFixed(digits), signed(says[r.id] - truth, digits)]);
          if (shown.has(r.id)) main.points([truth], [says[r.id]], { fill: onGround(colours[r.short], at.stage), edge: plot.colour("ink"), size: 5.6, width: 1.6 });
        }
        const close = bench.results.reduce((a, r) => (Math.abs(says[r.id] - truth) < Math.abs(says[a.id] - truth) ? r : a));
        show(`${truth.toFixed(digits)} ${unit}`, `read on ${name}. The closest is ${close.short}, with ${says[close.id].toFixed(digits)} ${unit}.`);
      },
      point: (_, x) => { k = nearestIn(by.map((i) => readings[i].read), x); },
      step(dx) {
        if (!dx) return false;
        k = clamp(k + dx, 0, by.length - 1);
      },
    });
    // the methods to leave out at first are switched off, as a reader would
    if (bench.shown.lines) [...at.controls.querySelectorAll("tbody button")].forEach((button, i) => !bench.shown.lines.includes(bench.results[i].id) && button.click());
  };

  /** A record around one rise after another, with every alarm: those that caught the rise,
      those that were false, and those that came while the flood was passing. */
  PLOTS["flagged-record"] = async (at) => {
    const { bench } = at;
    const { start, minutes, levels, usual, moments, alarms, delays } = await read(`${bench.id}/record`);
    const { moment: first, around_h: around, axis: quantity } = bench.shown;
    const { unit } = bench.shown;
    const { colours } = looks(bench);
    const days = new Float64Array(minutes.length);
    let sum = start;
    minutes.forEach((step, i) => (days[i] = (sum += step) / 1440));
    // a method that never raises an alarm has no row
    const flagging = bench.results.filter((r) => bench.parts.some((part) => alarms[part.id]?.[r.id]?.length));
    const now = { on: true, part: bench.parts[0].id };
    const redo = (k) => {
      const moment = moments[k];
      const [from, to] = [days[moment.from] - around / 24, days[moment.to] + around / 24];
      const own = Array.from(days.keys()).filter((i) => days[i] >= from && days[i] <= to);
      Object.assign(now, { moment, from, to, own, rise: moments.slice(0, k).filter((m) => m.rise).length, cursor: moment.from });
    };
    redo(first);
    const clock = (day) => `${date(day)}, ${new Date(Math.round(day * 1440) * 60000).toISOString().slice(11, 16)} UTC`;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "What each method said here", columns: ["The rise", "False alarms"],
      rows: Object.assign(flagging.map((r) => ({ name: r.short, colour: colours[r.short], mark: "ring" })), { heading: "Method" }),
    });
    // a method has no alarms in a part that it was not run on
    const inside = (r) => (alarms[now.part][r.id] ?? []).filter(([i]) => days[i] >= now.from && days[i] <= now.to);
    const plot = new Plot(at.stage, {
      label: "The level of the water around one rise, and the alarms that each method raised", stretch: true,
      seen: (on) => (now.on = on),
      height: (width) => (width < 520 ? 420 : clamp(innerHeight * 0.62, 440, 580)),
      draw(plot) {
        const { own, from, to } = now;
        const left = plot.narrow ? 46 : 62;
        const width = plot.width - left - 14;
        const rows = 24 * flagging.length + 12;
        const x = () => axis({ from, to, kind: "time" });
        const seen = own.flatMap((i) => [levels[i], usual[i]]).filter((v) => v === v);
        const [low, high] = [Math.min(...seen), Math.max(...seen)];
        // a quiet stretch is not blown up until its noise looks like a flood
        const room = Math.max(0.08 * (high - low), (0.6 - (high - low)) / 2);
        const water = plot.panel("main", { left, top: 10, width, height: plot.height - rows - 72 }, x(), axis({ from: low - room, to: high + room, label: labelled(quantity, unit) }));
        const lanes = plot.panel("alarms", { left, top: plot.height - rows - 44, width, height: rows }, x(), axis({ from: flagging.length - 0.4, to: -0.6, ticks: [], minors: [] }));
        const shade = (panel) => moments.filter((m) => m.rise).forEach((m) => {
          const ends = [days[m.from], days[m.to]];
          panel.band(ends, [panel.y.low, panel.y.low], [panel.y.high, panel.y.high], { colour: plot.colour("soft"), alpha: 0.2 });
        });
        for (const panel of [water, lanes]) panel.grid(), panel.clip(() => shade(panel));
        const hours = own.map((i) => days[i]);
        water.clip(() => {
          water.line(hours, own.map((i) => usual[i]), { colour: plot.colour("soft"), width: 1.6, dash: [6, 5] });
          water.line(hours, own.map((i) => levels[i]), { colour: plot.colour("ink"), width: 2 });
          water.points(hours, own.map((i) => levels[i]), { fill: plot.colour("ink"), size: 2.4 });
        });
        flagging.forEach((r, k) => {
          const tone = onGround(colours[r.short], at.stage);
          for (const [i, state] of inside(r)) {
            if (state > 0) lanes.points([days[i]], [k], { fill: tone, edge: plot.colour("ground"), size: 7 });
            else lanes.points([days[i]], [k], { edge: state ? tone : plot.colour("soft"), size: 5.5, width: 2 });
          }
        });
        water.frame({ box: false, x: false });
        lanes.frame({ box: false, y: false });
      },
      over(plot) {
        const { cursor: i, part, moment, rise } = now;
        for (const panel of Object.values(plot.panels)) panel.cross(days[i]);
        plot.panels.main.points([days[i]], [levels[i]], { fill: plot.colour("ink"), edge: plot.colour("ground"), size: 5.5, width: 2 });
        for (const r of flagging) {
          const ran = delays[part][r.id];
          if (!ran) {
            fill(r.short, ["not run", "not run"]);
            continue;
          }
          let said = "none here";
          if (moment.rise) {
            const late = ran[rise];
            said = late === null ? "missed" : late < 0.05 ? "caught at once" : `caught after ${late.toFixed(0)} h`;
          }
          fill(r.short, [said, String(inside(r).filter(([, state]) => state < 0).length)]);
        }
        const above = levels[i] - usual[i];
        const raised = flagging.filter((r) => alarms[part][r.id]?.some(([j]) => j === i)).map((r) => r.short);
        show(`${levels[i].toFixed(2)} ${unit}`, `On ${clock(days[i])}${above === above ? `, ${Math.abs(above).toFixed(2)} ${unit} ${above < 0 ? "below" : "above"} the median of the day before` : ""}. ${raised.length ? `Alarm: ${raised.join(", ")}.` : "No alarm in this hour."}`);
      },
      point: (_, x) => { now.cursor = now.own[nearestIn(now.own.map((i) => days[i]), x)]; },
      step(dx) {
        if (!dx) return false;
        now.cursor = clamp(now.cursor + dx, now.own[0], now.own.at(-1));
      },
    });
    at.controls.append(Object.assign(document.createElement("p"), { className: "dim small", textContent: "Shaded: from the start of a rise to its crest. A filled dot caught the rise, a ring was a false alarm, and a grey ring is neither: the flood was still passing. Dashed: the median of the day before." }));
    player(at.controls, {
      count: moments.length, first, name: "Moment", pause: 1600, visible: () => now.on && at.stage.isConnected,
      print: (k) => `${k + 1} of ${moments.length}, ${moments[k].rise ? "rise" : "false alarm"} on ${date(Math.floor(days[moments[k].from]), "short")}`,
      change: (k) => (redo(k), plot.redraw()),
    });
    choice(at.controls, "Which part", bench.parts.map((x) => [x.id, x.label]), now.part, (id) => ((now.part = id), plot.redraw()));
  };

  /** A dot for each method and part: how much it caught against how often it was wrong. */
  PLOTS["hits-and-precision"] = async (at) => {
    const { bench } = at;
    const { metrics, parts } = bench;
    const { colours, dashed } = looks(bench);
    const total = metrics[`${parts[0].id}.cells`];
    const all = bench.results.flatMap((r) => parts.map((part, k) => {
      const of = (name) => metrics[`${r.id}.${part.id}.${name}`];
      return { r, part, k, caught: of("caught"), wrong: of("false_alarms"), right: of("precision"), late: of("delay_h"), loss: scoreIn(bench, r, part) };
    })).filter((one) => one.caught !== undefined);
    const now = { one: all.find((x) => x.r !== bench.results[0]) ?? all[0] };
    // how a dot says which part it is from
    const marks = [
      { name: "Filled dot", look: (tone, ground) => ({ fill: tone, edge: ground, size: 7 }) },
      { name: "Ring", look: (tone, ground) => ({ fill: ground, edge: tone, size: 6, width: 2.4 }) },
      { name: "Small dot", look: (tone, ground) => ({ fill: tone, edge: ground, size: 4.5 }) },
    ];
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "In the part of the dot under the cursor", columns: [`Caught of ${total}`, "False alarms", "Alarms that were right"],
      rows: Object.assign(bench.results.map((r) => ({ name: r.short, colour: colours[r.short], mark: "ring" })), { heading: "Method" }),
    });
    const most = Math.max(...all.map((one) => one.wrong));
    const plot = new Plot(at.stage, {
      label: "Rises caught against false alarms, a dot for each method and part",
      height: (width) => (width < 520 ? 380 : clamp(innerHeight * 0.55, 400, 520)),
      draw(plot) {
        const left = plot.narrow ? 46 : 62;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 64 }, axis({ from: -0.06 * most, to: 1.08 * most, label: "False alarms" }), axis({ from: -0.06 * total, to: 1.06 * total, label: `Caught, of ${total}` }));
        panel.grid();
        for (const r of bench.results) {
          const tone = onGround(colours[r.short], at.stage);
          const own = all.filter((one) => one.r === r);
          panel.line(own.map((one) => one.wrong), own.map((one) => one.caught), { colour: tone, width: 1.6, dash: [5, 4] });
          for (const { k, wrong, caught } of own) panel.points([wrong], [caught], marks[k].look(tone, plot.colour("ground")));
          // it shares its colour with another result, so its dots have a hole
          if (dashed.includes(r.short)) panel.points(own.map((one) => one.wrong), own.map((one) => one.caught), { fill: plot.colour("ground"), size: 2.6 });
        }
        panel.frame({ box: false });
      },
      over(plot) {
        const { one } = now;
        plot.panels.main.ring(one.wrong, one.caught);
        for (const r of bench.results) fill(r.short, ["not run", "not run", "not run"]);
        for (const x of all.filter((x) => x.part === one.part)) fill(x.r.short, [String(x.caught), String(x.wrong), x.right === undefined && !x.wrong ? "none raised" : `${(x.right ?? 0).toFixed(0)} %`]);
        const late = one.late === undefined ? "It raised no alarm that caught a rise." : `Its alarms came ${one.late.toFixed(1)} h after the start on average, and ${one.right.toFixed(0)} % of them were right.`;
        show(`${one.caught} of ${total} caught, ${one.wrong} false`, `${one.r.short}. ${one.part.label}. ${late} ${bench.score.name}: ${amount(one.loss, unitOf(bench))}.`);
      },
      point(panel, x, y) {
        const away = (one) => Math.hypot(panel.px(one.wrong) - panel.px(x), panel.py(one.caught) - panel.py(y));
        now.one = all.reduce((a, b) => (away(b) < away(a) ? b : a));
      },
      step(dx, dy) {
        const step = Math.sign(dx || dy);
        now.one = all[(all.indexOf(now.one) + step + all.length) % all.length];
      },
    });
    at.controls.append(Object.assign(document.createElement("p"), { className: "dim small", textContent: `Up and to the left is better. ${parts.map((part, k) => `${marks[k].name}: ${part.label[0].toLowerCase()}${part.label.slice(1)}`).join(". ")}.${dashed.length ? ` With a hole: ${dashed.join(", ")}.` : ""}` }));
  };

  /** The error by how far ahead the reading lies; `leads` of the bench names the part of each. */
  PLOTS["score-by-lead"] = async (at) => {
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
    return scoreLines(at, {
      xs, first: (bench.shown.split ?? 1) - 1,
      x: (plot) => axis({ from: -0.3, to: xs.length - 0.7, ticks: xs, minors: [], format: (v) => (plot.narrow ? String(bench.splits[v]).replace(/^([A-Z])\w+ \d\d/, "$1 ’") : String(bench.splits[v])), label: bench.split_axis }),
      caption: `For the ${bench.split_name} at the cursor`, ...more,
    });
  };

  PLOTS["error-by-split"] = async (at) => {
    const { bench } = at;
    const unit = unitOf(bench);
    const marked = bench.parts.filter((x) => x.main);
    let part = marked[0] ?? bench.parts[0];
    const redraw = bySplit(at, {
      label: `Error in each ${bench.split_name}`,
      key: (r, i) => `${r.id}.${part.id}.${bench.score.name.toLowerCase()}_split_${i + 1}`,
      title: labelled(bench.score.name, unit), column: labelled(bench.score.name, unit),
      where: (i, lines) => {
        const [rival, ...others] = bench.results.map((r) => r.short);
        // a method that this part did not run beat no one, and is not said to have lost
        const ahead = others.filter((name) => lines[name].some(Number.isFinite)).map((name) => [name, lines[name].filter((v, k) => v < lines[rival][k]).length]);
        return [`${best(lines, i)} leads`, `${marked.length > 1 ? `${part.label}, in the ${bench.split_name} from` : bench.split_says ?? `In the ${bench.split_name} from`} ${bench.splits[i]}, with ${amount(lines[best(lines, i)][i], unit)}. ${rival} is beaten in ${ahead.map(([name, k]) => `${k} of ${lines[rival].length} by ${name}`).join(", ")}.`];
      },
    });
    if (marked.length > 1) choice(at.controls, "Which part", marked.map((x) => [x.id, x.label]), part.id, (id) => ((part = marked.find((x) => x.id === id)), redraw()));
  };

  /** How many of the hidden readings the range holds, split by split. */
  PLOTS["coverage-by-split"] = async (at) => {
    const { bench } = at;
    const { share } = await read(`${bench.id}/record`);
    const stated = Math.round(100 * share);
    const ranged = bench.results.filter((r) => Number.isFinite(bench.metrics[`${r.id}.inside`]));
    const title = `Inside the ${stated} % range [%]`;
    bySplit(at, {
      label: `How many of the hidden readings the ${stated} % range holds, in each ${bench.split_name}`,
      results: ranged, key: (r, i) => `${r.id}.inside_split_${i + 1}`, one: stated, title, column: title,
      print: (v) => `${v.toFixed(0)} %`,
      where: (i, lines) => [`${bench.split_name[0].toUpperCase()}${bench.split_name.slice(1)} from ${bench.splits[i]}`, `${ranged.map((r) => `The ${stated} % range of ${r.short} holds ${lines[r.short][i].toFixed(0)} % of the hidden readings`).join(". ")}. On the level line a range keeps its promise, and below it the range is overconfident.`],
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

  const wholeDays = ({ metrics }) => `${metrics["whole.days"].toFixed(0)} of ${metrics["whole.of"].toFixed(0)}`;
  /** Which splits have no whole map from every method, in words. */
  const leftOut = (bench) => {
    const [rival] = bench.results;
    const gone = bench.splits.filter((_, k) => !Number.isFinite(bench.metrics[`${rival.id}.front_moved_split_${k + 1}`]));
    return gone.length ? `, without the ${bench.split_name} from ${gone.join(" and ")}, where a method left cells empty` : "";
  };

  /** How far each method moved the front, against how sharp it left it: a large dot for all
      days and a small one for each split. Its best place is no move, as sharp as the truth. */
  PLOTS["front-position"] = async (at) => {
    const { bench } = at;
    const { colours, dashed } = looks(bench);
    const dots = [];
    for (const r of bench.results) {
      const add = (suffix, when, size) => {
        const [x, y] = ["front_moved", "sharpness"].map((name) => bench.metrics[`${r.id}.${name}${suffix}`]);
        if (Number.isFinite(x)) dots.push({ x, y, when, size, name: r.short, whole: !suffix, share: bench.metrics[`${r.id}.front_moved_days${suffix}`] });
      };
      add("", `over ${wholeDays(bench)} days`, 9);
      bench.splits.forEach((name, k) => add(`_split_${k + 1}`, `in the ${bench.split_name} from ${name}`, 4.5));
    }
    const whole = dots.filter((d) => d.whole);
    const now = { i: dots.indexOf(whole[1] ?? whole[0]) };
    const hidden = new Set();
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: `Over the days that every method filled${leftOut(bench)}. Select a method to hide or show it.`,
      columns: ["Front moved [km]", "Days moved", "Sharpness"],
      rows: Object.assign(bench.results.map((r) => ({ name: r.short, colour: colours[r.short], mark: dashed.includes(r.short) ? "ring" : "dot" })), { heading: "Method" }),
      toggle: (name, on) => (hidden[on ? "delete" : "add"](name), plot.redraw()),
    });
    const [far, least, most] = [Math.max(...dots.map((d) => d.x)), Math.min(1, ...dots.map((d) => d.y)), Math.max(1, ...dots.map((d) => d.y))];
    const plot = new Plot(at.stage, {
      label: "How far each method moved the front, against how sharp it left it", stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.66, 440, 580)),
      draw(plot) {
        const left = plot.narrow ? 46 : 62;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 16, height: plot.height - 62 }, axis({ from: -0.04 * far, to: 1.06 * far, label: "Mean move of the front [km]" }), axis({ from: least - 0.07, to: most + 0.07, label: "Sharpness, over the true one" }));
        panel.grid();
        panel.line([panel.x.low, panel.x.high], [1, 1], { colour: plot.colour("ink"), width: 1.4 });
        panel.clip(() => {
          for (const d of [...dots].sort((a, b) => a.whole - b.whole)) {
            if (hidden.has(d.name)) continue;
            const tone = onGround(colours[d.name], at.stage);
            // a result that shares a colour is drawn hollow
            const hollow = dashed.includes(d.name);
            panel.points([d.x], [d.y], { fill: hollow ? plot.colour("ground") : tone, edge: hollow ? tone : plot.colour("ground"), size: d.size, width: hollow ? 2.4 : 1 });
          }
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const d = dots[now.i];
        plot.panels.main.ring(d.x, d.y);
        for (const { name, x, y, share } of whole) fill(name, [x.toFixed(1), `${share.toFixed(0)} %`, y.toFixed(2)]);
        show(`${d.x.toFixed(1)} km, ${d.y.toFixed(2)} times as sharp`, `${d.name}, ${d.when}. A day's move is the shift of the whole map, in whole cells, that best lines up its slopes with the true ones, and it was not zero on ${d.share.toFixed(0)} % of the days. At 0 km and 1 the front is in the right place and as steep as the true one. Above 1 there are slopes that the true maps do not have, for example along the edge of a cloud.`);
      },
      point(panel, x, y) {
        const shown = dots.map((d, i) => i).filter((i) => !hidden.has(dots[i].name));
        const away = (i) => Math.hypot(panel.px(dots[i].x) - panel.px(x), panel.py(dots[i].y) - panel.py(y));
        if (shown.length) now.i = shown.reduce((a, b) => (away(b) < away(a) ? b : a));
      },
      step(dx, dy) { now.i = (now.i + (dx || dy) + dots.length) % dots.length; },
    });
  };

  /** The power of the filled maps at each wavelength, beside that of the true ones. */
  PLOTS["wavenumber-spectrum"] = async (at) => {
    const { bench } = at;
    const { wavenumber, power } = await read(`${bench.id}/spectrum`);
    const { colours, dashed } = looks(bench);
    const truth = "The truth";
    const lines = { [truth]: power.truth, ...Object.fromEntries(bench.results.map((r) => [r.short, power[r.id]])) };
    const values = Object.values(lines).flat();
    const unit = `${unitOf(bench)}² per cycle/km`;
    const times = (ratio) => (ratio < 10 ? ratio.toFixed(2) : ratio.toFixed(0));
    linePlot(at, {
      label: "Power of the filled maps and of the true ones by wavenumber, on log axes",
      xs: wavenumber, first: nearestIn(wavenumber, 1 / (bench.shown.wavelength ?? 70)),
      x: () => axis({ from: 0.93 * wavenumber[0], to: 1.05 * wavenumber.at(-1), kind: "log", label: "Wavenumber [cycles/km]" }),
      inverse: { ticks: bench.wavelengths, label: "Wavelength [km]" },
      colours: { [truth]: "#191919", ...colours }, dashed,
      panels: [{ lines, y: () => axis({ from: 0.7 * Math.min(...values), to: 1.4 * Math.max(...values), kind: "log", label: `Power [${unit}]` }) }],
      caption: "At the wavelength of the cursor. Select a name to hide or show its line.", columns: ["Power", "Over the true one"], heading: "Map",
      cells: (name, i) => [Common.small(lines[name][i]), name === truth ? "" : times(lines[name][i] / power.truth[i])],
      read(i) {
        const [rival] = bench.results;
        const ratio = power[rival.id][i] / power.truth[i];
        return [`${(1 / wavenumber[i]).toFixed(0)} km`, `At this wavelength the maps of ${rival.short} hold ${times(ratio)} times the power of the true ones. Below 1 a map is too smooth there. Above 1 it holds structure that the true maps do not have, ${bench.metrics["whole.days"] ? `such as a step along the edge of a cloud. Mean over ${wholeDays(bench)} days${leftOut(bench)}.` : `such as a step beside a visit. Mean over ${bench.metrics.cycles} cycles of ${bench.metrics.sections} sections.`}`];
      },
    });
  };

  /* ---------- profiles ---------- */

  const DEPTHS = [0, 50, 200, 500, 1000, 2000];
  /** Depth downwards, with more room near the surface, or only the upper part of it. */
  const depthAxis = (bottom, near) => axis(near
    ? { from: bottom, to: 0, format: String, label: "Pressure [dbar]" }
    : { from: bottom, to: 0, kind: "sqrt", ticks: DEPTHS, minors: [10, 20, 30, 40, 100, 150, 300, 400, 600, 700, 800, 900, 1250, 1500, 1750], format: String, label: "Pressure [dbar]" });
  /** The readings of every profile, and what each method gave for them, loaded when asked. */
  async function profilesOf(bench) {
    const data = await read(`${bench.id}/profiles`);
    const { starts } = data;
    const size = data.truth.length;
    const cut = (values, p, draw = 0) => Array.from(values.subarray(draw * size + starts[p], draw * size + starts[p + 1]));
    const answer = (r) => read(`${bench.id}/answer-${r.id}`);
    const valuesOf = async (r) => (await answer(r)).value;
    const name = (p) => `${p + 1} of ${data.days.length}, ${date(data.days[p])}`;
    return { data, cut, answer, valuesOf, name };
  }
  const drawDial = (at, data, first, change) => dial(at.controls, { name: "Random draw of the readings to learn from", low: 1, high: data.draws, step: 1, value: first, print: (v) => `${v} of ${data.draws}`, change });

  /** The sections of a bench: what was true, and for a method its maps, their spread and the
      boxes it visited, one try after the other. `cut` takes one section of one try, with a row
      for each box. */
  async function sectionsOf(bench) {
    const data = await read(`${bench.id}/sections`);
    const [sections, cycles, boxes] = data.truth.shape;
    const cut = (values, section, one = 0) => {
      const start = (one * sections + section) * cycles * boxes;
      const out = new Float32Array(boxes * cycles);
      for (let t = 0; t < cycles; t++) for (let b = 0; b < boxes; b++) out[b * cycles + t] = values[start + t * boxes + b];
      return Object.assign(out, { shape: [boxes, cycles] });
    };
    const answer = (r) => read(`${bench.id}/answer-${r.id}`);
    data.draws = bench.metrics.tries;
    return { data, cut, answer, valuesOf: async (r) => (await answer(r)).value };
  }
  // the result that a page starts with, the one after the rival if the record names none
  const firstOf = (bench) => bench.results.find((r) => r.id === bench.shown.result) ?? bench.results[1];

  /** One section through the years: what was true, what a method said from its visits, and the
      error it states. The visits are dots. */
  PLOTS["mean-and-spread"] = async (at) => {
    const { bench } = at;
    const { data, cut, answer } = await sectionsOf(bench);
    const { days, splits, lon, lat } = data;
    const unit = unitOf(bench);
    const boxes = data.truth.shape[2];
    const half = (lat[1] - lat[0]) / (boxes - 1) / 2;
    const rowAt = (b) => lat[0] + 2 * half * b;
    const now = { result: firstOf(bench), section: bench.shown.section, one: bench.shown.try, year: 0, x: 0, y: 38 };
    now.values = await answer(now.result);
    const maps = {};
    const years = [...new Set(splits)];
    const redo = () => {
      const of = (values, one) => field(cut(values, now.section, one), days, lat, { kernel: "nearest" });
      Object.assign(maps, { truth: of(data.truth), value: of(now.values.value, now.one), spread: of(now.values.spread, now.one), visited: of(now.values.visited, now.one) });
      now.at = days.map((_, t) => t).filter((t) => splits[t] === years[now.year]);
      now.x = days[now.at[now.at.length >> 1]];
    };
    redo();
    const [scale, spreads] = [colourScale(data.scale), colourScale(data.spread_scale)];
    const show = readout(at.read);
    let bars = [];
    const plot = new Plot(at.stage, {
      label: "One section by latitude over a year: the true height, the map of one method with its visits as dots, and the error the method states",
      height: (width) => 3 * (width < 520 ? 150 : 180) + 262,
      draw(plot) {
        const tall = plot.narrow ? 150 : 180;
        const left = plot.narrow ? 50 : 66;
        const [first, last] = [days[now.at[0]] - 5, days[now.at.at(-1)] + 5];
        const wide = Math.min(420, plot.width - left - 20);
        const views = [["truth", "What was true", scale, 28], ["value", `Map: ${now.result.short}`, scale, 28 + tall + 40], ["spread", `Its error bar: ${now.result.short}`, spreads, 28 + 2 * (tall + 40) + 86]];
        for (const [key, title, colours, top] of views) {
          const panel = plot.panel(key, { left, top, width: plot.width - left - 14, height: tall }, axis({ from: first, to: last, kind: "time" }), axis({ from: lat[0] - half, to: lat[1] + half, format: (v) => `${v}° N` }), { field: maps[key] });
          paint(panel, panel.field, colours);
          if (key !== "truth") {
            const visits = now.at.flatMap((t) => Array.from({ length: boxes }, (_, b) => [days[t], rowAt(b), maps.visited.values[b * days.length + t]])).filter((v) => v[2] === 1);
            panel.points(visits.map((v) => v[0]), visits.map((v) => v[1]), { fill: "#ffffff", edge: "#191919", size: plot.narrow ? 2 : 2.8, width: 1 });
          }
          panel.frame({ x: key !== "truth" });
          plot.write(title, left, top - 24, { colour: "ink", weight: 650 });
        }
        bars = [colourBar(plot, scale, { left, top: 28 + 2 * tall + 40 + 38, width: wide, height: 11 }), colourBar(plot, spreads, { left, top: 28 + 3 * tall + 80 + 86 + 38, width: wide, height: 11 })];
      },
      over(plot) {
        const t = now.at[nearestIn(now.at.map((k) => days[k]), now.x)];
        const b = clamp(Math.round((now.y - lat[0]) / (2 * half)), 0, boxes - 1);
        const cell = b * days.length + t;
        for (const panel of Object.values(plot.panels)) panel.ring(days[t], rowAt(b));
        const [truth, guess, spread, seen] = ["truth", "value", "spread", "visited"].map((key) => maps[key].values[cell]);
        markBar(plot, bars[0], guess);
        markBar(plot, bars[1], spread);
        show(`Off by ${Math.abs(guess - truth).toFixed(1)} ${unit}`, `${place(lon[now.section], rowAt(b))} on ${date(days[t])}. ${now.result.short} says ${guess.toFixed(1)} ${unit}, give or take ${spread.toFixed(1)}, and ${truth.toFixed(1)} ${unit} was true. ${seen === 1 ? "This box was visited on that day." : "This box was not visited on that day."}`);
      },
      point: (_, x, y) => Object.assign(now, { x, y }),
      step(dx, dy) {
        const j = nearestIn(now.at.map((k) => days[k]), now.x);
        now.x = days[now.at[clamp(j + dx, 0, now.at.length - 1)]];
        now.y = clamp(now.y + 2 * half * dy, lat[0], lat[1]);
      },
    });
    const change = (what) => (Object.assign(now, what), redo(), plot.redraw());
    methodChoice(at, now, answer, () => (redo(), plot.redraw()));
    choice(at.controls, "Which section", lon.map((v, k) => [k, place(v, 38).split(" ")[1]]), now.section, (section) => change({ section }));
    choice(at.controls, `Which ${bench.split_name}`, years.map((_, k) => [k, String(bench.splits[k])]), now.year, (year) => change({ year }));
  };

  PLOTS["error-by-nearest"] = async (at) => {
    const { bench } = at;
    const unit = unitOf(bench);
    const { km_per_box: km } = await read(`${bench.id}/sections`);
    const xs = bench.distances.map((_, i) => i);
    const last = xs.length - 1;
    const far = ([a, b], i) => (i === last ? `${Math.round(a * km)}+` : a === b ? `${Math.round(a * km)}` : `${Math.round(a * km)}–${Math.round(b * km)}`);
    const name = (r, i) => `${r.id}.away_${bench.distances[i].join("_to_")}`;
    scoreLines(at, {
      label: "Error by how far a box lies from the nearest visit of the cycle", xs, first: 2,
      x: () => axis({ from: -0.3, to: last + 0.3, ticks: xs, minors: [], format: (i) => far(bench.distances[i], i), label: "Distance to the nearest visit [km]" }),
      key: (r, i) => `${name(r, i)}.rmse`,
      title: labelled(bench.score.name, unit), caption: "At the distance of the cursor", column: labelled(bench.score.name, unit),
      where: (i, lines) => {
        const lead = best(lines, i);
        return [`${lines[lead][i].toFixed(1)} ${unit}`, `The smallest error ${i ? `${far(bench.distances[i], i)} km from a visit` : "in a box that was visited"}: ${lead}. How many of the boxes lie there: ${bench.results.map((r) => `${bench.metrics[`${name(r, i)}.share`].toFixed(0)} % for ${r.short}`).join(", ")}. A method that chooses its visits also chooses which boxes are far from one.`];
      },
    });
  };

  /** One profile: what was read, and what every method said from the other quantities. */
  PLOTS["estimated-profile"] = async (at) => {
    const { bench } = at;
    const { data, cut, answer, name } = await profilesOf(bench);
    const { half } = data; // of the range, in standard deviations
    const percent = `${Math.round(100 * data.share)} %`;
    const answers = await Promise.all(bench.results.map(answer));
    const { colours, dashed } = looks(bench);
    const names = bench.results.map((r) => r.short);
    const own = bench.shown.axis;
    // the part whose error in this one profile the table shows
    const part = bench.parts.find((x) => x.main) ?? bench.parts[0];
    const [top, bottom] = part.depths;
    const partLabel = part.label.toLowerCase();
    const hidden = new Set();
    const now = { p: bench.shown.profile, draw: bench.shown.draw - 1, range: 1, upper: 0, level: 3, on: true };
    const redo = () => {
      now.depth = cut(data.pressure, now.p);
      now.truth = cut(data.truth, now.p);
      now.warm = cut(data.temperature, now.p);
      now.lines = answers.map(({ value }) => cut(value, now.p, now.draw));
      now.spread = answers.map(({ spread }) => cut(spread, now.p, now.draw));
      now.errors = now.lines.map((line) => {
        const near = line.map((v, i) => [(v - now.truth[i]) ** 2, now.depth[i]]).filter(([, d]) => d >= top && d < bottom);
        return Math.sqrt(near.reduce((sum, [v]) => sum + v, 0) / near.length);
      });
      now.level = clamp(now.level, 0, now.depth.length - 1);
    };
    redo();
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: `At the depth of the cursor, and over the readings ${partLabel} of this profile. Select a row to show or hide it.`,
      columns: ["There", `${percent} range`, `${bench.score.name} ${partLabel}`],
      rows: Object.assign([...names.map((n) => ({ name: n, colour: colours[n], mark: dashed.includes(n) ? "dash" : "" })), { name: "What was read", colour: "#191919", mark: "ring" }], { heading: "Method" }),
      toggle(n, on) {
        hidden[on ? "delete" : "add"](n);
        plot.redraw();
      },
    });
    const plot = new Plot(at.stage, {
      label: `${own} by depth in one profile: what was read, and what each method said`, stretch: true,
      seen: (on) => (now.on = on),
      height: (width) => (width < 520 ? 460 : clamp(innerHeight * 0.74, 480, 640)),
      draw(plot) {
        const left = plot.narrow ? 50 : 66;
        const { depth, truth, lines, spread } = now;
        const span = data.scale;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 16, height: plot.height - 62 }, axis({ from: Math.floor(2 * span.low) / 2 - 0.5, to: Math.ceil(2 * span.high) / 2 + 0.5, label: labelled(own, unitOf(bench)) }), depthAxis(now.upper || bench.layers.at(-1), now.upper));
        panel.grid();
        const tone = (n) => onGround(colours[n], at.stage);
        panel.clip((ctx) => {
          const chosen = names[now.range];
          if (!hidden.has(chosen)) {
            const edge = (side) => lines[now.range].map((v, i) => [panel.px(v + side * half * spread[now.range][i]), panel.py(depth[i])]);
            ctx.save();
            Object.assign(ctx, { fillStyle: tone(chosen), globalAlpha: 0.2 });
            ctx.beginPath();
            [...edge(-1), ...edge(1).reverse()].forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](x, y));
            ctx.fill();
            ctx.restore();
          }
          names.forEach((n, k) => hidden.has(n) || panel.line(lines[k], depth, { colour: tone(n), width: 2.4, dash: dashed.includes(n) ? [7, 5] : [] }));
          if (!hidden.has("What was read")) panel.points(truth, depth, { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 3, width: 1.5 });
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { depth, truth, warm, lines, spread, errors, level: i, range } = now;
        const { main } = plot.panels;
        main.cross(null, depth[i]);
        names.forEach((n, k) => {
          const reach = half * spread[k][i];
          fill(n, [lines[k][i].toFixed(2), `${(lines[k][i] - reach).toFixed(2)} to ${(lines[k][i] + reach).toFixed(2)}`, errors[k].toFixed(2)]);
          if (!hidden.has(n)) main.points([lines[k][i]], [depth[i]], { fill: onGround(colours[n], at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
        });
        fill("What was read", [truth[i].toFixed(2), "", ""]);
        const off = Math.abs(lines[range][i] - truth[i]);
        show(`Off by ${off.toFixed(2)}`, `${names[range]} at ${Math.round(depth[i])} dbar, where it was ${warm[i].toFixed(1)} °C. It says ${lines[range][i].toFixed(2)}, and ${truth[i].toFixed(2)} was read. Its ${percent} range ${off <= half * spread[range][i] ? "holds" : "misses"} the reading.`);
      },
      point: (_, x, y) => { now.level = nearestIn(now.depth, y); },
      step(dx, dy) {
        if (!dy) return false;
        now.level = clamp(now.level - Math.sign(dy), 0, now.depth.length - 1);
      },
    });
    // the table starts with every method on, and those that would crowd the first view go off
    [...at.controls.querySelectorAll("tbody button")].slice(2, names.length).forEach((button) => button.click());
    player(at.controls, {
      count: data.days.length, first: now.p, name: "Profile", pause: 900, print: name, visible: () => now.on && at.stage.isConnected,
      change: (p) => ((now.p = p), redo(), plot.redraw()),
    });
    drawDial(at, data, bench.shown.draw, (v) => ((now.draw = v - 1), redo(), plot.redraw()));
    choice(at.controls, "Which depths", [[0, "All depths"], [300, "Upper 300 dbar"]], now.upper, (v) => ((now.upper = v), plot.redraw()));
    choice(at.controls, "Whose range", bench.results.slice(0, 2).map((r, k) => [k, `Range: ${r.short}`]), now.range, (k) => ((now.range = k), plot.redraw()));
  };

  /** The whole life of the float: depth against time, as it was read and as a method says. */
  PLOTS["estimated-section"] = async (at) => {
    const { bench } = at;
    const { data, cut, valuesOf: answer } = await profilesOf(bench);
    const { days, splits } = data;
    const now = { result: bench.results[0], draw: bench.shown.draw - 1, upper: 400, x: days[bench.shown.profile], y: 100 };
    now.values = await answer(now.result);
    const maps = {};
    // the readings of a profile lie at depths of its own, so each is drawn on one ladder
    const ladder = () => Array.from({ length: 41 }, (_, k) => (now.upper * k) / 40);
    const onLadder = (values, draw) => {
      const steps = ladder();
      const out = new Float32Array(steps.length * days.length);
      days.forEach((_, p) => {
        const [depth, v] = [cut(data.pressure, p), cut(values, p, draw)];
        let i = 0;
        steps.forEach((d, k) => {
          while (i < depth.length - 2 && depth[i + 1] < d) i++;
          const share = clamp((d - depth[i]) / (depth[i + 1] - depth[i]), 0, 1);
          out[k * days.length + p] = v[i] + share * (v[i + 1] - v[i]);
        });
      });
      return field(Object.assign(out, { shape: [steps.length, days.length] }), days, [0, now.upper]);
    };
    const redo = () => {
      maps.truth = onLadder(data.truth);
      maps.answer = onLadder(now.values, now.draw);
    };
    redo();
    const scale = colourScale(data.scale);
    const show = readout(at.read);
    // the first day of each held-out stretch but the first
    const turns = days.filter((_, p) => p && splits[p] !== splits[p - 1]);
    let bar = null;
    const plot = new Plot(at.stage, {
      label: `${bench.shown.axis} by depth over the life of the float: as it was read, and as one method says`,
      height: (width) => 2 * (width < 520 ? 190 : 230) + 164,
      draw(plot) {
        const tall = plot.narrow ? 190 : 230;
        const left = plot.narrow ? 50 : 66;
        [["truth", "What was read"], ["answer", `Answer: ${now.result.short}`]].forEach(([key, title], k) => {
          const top = 28 + k * (tall + 40);
          const panel = plot.panel(key, { left, top, width: plot.width - left - 14, height: tall }, axis({ from: days[0], to: days.at(-1), kind: "time" }), axis({ from: now.upper, to: 0, format: String, label: "Pressure [dbar]" }), { field: maps[key] });
          panel.fill(plot.colour("missing"));
          paint(panel, panel.field, scale);
          for (const day of turns) panel.line([day, day], [0, now.upper], { colour: "#ffffff", width: 2, dash: [6, 5] });
          panel.frame({ x: k === 1 });
          // a tick for each profile: between two of them the colours are drawn, not read
          plot.ctx.fillStyle = plot.colour("ink");
          for (const day of days) plot.ctx.fillRect(panel.px(day) - 0.5, top - 4, 1, 4);
          plot.write(title, left, top - 24, { colour: "ink", weight: 650 });
        });
        bar = colourBar(plot, scale, { left, top: 28 + 2 * tall + 40 + 40, width: Math.min(420, plot.width - left - 20), height: 11 });
      },
      over(plot) {
        const p = nearestIn(days, now.x);
        for (const panel of Object.values(plot.panels)) panel.ring(days[p], now.y);
        const [truth, guess] = [maps.truth, maps.answer].map((one) => one.at(days[p], now.y));
        markBar(plot, bar, truth);
        show(`Off by ${Math.abs(guess - truth).toFixed(2)}`, `At ${Math.round(now.y)} dbar on ${date(days[p])}. ${now.result.short} says ${guess.toFixed(2)}, and ${truth.toFixed(2)} was read. The white lines part the thirds: each was guessed from the other two. A tick above the map marks each profile, and the colours between two ticks are only drawn.`);
      },
      point: (_, x, y) => Object.assign(now, { x, y: clamp(y, 0, now.upper) }),
      step(dx, dy) {
        now.x = days[clamp(nearestIn(days, now.x) + dx, 0, days.length - 1)];
        now.y = clamp(now.y - (dy * now.upper) / 40, 0, now.upper);
      },
    });
    methodChoice(at, now, answer, () => (redo(), plot.redraw()));
    drawDial(at, data, bench.shown.draw, (v) => ((now.draw = v - 1), redo(), plot.redraw()));
    choice(at.controls, "Which depths", [[400, "Upper 400 dbar"], [2000, "All depths"]], now.upper, (v) => (Object.assign(now, { upper: v, y: v / 4 }), redo(), plot.redraw()));
  };

  /** What a method said against what was read, as counts of answers: one for each reading and draw. */
  PLOTS["predicted-against-read"] = async (at) => {
    const { bench } = at;
    // profiles score their parts by depth, and sections have no depths
    const { data, valuesOf: answer } = await (bench.shown.section === undefined ? profilesOf : sectionsOf)(bench);
    const size = data.truth.length;
    const parts = bench.parts.filter((x) => x.main);
    const digits = bench.shown.bin ? 0 : 2;
    const now = { result: firstOf(bench), part: parts[0], x: 0, y: 0 };
    now.values = await answer(now.result);
    const CELLS = 64;
    const own = bench.shown.axis;
    const redo = () => {
      const [top, bottom] = now.part.depths ?? [];
      const rows = Array.from({ length: size }, (_, i) => i).filter((i) => top === undefined || (data.pressure[i] >= top && data.pressure[i] < bottom));
      const truth = rows.map((i) => data.truth[i]);
      const step = bench.shown.bin ?? 0.1;
      // both axes hold every reading, and an answer beyond them is counted apart
      const [low, high] = [Math.floor(Math.min(...truth) / step - 1) * step, Math.ceil(Math.max(...truth) / step + 1) * step];
      const cell = (v) => Math.floor(((v - low) / (high - low)) * CELLS);
      const counts = Object.assign(new Float32Array(CELLS * CELLS).fill(NaN), { shape: [CELLS, CELLS] });
      let [beyond, bias] = [0, 0];
      for (let k = 0; k < data.draws; k++) {
        rows.forEach((i, j) => {
          const guess = now.values[k * size + i];
          bias += guess - truth[j];
          const [a, b] = [cell(truth[j]), cell(guess)];
          if (b < 0 || b >= CELLS) return beyond++;
          counts[b * CELLS + a] = (counts[b * CELLS + a] || 0) + 1;
        });
      }
      const n = rows.length * data.draws;
      const most = counts.reduce((a, v) => (v > a ? v : a), 1);
      const [scale, barScale] = logScale({ ...data.scale, low: 1, high: most, title: "Answers per cell", unit: "", extend: "neither", log: true });
      const half = (high - low) / CELLS / 2;
      Object.assign(now, { low, high, counts, beyond: (100 * beyond) / n, bias: bias / n, scale, barScale, half, x: high - 0.3 * (high - low), y: high - 0.35 * (high - low) });
      now.field = field(Object.assign(counts.map(Math.log10), { shape: counts.shape }), [low + half, high - half], [low + half, high - half], { kernel: "nearest" });
    };
    redo();
    const show = readout(at.read);
    let bar = null;
    const side = (width) => Math.min(width - (width < 520 ? 48 : 66) - 14, clamp(innerHeight * 0.66, 400, 600));
    const plot = new Plot(at.stage, {
      label: `${own} that a method said against what was read, as counts of answers`,
      height: (width) => side(width) + 132,
      draw(plot) {
        const left = plot.narrow ? 48 : 66;
        const box = side(plot.width);
        const { low, high } = now;
        const line = (label) => axis({ from: low, to: high, label });
        const panel = plot.panel("main", { left, top: 10, width: box, height: box }, line("Read"), line(`Said by ${now.result.short}`));
        panel.grid();
        paint(panel, now.field, now.scale);
        panel.line([low, high], [low, high], { colour: plot.colour("ink"), width: 1.6 });
        panel.frame();
        bar = colourBar(plot, now.barScale, { left, top: panel.bottom + 62, width: Math.min(420, box), height: 11 });
      },
      over(plot) {
        const { main } = plot.panels;
        const at = (v) => clamp(Math.floor(((v - now.low) / (now.high - now.low)) * CELLS), 0, CELLS - 1);
        const middle = (v) => now.low + (2 * at(v) + 1) * now.half;
        const [x, y] = [middle(now.x), middle(now.y)];
        const count = now.counts[at(now.y) * CELLS + at(now.x)] || 0;
        main.cross(x, y);
        if (count) markBar(plot, bar, count);
        const apart = y - x;
        show(`${count ? count.toLocaleString("en-GB") : "No"} answer${count === 1 ? "" : "s"}`, `where ${x.toFixed(digits)} was read and ${now.result.short} said ${y.toFixed(digits)}, ${Math.abs(apart) < now.half ? "which agree" : `${Math.abs(apart).toFixed(digits)} too ${apart > 0 ? "high" : "low"}`}. ${now.part.label}, over all ${data.draws} ${bench.shown.bin ? "tries" : "draws"}: ${bench.score.name} ${amount(bench.metrics[`${now.result.id}.${now.part.id}.rmse`], unitOf(bench))}, mean error ${signed(now.bias, digits + 1)}.${now.beyond ? ` ${now.beyond.toFixed(1)} % of the answers lie beyond the axis.` : ""}`);
      },
      point: (_, x, y) => Object.assign(now, { x, y }),
      step(dx, dy) {
        now.x = clamp(now.x + 2 * dx * now.half, now.low, now.high);
        now.y = clamp(now.y + 2 * dy * now.half, now.low, now.high);
      },
    });
    if (parts.length > 1) choice(at.controls, "Which part", parts.map((x) => [x.id, x.label]), now.part.id, (id) => ((now.part = parts.find((x) => x.id === id)), redo(), plot.redraw()));
    methodChoice(at, now, answer, () => (redo(), plot.redraw()));
  };

  /** Lines of one score by layer of depth, the surface at the top. */
  function byDepth(at, { label, title, key, print, to, stated, say }) {
    const { bench } = at;
    const edges = bench.layers;
    const middles = edges.slice(1).map((b, i) => (b + edges[i]) / 2);
    const { colours, dashed } = looks(bench);
    const names = bench.results.map((r) => r.short);
    const lines = Object.fromEntries(bench.results.map((r) => [r.short, middles.map((_, i) => bench.metrics[`${r.id}.layer_${edges[i]}_to_${edges[i + 1]}.${key}`])]));
    const top = to ?? 1.05 * Math.max(...Object.values(lines).flat());
    const hidden = new Set();
    let i = 0;
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "In the layer at the cursor. Select a method to hide or show it.", columns: [title],
      rows: Object.assign(names.map((name) => ({ name, colour: colours[name], mark: dashed.includes(name) ? "dash" : "" })), { heading: "Method" }),
      toggle: (name, on) => (hidden[on ? "delete" : "add"](name), plot.redraw()),
    });
    const plot = new Plot(at.stage, {
      label, stretch: true,
      height: (width) => (width < 520 ? 430 : clamp(innerHeight * 0.7, 460, 600)),
      draw(plot) {
        const left = plot.narrow ? 50 : 66;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 18, height: plot.height - 62 }, axis({ from: 0, to: top, label: title }), depthAxis(edges.at(-1)));
        panel.grid();
        if (stated) panel.line([stated, stated], [0, edges.at(-1)], { colour: plot.colour("ink"), width: 1.4 });
        panel.clip(() => {
          for (const name of [...names].reverse()) {
            if (hidden.has(name)) continue;
            const colour = onGround(colours[name], at.stage);
            panel.line(lines[name], middles, { colour, width: 2.5, dash: dashed.includes(name) ? [7, 5] : [] });
            panel.points(lines[name], middles, { fill: colour, size: 3.6 });
          }
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        // the whole layer, since the numbers belong to all of it
        plot.ctx.save();
        Object.assign(plot.ctx, { fillStyle: plot.colour("hot"), globalAlpha: 0.16 });
        plot.ctx.fillRect(main.left, main.py(edges[i]), main.width, main.py(edges[i + 1]) - main.py(edges[i]));
        plot.ctx.restore();
        for (const name of names) {
          fill(name, [print(lines[name][i])]);
          if (!hidden.has(name)) main.points([lines[name][i]], [middles[i]], { fill: onGround(colours[name], at.stage), edge: plot.colour("ground"), size: 5.5, width: 2 });
        }
        show(`${edges[i]} to ${edges[i + 1]} dbar`, say(i, lines));
      },
      point: (_, x, y) => { i = clamp(edges.findLastIndex((e) => y >= e), 0, middles.length - 1); },
      step(dx, dy) {
        if (!dy) return false;
        i = clamp(i - Math.sign(dy), 0, middles.length - 1);
      },
    });
  }

  PLOTS["error-by-depth"] = async (at) => byDepth(at, {
    label: "Error of each method by depth", title: labelled(at.bench.score.name, unitOf(at.bench)), key: "rmse", print: (v) => v.toFixed(3),
    say(i, lines) {
      const lead = best(lines, i);
      return `The smallest error in this layer: ${lead}, with ${amount(lines[lead][i], unitOf(at.bench))}.`;
    },
  });

  PLOTS["inside-by-depth"] = async (at) => {
    const { data } = await profilesOf(at.bench);
    const stated = Math.round(100 * data.share);
    byDepth(at, {
      label: `How many of the readings the ${stated} % range of each method holds, by depth`, title: `Inside the ${stated} % range [%]`, key: "inside", to: 104, stated, print: (v) => `${v.toFixed(0)} %`,
      say(i, lines) {
        const [first, second] = at.bench.results.map((r) => r.short);
        return `Of the readings in this layer, the ${stated} % range of ${first} holds ${lines[first][i].toFixed(0)} %, and that of ${second} ${lines[second][i].toFixed(0)} %. On the upright line a range keeps its promise, and to its left it is overconfident.`;
      },
    });
  };

  /** Temperature against salinity in one held-out stretch: the water that was read, what a
      method made of it, and the water it had learned from. */
  PLOTS["ts-diagram"] = async (at) => {
    const { bench } = at;
    const { data, valuesOf: answer } = await profilesOf(bench);
    const { colours } = looks(bench);
    const { starts, splits, days } = data;
    const size = data.truth.length;
    const own = bench.shown.axis;
    const of = new Uint8Array(size);
    const profile = new Uint16Array(size);
    days.forEach((_, p) => {
      of.fill(splits[p], starts[p], starts[p + 1]);
      profile.fill(p, starts[p], starts[p + 1]);
    });
    const now = { split: bench.shown.split, draw: bench.shown.draw - 1, result: bench.results[1], i: 0 };
    now.values = await answer(now.result);
    // whole axes that hold every reading
    const span = (values, step) => [Math.floor(Math.min(...values) / step) * step, Math.ceil(Math.max(...values) / step) * step];
    const [across, up] = [span(data.truth, 0.5), span(data.temperature, 5)];
    const guess = (i) => now.values[now.draw * size + i];
    // a reading of the profile that the page starts with, when it lies in this stretch
    const start = (split) => (splits[bench.shown.profile] === split ? starts[bench.shown.profile] : of.indexOf(split)) + 3;
    now.i = start(now.split);
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "One dot for each reading.", columns: ["At the cursor"],
      rows: Object.assign([{ name: "What was read", colour: "#191919", mark: "ring" }, { name: "What the method says", colour: "#d95f02", mark: "ring" }, { name: "The other two thirds, to learn from", colour: "#8a94a3", mark: "ring" }], { heading: "Dots" }),
    });
    const dots = { count: size, x: (i) => data.truth[i], y: (i) => data.temperature[i] };
    const plot = new Plot(at.stage, {
      label: `Temperature against ${own.toLowerCase()}: what was read in one third of the float’s life, and what a method says`, stretch: true,
      height: (width) => (width < 520 ? 440 : clamp(innerHeight * 0.76, 480, 660)),
      draw(plot) {
        const left = plot.narrow ? 42 : 60;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 16, height: plot.height - 62 }, axis({ from: across[0], to: across[1], label: labelled(own, unitOf(bench)) }), axis({ from: up[0], to: up[1], label: "Temperature [°C]" }));
        panel.grid();
        panel.clip(() => {
          const small = plot.narrow ? 1.6 : 2;
          panel.dots({ ...dots, size: small, colour: "#8a94a3", edge: "#8a94a3", alpha: 0.35, keep: (i) => of[i] !== now.split });
          panel.dots({ ...dots, size: small + 0.4, colour: plot.colour("ink"), keep: (i) => of[i] === now.split });
          const tone = onGround("#d95f02", at.stage);
          panel.dots({ ...dots, x: guess, size: small + 0.4, colour: tone, alpha: 0.75, keep: (i) => of[i] === now.split });
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const { i } = now;
        const [truth, warm] = [data.truth[i], data.temperature[i]];
        main.line([truth, guess(i)], [warm, warm], { colour: plot.colour("hot"), width: 2 });
        main.points([truth], [warm], { fill: plot.colour("ink"), edge: plot.colour("ground"), size: 6, width: 2 });
        main.points([guess(i)], [warm], { fill: onGround("#d95f02", at.stage), edge: plot.colour("ground"), size: 6, width: 2 });
        fill("What was read", [truth.toFixed(2)]);
        fill("What the method says", [guess(i).toFixed(2)]);
        fill("The other two thirds, to learn from", [""]);
        show(`Off by ${Math.abs(guess(i) - truth).toFixed(2)}`, `${now.result.short}, for water of ${warm.toFixed(1)} °C at ${Math.round(data.pressure[i])} dbar on ${date(days[profile[i]])}. Where the grey dots lie apart, one temperature has two salinities, and the method has to choose.`);
      },
      point(panel, x, y) {
        const i = panel.nearest({ ...dots, size: 2, x: (k) => (of[k] === now.split ? data.truth[k] : NaN) }, panel.px(x), panel.py(y), 40);
        if (i >= 0) now.i = i;
      },
      step(dx, dy) {
        const next = now.i + (dx || -dy);
        if (of[next] !== now.split) return false;
        now.i = next;
      },
    });
    choice(at.controls, "Which third", bench.splits.map((name, k) => [k + 1, `From ${name}`]), now.split, (k) => (Object.assign(now, { split: k, i: start(k) }), plot.redraw()));
    methodChoice(at, now, answer, () => plot.redraw());
    drawDial(at, data, bench.shown.draw, (v) => ((now.draw = v - 1), plot.redraw()));
  };
}
