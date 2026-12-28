/* The plots of a bench. Each is a function of PLOTS (../shared/common.js) under the name that
   the bench's record gives it, and fills the places in `at`: stage (the drawing), read (the
   value under the cursor), controls, and bench (the record with its scores in `metrics`).
   Maps read data/<bench>/*.json, which scripts/score_bench.py writes; the others need only
   the scores. */
"use strict";

{
  const { clamp, axis, field, paint, colourScale, colourBar, markBar, player, choice, readout, seriesTable, date, Plot } = Geo;
  const { read, mapAxes, place, cellOf, walker, linePlot } = Common;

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
    const tall = (lat[1] - lat[0]) / ((lon[1] - lon[0]) * Math.cos((((lat[0] + lat[1]) / 2) * Math.PI) / 180));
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

  /** Lines of one score for each method, over the ages of a hole or over the splits. */
  function scoreLines(at, { label, xs, x, key, title, from = 0, one, caption, column, where, first }) {
    const { bench } = at;
    const lines = Object.fromEntries(bench.results.map((r) => [r.short, xs.map((_, i) => bench.metrics[key(r, i)] ?? NaN)]));
    const top = Math.max(one ?? 0, ...Object.values(lines).flat().filter(Number.isFinite));
    linePlot(at, {
      label, xs, x, first, ...looks(bench), dots: true, tall: 0.6, small: 360,
      panels: [{
        lines,
        y: () => axis({ from, to: top + 0.06 * (top - from), label: title }),
        under: one === undefined ? undefined : (panel) => panel.line([panel.x.low, panel.x.high], [one, one], { colour: panel.plot.colour("ink"), width: 1.4 }),
      }],
      caption, columns: [column], heading: "Method",
      cells: (name, i) => [lines[name][i].toFixed(2)],
      read: (i) => where(i, lines),
    });
  }
  const best = (lines, i, near = (v) => v) => Object.keys(lines).filter((name) => Number.isFinite(lines[name][i])).sort((a, b) => near(lines[a][i]) - near(lines[b][i]))[0];

  PLOTS["error-by-age"] = async (at) => {
    const { bench } = at;
    const last = bench.ages.length - 1;
    // a hole of 3 or 4 days stands between 3 and 4; the last group has no end
    const xs = bench.ages.map(([a, b], i) => (i === last ? 1.35 * a : Math.sqrt(a * b)));
    const name = ([a, b], i) => (i === last ? `${a}+` : a === b ? `${a}` : `${a}–${b}`);
    const days = ([a, b], i) => (i === last ? `${a} days or more` : a === b ? `${a} ${a === 1 ? "day" : "days"}` : `${a} to ${b} days`);
    const unit = unitOf(bench);
    scoreLines(at, {
      label: "Error by how many days in a row a cell stayed hidden", xs, first: 3,
      x: () => axis({ from: 0.85 * xs[0], to: 1.15 * xs[last], kind: "log", ticks: xs, minors: [], format: (v) => name(bench.ages[xs.indexOf(v)], xs.indexOf(v)), label: "Days in a row that a cell was hidden" }),
      key: (r, i) => `${r.id}.hidden_${bench.ages[i][0]}_to_${bench.ages[i][1]}_days.rmse`,
      title: `${bench.score.name} [${unit}]`, caption: "For the group at the cursor", column: `${bench.score.name} [${unit}]`,
      where: (i, lines) => {
        const lead = best(lines, i);
        const cells = bench.metrics[`hidden_${bench.ages[i][0]}_to_${bench.ages[i][1]}_days.cells`];
        return [`${lines[lead][i].toFixed(2)} ${unit}`, `The smallest error in cells hidden for ${days(bench.ages[i], i)}: ${lead}. There were ${cells.toLocaleString("en-GB")} such cells.`];
      },
    });
  };

  const bySplit = (at, more) => {
    const { bench } = at;
    const xs = bench.splits.map((_, i) => i);
    scoreLines(at, {
      xs, first: bench.shown.split - 1,
      x: (plot) => axis({ from: -0.3, to: xs.length - 0.7, ticks: xs, minors: [], format: (v) => (plot.narrow ? bench.splits[v].replace(/^(\w)\w+ \d\d/, "$1 ’") : bench.splits[v]), label: `First month of the ${bench.split_name}` }),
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
        return [`${best(lines, i)} leads`, `In the ${bench.split_name} from ${bench.splits[i]}, with ${lines[best(lines, i)][i].toFixed(2)} ${unit}. ${rival} is beaten in ${ahead.map(([name, k]) => `${k} of ${lines[rival].length} by ${name}`).join(", ")}.`];
      },
    });
  };

  PLOTS["slope-kept"] = async (at) => {
    const { bench } = at;
    bySplit(at, {
      label: `Slope of the answer along the front over the true slope, in each ${bench.split_name}`,
      key: (r, i) => `${r.id}.slope_kept_split_${i + 1}`, from: 0.4, one: 1,
      title: "Slope kept", column: "Slope kept",
      where: (i, lines) => {
        const lead = best(lines, i, (v) => Math.abs(v - 1));
        return [`${lines[lead][i].toFixed(2)} by ${lead}`, `The closest to 1 in the ${bench.split_name} from ${bench.splits[i]}. At 1 the front is as steep as the true one. Below 1 it is blurred, and an RMSE can hide that.`];
      },
    });
  };
}
