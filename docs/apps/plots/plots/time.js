/* The section Time and depth. */
"use strict";

{
  const {
    clamp, axis, date, Plot, dial, bars, readout, onGround, read, signed, nearestIn, monthOf, departures,
    BLUE,
  } = { ...Geo, ...Common };

  /* ---------- data periods ---------- */

  PLOTS["data-periods"] = async (at) => {
    const data = await read("data-periods");
    const rows = data.records;
    const [first, last] = data.xlim;
    const scored = data.uses.find(({ name }) => name);
    let cursor = 17240;
    const show = readout(at.read);

    const plot = new Plot(at.stage, {
      label: "Bars for the days on which each of five satellites measured, and the year that is scored",
      height: (width) => (width < 520 ? 320 : 380),
      draw(plot) {
        const left = plot.narrow ? 12 : 170;
        const y = axis({ from: -0.6, to: rows.length, ticks: plot.narrow ? [] : rows.map((_, i) => i), minors: [], format: (i) => rows[rows.length - 1 - i].name });
        const panel = plot.panel("main", { left, top: 8, width: plot.width - left - 12, height: plot.height - 40 }, axis({ from: first, to: last, kind: "time" }), y);
        for (const { name, from, to } of data.uses) panel.spans([[from, to]], plot.colour(name ? "warm" : "faint"));
        panel.grid();
        const { ctx } = plot;
        const thick = Math.min((panel.height / (rows.length + 0.6)) * 0.5, 34);
        rows.forEach(({ name, bars, withheld }, k) => {
          const p = panel.py(rows.length - 1 - k);
          ctx.fillStyle = withheld ? plot.colour("ink") : onGround(BLUE, at.stage);
          for (const [a, b] of bars) ctx.fillRect(panel.px(a), p - thick / 2, panel.px(b) - panel.px(a), thick);
          if (plot.narrow) plot.write(name, panel.left + 6, p - thick / 2 - 18, { colour: "ink", weight: 600 });
        });
        panel.frame({ box: false, y: !plot.narrow });
        plot.write(scored.name, panel.px((scored.from + scored.to) / 2), panel.top + 6, { align: "center", colour: "ink", weight: 600 });
      },
      over(plot) {
        const { main } = plot.panels;
        main.cross(cursor);
        const there = rows.filter(({ bars }) => bars.some(([a, b]) => cursor >= a && cursor < b));
        const away = rows.filter((row) => !there.includes(row)).map(({ name }) => name.split(",")[0]);
        rows.forEach((row, k) => main.points([cursor], [rows.length - 1 - k], { fill: there.includes(row) ? plot.colour("ground") : null, edge: plot.colour(there.includes(row) ? "ground" : "overconfident"), size: 5, width: 2 }));
        const use = cursor >= scored.from && cursor < scored.to ? "This day is scored." : "This day is not scored.";
        show(`${there.length} of ${rows.length} satellites`, `measured on ${date(cursor)}. ${away.length ? `${away.join(" and ")} did not. ` : ""}${use}`);
      },
      point: (_, x) => { cursor = clamp(Math.floor(x), first, last - 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, first, last - 1);
      },
    });
  };

  /* ---------- anomaly series ---------- */

  PLOTS["anomaly-bars"] = async (at) => {
    const data = await read("anomaly-bars");
    let mark = data.threshold;
    let cursor = data.anomaly.indexOf(Math.max(...data.anomaly));
    const show = readout(at.read);
    const plot = new Plot(at.stage, {
      label: "Monthly temperature of the Niño 3.4 box against normal, red above and blue below, darker past a threshold",
      height: (width) => (width < 520 ? 330 : clamp(innerHeight * 0.56, 380, 500)),
      draw(plot) {
        const left = plot.narrow ? 40 : 60;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 16, height: plot.height - 44 },
          axis({ from: data.months[0], to: data.months.at(-1), kind: "time" }), axis({ from: data.ylim[0], to: data.ylim[1], label: data.label }));
        panel.grid();
        departures(panel, data.months, data.anomaly, mark);
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const { ctx } = plot;
        for (const v of [mark, -mark]) main.line([data.months[0], data.months.at(-1)], [v, v], { colour: plot.colour("hot"), width: 1.6, dash: [6, 4] });
        ctx.fillStyle = plot.colour("hot");
        ctx.beginPath();
        ctx.roundRect(main.right - 34, main.py(mark) - 5, 28, 10, 5);
        ctx.fill();
        const v = data.anomaly[cursor];
        main.cross(data.months[cursor]);
        main.points([data.months[cursor]], [v], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5, width: 2 });
        const [above, below] = [data.anomaly.filter((a) => a >= mark).length, data.anomaly.filter((a) => a <= -mark).length];
        show(`${signed(v, 1)} °C`, `${monthOf(data.months[cursor])}, ${v >= mark ? "above" : v <= -mark ? "below" : "between"} the ${Math.abs(v) >= mark ? "threshold" : "thresholds"}. Of ${data.anomaly.length} months, ${above} are at +${mark.toFixed(1)} °C or more and ${below} at −${mark.toFixed(1)} °C or less.`);
      },
      handles: (plot) => [{ panel: "main", px: plot.panels.main.right - 20, py: plot.panels.main.py(mark), move: (_, y) => set(y) }],
      point: (_, x) => { cursor = nearestIn(data.months, x); },
      step(dx, dy) {
        if (dy) set(mark + dy / 10);
        cursor = clamp(cursor + dx, 0, data.months.length - 1);
      },
    });
    const move = dial(at.controls, { name: "Threshold", low: 0.1, high: 2.5, step: 0.1, value: mark, print: (v) => `±${v.toFixed(1)} °C`, change: (v) => set(v) });
    const set = (v) => {
      mark = clamp(Math.round(v * 10) / 10, 0.1, 2.5);
      move(mark);
      plot.redraw();
    };
  };
}
