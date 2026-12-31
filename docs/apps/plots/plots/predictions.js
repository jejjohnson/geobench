/* The section Predictions. */
"use strict";

{
  const {
    clamp, axis, date, field, contours, drawContours, Plot, dial, seriesTable, readout, onGround, read,
    BLUE,
  } = { ...Geo, ...Common };

  /* ---------- filled gap ---------- */

  PLOTS["filled-gap"] = async (at) => {
    const data = await read("filled-gap");
    const { readings, mean, sd, shares, half } = data;
    const days = Array.from(mean, (_, i) => data.days[0] + i);
    const middle = days[0] + 420;
    let share = shares.indexOf(90);
    let cursor = middle - days[0];
    const show = readout(at.read);
    const fill = seriesTable(at.controls, {
      caption: "On the day at the cursor, in Sv", columns: ["Transport"],
      rows: Object.assign([{ name: "Estimate", colour: BLUE }, { name: "Wide band", colour: BLUE, mark: "band pale" }, { name: "50 % band", colour: BLUE, mark: "band" }, { name: "Reading", colour: "#191919", mark: "ring" }], { heading: "Drawn as" }),
    });
    const edges = (z) => [mean.map((m, i) => m - z * sd[i]), mean.map((m, i) => m + z * sd[i])];
    const plot = new Plot(at.stage, {
      label: "Transport of the Florida Current through a gap of twenty months, with the estimate and its bands", stretch: true,
      height: (width) => (width < 520 ? 400 : clamp(innerHeight * 0.72, 460, 620)),
      draw(plot) {
        const left = plot.narrow ? 42 : 58;
        const panel = plot.panel("main", { left, top: 10, width: plot.width - left - 14, height: plot.height - 44 }, axis({ from: days[0], to: days.at(-1), kind: "time" }), axis({ from: 21, to: 45, label: data.label }));
        panel.grid();
        const blue = onGround(BLUE, at.stage);
        panel.clip(() => {
          panel.band(days, ...edges(half[share]), { colour: blue, alpha: 0.18 });
          panel.band(days, ...edges(half[0]), { colour: blue, alpha: 0.28 });
          panel.line(days, mean, { colour: blue, width: 2.4 });
          panel.points(days, readings, { fill: plot.colour("ink"), size: 1.9 });
        });
        panel.frame({ box: false });
      },
      over(plot) {
        const { main } = plot.panels;
        const [m, s, r] = [mean[cursor], sd[cursor], readings[cursor]];
        main.cross(days[cursor]);
        main.points([days[cursor]], [m], { fill: onGround(BLUE, at.stage), edge: plot.colour("ground"), size: 6, width: 2 });
        if (r === r) main.points([days[cursor]], [r], { fill: plot.colour("ground"), edge: plot.colour("ink"), size: 5, width: 2 });
        const range = (z) => `${(m - z * s).toFixed(1)} to ${(m + z * s).toFixed(1)}`;
        fill("Estimate", [m.toFixed(1)]);
        fill("Wide band", [range(half[share])]);
        fill("50 % band", [range(half[0])]);
        fill("Reading", [r === r ? r.toFixed(1) : "none"]);
        show(`${m.toFixed(1)} ± ${(half[share] * s).toFixed(1)} Sv`, `on ${date(days[cursor])}, where the wide band holds ${shares[share]} %. ${r === r ? `The reading was ${r.toFixed(1)} Sv.` : "Nobody measured that day."}`);
      },
      point: (_, x) => { cursor = clamp(Math.round(x - days[0]), 0, days.length - 1); },
      step(dx) {
        if (!dx) return false;
        cursor = clamp(cursor + dx, 0, days.length - 1);
      },
    });
    dial(at.controls, { name: "The wide band holds", low: 0, high: shares.length - 1, step: 1, value: share, print: (i) => `${shares[i]} %`, change(i) { share = i; plot.redraw(); } });
  };

  /* ---------- posterior of two settings ---------- */

  PLOTS["posterior-pair"] = async (at) => {
    const data = await read("posterior-pair");
    const { x, y, box, best, labels, shares, heights } = data;
    const density = field(data.density, ...data.thin);
    const outline = (i) => contours(density, [heights[i]], 2)[0];
    const lines = { 50: outline(shares.indexOf(50)) };
    let share = shares.indexOf(90);
    const cursor = { x: 350, y: 0.8 };
    const show = readout(at.read);
    const amber = "#f47230";
    const plot = new Plot(at.stage, {
      label: "Draws of a lengthscale and a variance, with outlines, and each of them alone at the sides", stretch: true,
      height: (width) => (width < 520 ? 430 : clamp(innerHeight * 0.8, 520, 700)),
      draw(plot) {
        const [left, side] = plot.narrow ? [46, 56] : [64, 110];
        const [wide, tall] = [plot.width - left - side - 12, plot.height - side - 60];
        const ax = axis({ from: box[0][0], to: box[0][1], label: labels[0] });
        const ay = axis({ from: box[1][0], to: box[1][1], label: labels[1] });
        const panel = plot.panel("main", { left, top: side + 6, width: wide, height: tall }, ax, ay);
        const blue = onGround(BLUE, at.stage);
        panel.grid();
        panel.clip(() => {
          panel.dots({ count: x.length, x: (i) => x[i], y: (i) => y[i], colour: blue, size: 1, alpha: 0.4 });
          drawContours(panel, density, lines[shares[share]] ??= outline(share), { colour: blue, width: 1.8 });
          drawContours(panel, density, lines[50], { colour: blue, width: 3 });
        });
        panel.frame();
        const most = (list) => axis({ from: 0, to: 1.05 * Math.max(...list) });
        const points = ([a, b], n) => Array.from({ length: n }, (_, i) => a + (i * (b - a)) / (n - 1));
        // each setting alone: the same fill, once lying and once standing
        const above = plot.panel("above", { left, top: 4, width: wide, height: side }, ax, most(data.above));
        const along = points(data.sides[0], data.above.length);
        above.area(along, data.above, { colour: blue, alpha: 0.25 });
        above.line(along, data.above, { colour: blue, width: 2.4 });
        above.line([best[0], best[0]], [0, above.y.high], { colour: amber, width: 2.4 });
        const beside = plot.panel("beside", { left: panel.right + 4, top: panel.top, width: side, height: tall }, most(data.beside), ay);
        const up = points(data.sides[1], data.beside.length);
        const { ctx } = plot;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(beside.left, beside.bottom);
        up.forEach((v, i) => ctx.lineTo(beside.px(data.beside[i]), beside.py(v)));
        ctx.lineTo(beside.left, beside.top);
        Object.assign(ctx, { fillStyle: blue, globalAlpha: 0.25 });
        ctx.fill();
        ctx.restore();
        beside.line(data.beside, up, { colour: blue, width: 2.4 });
        beside.line([0, beside.x.high], [best[1], best[1]], { colour: amber, width: 2.4 });
        star(ctx, panel.px(best[0]), panel.py(best[1]), 9);
      },
      over(plot) {
        const { main } = plot.panels;
        plot.panels.above.cross(cursor.x);
        plot.panels.beside.cross(null, cursor.y);
        main.cross(cursor.x, cursor.y);
        let [right, up, both] = [0, 0, 0];
        for (let i = 0; i < x.length; i++) {
          right += x[i] > cursor.x;
          up += y[i] > cursor.y;
          both += x[i] > cursor.x && y[i] > cursor.y;
        }
        const part = (n) => `${((100 * n) / x.length).toFixed(0)} %`;
        show(`${cursor.x.toFixed(0)} km, ${cursor.y.toFixed(2)}`, `is where the cross stands. The star, the best fit, is at ${best[0].toFixed(0)} km and ${best[1].toFixed(2)}. ${part(right)} of the draws have a longer lengthscale, ${part(up)} a larger variance, and ${part(both)} have both.`);
      },
      point(panel, a, b) {
        if (panel.name !== "beside") cursor.x = a;
        if (panel.name !== "above") cursor.y = b;
      },
      step(dx, dy) {
        cursor.x = clamp(cursor.x + 5 * dx, ...box[0]);
        cursor.y = clamp(cursor.y + 0.02 * dy, ...box[1]);
      },
    });
    dial(at.controls, { name: "The thin outline holds", low: 0, high: shares.length - 1, step: 1, value: share, print: (i) => `${shares[i]} % of the draws`, change(i) { share = i; plot.redraw(); } });
    function star(ctx, px, py, size) {
      ctx.beginPath();
      for (let i = 0; i < 10; i++) ctx[i ? "lineTo" : "moveTo"](px + (i % 2 ? 0.42 : 1) * size * Math.sin((i * Math.PI) / 5), py - (i % 2 ? 0.42 : 1) * size * Math.cos((i * Math.PI) / 5));
      ctx.closePath();
      Object.assign(ctx, { fillStyle: amber, strokeStyle: "#fff", lineWidth: 1.6 });
      ctx.fill();
      ctx.stroke();
    }
  };
}
