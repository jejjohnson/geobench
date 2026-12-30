// ---- tutorial 11.2: the location follows a box of heat that the measured forcing drives, for the hottest day of the year in the cell of Zaragoza
const SPAN = range(FIRST, UNTIL, 1), T100 = DATA.period, longDelay = (v) => (v < 10 ? num(v, 1) : num(v, 0)) + (v === 1 ? " year" : " years");
// τ dR/dt = F − R, exact for a forcing that is a straight line between two years
const respond = (F, tau) => { const k = Math.exp(-1 / tau), g = 1 - tau * (1 - k); let r = 0; return F.map((b, i) => { if (i) r = r * k + F[i - 1] * (1 - k) + (b - F[i - 1]) * g; return r; }); };
// a range that ends where the prior ends has no end
const rangeWords = ([, a, b]) => (b > 85 ? `${num(a, 0)} years or more` : `${num(a, 0)} to ${num(b, 0)} years`);

function stove(box, alt) {
  let calm = false, i = 44; const show = choose(box, [["all", "All of the forcing"], ["calm", "Without the volcanoes"]], "all", (k) => { calm = k === "calm"; go(); }), s = slider(make("div", box, "tools"), "Delay of the box:", 0, DATA.delays.length - 1, 1, i, (v) => longDelay(DATA.delays[v])), xs = range(DATA.first, LAST, 1);
  const force = () => (calm ? DATA.quiet : DATA.forcing), ticks = (W) => (W < 480 ? [1750, 1850, 1950] : [1750, 1800, 1850, 1900, 1950, 2000]).map((v) => [v, String(v)]);
  const p = plot(box, alt, (W) => { const H = 210, f = frame(W, H, [DATA.first, LAST + 2], [-6, 4], { yticks: [-6, -4, -2, 0, 2, 4], xticks: ticks(W), x: "year", y: "forcing, W/m²" }), px = xs.map(f.X); return [H, f.s + inBox("st", f, W, H, line(path(px, force().map(f.Y)), "f1", 1.6) + line(path(px, respond(force(), DATA.delays[s.value]).map(f.Y)), "f4", 2.8))]; });
  const q = plot(box, "How much warmer the globe is than in 1850 to 1900, as dots, and the box as a line", (W) => { const H = 210, G = DATA.globe, [a, b] = G.gain[s.value], f = frame(W, H, [DATA.first, LAST + 2], [-0.6, 1.7], { yticks: [-0.5, 0, 0.5, 1, 1.5], digits: 1, xticks: ticks(W), x: "year", y: "warming of the globe, °C" }), r = respond(force(), DATA.delays[s.value]), from = G.first - DATA.first; return [H, f.s + G.seen.map((v, j) => dot(f.X(G.first + j), f.Y(v), "ink", 2.6)).join("") + line(path(xs.slice(from).map(f.X), r.slice(from).map((v) => f.Y(a + b * v))), "f4", 2.6)]; });
  const out = quiet(box); key(box, [["f1", "forcing: what is put in"], ["f4", "the box: what it feels"], ["ink", "the globe, year by year", "dot"]]);
  const go = () => { s.put(); p.redraw(); q.redraw(); const r = respond(force(), DATA.delays[s.value]).at(-1), F = force().at(-1); say(out, `In ${LAST} the forcing is ${num(F, 1)} W/m², and a box with a delay of ${longDelay(DATA.delays[s.value])} has answered to `, [`${num(r, 1)} of it`], `. Still to come if the forcing stays: ${num(100 * (1 - r / F), 0)} %.`); }; s.input.oninput = go; show();
}

const DRIVEN = [["globe", "Box"], ["line", "Line"], ["still", "Stands still"]];
function record(box, alt) {
  let who = "globe", year = LAST, p; const n = LAST - FIRST + 1, show = choose(box, DRIVEN, who, (k) => { who = k; go(); }), over = (f) => within(f, range(FIRST, LAST, 1).map((t) => t + 0.5), DATA.location[who].slice(0, n), "f4", 0.3) + (p ? dot(...p.at(year), "f1", 6) : "");
  p = yearly(box, alt, unpack(DATA.highs, Int16Array), FIRST, LAST, { range: [-8, 48], yticks: [0, 10, 20, 30, 40], colour: () => "ink", over }); const out = quiet(box); key(box, [["muted", "every day", "dot"], ["ink", "hottest day of the year", "dot"], ["f4", "location, and 90 %", "band"]]);
  const go = () => { p.mark(); const r = DATA.location[who][year - FIRST]; say(out, `${dated(p.day(year))}: `, [degrees(p.top(year))], `. The location of that year is `, [degrees(r[0])], ` (${both(r)}).`); }, move = (y) => { year = clamp(y, FIRST, LAST); go(); };
  hover(p.svg, (x) => move(Math.floor(p.f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

const AHEAD = [["rises", "The forcing goes on"], ["stays", "It stays"], ["halves", "It halves"]];
function alone(box, alt) {
  let goes = "stays"; const E = DATA.each, best = Math.max(...E.map((e) => e.evidence)), show = choose(box, AHEAD, goes, (k) => { goes = k; go(); }), s = slider(make("div", box, "tools"), "Delay:", 0, E.length - 1, 1, 6, (v) => longDelay(+num(E[v].delay, 0) || 1));
  const curve = (e) => e.shape[goes].map((v) => e.level + e.warming * v);
  const p = plot(box, alt, (W) => { const H = 330, f = frame(W, H, [FIRST - 1, UNTIL + 1], [34, 50], { yticks: [36, 40, 44, 48], xticks: yearAxis(FIRST, UNTIL, W), x: "year", y: "hottest day of the year, °C" }), px = SPAN.map(f.X); return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("al", f, W, H, E.map((e) => line(path(px, curve(e).map(f.Y)), "muted", 1, 'opacity="0.45"')).join("") + maxima(f) + line(path(px, curve(E[s.value]).map(f.Y)), "f4", 3))]; });
  const out = quiet(box); key(box, [["ink", "hottest day of a year", "dot"], ["f4", "location with this delay"], ["muted", "with the others"]]);
  const go = () => { s.put(); p.redraw(); const e = E[s.value], c = curve(e), d = c.at(-1) - c[LAST - FIRST]; say(out, `From ${LAST} to ${UNTIL} the location moves by `, [`${signed(d, 1)} °C`], `. This delay explains the record ${best - e.evidence < 0.05 ? "best of all" : `${num(best - e.evidence, 1)} nats worse than the best one`}.`); }; s.input.oninput = go; show();
}

const KNOW = [["place", "Zaragoza alone"], ["globe", "The globe"], ["both", "Both"]];
function delay(box, alt) {
  let who = "place"; const show = choose(box, KNOW, who, (k) => { who = k; go(); }), D = DATA.delays, step = 4;
  const p = plot(box, alt, (W) => {
    const B = DATA.beliefs[who], bars = Array.from({ length: (D.length - 1) / step }, (_, i) => B.slice(i * step, (i + 1) * step + ((i + 1) * step === D.length - 1 ? 1 : 0)).reduce((a, b) => a + b, 0)), H = 270, u = (v) => Math.log10(v), f = frame(W, H, [0, 2], [0, 32], { yticks: [0, 10, 20, 30], xticks: [1, 2, 5, 10, 20, 50, 100].map((v) => [u(v), String(v)]), x: "delay τ, years", y: "chance, %" }), w = 2 / bars.length;
    return [H, f.s + bars.map((b, i) => `<rect x="${(f.X(i * w) + 1).toFixed(1)}" y="${f.Y(100 * b).toFixed(1)}" width="${(f.X(w) - f.X(0) - 2).toFixed(1)}" height="${(f.Y(0) - f.Y(100 * b)).toFixed(1)}" fill="var(--f4)" opacity="0.85"/>`).join("") + line(`M${f.X(0)} ${f.Y(100 / bars.length)}H${f.X(2)}`, "ink", 1.6, 'stroke-dasharray="5 4"')];
  });
  const out = quiet(box); key(box, [["f4", "after the data", "band"], ["ink", "before: every delay as likely"]]);
  const go = () => { p.redraw(); const r = DATA.ranges[who]; say(out, `Middle: `, [longDelay(r[0])], `. With 90 %: ${rangeWords(r)}.`); }; show();
}

function futures(box, alt) {
  let goes = "stays", year = UNTIL, f; const show = choose(box, AHEAD, goes, (k) => { goes = k; go(); });
  const p = plot(box, alt, (W) => { const H = 340, F = DATA.futures[goes]; f = frame(W, H, [FIRST - 1, UNTIL + 1], [34, 56], { yticks: [36, 40, 44, 48, 52], xticks: yearAxis(FIRST, UNTIL, W), x: "year", y: "hottest day of the year, °C" }); return [H, beyond(f, W, H, LAST + 0.5) + f.s + inBox("fu", f, W, H, within(f, SPAN, F.level, "f1", 0.2) + within(f, SPAN, F.location, "f4") + maxima(f) + line(`M${f.X(year)} ${f.T}V${H - f.B}`, "ink", 1.2))]; });
  const out = quiet(box); key(box, [["ink", "the hottest day of a year", "dot"], ["f4", "location, and 90 %", "band"], ["f1", `${T100}-year level, and 90 %`, "band"]]);
  const go = () => { p.redraw(); const a = DATA.futures[goes].location[year - FIRST], b = DATA.futures[goes].level[year - FIRST]; say(out, `${year}: the location is `, [degrees(a[0])], ` (${both(a)}), and the ${T100}-year level `, [degrees(b[0])], ` (${both(b)}).`); }, move = (t) => { year = clamp(t, FIRST, UNTIL); go(); }; hover(p.svg, (x) => move(Math.round(f.back(x))), () => {}); arrows(p.svg, (d) => move(year + d)); show();
}

function map(box, alt) {
  const M = DATA.map, lead = unpack(M.lead, Int16Array), warm = unpack(M.warming, Int16Array); let what = "lead", pick = -1; const show = choose(box, [["lead", "Box against line"], ["warm", "Warming since 1950"]], what, (k) => { what = k; go(); });
  const m = chart(box, alt, M, () => (what === "lead" ? [-1, 1, "line", "box", "which one explains the record better, by up to 8 nats"] : [0, 1, "0 °C", "6 °C", "how much the location rose from 1950 to 2025"]), (c) => (what === "lead" ? lead[c] / 800 : warm[c] / 600), (f) => (pick < 0 ? "" : ringed(f, pick))), out = quiet(box);
  const go = () => { m.redraw(); const v = lead[pick] / 100; say(out, `${m.named(pick)[0].toUpperCase()}${m.named(pick).slice(1)}: `, [`the ${v > 0 ? "box" : "line"} is ahead by ${num(Math.abs(v), 1)} nats`], `, and the location rose by ${num(warm[pick] / 100, 1)} °C.`); }; pick = m.near(...M.places.zaragoza); m.onCell((c) => { pick = c; go(); }); show();
}

const FIGURES = { stove, record, alone, delay, futures, map };
