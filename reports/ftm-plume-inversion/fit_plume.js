// ---- tutorial 20.1: a plume that predicts the picture
const D = DATA, { rows, columns } = D.reading, READ = opened(D.reading), AT = D.source, FULL = 4000;
const rmsOf = (m) => Math.sqrt(READ.reduce((t, v, i) => t + (v - m[i]) ** 2, 0) / READ.length);
const gasKey = (box) => key(box, [["f1", "gas, full colour at 4,000 ppm m", "dot"], ["f4", "less than none", "dot"]]);

// ---- by hand
function hand(box, alt) {
  const tools = make("div", box, "tools"), S = D.straight, t = { place: [0, 0], growth: 0.75 };
  const rate = slider(tools, "Leak", 200, 4000, 50, 800, kgh), turn = slider(tools, "Direction", -30, 30, 0.5, -15, turnOf), width = slider(tools, "Width at 1 km", 30, 200, 2, 120, (v) => `${v} m`);
  const first = sheet(make("div", box), alt, rows, columns, (i) => READ[i], FULL, () => leak(AT[0] - 0.5, AT[1] - 0.5) + ruler(rows) + label(columns - 4, 8, "what we see", "end"));
  let m = READ; const second = sheet(make("div", box), "The picture that the plume of the sliders predicts", rows, columns, (i) => m[i], FULL, () => leak(AT[0] - 0.5, AT[1] - 0.5) + label(columns - 4, 8, "what the plume predicts", "end"));
  const third = sheet(make("div", box), "What is left when the prediction is taken from the picture", rows, columns, (i) => READ[i] - m[i], FULL, () => label(columns - 4, 8, "what is left", "end"));
  gasKey(box); const out = quiet(box), show = (q) => { m = chainOf(q, rows, columns, AT, D.rule); second(); third(); say(out, "A typical pixel is off by ", [`${count(rmsOf(m))} ppm m`], `. The best plume of this kind leaves ${count(S.left)}.`); };
  const go = () => { for (const s of [rate, turn, width]) s.put(); show({ ...t, line: rate.value / D.wind / kgHour, turn: turn.value, width: width.value }); };
  button(make("div", tools, "group"), "Let the computer fit it", () => { rate.value = S.rate; turn.value = S.turn; width.value = S.width; Object.assign(t, { place: S.place, growth: S.growth }); show(S); });
  for (const s of [rate, turn, width]) s.input.oninput = go; first(); go();
}

// ---- starts
function starts(box, alt) {
  const tools = make("div", box, "tools"), S = D.starts, best = Math.min(...S.map((s) => s.cost)), every = S[1].at - S[0].at; const from = slider(tools, "Start in the direction", -180, 180 - every, every, -90, (v) => `${v}°`);
  const now = () => S[Math.round((from.value - S[0].at) / every)], go = sheet(box, alt, rows, columns, (i) => READ[i], FULL, () => wayOf(now().at, AT, "muted", 1.5) + wayOf(now().turn, AT, "ink") + leak(AT[0] - 0.5, AT[1] - 0.5) + ruler(rows)); key(box, [["muted", "where the fit starts (short)"], ["ink", "where it ends (long)"]]); const out = quiet(box);
  const act = () => { from.put(); go(); const s = now(), good = s.cost < best + 60; say(out, "The fit ends at ", [kgh(s.rate)], ` in the direction ${num(s.turn, 0)}°. `, good ? "It found the plume." : "It missed the plume and is stuck on a patch of ground."); }; from.input.oninput = act; act();
}

// ---- bends
function bends(box, alt) {
  const V = { straight: opened(D.straight.picture), bent: opened(D.bent.picture) }, tools = make("div", box, "tools"); let n = "straight";
  const path_ = () => { const [x, y] = D[n].path; return `<path d="${x.map((v, k) => `${k ? "L" : "M"}${(AT[1] + v / D.rule.size).toFixed(1)},${(AT[0] + y[k] / D.rule.size).toFixed(1)}`).join("")}" fill="none" stroke="var(--ink)" stroke-width="0.8"/>`; };
  const a = sheet(make("div", box), alt, rows, columns, (i) => READ[i], FULL, () => path_() + leak(AT[0] - 0.5, AT[1] - 0.5) + ruler(rows) + label(columns - 4, 8, "what we see", "end")), b = sheet(make("div", box), "The prediction", rows, columns, (i) => V[n][i], FULL, () => label(columns - 4, 8, "what the plume predicts", "end")), c = sheet(make("div", box), "What is left", rows, columns, (i) => READ[i] - V[n][i], FULL, () => label(columns - 4, 8, "what is left", "end"));
  gasKey(box); const out = quiet(box); pick(tools, ["straight", "with bends"], 0, (k) => { n = ["straight", "bent"][k]; a(); b(); c(); const s = D[n]; say(out, "Leak: ", [kgh(s.rate)], ` (true: ${count(D.rate)}). A typical pixel is off by `, [`${count(s.left)} ppm m`], `. The fit itself claims to know the leak to ${pc(s.bar, 0)}.`); });
}

// ---- scores
function scores(box, alt) {
  const N = [["mass", "mass in the mask over the longest way (19.4)", "f2"], ["straight", "straight plume", "f1"], ["bent", "plume with bends", "f3"]], of = (get) => N.map(([n, words, colour]) => ({ ...get(D.scores[n]), words, colour })), sets = [of((s) => s.all), ...[0, 1, 2].map((k) => of((s) => s.sizes[k]))];
  views(box, ["all 200", "small leaks", "middle", "large"], 0, sets.map((r) => (h) => rowsOf(h, alt, r, { ...overTruth, first: 1, tell: ratio })));
}

const FIGURES = { hand, starts, bends, scores };
