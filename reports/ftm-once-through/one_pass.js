// ---- tutorial 1.1: from a valve to kilograms an hour
const D = DATA, S = D.shown, R = S.gas.rows, C = S.gas.columns, GAS = opened(S.gas), READ = opened(S.reading), BAND = opened(S.methane), NEXT = opened(S.beside);
const PAIR = [GAS, READ], LIGHT = [BAND, NEXT], kmh = (r, c) => `${num(((c - D.source[1]) * D.size) / 1000, 1)} km downwind`;

// ---- the chain as pictures: the same place after each step
function steps(box, alt) {
  const names = ["the gas", "light with methane", "light beside it", "the gas read back"], tools = make("div", box, "tools"), hosts = names.map(() => make("div", box)), out = quiet(box), over = () => leak(...D.source) + ruler(R); let w = 0, hit = null;
  const words = [["The true gas above each pixel. ", ["Not in any picture:"], " how high it is, and how fast it goes."], ["Channels that methane darkens. The plume takes at most ", [pc(S.deepest, 1)], " of the light. Sand and rock differ by more, so you don't see it."], [`The channel next to it. The ground looks the same here, and the methane takes ${num(D.weaker, 1)} times less.`], ["One picture over the other, and a straight line. ", ["Now the plume shows,"], ` with noise of ${about(D.noise)} ppm m in each pixel.`]];
  const value = [(i) => `${about(GAS[i])} ppm m of gas`, (i) => `light ${num(BAND[i], 0)} of 100`, (i) => `light ${num(NEXT[i], 0)} of 100`, (i) => `read as ${about(READ[i])} ppm m`];
  const tell = () => { say(out, ...words[w]); if (hit != null) out.append(` At the pointer, ${kmh(0, hit % C)}: ${value[w](hit)}.`); };
  const go = [0, 1, 2, 3].map((k) => (k % 3 === 0 ? sheet(hosts[k], alt, R, C, (i) => PAIR[k / 3][i], 2500, over, (r, c) => { hit = r * C + c; tell(); }) : picture(hosts[k], alt, R, C, (i) => grey(LIGHT[k - 1][i]), (i) => { hit = i; tell(); })));
  go.forEach((g) => g()); pick(tools, names, 0, (k) => { w = k; hosts.forEach((h, j) => { h.style.display = j === k ? "" : "none"; }); tell(); });
}

// ---- the outline, and what the same picture gives for it
function outlined(box, alt) {
  const host = make("div", box), at = S.steps.findIndex((s) => s.line === 2), masks = S.steps.map((s) => bits(s.mask)); let k = at;
  const go = sheet(host, alt, R, C, (i) => READ[i], 2500, () => outline(masks[k], R, C) + leak(...D.source) + ruler(R)); key(box, [["f1", "gas, full colour at 2,500 ppm m", "dot"], ["ink", "the outline"]]);
  const s = slider(box, "line, in noises:", 0, S.steps.length - 1, 1, at, (v) => num(S.steps[v].line, 1)), out = quiet(box), act = () => { k = s.value; go(); const q = S.steps[k]; q.rate ? say(out, `${kg(q.mass)} of gas, reaching ${num(q.length / 1000, 1)} km, in a wind of ${num(D.wind, 0)} m/s: `, [kgh(q.rate)], `. The valve lets out ${kgh(D.rate)}.`) : say(out, ["No pixel near the leak is above the line."], " So there's no plume, and no rate."); };
  sliding([s], act); act();
}

// ---- one more link of the real world at a time
const LINKS = { ground: ["real ground, no outline", "f4"], mask: ["with an outline", "f3"], torn: ["and a plume torn by gusts", "f2"], wind: ["and the wind of a weather model", "f1"] };
function links(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box);
  pick(tools, D.rates.map((r) => kgh(r.rate)), 1, (k) => { host.textContent = ""; const r = D.rates[k]; rowsOf(host, alt, Object.entries(LINKS).map(([n, [words, colour]]) => ({ words, colour, half: r.rows[n].half, likely: r.rows[n].likely.map((v) => clamp(v, -0.5, 3.2)), real: r.rows[n].likely, lost: { mask: r.lost.mask, torn: r.lost.torn, wind: r.lost.torn }[n] || 0, n })), { first: 3, x: [-0.5, 3.2], ticks: [0, 1, 2, 3].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "rate at the end over the true one", tell: (q) => [q.words[0].toUpperCase() + q.words.slice(1) + ": half of the answers are above ", [`${num(q.half, 2)} times`], ` the truth, and 8 of 10 lie between ${num(q.real[0], 2)} and ${num(q.real[1], 2)}.`, q.lost > 0 ? ` In ${pc(q.lost, 0)} of the pictures no plume was found.` : ""] }); });
}

// ---- errors that multiply
function mistakes(box, alt) {
  const tools = make("div", box, "tools"), names = ["gas per pixel", "outline", "length", "wind"], q = names.map((n) => slider(tools, n, -50, 50, 5, 20, (v) => `${v > 0 ? "+" : ""}${num(v, 0)} %`)), host = make("div", box), out = quiet(box), of = () => { const [g, m, l, w] = q.map((v) => 1 + v.value / 100); return [g, g * m, (g * m) / l, (g * m * w) / l]; };
  const words = ["the gas per pixel", "times the pixels: the mass", "over the length", "times the wind: the rate"];
  const p = bars(host, alt, { x: [0, 3.3], ticks: [0, 1, 2, 3].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "over the truth", rows: () => of().map((v, k) => [words[k], v, k === 3 ? "f1" : "f4", `${num(v, 2)}`]), under: (f, W, H) => upright(f, H, f.X(1), "ink") });
  const go = () => { p.redraw(); say(out, "At the end the rate is ", [`${num(of()[3], 2)} times`], " the true one. A length that's too long makes the rate smaller."); }; sliding(q, go);
  pick(make("div", box, "tools"), ["all four push up", "all four 20 % too high"], 1, (k) => { [20, 20, k ? 20 : -20, 20].forEach((v, j) => { q[j].input.value = v; q[j].put(); }); go(); });
}

// ---- five teams on leaks that went through a meter
const TEAMS = D.teams.each, INKS5 = { GHGSat: "f1", Kayrros: "f2", LARS: "f3", Harvard: "f4", SRON: "ink" };
function teams(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box); let told = 0;
  const go = dots(host, alt, { logx: true, logy: true, x: [150, 9000], y: [150, 9000], xticks: [[200, "200"], [500, "500"], [1000, "1,000"], [2000, "2,000"], [5000, "5,000"]], yticks: [[200, "200"], [500, "500"], [1000, "1,000"], [2000, "2,000"], [5000, "5,000"]], xlab: "through the meter, kg/h", ylab: "said by the team, kg/h", first: 9, lines: () => [[[150, 9000], [150, 9000], "ink", true]], keys: Object.entries(INKS5).map(([n, c]) => [c, n, "dot"]), points: () => TEAMS.map((t) => ({ x: t.rate, y: told ? t.said_told : t.said, colour: INKS5[t.Team], t })), tell: (q) => [`${q.t.Team} with ${q.t.Satellite}, ${+q.t.day.slice(8)} ${q.t.day.slice(5, 7) === "10" ? "October" : "November"} 2021: `, [`${kgh(q.y)}`], ` for a true ${kgh(q.x)}. Its wind was ${num(told ? q.t.said_wind_told : q.t.said_wind, 1)} m/s, the mast's ${num(q.t.wind, 1)}.`] });
  pick(tools, ["first answer", "after they were told the wind"], 0, (k) => { told = k; go(); });
}

// ---- two errors that hide each other
function hidden(box, alt) {
  const T = D.teams.rows, rows = [["wind", "first answer: their wind", "f4"], ["swapped", "the rest of their chain", "f3"], ["blind", "both together: their rate", "f1"], ["told", "told the wind: their rate", "f2"]].map(([n, words, colour]) => ({ words, colour, half: T[n].middle, likely: T[n].middle_likely, n }));
  rowsOf(box, alt, rows, { first: 2, x: [0.55, 1.55], ticks: [0.6, 0.8, 1, 1.2, 1.4].map((t) => [t, t === 1 ? "1 = true" : num(t, 1)]), xlab: "middle of 31 answers, over the truth", tell: (q) => [q.words[0].toUpperCase() + q.words.slice(1) + ": ", [`${num(q.half, 2)} times`], ` the truth in the middle (8 of 10 redraws of the passes: ${num(q.likely[0], 2)} to ${num(q.likely[1], 2)}). A single answer is off by a typical factor of ${num(T[q.n].factor, 2)}.`] });
}

const FIGURES = { steps, outlined, links, mistakes, teams, hidden };
