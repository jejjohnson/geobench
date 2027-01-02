// ---- tutorial 1.2: one leak in every unit
const D = DATA, PPM = D.unit * 1e6;   // mg/m2, near sea level
const sizeOf = (r) => (r < 0.001 ? `${said(r * 1e6)} mg/h` : r < 1 ? `${said(r * 1000)} g/h` : r < 1e4 ? `${said(r)} kg/h` : `${said(r / 1000)} t/h`);

// ---- type a leak once, read it in the units of everybody
function convert(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "leak", -2, 5, 0.05, 3, (v) => sizeOf(10 ** v)), host = make("div", box); host.style.cssText = "display:grid;grid-template-columns:1fr auto;gap:0.3rem 1rem;margin:0.6rem 0"; const year = 24 * D.days, out = quiet(box);
  const rows = (r) => [["a worker at the valve", `${said(r / 60 * 1000)} g a minute`], ["a US gas engineer", `${said(r / D.volumes["standard cubic foot"])} scf an hour`], ["a European one", `${said(r / D.volumes["normal cubic metre"])} normal m³ an hour`], ["a national inventory", `${said((r * year) / 1000)} t a year`], ["a climate report", `${said((r * year * D.warming["over 100 years"]) / 1000)} t of CO₂-equivalent a year`], ["a global modeller", `${said((r * year) / 1e9)} Tg a year`], ["a farmer", `${said(r / D.ladder.find((l) => l.name === "a dairy cow").rate)} cows`]];
  const go = () => { const r = 10 ** a.value; host.textContent = ""; for (const [w, v] of rows(r)) { make("span", host, "", w); const q = make("b", host, "", v); q.style.textAlign = "right"; } say(out, "The same ", [sizeOf(r)], ", for seven people."); }; sliding([a], go); go();
}

// ---- one plume, three ways to look at it
function sights(box, alt) {
  const V = D.views.rows, x = V.map((v) => v.way / 1000), B = D.ground_ppb, nose = V.map((v) => (v.nose * 1000) / B), whole = V.map((v) => v.whole / B), pix = ["GHGSat", "TROPOMI"].map((n) => V.map((v) => v.pixels[n] / B)), side = (n) => D.views.pixels[n].side, L = (v) => v.map(lg);
  curves(box, alt, { x, log: true, first: V.findIndex((v) => v.way === 1000), ticks: [[0.05], [0.1], [0.2], [0.5], [1], [2], [5]].map(([v]) => [v, String(v)]), xlab: "km downwind of the leak", ylab: "extra methane, over what's in the air anyway", y: [-3.2, 3], rows: [-3, -2, -1, 0, 1, 2].map((v) => [v, ["0.1 %", "1 %", "10 %", "1×", "10×", "100×"][v + 3]]), left: 52, lines: () => [{ y: L(nose), colour: "f1" }, { y: L(whole), colour: "f2" }, { y: L(pix[0]), colour: "f3", dash: true }, { y: L(pix[1]), colour: "f4", dash: true }], keys: [["f1", "a nose at 1.5 m"], ["f2", "the whole air above it"], ["f3", `a pixel of ${num(side("GHGSat"), 0)} m`], ["f4", `a pixel of ${num(side("TROPOMI") / 1000, 1)} km`]], tell: (i) => [`${V[i].way < 1000 ? `${V[i].way} m` : `${num(x[i], 1)} km`} downwind, in the middle of the plume: `, [`${said(V[i].nose)} ppm`], " for a nose, ", [`${said(V[i].column)} ppm m`], ` straight up, which is ${said(V[i].whole)} ppb of all the air above you.`] });
}

// ---- what a ppm m weighs
function weigh(box, alt) {
  const tools = make("div", box, "tools"), t = slider(tools, "temperature", -20, 45, 1, 15, (v) => `${num(v, 0)} °C`), p = slider(tools, "pressure", 600, 1030, 5, 1015, (v) => `${num(v, 0)} hPa`), host = make("div", box), out = quiet(box), of = () => (PPM * (p.value / D.near.pressure) * D.near.temperature) / (t.value + 273.15), places = { "sea level, 15 °C": [15, 1015], "Permian, a middling hour": [D.year.middle[0], D.year.middle[1]], "Permian, a hot afternoon": [35, D.year.middle[1]], "La Paz": [8, 650] };
  const g = bars(host, alt, { x: [0, 0.88], ticks: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, num(v, 1)]), xlab: "mg of methane per m²", rows: () => [["the number in most handbooks", PPM, "f4", `${num(PPM, 3)} mg`], ["here", of(), "f1", `${num(of(), 3)} mg`]] });
  const go = () => { g.redraw(); const r = of() / PPM - 1; say(out, `1 ppm m weighs ${num(of(), 3)} mg/m² here. With the handbook's number a leak would come out `, [Math.abs(r) < 0.004 ? "right" : `${pc(Math.abs(1 / (1 + r) - 1), 0)} too ${r < 0 ? "high" : "low"}`], "."); }; sliding([t, p], go);
  pick(make("div", box, "tools"), Object.keys(places), 0, (k) => { const [a, b] = Object.values(places)[k]; t.input.value = a; p.input.value = b; t.put(); p.put(); go(); });
}

// ---- leaks from a stove to a blowout, and who sees them
function ladder(box, alt) {
  const tools = make("div", box, "tools"), host = make("div", box), names = Object.keys(D.limits), out = quiet(box); let s = names.indexOf("GHGSat"), p; const mid = () => Math.sqrt(D.limits[names[s]][0] * D.limits[names[s]][1]), big = (r) => r.rate >= mid();
  p = bars(host, alt, { x: [-5, 5.3], ticks: [[-5, "10 mg"], [-3, "1 g"], [-1, "100 g"], [1, "10 kg"], [3, "1 t"], [5, "100 t"]], xlab: "methane an hour", rows: () => D.ladder.map((r) => [r.name, lg(r.rate), big(r) ? "f1" : "f4", sizeOf(r.rate)]), under: (f, W, H) => `<rect x="${f.X(lg(D.limits[names[s]][0]))}" width="${Math.max(2, f.X(lg(D.limits[names[s]][1])) - f.X(lg(D.limits[names[s]][0])))}" y="${f.T}" height="${H - f.T - f.B}" fill="var(--ink)" opacity="0.3"/>` });
  key(box, [["f1", "seen more often than not"], ["f4", "missed more often than not"], ["ink", "half of such leaks are seen"]]);
  pick(tools, names, s, (k) => { s = k; p.redraw(); const [a, b] = D.limits[names[s]]; say(out, `${names[s]} sees half of the leaks of `, [Math.round(a) === Math.round(b) ? sizeOf(a) : `${said(a)} to ${said(b)} kg/h`], `, in a wind of ${num(D.wind, 0)} m/s. That's ${said(mid() / D.ladder[1].rate)} cows on one spot.`); });
}

// ---- mix-ups that multiply
function traps(box, alt) {
  const V = D.volumes, T = [["normal m³ taken as standard m³", V["standard cubic metre"] / V["normal cubic metre"]], ["the gas taken as pure methane", 1 / D.meter.share], ["a handbook's ppm m in the Permian", 1 / D.year.over[2]], ["kg of carbon taken as kg of methane", D.carbon], ["short tons taken as tonnes", 1 / D.short_ton], ["100 years of warming taken as 20", D.warming["over 100 years"] / D.warming["over 20 years"]]];
  const on = T.map((_, i) => i < 3), host = make("div", box), tools = make("div", box, "group"), out = quiet(box), total = () => T.reduce((a, [, f], i) => a * (on[i] ? f : 1), 1);
  const p = bars(host, alt, { x: [0, 1.5], ticks: [0, 0.5, 1].map((t) => [t, t === 1 ? "1 = true" : String(t)]), xlab: "what you report over the truth", rows: () => [["with the mix-ups below", total(), "f1", num(total(), 2)]], under: (f, W, H) => upright(f, H, f.X(1)) });
  const go = () => { p.redraw(); const n = on.filter(Boolean).length; say(out, n ? `${n} mix-up${n > 1 ? "s" : ""}: you report ` : "No mix-up: you report ", [`${num(total(), 2)} times`], " the truth."); };
  T.forEach(([w, f], i) => { const b = button(tools, `${w}: × ${num(f, 2)}`, () => { on[i] = !on[i]; b.setAttribute("aria-pressed", on[i]); go(); }); b.setAttribute("aria-pressed", on[i]); }); go();
}

const FIGURES = { convert, sights, weigh, ladder, traps };
