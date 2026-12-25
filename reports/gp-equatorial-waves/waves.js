// ---- shared tools: numbers in base64, colours, buttons
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
function palette() { const low = rgb("f4"), mid = rgb("paper"), high = rgb("f1"), deep = rgb("ink"); return (v) => { const t = clamp(v, -1, 1), a = Math.abs(t), end = t < 0 ? low : high; return mid.map((m, i) => { const c = m + (end[i] - m) * Math.min(1, a * 1.25); return a > 0.8 ? c + (deep[i] - c) * (a - 0.8) * 1.6 : c; }); }; }
const css = (c) => `rgb(${c.map(Math.round).join(",")})`, themed = (draw) => new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
const PARTS = [["mjo", "MJO"], ["kelvin", "Kelvin waves"], ["rossby", "Rossby waves"], ["slow", "slow part"], ["red", "red noise"]], WORD = Object.fromEntries(PARTS);
const bytes = (s) => unpack(s, Int8Array), floats = (s) => unpack(s, Float32Array);
// a table of numbers in −1 … 1 as a picture inside an svg
function picture(value, cols, rows, x, y, w, h, colour) {
  const c = document.createElement("canvas"); c.width = cols; c.height = rows; const g = c.getContext("2d"), im = g.createImageData(cols, rows);
  for (let i = 0; i < rows * cols; i++) { const q = colour(value(i)); im.data[4 * i] = q[0]; im.data[4 * i + 1] = q[1]; im.data[4 * i + 2] = q[2]; im.data[4 * i + 3] = 255; }
  g.putImageData(im, 0, 0);
  return `<image href="${c.toDataURL()}" x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated"/>`;
}
const LONS = [[0, "0°"], [90, "90° E"], [180, "180°"], [270, "90° W"]];
const one = () => { const a = rgb("paper"), b = rgb("f4"), d = rgb("ink"); return (v) => { const t = clamp(v, 0, 1); return a.map((q, i) => { const c = q + (b[i] - q) * Math.min(1, t * 1.4); return t > 0.7 ? c + (d[i] - c) * (t - 0.7) * 1.8 : c; }); }; };
// longitude to the right, days downwards; `extra(X, Y)` draws on top
function hovmoller(parent, alt, value, rows, H, first, words, extra = () => "") {
  const p = plot(parent, alt, (W) => {
    const L = 34, T = 18, B = 20, w = W - L - 4, h = H - T - B, X = (lon) => L + (lon / 360) * w, Y = (d) => T + ((d - first) / rows) * h;
    let s = picture(value(), 120, rows, L, T, w, h, palette());
    for (const [v, t] of LONS) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + text(X(v), H - 3, t, v ? "middle" : "start");
    for (let d = Math.ceil(first / 30) * 30; d <= first + rows; d += 30) if (d > first) s += text(L - 5, Y(d) + 4, num(d, 0), "end");
    return [H, s + text(0, 11, words, "start") + extra(X, Y, w)];
  });
  themed(p.redraw); p.where = (e) => { const [x, y] = at(p.svg, e), W = p.svg.clientWidth; return [clamp(Math.floor(((x - 34) / (W - 38)) * 120), 0, 119), clamp(Math.floor(((y - 18) / (H - 38)) * rows), 0, rows - 1)]; };
  return p;
}
const cloud = (box) => key(box, [["f4", "less radiation than usual: high clouds", "dot"], ["f1", "more than usual: clear sky", "dot"]]);
const cross = (X, Y, i, d) => `<rect x="${X(i * 3) - 3}" y="${Y(d) - 3}" width="9" height="9" fill="none" stroke="var(--ink)" stroke-width="2"/>`;
const place = (i) => { const l = i * 3 + 1.5; return l < 180 ? `${num(l, 1)}° E` : `${num(360 - l, 1)}° W`; };

const date = (n, first) => new Date(Date.UTC(...first) + n * 864e5).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const JAN = [2015, 0, 1], day = (n) => date(n, JAN), PICK = DATA.pick;

// ---- the data
function start(box, alt) {
  const y = bytes(DATA.maps.y); let pick = PICK, path = false;
  const p = hovmoller(make("div", box), alt, () => (i) => y[i] / 45, 180, 440, 0, "days from 1 January 2015", (X, Y, w) => {
    let s = cross(X, Y, ...pick); if (!path) return s;
    for (const [v, dash] of [[5, ""], [12, "7 5"]]) { const days = Math.min(180 - pick[1], (360 - pick[0] * 3) * 111195 / v / 86400); s += `<line x1="${X(pick[0] * 3)}" y1="${Y(pick[1])}" x2="${X(pick[0] * 3 + (days * 86400 * v) / 111195)}" y2="${Y(pick[1] + days)}" stroke="var(--ink)" stroke-width="2" stroke-dasharray="${dash}"/>`; }
    return s;
  });
  const tell = () => { p.redraw(); const v = y[pick[1] * 120 + pick[0]]; say(out, `${day(pick[1])}, ${place(pick[0])}: `, [`${num(v, 0)} W/m²`], path ? ". Solid line: something that goes east at 5 m/s, like the MJO. Dashed: 12 m/s, like a Kelvin wave." : " from the usual value."); };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { pick = p.where(e); tell(); });
  cloud(box); const g = spaced(box), b = button(g, "Show two speeds", () => { path = !path; b.setAttribute("aria-pressed", path); tell(); }); b.setAttribute("aria-pressed", false);
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; tell();
}

// ---- the plane of waves: 31 wavenumbers (−15 … 15) by 41 frequencies (0 … 0.2 cycles a day)
const PLANE = Object.fromEntries(PARTS.map(([k]) => [k, floats(DATA.plane[k])])), COV = Object.fromEntries(PARTS.map(([k]) => [k, floats(DATA.cov[k])]));
const NOISE = DATA.noise;
const MM = Object.fromEntries(PARTS.map(([k]) => [k, floats(DATA.mm[k])])), WW = Object.fromEntries(PARTS.map(([k]) => [k, floats(DATA.ww[k])]));
function plane(parent, alt, value, colour, extra = () => "", H = 300) {
  const p = plot(parent, alt, (W) => {
    const L = 30, T = 18, B = 34, w = W - L - 4, h = H - T - B, X = (m) => L + ((m + 15.5) / 31) * w, Y = (f) => T + h - ((f + 0.0025) / 0.205) * h; let s = "";
    const v = value(); s += picture((i) => v((40 - Math.floor(i / 31)) * 31 + (i % 31)), 31, 41, L, T, w, h, colour());
    s += `<line x1="${X(0)}" x2="${X(0)}" y1="${T}" y2="${T + h}" stroke="var(--muted)" stroke-dasharray="2 4"/>`;
    for (const m of [-10, -5, 0, 5, 10]) s += text(X(m), H - B + 14, num(Math.abs(m), 0)); s += text(L, H - 3, "← to the west", "start") + text(W - 4, H - 3, "to the east →", "end");
    for (const f of [0.05, 0.1, 0.2]) s += text(L - 4, Y(f) + 4, num(1 / f, 0), "end");
    return [H, s + text(0, 11, "period, days", "start") + extra(X, Y)];
  }); themed(p.redraw);
  p.where = (e) => { const [x, y] = at(p.svg, e), W = p.svg.clientWidth; return [clamp(Math.floor(((x - 30) / (W - 34)) * 31), 0, 30), clamp(40 - Math.floor(((y - 18) / (H - 52)) * 41), 0, 40)]; };
  return p;
}
function spectra(box, alt) {
  const on = Object.fromEntries(PARTS.map(([k]) => [k, true])), SEEN = floats(DATA.seen); let product = false, seen = false;
  const row = make("div", box, "row"), a = make("div", row), b = make("div", row); make("b", a, "", "Variance of each wave"); make("b", b, "", "Covariance with one place and day");
  const live = () => PARTS.map(([k]) => k).filter((k) => on[k]), sum = (T, i) => live().reduce((s, k) => s + T[k][i], 0);
  const cov = (t, l) => { const c = (t, l) => sum(COV, t * 61 + l), top = c(40, 30) || 1; return product ? (c(40, l) * c(t, 30)) / top / top : c(t, l) / top; };
  const shade = (v) => (Math.log10(v) - 1.5) / 2.5;   // 32 to 10,000 (W/m²)²
  const P = plane(a, alt, () => {
    if (seen) return (i) => shade(SEEN[i]);
    const total = live().reduce((s, k) => s + COV[k][40 * 61 + 30], 0) || 1, f = (i) => (product ? (sum(MM, i % 31) + sum(MM, 30 - (i % 31))) / 2 * sum(WW, Math.floor(i / 31)) / total : sum(PLANE, i)); return (i) => shade(f(i) + NOISE);
  }, one);
  const Q = plot(b, "The covariance between two readings, against their distance in longitude and in days", (W) => {
    const H = 300, L = 30, T = 18, B = 34, w = W - L - 4, h = H - T - B; let s = picture((i) => cov(Math.floor(i / 61), i % 61), 61, 81, L, T, w, h, palette());
    for (const v of [-120, 0, 120]) s += text(L + ((v + 180) / 360) * w, H - B + 14, v ? num(Math.abs(v), 0) + "°" : "0"); for (const v of [-30, 0, 30]) s += text(L - 4, T + ((v + 40.5) / 81) * h + 4, num(v, 0), "end");
    return [H, s + text(0, 11, "days later (downwards)", "start") + text(L, H - 3, "← west of it", "start") + text(W - 4, H - 3, "east of it →", "end")];
  }); themed(Q.redraw);
  const g = spaced(box), all = PARTS.map(([k, w]) => { const q = button(g, w, () => { on[k] = !on[k]; seen = false; tell(); }); return [k, q]; }), f = button(g, "Force one product", () => { product = !product; seen = false; tell(); }), r = button(g, "Show the record", () => { seen = !seen; tell(); });
  const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const tell = () => { all.forEach(([k, q]) => q.setAttribute("aria-pressed", on[k])); f.setAttribute("aria-pressed", product); r.setAttribute("aria-pressed", seen); P.redraw(); Q.redraw(); const n = live(); say(out, ...(seen ? ["On the left now: ", ["what the satellite saw"], ", its power averaged over each square. The covariance on the right is still the model's."] : !n.length ? ["Switch a part on."] : product ? ["One kernel in longitude times one in days. ", ["East and west are now the same"], ", and the tilted stripes are gone."] : [n.map((k) => WORD[k]).join(" + "), ". A stripe that goes down to the right is something that ", ["travels to the east"], "."])); };
  key(box, [["f4", "the stronger the colour, the more variance", "band"]]); tell();
}

// ---- the share of one part in each wave, and the box of the usual way
const BOX = Object.fromEntries(Object.entries(DATA.boxes).map(([k, v]) => [k, bytes(v)]));
function share(box, alt) {
  let part = "mjo", pick = [17, 5]; const total = (i) => PARTS.reduce((s, [k]) => s + PLANE[k][i], NOISE);
  const holder = make("div", box); holder.style.maxWidth = "34rem";
  const P = plane(holder, alt, () => (i) => PLANE[part][i] / total(i), one, (X, Y) => {
    let s = `<rect x="${X(pick[0] - 15.5)}" y="${Y(pick[1] * 0.005 + 0.0025)}" width="${X(1) - X(0)}" height="${Y(0) - Y(0.005)}" fill="none" stroke="var(--ink)" stroke-width="2"/>`;
    const b = BOX[part], has = (c, r) => c >= 0 && c < 31 && r >= 0 && r < 41 && b[r * 31 + c]; let edge = "";
    if (b) for (let r = 0; r < 41; r++) for (let c = 0; c < 31; c++) if (has(c, r)) {
      const x0 = X(c - 15.5), x1 = X(c - 14.5), y0 = Y(r * 0.005 - 0.0025), y1 = Y(r * 0.005 + 0.0025);
      if (!has(c - 1, r)) edge += `M${x0},${y0}V${y1}`; if (!has(c + 1, r)) edge += `M${x1},${y0}V${y1}`; if (!has(c, r - 1)) edge += `M${x0},${y0}H${x1}`; if (!has(c, r + 1) && r < 40) edge += `M${x0},${y1}H${x1}`;
    }
    s += `<path d="${edge}" fill="none" stroke="var(--f1)" stroke-width="2.5"/>`;
    return s;
  }, 330);
  const go = choose(box, PARTS, "mjo", (k) => { part = k; if (out) tell(); }); key(box, [["f4", "share kept: the stronger the colour, the more", "band"], ["f1", "the box of the usual way"]]);
  const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  function tell() { P.redraw(); const [c, r] = pick, i = r * 31 + c, m = c - 15, pct = (k) => num((100 * PLANE[k][i]) / total(i), 0) + " %"; say(out, `${Math.abs(m)} waves around the Earth${m ? (m > 0 ? ", to the east" : ", to the west") : ""}, ${r ? "every " + num(200 / r, 0) + " days" : "standing still or slower than 400 days"}: `, [PARTS.map(([k, w]) => `${w} ${pct(k)}`).join(", ")], ", and the rest is white noise."); }
  P.svg.style.cursor = "pointer"; P.svg.addEventListener("click", (e) => { pick = P.where(e); tell(); }); go();
}

// ---- the parts
function split(box, alt) {
  const M = Object.fromEntries(Object.entries(DATA.maps).map(([k, v]) => [k, bytes(v)])); let part = "mjo", pick = PICK, usual = false;
  const p = hovmoller(make("div", box), alt, () => (i) => (part === "y" ? M.y[i] / 45 : (M[usual && M["box_" + part] ? "box_" + part : part][i] * 0.5) / 20), 180, 440, 0, "days from 1 January 2015", (X, Y) => cross(X, Y, ...pick));
  const go = choose(box, [["y", "All together"], ...PARTS], "mjo", (k) => { part = k; if (out) tell(); }), u = button(spaced(box), "Show the usual way", () => { usual = !usual; tell(); }); cloud(box);
  const out = make("div", box, "say"); out.style.minHeight = "4.2em";
  function tell() { p.redraw(); const i = pick[1] * 120 + pick[0], v = (k) => M[k][i] * 0.5, y = M.y[i], rest = y - PARTS.reduce((s, [k]) => s + v(k), 0); say(out, `${day(pick[1])}, ${place(pick[0])}: `, [`${num(y, 0)} W/m²`], " = ", PARTS.map(([k, w]) => `${w} ${num(v(k), 0)} ± ${num(DATA.bars[k], 0)}`).join(", "), `, white noise ${num(rest, 0)}.`, usual && M["box_" + part] ? ` The picture shows the usual way, which says ${num(v("box_" + part), 0)} here.` : ""); u.setAttribute("aria-pressed", usual); u.disabled = !M["box_" + part]; }
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { pick = p.where(e); tell(); }); go();
}

// ---- thirty days ahead
function ahead(box, alt) {
  const came = bytes(DATA.ahead.came), said = bytes(DATA.ahead.said), first = [2015, 2, 16]; let k = "said";
  const p = hovmoller(make("div", box), alt, () => (i) => (k === "said" && i >= 40 * 120 ? said[i - 40 * 120] * 0.5 / 20 : came[i] / 45), 70, 330, -40, "days from 16 March 2015", (X, Y, w) => `<line x1="${X(0)}" x2="${X(360)}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--ink)" stroke-width="2"/>` + text(X(355), Y(0) - 6, "last day that we know", "end", "ink"));
  const go = choose(box, [["said", "What we said that day"], ["came", "What came"]], "said", (q) => { k = q; p.redraw(); if (out) say(out, ...(q === "said" ? ["Below the line is the forecast, with colours twice as strong. The small and fast patterns ", ["are gone after a few days"], ", and what stays is wide and slow."] : [`The readings up to ${date(29, first)}.`])); }); cloud(box);
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}
const FIGURES = { start, spectra, share, split, ahead };
