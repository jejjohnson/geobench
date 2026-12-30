// ---- what the figures of chapter 11 share: a curve with its range over the years, and years that nobody has seen
const [FIRST, LAST, UNTIL] = DATA.years, TOP = DATA.maxima;
const within = (f, xs, rows, k, o = 0.22) => band(f, xs, rows, k, o) + middle(f, xs, rows, k, 2.4);
const maxima = (f, late = Infinity) => TOP.map((v, i) => dot(f.X(FIRST + i), f.Y(v), FIRST + i > late ? "f2" : "ink", 3)).join("");
