// ---- what the figures of chapter 11 share: maps of gas, days, and tonnes
const D = DATA, dayOf = (d) => new Date(`${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: D.years ? "numeric" : undefined, timeZone: "UTC" });
const gasShade = (v, full) => [v > 0 ? "f1" : "f4", Math.abs(v) / full], ppmm = (v) => `${v < 0 ? "−" : ""}${count(Number(Math.abs(v).toPrecision(2)))} ppm·m`, tonnes = (kg) => `${num(kg / 1000, kg < 9950 ? 1 : 0)} t/h`;
