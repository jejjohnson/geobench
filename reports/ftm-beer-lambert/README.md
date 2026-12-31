# One slab of gas: Beer–Lambert

The fits and figures of chapter 8 of the methane series in plumax (`docs/methane/`): how much light methane takes, when a straight line will do, and which way the light goes. All pages share one slab of air at 288 K and 1 atm, with 1.9 ppm of methane (11 g above each square metre), and one band at 2317 nm that is 8.5 nm wide.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 8.1 One slab of gas (`ftm_one_slab.md`) | `fit_slab.py`, `draw_one_slab.py`, `one_slab.js` | `methane-one-slab` |
| 8.2 Where the line bends (`ftm_where_it_bends.md`) | `fit_bend.py`, `draw_where_it_bends.py`, `where_it_bends.js` | `methane-where-it-bends` |
| 8.3 The light path (`ftm_light_path.md`) | `fit_path.py`, `draw_light_path.py`, `light_path.js` | `methane-light-path` |

What came out of 8.1:

- **Today's methane takes 12.5 % of the light in the band**, and 71 % at the darkest line near 4316 cm⁻¹. Twice the methane takes 1.7 times as much.
- **A band is not one colour.** 16 times today's methane takes 60 % of its light. Read with one mean absorption that is 6 times.
- **An error of 0.5 % in the light is 2.6 to 4.8 % in the gas**, and least at 4 to 8 times today's methane.

What came out of 8.2, with the Sun at 35° and the satellite straight above:

- **A line from today's air misses 1.8 % of 1,000 ppm·m, 16 % of 10,000 and 64 % of 100,000.** It passes 5 % at 2,840 ppm·m; on a strong line in a narrow band at 1,180, between the lines at 192,000.
- **A line from empty air misses 36 % of every plume**, since the strong lines are dark before the plume comes.
- **Over a whole plume the line misses 0.7 % at 1,000 kg/h, 6 % at 10,000 and 32 % at 100,000** (3 m/s, pixels of 30 m).
- **A table with 201 entries is exact to 1 part in 10,000**, if they lie close together for faint plumes, as radtrax puts them.

What came out of 8.3:

- **At Hassi Messaoud the air mass goes from 2.08 in June to 2.95 in December**, 42 % more, and a plume gets 22 % darker.
- **Without the methane of the air the signal would be 1.5 to 2 times too large.**
- **A plume 200 m up throws two shadows.** With the Sun at 60° across the wind its richest pixel reads 39 % of the truth, and the whole plume 100 %.

| File | What it is |
|---|---|
| `lines.dvc` | The lines of methane from 4195 to 4405 cm⁻¹, in HITRAN's format, cut out of the download of 31 December 2026 for chapter 7 (`hitran.org`, all isotopologues) |
| `fit_table.py` | The cross-sections in the slab, from the lines, with radtrax's Voigt sum |
| `gas.py` | The slab, the band and the units |
| `plume.py` | plumax's Gaussian plume on cells of 10 m, with a ray at a slant |
| `light.js`, `figures.py` | What the figures share |
| `check_light.py` | Checks of the numbers against other ways to them, by hand |

One slab at the pressure of the ground takes more light than the real air in layers. That is for chapter 9.
