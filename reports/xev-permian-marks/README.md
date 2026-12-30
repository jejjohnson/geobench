# The sizes of methane plumes

The fits and figures of chapter 19 of the extremes series in pyrox: 19.1 "Events with a size" (`docs/xtreme/xev_marks.md`), 19.2 "When the sizes move" (`xev_moving_marks.md`) and 19.3 "A normalising flow for the sizes" (`xev_flow_marks.md`). An event is a methane plume that an aircraft saw over the Permian Basin, and its mark is the rate of the plume, or its mass and length.

The record is `data/raw/permian_plumes` (3,067 plumes in 43 flights of autumn 2019, and 1,505 later) and `data/raw/permian_looks` (1,222 plumes in 13 flights of spring 2024, with the wind). The name of a plume holds the second at which its flight strip began, so the clock runs only while an aircraft flies, and the plumes are spread over their strip at random (`plumes.py`).

## What came out

**19.1, a pace and a law of sizes** (2019).

- The likelihood is the times' half plus the sizes' half: fitted together or one by one, the posterior is the same.
- A lognormal law gains 0.123 nats a plume over an exponential one on hidden flights, a Pareto law 0.023 and a gamma law 0.007. The lognormal expects 7.5 plumes above 5,000 kg/h, and 18 came.
- 480 plumes (16 %) carry half of the sum, and the largest 1 % carry 10 %. The mean of ten plumes is too low in 61 % of the draws.
- Flights differ far more than one pace and one law allow: the 90 % range of a hidden flight's sum holds in 13 of 37 flights, in 31 when the paces differ, and in 36 when the sizes differ too.

**19.2, sizes that move** (2024, and the dates of 2019).

- With twice the wind the plumes are 1.6 times as large (slope 0.66, 0.56 to 0.76). A line through the dates has no skill on hidden flights.
- Plumes up to 150 kg/h come 17 times an hour below 2.5 m/s and 2 times an hour above 5 m/s. For those above 500 kg/h there's no clear trend. One law of leaks seen through the wind scores as well as the line. But then the sum of an hour should fall with the wind to the power −0.62 (−0.80 to −0.47), and in the record it's −0.01 (−0.44 to 0.31). So hiding the small ones isn't the whole story, and errors of the wind are the first suspect. The model can't say how many leaks are missed either: 8 to 33 % are seen at 2 m/s.
- The fall of 43 % a month in autumn 2019 is 30 % with a level for each aircraft, with a range of 2 to 50 % once whole flights are drawn again (24 to 58 % for the 43 %). Plumes counted one by one find a false trend in 77 % of made campaigns, where 10 % would be right.

**19.3, a flow** (`gauss_flows` through `pyrox_flows`).

- Over a normal law of the logarithms a flow gains nothing for the rate, 0.083 nats a plume for the mass, and 0.462 for the mass and the length together. A mixture of normals gains the same (0.000, 0.081, 0.456) about 20 times as fast.
- On made marks with the shape of the masses (one number each), both need about 100 marks to match the normal law and 300 to beat it clearly.
- One plume in ten has the longest length that is measured, 285 m. Without these plumes the gain for the pair is 0.09.

## Files

| File | What it is |
|---|---|
| `plumes.py` | The plumes and their strips, on the clock of the hours in the air |
| `fit_marks.py` → `fits/marks.json` | 19.1: both halves, four laws, shuffled flights, and the sums of hidden flights |
| `fit_moving_marks.py` → `fits/moving_marks.json` | 19.2: the line on the wind, and one law of leaks seen through it. A minute and a half |
| `fit_season.py` → `fits/season.json` | 19.2: the trend of 2019, and the next strip from the ones before it |
| `flows.py`, `fit_flow_marks.py` → `fits/flow_marks.json` | 19.3: the normal law, the mixture and the flow on hidden flights. Four minutes |
| `fit_flow_study.py` → `fits/flow_study.json` | 19.3: how many made marks each law needs. Five minutes |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |
| `check_marks.py` | The numbers by another way. Run by hand |

Run it from the root of the repository: `pixi run dvc repro reports/xev-permian-marks/dvc.yaml`. The settings are in `configs/reports/xev-permian-marks.yaml`.

The authors of the plumes of 2019 to 2021 (Cusworth et al. 2021) ask whoever uses them in research to contact them and to consider coauthorship.
