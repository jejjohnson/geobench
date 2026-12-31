# The forest fires of Portugal, day by day

The fits and figures of four pages of chapter 22 of the extremes series in pyrox: 22.1 "A rate that moves in space and time" (`docs/xtreme/xev_space_time_rate.md`), 22.2 "Where, when, and how large" (`xev_space_time_marks.md`), 22.5 "What the ground remembers" (`xev_space_time_ode.md`) and 22.6 "A field that remembers" (`xev_space_time_gp.md`). And 24.7 "Portugal's fire season" (`xev_fire_season.md`), which puts them together.

The fires are those of chapter 21 (`../xev-portugal-fires`), here with every month: 68,922 fires of a hectare or more, 2001 to 2015. The weather is ERA5 in 193 boxes of 0.25 degrees: for each day the thirst of the air (vapour pressure deficit) in its driest hour, the highest temperature, the wind of the afternoon and the rain.

## What came out

Every model learns from 2001 to 2010 and is scored on the 17,495 fires of 2011 to 2015, in nats a fire over one constant and even rate. Ranges are 90 %, from pieces of four weeks drawn again.

**22.1, a rate for each place and day.** In March the north has 10 % of its yearly fires and the south 3 %, and a map times a clock is far outside what shuffled days give. The calendar adds 0.27 nats to a map (0.08 to 0.50), and the weather of the day 0.40 more (0.31 to 0.50). Dry air beats heat by 0.11 (0.07 to 0.15). The model expects 27,326 fires in the hidden years, nearly all of the surplus in summer.

**22.2, burned area.** Half of the hectares are from fires of 67 days. Of the hidden fires above 1,000 ha, 72 % are in the tenth with the highest chance by the weather of their day, and 23 % with the place alone. 2 % of the boxes and days, chosen by expected hectares, hold 53 % of the burned area (35 to 65), and 33 % (19 to 44) if chosen by expected fires. 8 of 15 yearly sums are inside their 90 % range.

**22.5, two stores of water.** They add 0.14 nats (0.09 to 0.21) to the weather of the day. In February and March 2012, 2,369 fires came, against 1,177 with the weather of the day and 2,082 with the stores. Six running means tie with them (+0.01, -0.03 to 0.04), and five small neural ODEs are a little ahead (+0.05, 0.02 to 0.09).

**22.6, a field in space and time.** One day ahead it adds 0.39 nats (0.30 to 0.50) to 22.5, after 30 days 0.08 (0.00 to 0.18). 94 % of the hidden days are inside its 90 % range, and 58 % without it. A running mean of came over expected ties with it at every lead (0.006 behind for the next day, -0.004 to 0.017), but its ranges hold only 84 %.

**24.7, a whole season.** Ten seasons, 2006 to 2015, each told from the years before it. On 1 June the calendar is off by a factor of 2.0 and holds none of them in its 90 % range. With a level that drifts from year to year it's 1.9, and 7 of 10 are inside. With the weather of the whole summer known it would be 1.6. Ten teams that go out every day stand where 27 % of the hectares burn (20 to 31), and if their days are saved for the bad mornings, with up to 30 teams out at once, it's 51 % (39 to 59), in two thirds of the team days. A season of June to September worse than 2003 has a chance of about 2 %, or 1 % without the hectares of 2003. In 2017 more than 200,000 ha burned in October, outside that window.

## Files

| File | What it is |
|---|---|
| `fetch_weather.py` → `data/` | The weather of each box and day, and the box of each square. Run by hand; DVC keeps the result |
| `by_day.py` | The table of boxes and days, log-linear rates on it, and the score |
| `fit_rate.py` → `fits/rate.*` | 22.1: a map, a clock, a clock for each place, the weather |
| `fit_sizes.py` → `fits/sizes.json` | 22.2: the burned area with the weather of the day |
| `dryness.py` | A store of water in each box, as an ODE with an exact step for each day |
| `fit_dryness.py` → `fits/dryness.*` | 22.5: one and two stores, against running means and a neural ODE |
| `field.py` | A GP in space and time on the log rate, filtered day by day with a variational step |
| `fit_field.py` → `fits/field_numbers.json` | 22.6: the strength, reach and memory of three fields. Half an hour |
| `score_field.py` → `fits/field.*` | 22.6: what they forecast 1, 3, 7 and 30 days ahead, against a running mean |
| `fit_season.py` → `fits/season.*` | 24.7: the fires of a season, places for teams, and the hectares |
| `drawn.py`, `days.js` | What the figures share |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |

Run it from the root of the repository: `pixi run dvc repro reports/xev-fires-by-day/dvc.yaml`. The settings are in `configs/reports/xev-fires-by-day.yaml`.
