# Rain that brings rain, or a low that brings both?

The fits and figures of tutorial 16.4 of the extremes series in pyrox, "A background that moves with covariates" (`docs/xtreme/xev_drivers.md`).

An event is a wet day in València, with 10 mm or more: 947 in the 75 years from 1950 to 2024. After a wet day the next one is six times more likely than usual. A Hawkes process says that rain brings rain. But a season and a slow low bring wet days close together too. So the background of the process follows the season, and how close a low comes to a place over Málaga and the Alboran Sea (36° N, 3° W, 400 km wide), which is chosen on the first 40 years.

What came out:

- **A low near the right place brings rain.** After a dry day, 22 % of the days with one were wet, and 2.5 % of the others. In the model a low right at the place multiplies the background rate by 30 (25 to 38). That's too much for the closest ones: 28 % of these days were wet, and it says 41 %.
- **On 35 hidden years both parts are needed.** Against a constant rate, in nats: the season 42, the season and the rain before 148, the season and the lows 172, all three 253.
- **The children get fewer when the background learns:** 0.27 with a constant one, 0.25 with the season, 0.22 with the lows too.
- **A long memory can stand in for a season.** With a mean delay of 30 days it's 0.46, 0.35 and 0.19. It fits worse than the short one: with a constant background the children gain 72 nats instead of 252.
- **A background that is missing looks like triggering.** In made records without any children a constant background finds 0.19. With the season it's 0.03, and with the lows 0.02.
- **Without children the wet days come one by one:** 55 of them right after another (43 to 67), and the record has 202. With children it's 183 (158 to 211).

The data are the daily rain of `xev-valencia-wettest-day` (NOAA), and the centres of the lows in ERA5 (Li 2026, [Zenodo](https://zenodo.org/records/24207510), CC BY 4.0).

| File | What it is |
|---|---|
| `fetch_data.py` | The lows round the western Mediterranean, every six hours. By hand |
| `rain.py` | The wet days, the closeness of a low, the daily Hawkes process, its fit and its made records |
| `fit.py` → `fits/fit.json` | Six rates, their scores on the hidden years, four kinds of days, the length of the memory |
| `judge.py` → `fits/judged.json` | Three backgrounds on 200 made records |
| `draw.py`, `drivers.js` → `html/` | The figures. `html/drivers.mjs` is what the page loads |
| `check.py` | The recursion against a plain sum, and the ranges against NUTS |

```bash
pixi run dvc repro reports/xev-valencia-rain-drivers/dvc.yaml
cp reports/xev-valencia-rain-drivers/html/drivers.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of the module
```
