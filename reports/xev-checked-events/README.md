# Is the model of events right?

The fits and figures of chapter 18 of the extremes series in pyrox: 18.1 "Time rescaling" (`docs/xtreme/xev_rescaling.md`), 18.2 "The next event and the count to come" (`xev_next_event.md`), 18.3 "Mean residual life of a varying rate" (`xev_waiting.md`) and 18.4 "Event-level skill" (`xev_event_skill.md`).

## What came out

**18.1, the quakes of Central Italy** (`../xev-central-italy`, 1,038 in a year). Four rates get a clock each, and four checks look at it: the gaps, the order, the neighbours, and the sizes. The limits come from 200 made years for each model, each with its own fit.

- No model passes them all. The best one, a power law with magnitudes, has a gap test with p = 0.18 by the textbook and 1.5 % once the fit is counted. Its count is up to 89 quakes behind the clock, where 38 would be usual.
- The count shows that the shock of Norcia brought more quakes than its magnitude of 6.1 in the catalogue explains. With the 6.5 of Chiaraluce and others (2017) the same model passes, with the gaps just at the limit. It's 45 nats better on the year, and expects 797 of the 836 hidden quakes instead of 626. On these hidden months it still fails, with D = 0.073 where the limit is 0.047.
- On made records of 300 events, a season that was left out is found by the order in every record and by the gaps in a third of them. Children by size are found by the check on the sizes in 71 %, and by the others in about 10 %.
- The textbook's limit for the gaps gives an alarm in at most 1 % of the records without a mistake, not in 5 %.

**18.2, the hurricanes of the Atlantic** (397 from 1966 to 2025).

- The shape of the season is what makes a forecast of the next weeks: over 14 days its log-score is 37 nats better than a constant rate's, for 210 forecasts.
- The count so far says little about the count to come: the correlation is 0.09 on 1 September and 0.37 on 1 October.
- 17 of 26 forecasts of ten seasons with one known rate missed. With a rate from the last ten seasons only, 4 did.

**18.3, the storms of València** (226 with 30 mm or more, the rate of `../xev-valencia-rain-season`).

- The mean wait goes from 96 days on 8 September to 175 at the end of January. The rate peaks a month later, on 6 October.
- Averaged over the dates it's 147 days, and just after a storm 142 on average: the season makes the gaps uneven. In the record it's 133, since the real gaps are more even than the rate says.
- For storms of 100 mm the season moves a wait of about 1,285 days by 45 days to either side.

**18.4, the wet days of València** (`../xev-valencia-rain-drivers`, 440 from 1990 to 2024 in 346 spells, 20 warned days a year).

- A forecaster that knows the date and the rain before hits 25 % of the wet days. By spells, with one day of tolerance, it hits 94 % and every warning is right. Of the first days of spells it hits 5 %.
- With thresholds that were chosen for the first days, the rain before hits 11 %, the season 10 %, yesterday's lows 15 %, and the lows of the day itself 28 %.

## Files

| File | What it is |
|---|---|
| `fetch_hurricanes.py` → `data/hurricanes.csv` | The hurricanes, from NOAA's IBTrACS. Run by hand, kept by DVC (`data.dvc`) |
| `rescaling.py`, `fit_rescaling.py` → `fits/rescaling.json` | The clocks, the checks and the made records. About nine minutes on four cores |
| `fit_corrected.py` → `fits/corrected.json` | The model with sizes and the other magnitude for Norcia. Half a minute |
| `coming.py`, `fit_coming.py` → `fits/coming.json` | The count to come and the wait, and the forecasts of 35 seasons |
| `waiting.py`, `fit_waiting.py` → `fits/waiting.json` | The mean wait from every date, the record's, and those of made records |
| `skill.py`, `fit_skill.py` → `fits/skill.json` | The chances of four forecasters, the matching, and the scores |
| `draw_*.py`, `*.js` → `html/` | The figures of each page |
| `check_*.py` | Each page's numbers by another way. Run by hand |

Run it from the root of the repository: `pixi run dvc repro reports/xev-checked-events/dvc.yaml`. The settings are in `configs/reports/xev-checked-events.yaml`.
