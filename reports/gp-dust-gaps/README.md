# A gap in the dust

The data, fits and figures of tutorial 9.7 of the GP series in pyrox (`docs/gp/gp_fullscale.md`): the Saharan dust cloud of June 2020 over the Atlantic, 27,505 readings of the AVHRR record on 22 June, with an empty strip between two passes that is more than 1,000 km wide in the south. The prior is made simpler with inducing places for the large scale and neighbours for what is left (Vecchia with inducing points: Gyger, Furrer & Sigrist, 2026).

The test hides strips of 12° (1,270 km), as wide as the gap, on the four days on which enough was seen, and predicts them with the settings of the day before. The three ways need about the same number of multiplications: 96 inducing places with 10 neighbours, 40 neighbours alone, and 140 inducing places alone.

What came out:

- In 18 hidden strips (116,867 hidden readings, 88,190 different ones since the strips overlap) the typical error of log(0.3 + optical depth) is 0.41 with both, 0.45 with neighbours only, 0.64 with inducing places only, 0.53 for a straight line between the edges and 0.75 for the mean of the day. Two error bars hold 96, 98 and 81 % for the three models.
- Both together beat the neighbours alone in 13 of the 18 strips, by 0.05 ± 0.02 on average. So they are not 18 independent tests.
- The score says the opposite: on 22 June, 16,729 for the neighbours alone and 16,594 for both. It only asks at places with readings.
- On a patch of 3,068 readings, against the exact kernel: in the gaps the map is off by 0.16 to 0.19 with 10 to 40 neighbours, and by 0.027 with 96 inducing places and 10 neighbours. The KL hardly sees the difference (9.0 nats for 20 neighbours, 7.9 for both). With the settings that fit the whole day the gaps look the same (0.09 to 0.12 against 0.028), and by the KL 20 neighbours are even a bit better (13.8 against 18.6 nats).
- The fitted reach of the small scale is only about 20 km, nearly the same in both directions. The first guess, set by hand, was 140 and 60 km.
- One score with its slopes takes 1.1 s for 27,505 readings (4.0 s with 40 neighbours, 0.4 s with 140 inducing places). Choosing the neighbours compares all pairs: 6 s here, and 83 s for 100,000 readings.

| File | What it is |
|---|---|
| `data/dust.npz` | `depth`, the optical depth of 18 to 25 June 2020 on 270 x 480 cells of 0.1°, NaN where not seen, with `days`, `lat`, `lon` and a mask of the `land` |
| `fits/settings.json` | The settings with the highest score, for each of the three ways and the days 18 to 24 |
| `fits/hidden.npz`, `hidden.json` | Every hidden reading with every prediction, and the sums |
| `fits/patch.json`, `patch.npz` | The KL and the errors of the map for 25 pairs of numbers, and four of the maps |
| `fits/times.json` | Seconds to choose the neighbours and for one score, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/fullscale.mjs` | Every figure in one module: what the tutorial's page loads |
| `dust.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/) |
| `model.py` | The kernel, the choice of the neighbours, the score and the map |
| `cores.py` | One job per core |
| `fit.py`, `hide.py`, `patch.py`, `times.py` | The fits, the hidden strips, the comparison with the exact kernel, and the clock |
| `check.py` | The model against dense algebra |
| `fetch_dust.py` | How `data/` was made, from NOAA's public bucket, without an account |

```bash
pixi run data-pull --recursive reports/gp-dust-gaps
pixi run dvc repro reports/gp-dust-gaps/dvc.yaml      # about an hour on four cores; `:draw` alone takes seconds
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-dust-gaps/html/fullscale.mjs ../pyrox/docs/gp/figures/
```
