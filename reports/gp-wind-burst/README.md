# The speed of the wind without its direction

The data, fits and figures of tutorial 11.2 of the GP series in pyrox (`docs/gp/gp_sites.md`): what a Gaussian site is, and how to compute averages under a Gaussian. A radar altimeter measures how strong the wind is, but not where it blows to. From 5 to 14 October 2026, during a westerly wind burst over the central Pacific, we have 2,232 speeds of five satellites and 186 daily winds of buoys. Each speed is a mean over 200 km of track, so it depends on eight hidden numbers, and it is bent. We replace it by a plain reading with its own error bar, solve a GP regression, and compare the map with ASCAT, which no fit has seen.

| Method | Error east, north, m/s | Error of the speed, m/s | Log score, nats per cell | Brier score, more than 8 m/s |
|---|--:|--:|--:|--:|
| Only the buoys | 2.42, 3.01 | 2.08 | −4.81 | 0.141 |
| Straight line by moments, one round | 2.17, 2.96 | 1.45 | −4.74 | 0.082 |
| The same, two rounds | 2.10, 3.10 | 1.41 | −4.92 | 0.080 |
| The same, ten rounds | 2.06, 3.31 | 1.40 | −5.23 | 0.078 |
| Straight line by the slope, one round | 2.28, 3.51 | 1.58 | −5.59 | 0.091 |
| The same, ten rounds | 2.11, 3.45 | 1.49 | −5.50 | 0.085 |
| A map of speeds, with the direction of the buoys | 2.51, 3.17 | 1.43 | | 0.103 |

What came out:

- **A speed is worth a lot where the direction is known.** Where the mean wind of the buoys is more than three times its error bar, the speeds make the log score 0.30 nats better. Where it is less than one, they make it 0.35 nats worse: the truth is a ring there, and one Gaussian can't be a ring.
- **South of the equator the speeds repair the map.** From 7° to 13° S the buoys alone give 5.4 m/s on average, with the speeds it is 7.9 m/s, and ASCAT saw 7.9 m/s.
- **More rounds make the error bars too small.** One round of the recipe is best against ASCAT, although two or three are closest to the exact answer.
- From the second round on, a site is the mean of the old and the new straight line, weighted with their precisions. This keeps one row for each reading. The usual damping takes the mean of the full precision matrices, which we didn't try.
- **The slope has a worse log score than no speeds at all**, because it doesn't know that the direction is a guess.
- A map with sites has too much strong wind: 20 to 34 % of the box each day, where ASCAT saw 16 to 27 %.
- **Rules**: for eight hidden numbers cubature (16 points) is off by 0.15 m/s for the mean speed, the fifth order (129) by 0.08 and a grid of three (6,561) by 0.05. With 32 numbers, random draws are better than all rules.

| File | What it is |
|---|---|
| `data/` | Speeds, buoys and ASCAT, from `fetch_data.py`, which names the sources |
| `fits/settings.json` | The two kernels and the errors of the instruments, from the ten days before the map. Only three of the five altimeters met ASCAT in these days, and we use their error for all |
| `fits/judge.json`, `judge.npz` | Exact samples for three pieces of two days, and each method against them |
| `fits/maps.json`, `maps.npz` | The maps of ten days, and all methods against ASCAT |
| `fits/rules.json` | The error of each rule for 2 to 32 hidden numbers |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/sites.mjs` | Every figure in one module: what the tutorial's page loads |
| `sites.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/) and [`gp-ozone-hole/`](../gp-ozone-hole/) |
| `model.py` | The readings, the prior, the rules, the sites and the regression |
| `check.py` | The rules against closed forms, the regression against dense algebra, and the sampler against a million weighted draws |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx` |

```bash
pixi run data-pull --recursive reports/gp-wind-burst
pixi run dvc repro reports/gp-wind-burst/dvc.yaml      # the fits (about half an hour on four cores, 4 GB) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-wind-burst/html/sites.mjs ../pyrox/docs/gp/figures/
```
