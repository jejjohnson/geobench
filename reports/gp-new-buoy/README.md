# A new buoy, and what eleven others tell it

The data, fits and figures of tutorial 13.5 of the GP series in pyrox (`docs/gp/gp_groups.md`): how a short record borrows its settings from similar ones. The readings are the wave heights of twelve buoys off the northeast of the United States in the winter 2021 to 2022 (NOAA, every three hours). Each buoy plays the new one in ten weeks, the other eleven have two weeks of data, and the next two days are hidden.

| 119 cases, 7 days of data | Nats for a reading | Error of the memory | 90 % ranges that hold: memory | size | noise |
|---|--:|--:|--:|--:|--:|
| Alone | −0.73 | 31 % | 86 % | 87 % | 90 % |
| One setting for all | −0.62 | 16 % | 63 % | 64 % | 26 % |
| Group | −0.63 | 15 % | 88 % | 90 % | 81 % |

Every forecast averages over the settings, and is scored as one Gaussian with the mean and the variance of the average.

What came out:

- **One day of data and the group (−0.65) are nearly as good as two weeks alone (−0.61).**
- **For the forecast, one setting for all is as good as the group.** For the settings themselves it is too sure of itself.
- **The odd buoy, 44020 in Nantucket Sound, does best in the group**: −0.90 nats, against −0.97 alone and −1.03 with one setting for all.
- **The group can't repair an error that all members share.** In the two weeks of the example nearly all buoys find a smaller size than in the whole winter.

| File | What it is |
|---|---|
| `data/` | The wave heights and the coast, from `fetch_data.py`, which names the sources |
| `fits/judge.json` | The 119 cases, with 1 to 14 days of data and three ways, and the settings of a whole winter |
| `fits/one.json`, `one.npz` | One new buoy with its group, on the grid and with NUTS |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/groups.mjs` | Every figure in one module: what the tutorial's page loads |
| `groups.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The buoys, the exact scores on a grid of settings, and the group |
| `check.py` | The scores against dense algebra, the group against one that we made up, and the grid against NUTS |

```bash
pixi run data-pull --recursive reports/gp-new-buoy
pixi run dvc repro reports/gp-new-buoy/dvc.yaml      # the fits (about a minute and a half) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-new-buoy/html/groups.mjs ../pyrox/docs/gp/figures/
```
