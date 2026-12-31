# A lost raft, and what the map can say about its water

The data, fits and figures of tutorial 14.1 of the GP series in pyrox (`docs/gp/gp_raft.md`): predictions at a place that is itself only known with an error bar. Drifting buoys between Newfoundland and 32° W play a raft that sends no signal any more. Satellite maps of the current say where it goes, and satellite maps of the temperature say how warm the water is there. Each buoy of May and June 2012 is lost every five days, 444 times in total, and what it sent afterwards is the judge.

| Seven days after the last signal | Error of the place | 90 % rings that hold | Place, nats | Water, nats |
|---|--:|--:|--:|--:|
| The slope of the map | 108 km | 75 % | −13.6 | |
| Eight places (sigma points) | 100 km | 83 % | −11.9 | |
| Moment matching, closed form | 99 km | 89 % | −11.2 | −1.21 |
| 1,000 rafts | 97 km | 95 % | −11.1 | −1.14 |
| One place, the best guess of the closed form | | | | −1.41 |

What came out:

- **For three days all four ways give the same place.** After that the slope falls behind.
- **One place gives sharp and wrong temperatures.** Its 90 % ranges hold in 84 % of the cases after seven days.
- **The last temperature that the buoy sent is the best guess for three days**, since the raft moves with its water. From the fourth day on the maps are better.
- **From the fifth day on the place is most of the variance**: 1.15 of 1.76 °C² on day seven.

| File | What it is |
|---|---|
| `data/` | The buoys, the maps and the land, from `fetch_data.py`, which names the sources. No login is needed |
| `fits/settings.json` | The settings of the two maps and of the drift that the map of the current misses, all from April |
| `fits/drift.json` | The 444 losses, for one to seven days and four ways |
| `fits/one.json`, `one.npz` | The one buoy of the page, 44721, lost on 11 June 2012 |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/raft.mjs` | Every figure in one module: what the tutorial's page loads |
| `raft.js` | The drawing code, without the numbers |
| `model.py` | The maps as GPs, their averages over a Gaussian place, and the steps of the raft |
| `check.py` | The closed forms against sums on a fine grid, and one step against 400,000 random rafts |

```bash
pixi run data-pull --recursive reports/gp-lost-raft
pixi run dvc repro reports/gp-lost-raft/dvc.yaml      # the fits (about four minutes) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-lost-raft/html/raft.mjs ../pyrox/docs/gp/figures/
```
