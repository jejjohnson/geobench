---
title: "Do the features for global sea level maps help on real tracks?"
short_title: "Mapping gates"
label: "design-mapping-gates"
date: "2026-12-26"
---

The epic for global sea level maps ([sesmax #563](https://github.com/jejjohnson/sesmax/issues/563)) built covariances that drift, blend and follow the waves of the equator, and maps in joined patches. Its gates ask whether they help on real tracks before anyone maps the globe with them. We tried them in six regions of 2020. This page says what we kept and what we dropped.

:::{figure} ../images/mapping_gates/gates_2020.png
:label: fig-mapping-gates
:alt: Reduction of the error on CryoSat-2 for each new model form and region, with the 5 to 95 % range.

How much each change lowers the error on CryoSat-2. The numbers on the right are the root mean square errors before and after.
:::

## The test

- **Maps** from Jason-3, Sentinel-3A, Sentinel-3B and HaiYang-2B, in four windows of 45 days: 25 January, 20 April, 15 July and 15 October 2020 on.
- **Judge**: CryoSat-2 (`c2` to July, `c2n` from August), which no map and no fit saw. SARAL was not read.
- **Settings** fitted by the evidence on the passes of February and August 2020 of the satellites that make the maps.
  Those of the equator and the Gulf Stream area come from `map_altimeters.py fit`. Those of the other four regions were fitted before, for the plan of the global maps, with one drift for all scales.
- **Gain** $g = 1 - \text{RMS}_\text{after} / \text{RMS}_\text{before}$ at the points of the judge. Errors last for days, so we redraw whole weeks (28 or 29 of them) to get its range and the chance that it is above zero. The noise of the altimeter is in both errors, so the gain against the sea itself is larger.

## What we found

| Gate | Answer |
|---|---|
| 1. Our scores are those of the challenge | Passed before: DUACS scores 0.685 on SARAL in 2019 against the published 0.684 ([geotoolz #1040](https://github.com/jejjohnson/geotoolz/pull/1040)) |
| 2. A new model form is kept if its gain is real with 90 % chance | Passed, by region (the next table) |
| 3. The join is good | Passed: neighbours differ by 1.0 cm where the map is 4.8 cm off, and the join adds nothing to the error in the strips |
| 4. One global MIOST replaces the regional maps if it is 2 % better with 90 % chance | Not met: it is 1.3 % worse than the same MIOST in patches and 15 % worse than the best method for each patch |

| Model form | Region | Gain [%] | 5 to 95 % | Chance | Kept |
|---|---|---|---|---|---|
| Eddies that drift | North Pacific gyre | −0.5 | −0.9 to −0.1 | 0.02 | no |
| | South Atlantic gyre | 0.2 | −0.2 to 0.6 | 0.80 | no |
| | Southern Ocean, Indian part | 1.2 | 0.4 to 1.9 | 1.00 | yes |
| | Southern Ocean, Pacific part | 0.5 | 0.4 to 0.7 | 1.00 | yes |
| | Equatorial Pacific | 0.4 | 0.1 to 0.6 | 0.99 | yes |
| Waves along the equator, beside the drift | Equatorial Pacific | −0.2 | −0.4 to −0.1 | 0.01 | no |
| DYMOST | Southern Ocean, Indian part | 4.5 | 3.6 to 5.5 | 1.00 | yes |
| | Southern Ocean, Pacific part | 0.9 | 0.5 to 1.3 | 1.00 | yes |
| Deep current in DYMOST | Southern Ocean, Indian part (2 cm/s) | 0.25 | 0.1 to 0.4 | 0.99 | yes |
| | Southern Ocean, Pacific part (0.5 cm/s) | 0.0 | −0.0 to 0.0 | 0.80 | no |
| Blend of two settings by variance | Gulf Stream and gyre | 3.2 | 1.5 to 4.7 | 1.00 | yes |
| One setting, its size from past variance | Gulf Stream and gyre | −0.2 | −2.7 to 2.2 | 0.47 | no |

**The drift of eddies matters less than we expected.** Four altimeters see a gyre eddy often enough that the map does not need to know where it goes. The gain is largest where eddies move fast and live shortly, in the Southern Ocean.

**What the current carries matters more.** DYMOST takes 4.5 % off the error in the Indian part of the Southern Ocean. In the Gulf Stream area, DYMOST in the patches of the jet and an interpolation in the quiet ones are 10 % better than one setting in every patch, and 12 % better than one solve for the area.

**The blend is no better than the settings of the jet alone.** Those, in every patch, score the same as the blend (0.1 % apart). The gain is over one compromise for both waters, not over a good setting for the jet.

## The join

:::{figure} ../images/mapping_gates/join_packets.png
:label: fig-mapping-join
:alt: Sea level anomaly of 6 August 2020 from joined patches and from one solve, and their difference.

MIOST on 6 August 2020 in patches and in one solve, with the same settings. The dashed lines mark where only one patch has a value.
:::

The same settings in patches of 900 km that share at least 280 km score 0.2 % better than in one solve, so nothing is lost by cutting the ocean.

The gate also asked for an error in the strips at most 3 % above that inside. As written it fails, and the join is not the reason: the strips of this area lie along the Gulf Stream. On the points that both have, the error in the strips is 19.7 % larger than inside in the joined maps, and 19.4 % larger in the maps of one solve, which have no strips. We therefore judge a seam against maps without patches (`seams --whole`).

## What this does not say

- The areas are 1,000 to 2,800 km wide. One MIOST for the globe was not run. Its case was that it needs no join, and the join costs nothing here.
- The equator is 25° of the Pacific, 7° S to 7° N. The fit of its waves stopped at 120 steps, before it converged.
- The patches cover 290 to 312° E and 26 to 44° N. One solve for all of that did not fit in 15 GB, so the comparison with one solve is over 291 to 305° E and 29 to 41° N, four sets of 45 days each.
- The ice and the drifters of the epic were not tried here, nor the fade of QG towards the equator.

## Run it again

The settings are `configs/mapping/*_2020.yaml` and `natl_2020_patches.yaml`, the scores and gains are in `results/metrics/mapping/`, and the tracks are pinned by `data/raw/tracks_2020.dvc`. The maps are on Azure under the names of the experiments, so `maps <experiment> <run> --fetch` goes on from them. There is no DVC stage for these runs yet ([#169](https://github.com/jejjohnson/geobench/issues/169)). The maps were made while this work was being written, so their commits end in `-dirty`; the settings beside each run (`resolved.yaml`) are the committed ones. `scripts/draw_gates.py` draws the two figures. The variance of the Gulf Stream area (`natl/variance.nc`) is that of the DUACS anomaly from 2010 to 2016, one day in ten; `std.nc` and `variance_smooth.nc` are its root, with land filled from the nearest sea and averaged over 5 by 5 cells of 0.125°, and the square of that.

```bash
pixi run -e mapping python scripts/map_altimeters.py maps acc_indian_2020 drift --fetch
pixi run -e mapping python scripts/map_altimeters.py score acc_indian_2020 drift
pixi run -e mapping python scripts/map_altimeters.py compare acc_indian_2020 still drift
```

A window takes 1 to 8 minutes of one core by interpolation, and up to 40 for the ten patches of the best methods.
