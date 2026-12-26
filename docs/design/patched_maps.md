---
title: "Sea level maps of a wide ocean, in patches"
short_title: "Patched maps"
label: "design-patched-maps"
date: "2026-12-26"
---

`scripts/map_altimeters.py` maps an experiment of `configs/mapping/` as one box, unless its file has `patches`. This page describes the three keys that a wide ocean needs, all of them optional:

| Key | What it says |
|---|---|
| `patches` | The grid is cut into boxes of one size in km, whose maps are joined |
| `classes` | Each patch gets the run of its class of ocean |
| `fade` | Where the runs on quasi-geostrophic (QG) flow give way to another run |

An experiment without them is mapped as before. `classes` and `fade` need `patches`.

## An example

A made-up band from 5° to 20° north over the date line. Every number is a placeholder and no fit of ours.

```yaml
record: made_up                       # the folder under data/raw
task: reanalysis
days: ["2020-01-10", "2020-01-11"]
box: {lon: [176.0, 188.0], lat: [4.0, 21.0]}
grid: {lon: [177.0, 187.0, 0.5], lat: [5.0, 20.0, 0.5]}
passes: "{mission}.nc"
missions: [one, two]
topography: {file: mdt.nc, level: {mdt: 1}}
score:
  mission: judge
  box: {lon: [177.0, 187.0], lat: [5.0, 20.0]}
  level: {sla: 1, mdt: 1}

patches: {size_km: 900.0, overlap_km: 200.0, overlap_radii: 2.0, wave_speed: 2.7, overlap_most_km: 300.0, margin_km: 110.0, variance: variance.nc}
classes:                              # the first class whose rules all hold
  equator: {run: smooth, lat: [-10.0, 10.0]}
  strong: {run: carried, variance_above: 0.02}
  quiet: {run: carried}
fade: {qg: [10.0, 15.0], into: smooth}

runs:
  smooth: &smooth
    level: {sla: 1}
    average: 1
    scales: [{std: 0.1, days: 10.0, north: 150.0, east: 150.0}]
    noise: 0.01
    reach: 5.0
  carried:
    <<: *smooth
    around: smooth
    pad: 2
    repeats: 0
    wide: {lon: [176.0, 188.0, 0.25], lat: [4.0, 21.0, 0.25], topography: wide.nc}
    flow: {wave_speed: 2.7, beta: true, spacing: 60.0, shortest: 200.0}
```

```bash
pixi run -e mapping python scripts/map_altimeters.py maps <experiment> classes    # each patch with the run of its class
pixi run -e mapping python scripts/map_altimeters.py maps <experiment> smooth     # every patch with one run
pixi run -e mapping python scripts/map_altimeters.py score <experiment> classes
```

## `patches`

| Key | Meaning |
|---|---|
| `size_km` | The height and the width of a patch |
| `overlap_km` | The least width of the strip that neighbours share |
| `overlap_radii`, `wave_speed`, `overlap_most_km` | Optional, the three together: the strip is this many deformation radii $c / \lvert f \rvert$ wide, between `overlap_km` and `overlap_most_km` |
| `margin_km` | How far beyond its cells a patch reads passes, and how far its QG box may reach |
| `variance` | A netCDF map of the variance of the sea level anomaly [m²], for the rule `variance_above` |

The joined map is the mean of the patches at a cell, with weights that fall to zero across the strip (geopatcher's `LinearEdge` and `OverlapAdd`). With `land` in the experiment, a box without sea is no patch. The `wide` grid of a run is cut to the box of each patch, on the same cells.

A patch is written to `patches/<month>/<middle>.nc` in the folder of the run as soon as it is made, and `manifest.json` beside it says its class, its run, its box, its commit and the false current of its fade. A run that stops goes on with the patches that are missing. Other settings are refused, as for the months.

## `classes`

`run` names a run of the experiment. The rules are `lat: [south, north]` and `poleward_of` for the middle of the patch [degrees], `variance_above` for the mean variance over its sea [m²], and `coast_km` for a patch with half of its sea within this distance of land (it needs `land`). The first class whose rules all hold takes the patch, so the last one has none. The runs of the classes share the task and the level.

## `fade`

QG assumes that the Coriolis parameter changes little across one deformation radius, which fails near the equator. With the latitude $\varphi$ in degrees and `qg: [10, 15]`:

$$
\hat{x} = w \hat{x}_\text{QG} + (1 - w) \hat{x}_\text{OI}, \qquad w(\varphi) = \min\left(1, \max\left(0, \frac{\lvert\varphi\rvert - 10}{5}\right)\right)
$$

`into` names the run of $\hat{x}_\text{OI}$. It counts for the runs with `flow`, `physics` or `nudging` only. QG does not run in a patch where $w$ is zero everywhere, and in one that crosses 10° its box ends there, with the maps that it starts from at its edge.

Two limits are optional. `poleward: [55, 60]` fades QG out between two latitudes on the way to the poles, and `shallow: {file: ..., below_m: 1000, over_km: 200}` over a distance from water that is no deeper than `below_m`, from a netCDF map of the depth [m, positive down].

The slope of $w$ makes a current that is not in the sea, $\lvert u \rvert = (g / \lvert f \rvert) \lvert \hat{x}_\text{QG} - \hat{x}_\text{OI} \rvert \lvert \nabla w \rvert$. For maps that differ by 2 cm at 12.5° it is 1.1 cm/s. `maps` logs its root mean square and its largest value for each patch, and `score` writes both over all patches (`false_current_rms`, `false_current_max`, in m/s). If it matters, widen the fade.

## Not built yet

- No committed experiment has these keys, so there is no DVC stage for one. The stage comes with the first experiment.
- The patches are mapped one after another.
