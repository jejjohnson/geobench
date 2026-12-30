# The plot standards: how their two apps are made

103 standard plots of geoscience data, as two apps of the docs. Both use the same plot ids, so `#ssh-map` opens the same plot in each.

| What | Where | Kept in |
|---|---|---|
| Interactive page | `docs/apps/plots/`: `index.html`, `style.css`, and `plots/*.js` with one file per section | git |
| Its numbers | `docs/apps/plots/data/`, a JSON file or a few per plot (2.2 MB) | DVC |
| Which `geobench.figures.standard` function each plot shows | `docs/apps/plots/plots.yaml` | git |
| Static page, with the code of each plot | `docs/apps/plots-static/index.html` | git |
| Its pictures | `docs/apps/plots-static/pictures/` (7.3 MB) | DVC |
| Drawing code and fonts that the apps share | `docs/apps/shared/` | git |
| The kit: the Python that draws the static plots, and its small records | `plot-standards.zip` here (64 MB) | DVC |
| `export.py` | writes the numbers of the interactive page from the kit | git |

`export.py` runs the recipe of the static plot, and keeps the arrays that the recipe draws. The page computes no statistics of its own.

## See the apps

```bash
pixi run data-pull docs/apps/plots/data.dvc docs/apps/plots-static/pictures.dvc
python3 -m http.server -d docs/apps      # then open /plots/ and /plots-static/
```

## Run the export

A `pixi run` task starts from the root of the repository, so its paths do too.

```bash
pixi run data-pull reports/plot-standards/plot-standards.zip.dvc
cd reports/plot-standards
unzip plot-standards.zip
python3 -m venv .venv
.venv/bin/pip install -r plot-standards/requirements.txt
(cd plot-standards && ../.venv/bin/python -c "import data; data.download()")   # the open records, about 270 MB
.venv/bin/python export.py --kit plot-standards                     # all plots
.venv/bin/python export.py --kit plot-standards ssh-map             # one plot
```

`station-levels` and `sorted-stations` fit every station many times and take two to three minutes each. The others take seconds.

The kit is a copy of its own: `geobench.figures.standard` holds tested versions of the default, ridge and extremes plots, and a change there does not reach the kit or the two pages.

## After a change

`python figures.py ssh-map` in the kit draws one static plot into `out/`. The pages use WebP copies of these files, made with Pillow: `Image.open("out/ssh-map.png").convert("RGB").save("ssh-map.webp", quality=90)` gives a file of about the same size as the current one. `banner.webp`, the picture at the top, has no recipe in the kit.

Track and upload them, and commit the `.dvc` file. The site build fetches what that file names. Run this from the root of the repository.

```bash
pixi run dvc add docs/apps/plots/data docs/apps/plots-static/pictures
pixi run data-push docs/apps/plots/data.dvc docs/apps/plots-static/pictures.dvc
```

## Add a plot

A plot has one id everywhere: its recipe in the kit's `figures.py`, its export, its data file, its function and its section.

**1. The export function**, in `export.py`, in the part of its section. It yields a file name and what goes into that file.

```python
@plot("my-plot")
def my_plot():
    calls, figure = handed_over(
        "my-plot", (maps, "height_map")
    )  # run the recipe, and keep what it handed to maps.height_map
    drawn = calls["height_map"][0]
    yield (
        "my-plot",
        {
            "lon": axis_grid(drawn["lon"]),
            "lat": axis_grid(drawn["lat"]),
            "height": pack(
                drawn["height"], 0.005, (1, 1)
            ),  # whole numbers of 0.005, as differences along both axes
            "label": figure.axes[0].get_ylabel(),
        },
    )
```

Keep a file under 300 KB. If a plot needs more, yield several files and read the later ones when the reader asks for them.

| Helper | What it does |
|---|---|
| `handed_over(name, (module, "function"), …)` | runs a recipe and returns the arguments of each call to those functions, and the figure |
| `pack(values, step, along)` | a large array as whole numbers of `step`; missing values stay missing |
| `short(values, digits)` | a short list with few digits |
| `days(times)`, `axis_grid(values)` | dates as days since 1970, and the first and last value of an even axis |
| `colours_of`, `steps_of`, `log_scale`, `scale_with_centre` | the colours of a matplotlib colour map: even, in flat steps, logarithmic, or with a chosen middle |
| `land_of`, `land_near` | coastlines for `land` in the page |

**2. The plot function**, in the file of its section in `docs/apps/plots/plots/`. The names at the top of the file come from `Geo` and `Common`; add those that are missing.

```js
PLOTS["my-plot"] = async (at) => {
  const data = await read("my-plot");
  const height = field(data.height, data.lon, data.lat);
  const cursor = { x: -60, y: 38 };
  const show = readout(at.read);
  const plot = new Plot(at.stage, {
    label: "What the plot shows, for a screen reader",
    height: (width) => mapBox(width, data).height,
    draw(plot) {                       // the plot itself, drawn again when the size or the theme changes
      const panel = plot.panel("map", mapBox(plot.width, data).box, ...mapAxes(data));
      paint(panel, height, scale);
      panel.grid({ over: true });
      panel.frame();
    },
    over(plot) {                       // the cursor, on a second canvas, and the words
      plot.panels.map.ring(cursor.x, cursor.y);
      show(`${height.at(cursor.x, cursor.y).toFixed(2)} m`, `at ${place(cursor.x, cursor.y)}.`);
    },
    point: (_, x, y) => Object.assign(cursor, { x, y }),   // mouse, finger
    step: walker(cursor, data),                            // arrow keys
  });
};
```

`at` holds the places in the section: `stage` (the plot), `read` (the large value), `controls`, `table` and `more`. A plot of lines over one axis needs only `linePlot`.

**3. The section**, in `docs/apps/plots/index.html`, inside the view it belongs to. Copy a neighbour. The `id` and `data-plot` are the plot's id. `class="wide"` gives it the full width, and then the controls stand above the plot. Add a link to the list "On this page" at the top of the view.

```html
<section id="my-plot" data-plot="my-plot"><div class="inner">
  <div class="head"><h3>The question it answers?</h3><p>Name of the plot</p></div>
  <output class="read" aria-live="off"></output>
  <div class="draw"><p class="when">Which data</p><div class="stage"></div></div>
  <div class="controls"></div>
  <div class="words">
    <p class="hint">What to do with it.</p>
    <p>How to read it.</p>
    <p><b>Standard.</b> The rule for this kind of plot.</p>
    <p class="src">Source</p>
  </div>
</div></section>
```

**4. The static twin**, an `article` with the same id in `docs/apps/plots-static/index.html`, and its picture in `pictures/`.

**5. The list**, `docs/apps/plots/plots.yaml`: the id and the functions of `geobench.figures.standard` that the plot shows, or `null`. `tests/test_plot_apps.py` fails while the list and the two pages differ.

A new view also needs a link in `<nav>` and `data-scripts` with the names of its files in `plots/`. They load when the view opens for the first time.

## Functions of the engine (`docs/apps/shared/engine.js`, global `Geo`)

| Function | What it does |
|---|---|
| `Plot` | a plot on two canvases: `draw`, `over`, `point`, `step`, `handles`, `drag`, `press`, `release`, `wheel`, `pinch`, `twice`; `panel(name, box, x, y)` makes a panel, `write` puts text, `redraw` and `redrawOver` draw again |
| a panel | `px`, `py`, `values` convert; `grid`, `frame`, `line`, `band`, `area`, `points`, `dots`, `spans`, `fill`, `clip` draw; `cross`, `ring` mark the cursor; `nearest` finds a point |
| `axis`, `linearTicks` | an axis: linear, `log` or `time`, with major and minor ticks. `from` may be the larger value |
| `longitude`, `latitude`, `date`, `minus` | values as text |
| `load` | reads a data file and unpacks its arrays |
| `field` | values on a grid, between the points: `cubic` for a prediction, `linear`, or `nearest` to keep the pixels of an observation |
| `paint`, `contours`, `drawContours`, `labelContour`, `land` | a field as colours, its lines of equal value, a value on such a line, coastlines |
| `colourScale`, `stepScale`, `colourBar`, `markBar` | colours, smooth or in steps, their bar, and the mark of the current value on it |
| `Globe`, `EE`, `polar`, `turn` | a map of the whole world or of a pole |
| `arrow`, `drift`, `path`, `Flow`, `frames` | arrows, drifting particles, and an animation that runs only while it is seen |
| `element`, `player`, `dial`, `choice` | an HTML element, a play button, a slider, and a row of buttons |
| `readout`, `seriesTable`, `table`, `bars` | the large value, a legend with values, a table, and shares as bars |
| `onGround` | a line's colour for the light or the dark theme |
| `shared` | a value that several plots follow |
| `INK`, `still`, `clamp` | the dark colour on maps, whether the reader wants less motion, and a value kept between two limits |

## Functions shared by the plots (`docs/apps/shared/common.js`, global `Common`)

| Function | What it does |
|---|---|
| `read` | `load`, once per file |
| `mapBox`, `mapAxes`, `pairBox`, `tiles`, `tallness` | the space for one map, its axes, for two maps, for a set of small maps, and a map's height over its width |
| `place`, `cellOf`, `walker` | a place as text, the cell under it, and arrow keys on a map |
| `signed`, `small`, `monthOf`, `nearestIn` | a number with its sign, a very small or large number, a month, and the nearest value in a list |
| `linePlot`, `inverseAxis` | lines over one axis with a cursor and a table, and a second axis on top (wavelength over wavenumber) |
| `departures`, `verdicts` | red and blue on the two sides of zero, and the words "overconfident" and "too cautious" |
| `quiver`, `quiverKey` | currents as arrows, and the arrow of known length |
| `spinning`, `cellDots`, `hatch`, `logScale` | what the world maps share, dots on marked cells, slanted lines over a shape, and a log scale for a field |
| `BLUE`, `COLOURS` | the main line colour, and the colours of the mapping methods |

## Rules to keep

The rules of the plot standards hold here too: a major and a minor grid on every plot, also over images. Predictions are smooth and observations keep their pixels. Red means overconfident and blue means too cautious. Before you publish, look at the plot beside its static twin, at 1280 and at 360 pixels, in both themes, with a mouse, a finger and the keyboard.
