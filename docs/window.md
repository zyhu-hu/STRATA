# Regional window rollouts

STRATA can run on a window of the globe instead of the whole sphere. Only the tiles
inside the window are predicted. The halo that the tiles at the window's edge need is
read from the *boundary tiles*, the one-tile frame around the window, and the boundary
tiles are filled from outside information every 10-minute step. Inside the window
STRATA runs freely: nothing nudges it.

A window always lies in the middle of one cube face. To put it where the weather is,
the cubed sphere is rotated: the window's points are those of a grid turned so that the
center of face 3 sits on the window's center, with north still north there. The window
then never meets a face edge or a cube corner, wherever it is on the globe.

A window run has three stages. The files that pass between them hold only the window
and its boundary tiles, and the stores and the run compute nothing outside them:

1. **Grid.** The window's points and static fields depend on the region only. They are
   built once and saved as a *grid file*. This stage reads the native grid (positions,
   statics, areas of all its columns) to find the window's values.
2. **Stores.** The initial condition and the drivers depend on the date and the data
   source. Each is built on the grid file's points and holds nothing else.
3. **Run.** The run takes the window's geometry and the model's static fields from the
   grid file and its states from the stores. Loading the model still reads the native
   grid's positions and static fields from `AUX_DATA_ROOT`, as in a global run, but a
   window run does not use them.

## Run

```bash
# 1. the grid file: once per region
python scripts/ace/build_stores.py grid \
  --center=19.1417,-45.0 --window-tiles 8,8 --tile-size 128 \
  --latlon "$AUX_DATA_ROOT/latlon_ne1024pg2.nc" --scrip "$AUX_DATA_ROOT/ne1024pg2_scrip.nc" \
  --phis "$WORK/scream_phis.zarr" --scream-ref "$WORK/scream_static" \
  --out "$WORK/kirk_grid.zarr"

# 2. the stores of one date on it
python scripts/ace/build_stores.py stores \
  --init 2024-10-02T12 --leads 0 6 12 18 24 --tag-prefix kirk \
  --grid "$WORK/kirk_grid.zarr" --out-dir "$WORK/ics" --cache "$WORK/e2s_cache" \
  --vert "$WORK/vert_coord_E3SM_L128.nc"

# 3. the run
torchrun --nproc_per_node=8 scripts/ace/run_screamcast_nudged.py \
  --run-name kirk_window \
  --checkpoint $AUX_DATA_ROOT/checkpoints/strata_v1.pth \
  --window-grid "$WORK/kirk_grid.zarr" --tile-size 128 \
  --ic-store "$WORK/ics/scream_hiccup_ne1024pg2_kirk_f000.zarr" \
  --driver-stores "$WORK"/ics/scream_hiccup_ne1024pg2_kirk_f0*.zarr \
  ... (the other options of the README's command)
```

`--center=LAT,LON` is the window's center (write a negative latitude with `=`:
`--center=-20,150`); `--window-tiles N,M` is its size. A new date on the same region
repeats only step 2. Without `--replay` STRATA runs
freely inside; with it the window's large scales are also replayed to the driver
([replay.md](replay.md)). The README's
[Forecasts from ERA5 or ECMWF HRES](../README.md#forecasts-from-era5-or-ecmwf-hres) has
the full command.

## The window

A window of `--window-tiles N,M` is N rows (south to north) by M columns (west to
east) of tiles of `--tile-size` pixels around the center of face 3; the run predicts
them, with the `--tile-size` of the grid file. A face is 2,048 x 2,048
pixels of about 5 km, so a tile of 128 px is about 600 km and a face has 16 x 16
tiles. The window and its boundary tiles must fit in the face: N and M run from 1 to 14
at `--tile-size 128`. The first row is `(16 - N) // 2`, the first column likewise, so an
even count is centered exactly; with an odd count the window sits half a tile south of
the center (rows) or west of it (columns). The number of tiles, N x M, must be a
multiple of the number of GPUs.

On the rotated grid the window's rows run north and its columns east at the center;
away from the center they turn, as on any cube face. The window's size on the ground
does not depend on where it is.

## The grid file

`build_stores.py grid` (`screamcast/initial_conditions/target_grid.py`,
`screamcast/window/_grid_rotation.py`) turns the native ne1024pg2 grid by one
rotation: the turn about the polar axis that puts the center of face 3 on longitude
LON, then the tilt along that meridian that puts it on latitude LAT. It computes only
the points of the window and its one-tile frame of boundary tiles, `(N + 2) x (M + 2)`
tiles, and writes for them, each as `(rows, cols)`:

- `lat` and `lon`, the true positions of the rotated points, in degrees;
- `phis`, `sgh30` and `landfrac`, the native SCREAM arrays at the nearest native
  point. The run gives them to the model as its static fields
  (`ScreamcastModel.set_grid`), so the model sees the `phis` that the stores' surface
  pressure was adjusted to;
- `area`, the cell areas: the native ones, which a rotation keeps;
- the attributes `window_tiles`, `tile_size`, `rotation_center` and `rotation_matrix`
  (the 3 x 3 matrix applied to unit vectors).

A grid file of a 4 x 4 window of 128-pixel tiles is 768 x 768 points.

The run takes everything about its geometry from the grid file: the window's size and
tiles, the model's static fields, the positions that `coszr`, the replay's analysis
and the output use, and the areas. It does not read `--grid-tgt`. Every `--ic-store`
and `--driver-stores` store must repeat the grid file's attributes, or the run stops
at start-up; a global run refuses the stores of a window.

The output store keeps the face layout of a global run: cells outside the window are
not written, and its `lat`/`lon` are the true positions on the window and its boundary
tiles (NaN elsewhere), so plots need no un-rotation. Its attributes carry
`window_tiles`, `tile_size`, `window` (face, rows and columns of the window) and the
rotation.

## The boundary

The boundary tiles hold the initial state plus the large-scale change of a *driver*
since the start:

    boundary(t) = IC + (smooth(D(t)) - smooth(D(t0)))

- `D` is a sequence of states on the run's grid at known valid times, given as
  one-frame stores (`--driver-stores`). Between two driver times the boundary is linear
  in time.
- `smooth` is a mean over blocks of `--boundary-smooth-px` x `--boundary-smooth-px`
  pixels (default 8, about 40 km), upsampled back bilinearly, over the rectangle of the
  window and its boundary tiles. Only the driver's evolution at larger scales enters the
  boundary; 1 does not smooth.
- At `t0` the boundary tiles hold the initial state, so the window starts without a
  jump at its edge. Fine structure locked to the terrain (surface pressure over
  mountains, 2 m temperature) is kept from the initial state; the driver's own version
  of it cancels in the difference.
- If the driver has no state at the initial time, `D(t0)` is the initial condition
  itself.

Inside the window STRATA runs freely unless `--replay` is set: then the window's large
scales are also replayed to the same driver every 6 hours ([replay.md](replay.md)).

The boundary tiles need every input channel in one halo call, so `--window-grid` sets
`--halo-channel-chunk 0`. The omega spherical-harmonic high-pass (`--sht-omega-lmax`) is
a global operator and is switched off. `--pressure-levels` output is not supported yet.
Regional averages are off by default with `--window-grid`: a window often misses a
whole region (a window equatorward of `--tropics-lat-deg`, default 23.5, has no
extratropics), and the averager refuses an empty region at start-up.
`--regional-averages` turns them on for a window that covers every region; they are
then averages over the window, by the grid file's latitudes, areas and land fraction.

## Stores

The initial condition and the drivers are one-frame stores on the grid file's points:
the same arrays as a global store ([initial_conditions.md](initial_conditions.md)),
each flat over the `rows x cols` points, row-major, with the grid file's attributes.
`build_stores.py stores --grid GRID` interpolates the source's fields bilinearly in
latitude and longitude from the regular 0.25 deg grid to those points (earth2grid's
regridder, no remap file) and runs the steps of a global store on them
(`fast_ic.build_ic`); `lat`, `lon`, `phis`, `sgh30` and `landfrac` are the grid
file's, and `coszr` is computed at its positions. No other point is computed or
stored.

It builds one store per lead of an HRES forecast
from ECMWF open data (00 and 12 UTC forecasts from 2024-03-05 12 UTC on) or, with
`--source hres-forecast-wb2`, from WeatherBench2 (00 and 12 UTC forecasts from 2016 to
2023-01-10 12 UTC, 6-hourly leads). The lead-0 store is the HRES analysis and serves as
the initial condition (`--source hres-analysis` or `era5`: analyses or ERA5 at the
valid times). `--cache` sets earth2studio's cache (`EARTH2STUDIO_CACHE`).

`--driver-stores` takes the stores in any order; their `initial_time` attributes are
the valid times. The drivers must cover the run: the last step reads the boundary tiles
at `(n_steps - 1) x 10` minutes. Each driver store is read once at the start, as the
initial condition is.

## Resources

One node of 8 NVIDIA H100 80 GB GPUs (2026-12-16), 24 h (144
steps) with `torch.compile`, HRES forecast stores at +0 to +24 h as drivers. Whole run:
container start, model, halo plan, initial condition and 5 drivers, compile and steps.
These runs read stores that held the whole rotated globe, as full faces; a run on a
grid file reads only the window and its boundary tiles, and has not been timed in this
mode.

| Window | Free | Replayed (analyses at +6, +12, +18 h) |
|---|---|---|
| 4 x 4 tiles (two cases) | 4 min 48 s, 4 min 50 s | 5 min 30 s, 5 min 31 s |
| 8 x 4 tiles | 5 min 51 s | 7 min 33 s |

Building the grid file of a 4 x 4 window of 128-pixel tiles took 15 s on one GPU, and
its 5 stores 28 s from WeatherBench2 (`--source hres-forecast-wb2`, 2026-12-21); the
grid file is 7 MB and the 5 stores 1.8 GB.

The breakdown below is from the earlier native-grid windows (`--region
face,i0,i1,j0,j1`, since removed), on one node of 8 NVIDIA H100 80 GB GPUs (2026-11-17), Hurricane Helene with the HRES forecast of 2024-09-25 12 UTC as the
driver (5 stores, +0 to +24 h). The per-step cost depends on the number of tiles, not
on where the window is. Building the 5 native-grid HRES stores (one GPU, downloads
included) took 134 s with the builder of that time, which read the GRIB files itself.

| Step (native-grid windows) | 8 x 8 tiles (64) | 4 x 4 tiles (16) |
|---|---|---|
| Start-up: container, model, halo plan, initial condition and 5 drivers | about 3 min | about 2 min |
| 24 h (144 steps), eager (`TORCH_COMPILE_DISABLE=1`) | 6 min 45 s (2.8 s per step) | not measured |
| 24 h (144 steps), `torch.compile` | 4 min 28 s (1.9 s per step) | 73 s (0.5 s per step) |
| Compile | 32 s | 30 s |
| Whole run, `torch.compile` | 8 min 13 s | 4 min |

These windows also fit in one GPU's memory, but then all their tiles run on it: expect
several times the per-step times above.

## How it works

- `WindowTileTopology` (`screamcast/window/_topology.py`), the `TileTopology` of a
  window, predicts only the window's tiles and spreads them over the ranks.
  `boundary_tiles` is the one-tile frame around them, on the same face.
- The halo exchange (`WindowHaloPadding`, `screamcast/window/_halo.py`) copies pixels:
  the window and its boundary tiles lie inside one face, so each padded window tile is
  cut out of the all-gathered window tiles and the boundary tiles. The global halo
  exchange interpolates between faces with four neighbours, which also blends a few
  parts in ten thousand of the neighbouring pixels into a halo pixel of the same face;
  the window's copy does not.
- The halo adjoint drops the contributions of predictions made over the boundary tiles,
  which are never predicted; points next to the window edge are normalised by the
  window's own weights, so a constant field still round-trips.
- With the states of a global run as the driver (no smoothing), the window reproduces
  that run to rounding when the global halo also copies the nearest point
  (`test_a_perfect_boundary_reproduces_the_global_run`).

## Limitations

- A window that runs freely inside has been checked for stability and for continuity
  at its edge on a few cases, not for forecast skill.
- At the window edge the large scale is the driver's, smoothed; inside it is STRATA's
  own. Expect a narrow seam where the two meet.
- On a window grid the initial condition and the drivers are interpolated bilinearly
  from the 0.25 deg HRES grid instead of the conservative map of the native grid, and the
  SCREAM statics are taken from the nearest native point.
- A window is driven by stores built on its grid file; it cannot read the SCREAM run
  in `SCREAM_MAIN_ZARR_PATH` or a global store.
- The boundary tiles hold the initial state plus the driver's smoothed change, with no
  bound on the result: a positive field such as `qv` can become slightly negative
  there where the driver dries strongly.
