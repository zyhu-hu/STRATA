# Regional window rollouts

STRATA can run on a window of the globe instead of the whole sphere. Only the tiles
inside the window are predicted. The halo that the tiles at the window's edge need is
read from the *boundary tiles*, the one-tile frame around the window, and the boundary
tiles are filled from outside information every 10-minute step. Inside the window
STRATA runs freely: nothing nudges it.

A window always lies in the middle of one cube face. To put it where the weather is,
the whole cubed sphere is rotated first: the initial condition and the drivers are
built on a grid turned so that the center of face 3 sits on the window's center, with
north still north there. The window then never meets a face edge or a cube corner,
wherever it is on the globe.

## Run

Two steps: build the stores on the rotated grid, then run the window on them.

```bash
python scripts/ace/build_stores.py \
  --init 2024-10-02T12 --leads 0 6 12 18 24 --tag-prefix kirk \
  --center=19.1417,-45.0 --out-dir "$WORK/ics" --cache "$WORK/e2s_cache" \
  --phis "$WORK/scream_phis.zarr" --latlon "$AUX_DATA_ROOT/latlon_ne1024pg2.nc" \
  --scream-ref "$WORK/scream_static" --vert "$WORK/vert_coord_E3SM_L128.nc"

torchrun --nproc_per_node=8 scripts/ace/run_screamcast_nudged.py \
  --run-name kirk_window \
  --checkpoint $AUX_DATA_ROOT/checkpoints/strata_v1.pth \
  --ic-store "$WORK/ics/scream_hiccup_ne1024pg2_kirk_f000.zarr" \
  --driver-stores "$WORK"/ics/scream_hiccup_ne1024pg2_kirk_f0*.zarr \
  --window-tiles 8,8 \
  ... (the other options of the README's command)
```

`--center=LAT,LON` is the window's center (write a negative latitude with `=`:
`--center=-20,150`); `--window-tiles N,M` is its size. Without `--replay` STRATA runs
freely inside; with it the window's large scales are also replayed to the driver
([replay.md](replay.md)). The README's
[Forecasts from ERA5 or ECMWF HRES](../README.md#forecasts-from-era5-or-ecmwf-hres) has
the full command.

## The window

`--window-tiles N,M` predicts N rows (south to north) by M columns (west to east) of
tiles of `--tile-size` pixels around the center of face 3. A face is 2,048 x 2,048
pixels of about 5 km, so a tile of 128 px is about 600 km and a face has 16 x 16
tiles. The window and its boundary tiles must fit in the face: N and M run from 1 to 14
at `--tile-size 128`. The first row is `(16 - N) // 2`, the first column likewise, so an
even count is centered exactly; with an odd count the window sits half a tile south of
the center (rows) or west of it (columns). The number of tiles, N x M, must be a
multiple of the number of GPUs.

On the rotated grid the window's rows run north and its columns east at the center;
away from the center they turn, as on any cube face. The window's size on the ground
does not depend on where it is.

## The rotated grid

`build_stores.py --center=LAT,LON` (`screamcast/grid_rotation.py`) builds the
stores on the native ne1024pg2 grid turned by one rotation: the turn about the polar
axis that puts the center of face 3 on longitude LON, then the tilt along that meridian
that puts it on latitude LAT. Every grid point keeps its index (faces, tiles and the
flat `ncol` order are unchanged); only its true position moves. In the stores:

- `lat` and `lon` are the true positions of the rotated points;
- the HRES fields are interpolated bilinearly in latitude and longitude from the
  regular 0.25 deg grid (earth2grid's regridder, no remap file), then go through the
  same steps as `fast_ic` and `hres_ic` (`fast_ic.build_ic`);
- `phis`, `sgh30` and `landfrac` are the native SCREAM arrays at the nearest native
  point. The model regrids its own static fields the same way, in float32 where the
  builder uses float64, so the two can pick neighbouring native points at a few
  pixels in 10,000;
- `coszr` is computed at the true positions;
- the attributes `rotation_center` and `rotation_matrix` (the 3 x 3 matrix applied to
  unit vectors) record the rotation. A store without them is on the native grid.

The runner reads the rotation from `--ic-store` and rotates the padded grid of
`--grid-tgt` the same way before anything uses it: the model's static fields and
`coszr`, the replay's analysis and the output. Every
`--driver-stores` store must carry the same rotation, or the run stops at start-up. A
rotated store needs `--window-tiles`: a global run reads the native grid. Native stores
(built with `--map`, and every store of `fast_ic` and `hres_ic`) are the identity
rotation: their window sits at the center of the native face 3, 0 N 90 W.

The output store keeps the global layout of the rotated grid: cells outside the window
are NaN, and its `lat`/`lon` are the true positions of each point, so plots need no
un-rotation. Its attributes carry `window_tiles`, `window` (face, rows and columns of
the window) and the rotation.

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
- With neither `--ic-store` nor `--driver-stores`, the window starts from and is driven
  by the SCREAM run in `SCREAM_MAIN_ZARR_PATH`, every `--driver-every-hours` (default
  6), on the native grid. That is a test of the window against a known truth.

Inside the window STRATA runs freely unless `--replay` is set: then the window's large
scales are also replayed to the same driver every 6 hours ([replay.md](replay.md)).

The boundary tiles need every input channel in one halo call, so `--window-tiles` sets
`--halo-channel-chunk 0`. The omega spherical-harmonic high-pass (`--sht-omega-lmax`) is
a global operator and is switched off. `--pressure-levels` output is not supported yet.
Regional averages are off by default with `--window-tiles`: a window often misses a
whole region (a window equatorward of `--tropics-lat-deg`, default 23.5, has no
extratropics), and the averager refuses an empty region at start-up.
`--regional-averages` turns them on for a window that covers every region; they are
then averages over the window, by the true latitudes and the store's land fraction.

## Driver stores

The initial condition and the drivers are full-resolution one-frame stores (about 16 GB
each on a rotated grid, whose bilinear fields compress less than the native grid's
9 GB; see [initial_conditions.md](initial_conditions.md) for the statics and L128
file). `scripts/ace/build_stores.py` builds one store per lead of an HRES forecast
from ECMWF open data (00 and 12 UTC forecasts from 2024-03-05 12 UTC on) or, with
`--source hres-forecast-wb2`, from WeatherBench2 (00 and 12 UTC forecasts from 2016 to
2023-01-10 12 UTC, 6-hourly leads). The lead-0 store is the HRES analysis and serves as
the initial condition (`--source hres-analysis` or `era5`: analyses or ERA5 at the
valid times). `--cache` sets earth2studio's cache (`EARTH2STUDIO_CACHE`).

`--driver-stores` takes the stores in any order; their `initial_time` attributes are
the valid times. The drivers must cover the run: the last step reads the boundary tiles
at `(n_steps - 1) x 10` minutes. Each driver store is loaded once at the start, as the
initial condition is (the full globe, then cut to the window and its boundary tiles),
so start-up grows with the number of drivers.

With `--window-tiles N,M` (and the run's `--tile-size`) `build_stores.py` writes
*window-only stores*: the same layout, but every array except `lat` and `lon` holds
values only on the window of that size and its boundary tiles, and NaN elsewhere. Only
those columns go through `fast_ic.build_ic` (on the rotated grid only they are
interpolated; a `--map` is applied to every column and the box kept), with the same
values there as a complete store, and a store is about the kept fraction of a complete
store. The root attribute `valid_box = [face, r0, r1, c0, c1]` (pixels of
the face, half-open, as `WindowTileTopology.outer_pixel_box()`) records the box; a
store without it is complete. Such a store serves any window run whose own window and
boundary tiles lie inside its box: the same or a smaller `--window-tiles`, with any
`--tile-size` that keeps the run's box inside. The runner checks this at start-up,
before it loads anything, and stops with the store, its box and the box the run needs
when a store falls short; rebuild it with a larger `--window-tiles` or without it. A
global run refuses every window-only store. A window run reads each store as the box
alone: every rank reads its share of the channels, cuts the box out and only the boxes
are exchanged between the ranks.

`fast_ic` (ERA5) and `hres_ic` (HRES analyses) build native-grid stores only; for a
window use `build_stores.py --source era5` or `--source hres-analysis`.

## Resources

On the rotated grid, one node of 8 NVIDIA H100 80 GB GPUs (2026-12-16), 24 h (144
steps) with `torch.compile`, HRES forecast stores at +0 to +24 h as drivers. Whole run:
container start, model, halo plan, initial condition and 5 drivers, compile and steps.

| Window | Free | Replayed (analyses at +6, +12, +18 h) |
|---|---|---|
| 4 x 4 tiles (two cases) | 4 min 48 s, 4 min 50 s | 5 min 30 s, 5 min 31 s |
| 8 x 4 tiles | 5 min 51 s | 7 min 33 s |

Building the 5 stores of one window with `--center` took 2 min 31 s on one GPU with the
files cached, and 2 min 42 s from WeatherBench2 (`--source hres-forecast-wb2`).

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

- `WindowTileTopology` (`screamcast/window_topology.py`), the `TileTopology` of a
  window, predicts only the window's tiles and spreads them over the ranks.
  `boundary_tiles` is the one-tile frame around them, on the same face.
- The halo exchange (`WindowHaloPadding`, `screamcast/window_halo.py`) copies pixels:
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
- On the rotated grid the initial condition and the drivers are interpolated bilinearly
  from the 0.25 deg HRES grid instead of the conservative map of the native grid, and the
  SCREAM statics are taken from the nearest native point.
- The boundary tiles hold the initial state plus the driver's smoothed change, with no
  bound on the result: a positive field such as `qv` can become slightly negative
  there where the driver dries strongly.
- `fast_ic` and `hres_ic` build native-grid stores only.
