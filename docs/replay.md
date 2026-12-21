# Replay to a driver forecast

A free STRATA rollout from a real initial condition keeps its fine scales realistic,
but its large scales drift away from the real weather within a day. Replay keeps the
large scales on a driver forecast, for example ECMWF HRES, and leaves the scales below
a few hundred kilometres to STRATA. STRATA then downscales the forecast dynamically to
its 5 km, 10-minute grid. It works for global runs and for regional windows
([window.md](window.md)).

## Run

The README's [Forecasts from ERA5 or ECMWF HRES](../README.md#forecasts-from-era5-or-ecmwf-hres) has the
stores and the command: a replayed run starts from an initial-condition store
(`--ic-store`) and adds `--replay` and the driver stores (`--driver-stores`, see
[Drivers](#drivers)), on the globe or on a window. The log has one line per analysis and
variable with the root-mean-square of the block increment and of its low-passed part
(`replay +6 h U_24: increment rms ...`).

## How it works

Every `--replay-every-hours` (default 6) hours, at a time `t` where a driver state
`D(t)` exists, the run is compared with the driver on 8 x 8-pixel blocks (about 40 km):

```
delta = blockmean(D(t)) - blockmean(x(t))
```

`x(t)` is the run's own forecast to `t`. The increment is low-passed on the sphere with
a Gaussian spherical-harmonic taper whose gain is 1/2 at degree `--replay-ell-half`
(default 160, a wavelength of about 250 km) and 1 at degree 0, truncated where the gain
drops below 1 %. The run is then rewound to `t - 3 h` and run again to `t + 3 h`, with
`delta / 36` added after each of the 36 steps (an incremental analysis update). Half of
the increment is in by `t`. Spreading it over the window keeps the model from a shock,
and scales below the taper stay STRATA's own throughout.

- The replayed inputs are `U`, `V`, `PotentialTemperature`, `qv`, `z_mid`, `omega` and
  `T_2m` on all model levels. `--replay-vars` chooses among them: for example
  `--replay-vars U,V,PotentialTemperature,qv,z_mid` leaves `omega` and `T_2m` to STRATA,
  and a variable left out gets no increment at any level (`--replay-level-ramp` weights
  the levels of the ones kept). These seven are all of `strata_v1`'s inputs; `ps` and
  precipitation are diagnostics, outputs only, so they cannot be replayed. The choice
  does not apply to a window's boundary tiles (the driver boundary), a boundary
  condition: they follow the driver in every input variable.
- An analysis at `t` needs a driver at `t` and `t + every/2` within the run. A 24 h run
  with drivers every 6 h to +24 h is replayed at +6, +12 and +18 h; the last 3 hours are
  a free forecast. Run 27 h or more (`--n-steps 162`) to replay at +24 h too; a
  window then needs drivers to +30 h for its boundary tiles.
- Only the final trajectory is written: every output hour once, in order. The predictor
  windows that are re-run are not written.
- Each analysis re-runs 3 hours, so a 24 h run replayed at +6, +12 and +18 h costs 33
  hours of steps.
- With `--sht-omega-lmax N` (the omega high-pass of global runs, which removes degrees
  below N) the omega increment has no degree below N either.
- In a regional window the analysis covers the window's blocks only and the increment
  is zero outside. The low-pass alone would give a cell near the window edge only the
  share of the kernel that lies inside (half on the edge, 84 % about 47 km in at the
  default taper), so the low-passed increment is divided by the low-passed window
  indicator, `K*(m delta) / K*(m)`: a uniform difference is added whole up to the
  edge, and away from the edge the increment is the global one. The window's boundary
  tiles follow the same driver.
- `--replay-level-ramp PFULL,PZERO` (e.g. `800,900`) leaves the boundary layer to
  STRATA: the increment of each level is weighted 1 at reference pressures up to PFULL
  hPa, 0 from PZERO hPa down, linear between. The reference pressure is
  `(hyam + hybm) * 1000 hPa` of the model levels. Surface channels are not weighted;
  leave `T_2m` out of `--replay-vars` to leave the surface free too.
- The output stores have a `history` attribute with the time and the exact command
  of the run.

Each rank analyses its own blocks and the spherical-harmonic coefficients are
all-reduced (`lmax` 414 at the default taper), then each rank evaluates them on its own
pixels.

## Drivers

The drivers are full-resolution one-frame stores, one per driver time (about 9 GB each
on the native grid; a window's hold only its own points), built beforehand with the same steps as the initial condition (`fast_ic.build_ic`; see
[initial_conditions.md](initial_conditions.md) for the map, statics and L128 file).
`--driver-stores` takes them in any order; their `initial_time` attributes are the valid
times. The replay uses each only as 8 x 8-block means at its analysis hours.

**Forecast or analysis.** `scripts/ace/build_stores.py stores` builds one store per lead
of one HRES *forecast*, the one started at `--init`. Its lead 0 is the HRES analysis
at `init`, and that store is the initial condition. The driver at +6 h, +12 h, ... is
that forecast's +6 h, +12 h, ... lead, not the HRES analysis at those times. A replayed
run from them therefore uses nothing known after `init`: it is a forecast, the HRES
forecast downscaled by STRATA. Stores of analyses or reanalyses (`--source
hres-analysis` for the 6-hourly HRES analyses of 2016-2022 in WeatherBench2's `hres_t0`,
`--source era5` for ERA5 at any hour) pull the run toward the observed weather at each
analysis time, so a replay to them is a hindcast.

`build_stores.py` reads the forecast from ECMWF open data by default. The
bucket holds the 00 and 12 UTC forecasts, 3-hourly to +144 h and 6-hourly to +240 h; the
06 and 18 UTC runs are not there. Files with every field `build_ic` needs start with the
2024-03-05 12 UTC forecast: the files from 2024-02-29 to 2024-03-05 00 UTC lack four
pressure levels and `w`. Checked on 2026-11-19, when forecasts to 2026-11-18 were there.
`--source hres-forecast-wb2` reads WeatherBench2's `hres` store: the 00 and 12 UTC
forecasts from 2016-01-01 to 2023-01-10 12 UTC, 6-hourly to +240 h, on the same 13 levels
with `w` and surface pressure (checked on 2026-11-24). The 2023 HRES files at 0.4 deg (9
levels, no `w`) are not a source.

A global run takes stores on the native grid (`--map`, the ERA5-to-ne1024pg2 map); a
window takes stores on the points of its grid file (`--grid`, see
[window.md](window.md#the-grid-file)). A replayed window over
Hurricane Kirk:

```bash
python scripts/ace/build_stores.py grid \
  --center=19.1417,-45.0 --window-tiles 4,4 --tile-size 128 \
  --latlon "$AUX_DATA_ROOT/latlon_ne1024pg2.nc" --scrip "$AUX_DATA_ROOT/ne1024pg2_scrip.nc" \
  --phis "$WORK/scream_phis.zarr" --scream-ref "$WORK/scream_static" \
  --out "$WORK/kirk_grid.zarr"

python scripts/ace/build_stores.py stores \
  --init 2024-10-02T12 --leads 0 6 12 18 24 --tag-prefix kirk \
  --grid "$WORK/kirk_grid.zarr" --out-dir "$WORK/ics" --cache "$WORK/e2s_cache" \
  --vert "$WORK/vert_coord_E3SM_L128.nc"
```

```bash
torchrun --nproc_per_node=8 scripts/ace/run_screamcast_nudged.py \
  --run-name kirk_window_replay \
  --checkpoint $AUX_DATA_ROOT/checkpoints/strata_v1.pth \
  --window-grid "$WORK/kirk_grid.zarr" --tile-size 128 \
  --ic-store "$WORK/ics/scream_hiccup_ne1024pg2_kirk_f000.zarr" \
  --driver-stores "$WORK"/ics/scream_hiccup_ne1024pg2_kirk_f0*.zarr \
  --replay \
  ... (the other options of the README's command)
```

For a global run build the stores with `--map "$WORK/map/map_721x1440_to_ne1024pg2.nc"`,
`--phis`, `--latlon` and `--scream-ref` in place of `--grid`, and leave out
`--window-grid`.

A global run with neither `--ic-store` nor `--driver-stores` starts from and is driven
by the SCREAM run in `SCREAM_MAIN_ZARR_PATH`, every `--driver-every-hours`: a replay
toward a known truth.

The run is not bitwise reproducible on GPU: on a native-grid Helene window (H100,
2026-11-19) two runs from the same stores differed by 0.8 m/s in `U` at +24 h.

The HRES data, from open data and from WeatherBench2, are ECMWF's under CC BY 4.0;
ERA5 is under CC BY 4.0 on the Copernicus Climate Data Store. Both ask you to credit the source in work that
uses them, replayed runs included: the [README](../README.md#license) gives the
wording each asks for.

## Resources

Measured on NVIDIA H100 80 GB nodes (2026-11-17) with `torch.compile`, Hurricane Helene
replayed to the HRES forecast of 2024-09-25 12 UTC (5 driver stores, +0 to +24 h; analyses
at +6, +12 and +18 h). The window is the earlier native-grid window `3,10,14,7,11`
(`--region`, since removed); on the rotated grid a replayed 4 x 4 window took
5 min 30 s as a whole ([window.md](window.md#resources)):

| Step | 4 x 4-tile native-grid window, 1 node (8 GPUs) | Global, 2 nodes (16 GPUs) |
|---|---|---|
| Start-up: model, halo plan, initial condition and drivers | about 2 min 40 s | about 2 min 15 s |
| One model step | 0.5 s | about 21 s |
| One analysis (increment and its low-pass) | about 5 s | about 3.5 min |
| 24 h: 144 written steps + 54 re-run steps + 3 analyses | 2 min 23 s | 84 min |
| Whole run | 5 min 19 s | 87 min |

The free (not replayed) window takes about 4 minutes on the same node
([window.md](window.md#resources)). A global analysis is slower because
every rank evaluates about 172,000 spherical-harmonic modes on its 1.6 million pixels.

## Limitations

- No skill has been measured. With replay the track and the large-scale intensity of a
  storm follow the driver by construction; what STRATA adds is the structure below the
  taper scale (rain bands, eyewall, convective cells).
- The increment is computed every 6 hours from 6-hourly drivers; between analyses the
  run is free.
- `--correction` nudging and `--replay` do not combine.
- The drivers are full-resolution stores (about 9 GB per driver time), each read in
  full at start-up, so start-up grows with the number of drivers.
