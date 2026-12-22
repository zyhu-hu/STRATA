#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""One-frame SCREAM ne1024pg2 stores and window grid files for the forecast runner.

``build_stores.py stores`` writes the state at ``--init`` + each lead, one store per
lead; ``build_stores.py grid`` writes the grid file of a window (below).

The state at the valid time ``init + lead`` comes from ``--source``:

- ``hres-forecast`` (default): the ``lead``-hour step of the ECMWF HRES forecast from
  ``--init`` in ECMWF open data, 00 and 12 UTC runs from 2024-03-05 12 UTC, every 3 h
  to +144 h then every 6 h to +240 h (``hres_opendata``);
- ``hres-forecast-wb2``: the same from WeatherBench2's ``hres`` store, 00 and 12 UTC
  runs from 2016 to 2023-01-10 12 UTC, every 6 h to +240 h (``hres_ic``);
- ``hres-analysis``: the HRES analysis at the valid time, WeatherBench2's ``hres_t0``
  (every 6 h, 2016-2022);
- ``era5``: ERA5 at the valid time from ARCO ERA5 (any hour it holds; ``fast_ic``).

Each state goes through the HICCUP steps of ``fast_ic.build_ic`` into
``<out-dir>/scream_hiccup_ne1024pg2_<tag-prefix>_f<LLL>.zarr``, whose ``initial_time``
is the valid time. The lead-0 store is an initial condition
(``--ic-store``); the stores of all leads are the drivers of a regional window
or of a replay (``--driver-stores``, see ``docs/window.md`` and
``docs/replay.md``). All four sources are on the 0.25 deg 721x1440 grid, north to south
from Greenwich. With ``--map`` the stores are on the native grid, for a global run::

    python scripts/ace/build_stores.py stores \\
        --init 2025-08-15T12 --leads 0 6 12 18 24 --tag-prefix erin \\
        --out-dir DIR --map MAP --phis PHIS --latlon LATLON \\
        --scream-ref DIR --vert L128

With ``--grid GRID`` they are the stores of a regional window: they hold only the
points of the grid file (the window and its boundary tiles), row-major, and nothing
is computed anywhere else. The fields are interpolated bilinearly from the 0.25 deg
grid to those points (no map file); ``lat``, ``lon``, ``phis``, ``sgh30`` and
``landfrac`` are the grid file's, and ``coszr`` is computed at its positions. The
stores repeat the grid file's attributes (``window_tiles``, ``tile_size``,
``rotation_center``, ``rotation_matrix``), by which ``run_screamcast_nudged.py
--window-grid`` checks that they are on its grid::

    python scripts/ace/build_stores.py stores \\
        --init 2024-10-02T12 --leads 0 6 12 18 24 --tag-prefix kirk \\
        --grid GRID --out-dir DIR --vert L128

``build_stores.py grid`` writes that grid file. A window is ``N x M`` tiles of
``--tile-size`` pixels around the center of face 3 of the cubed sphere, turned so that
this center lies on ``--center=LAT,LON`` with north still north there
(``screamcast.window.GridRotation``). The grid file holds, on the window and its
one-tile frame of boundary tiles and nowhere else, ``lat`` and ``lon`` (the true
positions of the rotated points, degrees), ``phis``, ``sgh30`` and ``landfrac`` (the
native SCREAM arrays at the nearest native point) and ``area`` (the native cell areas:
a rotation keeps them), each ``(rows, cols)``. It depends on the region only, not on a
date: build it once, then build the stores of any date on it (``docs/window.md``)::

    python scripts/ace/build_stores.py grid \\
        --center=19.1417,-45.0 --window-tiles 4,4 --tile-size 128 \\
        --latlon LATLON --phis PHIS --scream-ref DIR --scrip SCRIP --out GRID

The computation is in ``screamcast/initial_conditions/``, which works on arrays in
memory; this script reads the inputs, downloads the states and writes the stores, each
level on a pool of writer threads as soon as ``build_ic`` yields it. It needs one GPU
with about 50 GB of memory, or ``--device cpu``.

``--cache DIR`` sets ``EARTH2STUDIO_CACHE``, where earth2studio keeps the open-data
files (by default under the home directory). The HRES data are ECMWF's and ERA5 is
Copernicus's, under CC BY 4.0: credit them when you use them, as the README's License
section says.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from itertools import chain

import netCDF4
import numpy as np
import torch
import xarray as xr
import zarr
from numcodecs import Zstd
from zarr.codecs import BytesCodec, Endian, ZstdCodec

from screamcast.drivers import load_window_grid
from screamcast.history import history_entry
from screamcast.initial_conditions.fast_ic import (
    ATM_FIELDS,
    SFC_FIELDS,
    PressureLevelState,
    build_ic,
    csr_map,
    remap_horizontal,
)
from screamcast.initial_conditions.hres_ic import (
    WB2_2D,
    WB2_3D,
    WB2_LEADS,
    check_wb2_init,
    wb2_state,
)
from screamcast.initial_conditions.hres_opendata import (
    check_init,
    ifs_state,
    ifs_variables,
)
from screamcast.initial_conditions.layout import (
    GRID,
    NCOL,
    NLEV,
    NLEV_SUBSET,
    VARS_1D,
    VARS_2D,
    VARS_3D,
    zarr_name,
)
from screamcast.initial_conditions.target_grid import (
    TargetGrid,
    compute_coszr,
    window_grid,
    window_target,
)
from screamcast.window import GRID_FIELDS, WINDOW_ATTRS, WindowGrid

NLAT, NLON = 721, 1440  # the 0.25 deg grid of every source
FACE_SIZE = 2048  # pixels per side of an ne1024pg2 face
SOURCES = ("hres-forecast", "hres-forecast-wb2", "hres-analysis", "era5")
ARCO_ERA5 = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)
WB2_HRES_T0 = (
    "https://storage.googleapis.com/weatherbench2/datasets/hres_t0/"
    "2016-2022-6h-1440x721.zarr"
)
WB2_HRES_FORECAST = (
    "https://storage.googleapis.com/weatherbench2/datasets/hres/"
    "2016-2022-0012-1440x721.zarr"
)
WB2_EPOCH = "hours since 2016-01-01"
RETRY_AFTER_S = 2  # wait before a request the bucket refused is sent again
FETCH_TIMEOUT_S = 3600  # earth2studio's limit for one lead


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_center(text: str) -> tuple[float, float]:
    """``"LAT,LON"`` (degrees) -> ``(lat, lon)``."""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"need LAT,LON, got {text!r}")
    lat0, lon0 = (float(v) for v in parts)
    return lat0, lon0


def parse_window_tiles(text: str) -> tuple[int, int]:
    """``"N,M"`` -> ``(N, M)``: N rows (south to north) by M columns."""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"--window-tiles needs N,M, got {text!r}")
    n_rows, n_cols = (int(v) for v in parts)
    return n_rows, n_cols


def parse_args() -> argparse.Namespace:
    # no abbreviations: "--out" must not stand for "--out-dir"
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], allow_abbrev=False
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser(
        "grid", help="the grid file of a regional window", allow_abbrev=False
    )
    p.add_argument(
        "--center",
        required=True,
        metavar="LAT,LON",
        help="where the center of face 3 is turned to (degrees); a negative LAT needs "
        "the '=' form: --center=-20,150",
    )
    p.add_argument(
        "--window-tiles",
        required=True,
        metavar="N,M",
        help="the window: N rows by M columns of tiles (1 <= N, M <= tiles per face "
        "side - 2)",
    )
    p.add_argument("--tile-size", type=int, default=512, help="as the runner's")
    p.add_argument("--latlon", required=True, help="NetCDF with lat/lon on ncol")
    p.add_argument("--phis", required=True, help="SCREAM phis Zarr array")
    p.add_argument(
        "--scream-ref", required=True, help="dir with sgh30.zarr and landfrac.zarr"
    )
    p.add_argument(
        "--scrip", required=True, help="ne1024pg2 SCRIP file (for its grid_area)"
    )
    p.add_argument("--out", required=True, help="the grid file to write (a Zarr store)")
    p.add_argument("--device", default="cuda", help="cuda, or cpu (slower)")

    p = commands.add_parser(
        "stores", help="one store per lead of --init", allow_abbrev=False
    )
    p.add_argument(
        "--source",
        choices=SOURCES,
        default="hres-forecast",
        help="HRES forecast (ECMWF open data from 2024-03-05 12 UTC, or WeatherBench2 "
        "2016 to 2023-01-10), HRES analysis (WeatherBench2 2016-2022) or ERA5 (ARCO)",
    )
    p.add_argument("--init", required=True, help="start, YYYY-MM-DDTHH (UTC)")
    p.add_argument("--leads", required=True, nargs="+", type=int, help="hours")
    p.add_argument("--tag-prefix", required=True)
    p.add_argument("--out-dir", required=True)
    grid = p.add_mutually_exclusive_group(required=True)
    grid.add_argument(
        "--map",
        help="ERA5 721x1440 -> ne1024pg2 map: stores on the native grid (needs --phis, "
        "--latlon and --scream-ref)",
    )
    grid.add_argument(
        "--grid",
        help="grid file of a regional window (build_stores.py grid): stores on its "
        "points only, interpolated bilinearly instead of with a map",
    )
    p.add_argument("--phis", help="SCREAM phis Zarr array (native; with --map)")
    p.add_argument("--latlon", help="NetCDF with lat/lon on ncol (native; with --map)")
    p.add_argument(
        "--scream-ref", help="dir with sgh30.zarr and landfrac.zarr (with --map)"
    )
    p.add_argument(
        "--vert",
        required=True,
        help="L128 hybrid coefficients (E3SM vert_coord_E3SM_L128.nc)",
    )
    p.add_argument(
        "--cache", help="earth2studio's cache directory (sets EARTH2STUDIO_CACHE)"
    )
    p.add_argument("--device", default="cuda", help="cuda, or cpu (slower)")
    p.add_argument("--fetch-workers", type=int, default=8)
    p.add_argument("--write-workers", type=int, default=os.cpu_count())
    p.add_argument("--rows-per-chunk", type=int, default=8 * 1024 * 1024)

    args = parser.parse_args()
    if args.command == "grid":
        try:
            lat0, _ = parse_center(args.center)
            parse_window_tiles(args.window_tiles)
        except ValueError as e:
            parser.error(str(e))
        if abs(lat0) > 90.0:
            parser.error(f"--center latitude {lat0} is outside [-90, 90]")
        if args.tile_size < 1 or FACE_SIZE % args.tile_size:
            parser.error(
                f"--tile-size {args.tile_size} does not divide a face of {FACE_SIZE}"
            )
        return args
    if any(lead < 0 for lead in args.leads) or len(set(args.leads)) != len(args.leads):
        parser.error("--leads must be distinct and non-negative")
    if args.source == "hres-forecast-wb2" and any(
        lead not in WB2_LEADS for lead in args.leads
    ):
        parser.error("WeatherBench2 has leads 0 to 240 h every 6 h")
    if np.datetime64(args.init, "s") != np.datetime64(args.init, "h"):
        parser.error(f"--init {args.init} is not on the hour")
    native = (args.phis, args.latlon, args.scream_ref)
    if args.map is not None and None in native:
        parser.error("--map needs --phis, --latlon and --scream-ref")
    if args.grid is not None and any(v is not None for v in native):
        parser.error(
            "--grid takes the statics of the grid file: --phis, --latlon and "
            "--scream-ref go with --map (or with the grid command)"
        )
    return args


def load_latlon(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (lat, lon) as stored plus (lat, lon) in degrees for coszr."""
    with xr.open_dataset(path) as ds:
        lat = np.asarray(ds["lat"].values, dtype=np.float32)
        lon = np.asarray(ds["lon"].values, dtype=np.float32)
        units = str(ds["lat"].attrs.get("units", ""))
    lat_deg = lat.astype(np.float64)
    lon_deg = lon.astype(np.float64)
    if units.lower().startswith("rad"):
        lat_deg = np.degrees(lat_deg)
        lon_deg = np.degrees(lon_deg)
    elif not units.lower().startswith("deg"):
        raise SystemExit(f"{path}: lat units {units!r} are neither degrees nor radians")
    if np.abs(lat_deg).max() > 90.0:
        raise SystemExit(
            f"{path}: lat is {lat_deg.min():.4g}..{lat_deg.max():.4g} deg after "
            f"reading units {units!r}; the units attribute does not match the values"
        )
    return lat, lon, lat_deg, lon_deg


def load_static_array(ref_dir: str, name: str) -> np.ndarray:
    path = os.path.join(ref_dir, name + ".zarr")
    return np.asarray(zarr.open_array(path, mode="r")[:], dtype=np.float32).reshape(-1)


def load_statics(
    latlon: str, phis: str, scream_ref: str
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The native grid: phis, lat, lon, sgh30 and landfrac as stored, each (NCOL,),
    and lat and lon in degrees."""
    lat, lon, lat_deg, lon_deg = load_latlon(latlon)
    statics = {
        "phis": np.asarray(zarr.open_array(phis, mode="r")[:], np.float32),
        "lat": lat,
        "lon": lon,
        "sgh30": load_static_array(scream_ref, "sgh30"),
        "landfrac": load_static_array(scream_ref, "landfrac"),
    }
    for name, arr in statics.items():
        if arr.shape != (NCOL,):
            raise SystemExit(f"{name} shape {arr.shape}, expected {(NCOL,)}")
    return statics, lat_deg, lon_deg


def load_map(path: str, device: torch.device) -> torch.Tensor:
    """Read an ncremap map file as a (n_b, n_a) float64 CSR matrix on device."""
    with netCDF4.Dataset(path) as ds:
        weights = np.asarray(ds.variables["S"][:], dtype=np.float64)
        row = np.asarray(ds.variables["row"][:], dtype=np.int64) - 1
        col = np.asarray(ds.variables["col"][:], dtype=np.int64) - 1
        shape = (ds.dimensions["n_b"].size, ds.dimensions["n_a"].size)
    return csr_map(row, col, weights, shape, device)


def load_vert(path: str) -> tuple[dict[str, np.ndarray], float]:
    """Read float64 hybrid coefficients (hyam, hybm, hyai, hybi) and P0."""
    with netCDF4.Dataset(path) as ds:
        vert = {
            name: np.asarray(ds.variables[name][:], dtype=np.float64)
            for name in ("hyam", "hybm", "hyai", "hybi")
        }
        p0 = float(ds.variables["P0"][:]) if "P0" in ds.variables else 1.0e5
    if vert["hyam"].size != NLEV:
        raise SystemExit(f"{path} has {vert['hyam'].size} levels, expected {NLEV}")
    return vert, p0


def _check_grid(lat: np.ndarray, lon: np.ndarray, plev_hpa: np.ndarray) -> None:
    if not lat[0] > lat[-1]:
        raise SystemExit("ERA5 latitude is not north-to-south")
    if abs(float(lon[0])) > 1e-4:
        raise SystemExit(f"ERA5 longitude does not start at Greenwich, lon0={lon[0]}")
    if not np.all(np.diff(plev_hpa) > 0):
        raise SystemExit("ERA5 pressure levels must increase from top to bottom")


def check_store_layout(
    root: zarr.Group,
    names_3d: list[str],
    names_2d: list[str],
    time_units: str,
    url: str,
    leading: tuple[str, ...] = ("time",),
) -> None:
    """Stop on a store whose time epoch or dimension order the readers do not assume.
    ``leading`` are the dimensions before level / latitude (a forecast store's
    ``("time", "prediction_timedelta")``)."""
    units = str(root["time"].attrs.get("units", ""))
    if not units.startswith(time_units):
        raise SystemExit(f"{url}: time units are {units!r}, expected {time_units!r}")
    expected = {
        **{name: [*leading, "level", "latitude", "longitude"] for name in names_3d},
        **{name: [*leading, "latitude", "longitude"] for name in names_2d},
    }
    for name, dims in expected.items():
        got = list(root[name].attrs.get("_ARRAY_DIMENSIONS", []))
        if got != dims:
            raise SystemExit(f"{url}: {name} dimensions are {got}, expected {dims}")


def fetch_era5_arco(timestamp: str, era5_zarr: str, workers: int) -> PressureLevelState:
    """Read one hourly ERA5 time from the ARCO Zarr store with parallel requests."""
    root = zarr.open_group(era5_zarr, mode="r")
    hours = int(
        (np.datetime64(timestamp, "h") - np.datetime64("1900-01-01T00", "h"))
        / np.timedelta64(1, "h")
    )
    if np.datetime64(timestamp, "s") != np.datetime64(timestamp, "h"):
        raise SystemExit(f"ERA5 is hourly; {timestamp} is not on the hour")
    times = root["time"]
    idx = hours - int(times[0])
    if idx < 0 or idx >= times.shape[0] or int(times[idx]) != hours:
        raise SystemExit(f"ERA5 time {timestamp} is not in {era5_zarr}")
    lat = np.asarray(root["latitude"][:])
    lon = np.asarray(root["longitude"][:])
    plev_hpa = np.asarray(root["level"][:])
    _check_grid(lat, lon, plev_hpa)

    names = [*ATM_FIELDS.values(), *SFC_FIELDS.values()]
    check_store_layout(
        root,
        list(ATM_FIELDS.values()),
        list(SFC_FIELDS.values()),
        "hours since 1900-01-01",
        era5_zarr,
    )
    units = {name: str(root[name].attrs.get("units", "")) for name in names}
    if "Pa" not in units["vertical_velocity"] or "hPa" in units["vertical_velocity"]:
        raise SystemExit(f"vertical velocity units are {units['vertical_velocity']}")
    if units["temperature"] != "K" or units["2m_temperature"] != "K":
        raise SystemExit("ERA5 temperatures are not in K")
    with ThreadPoolExecutor(workers) as pool:
        data = dict(
            zip(
                names,
                pool.map(lambda n: np.asarray(root[n][idx], dtype=np.float32), names),
            )
        )
    return PressureLevelState(
        atm={key: data[arco] for key, arco in ATM_FIELDS.items()},
        sfc={key: data[arco] for key, arco in SFC_FIELDS.items()},
        plev_pa=plev_hpa.astype(np.float64) * 100.0,
    )


def fetch_hres_t0(timestamp: str, url: str, workers: int) -> PressureLevelState:
    """One HRES analysis time in fast_ic's ERA5 layout (north to south, increasing pressure)."""
    root = zarr.open_group(url, mode="r", zarr_format=2)
    if np.datetime64(timestamp, "s") != np.datetime64(timestamp, "h"):
        raise SystemExit(f"HRES analysis time {timestamp} is not on the hour")
    idx = _time_index(root, timestamp)
    if idx is None:
        raise SystemExit(f"HRES t0 has no {timestamp} in {url}")
    return _read_wb2(root, (idx,), ("time",), url, workers)


def fetch_hres_forecast(
    init: str, lead: int, url: str, workers: int
) -> PressureLevelState:
    """The ``lead``-hour state of the HRES forecast from ``init`` in WeatherBench2's
    ``hres`` store, as ``fetch_hres_t0`` gives an analysis."""
    root = zarr.open_group(url, mode="r", zarr_format=2)
    if np.datetime64(init, "s") != np.datetime64(init, "h"):
        raise SystemExit(f"HRES init {init} is not on the hour")
    idx = _time_index(root, init)
    if idx is None:
        raise SystemExit(f"HRES forecasts have no init {init} in {url}")
    units = str(root["prediction_timedelta"].attrs.get("units", ""))
    if units != "hours":
        raise SystemExit(f"{url}: prediction_timedelta is in {units!r}, not hours")
    k = np.flatnonzero(np.asarray(root["prediction_timedelta"][:]) == lead)
    if k.size != 1:
        raise SystemExit(f"HRES forecast {init} has no +{lead} h in {url}")
    return _read_wb2(
        root, (idx, int(k[0])), ("time", "prediction_timedelta"), url, workers
    )


def _time_index(root: zarr.Group, timestamp: str) -> int | None:
    hours = int(
        (np.datetime64(timestamp, "h") - np.datetime64("2016-01-01T00", "h"))
        / np.timedelta64(1, "h")
    )
    idx = np.flatnonzero(np.asarray(root["time"][:]) == hours)
    return int(idx[0]) if idx.size == 1 else None


def _read_wb2(
    root: zarr.Group, index: tuple, leading: tuple[str, ...], url: str, workers: int
) -> PressureLevelState:
    """``PressureLevelState`` of the WeatherBench2 fields at ``index`` along the
    ``leading`` dimensions, read with parallel requests."""
    lat = np.asarray(root["latitude"][:])
    lon = np.asarray(root["longitude"][:])
    plev_hpa = np.asarray(root["level"][:])
    if not lat[0] < lat[-1]:
        raise SystemExit("expected HRES latitude south-to-north")
    _check_grid(lat[::-1], lon, plev_hpa)
    check_store_layout(root, list(WB2_3D), list(WB2_2D), WB2_EPOCH, url, leading)
    omega_units = str(root["vertical_velocity"].attrs.get("units", ""))
    if "Pa" not in omega_units or "hPa" in omega_units:
        raise SystemExit(f"HRES vertical velocity is in {omega_units!r}, not Pa s-1")
    names = [*WB2_3D, *WB2_2D]
    with ThreadPoolExecutor(workers) as pool:
        data = dict(
            zip(
                names,
                pool.map(lambda n: np.asarray(root[n][index], dtype=np.float32), names),
            )
        )
    return wb2_state(data, plev_hpa)


def fetch_ifs_forecast(init: np.datetime64, lead: int) -> PressureLevelState:
    """The ``lead``-hour state of the HRES forecast from ``init`` in ECMWF open data,
    which earth2studio's ``IFS_FX`` reads into its cache (it needs the
    ``ecmwf-opendata`` package). ``IFS_FX`` sends the 80 requests of a lead at once
    and the bucket answers many of them with 503 "Slow Down"."""
    from earth2studio.data import IFS_FX  # loads CUDA libraries: import on use

    start = np.datetime64(init, "s").astype(datetime.datetime)
    source = IFS_FX(
        source="aws", cache=True, verbose=False, async_timeout=FETCH_TIMEOUT_S
    )
    # ecmwf-opendata waits 120 s after a 503; with hundreds of them per forecast
    # (measured 2026-12-17) that ran into earth2studio's 600 s timeout
    source.client.retry_after = RETRY_AFTER_S
    da = source(start, datetime.timedelta(hours=lead), ifs_variables())
    return ifs_state(da.isel(time=0, lead_time=0))


def fetch(
    source: str, init: np.datetime64, lead: int, valid: str, workers: int
) -> tuple[PressureLevelState, str]:
    """The state of ``source`` at ``init + lead`` (= ``valid``) and its origin."""
    if source == "hres-forecast":
        origin = f"ECMWF HRES open data init {init} +{lead} h"
        return fetch_ifs_forecast(init, lead), origin
    if source == "hres-forecast-wb2":
        state = fetch_hres_forecast(str(init), lead, WB2_HRES_FORECAST, workers)
        return state, f"ECMWF HRES {WB2_HRES_FORECAST} init {init} +{lead} h"
    if source == "hres-analysis":
        state = fetch_hres_t0(valid, WB2_HRES_T0, workers)
        return state, f"ECMWF HRES analysis {WB2_HRES_T0}"
    return fetch_era5_arco(valid, ARCO_ERA5, workers), f"ERA5 {ARCO_ERA5}"


def create_ic_store(
    out_path: str, ncol: int, timestamp: str, ic_source: str, history: str
) -> zarr.Group:
    """Create an empty one-frame IC store with the SCREAM layout and root attrs."""
    if os.path.exists(out_path):
        shutil.rmtree(out_path)
    root = zarr.open_group(out_path, mode="w", zarr_format=3)
    root.attrs["grid"] = GRID
    root.attrs["initial_time"] = timestamp
    root.attrs["level_subset"] = "128[3::4]"
    root.attrs["ic_source"] = ic_source
    root.attrs["history"] = history
    shapes = (
        [(name, (1, NLEV_SUBSET, ncol), (1, 1, ncol)) for name in VARS_3D]
        + [(name, (1, ncol), (1, ncol)) for name in VARS_2D]
        + [(name, (ncol,), (ncol,)) for name in VARS_1D]
    )
    for name, shape, chunks in shapes:
        root.create_array(
            name, shape=shape, chunks=chunks, dtype="float32", fill_value=0.0
        )
    return root


def validate_zarr(path: str, timestamp: str) -> None:
    root = zarr.open_consolidated(path)
    for name in (*VARS_3D, *VARS_2D, *VARS_1D):
        if name not in root:
            raise SystemExit(f"zarr missing {name}")
    ncol = root["phis"].shape[0]
    if tuple(root["U"].shape) != (1, NLEV_SUBSET, ncol):
        raise SystemExit(f"U.shape {root['U'].shape}")
    if tuple(root["T_2m"].shape) != (1, ncol):
        raise SystemExit(f"T_2m.shape {root['T_2m'].shape}")
    if root.attrs.get("grid") != GRID:
        raise SystemExit(f"grid attr {root.attrs.get('grid')}")
    if str(root.attrs.get("initial_time")) != timestamp:
        raise SystemExit(f"initial_time {root.attrs.get('initial_time')}")
    if not np.isfinite(np.asarray(root["U"][0, 0, :1024])).all():
        raise SystemExit("U has non-finite values")
    log("Zarr checks passed")


def _chunk_codec(array: zarr.Array) -> Zstd:
    codecs = array.metadata.codecs
    if not (
        len(codecs) == 2
        and isinstance(codecs[0], BytesCodec)
        and codecs[0].endian == Endian.little
        and isinstance(codecs[1], ZstdCodec)
    ):
        raise SystemExit(f"{array.name} codecs {codecs} are not bytes(little)+zstd")
    return Zstd(level=codecs[1].level, checksum=codecs[1].checksum)


class ChunkWriter:
    """Fill a store from ``create_ic_store`` one chunk at a time on a thread pool.

    zarr encodes these ~100 MB chunks one at a time, which takes minutes. Here
    each chunk is encoded with the codec from its array metadata (zstd releases
    the GIL) and written to the key that metadata's chunk key encoding gives.
    ``close`` consolidates the metadata and reads one chunk per array back
    through zarr.
    """

    def __init__(
        self,
        out_path: str,
        ncol: int,
        timestamp: str,
        ic_source: str,
        history: str,
        pool: ThreadPoolExecutor,
    ):
        if sys.byteorder != "little":
            raise SystemExit(
                "chunks are written in host byte order, which must be little"
            )
        self.out_path = out_path
        self.timestamp = timestamp
        self.pool = pool
        root = create_ic_store(out_path, ncol, timestamp, ic_source, history)
        self.arrays = {name: root[name] for name in root.array_keys()}
        self.codecs = {name: _chunk_codec(a) for name, a in self.arrays.items()}
        self.futures: list[Future] = []
        self.first: dict[str, np.ndarray] = {}

    def submit(self, name: str, j: int, data: torch.Tensor | np.ndarray) -> None:
        self.futures.append(self.pool.submit(self._write, name, j, data))

    def _write(self, name: str, j: int, data: torch.Tensor | np.ndarray) -> None:
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()
        data = np.ascontiguousarray(data, dtype=np.float32)
        array = self.arrays[name]
        coords = (0, j, 0) if name in VARS_3D else (0,) * array.ndim
        key = array.metadata.chunk_key_encoding.encode_chunk_key(coords)
        path = os.path.join(self.out_path, name, *key.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(self.codecs[name].encode(data))
        if j == 0:
            self.first[name] = data

    def close(self) -> None:
        for future in self.futures:
            future.result()
        # one chunk per output level for 3D arrays, one chunk for every other array
        expected = len(self.arrays) + len(VARS_3D) * (NLEV_SUBSET - 1)
        missing = set(self.arrays) - set(self.first)
        if missing or len(self.futures) != expected:
            raise SystemExit(f"incomplete store: {len(self.futures)} chunks, {missing}")
        zarr.consolidate_metadata(self.out_path)
        check = zarr.open_consolidated(self.out_path, mode="r")

        def read_back(name: str) -> None:
            got = check[name][(0, 0) if name in VARS_3D else ...]
            if not np.array_equal(np.asarray(got).ravel(), self.first[name]):
                raise SystemExit(f"{name} chunk read back from {self.out_path} differs")

        list(self.pool.map(read_back, self.arrays))
        validate_zarr(self.out_path, self.timestamp)


def lower_priority() -> None:
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)


def write_store(
    out: str,
    state: PressureLevelState,
    valid: str,
    grid: TargetGrid,
    vert: dict[str, np.ndarray],
    p0: float,
    *,
    source: str,
    history: str,
    writers: ThreadPoolExecutor,
    device: torch.device,
) -> None:
    """Write ``state`` on the columns of ``grid`` as the one-frame store ``out`` at time
    ``valid``, with the attributes of ``grid``."""
    ncol = grid.statics["phis"].size
    writer = ChunkWriter(out, ncol, valid, source, history, writers)
    if grid.attrs:  # consolidated by writer.close()
        zarr.open_group(out, mode="r+").attrs.update(grid.attrs)
    static = {
        **grid.statics,
        "coszr": compute_coszr(valid, grid.lat_deg, grid.lon_deg),
    }
    phis_dst = torch.from_numpy(grid.statics["phis"]).to(device)
    fields = chain(
        ((name, 0, torch.from_numpy(arr)) for name, arr in static.items()),
        build_ic(state, grid.remap, phis_dst, vert, p0),
    )
    for name, j, data in fields:
        writer.submit(name, j, data)
    if device.type == "cuda":
        torch.cuda.synchronize()
    writer.close()


def is_window_grid(path: str) -> bool:
    """Whether the directory ``path`` is a grid file as ``write_window_grid`` writes
    one: a Zarr group with the grid's attributes that holds its fields and nothing
    else."""
    metadata = os.path.join(path, "zarr.json")
    if not os.path.isfile(metadata):
        return False
    with open(metadata) as handle:
        attrs = json.load(handle).get("attributes", {})
    entries = set(os.listdir(path)) - {"zarr.json"}
    return all(name in attrs for name in WINDOW_ATTRS) and entries == set(GRID_FIELDS)


def check_grid_path(path: str) -> None:
    """Stop unless ``path`` is free or holds a grid file, which may be replaced: a
    mistaken ``--out`` must delete no stores."""
    if os.path.exists(path) and not is_window_grid(path):
        raise SystemExit(
            f"--out {path} exists and is not a window grid file: it is not "
            "replaced. Remove it or give another path"
        )


def write_window_grid(path: str, grid: WindowGrid, history: str) -> None:
    """Write ``grid`` as the grid file ``path``. An existing grid file is replaced;
    anything else at ``path`` is refused (``check_grid_path``)."""
    check_grid_path(path)
    if os.path.exists(path):
        shutil.rmtree(path)
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.attrs.update(grid.to_attrs())
    root.attrs["history"] = history
    for name, field in grid.fields.items():
        root.create_array(name, data=field)
    zarr.consolidate_metadata(path)


def build_grid(args: argparse.Namespace) -> None:
    check_grid_path(args.out)  # before the work, not after it
    start = time.perf_counter()
    statics, lat_deg, lon_deg = load_statics(args.latlon, args.phis, args.scream_ref)
    with xr.open_dataset(args.scrip) as ds:
        area = np.asarray(ds["grid_area"].values, dtype=np.float32)
    if area.shape != (NCOL,):
        raise SystemExit(f"{args.scrip}: grid_area has {area.size} cells, not {NCOL}")
    n_rows, n_cols = parse_window_tiles(args.window_tiles)
    try:
        grid = window_grid(
            parse_center(args.center),
            n_rows,
            n_cols,
            args.tile_size,
            statics,
            lat_deg,
            lon_deg,
            area,
            device=torch.device(args.device),
        )
    except ValueError as e:
        raise SystemExit(str(e)) from None
    write_window_grid(args.out, grid, history_entry([sys.executable, *sys.argv]))
    log(f"--center={args.center}: rotation matrix\n{grid.rotation.matrix}")
    log(
        f"wrote {args.out}: {grid.shape[0]} x {grid.shape[1]} points, "
        f"{time.perf_counter() - start:.0f} s"
    )


def build_stores(args: argparse.Namespace) -> None:
    argv = [sys.executable, *sys.argv]
    init = np.datetime64(args.init, "h")
    try:  # before any download
        if args.source == "hres-forecast":
            check_init(init)
        elif args.source == "hres-forecast-wb2":
            check_wb2_init(init)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.cache is not None:  # earth2studio reads it when it resolves its cache
        os.environ["EARTH2STUDIO_CACHE"] = args.cache
    device = torch.device(args.device)
    start = time.perf_counter()

    try:
        if args.grid is None:
            statics, lat_deg, lon_deg = load_statics(
                args.latlon, args.phis, args.scream_ref
            )
            map_matrix = load_map(args.map, device)
            if map_matrix.shape != (NCOL, NLAT * NLON):
                raise ValueError(
                    f"map shape {tuple(map_matrix.shape)} != the source grid"
                )
            remap = partial(
                remap_horizontal, map_matrix, rows_per_chunk=args.rows_per_chunk
            )
            grid = TargetGrid(statics, lat_deg, lon_deg, remap, {})
        else:
            window = load_window_grid(args.grid)
            grid = window_target(window, NLAT, NLON, device)
            log(f"--grid {args.grid}: {window.shape[0]} x {window.shape[1]} points")
    except ValueError as e:
        raise SystemExit(str(e)) from None
    vert, p0 = load_vert(args.vert)
    os.makedirs(args.out_dir, exist_ok=True)
    with ThreadPoolExecutor(args.write_workers, initializer=lower_priority) as writers:
        for lead in sorted(args.leads):
            valid = str(np.datetime64(init + np.timedelta64(lead, "h"), "s"))
            try:
                state, origin = fetch(
                    args.source, init, lead, valid, args.fetch_workers
                )
            except ValueError as e:
                raise SystemExit(str(e)) from None
            for name, field in {**state.atm, **state.sfc}.items():
                if not np.isfinite(field).all():
                    raise SystemExit(f"{origin}: {name} has non-finite values")
            out = os.path.join(
                args.out_dir, zarr_name(f"{args.tag_prefix}_f{lead:03d}")
            )
            write_store(
                out,
                state,
                valid,
                grid,
                vert,
                p0,
                source=f"{origin} via scripts/ace/build_stores.py",
                history=history_entry(argv),
                writers=writers,
                device=device,
            )
            log(f"wrote {out} (+{lead} h, valid {valid})")
    log(f"done in {time.perf_counter() - start:.0f} s")


def main() -> None:
    args = parse_args()
    if args.command == "grid":
        build_grid(args)
    else:
        build_stores(args)


if __name__ == "__main__":
    main()
