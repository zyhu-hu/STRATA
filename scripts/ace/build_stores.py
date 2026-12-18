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
"""SCREAM ne1024pg2 states at ``--init`` + each lead, one store per lead.

The state at the valid time ``init + lead`` comes from ``--source``:

- ``hres-forecast`` (default): the ``lead``-hour step of the ECMWF HRES forecast from
  ``--init`` in ECMWF open data, 00 and 12 UTC runs from 2024-03-05 12 UTC, every 3 h
  to +144 h then every 6 h to +240 h (``hres_opendata``);
- ``hres-forecast-wb2``: the same from WeatherBench2's ``hres`` store, 00 and 12 UTC
  runs from 2016 to 2023-01-10 12 UTC, every 6 h to +240 h (``hres_ic``);
- ``hres-analysis``: the HRES analysis at the valid time, WeatherBench2's ``hres_t0``
  (every 6 h, 2016-2022);
- ``era5``: ERA5 at the valid time from ARCO ERA5 (any hour it holds; ``fast_ic``).

Each state goes through the steps of ``fast_ic`` and ``hres_ic``
(``fast_ic.build_ic``) into ``<out-dir>/scream_hiccup_ne1024pg2_<tag-prefix>_f<LLL>.zarr``,
whose ``initial_time`` is the valid time. The lead-0 store is an initial condition
(``--ic-store``); the stores of all leads are the drivers of a regional window
or of a replay (``--driver-stores``, see ``docs/window.md`` and
``docs/replay.md``). All four sources are on the 0.25 deg 721x1440 grid, north to south
from Greenwich::

    python scripts/ace/build_stores.py \\
        --init 2025-08-15T12 --leads 0 6 12 18 24 --tag-prefix erin \\
        --out-dir DIR --map MAP --phis PHIS --latlon LATLON \\
        --scream-ref DIR --vert L128

With ``--center=LAT,LON`` in place of ``--map`` the stores are on the rotated grid of a
regional window (``screamcast.grid_rotation``): the native grid turned so that the center of
its face 3 lies on (LAT, LON), north still north there. ``lat``/``lon`` are the true
positions of the rotated points (``--latlon`` rotated), the fields are interpolated
bilinearly from the 0.25 deg grid (no map file), ``phis``, ``sgh30`` and ``landfrac`` are
the native arrays at the nearest native point, and ``coszr`` is computed at the true
positions. The store attributes ``rotation_center`` and ``rotation_matrix`` record the
rotation; ``run_screamcast_nudged.py --window-tiles`` reads it from the stores::

    python scripts/ace/build_stores.py \\
        --init 2024-10-02T12 --leads 0 6 12 18 24 --tag-prefix kirk \\
        --center=19.1417,-45.0 --out-dir DIR --phis PHIS \\
        --latlon LATLON --scream-ref DIR --vert L128

With ``--window-tiles N,M`` (and the runner's ``--tile-size``) the stores are
window-only: NaN outside the window and its boundary tiles but in ``lat`` and ``lon``,
the box in the attribute ``valid_box`` (``docs/window.md``).

``--cache DIR`` sets ``EARTH2STUDIO_CACHE``, where earth2studio keeps the open-data
files (by default under the home directory). The HRES data are ECMWF's and ERA5 is
Copernicus's, under CC BY 4.0: credit them when you use them, as the README's License
section says.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from screamcast.history import history_entry
from screamcast.initial_conditions.fast_ic import (
    ARCO_ERA5,
    PressureLevelState,
    fetch_era5_arco,
    load_vert,
    log,
    lower_priority,
)
from screamcast.initial_conditions.hres_ic import (
    WB2_HRES_FORECAST,
    WB2_HRES_T0,
    WB2_LEADS,
    check_wb2_init,
    fetch_hres_forecast,
    fetch_hres_t0,
)
from screamcast.initial_conditions.hres_opendata import check_init, fetch_ifs_forecast
from screamcast.initial_conditions.layout import zarr_name
from screamcast.initial_conditions.target_grid import (
    native_grid,
    rotated_grid,
    write_store,
)
from screamcast.window_topology import centered_outer_box

NLAT, NLON = 721, 1440  # the 0.25 deg grid of every source
FACE_SIZE = 2048  # pixels per side of an ne1024pg2 face
SOURCES = ("hres-forecast", "hres-forecast-wb2", "hres-analysis", "era5")


def parse_center(text: str) -> tuple[float, float]:
    """``"LAT,LON"`` (degrees) -> ``(lat, lon)``."""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"need LAT,LON, got {text!r}")
    lat0, lon0 = (float(v) for v in parts)
    return lat0, lon0


def parse_window_tiles(text: str) -> tuple[int, int]:
    """``"N,M"`` -> ``(N, M)``, as ``run_screamcast_nudged.py --window-tiles``."""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"--window-tiles needs N,M, got {text!r}")
    n_rows, n_cols = (int(v) for v in parts)
    return n_rows, n_cols


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
        "--map", help="ERA5 721x1440 -> ne1024pg2 map (stores on the native grid)"
    )
    grid.add_argument(
        "--center",
        metavar="LAT,LON",
        help="stores on the grid rotated to put face 3's center at LAT,LON (degrees), "
        "interpolated bilinearly instead of with a map; a negative LAT needs the '=' "
        "form: "
        "--center=-20,150",
    )
    p.add_argument("--phis", required=True, help="SCREAM phis Zarr array (native)")
    p.add_argument(
        "--latlon", required=True, help="NetCDF with lat/lon on ncol (native)"
    )
    p.add_argument(
        "--scream-ref", required=True, help="dir with sgh30.zarr and landfrac.zarr"
    )
    p.add_argument(
        "--vert",
        required=True,
        help="L128 hybrid coefficients (E3SM vert_coord_E3SM_L128.nc)",
    )
    p.add_argument(
        "--cache", help="earth2studio's cache directory (sets EARTH2STUDIO_CACHE)"
    )
    p.add_argument(
        "--window-tiles",
        metavar="N,M",
        help="window-only stores: keep only the columns that run_screamcast_nudged.py "
        "--window-tiles N,M reads (the window and its boundary tiles), NaN elsewhere "
        "but in lat and lon; attribute valid_box",
    )
    p.add_argument("--tile-size", type=int, default=512, help="as the runner's")
    p.add_argument("--device", default="cuda", help="cuda, or cpu (slower)")
    p.add_argument("--fetch-workers", type=int, default=8)
    p.add_argument("--write-workers", type=int, default=os.cpu_count())
    p.add_argument("--rows-per-chunk", type=int, default=8 * 1024 * 1024)
    args = p.parse_args()
    if any(lead < 0 for lead in args.leads) or len(set(args.leads)) != len(args.leads):
        p.error("--leads must be distinct and non-negative")
    if args.source == "hres-forecast-wb2" and any(
        lead not in WB2_LEADS for lead in args.leads
    ):
        p.error("WeatherBench2 has leads 0 to 240 h every 6 h")
    if args.tile_size < 1 or FACE_SIZE % args.tile_size:
        p.error(f"--tile-size {args.tile_size} does not divide a face of {FACE_SIZE}")
    if args.center is not None:
        try:
            lat0, _ = parse_center(args.center)
        except ValueError as e:
            p.error(f"--center: {e}")
        if abs(lat0) > 90.0:
            p.error(f"--center latitude {lat0} is outside [-90, 90]")
    return args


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


def main() -> None:
    args = parse_args()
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

    files = {"latlon": args.latlon, "phis": args.phis, "scream_ref": args.scream_ref}
    valid_box = None
    try:
        if args.window_tiles is not None:
            n_rows, n_cols = parse_window_tiles(args.window_tiles)
            valid_box = list(
                centered_outer_box(
                    n_rows, n_cols, tile_size=args.tile_size, face_size=FACE_SIZE
                )
            )
            log(f"--window-tiles {args.window_tiles}: valid_box {valid_box}")
        if args.center is None:
            grid = native_grid(
                args.map,
                **files,
                device=device,
                n_src=NLAT * NLON,
                rows_per_chunk=args.rows_per_chunk,
                valid_box=valid_box,
            )
        else:
            center = parse_center(args.center)
            grid = rotated_grid(
                center,
                **files,
                device=device,
                nlat=NLAT,
                nlon=NLON,
                valid_box=valid_box,
            )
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


if __name__ == "__main__":
    main()
