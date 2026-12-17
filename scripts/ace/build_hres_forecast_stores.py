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
"""SCREAM ne1024pg2 states from an ECMWF HRES forecast, one store per lead.

Each lead of the HRES forecast started at ``--init`` goes through the same steps as
``fast_ic`` and ``hres_ic`` (``fast_ic.build_ic``) into
``<out-dir>/scream_hiccup_ne1024pg2_<tag-prefix>_f<LLL>.zarr``, whose ``initial_time``
is the valid time ``init + lead``. Lead 0 is the HRES analysis, so its store is also an
initial condition (``--ic-store``). The stores of all leads are the drivers of an
anchored regional window or of a replay (``--driver-stores``, see
``docs/regional_window.md`` and ``docs/replay.md``)::

    python scripts/ace/build_hres_forecast_stores.py \\
        --init 2025-08-15T12 --leads 0 6 12 18 24 --tag-prefix erin \\
        --out-dir DIR --cache GRIB_CACHE --map MAP --phis PHIS --latlon LATLON \\
        --scream-ref DIR --vert L128

With ``--center=LAT,LON`` in place of ``--map`` the stores are on the rotated grid of a
regional window (``screamcast.rotation``): the native grid turned so that the centre of
its face 3 lies on (LAT, LON), north still north there. ``lat``/``lon`` are the true
positions of the rotated points (``--latlon`` rotated), the HRES fields are interpolated
bilinearly from the 0.25 deg grid (no map file), ``phis``, ``sgh30`` and ``landfrac`` are
the native arrays at the nearest native point, and ``coszr`` is computed at the true
positions. The store attributes ``rotation_center`` and ``rotation_matrix`` record the
rotation; ``run_screamcast_nudged.py --region-tiles`` reads it from the stores::

    python scripts/ace/build_hres_forecast_stores.py \\
        --init 2024-10-02T12 --leads 0 6 12 18 24 --tag-prefix kirk \\
        --center=19.1417,-45.0 --out-dir DIR --cache GRIB_CACHE --phis PHIS \\
        --latlon LATLON --scream-ref DIR --vert L128

The forecast comes from ECMWF open data (``--archive opendata``, the default: 00 and
12 UTC runs from 2024-03-05 12 UTC, every 3 h to +144 h then every 6 h to +240 h) or
from WeatherBench2's ``hres`` store (``--archive wb2``: 00 and 12 UTC runs from 2016 to
2023-01-10 12 UTC, every 6 h to +240 h, no ``--cache``; see ``hres_ic``). Both are
ECMWF data under CC BY 4.0: credit ECMWF when you use them, as the README's License
section says.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
import zarr

from screamcast.history import history_entry
from screamcast.initial_conditions.fast_ic import (
    ChunkWriter,
    _lower_priority,
    build_ic,
    load_map,
    load_vert,
    log,
    remap_horizontal,
)
from screamcast.initial_conditions.hres_ic import (
    WB2_HRES_FORECAST,
    WB2_LEADS,
    check_wb2_init,
    fetch_hres_forecast,
)
from screamcast.initial_conditions.hres_opendata import (
    OPENDATA_ROOT,
    check_init,
    fetch_opendata,
    hres_state,
    opendata_name,
    read_opendata,
)
from screamcast.initial_conditions.ic_store import (
    compute_coszr,
    load_latlon,
    load_static_array,
)
from screamcast.initial_conditions.layout import NCOL, zarr_name
from screamcast.rotation import (
    bilinear_remap,
    load_rotated_latlon,
    nearest_values,
    parse_center,
    rotation_attrs,
    window_rotation,
)

HRES_NLAT, HRES_NLON = 721, 1440  # the 0.25 deg grid both archives give


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--init", required=True, help="forecast start, YYYY-MM-DDTHH (UTC)")
    p.add_argument("--leads", required=True, nargs="+", type=int, help="hours")
    p.add_argument("--tag-prefix", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--archive",
        choices=("opendata", "wb2"),
        default="opendata",
        help="ECMWF open data (from 2024-03-05 12 UTC) or WeatherBench2 (2016-2022)",
    )
    p.add_argument("--cache", help="--archive opendata: directory for the GRIB files")
    p.add_argument("--opendata-root", default=OPENDATA_ROOT)
    p.add_argument("--wb2-zarr", default=WB2_HRES_FORECAST)
    p.add_argument("--fetch-workers", type=int, default=8)
    grid = p.add_mutually_exclusive_group(required=True)
    grid.add_argument(
        "--map", help="ERA5 721x1440 -> ne1024pg2 map (stores on the native grid)"
    )
    grid.add_argument(
        "--center",
        metavar="LAT,LON",
        help="stores on the grid rotated to put face 3's centre at LAT,LON (degrees), "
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
    p.add_argument("--device", default="cuda", help="cuda, or cpu (slower)")
    p.add_argument("--write-workers", type=int, default=os.cpu_count())
    p.add_argument("--rows-per-chunk", type=int, default=8 * 1024 * 1024)
    args = p.parse_args()
    if any(lead < 0 for lead in args.leads) or len(set(args.leads)) != len(args.leads):
        p.error("--leads must be distinct and non-negative")
    if args.archive == "opendata" and args.cache is None:
        p.error("--archive opendata needs --cache")
    if args.archive == "wb2" and any(lead not in WB2_LEADS for lead in args.leads):
        p.error("WeatherBench2 has leads 0 to 240 h every 6 h")
    if args.center is not None:
        try:
            lat0, _ = parse_center(args.center)
        except ValueError as e:
            p.error(f"--center: {e}")
        if abs(lat0) > 90.0:
            p.error(f"--center latitude {lat0} is outside [-90, 90]")
    return args


def main() -> None:
    args = parse_args()
    argv = [sys.executable, *sys.argv]
    init = np.datetime64(args.init, "h")
    try:  # before any download
        if args.archive == "opendata":
            check_init(init)
        else:
            check_wb2_init(init)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    device = torch.device(args.device)
    start = time.perf_counter()

    lat, lon, lat_deg, lon_deg = load_latlon(args.latlon)
    statics = {
        "phis": np.asarray(zarr.open_array(args.phis, mode="r")[:], np.float32),
        "lat": lat,
        "lon": lon,
        "sgh30": load_static_array(args.scream_ref, "sgh30"),
        "landfrac": load_static_array(args.scream_ref, "landfrac"),
    }
    for name, arr in statics.items():
        if arr.shape != (NCOL,):
            raise SystemExit(f"{name} shape {arr.shape}, expected {(NCOL,)}")
    rotation = {}
    if args.center is None:
        map_matrix = load_map(args.map, device)
        if map_matrix.shape != (NCOL, HRES_NLAT * HRES_NLON):
            raise SystemExit(f"map shape {tuple(map_matrix.shape)} != the HRES grid")
        remap = partial(
            remap_horizontal, map_matrix, rows_per_chunk=args.rows_per_chunk
        )
    else:
        center = parse_center(args.center)
        matrix = window_rotation(lat_deg, lon_deg, *center)
        rotation = rotation_attrs(center, matrix)
        log(f"--center={args.center}: rotation matrix\n{matrix}")
        native_lat_deg, native_lon_deg = lat_deg, lon_deg
        lat, lon, lat_deg, lon_deg = load_rotated_latlon(args.latlon, matrix)
        statics.update(
            nearest_values(
                native_lat_deg,
                native_lon_deg,
                lat_deg,
                lon_deg,
                {name: statics[name] for name in ("phis", "sgh30", "landfrac")},
                device,
            ),
            lat=lat,
            lon=lon,
        )
        remap = bilinear_remap(lat_deg, lon_deg, HRES_NLAT, HRES_NLON, device)
    phis_dst = torch.from_numpy(statics["phis"]).to(device)
    vert, p0 = load_vert(args.vert)
    os.makedirs(args.out_dir, exist_ok=True)
    with ThreadPoolExecutor(args.write_workers, initializer=_lower_priority) as writers:
        for lead in sorted(args.leads):
            if args.archive == "opendata":
                path = fetch_opendata(init, lead, args.cache, args.opendata_root)
                state = hres_state(read_opendata(path, init, lead))
                origin = f"{args.opendata_root}/{opendata_name(init, lead)}"
            else:
                state = fetch_hres_forecast(
                    str(init), lead, args.wb2_zarr, args.fetch_workers
                )
                origin = f"{args.wb2_zarr} init {init} +{lead} h"
            valid = str(np.datetime64(init + np.timedelta64(lead, "h"), "s"))
            out = os.path.join(
                args.out_dir, zarr_name(f"{args.tag_prefix}_f{lead:03d}")
            )
            writer = ChunkWriter(
                out,
                NCOL,
                valid,
                f"ECMWF HRES {origin} via scripts/ace/build_hres_forecast_stores.py",
                history_entry(argv),
                writers,
            )
            if rotation:  # consolidated by writer.close()
                zarr.open_group(out, mode="r+").attrs.update(rotation)
            for name, arr in (
                *statics.items(),
                ("coszr", compute_coszr(valid, lat_deg, lon_deg)),
            ):
                writer.submit(name, 0, arr)
            build_ic(state, remap, phis_dst, vert, p0, writer.submit)
            if device.type == "cuda":
                torch.cuda.synchronize()
            writer.close()
            log(f"wrote {out} (+{lead} h, valid {valid})")
    log(f"done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
