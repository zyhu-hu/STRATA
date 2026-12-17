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
"""ECMWF HRES forecasts from ECMWF open data, in fast_ic's ERA5 layout.

ECMWF open data (the ``ecmwf-forecasts`` bucket on AWS) holds the HRES ``oper``
forecasts (00 and 12 UTC) on a 0.25 deg 721x1440 grid with t, q, u, v, w and z on the 13
pressure levels 50-1000 hPa (``PLEV_HPA``) and sp and 2t at the surface. The first
forecast with all of these is 2024-03-05 12 UTC (``FIRST_INIT``): the files from
2024-02-29 lack four pressure levels and w. earth2studio's ``IFS_FX`` reads them (it
needs the ``ecmwf-opendata`` package) into its cache, ``EARTH2STUDIO_CACHE``. It sends
the 80 requests of a lead at once and the bucket answers many of them with 503 "Slow
Down"; ``fetch_ifs_forecast`` shortens ecmwf-opendata's wait before a retry.

``ifs_state`` builds what ``hres_ic.fetch_hres_t0`` builds from WeatherBench2: the
geopotential is ECMWF's ``gh * G0`` (earth2studio gives ``gh * E2S_GRAVITY``) and the
surface geopotential comes from that profile at sp (``hres_ic.surface_geopotential``),
so ``fast_ic.build_ic`` runs unchanged. Lead 0 of a forecast is the HRES analysis.
"""
from __future__ import annotations

import datetime

import numpy as np
import xarray as xr

from screamcast.initial_conditions.fast_ic import PressureLevelState
from screamcast.initial_conditions.hres_ic import surface_geopotential

FIRST_INIT = np.datetime64("2024-03-05T12", "h")  # checked 2026-11-19
G0 = 9.80665  # WMO standard gravity, ECMWF's gh = z / G0
E2S_GRAVITY = 9.81  # earth2studio's IFS lexicon returns z = gh * 9.81
PLEV_HPA = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
NLAT, NLON = 721, 1440
RETRY_AFTER_S = 2  # wait before a request the bucket refused is sent again
FETCH_TIMEOUT_S = 3600  # earth2studio's limit for one lead
HRES_ATM = {"T_mid": "t", "qv": "q", "U": "u", "V": "v", "omega": "w"}


def check_init(init: np.datetime64) -> None:
    """Raise ``ValueError`` unless open data holds every field of forecast ``init``."""
    init = np.datetime64(init, "h")
    hour = int(np.datetime_as_string(init, unit="h")[11:13])
    if hour not in (0, 12):
        raise ValueError(
            f"HRES init {init}: open data holds the 00 and 12 UTC forecasts (oper) only"
        )
    if init < FIRST_INIT:
        raise ValueError(
            f"HRES init {init}: the open-data files are complete from {FIRST_INIT} on "
            "(forecasts from 2016 to 2022 are in WeatherBench2: "
            "build_stores.py --source hres-forecast-wb2)"
        )


def ifs_variables() -> list[str]:
    """The earth2studio variables ``ifs_state`` reads."""
    return [f"{p}{int(lev)}" for p in "tquvwz" for lev in PLEV_HPA] + ["sp", "t2m"]


def ifs_state(da: xr.DataArray) -> PressureLevelState:
    """One time and lead of ``IFS_FX`` (dims variable, lat, lon; north to south from
    Greenwich) as the ``PressureLevelState`` that ``fast_ic.build_ic`` takes."""
    lat, lon = da["lat"].values, da["lon"].values
    if da.dims != ("variable", "lat", "lon") or (lat.size, lon.size) != (NLAT, NLON):
        raise ValueError(f"IFS grid is {dict(da.sizes)}, expected {NLAT}x{NLON}")
    if not lat[0] > lat[-1] or lon[0] != 0.0:
        raise ValueError(f"IFS grid starts at {lat[0]} N {lon[0]} E, not 90 N 0 E")

    def levels(p: str) -> np.ndarray:
        return da.sel(variable=[f"{p}{int(lev)}" for lev in PLEV_HPA]).values

    plev_pa = PLEV_HPA.astype(np.float64) * 100.0
    fields = {p: levels(p).astype(np.float32) for p in HRES_ATM.values()}
    geopotential = (levels("z") * (G0 / E2S_GRAVITY)).astype(np.float32)
    sp = da.sel(variable="sp").values.astype(np.float32)
    phis = surface_geopotential(geopotential, fields["t"][-1], plev_pa, sp)
    return PressureLevelState(
        atm={key: fields[p] for key, p in HRES_ATM.items()},
        sfc={
            "ps": sp,
            "phis": phis,
            "T_2m": da.sel(variable="t2m").values.astype(np.float32),
        },
        plev_pa=plev_pa,
    )


def fetch_ifs_forecast(init: np.datetime64, lead: int) -> PressureLevelState:
    """The ``lead``-hour state of the HRES forecast from ``init``."""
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
