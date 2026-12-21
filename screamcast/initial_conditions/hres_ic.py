#!/usr/bin/env python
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
"""ECMWF HRES states from WeatherBench2 in fast_ic's layout, for fast_ic's HICCUP steps.

WeatherBench2's ``hres_t0`` store holds the HRES 0-h forecast every 6 h from 2016 to 2022 on the
same 0.25 deg 721x1440 grid as ARCO ERA5, but south-to-north and on 13 pressure levels
(50-1000 hPa). After flipping latitude (``wb2_state``) the ERA5 ``fv2fv_flx`` map applies
unchanged and ``fast_ic.build_ic`` runs the HICCUP steps exactly as for ERA5.

The store has no surface geopotential, which HICCUP's ps adjustment needs. It is taken from the
HRES geopotential profile at the HRES surface pressure: log-pressure interpolation between the
bracketing levels (ECMWF fills levels below the ground by extrapolation), and below 1000 hPa the
hypsometric equation with the 1000 hPa temperature. It is therefore consistent with the ps it
adjusts.

WeatherBench2's ``hres`` store holds the HRES forecasts themselves: the 00 and 12 UTC runs
from 2016-01-01 to 2023-01-10 12 UTC, every 6 h to +240 h, on the same grid and levels.
Lead 0 of a forecast is its ``hres_t0`` time. ``scripts/ace/build_stores.py`` reads both
stores (``--source hres-analysis`` and ``--source hres-forecast-wb2``).
WeatherBench2's HRES data are ECMWF's, under CC BY 4.0: credit ECMWF when you use them, as
the README's License section says.

Every output field is HRES. Above HRES's 50 hPa top HICCUP holds the 50 hPa values up to the
model top, so the five output levels above 50 hPa (L128 3-19) are not physical (PotentialTemperature
far too cold at the top). STRATA reads L128 ``[3::4][8:]`` (levels 35-127, from 100 hPa down) and
never sees them; anything that reads all 32 output levels must not use these ICs.
"""
from __future__ import annotations

import numpy as np

from screamcast.initial_conditions.fast_ic import RD, PressureLevelState

# the inits and leads of WeatherBench2's ``hres`` store (read from it on 2026-11-24)
WB2_FIRST_INIT = np.datetime64("2016-01-01T00", "h")
WB2_LAST_INIT = np.datetime64("2023-01-10T12", "h")
WB2_LEADS = frozenset(range(0, 241, 6))
# PressureLevelState key -> WeatherBench2 variable
HRES_ATM = {
    "T_mid": "temperature",
    "qv": "specific_humidity",
    "U": "u_component_of_wind",
    "V": "v_component_of_wind",
    "omega": "vertical_velocity",
}
# the variables ``wb2_state`` takes: on levels, then at the surface
WB2_3D = (*HRES_ATM.values(), "geopotential")
WB2_2D = ("surface_pressure", "2m_temperature")


def surface_geopotential(
    z: np.ndarray, t_bottom: np.ndarray, plev_pa: np.ndarray, ps: np.ndarray
) -> np.ndarray:
    """Geopotential (m2 s-2) at ``ps`` from the profile ``z`` (nlev, ...) on increasing ``plev_pa``."""
    log_p = np.log(plev_pa)
    log_ps = np.log(ps.astype(np.float64))
    i1 = np.clip(np.searchsorted(log_p, log_ps), 1, log_p.size - 1)
    i0 = i1 - 1
    z0 = np.take_along_axis(z, i0[None], 0)[0].astype(np.float64)
    z1 = np.take_along_axis(z, i1[None], 0)[0].astype(np.float64)
    w = (log_ps - log_p[i0]) / (log_p[i1] - log_p[i0])
    inside = z0 + w * (z1 - z0)
    below = z[-1].astype(np.float64) - RD * t_bottom.astype(np.float64) * (
        log_ps - log_p[-1]
    )
    return np.where(log_ps > log_p[-1], below, inside).astype(np.float32)


def check_wb2_init(init: np.datetime64) -> None:
    """Raise ``ValueError`` unless WeatherBench2's ``hres`` store holds forecast
    ``init``."""
    init = np.datetime64(init, "h")
    hour = int(np.datetime_as_string(init, unit="h")[11:13])
    if hour not in (0, 12) or not WB2_FIRST_INIT <= init <= WB2_LAST_INIT:
        raise ValueError(
            f"HRES init {init}: WeatherBench2 holds the 00 and 12 UTC forecasts from "
            f"{WB2_FIRST_INIT} to {WB2_LAST_INIT}"
        )


def wb2_state(data: dict[str, np.ndarray], plev_hpa: np.ndarray) -> PressureLevelState:
    """One time of the WeatherBench2 HRES fields in fast_ic's ERA5 layout.

    ``data`` holds ``WB2_3D`` as (nlev, nlat, nlon) and ``WB2_2D`` as (nlat, nlon),
    float32, south to north, on the increasing pressures ``plev_hpa``. The fields
    come out north to south, with the surface geopotential from the profile
    (``surface_geopotential``)."""
    # south-to-north -> north-to-south, like ARCO ERA5
    flip = {n: np.ascontiguousarray(a[..., ::-1, :]) for n, a in data.items()}
    plev_pa = plev_hpa.astype(np.float64) * 100.0
    ps = flip["surface_pressure"]
    phis = surface_geopotential(
        flip["geopotential"], flip["temperature"][-1], plev_pa, ps
    )
    return PressureLevelState(
        atm={key: flip[name] for key, name in HRES_ATM.items()},
        sfc={"ps": ps, "phis": phis, "T_2m": flip["2m_temperature"]},
        plev_pa=plev_pa,
    )
