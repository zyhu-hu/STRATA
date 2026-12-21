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
"""The open-data state on a hand-built earth2studio ``IFS_FX`` array: the level order,
the surface geopotential and the grid check; the lead the fetch asks for."""

import datetime
import sys
import types

import numpy as np
import pytest
import xarray as xr

from screamcast.initial_conditions import hres_opendata
from scripts.ace import build_stores

LAT = np.linspace(90.0, -90.0, hres_opendata.NLAT)
LON = np.arange(hres_opendata.NLON) * 0.25


def _array(values: dict[str, float], lat=LAT) -> xr.DataArray:
    """Each variable constant over the grid (a broadcast view), in the order of
    ``values``."""
    names = list(values)
    data = np.array([values[n] for n in names])[:, None, None]
    return xr.DataArray(
        np.broadcast_to(data, (len(names), lat.size, LON.size)),
        dims=("variable", "lat", "lon"),
        coords={"variable": names, "lat": lat, "lon": LON},
    )


def test_ifs_variables_are_the_levels_then_the_surface():
    names = hres_opendata.ifs_variables()
    assert names[:3] == ["t50", "t100", "t150"] and names[-2:] == ["sp", "t2m"]
    assert len(names) == 6 * 13 + 2


def test_levels_come_out_in_increasing_pressure():
    # each value is 1000 * (field number) + level in hPa; the array lists the
    # surface first, the fields backwards and each field's levels bottom-up
    levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
    values = {"t2m": 1.0, "sp": 1e5}
    values |= {
        f"{p}{lev}": 1000.0 * "tquvwz".index(p) + lev
        for p in "zwvuqt"
        for lev in levels[::-1]
    }
    state = hres_opendata.ifs_state(_array(values))
    for k, key in enumerate(("T_mid", "qv", "U", "V", "omega")):
        assert state.atm[key].dtype == np.float32
        np.testing.assert_array_equal(
            state.atm[key][:, 7, 9], 1000.0 * k + np.array(levels)
        )
    np.testing.assert_array_equal(state.plev_pa, np.array(levels) * 100.0)


def test_phis_at_a_pressure_level_is_that_level_height_times_g0():
    """With sp exactly 850 hPa, phis is ECMWF's 850 hPa geopotential, gh * G0."""
    gh = {lev: 16000.0 - 15.0 * lev for lev in hres_opendata.PLEV_HPA}
    values = {
        f"z{lev}": gh[lev] * 9.81 for lev in hres_opendata.PLEV_HPA
    }  # earth2studio's z
    values |= {f"{p}{lev}": 280.0 for p in "tquvw" for lev in hres_opendata.PLEV_HPA}
    state = hres_opendata.ifs_state(_array(values | {"sp": 85000.0, "t2m": 290.0}))
    np.testing.assert_allclose(state.sfc["phis"], gh[850] * 9.80665, rtol=1e-6)


def test_south_to_north_latitude_is_refused():
    values = {name: 1.0 for name in hres_opendata.ifs_variables()}
    with pytest.raises(ValueError, match="not 90 N 0 E"):
        hres_opendata.ifs_state(_array(values, lat=LAT[::-1]))


def test_fetch_asks_earth2studio_for_the_requested_lead(monkeypatch):
    """A stand-in ``earth2studio.data.IFS_FX`` records the time and lead it is asked
    for; ``ifs_state`` is not run."""
    calls = []

    class IFS_FX:
        def __init__(self, **kwargs):
            self.client = types.SimpleNamespace()

        def __call__(self, time, lead_time, variables):
            calls.append((time, lead_time))
            return xr.DataArray(np.zeros((1, 1)), dims=("time", "lead_time"))

    data = types.ModuleType("earth2studio.data")
    data.IFS_FX = IFS_FX
    monkeypatch.setitem(sys.modules, "earth2studio", types.ModuleType("earth2studio"))
    monkeypatch.setitem(sys.modules, "earth2studio.data", data)
    monkeypatch.setattr(build_stores, "ifs_state", lambda da: da)
    build_stores.fetch_ifs_forecast(np.datetime64("2024-03-06T12"), 18)
    assert calls == [(datetime.datetime(2024, 3, 6, 12), datetime.timedelta(hours=18))]
