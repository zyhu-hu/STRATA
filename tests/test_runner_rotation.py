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
"""``run_screamcast_nudged.py`` on a rotated grid: which stores a run accepts, and the
padded grid's true positions."""

import importlib.util
import os
from argparse import Namespace
from pathlib import Path
from unittest import mock

import netCDF4
import numpy as np
import pytest
import zarr

from screamcast.rotation import center_rotation, rotation_attrs


@pytest.fixture(scope="module")
def runner():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "ace"
        / "run_screamcast_nudged.py"
    )
    spec = importlib.util.spec_from_file_location("run_screamcast_nudged", path)
    module = importlib.util.module_from_spec(spec)
    # the script loads a .env at import; keep it out of the other tests' environment
    with mock.patch.dict(os.environ):
        spec.loader.exec_module(module)
    return module


def _xyz(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


KIRK = (19.1417, -45.0)
IOTA = (13.5, -82.0)


def _store(tmp_path, name, center=None) -> str:
    """An empty consolidated store with the attributes of one on the grid rotated to
    ``center`` (``None``: native)."""
    path = str(tmp_path / f"{name}.zarr")
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.attrs["grid"] = "ne1024pg2"
    if center is not None:
        root.attrs.update(
            rotation_attrs(center, center_rotation(_xyz(0.0, -90.0), *center))
        )
    zarr.consolidate_metadata(path)
    return path


def _args(ic, drivers, region_tiles="4,4"):
    return Namespace(ic_store=ic, driver_stores=drivers, region_tiles=region_tiles)


def test_stores_on_one_grid_give_its_rotation(runner, tmp_path):
    ic = _store(tmp_path, "ic", KIRK)
    drivers = [_store(tmp_path, f"d{h}", KIRK) for h in (0, 6)]
    rotation = runner.grid_rotation(_args(ic, drivers))
    assert rotation["rotation_center"] == list(KIRK)
    native = [_store(tmp_path, f"n{h}") for h in (0, 6)]
    assert runner.grid_rotation(_args(native[0], native)) == {}
    assert runner.grid_rotation(_args(None, None, region_tiles=None)) == {}


@pytest.mark.parametrize(
    "ic_center, driver_center", [(KIRK, IOTA), (KIRK, None), (None, KIRK)]
)
def test_a_driver_on_another_grid_is_refused(
    runner, tmp_path, ic_center, driver_center
):
    ic = _store(tmp_path, "ic", ic_center)
    drivers = [_store(tmp_path, "d0", ic_center), _store(tmp_path, "d6", driver_center)]
    with pytest.raises(ValueError, match="d6.zarr is on another grid"):
        runner.grid_rotation(_args(ic, drivers))


def test_a_rotated_store_needs_region_tiles(runner, tmp_path):
    ic = _store(tmp_path, "ic", KIRK)
    with pytest.raises(ValueError, match="needs --region-tiles"):
        runner.grid_rotation(_args(ic, [ic], region_tiles=None))


def test_the_rotated_padded_grid_holds_the_true_positions(runner, tmp_path):
    rng = np.random.default_rng(0)
    lat = np.degrees(np.arcsin(rng.uniform(-0.99, 0.99, 64)))
    lon = rng.uniform(0.5, 359.5, 64)
    path = str(tmp_path / "scrip.nc")
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("grid_size", lat.size)
        for name, values in (("grid_center_lat", lat), ("grid_center_lon", lon)):
            var = ds.createVariable(name, "f8", ("grid_size",))
            var[:] = values
            var.units = "degrees"
    native = runner.load_scrip_lonlat(path)
    same = runner.load_rotated_scrip_lonlat(path, np.eye(3))
    for name in ("lat", "lon"):
        np.testing.assert_array_equal(same[name], native[name])
    R = center_rotation(_xyz(0.0, -90.0), *KIRK)
    got = runner.load_rotated_scrip_lonlat(path, R)
    assert got["lat"].dtype == np.float32
    np.testing.assert_allclose(
        _xyz(got["lat"].astype(float), got["lon"].astype(float)),
        _xyz(lat, lon) @ R.T,
        atol=1e-6,
    )
