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
"""``screamcast.rotation``: the window rotation and the rotated SCRIP grid, against
closed forms written here (unit vectors and local north from lat/lon); none of them
reuses the module's own helpers.
"""

import netCDF4
import numpy as np
import pytest

from screamcast.rotation import GridRotation, center_rotation, rotated_scrip_lonlat

CENTERS = [(19.1417, -45.0), (-35.0, 150.0), (60.0, 179.5), (0.0, -90.0), (84.0, 10.0)]


def _xyz(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


def _north(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.array(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
    )


# face centers: face 3 of ne1024pg2 sits on (0, -90); also one slightly off, as the mean
# of a real face's points may be
FACE_CENTERS = [(0.0, -90.0), (0.31, -89.6)]


@pytest.mark.parametrize("native", FACE_CENTERS)
@pytest.mark.parametrize("lat0, lon0", CENTERS)
def test_the_rotation_is_proper_and_puts_the_center_there_with_north_up(
    native, lat0, lon0
):
    center = _xyz(*native)
    R = center_rotation(center, lat0, lon0)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(R @ center, _xyz(lat0, lon0), atol=1e-12)
    # the local north at the face center goes to the local north at (lat0, lon0)
    np.testing.assert_allclose(R @ _north(*native), _north(lat0, lon0), atol=1e-12)


KIRK = (19.1417, -45.0)


def test_the_rotated_scrip_grid_holds_the_true_positions(tmp_path):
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
    R = center_rotation(_xyz(0.0, -90.0), *KIRK)
    # through the store attributes, as the runner reads the rotation
    rotation = GridRotation.from_attrs(GridRotation(center=KIRK, matrix=R).to_attrs())
    got = rotated_scrip_lonlat(path, rotation)
    assert got["lat"].dtype == np.float32
    np.testing.assert_allclose(
        _xyz(got["lat"].astype(float), got["lon"].astype(float)),
        _xyz(lat, lon) @ R.T,
        atol=1e-6,
    )
