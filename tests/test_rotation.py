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
"""``screamcast.rotation``: the window rotation, the rotated SCRIP grid and the bilinear
remap, against closed forms written here (unit vectors and local north from lat/lon)
and scipy's bilinear interpolation; none of them reuses the module's own helpers.
"""

import netCDF4
import numpy as np
import pytest
import scipy.interpolate
import torch

from screamcast.rotation import (
    bilinear_remap,
    center_rotation,
    rotated_scrip_lonlat,
    rotation_attrs,
)

CENTRES = [(19.1417, -45.0), (-35.0, 150.0), (60.0, 179.5), (0.0, -90.0), (84.0, 10.0)]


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


# face centres: face 3 of ne1024pg2 sits on (0, -90); also one slightly off, as the mean
# of a real face's points may be
FACE_CENTRES = [(0.0, -90.0), (0.31, -89.6)]


@pytest.mark.parametrize("native", FACE_CENTRES)
@pytest.mark.parametrize("lat0, lon0", CENTRES)
def test_the_rotation_is_proper_and_puts_the_centre_there_with_north_up(
    native, lat0, lon0
):
    centre = _xyz(*native)
    R = center_rotation(centre, lat0, lon0)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(R @ centre, _xyz(lat0, lon0), atol=1e-12)
    # the local north at the face centre goes to the local north at (lat0, lon0)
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
    # the native grid ({}) gives the file's values as float32 (the runner's
    # load_scrip_lonlat)
    same = rotated_scrip_lonlat(path, {})
    np.testing.assert_array_equal(same["lat"], lat.astype(np.float32))
    np.testing.assert_array_equal(same["lon"], lon.astype(np.float32))
    R = center_rotation(_xyz(0.0, -90.0), *KIRK)
    got = rotated_scrip_lonlat(path, rotation_attrs(KIRK, R))
    assert got["lat"].dtype == np.float32
    np.testing.assert_allclose(
        _xyz(got["lat"].astype(float), got["lon"].astype(float)),
        _xyz(lat, lon) @ R.T,
        atol=1e-6,
    )


NLAT, NLON = 7, 12  # 30 deg steps
LATS = np.linspace(90, -90, NLAT)
LONS = np.arange(NLON) * 360.0 / NLON


def _apply(lat, lon, fields):
    """``bilinear_remap`` to ``(lat, lon)`` of ``(F, NLAT, NLON)`` fields: ``(F, n)``.
    Two fields per chunk, so three fields take two chunks."""
    remap = bilinear_remap(
        np.asarray(lat, float),
        np.asarray(lon, float),
        NLAT,
        NLON,
        torch.device("cpu"),
        fields_per_chunk=2,
    )
    flat = np.asarray(fields, np.float32).reshape(len(fields), NLAT * NLON)
    out = remap(torch.from_numpy(flat.T.copy()))  # (n_a, F), as build_ic gives it
    assert out.dtype == torch.float32
    return out.numpy()


def _scipy_periodic(lat, lon, field):
    """scipy's bilinear interpolation on the grid with column 0 repeated at 360 E."""
    grid = np.concatenate([field, field[:, :1]], axis=1)[::-1]  # ascending latitude
    interp = scipy.interpolate.RegularGridInterpolator(
        (LATS[::-1], np.append(LONS, 360.0)), grid
    )
    return interp(np.stack([lat, np.mod(lon, 360.0)], -1))


def test_matches_scipy_with_the_longitude_wrap_and_the_north_pole_row():
    rng = np.random.default_rng(5)
    fields = rng.normal(size=(3, NLAT, NLON))  # two chunks
    field = fields[0]
    lat = np.concatenate([rng.uniform(-89, 90, 200), [90.0, 85.0, -88.0]])
    lon = np.concatenate([rng.uniform(-180, 360, 200), [10.0, 350.0, 359.0]])
    want = [_scipy_periodic(lat, lon, f) for f in fields]
    np.testing.assert_allclose(_apply(lat, lon, fields), want, atol=1e-6)
    # past the last column (330 E) a point blends it with column 0
    got = _apply([0.0], [345.0], [field])[0]
    np.testing.assert_allclose(got, 0.5 * (field[3, -1] + field[3, 0]), atol=1e-6)
    # on the north pole row only that row contributes
    got = _apply([90.0], [45.0], [field])[0]
    np.testing.assert_allclose(got, 0.5 * (field[0, 1] + field[0, 2]), atol=1e-6)
