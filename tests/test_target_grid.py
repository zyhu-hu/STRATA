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
"""``screamcast.initial_conditions.target_grid``: the bilinear remap of the rotated grid
against scipy's bilinear interpolation.
"""

import numpy as np
import scipy.interpolate
import torch

from screamcast.grid_rotation import GridRotation, latlon_to_xyz
from screamcast.initial_conditions import target_grid
from screamcast.initial_conditions.target_grid import bilinear_remap, nearest_values
from tests.toy_cube import cube_latlon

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


def test_nearest_values_takes_each_target_from_its_nearest_source():
    """Targets 0.01 deg from 50 of 500 scattered sources (about 9 deg apart) get those
    sources' values."""
    rng = np.random.default_rng(0)
    src_lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 500)))
    src_lon = rng.uniform(0.0, 360.0, 500)
    pick = rng.permutation(500)[:50]
    got = nearest_values(
        src_lat,
        src_lon,
        src_lat[pick] + 0.01,
        src_lon[pick] - 0.01,
        {"f": np.arange(500.0)},
        torch.device("cpu"),
    )
    np.testing.assert_array_equal(got["f"], pick)


def test_rotated_grid_puts_the_center_of_face_3_on_the_center(monkeypatch):
    """The rotation recorded in the store attributes moves the center of face 3 of the
    native grid (on the toy cube at (0, -90)) to ``center``. Files are not read."""
    lat, lon = (a.double().numpy().ravel() for a in cube_latlon(8, 0))
    statics = {name: np.zeros(lat.size, np.float32) for name in ("phis", "sgh30")}
    statics["landfrac"] = statics["phis"]
    monkeypatch.setattr(target_grid, "_native_statics", lambda *a: (statics, lat, lon))
    monkeypatch.setattr(
        target_grid, "_load_rotated_latlon", lambda path, rot: (lat, lon, lat, lon)
    )
    monkeypatch.setattr(target_grid, "nearest_values", lambda *a: {})
    monkeypatch.setattr(target_grid, "bilinear_remap", lambda *a: None)
    center = (19.1417, -45.0)
    grid = target_grid.rotated_grid(
        center, latlon="", phis="", scream_ref="", device=None, nlat=0, nlon=0
    )
    matrix = GridRotation.from_attrs(grid.attrs).matrix
    face3 = np.array([0.0, -1.0, 0.0])
    np.testing.assert_allclose(matrix @ face3, latlon_to_xyz(*center), atol=1e-12)
