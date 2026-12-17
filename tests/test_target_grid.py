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

from screamcast.initial_conditions.target_grid import bilinear_remap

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
