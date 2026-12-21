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
"""``screamcast.initial_conditions.target_grid``: the bilinear remap against scipy's
bilinear interpolation, and the grid of a window from the arrays of a toy cube.
"""

import numpy as np
import pytest
import scipy.interpolate
import torch

from screamcast.cubesphere_transforms import unstructured_to_6faces
from screamcast.initial_conditions.target_grid import (
    bilinear_remap,
    box_columns,
    nearest_values,
    window_grid,
    window_target,
)
from screamcast.window._grid_rotation import latlon_to_xyz
from tests.toy_cube import cube_native

FACE, TILE = 16, 2  # the toy cube: 8 x 8 tiles a face
BOX = (3, 4, 12, 4, 12)  # a 2 x 2 window with its boundary tiles: 8 x 8 pixels

NLAT, NLON = 7, 12  # 30 deg steps
CPU = torch.device("cpu")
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


def _grid(center, n_rows=2, n_cols=2, unsigned_lon=False):
    """``window_grid`` on the toy cube, and the native positions and areas."""
    statics, lat, lon, area = cube_native(FACE, unsigned_lon)
    grid = window_grid(
        center, n_rows, n_cols, TILE, statics, lat, lon, area, device=CPU
    )
    return grid, lat, lon, area


def _box(flat: np.ndarray, face: int = BOX[0], box=BOX) -> np.ndarray:
    """The pixels of ``box`` (rows and columns; default ``BOX``) on ``face`` of a flat
    field."""
    faces = unstructured_to_6faces(torch.from_numpy(flat), ne=FACE // 2, npg=2)
    return faces[face, box[1] : box[2], box[3] : box[4]].numpy()


def test_box_columns_are_the_columns_of_the_face_layout():
    columns = box_columns(BOX, FACE)
    np.testing.assert_array_equal(columns, _box(np.arange(6 * FACE**2)))


def test_a_window_grid_holds_the_turned_points_of_its_box():
    """The rotation in the attributes moves the center of face 3 (on the toy cube at
    (0, -90)) to ``center``; the grid's positions are the native points of the window
    and its boundary tiles turned by it, its areas theirs."""
    center = (19.1417, -45.0)
    grid, lat, lon, area = _grid(center)
    assert (grid.n_rows, grid.n_cols, grid.tile_size) == (2, 2, TILE)
    assert grid.shape == (8, 8)
    assert grid.to_attrs()["window_tiles"] == [2, 2]
    matrix = grid.rotation.matrix
    face3 = np.array([0.0, -1.0, 0.0])
    np.testing.assert_allclose(matrix @ face3, latlon_to_xyz(*center), atol=1e-12)
    turned = latlon_to_xyz(_box(lat), _box(lon)) @ matrix.T
    got = latlon_to_xyz(grid.fields["lat"], grid.fields["lon"])
    np.testing.assert_allclose(got, turned, atol=1e-6)
    np.testing.assert_array_equal(grid.fields["area"], _box(area))


def test_a_quarter_turn_takes_the_statics_of_the_face_it_lands_on():
    """Center (0, 0) turns the toy cube a quarter turn about the pole, which puts face
    3 on face 0, pixel on pixel: the window's phis, sgh30 and landfrac are the native
    ones of the same pixels of face 0, and so are its positions."""
    grid, lat, lon, _ = _grid((0.0, 0.0))
    source = _box(np.arange(lat.size, dtype=np.float32), face=0)
    np.testing.assert_array_equal(grid.fields["phis"], source)
    np.testing.assert_array_equal(grid.fields["sgh30"], source + 0.5)
    np.testing.assert_array_equal(grid.fields["landfrac"], -source)
    np.testing.assert_allclose(
        latlon_to_xyz(grid.fields["lat"], grid.fields["lon"]),
        latlon_to_xyz(_box(lat, face=0), _box(lon, face=0)),
        atol=1e-6,
    )


def test_a_window_that_is_not_square_is_its_own_box():
    """3 rows by 1 column of tiles: with the frame, tiles 1 to 6 by 2 to 5 of the 8 a
    side, 10 x 6 pixels, rows first."""
    grid, lat, lon, area = _grid((19.1417, -45.0), 3, 1)
    assert grid.shape == (10, 6)
    box = (3, 2, 12, 4, 10)
    np.testing.assert_array_equal(grid.fields["area"], _box(area, box=box))
    turned = latlon_to_xyz(_box(lat, box=box), _box(lon, box=box))
    turned = turned @ grid.rotation.matrix.T
    got = latlon_to_xyz(grid.fields["lat"], grid.fields["lon"])
    np.testing.assert_allclose(got, turned, atol=1e-6)


@pytest.mark.parametrize("unsigned_lon", [False, True])
def test_a_window_grid_keeps_the_longitude_range_of_the_native_grid(unsigned_lon):
    """A window across the date line: longitudes from -180 stay in (-180, 180], those
    from 0 stay in [0, 360)."""
    grid, *_ = _grid((19.1417, 170.0), unsigned_lon=unsigned_lon)
    lon = grid.fields["lon"]
    if unsigned_lon:
        assert lon.min() >= 0.0 and lon.max() > 180.0
    else:
        assert lon.min() < 0.0 and lon.max() <= 180.0


def test_the_columns_of_a_store_on_a_window_grid_are_its_pixels():
    """Row-major, with the grid's statics, positions and attributes; the remap
    interpolates to those positions (scipy's bilinear interpolation of a random field
    at the grid's latitudes and longitudes)."""
    grid, *_ = _grid((19.1417, -45.0), 3, 1)
    target = window_target(grid, NLAT, NLON, CPU)
    assert list(target.statics) == ["phis", "lat", "lon", "sgh30", "landfrac"]
    for name, values in target.statics.items():
        np.testing.assert_array_equal(values, grid.fields[name].ravel())
    np.testing.assert_array_equal(target.lat_deg, grid.fields["lat"].ravel())
    np.testing.assert_array_equal(target.lon_deg, grid.fields["lon"].ravel())
    assert target.attrs == grid.to_attrs()
    field = np.random.default_rng(7).normal(size=(NLAT, NLON))
    want = _scipy_periodic(target.lat_deg, target.lon_deg, field)
    source = torch.from_numpy(field.astype(np.float32).reshape(-1, 1))
    np.testing.assert_allclose(target.remap(source)[0].numpy(), want, atol=1e-4)
