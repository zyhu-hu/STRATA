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
against scipy's bilinear interpolation and the rotated grid from arrays; window-only
stores as ``scripts/ace/build_stores.py`` writes them.
"""

import numpy as np
import pytest
import scipy.interpolate
import torch
import zarr

from screamcast.cubesphere_transforms import unstructured_to_6faces
from screamcast.initial_conditions.layout import NCOL
from screamcast.initial_conditions.target_grid import (
    TargetGrid,
    bilinear_remap,
    nearest_values,
    rotated_grid,
    valid_columns,
)
from screamcast.window._grid_rotation import GridRotation, latlon_to_xyz
from scripts.ace import build_stores
from tests.toy_cube import cube_latlon

BOX = [3, 256, 640, 1024, 1152]  # 384 rows x 128 columns of face 3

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


def _rotated(center, radians=False):
    """``rotated_grid`` of the toy cube (8 x 8 pixels a face) as the native grid: lat
    and lon stored in float32, in radians or degrees, and statics that carry the index
    of their column. Also the native positions in degrees."""
    lat, lon = (a.double().numpy().ravel() for a in cube_latlon(8, 0))
    index = np.arange(lat.size, dtype=np.float32)
    stored = np.radians if radians else np.asarray
    statics = {
        "phis": index,
        "lat": stored(lat).astype(np.float32),
        "lon": stored(lon).astype(np.float32),
        "sgh30": index + 0.5,
        "landfrac": -index,
    }
    grid = rotated_grid(
        center,
        statics,
        lat,
        lon,
        radians=radians,
        nlat=NLAT,
        nlon=NLON,
        device=torch.device("cpu"),
    )
    return grid, lat, lon


@pytest.mark.parametrize("radians", [False, True])
def test_rotated_grid_puts_the_center_of_face_3_on_the_center(radians):
    """The rotation recorded in the attributes moves the center of face 3 of the
    native grid (on the toy cube at (0, -90)) to ``center``, and the positions the
    grid keeps are the native points turned by it, stored in the units they came in."""
    center = (19.1417, -45.0)
    grid, lat, lon = _rotated(center, radians)
    matrix = GridRotation.from_attrs(grid.attrs).matrix
    face3 = np.array([0.0, -1.0, 0.0])
    np.testing.assert_allclose(matrix @ face3, latlon_to_xyz(*center), atol=1e-12)
    turned = latlon_to_xyz(lat, lon) @ matrix.T
    np.testing.assert_allclose(
        latlon_to_xyz(grid.lat_deg, grid.lon_deg), turned, atol=1e-6
    )
    for name, deg in (("lat", grid.lat_deg), ("lon", grid.lon_deg)):
        stored = grid.statics[name]
        assert stored.dtype == np.float32
        in_degrees = np.degrees(stored.astype(np.float64)) if radians else stored
        np.testing.assert_array_equal(in_degrees, deg)
    # the remap interpolates to those positions: the field that holds its own latitude
    # is linear between the rows, so it comes out as the rotated latitudes
    latitude = torch.from_numpy(np.repeat(LATS, NLON).astype(np.float32))[:, None]
    np.testing.assert_allclose(grid.remap(latitude)[0].numpy(), grid.lat_deg, atol=1e-4)


def test_a_quarter_turn_about_the_pole_permutes_the_statics():
    """Center (0, 0) turns the toy cube a quarter turn about the pole, which maps the
    cube onto itself: every rotated point is a native point, so the rotated statics
    are the native ones in another order, the same order for all three, each taken
    from the native point at that position; the remap keeps a constant field."""
    grid, lat, lon = _rotated((0.0, 0.0))
    source = grid.statics["phis"].astype(int)  # the native column each one took
    assert (source != np.arange(lat.size)).all()
    np.testing.assert_array_equal(np.sort(source), np.arange(lat.size))
    np.testing.assert_allclose(
        latlon_to_xyz(grid.lat_deg, grid.lon_deg),
        latlon_to_xyz(lat[source], lon[source]),
        atol=1e-6,
    )
    np.testing.assert_array_equal(grid.statics["sgh30"], source + 0.5)
    np.testing.assert_array_equal(grid.statics["landfrac"], -source)
    ones = torch.ones(NLAT * NLON, 2)
    np.testing.assert_allclose(grid.remap(ones).numpy(), 1.0, atol=1e-6)


def test_valid_columns_are_exactly_the_box():
    keep = valid_columns(BOX)
    face, r0, r1, c0, c1 = BOX
    assert keep.shape == (NCOL,) and keep.sum() == (r1 - r0) * (c1 - c0)
    faces = unstructured_to_6faces(torch.from_numpy(keep), ne=1024, npg=2)
    want = torch.zeros(6, 2048, 2048, dtype=torch.bool)
    want[face, r0:r1, c0:c1] = True
    assert torch.equal(faces, want)
    # the readers' order: element (row // 2, col // 2), then pixel (row % 2, col % 2)
    def col(r, c):
        return face * 2048**2 + (r // 2 * 1024 + c // 2) * 4 + r % 2 * 2 + c % 2

    assert keep[col(r1 - 1, c0)] and not keep[col(r1, c0)] and not keep[col(r0, c1)]


@pytest.mark.parametrize("valid_box", [BOX, None])
def test_a_window_only_store_holds_nan_outside_its_box(
    monkeypatch, tmp_path, valid_box
):
    """With a box every array but lat and lon is the complete build's values on the box
    and NaN elsewhere, and the store records the box next to the grid's attributes;
    without one the store is the complete build."""
    names = ("phis", "lat", "lon", "sgh30", "landfrac")
    statics = {
        n: np.arange(NCOL, dtype=np.float32) % (9 + i) for i, n in enumerate(names)
    }
    zeros, written = np.zeros(NCOL), {}
    remapped = torch.from_numpy(statics["sgh30"] + 0.5)  # the complete build's field

    def build_ic(state, remap, phis_dst, vert, p0):
        yield "T_2m", 0, remap(None)[0]
        yield "ps", 0, phis_dst

    class Writer:
        def __init__(self, out, *args):
            zarr.open_group(out, mode="w")

        def submit(self, name, j, data):
            written[name] = data.numpy()

        def close(self):
            pass

    monkeypatch.setattr(build_stores, "build_ic", build_ic)
    monkeypatch.setattr(build_stores, "ChunkWriter", Writer)
    grid = TargetGrid(
        statics, zeros, zeros, lambda src: remapped[None], {"center": [19.0, -45.0]}
    )
    out = str(tmp_path / "s.zarr")
    kw = dict(source="", history="", writers=None, device=torch.device("cpu"))
    build_stores.write_store(
        out, None, "2024-10-02T12", grid, {}, 0.0, **kw, valid_box=valid_box
    )
    attrs = dict(zarr.open_group(out).attrs)
    want = {"T_2m": remapped.numpy(), "ps": statics["phis"], **statics}
    if valid_box is None:
        assert attrs == {"center": [19.0, -45.0]}
        for name, values in want.items():
            np.testing.assert_array_equal(written[name], values, err_msg=name)
        assert np.isfinite(written["coszr"]).all()
        return
    assert attrs == {"center": [19.0, -45.0], "valid_box": BOX}
    keep = valid_columns(BOX)
    for name, values in want.items():
        expected = values if name in ("lat", "lon") else np.where(keep, values, np.nan)
        np.testing.assert_array_equal(written[name], expected, err_msg=name)
    assert np.isfinite(written["coszr"][keep]).all()
    assert np.isnan(written["coszr"][~keep]).all()


def test_validate_zarr_checks_the_box_of_a_window_only_store(tmp_path):
    out = str(tmp_path / "s.zarr")
    root = build_stores.create_ic_store(out, NCOL, "2024-10-02T12:00:00", "test", "")
    keep = valid_columns(BOX)
    u = np.where(keep, 1.0, np.nan).astype(np.float32)
    root.attrs["valid_box"] = BOX
    root["U"][0, 0] = u
    zarr.consolidate_metadata(out)
    build_stores.validate_zarr(out, "2024-10-02T12:00:00")
    u[np.flatnonzero(keep)[-1]] = np.nan
    root["U"][0, 0] = u
    with pytest.raises(SystemExit, match="non-finite"):
        build_stores.validate_zarr(out, "2024-10-02T12:00:00")
