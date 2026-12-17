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
"""``screamcast.rotation``: the window rotation, the stores' rotation, the rotated SCRIP
grid, bilinear weights and nearest statics.

Expectations are closed forms written here (unit vectors and local north from lat/lon,
great-circle distances, linear fields), scipy's bilinear interpolation, and a
brute-force nearest neighbour; none of them reuses the module's own helpers.
"""

import netCDF4
import numpy as np
import pytest
import scipy.interpolate
import torch
import zarr

from screamcast.regional_topology import WINDOW_FACE
from screamcast.rotation import (
    bilinear_remap,
    center_rotation,
    load_rotated_latlon,
    nearest_values,
    rotate_latlon,
    rotated_scrip_lonlat,
    rotation_attrs,
    rotation_matrix,
    rotation_of,
    stores_rotation,
    window_rotation,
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


def _great_circle_deg(lat1, lon1, lat2, lon2):
    """Haversine distance in degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(h)))


# face centres: face 3 of ne1024pg2 sits on (0, -90); also one slightly off, as the mean
# of a real face's points may be
FACE_CENTRES = [(0.0, -90.0), (0.31, -89.6)]


# ---------------------------------------------------------------- rotation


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


@pytest.mark.parametrize("native", FACE_CENTRES)
def test_the_face_centre_itself_is_the_identity(native):
    np.testing.assert_allclose(
        center_rotation(_xyz(*native), *native), np.eye(3), atol=1e-14
    )


def test_a_polar_or_invalid_centre_is_refused():
    with pytest.raises(ValueError, match="outside"):
        center_rotation(_xyz(0.0, -90.0), 91.0, 0.0)
    with pytest.raises(ValueError, match="not equatorial"):
        center_rotation(_xyz(89.0, 0.0), 10.0, 0.0)


def test_rotated_points_keep_their_angular_distances():
    rng = np.random.default_rng(0)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 400)))
    lon = rng.uniform(-180, 180, 400)
    R = center_rotation(_xyz(0.0, -90.0), 19.1417, -45.0)
    rlat, rlon = rotate_latlon(lat, lon, R, signed_lon=True)
    before = _great_circle_deg(lat[:200], lon[:200], lat[200:], lon[200:])
    after = _great_circle_deg(rlat[:200], rlon[:200], rlat[200:], rlon[200:])
    np.testing.assert_allclose(after, before, atol=1e-9)
    assert rlon.min() >= -180 and rlon.max() <= 180
    _, ulon = rotate_latlon(lat, lon, R, signed_lon=False)
    assert ulon.min() >= 0 and ulon.max() < 360
    np.testing.assert_allclose(np.mod(rlon, 360), np.mod(ulon, 360), atol=1e-9)


def _toy_grid(n=8):
    """Six contiguous faces of an equiangular cube in ne1024pg2's face layout (face 3
    faces (0, -90)), flat lat/lon in degrees."""
    from tests.test_regional import _cube_latlon

    lat, lon = _cube_latlon(n, 0)
    return lat.double().numpy().ravel(), lon.double().numpy().ravel()


def test_the_window_rotation_centres_window_face_on_the_point():
    lat, lon = _toy_grid()
    R = window_rotation(lat, lon, 19.1417, -45.0)
    per_face = lat.size // 6
    face = slice(WINDOW_FACE * per_face, (WINDOW_FACE + 1) * per_face)
    mean = (_xyz(lat[face], lon[face]) @ R.T).sum(0)
    np.testing.assert_allclose(mean / np.linalg.norm(mean), _xyz(19.1417, -45.0))


def test_load_rotated_latlon_keeps_the_file_units_and_dtype(tmp_path):
    rng = np.random.default_rng(1)
    lat = np.radians(rng.uniform(-80, 80, 50)).astype(np.float32)
    lon = np.radians(rng.uniform(1, 359, 50)).astype(np.float32)
    path = tmp_path / "latlon.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("ncol", lat.size)
        for name, values in (("lat", lat), ("lon", lon)):
            var = ds.createVariable(name, "f4", ("ncol",))
            var[:] = values
            var.units = "radians"
    same = load_rotated_latlon(str(path), np.eye(3))
    np.testing.assert_array_equal(same[0], lat)
    np.testing.assert_array_equal(same[1], lon)
    R = center_rotation(_xyz(0.0, -90.0), -35.0, 150.0)
    rlat, rlon, lat_deg, lon_deg = load_rotated_latlon(str(path), R)
    assert rlat.dtype == np.float32 and rlon.dtype == np.float32
    want = _xyz(np.degrees(lat.astype(np.float64)), np.degrees(lon.astype(np.float64)))
    np.testing.assert_allclose(_xyz(lat_deg, lon_deg), want @ R.T, atol=1e-6)
    np.testing.assert_allclose(np.degrees(rlat.astype(np.float64)), lat_deg)
    assert lon_deg.min() >= 0  # the file's unsigned longitudes stay unsigned


def test_rotation_attributes_round_trip_and_native_is_the_identity():
    R = center_rotation(_xyz(0.0, -90.0), 19.1417, -45.0)
    attrs = {"grid": "ne1024pg2", **rotation_attrs((19.1417, -45.0), R)}
    rotation = rotation_of(attrs)
    assert rotation["rotation_center"] == [19.1417, -45.0]
    np.testing.assert_array_equal(rotation_matrix(rotation), R)
    assert rotation_of({"grid": "ne1024pg2"}) == {}
    np.testing.assert_array_equal(rotation_matrix({}), np.eye(3))
    with pytest.raises(ValueError, match="needs all"):
        rotation_of({"rotation_center": [1.0, 2.0]})


# ---------------------------------------------------------------- stores of a run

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


def test_stores_on_one_grid_give_its_rotation(tmp_path):
    stores = [_store(tmp_path, f"k{h}", KIRK) for h in (0, 6, 12)]
    assert stores_rotation(stores)["rotation_center"] == list(KIRK)
    native = [_store(tmp_path, f"n{h}") for h in (0, 6)]
    assert stores_rotation(native) == {}
    assert stores_rotation([]) == {}


@pytest.mark.parametrize("first, second", [(KIRK, IOTA), (KIRK, None), (None, KIRK)])
def test_a_store_on_another_grid_is_refused(tmp_path, first, second):
    stores = [
        _store(tmp_path, "ic", first),
        _store(tmp_path, "d0", first),
        _store(tmp_path, "d6", second),
    ]
    with pytest.raises(ValueError, match="d6.zarr is on another grid"):
        stores_rotation(stores)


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


# ---------------------------------------------------------------- bilinear remap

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


def test_fields_linear_in_lat_and_lon_are_reproduced_each_in_its_row():
    rng = np.random.default_rng(3)
    lat = rng.uniform(-89, 90, 300)
    lon = rng.uniform(0, LONS[-1], 300)  # inside the columns: no wrap
    coeffs = [(2.0, 0.5, -0.01), (-1.0, 0.0, 0.02), (0.0, -0.25, 0.0)]
    fields = [a + b * LATS[:, None] + c * LONS[None, :] for a, b, c in coeffs]
    got = _apply(lat, lon, fields)
    assert got.shape == (3, 300)
    for row, (a, b, c) in zip(got, coeffs):
        np.testing.assert_allclose(row, a + b * lat + c * lon, atol=1e-4)


def test_a_point_on_a_node_takes_its_value():
    rng = np.random.default_rng(4)
    field = rng.normal(size=(NLAT, NLON))
    i, j = np.meshgrid(np.arange(NLAT - 1), np.arange(NLON), indexing="ij")
    got = _apply(LATS[i.ravel()], LONS[j.ravel()], [field])[0]
    np.testing.assert_allclose(got, field[:-1].ravel(), rtol=0, atol=1e-6)


def test_matches_scipy_with_the_longitude_wrap_and_the_north_pole_row():
    rng = np.random.default_rng(5)
    field = rng.normal(size=(NLAT, NLON))
    lat = np.concatenate([rng.uniform(-89, 90, 200), [90.0, 85.0, -88.0]])
    lon = np.concatenate([rng.uniform(-180, 360, 200), [10.0, 350.0, 359.0]])
    np.testing.assert_allclose(
        _apply(lat, lon, [field])[0], _scipy_periodic(lat, lon, field), atol=1e-6
    )
    # past the last column (330 E) a point blends it with column 0
    got = _apply([0.0], [345.0], [field])[0]
    np.testing.assert_allclose(got, 0.5 * (field[3, -1] + field[3, 0]), atol=1e-6)
    # on the north pole row only that row contributes
    got = _apply([90.0], [45.0], [field])[0]
    np.testing.assert_allclose(got, 0.5 * (field[0, 1] + field[0, 2]), atol=1e-6)


def test_a_point_the_regridder_cannot_place_is_refused():
    """earth2grid's regridder gives NaN at the south pole itself."""
    with pytest.raises(ValueError, match="outside the regular grid"):
        bilinear_remap(
            np.array([10.0, -90.0]),
            np.array([5.0, 20.0]),
            NLAT,
            NLON,
            torch.device("cpu"),
        )


# ---------------------------------------------------------------- nearest statics


def test_nearest_values_take_the_value_of_the_nearest_source_point():
    rng = np.random.default_rng(6)
    src_lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
    src_lon = rng.uniform(-180, 180, 500)
    tgt_lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 300)))
    tgt_lon = rng.uniform(0, 360, 300)
    values = rng.normal(size=500).astype(np.float32)
    got = nearest_values(
        src_lat, src_lon, tgt_lat, tgt_lon, {"phis": values}, torch.device("cpu")
    )["phis"]
    nearest = np.argmax(_xyz(tgt_lat, tgt_lon) @ _xyz(src_lat, src_lon).T, axis=1)
    np.testing.assert_array_equal(got, values[nearest])
    same = nearest_values(
        src_lat, src_lon, src_lat, src_lon, {"phis": values}, torch.device("cpu")
    )["phis"]
    np.testing.assert_array_equal(same, values)
