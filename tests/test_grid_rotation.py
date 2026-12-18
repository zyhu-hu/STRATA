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
"""``screamcast.window._grid_rotation``: the window rotation and the rotated SCRIP grid, against
closed forms written here (unit vectors and local north from lat/lon); none of them
reuses the module's own helpers.
"""

import numpy as np
import pytest

from screamcast.window._grid_rotation import GridRotation, center_rotation
from screamcast.window._topology import WINDOW_FACE
from tests.toy_cube import cube_latlon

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


def test_points_stored_in_a_file_are_moved_and_keep_units_and_dtype():
    rng = np.random.default_rng(0)
    lat = np.degrees(np.arcsin(rng.uniform(-0.99, 0.99, 64)))
    lon = rng.uniform(0.5, 359.5, 64)
    R = center_rotation(_xyz(0.0, -90.0), *KIRK)
    # through the store attributes, as a run reads the rotation
    rotation = GridRotation.from_attrs(GridRotation(center=KIRK, matrix=R).to_attrs())
    want = _xyz(lat, lon) @ R.T
    got_lat, got_lon = rotation.apply_stored(
        lat.astype(np.float32), lon.astype(np.float32), radians=False
    )
    assert got_lat.dtype == got_lon.dtype == np.float32
    assert got_lon.min() >= 0.0  # the stored longitudes were not signed
    np.testing.assert_allclose(  # float32 degrees: about 3e-5 deg at 360 E
        _xyz(got_lat.astype(float), got_lon.astype(float)), want, atol=5e-6
    )
    signed = np.where(lon > 180.0, lon - 360.0, lon)  # the same points, from -180
    rad_lat, rad_lon = rotation.apply_stored(
        np.radians(lat), np.radians(signed), radians=True
    )
    assert rad_lon.min() < 0.0  # signed longitudes stay signed
    np.testing.assert_allclose(
        _xyz(np.degrees(rad_lat), np.degrees(rad_lon)), want, atol=1e-12
    )


def test_to_center_puts_the_window_face_center_on_the_center():
    """On the toy cube (ne1024pg2's face layout) the center of face 3, the window face,
    is (0, -90)."""
    lat, lon = (a.double().numpy().ravel() for a in cube_latlon(8, 0))
    rotation = GridRotation.to_center(lat, lon, KIRK, WINDOW_FACE)
    np.testing.assert_allclose(
        rotation.matrix @ _xyz(0.0, -90.0), _xyz(*KIRK), atol=1e-12
    )
