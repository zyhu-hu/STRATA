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
"""A rotated cubed sphere for regional windows.

A rotation ``R`` (3x3, applied to unit vectors) moves native grid point ``k`` at ``x_k``
to ``R x_k``. The rotated grid keeps the native index order (faces, tiles and the flat
``ncol`` order are unchanged); only each point's true position moves. The one rotation
used here puts the center of ``WINDOW_FACE`` on a chosen ``(LAT, LON)`` with north still
north there (``center_rotation``), so a window centered on that face is centered on the
point and never meets a face edge.

``GridRotation`` is such a rotation: ``GridRotation.to_center`` builds it from the
native grid, ``apply`` moves points. A store built on the rotated grid
(``scripts/ace/build_stores.py --center``) holds the true positions in its
``lat``/``lon`` and records the rotation in its attributes (``GridRotation.to_attrs``);
a store without them is on the native grid. A run reads the rotation of its stores with
``GridRotation.of_stores`` and the true positions of the rotated SCRIP grid with
``rotated_scrip_lonlat``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import xarray as xr

from screamcast.dali_ext_src import open_consolidated_zarr_group
from screamcast.initial_conditions.ic_store import load_latlon
from screamcast.regional_topology import WINDOW_FACE

POINTS_PER_CHUNK = 1 << 22
ROTATION_ATTRS = ("rotation_center", "rotation_matrix")


def latlon_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def xyz_to_latlon(xyz: np.ndarray, signed_lon: bool) -> tuple[np.ndarray, np.ndarray]:
    """Degrees; lon in (-180, 180] if ``signed_lon`` else [0, 360)."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    lon = np.degrees(np.arctan2(y, x))
    if not signed_lon:
        lon = np.where(lon < 0.0, lon + 360.0, lon)
    return lat, lon


def axis_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Right-handed rotation by ``angle_deg`` about the unit vector ``axis``."""
    a = np.asarray(axis, np.float64)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    t = np.radians(angle_deg)
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


def face_center(lat_deg: np.ndarray, lon_deg: np.ndarray, face: int) -> np.ndarray:
    """Unit vector of the normalised mean position of ``face``'s points, the flat
    ``ncol`` grid being six contiguous faces (the mean lies on the face center by
    symmetry)."""
    per_face = lat_deg.size // 6
    s = slice(face * per_face, (face + 1) * per_face)
    center = latlon_to_xyz(lat_deg[s], lon_deg[s]).sum(axis=0)
    return center / np.linalg.norm(center)


def center_rotation(center_xyz: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """The rotation that takes the equatorial face center ``center_xyz`` (unit
    vector) to ``(lat0, lon0)`` with north still north there: a turn about the polar
    axis puts the center on meridian ``lon0``, then a tilt about the local east moves
    it along that meridian to ``lat0``."""
    if abs(lat0) > 90.0:
        raise ValueError(f"center latitude {lat0} is outside [-90, 90]")
    lat_c, lon_c = (float(v) for v in xyz_to_latlon(center_xyz, signed_lon=True))
    if abs(lat_c) >= 45.0:
        raise ValueError(f"face center at latitude {lat_c} is not equatorial")
    shift = (lon0 - lon_c + 180.0) % 360.0 - 180.0
    spin = axis_rotation(np.array([0.0, 0.0, 1.0]), shift)
    # local east at the face center once it sits on lon0; a right-handed turn about east
    # moves the center south, so tilt by minus the latitude change. The tilt moves along
    # the meridian, so north there stays north.
    east = np.array([-np.sin(np.radians(lon0)), np.cos(np.radians(lon0)), 0.0])
    matrix = axis_rotation(east, -(lat0 - lat_c)) @ spin
    target = latlon_to_xyz(np.float64(lat0), np.float64(lon0))
    moved = matrix @ center_xyz
    miss = float(
        np.degrees(np.arctan2(np.linalg.norm(np.cross(moved, target)), moved @ target))
    )
    if miss > 1e-6:
        raise ValueError(f"the face center misses ({lat0}, {lon0}) by {miss} deg")
    return matrix


def parse_center(text: str) -> tuple[float, float]:
    """``"LAT,LON"`` (degrees) -> ``(lat, lon)``."""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"need LAT,LON, got {text!r}")
    lat0, lon0 = (float(v) for v in parts)
    return lat0, lon0


def _stored_rotation(attrs: Mapping) -> dict:
    """The rotation attributes of a store as lists (``GridRotation.to_attrs``); ``{}``
    for a store on the native grid."""
    found = {name: list(attrs[name]) for name in ROTATION_ATTRS if name in attrs}
    if found and len(found) != len(ROTATION_ATTRS):
        raise ValueError(f"a rotated store needs all of {ROTATION_ATTRS}, has {found}")
    return found


@dataclass(frozen=True, eq=False)
class GridRotation:
    """The rotation of a store's grid: native point x sits at ``matrix @ x``.

    ``center`` is the (lat, lon) in degrees the window face's center is turned to;
    ``matrix`` is (3, 3)."""

    center: tuple[float, float]
    matrix: np.ndarray

    @classmethod
    def to_center(
        cls, lat_deg: np.ndarray, lon_deg: np.ndarray, center: tuple[float, float]
    ) -> GridRotation:
        """The rotation that puts the center of ``WINDOW_FACE`` of the native grid
        (``lat_deg``, ``lon_deg``: flat ``ncol``, degrees) on ``center``."""
        matrix = center_rotation(face_center(lat_deg, lon_deg, WINDOW_FACE), *center)
        return cls(center=center, matrix=matrix)

    @classmethod
    def from_attrs(cls, attrs: Mapping) -> GridRotation | None:
        """The rotation recorded in a store's attributes (``to_attrs``); None for a
        store on the native grid."""
        found = _stored_rotation(attrs)
        if not found:
            return None
        lat0, lon0 = (float(v) for v in found["rotation_center"])
        matrix = np.asarray(found["rotation_matrix"], np.float64).reshape(3, 3)
        return cls(center=(lat0, lon0), matrix=matrix)

    @classmethod
    def of_stores(cls, paths: list[str]) -> GridRotation | None:
        """The rotation shared by the stores at ``paths``, opened with the
        ``SCREAM_ZARR_PROFILE`` storage profile; None for native-grid stores (and for no
        store). Stores on different grids are refused."""
        profile = os.getenv("SCREAM_ZARR_PROFILE", "")

        def of(path: str) -> dict:
            return _stored_rotation(open_consolidated_zarr_group(path, profile).attrs)

        if not paths:
            return None
        rotation = of(paths[0])
        for path in paths[1:]:
            other = of(path)
            if other != rotation:
                raise ValueError(
                    f"{path} is on another grid than {paths[0]} (rotation "
                    f"{other or 'none'} and {rotation or 'none'}): build every store "
                    "with the same --center"
                )
        return cls.from_attrs(rotation)

    def to_attrs(self) -> dict:
        """The store attributes that record the rotation."""
        return {
            "rotation_center": [float(v) for v in self.center],
            "rotation_matrix": [float(v) for v in np.asarray(self.matrix).ravel()],
        }

    def apply(
        self, lat_deg: np.ndarray, lon_deg: np.ndarray, signed_lon: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Degrees of ``matrix @ x`` for every point ``x`` (flat arrays, in bounded
        chunks); lon in (-180, 180] if ``signed_lon`` else [0, 360)."""
        lat_out = np.empty(lat_deg.shape, np.float64)
        lon_out = np.empty(lon_deg.shape, np.float64)
        for i in range(0, lat_deg.size, POINTS_PER_CHUNK):
            s = slice(i, i + POINTS_PER_CHUNK)
            xyz = latlon_to_xyz(lat_deg[s], lon_deg[s]) @ self.matrix.T
            lat_out[s], lon_out[s] = xyz_to_latlon(xyz, signed_lon)
        return lat_out, lon_out


def _rotate_stored(
    lat: np.ndarray, lon: np.ndarray, radians: bool, rotation: GridRotation
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate lat/lon as a file stores them, keeping their units, dtype and lon range
    (signed if any stored longitude is negative)."""
    lat_deg = np.asarray(lat, np.float64)
    lon_deg = np.asarray(lon, np.float64)
    if radians:
        lat_deg, lon_deg = np.degrees(lat_deg), np.degrees(lon_deg)
    lat_new, lon_new = rotation.apply(lat_deg, lon_deg, bool(lon_deg.min() < 0))
    if radians:
        lat_new, lon_new = np.radians(lat_new), np.radians(lon_new)
    return lat_new.astype(lat.dtype), lon_new.astype(lon.dtype)


def load_rotated_latlon(
    path: str, rotation: GridRotation
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``ic_store.load_latlon`` of the grid turned by ``rotation``: the rotated lat/lon
    as the file stores them (units and dtype), then in degrees."""
    with xr.open_dataset(path) as ds:
        radians = str(ds["lat"].attrs.get("units", "")).lower().startswith("rad")
    lat, lon, _, _ = load_latlon(path)
    lat, lon = _rotate_stored(lat, lon, radians, rotation)
    lat_deg, lon_deg = lat.astype(np.float64), lon.astype(np.float64)
    if radians:
        lat_deg, lon_deg = np.degrees(lat_deg), np.degrees(lon_deg)
    return lat, lon, lat_deg, lon_deg


def rotated_scrip_lonlat(path: str, rotation: GridRotation) -> dict:
    """``grid_center_lon``/``lat`` of a SCRIP file on the grid turned by ``rotation``:
    the true positions of the rotated points (degrees, rotated in float64, then
    float32)."""
    with xr.open_dataset(path) as ds:
        lat, lon = _rotate_stored(
            np.asarray(ds["grid_center_lat"].values, dtype=np.float64),
            np.asarray(ds["grid_center_lon"].values, dtype=np.float64),
            False,
            rotation,
        )
    return {"lon": lon.astype(np.float32), "lat": lat.astype(np.float32)}
