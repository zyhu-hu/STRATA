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

A store built on the rotated grid (``scripts/ace/build_stores.py --center``) holds the
true positions in its ``lat``/``lon`` and records the rotation in its attributes
(``rotation_attrs``); a store without them is on the native grid.
A run reads the rotation of its stores with ``stores_rotation`` and the true positions
of the rotated SCRIP grid with ``rotated_scrip_lonlat``.
Fields come from the regular 0.25 deg grid by earth2grid's bilinear regridder
(``bilinear_remap``) and the SCREAM statics by nearest neighbour (``nearest_values``).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping

import numpy as np
import torch
import xarray as xr
from earth2grid import KNNS2Interpolator
from earth2grid.latlon import equiangular_lat_lon_grid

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


def rotate_latlon(
    lat_deg: np.ndarray, lon_deg: np.ndarray, matrix: np.ndarray, signed_lon: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Degrees of ``R x`` for every point ``x`` (flat arrays, in bounded chunks)."""
    lat_out = np.empty(lat_deg.shape, np.float64)
    lon_out = np.empty(lon_deg.shape, np.float64)
    for i in range(0, lat_deg.size, POINTS_PER_CHUNK):
        s = slice(i, i + POINTS_PER_CHUNK)
        xyz = latlon_to_xyz(lat_deg[s], lon_deg[s]) @ matrix.T
        lat_out[s], lon_out[s] = xyz_to_latlon(xyz, signed_lon)
    return lat_out, lon_out


def rotate_stored(
    lat: np.ndarray, lon: np.ndarray, radians: bool, matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate lat/lon as a file stores them, keeping their units, dtype and lon range
    (signed if any stored longitude is negative)."""
    lat_deg = np.asarray(lat, np.float64)
    lon_deg = np.asarray(lon, np.float64)
    if radians:
        lat_deg, lon_deg = np.degrees(lat_deg), np.degrees(lon_deg)
    lat_new, lon_new = rotate_latlon(lat_deg, lon_deg, matrix, bool(lon_deg.min() < 0))
    if radians:
        lat_new, lon_new = np.radians(lat_new), np.radians(lon_new)
    return lat_new.astype(lat.dtype), lon_new.astype(lon.dtype)


def load_rotated_latlon(
    path: str, matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``ic_store.load_latlon`` of the grid rotated by ``matrix``: the rotated lat/lon
    as the file stores them (units and dtype), then in degrees."""
    with xr.open_dataset(path) as ds:
        radians = str(ds["lat"].attrs.get("units", "")).lower().startswith("rad")
    lat, lon, _, _ = load_latlon(path)
    lat, lon = rotate_stored(lat, lon, radians, matrix)
    lat_deg, lon_deg = lat.astype(np.float64), lon.astype(np.float64)
    if radians:
        lat_deg, lon_deg = np.degrees(lat_deg), np.degrees(lon_deg)
    return lat, lon, lat_deg, lon_deg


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


def window_rotation(
    lat_deg: np.ndarray, lon_deg: np.ndarray, lat0: float, lon0: float
) -> np.ndarray:
    """The rotation that puts the center of ``WINDOW_FACE`` of the native grid
    (``lat_deg``, ``lon_deg``: flat ``ncol``, degrees) on ``(lat0, lon0)``."""
    return center_rotation(face_center(lat_deg, lon_deg, WINDOW_FACE), lat0, lon0)


def parse_center(text: str) -> tuple[float, float]:
    """``"LAT,LON"`` (degrees) -> ``(lat, lon)``."""
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"need LAT,LON, got {text!r}")
    lat0, lon0 = (float(v) for v in parts)
    return lat0, lon0


def rotation_attrs(center: tuple[float, float], matrix: np.ndarray) -> dict:
    """The store attributes that record a rotation."""
    return {
        "rotation_center": [float(v) for v in center],
        "rotation_matrix": [float(v) for v in np.asarray(matrix).ravel()],
    }


def rotation_of(attrs: Mapping) -> dict:
    """The rotation attributes of a store (``rotation_attrs``); ``{}`` for a store on
    the native grid."""
    found = {name: list(attrs[name]) for name in ROTATION_ATTRS if name in attrs}
    if found and len(found) != len(ROTATION_ATTRS):
        raise ValueError(f"a rotated store needs all of {ROTATION_ATTRS}, has {found}")
    return found


def rotation_matrix(rotation: dict) -> np.ndarray:
    """The 3x3 matrix of ``rotation_of``'s result; the identity for the native grid."""
    if not rotation:
        return np.eye(3)
    return np.asarray(rotation["rotation_matrix"], np.float64).reshape(3, 3)


def stores_rotation(paths: list[str]) -> dict:
    """The rotation (``rotation_of``) shared by the stores at ``paths``, opened with the
    ``SCREAM_ZARR_PROFILE`` storage profile; ``{}`` for native-grid stores (and for no
    store). Stores on different grids are refused."""
    profile = os.getenv("SCREAM_ZARR_PROFILE", "")

    def of(path: str) -> dict:
        return rotation_of(open_consolidated_zarr_group(path, profile).attrs)

    if not paths:
        return {}
    rotation = of(paths[0])
    for path in paths[1:]:
        other = of(path)
        if other != rotation:
            raise ValueError(
                f"{path} is on another grid than {paths[0]} (rotation "
                f"{other or 'none'} and {rotation or 'none'}): build every store with "
                "the same --center"
            )
    return rotation


def rotated_scrip_lonlat(path: str, rotation: dict) -> dict:
    """``grid_center_lon``/``lat`` of a SCRIP file on the grid of ``rotation``
    (``rotation_of``): the true positions of the rotated points (degrees, rotated in
    float64, then float32)."""
    with xr.open_dataset(path) as ds:
        lat, lon = rotate_stored(
            np.asarray(ds["grid_center_lat"].values, dtype=np.float64),
            np.asarray(ds["grid_center_lon"].values, dtype=np.float64),
            False,
            rotation_matrix(rotation),
        )
    return {"lon": lon.astype(np.float32), "lat": lat.astype(np.float32)}


def bilinear_remap(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    nlat: int,
    nlon: int,
    device: torch.device,
    fields_per_chunk: int = 8,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The ``remap`` of ``fast_ic.build_ic`` from the regular grid ``fast_ic`` and
    ``hres_ic`` read (``nlat`` latitudes from 90 to -90, ``nlon`` longitudes from 0 E,
    flat index ``ilat * nlon + ilon``) to the points: ``(nlat * nlon, F)`` float32
    fields to ``(F, n)`` float32, summed in float64. The weights are earth2grid's
    bilinear regridder (longitude periodic); a point it cannot place is refused."""
    regrid = (
        equiangular_lat_lon_grid(nlat, nlon)
        .get_bilinear_regridder_to(lat_deg, lon_deg)
        .to(device)
    )
    ones = torch.ones(1, nlat, nlon, dtype=torch.float64, device=device)
    if not torch.isfinite(regrid(ones)).all():
        raise ValueError("a point lies outside the regular grid (the south pole)")

    def remap(src: torch.Tensor) -> torch.Tensor:
        fields = src.T.reshape(-1, nlat, nlon)
        return torch.cat(
            [
                regrid(fields[i : i + fields_per_chunk].double()).float()
                for i in range(0, fields.shape[0], fields_per_chunk)
            ]
        )

    return remap


def nearest_values(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    tgt_lat: np.ndarray,
    tgt_lon: np.ndarray,
    fields: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Each flat float32 field at the targets, taken from the nearest source point on
    the sphere: earth2grid's k = 1 interpolator, the one ``ScreamcastModel.set_latlon``
    regrids its static forcing with (there in float32, here in float64). Positions in
    degrees."""
    nearest = (
        KNNS2Interpolator(
            torch.from_numpy(np.ascontiguousarray(src_lon, np.float64)),
            torch.from_numpy(np.ascontiguousarray(src_lat, np.float64)),
            torch.from_numpy(np.ascontiguousarray(tgt_lon, np.float64)),
            torch.from_numpy(np.ascontiguousarray(tgt_lat, np.float64)),
            k=1,
        )
        .double()
        .to(device)
    )
    return {
        name: nearest(
            torch.from_numpy(np.asarray(values, np.float32)).to(device, torch.float64)
        )
        .to(torch.float32)
        .cpu()
        .numpy()
        for name, values in fields.items()
    }
