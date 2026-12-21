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
"""The points a one-frame store is built on: the native ne1024pg2 grid, or the grid of
a window on the rotated cubed sphere (``scripts/ace/build_stores.py``).

On a window grid the fields come from the regular 0.25 deg grid by earth2grid's
bilinear regridder (``bilinear_remap``) and the SCREAM statics by nearest neighbour
(``nearest_values``)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from earth2grid import KNNS2Interpolator
from earth2grid.latlon import equiangular_lat_lon_grid

from screamcast.astronomy import calculate_cosine_zenith_direct
from screamcast.window import (
    GRID_FIELDS,
    WINDOW_FACE,
    GridRotation,
    WindowGrid,
    centered_outer_box,
)

NPG = 2  # points per side of an element (pg2)
STORE_STATICS = ("phis", "lat", "lon", "sgh30", "landfrac")  # in a store's order


@dataclass(frozen=True)
class TargetGrid:
    """The columns of a store. ``statics`` are phis, lat, lon, sgh30 and landfrac as
    stored, each (ncol,); ``lat_deg``/``lon_deg`` the true positions in degrees;
    ``remap`` what ``fast_ic.build_ic`` takes; ``attrs`` the attributes of the window
    grid ({} on the native grid)."""

    statics: dict[str, np.ndarray]
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    remap: Callable[[torch.Tensor], torch.Tensor]
    attrs: dict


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
    regrids its static forcing with (there in float32, here in float64, so the two can
    pick neighbouring sources at a few targets in 10,000). Positions in degrees."""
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


def box_columns(box: tuple[int, int, int, int, int], face_size: int) -> np.ndarray:
    """``(rows, cols)`` int64: the column of the flat cubed-sphere grid at each pixel of
    ``box`` (``(face, r0, r1, c0, c1)``, pixels of a face of ``face_size`` pixels a
    side, half-open). A face is stored element by element (row, then column), each
    element as its 2 x 2 points."""
    face, r0, r1, c0, c1 = box
    ne = face_size // NPG
    r = np.arange(r0, r1, dtype=np.int64)[:, None]
    c = np.arange(c0, c1, dtype=np.int64)[None, :]
    element = (r // NPG) * ne + c // NPG
    point = (r % NPG) * NPG + c % NPG
    return face * face_size**2 + element * NPG**2 + point


def compute_coszr(
    timestamp: str, lat_deg: np.ndarray, lon_deg: np.ndarray
) -> np.ndarray:
    text = np.datetime_as_string(np.datetime64(timestamp, "s")).replace("T", " ")
    return np.asarray(
        calculate_cosine_zenith_direct(text, lat_deg, lon_deg), dtype=np.float32
    )


def window_grid(
    center: tuple[float, float],
    n_rows: int,
    n_cols: int,
    tile_size: int,
    statics: dict[str, np.ndarray],
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    area: np.ndarray,
    *,
    device: torch.device,
) -> WindowGrid:
    """The grid of the ``n_rows x n_cols``-tile window whose face center is turned to
    ``center`` (lat, lon in degrees).

    ``statics`` (phis, sgh30, landfrac), ``lat_deg``/``lon_deg`` (degrees) and ``area``
    (steradians) are the native grid, each (ncol,). Only the columns of the window and
    its boundary tiles are computed: their positions are the native ones turned by the
    rotation, their phis, sgh30 and landfrac those of the nearest native point, their
    areas the native ones (a rotation keeps areas)."""
    face_size = math.isqrt(lat_deg.size // 6)
    if 6 * face_size**2 != lat_deg.size:
        raise ValueError(f"{lat_deg.size} columns are not six square faces")
    rotation = GridRotation.to_center(lat_deg, lon_deg, center, WINDOW_FACE)
    box = centered_outer_box(n_rows, n_cols, tile_size=tile_size, face_size=face_size)
    columns = box_columns(box, face_size)
    flat = columns.ravel()
    lat, lon = rotation.apply(
        lat_deg[flat], lon_deg[flat], signed_lon=bool(lon_deg.min() < 0)
    )
    lat, lon = lat.astype(np.float32), lon.astype(np.float32)
    nearest = nearest_values(
        lat_deg,
        lon_deg,
        lat.astype(np.float64),
        lon.astype(np.float64),
        {name: statics[name] for name in ("phis", "sgh30", "landfrac")},
        device,
    )
    fields = {"lat": lat, "lon": lon, **nearest, "area": area[flat]}
    return WindowGrid(
        n_rows=n_rows,
        n_cols=n_cols,
        tile_size=tile_size,
        rotation=rotation,
        fields={
            name: np.asarray(fields[name], np.float32).reshape(columns.shape)
            for name in GRID_FIELDS
        },
    )


def window_target(
    grid: WindowGrid, nlat: int, nlon: int, device: torch.device
) -> TargetGrid:
    """The columns of a store on ``grid``: its pixels, row-major, with the fields
    interpolated bilinearly from the ``nlat`` x ``nlon`` grid."""
    statics = {name: grid.fields[name].reshape(-1) for name in STORE_STATICS}
    lat_deg = statics["lat"].astype(np.float64)
    lon_deg = statics["lon"].astype(np.float64)
    remap = bilinear_remap(lat_deg, lon_deg, nlat, nlon, device)
    return TargetGrid(statics, lat_deg, lon_deg, remap, grid.to_attrs())
