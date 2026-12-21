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
"""The ne1024pg2 grid a one-frame store is built on, native or rotated
(``scripts/ace/build_stores.py``).

On the rotated grid the fields come from the regular 0.25 deg grid by earth2grid's
bilinear regridder (``bilinear_remap``) and the SCREAM statics by nearest neighbour
(``nearest_values``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from earth2grid import KNNS2Interpolator
from earth2grid.latlon import equiangular_lat_lon_grid

from screamcast.astronomy import calculate_cosine_zenith_direct
from screamcast.cubesphere_transforms import faces_to_unstructured
from screamcast.window import WINDOW_FACE, GridRotation


@dataclass(frozen=True)
class TargetGrid:
    """``statics`` are phis, lat, lon, sgh30 and landfrac as stored, each (NCOL,);
    ``lat_deg``/``lon_deg`` the true positions in degrees; ``remap`` what
    ``fast_ic.build_ic`` takes; ``attrs`` the rotation attributes ({} on the native
    grid)."""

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


def valid_columns(box: list[int]) -> np.ndarray:
    """``(NCOL,)`` bool, True on the columns of a store's ``valid_box`` attribute
    (``[face, r0, r1, c0, c1]``, pixels of the face, half-open)."""
    face, r0, r1, c0, c1 = box
    faces = torch.zeros(6, 2048, 2048, dtype=torch.bool)
    faces[face, r0:r1, c0:c1] = True
    return faces_to_unstructured(faces, ne=1024, npg=2).numpy()


def compute_coszr(
    timestamp: str, lat_deg: np.ndarray, lon_deg: np.ndarray
) -> np.ndarray:
    text = np.datetime_as_string(np.datetime64(timestamp, "s")).replace("T", " ")
    return np.asarray(
        calculate_cosine_zenith_direct(text, lat_deg, lon_deg), dtype=np.float32
    )


def rotated_grid(
    center: tuple[float, float],
    statics: dict[str, np.ndarray],
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    *,
    radians: bool,
    nlat: int,
    nlon: int,
    device: torch.device,
) -> TargetGrid:
    """The grid rotated to put face 3's center on ``center`` (lat, lon in degrees).

    ``statics`` are the native grid's phis, lat, lon, sgh30 and landfrac as stored
    (lat and lon in radians if ``radians``), ``lat_deg``/``lon_deg`` its positions in
    degrees. On the rotated grid the fields are interpolated bilinearly from the
    ``nlat`` x ``nlon`` grid and phis, sgh30 and landfrac are those of the nearest
    native point (``screamcast.window.GridRotation``)."""
    rotation = GridRotation.to_center(lat_deg, lon_deg, center, WINDOW_FACE)
    lat, lon = rotation.apply_stored(statics["lat"], statics["lon"], radians)
    rotated_lat_deg, rotated_lon_deg = lat.astype(np.float64), lon.astype(np.float64)
    if radians:
        rotated_lat_deg = np.degrees(rotated_lat_deg)
        rotated_lon_deg = np.degrees(rotated_lon_deg)
    nearest = nearest_values(
        lat_deg,
        lon_deg,
        rotated_lat_deg,
        rotated_lon_deg,
        {name: statics[name] for name in ("phis", "sgh30", "landfrac")},
        device,
    )
    remap = bilinear_remap(rotated_lat_deg, rotated_lon_deg, nlat, nlon, device)
    return TargetGrid(
        {**statics, **nearest, "lat": lat, "lon": lon},
        rotated_lat_deg,
        rotated_lon_deg,
        remap,
        rotation.to_attrs(),
    )
