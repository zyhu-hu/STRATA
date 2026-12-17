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
"""The ne1024pg2 grid a one-frame store is built on, native or rotated, and the write
of one store on it (``scripts/ace/build_stores.py``)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
import zarr

from screamcast.initial_conditions.fast_ic import (
    ChunkWriter,
    PressureLevelState,
    build_ic,
    load_map,
    log,
    remap_horizontal,
)
from screamcast.initial_conditions.ic_store import (
    compute_coszr,
    load_latlon,
    load_static_array,
)
from screamcast.initial_conditions.layout import NCOL
from screamcast.rotation import (
    bilinear_remap,
    load_rotated_latlon,
    nearest_values,
    rotation_attrs,
    window_rotation,
)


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


def _native_statics(
    latlon: str, phis: str, scream_ref: str
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    lat, lon, lat_deg, lon_deg = load_latlon(latlon)
    statics = {
        "phis": np.asarray(zarr.open_array(phis, mode="r")[:], np.float32),
        "lat": lat,
        "lon": lon,
        "sgh30": load_static_array(scream_ref, "sgh30"),
        "landfrac": load_static_array(scream_ref, "landfrac"),
    }
    for name, arr in statics.items():
        if arr.shape != (NCOL,):
            raise SystemExit(f"{name} shape {arr.shape}, expected {(NCOL,)}")
    return statics, lat_deg, lon_deg


def native_grid(
    map_path: str,
    *,
    latlon: str,
    phis: str,
    scream_ref: str,
    device: torch.device,
    n_src: int,
    rows_per_chunk: int,
) -> TargetGrid:
    """The native grid, fields remapped from ``n_src`` source points by the map file."""
    statics, lat_deg, lon_deg = _native_statics(latlon, phis, scream_ref)
    map_matrix = load_map(map_path, device)
    if map_matrix.shape != (NCOL, n_src):
        raise SystemExit(f"map shape {tuple(map_matrix.shape)} != the source grid")
    remap = partial(remap_horizontal, map_matrix, rows_per_chunk=rows_per_chunk)
    return TargetGrid(statics, lat_deg, lon_deg, remap, {})


def rotated_grid(
    center: tuple[float, float],
    *,
    latlon: str,
    phis: str,
    scream_ref: str,
    device: torch.device,
    nlat: int,
    nlon: int,
) -> TargetGrid:
    """The grid rotated to put face 3's center on ``center`` (lat, lon in degrees),
    fields interpolated bilinearly from the ``nlat`` x ``nlon`` grid, statics from the
    nearest native point (``screamcast.rotation``)."""
    statics, native_lat_deg, native_lon_deg = _native_statics(latlon, phis, scream_ref)
    matrix = window_rotation(native_lat_deg, native_lon_deg, *center)
    attrs = rotation_attrs(center, matrix)
    log(f"--center={center[0]},{center[1]}: rotation matrix\n{matrix}")
    lat, lon, lat_deg, lon_deg = load_rotated_latlon(latlon, matrix)
    statics.update(
        nearest_values(
            native_lat_deg,
            native_lon_deg,
            lat_deg,
            lon_deg,
            {name: statics[name] for name in ("phis", "sgh30", "landfrac")},
            device,
        ),
        lat=lat,
        lon=lon,
    )
    remap = bilinear_remap(lat_deg, lon_deg, nlat, nlon, device)
    return TargetGrid(statics, lat_deg, lon_deg, remap, attrs)


def write_store(
    out: str,
    state: PressureLevelState,
    valid: str,
    grid: TargetGrid,
    vert: dict[str, np.ndarray],
    p0: float,
    *,
    source: str,
    history: str,
    writers: ThreadPoolExecutor,
    device: torch.device,
) -> None:
    """Write ``state`` on ``grid`` as the one-frame store ``out`` at time ``valid``."""
    writer = ChunkWriter(out, NCOL, valid, source, history, writers)
    if grid.attrs:  # consolidated by writer.close()
        zarr.open_group(out, mode="r+").attrs.update(grid.attrs)
    for name, arr in (
        *grid.statics.items(),
        ("coszr", compute_coszr(valid, grid.lat_deg, grid.lon_deg)),
    ):
        writer.submit(name, 0, arr)
    phis_dst = torch.from_numpy(grid.statics["phis"]).to(device)
    build_ic(state, grid.remap, phis_dst, vert, p0, writer.submit)
    if device.type == "cuda":
        torch.cuda.synchronize()
    writer.close()
