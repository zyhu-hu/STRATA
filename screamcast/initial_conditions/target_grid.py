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
of one store on it (``scripts/ace/build_stores.py``).

On the rotated grid the fields come from the regular 0.25 deg grid by earth2grid's
bilinear regridder (``bilinear_remap``) and the SCREAM statics by nearest neighbour
(``nearest_values``)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
import xarray as xr
import zarr
from earth2grid import KNNS2Interpolator
from earth2grid.latlon import equiangular_lat_lon_grid

from screamcast.grid_rotation import GridRotation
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
    valid_columns,
)
from screamcast.initial_conditions.layout import NCOL
from screamcast.window_topology import WINDOW_FACE


@dataclass(frozen=True)
class TargetGrid:
    """``statics`` are phis, lat, lon, sgh30 and landfrac as stored;
    ``lat_deg``/``lon_deg`` the true positions in degrees; ``remap`` what
    ``fast_ic.build_ic`` takes; ``attrs`` the rotation attributes ({} on the native
    grid) and ``valid_box``. ``keep`` is None, or for a window-only store the (NCOL,)
    bool mask of its ``valid_box``: then all but ``lat`` and ``lon`` (NCOL,) are on the
    kept columns only."""

    statics: dict[str, np.ndarray]
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    remap: Callable[[torch.Tensor], torch.Tensor]
    attrs: dict
    keep: np.ndarray | None = None


MASKED_STATICS = ("phis", "sgh30", "landfrac")  # lat and lon stay complete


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
            raise ValueError(f"{name} shape {arr.shape}, expected {(NCOL,)}")
    return statics, lat_deg, lon_deg


def _load_rotated_latlon(
    path: str, rotation: GridRotation
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``ic_store.load_latlon`` of the grid turned by ``rotation``: the rotated lat/lon
    as the file stores them (units and dtype), then in degrees."""
    with xr.open_dataset(path) as ds:
        radians = str(ds["lat"].attrs.get("units", "")).lower().startswith("rad")
    lat, lon, _, _ = load_latlon(path)
    lat, lon = rotation.apply_stored(lat, lon, radians)
    lat_deg, lon_deg = lat.astype(np.float64), lon.astype(np.float64)
    if radians:
        lat_deg, lon_deg = np.degrees(lat_deg), np.degrees(lon_deg)
    return lat, lon, lat_deg, lon_deg


def native_grid(
    map_path: str,
    *,
    latlon: str,
    phis: str,
    scream_ref: str,
    device: torch.device,
    n_src: int,
    rows_per_chunk: int,
    valid_box: list[int] | None = None,
) -> TargetGrid:
    """The native grid, fields remapped from ``n_src`` source points by the map file;
    with ``valid_box``, on its columns only (``TargetGrid.keep``). The map is applied
    to every column and the kept ones selected, so that their values cannot depend on
    how the sparse product splits the rows."""
    statics, lat_deg, lon_deg = _native_statics(latlon, phis, scream_ref)
    map_matrix = load_map(map_path, device)
    if map_matrix.shape != (NCOL, n_src):
        raise ValueError(f"map shape {tuple(map_matrix.shape)} != the source grid")
    remap = partial(remap_horizontal, map_matrix, rows_per_chunk=rows_per_chunk)
    if valid_box is None:
        return TargetGrid(statics, lat_deg, lon_deg, remap, {})
    keep = valid_columns(valid_box)
    statics.update({name: statics[name][keep] for name in MASKED_STATICS})
    keep_t = torch.from_numpy(keep).to(device)
    return TargetGrid(
        statics,
        lat_deg[keep],
        lon_deg[keep],
        lambda src: remap(src)[:, keep_t],
        {"valid_box": list(valid_box)},
        keep,
    )


def rotated_grid(
    center: tuple[float, float],
    *,
    latlon: str,
    phis: str,
    scream_ref: str,
    device: torch.device,
    nlat: int,
    nlon: int,
    valid_box: list[int] | None = None,
) -> TargetGrid:
    """The grid rotated to put face 3's center on ``center`` (lat, lon in degrees),
    fields interpolated bilinearly from the ``nlat`` x ``nlon`` grid, statics from the
    nearest native point (``screamcast.grid_rotation``); with ``valid_box``, on its
    columns only (``TargetGrid.keep``)."""
    statics, native_lat_deg, native_lon_deg = _native_statics(latlon, phis, scream_ref)
    rotation = GridRotation.to_center(
        native_lat_deg, native_lon_deg, center, WINDOW_FACE
    )
    log(f"--center={center[0]},{center[1]}: rotation matrix\n{rotation.matrix}")
    lat, lon, lat_deg, lon_deg = _load_rotated_latlon(latlon, rotation)
    attrs, keep = rotation.to_attrs(), None
    if valid_box is not None:
        keep, attrs["valid_box"] = valid_columns(valid_box), list(valid_box)
        lat_deg, lon_deg = lat_deg[keep], lon_deg[keep]
    statics.update(
        nearest_values(
            native_lat_deg,
            native_lon_deg,
            lat_deg,
            lon_deg,
            {name: statics[name] for name in MASKED_STATICS},
            device,
        ),
        lat=lat,
        lon=lon,
    )
    remap = bilinear_remap(lat_deg, lon_deg, nlat, nlon, device)
    return TargetGrid(statics, lat_deg, lon_deg, remap, attrs, keep)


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
    """Write ``state`` on ``grid`` as the one-frame store ``out`` at time ``valid``; on
    a grid with ``keep``, NaN outside the kept columns but in ``lat`` and ``lon``."""
    writer = ChunkWriter(out, NCOL, valid, source, history, writers)
    if grid.attrs:  # consolidated by writer.close()
        zarr.open_group(out, mode="r+").attrs.update(grid.attrs)
    keep = None if grid.keep is None else torch.from_numpy(grid.keep).to(device)

    def emit(name: str, j: int, data: torch.Tensor) -> None:
        if keep is not None and name not in ("lat", "lon"):
            full = torch.full((NCOL,), torch.nan, dtype=torch.float32, device=device)
            full[keep] = data.to(device)
            data = full
        writer.submit(name, j, data)

    for name, arr in (
        *grid.statics.items(),
        ("coszr", compute_coszr(valid, grid.lat_deg, grid.lon_deg)),
    ):
        emit(name, 0, torch.from_numpy(arr))
    phis_dst = torch.from_numpy(grid.statics["phis"]).to(device)
    build_ic(state, grid.remap, phis_dst, vert, p0, emit)
    if device.type == "cuda":
        torch.cuda.synchronize()
    writer.close()
