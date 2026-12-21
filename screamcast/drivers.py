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
"""Drivers: states on the SCREAM grid at known valid times (for example ECMWF HRES
forecast leads built with ``scripts/ace/build_stores.py``) that drive the boundary
tiles of a window run (``window.DriverBoundary``) and the replay
(``replay.Replay``). A window run reads its grid file and its stores, which hold only
the window and its boundary tiles, with ``load_window_grid`` and ``load_window_box``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import torch
import zarr

from screamcast.distributed_halo import TileTopology
from screamcast.distributed_state_fetch import load_full_face_scream_state
from screamcast.window import (
    GRID_FIELDS,
    DriverBoundary,
    WindowGrid,
    WindowTileTopology,
)

logger = logging.getLogger(__name__)

Driver = tuple[float, object, np.datetime64, str]  # hours, data source, time, label


def resolve_drivers(
    stores: dict[str, tuple[np.datetime64, object]],
    t0: np.datetime64,
    *,
    main_source,
    every_hours: int,
    run_hours: float,
) -> list[Driver]:
    """Driver states, sorted by lead. ``stores``: each driver store's path with its
    valid time and data source; when empty the drivers are ``main_source`` (the SCREAM
    run of the initial condition) every ``every_hours`` over the ``run_hours``."""
    if stores:
        drivers = [
            (float((t - t0) / np.timedelta64(1, "h")), source, t, path)
            for path, (t, source) in stores.items()
        ]
    else:
        if every_hours <= 0:
            raise ValueError("--driver-every-hours must be positive")
        last = int(np.ceil(run_hours / every_hours)) * every_hours
        drivers = [
            (
                float(h),
                main_source,
                t0 + np.timedelta64(h, "h"),
                "SCREAM_MAIN_ZARR_PATH",
            )
            for h in range(0, last + 1, every_hours)
        ]
    drivers.sort(key=lambda d: d[0])
    hours = [d[0] for d in drivers]
    if len(set(hours)) != len(hours):
        raise ValueError(f"two drivers share a valid time: {hours} h")
    if hours[0] < 0:
        raise ValueError(f"driver at {hours[0]} h is before the initial time")
    return drivers


def load_window_grid(path: str) -> WindowGrid:
    """The grid file of a window (``scripts/ace/build_stores.py grid``)."""
    root = zarr.open_group(path, mode="r")
    missing = [name for name in GRID_FIELDS if name not in root]
    if missing:
        raise ValueError(f"{path} is not a window grid file: it has no {missing}")
    return WindowGrid.from_fields(
        root.attrs, {name: root[name][...] for name in GRID_FIELDS}
    )


def load_window_box(
    root: zarr.Group,
    variables: list[str],
    shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """The channels ``variables`` of a one-frame store on a window grid, as the
    ``(C, rows, cols)`` box of the window and its boundary tiles. A channel is an
    array of the store (``ps``) or one level of one, ``<array>_<level index>``
    (``U_19``); the store holds each field row-major over the grid's ``shape``."""
    arrays = set(root.array_keys())
    channels = []
    for name in variables:
        array, _, level = name.rpartition("_")
        if name in arrays and root[name].ndim == 2:  # (time, column)
            values = root[name][0]
        elif array in arrays and root[array].ndim == 3 and level.isdigit():
            values = root[array][0, int(level)]  # (time, level, column)
        else:
            raise ValueError(f"the store has no channel {name!r}")
        channels.append(np.asarray(values, np.float32).reshape(shape))
    return torch.from_numpy(np.stack(channels)).to(device)


def load_driver(
    driver: Driver,
    in_vars: list[str],
    topology: TileTopology,
    device: torch.device,
    channel_chunk: int,
) -> torch.Tensor:
    """A driver state as ``(1, C, 6, n, n)`` full faces on every rank."""
    _, source, t, _ = driver
    return load_full_face_scream_state(
        t,
        in_vars,
        topology.face_size,
        source,
        device,
        channel_chunk,
        topology.world_size,
        topology.rank,
    )


def build_driver_boundary(
    *,
    topology: WindowTileTopology,
    ic_box: torch.Tensor,
    drivers: list[Driver],
    load_box: Callable[[Driver], torch.Tensor],
    last_hours: float,
    smooth_px: int,
    device: torch.device,
    on_driver=None,
) -> DriverBoundary:
    """The driver boundary of a window run that reads its boundary tiles up to
    ``last_hours``. ``load_box(driver)`` gives a driver state as the ``(C, rows, cols)``
    box of the window and its boundary tiles; ``on_driver(hours, box)`` sees every
    driver state as it is loaded (the replay takes its driver states from them)."""
    hours = [d[0] for d in drivers]
    if hours[-1] < last_hours:
        raise ValueError(
            f"boundary drivers end at +{hours[-1]} h; the run needs +{last_hours:.2f} h"
        )

    def box_of(driver: Driver) -> torch.Tensor:
        box = load_box(driver)
        if on_driver is not None:
            on_driver(driver[0], box)
        if topology.rank == 0:
            logger.info("boundary driver +%g h: %s", driver[0], driver[3])
        return box

    drivers = list(drivers)
    if drivers[0][0] == 0.0:
        driver0 = box_of(drivers.pop(0))
    else:
        driver0 = ic_box
        if topology.rank == 0:
            logger.info("boundary driver +0 h: the initial condition (no 0 h store)")
    boundary = DriverBoundary(
        topology=topology,
        ic_box=ic_box,
        driver0=driver0,
        smooth_px=smooth_px,
        device=device,
    )
    del driver0
    for driver in drivers:
        boundary.add(driver[0], box_of(driver))
    return boundary
