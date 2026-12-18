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
tiles of a window run (``window_halo.DriverBoundary``) and the replay
(``replay.Replay``).
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from screamcast.distributed_halo import TileTopology
from screamcast.distributed_state_fetch import load_full_face_scream_state
from screamcast.window_halo import DriverBoundary
from screamcast.window_topology import WindowTileTopology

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
    in_vars: list[str],
    last_hours: float,
    smooth_px: int,
    channel_chunk: int,
    device: torch.device,
    on_driver=None,
) -> DriverBoundary:
    """The driver boundary of a window run that reads its boundary tiles up to
    ``last_hours``. ``on_driver(hours, full_faces)`` sees every driver state as it is
    loaded (the replay takes its driver states from them)."""
    hours = [d[0] for d in drivers]
    if hours[-1] < last_hours:
        raise ValueError(
            f"boundary drivers end at +{hours[-1]} h; the run needs +{last_hours:.2f} h"
        )

    def box_of(driver: Driver) -> torch.Tensor:
        full = load_driver(driver, in_vars, topology, device, channel_chunk)
        if on_driver is not None:
            on_driver(driver[0], full)
        if topology.rank == 0:
            logger.info("boundary driver +%g h: %s", driver[0], driver[3])
        return topology.outer_box(full[0])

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
