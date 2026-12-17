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
"""Limited-area (regional window) STRATA rollouts.

A regional run predicts only the tiles of a ``RegionalTileTopology``: a rectangle of
tiles inside one cube face. The halo of the tiles at the window edge reads the
*boundary tiles*, the one-tile frame around the window on the same face
(``RegionalHaloPadding``). Their values come from ``DriverBoundary``: the initial state
plus the change of a driver since the start,
``boundary(t) = IC + (smooth(D(t)) - smooth(D(t0)))``. ``D`` is a sequence of
states on the SCREAM grid at known valid times (for example ECMWF HRES forecasts built
with ``scripts/ace/build_stores.py``); ``smooth`` is an ``n x n`` block
mean followed by bilinear upsampling over the window and its boundary tiles, so only
the driver's large-scale evolution enters. At ``t0`` the boundary tiles hold the initial
state, so the window starts without a jump at its edge, and terrain-locked fine
structure of the initial state (surface pressure over orography, 2 m temperature) is
kept. Inside the window STRATA runs freely.
"""

from __future__ import annotations

from typing import Callable, TypeAlias

import torch
import torch.nn.functional as F

from screamcast.distributed_halo import DistributedTileKNNHaloPadding_AllGather, Tile
from screamcast.regional_topology import RegionalTileTopology

BoundarySource: TypeAlias = Callable[[torch.Tensor], torch.Tensor]


class RegionalHaloPadding(DistributedTileKNNHaloPadding_AllGather):
    """The halo exchange of a ``RegionalTileTopology``.

    Its sources are the window's tiles followed by the boundary tiles. The boundary
    values come from ``boundary_source``, called with the all-gathered window tiles
    ``(..., n_window, ts, ts)`` and returning ``(..., n_boundary, ts, ts)``; it must be
    set before the first call. The KNN operator is built over every tile of the cube
    and its source indices are then remapped onto these sources, so the halo is the
    full-cube halo bit for bit (a KD-tree over fewer sources could break distance ties
    differently).

    ``NormalizedHaloAdjoint`` drops what the transpose returns to the boundary tiles,
    which are not predicted, and builds its weights the same way: points next to the
    boundary tiles are normalized by the weights of the window's tiles alone, and a
    constant field still round-trips.
    """

    boundary_source: BoundarySource | None = None

    @property
    def n_src(self) -> int:
        t = self.topology
        return (t.total_tiles + len(t.boundary_tiles)) * t.tile_size**2

    @staticmethod
    def source_tiles(topology: RegionalTileTopology) -> list[Tile]:
        return topology.full_cube_tiles

    @classmethod
    def from_padded_face_grid(
        cls, *, topology: RegionalTileTopology, **kwargs
    ) -> RegionalHaloPadding:
        halo = super().from_padded_face_grid(topology=topology, **kwargs)
        index = halo.regrid.index
        index.copy_(_remap_to_sources(index.cpu(), topology).to(index.device))
        return halo

    def extend_sources(self, gathered: torch.Tensor) -> torch.Tensor:
        if self.boundary_source is None:
            raise ValueError("a regional halo exchange needs a boundary_source")
        values = self.boundary_source(gathered)
        *lead, _, nx, ny = gathered.shape
        expected = (*lead, len(self.topology.boundary_tiles), nx, ny)
        if values.shape != expected:
            raise ValueError(
                f"boundary_source returned {tuple(values.shape)}, expected {expected}"
            )
        return torch.cat([gathered, values.to(gathered.dtype)], dim=-3)


def _remap_to_sources(
    index: torch.Tensor, topology: RegionalTileTopology
) -> torch.Tensor:
    """Map full-cube KNN source indices onto the sources of ``RegionalHaloPadding``
    (the window's tiles, then the boundary tiles).

    Raises if a halo target of a window tile reads a source outside those tiles,
    i.e. if the boundary tiles are too thin for the halo.
    """
    npix = topology.tile_size**2
    slot = {
        tile: k
        for k, tile in enumerate(topology.global_tiles + topology.boundary_tiles)
    }
    lookup = torch.tensor(
        [slot.get(tile, -1) for tile in topology.full_cube_tiles], dtype=torch.long
    )
    tile_slot = lookup[index // npix]
    if (tile_slot < 0).any():
        raise ValueError(
            f"{int((tile_slot < 0).sum())} halo sources lie outside the window's "
            "tiles and their boundary tiles"
        )
    return tile_slot * npix + index % npix


def smooth(box: torch.Tensor, n: int) -> torch.Tensor:
    """``n x n`` block means of ``(..., H, W)`` upsampled back bilinearly
    (cell-centered, edges clamped). ``n = 1`` returns ``box``. A constant stays
    constant."""
    if n == 1:
        return box
    H, W = box.shape[-2:]
    if H % n or W % n:
        raise ValueError(f"box {H} x {W} is not a multiple of the block size {n}")
    lead = box.shape[:-2]
    coarse = F.avg_pool2d(box.reshape(-1, 1, H, W).double(), n)
    fine = F.interpolate(coarse, scale_factor=n, mode="bilinear", align_corners=False)
    return fine.to(box.dtype).reshape(*lead, H, W)


class DriverBoundary:
    """Boundary-tile values from the driver: the initial state plus the driver's
    large-scale change since the start, ``IC + (smooth(D(t)) - smooth(D(t0)))``.

    ``ic_box``, ``driver0`` and every driver given to ``add`` are ``(C, H, W)`` boxes of
    the window and its boundary tiles (``RegionalTileTopology.outer_box``), in the model's input
    channel order. ``driver0`` is the driver at the initial time; ``add(h, box)`` adds
    the driver ``h`` hours later. ``smooth_px`` is the ``n`` of ``smooth``
    (``--boundary-smooth-px``). ``set_time(hours)``, called by the run loop before
    each step, selects the linear-in-time blend of the two driver states around it;
    a boundary whose time was never set refuses to be called. Calls need every
    channel at once (``--halo-channel-chunk 0``).
    """

    def __init__(
        self,
        *,
        topology: RegionalTileTopology,
        ic_box: torch.Tensor,
        driver0: torch.Tensor,
        smooth_px: int,
        device: torch.device,
        channel_chunk: int = 16,
    ) -> None:
        _, r0, r1, c0, c1 = topology.outer_pixel_box()
        self.origin = (r0, c0)
        self.shape = (ic_box.shape[0], r1 - r0, c1 - c0)
        if tuple(ic_box.shape) != self.shape:
            raise ValueError(
                f"IC box {tuple(ic_box.shape)} is not the {self.shape} window and boundary"
            )
        self.topology = topology
        self.smooth_px = int(smooth_px)
        self.device = device
        self.channel_chunk = int(channel_chunk)
        self.hours: list[float] = []
        self.by_hour: dict[float, torch.Tensor] = {}
        self._boundary_ic = topology.box_to_tiles(
            ic_box, topology.boundary_tiles, self.origin
        )
        self._base = self._smooth_boundary(driver0)
        self.add(0.0, driver0)
        self._time: float | None = None

    def _smooth_boundary(self, box: torch.Tensor) -> torch.Tensor:
        """``smooth`` of the box on the boundary tiles, ``(C, n_boundary, ts, ts)``, a few
        channels at a time to bound memory."""
        if tuple(box.shape) != self.shape:
            raise ValueError(
                f"driver box {tuple(box.shape)} differs from the IC box {self.shape}"
            )
        topo = self.topology
        return torch.cat(
            [
                topo.box_to_tiles(
                    smooth(box[c : c + self.channel_chunk], self.smooth_px),
                    topo.boundary_tiles,
                    self.origin,
                )
                for c in range(0, box.shape[0], self.channel_chunk)
            ],
            dim=0,
        )

    def add(self, h: float, box: torch.Tensor) -> None:
        """Add the driver state ``h`` hours after the initial time."""
        h = float(h)
        values = self._boundary_ic + (self._smooth_boundary(box) - self._base)
        if not torch.isfinite(values).all():
            raise ValueError(f"boundary tiles at +{h} h are not finite")
        self.by_hour[h] = values.to(self.device)
        self.hours = sorted(self.by_hour)

    def _check_time(self, t: float) -> None:
        if not self.hours[0] <= t <= self.hours[-1]:
            raise ValueError(
                f"no boundary driver around +{t:.2f} h (drivers at {self.hours} h)"
            )

    def set_time(self, hours: float) -> None:
        """Set the time, in hours after the initial time, of the following calls."""
        self._check_time(hours)
        self._time = hours

    def boundary_at(self, t: float) -> torch.Tensor:
        """The boundary tiles at ``t`` hours, linear in time between driver states."""
        self._check_time(t)
        lo = max(h for h in self.hours if h <= t)
        hi = min(h for h in self.hours if h >= t)
        if hi == lo:
            return self.by_hour[lo]
        a = (t - lo) / (hi - lo)
        return (1.0 - a) * self.by_hour[lo] + a * self.by_hour[hi]

    def __call__(self, gathered: torch.Tensor) -> torch.Tensor:
        if self._time is None:
            raise ValueError(
                "the driver boundary has no time: call set_time before each step"
            )
        values = self.boundary_at(self._time)
        lead = gathered.shape[:-3]
        if lead[-1] != values.shape[0]:
            raise ValueError(
                "the driver boundary needs every input channel in one halo call "
                "(run with --halo-channel-chunk 0)"
            )
        return values.expand(*lead, *values.shape[-3:])
