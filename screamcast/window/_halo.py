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

A regional run predicts only the tiles of a ``WindowTileTopology``: a rectangle of
tiles inside one cube face. The halo of the tiles at the window edge reads the
*boundary tiles*, the one-tile frame around the window on the same face
(``WindowHaloPadding``). Their values come from ``DriverBoundary``: the initial state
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

from screamcast.window._topology import WindowTileTopology

BoundarySource: TypeAlias = Callable[[torch.Tensor], torch.Tensor]


class _WindowGather(torch.nn.Module):
    """``x[..., index] * mask``: the padded tiles as a linear map of the window's
    pixels alone (halo targets in the boundary tiles get zero). ``NormalizedHaloAdjoint``
    transposes it."""

    def __init__(self, index: torch.Tensor, mask: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("index", index, persistent=False)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.index] * self.mask.to(x.dtype)


class WindowHaloPadding(torch.nn.Module):
    """The halo exchange of a ``WindowTileTopology``: a copy of pixels on one face.

    The window and its boundary tiles lie inside one cube face, so every pixel of a
    padded tile is a pixel of the window or of a boundary tile: no interpolation
    between faces is needed. The window's tiles are all-gathered, the boundary tiles
    come from ``boundary_source`` (called with the gathered tiles ``(..., n_window, ts,
    ts)``, returning ``(..., n_boundary, ts, ts)``; set it before the first call), and
    each padded tile is cut out of them.

    ``regrid`` is the same copy restricted to the window's pixels;
    ``distributed_halo.NormalizedHaloAdjoint`` takes this object as its halo exchange
    and transposes ``regrid``, so what the adjoint would return to the boundary tiles,
    which are not predicted, is dropped and points next to them are normalized by the
    weights of the window's tiles alone.
    """

    def __init__(
        self,
        *,
        topology: WindowTileTopology,
        lat_deg: torch.Tensor,
        lon_deg: torch.Tensor,
    ) -> None:
        super().__init__()
        self.topology = topology
        self.boundary_source: BoundarySource | None = None
        index = _halo_sources(topology)
        in_window = index < topology.total_tiles * topology.tile_size**2
        self.regrid = _WindowGather(
            torch.where(in_window, index, 0), in_window.to(torch.float32)
        )
        self.register_buffer("index", index, persistent=False)
        self.register_buffer("lat_deg", lat_deg, persistent=False)
        self.register_buffer("lon_deg", lon_deg, persistent=False)

    @classmethod
    def from_box(
        cls,
        *,
        topology: WindowTileTopology,
        lat: torch.Tensor,
        lon: torch.Tensor,
        device: torch.device,
    ) -> WindowHaloPadding:
        """Build the halo exchange; ``lat``/``lon`` are the positions in degrees on the
        ``(rows, cols)`` box of the window and its boundary tiles (a window grid),
        from which the positions of the padded local tiles are cut."""
        return cls(
            topology=topology,
            lat_deg=_padded_tiles(topology, lat),
            lon_deg=_padded_tiles(topology, lon),
        ).to(device)

    def padded_tiles(self, box: torch.Tensor) -> torch.Tensor:
        """The padded local tiles ``(n_local, ts + 2 halo, ts + 2 halo)`` of a field
        on the ``(rows, cols)`` box of the window and its boundary tiles, such as a
        static field of a window grid."""
        return _padded_tiles(self.topology, box)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        topology = self.topology
        *lead, tiles_per_rank, nx, ny = x.shape
        if (tiles_per_rank, nx, ny) != (
            topology.tiles_per_rank,
            topology.tile_size,
            topology.tile_size,
        ):
            raise ValueError(
                f"expected {topology.tiles_per_rank} local tiles of "
                f"{topology.tile_size} x {topology.tile_size}, got {tuple(x.shape[-3:])}"
            )
        if self.boundary_source is None:
            raise ValueError("a regional halo exchange needs a boundary_source")
        tensor_list = [torch.zeros_like(x) for _ in range(topology.world_size)]
        torch.distributed.all_gather(tensor_list, x.contiguous())
        gathered = torch.cat(tensor_list, dim=-3)
        values = self.boundary_source(gathered)
        expected = (*lead, len(topology.boundary_tiles), nx, ny)
        if values.shape != expected:
            raise ValueError(
                f"boundary_source returned {tuple(values.shape)}, expected {expected}"
            )
        sources = torch.cat([gathered, values.to(gathered.dtype)], dim=-3)
        padded = sources.reshape(*lead, -1)[..., self.index]
        size = topology.padded_tile_size
        return padded.reshape(*lead, tiles_per_rank, size, size)


def _padded_tiles(topology: WindowTileTopology, box: torch.Tensor) -> torch.Tensor:
    """Cut the padded local tiles out of ``box``, a field on the ``(rows, cols)`` box
    of the window and its boundary tiles."""
    _, r0, r1, c0, c1 = topology.outer_pixel_box()
    if tuple(box.shape) != (r1 - r0, c1 - c0):
        raise ValueError(
            f"a field of {tuple(box.shape)} is not the {(r1 - r0, c1 - c0)} box of "
            "the window and its boundary tiles"
        )
    ts, halo = topology.tile_size, topology.halo_width
    if halo > ts:
        raise ValueError(f"halo {halo} is wider than the one-tile boundary ({ts} px)")
    return torch.stack(
        [
            box[
                i * ts - halo - r0 : (i + 1) * ts + halo - r0,
                j * ts - halo - c0 : (j + 1) * ts + halo - c0,
            ]
            for _, i, j in topology.local_tiles
        ]
    )


def _halo_sources(topology: WindowTileTopology) -> torch.Tensor:
    """For every pixel of the padded local tiles (tile-major, then row-major), its
    position in the source vector: the pixels of the window's tiles in
    ``global_tiles`` order, then those of the boundary tiles, each tile row-major."""
    ts, halo = topology.tile_size, topology.halo_width
    if halo > ts:
        raise ValueError(f"halo {halo} is wider than the one-tile boundary ({ts} px)")
    slot = torch.full((topology.tiles_per_dim, topology.tiles_per_dim), -1)
    for k, (_, i, j) in enumerate(topology.global_tiles + topology.boundary_tiles):
        slot[i, j] = k
    offsets = torch.arange(-halo, ts + halo)
    index = []
    for _, i, j in topology.local_tiles:
        rows, cols = i * ts + offsets, j * ts + offsets  # pixels of the face
        tile = slot[(rows // ts)[:, None], (cols // ts)[None, :]]
        if (tile < 0).any():
            raise ValueError("a halo pixel lies outside the window and its boundary")
        index.append(tile * ts**2 + (rows % ts)[:, None] * ts + (cols % ts)[None, :])
    return torch.stack(index).flatten()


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
    the window and its boundary tiles (``WindowTileTopology.outer_pixel_box``), in the model's input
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
        topology: WindowTileTopology,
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
