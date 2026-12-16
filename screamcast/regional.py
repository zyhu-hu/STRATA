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
*boundary tiles*, the one-tile frame around the window on the same face. Their values
come from a boundary source:

- ``AnchoredBoundary``: the initial state plus the change of a driver since the start,
  ``boundary(t) = IC + (smooth(D(t)) - smooth(D(t0)))``. ``D`` is a sequence of states on
  the SCREAM grid at known valid times (for example ECMWF HRES forecasts built with
  ``scripts/ace/build_hres_forecast_stores.py``); ``smooth`` is an ``n x n`` block mean
  followed by bilinear upsampling over the window and its boundary tiles, so only the driver's
  large-scale evolution enters. At ``t0`` the boundary tiles hold the initial state, so the window
  starts without a jump at its edge, and terrain-locked fine structure of the initial
  state (surface pressure over orography, 2 m temperature) is kept. Inside the window
  STRATA runs freely.
- ``ReplicateBoundary``: the window's own edge pixels extended outward. No outside
  information enters; useful as a baseline.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from screamcast.regional_topology import RegionalTileTopology


def smooth(box: torch.Tensor, n: int) -> torch.Tensor:
    """``n x n`` block means of ``(..., H, W)`` upsampled back bilinearly (cell-centred,
    edges clamped). ``n = 1`` returns ``box``. A constant stays constant."""
    if n == 1:
        return box
    H, W = box.shape[-2:]
    if H % n or W % n:
        raise ValueError(f"box {H} x {W} is not a multiple of the block size {n}")
    lead = box.shape[:-2]
    coarse = F.avg_pool2d(box.reshape(-1, 1, H, W).double(), n)
    fine = F.interpolate(coarse, scale_factor=n, mode="bilinear", align_corners=False)
    return fine.to(box.dtype).reshape(*lead, H, W)


class ReplicateBoundary:
    """Boundary source that extends the window's edge pixels outward (free boundary)."""

    def __init__(self, topology: RegionalTileTopology) -> None:
        self.topology = topology

    def __call__(self, gathered: torch.Tensor) -> torch.Tensor:
        topo = self.topology
        _, r0, r1, c0, c1 = topo.region_pixel_box()
        H, W, ts = r1 - r0, c1 - c0, topo.tile_size
        box = topo.tiles_to_box(gathered, topo.global_tiles, (r0, c0), (H, W))
        lead = box.shape[:-2]
        padded = F.pad(box.reshape(-1, 1, H, W), (ts, ts, ts, ts), mode="replicate")
        padded = padded.reshape(*lead, H + 2 * ts, W + 2 * ts)
        return topo.box_to_tiles(padded, topo.boundary_tiles, (r0 - ts, c0 - ts))


class AnchoredBoundary:
    """Boundary-tile values anchored at the initial state: ``IC + (smooth(D(t)) - smooth(D(t0)))``.

    ``ic_box``, ``driver0`` and every driver given to ``add`` are ``(C, H, W)`` boxes of
    the window and its boundary tiles (``RegionalTileTopology.outer_box``), in the model's input
    channel order. ``driver0`` is the driver at the initial time; ``add(h, box)`` adds
    the driver ``h`` hours later. ``time_h`` (set by the caller before each step)
    selects the linear-in-time blend of the two driver states around it. Calls
    need every channel at once (``--halo-channel-chunk 0``).
    """

    def __init__(
        self,
        *,
        topology: RegionalTileTopology,
        ic_box: torch.Tensor,
        driver0: torch.Tensor,
        block: int,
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
        self.block = int(block)
        self.device = device
        self.channel_chunk = int(channel_chunk)
        self.hours: list[float] = []
        self.by_hour: dict[float, torch.Tensor] = {}
        self._boundary_ic = topology.box_to_tiles(
            ic_box, topology.boundary_tiles, self.origin
        )
        self._base = self._smooth_boundary(driver0)
        self.add(0.0, driver0)
        self.time_h = 0.0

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
                    smooth(box[c : c + self.channel_chunk], self.block),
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

    def boundary_at(self, t: float) -> torch.Tensor:
        """The boundary tiles at ``t`` hours, linear in time between driver states."""
        if not self.hours[0] <= t <= self.hours[-1]:
            raise ValueError(
                f"no boundary driver around +{t:.2f} h (drivers at {self.hours} h)"
            )
        lo = max(h for h in self.hours if h <= t)
        hi = min(h for h in self.hours if h >= t)
        if hi == lo:
            return self.by_hour[lo]
        a = (t - lo) / (hi - lo)
        return (1.0 - a) * self.by_hour[lo] + a * self.by_hour[hi]

    def __call__(self, gathered: torch.Tensor) -> torch.Tensor:
        values = self.boundary_at(self.time_h)
        lead = gathered.shape[:-3]
        if lead[-1] != values.shape[0]:
            raise ValueError(
                "the anchored boundary needs every input channel in one halo call "
                "(run with --halo-channel-chunk 0)"
            )
        return values.expand(*lead, *values.shape[-3:])
