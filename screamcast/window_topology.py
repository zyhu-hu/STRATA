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
"""Regional runs: a rectangle of tiles inside one cube face.

``WindowTileTopology`` is the ``TileTopology`` of a run that predicts only the tiles
of a window, a rectangle of tiles whose one-tile frame of boundary tiles lies on the same
face.
``centered_window`` places an ``N x M``-tile window around the center of
``WINDOW_FACE``, which the rotated grid of ``screamcast.grid_rotation`` puts on the window's
center;
``WindowTileTopology.centered`` is the topology of that window.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from screamcast.distributed_halo import Tile, TileTopology

# The face a --window-tiles window is centered on (an equatorial face; the rotated grid
# of screamcast.grid_rotation puts its center on the window's center). Its rows run north and
# its columns east.
WINDOW_FACE = 3

Window = tuple[int, int, int, int, int]  # (face, i0, i1, j0, j1), tiles, half-open


def centered_window(n_rows: int, n_cols: int, tiles_per_dim: int) -> Window:
    """The ``n_rows x n_cols``-tile window around the center of ``WINDOW_FACE``: first
    row ``(tiles_per_dim - n_rows) // 2``, first column likewise. With an odd count on
    an even face (or the reverse) the window sits half a tile off center toward the
    lower index: south for rows, west for columns. The window and its boundary
    tiles must fit inside the face: ``1 <= n_rows, n_cols <= tiles_per_dim - 2``."""
    limit = tiles_per_dim - 2
    if not (1 <= n_rows <= limit and 1 <= n_cols <= limit):
        raise ValueError(
            f"--window-tiles {n_rows},{n_cols}: a window with its boundary tiles must "
            f"fit in a face of {tiles_per_dim} x {tiles_per_dim} tiles (1 to {limit} "
            "per side)"
        )
    i0 = (tiles_per_dim - n_rows) // 2
    j0 = (tiles_per_dim - n_cols) // 2
    return WINDOW_FACE, i0, i0 + n_rows, j0, j0 + n_cols


def centered_outer_box(
    n_rows: int, n_cols: int, *, tile_size: int, face_size: int
) -> Window:
    """``outer_pixel_box()`` of ``WindowTileTopology.centered(n_rows, n_cols, ...)``,
    without building the topology."""
    face, i0, i1, j0, j1 = centered_window(n_rows, n_cols, face_size // tile_size)
    ts = tile_size
    return face, (i0 - 1) * ts, (i1 + 1) * ts, (j0 - 1) * ts, (j1 + 1) * ts


def check_valid_boxes(
    boxes: dict[str, list[int] | None], needed: Window | None
) -> None:
    """Refuse a store that lacks what a run reads. ``boxes``: each store's
    ``valid_box`` attribute (None: a complete store); ``needed``: the outer pixel box of
    a window run (``centered_outer_box``), None for a global run."""
    for path, box in boxes.items():
        if box is None:
            continue
        if needed is None:
            raise ValueError(
                f"{path} holds only the box {list(box)} (face, rows, columns in pixels) "
                "and a global run (no --window-tiles) needs complete stores: rebuild "
                "it without build_stores.py --window-tiles"
            )
        face, r0, r1, c0, c1 = box
        f, a0, a1, b0, b1 = needed
        if not (f == face and r0 <= a0 and a1 <= r1 and c0 <= b0 and b1 <= c1):
            raise ValueError(
                f"--window-tiles: {path} holds only the box {list(box)} (face, rows, "
                f"columns in pixels); the run needs {list(needed)}: rebuild it with "
                "build_stores.py --window-tiles and --tile-size whose box covers this "
                "run's, or without --window-tiles"
            )


@dataclass(frozen=True, kw_only=True)
class WindowTileTopology(TileTopology):
    """A ``TileTopology`` restricted to a window: only the tiles of ``window`` (``(face,
    i0, i1, j0, j1)``, tiles, half-open) are predicted and distributed over the ranks,
    row-major; ``global_tiles``, ``total_tiles`` and ``local_tiles`` refer to them.
    ``boundary_tiles`` are the one-tile frame around the window on the same face: not
    predicted, they only supply the halo sources at the window edge. Boxes are in pixels
    of the face."""

    window: Window

    def __post_init__(self) -> None:
        if self.face_size % self.tile_size != 0:
            raise ValueError(
                f"face_size={self.face_size} must be divisible by tile_size={self.tile_size}"
            )
        face, i0, i1, j0, j1 = self.window
        last = self.tiles_per_dim - 1
        if not (
            0 <= face < self.n_faces and 1 <= i0 < i1 <= last and 1 <= j0 < j1 <= last
        ):
            raise ValueError(
                f"window {self.window}: the window and its boundary tiles must lie inside "
                f"one face of {self.tiles_per_dim} x {self.tiles_per_dim} tiles"
            )
        super().__post_init__()

    @classmethod
    def centered(cls, n_rows: int, n_cols: int, **kwargs) -> WindowTileTopology:
        """The topology of the ``n_rows x n_cols``-tile window centered on
        ``WINDOW_FACE`` (``centered_window``); ``kwargs`` are the ``TileTopology``
        arguments."""
        tiles_per_dim = kwargs["face_size"] // kwargs["tile_size"]
        return cls(**kwargs, window=centered_window(n_rows, n_cols, tiles_per_dim))

    @property
    def total_tiles(self) -> int:
        _, i0, i1, j0, j1 = self.window
        return (i1 - i0) * (j1 - j0)

    @property
    def global_tiles(self) -> list[Tile]:
        """Predicted tiles in rank order: the window, row-major."""
        face, i0, i1, j0, j1 = self.window
        return [(face, i, j) for i in range(i0, i1) for j in range(j0, j1)]

    @property
    def boundary_tiles(self) -> list[Tile]:
        """The one-tile frame around the window, row-major."""
        face, i0, i1, j0, j1 = self.window
        return [
            (face, i, j)
            for i in range(i0 - 1, i1 + 1)
            for j in range(j0 - 1, j1 + 1)
            if not (i0 <= i < i1 and j0 <= j < j1)
        ]

    def window_pixel_box(self) -> Window:
        """``(face, r0, r1, c0, c1)``: the window in pixels (half-open)."""
        face, i0, i1, j0, j1 = self.window
        ts = self.tile_size
        return face, i0 * ts, i1 * ts, j0 * ts, j1 * ts

    def outer_pixel_box(self) -> Window:
        """The window plus its boundary tiles, ``(face, r0, r1, c0, c1)`` in pixels
        (half-open)."""
        face, r0, r1, c0, c1 = self.window_pixel_box()
        ts = self.tile_size
        return face, r0 - ts, r1 + ts, c0 - ts, c1 + ts

    def outer_box(self, x: torch.Tensor) -> torch.Tensor:
        """A copy of the window and its boundary tiles cut out of ``(..., 6, n, n)`` face-major
        fields (a copy, so the fields can be freed)."""
        face, r0, r1, c0, c1 = self.outer_pixel_box()
        return x[..., face, r0:r1, c0:c1].clone()

    def _tile_offsets(self, tiles: list[Tile], origin: tuple[int, int]):
        face = self.window[0]
        ts = self.tile_size
        for tile in tiles:
            f, ti, tj = tile
            if f != face:
                raise ValueError(f"tile {tile} is not on the window's face {face}")
            yield ti * ts - origin[0], tj * ts - origin[1]

    def tiles_to_box(
        self,
        x: torch.Tensor,
        tiles: list[Tile],
        origin: tuple[int, int],
        size: tuple[int, int],
    ) -> torch.Tensor:
        """Place ``(..., len(tiles), ts, ts)`` tiles into a ``(..., *size)`` box whose
        pixel (0, 0) is pixel ``origin`` of the window's face; the parts of tiles
        outside are dropped."""
        ts = self.tile_size
        out = x.new_zeros(*x.shape[:-3], *size)
        for n, (r, c) in enumerate(self._tile_offsets(tiles, origin)):
            rs, cs = max(r, 0), max(c, 0)
            re, ce = min(r + ts, size[0]), min(c + ts, size[1])
            if rs < re and cs < ce:
                out[..., rs:re, cs:ce] = x[..., n, rs - r : re - r, cs - c : ce - c]
        return out

    def box_to_tiles(
        self, box: torch.Tensor, tiles: list[Tile], origin: tuple[int, int]
    ) -> torch.Tensor:
        """Cut ``(..., len(tiles), ts, ts)`` tiles out of a ``(..., H, W)`` box whose
        pixel (0, 0) is pixel ``origin`` of the window's face; tile pixels outside the
        box are 0."""
        ts = self.tile_size
        H, W = box.shape[-2:]
        out = box.new_zeros(*box.shape[:-2], len(tiles), ts, ts)
        for n, (r, c) in enumerate(self._tile_offsets(tiles, origin)):
            rs, cs = max(r, 0), max(c, 0)
            re, ce = min(r + ts, H), min(c + ts, W)
            if rs < re and cs < ce:
                out[..., n, rs - r : re - r, cs - c : ce - c] = box[..., rs:re, cs:ce]
        return out
