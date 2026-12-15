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
"""Regional runs: a rectangle of tiles on a "plane" of one or two cube faces.

``RegionalTileTopology`` is the ``TileTopology`` of a run that predicts only the tiles
of a region (``active_tiles``). The functions place cube-face data on a region plane
and back; ``RingPiece`` is a rectangle the anchored ring is smoothed on.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property
from typing import TypeAlias

import torch

from screamcast.distributed_halo import Tile, TileTopology

# A regional run's region is a rectangle on a "plane": one face, or an equatorial face
# (0-3) and one neighbour joined across their shared edge: the next equatorial face to
# the east (rows line up one to one), the north polar face 5 (its edge that meets
# equatorial face f's north edge lies there after f quarter turns) or the south polar
# face 4 (below face f after -f quarter turns). Each block is ``(face, block row, block
# col, k)``: the face's data sits in the plane as ``torch.rot90(data, k)``. The first
# block is the plane's base face; below a south join it sits at block row 1.
# tests/test_regional.py checks the joins on the grid.
PlaneBlock: TypeAlias = tuple[int, int, int, int]
NORTH_POLAR_FACE = 5
SOUTH_POLAR_FACE = 4
# (normal, row direction, column direction) of each face of ne1024pg2: pixel (p, q) of
# a face lies toward normal + x_p row + y_q column, x and y running from -1 to 1 along
# the face. Rows run north on the equatorial faces. tests/test_regional.py checks them on
# the grid.
FACE_AXES = (
    ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (0, 0, 1), (-1, 0, 0)),
    ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    ((0, -1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
)


def plane_blocks(
    face: int, north: bool = False, east: bool = False, south: bool = False
) -> list[PlaneBlock]:
    """The faces of the plane based on ``face``, with its north, east or south
    neighbour."""
    if north + east + south > 1:
        raise ValueError("a region plane joins one neighbour, north, east or south")
    if (north or east or south) and not 0 <= face < 4:
        raise ValueError(f"only an equatorial face (0-3) joins a neighbour, not {face}")
    if south:
        return [(face, 1, 0, 0), (SOUTH_POLAR_FACE, 0, 0, -face % 4)]
    blocks = [(face, 0, 0, 0)]
    if east:
        blocks.append(((face + 1) % 4, 0, 1, 0))
    if north:
        blocks.append((NORTH_POLAR_FACE, 1, 0, face))
    return blocks


def base_offset(blocks: list[PlaneBlock], n: int) -> tuple[int, int]:
    """Plane position of the base face's ``(0, 0)``, ``n`` per face side: a
    ``--region`` spec counts from there, so a south join's rows are negative."""
    _, br, bc, _ = blocks[0]
    return br * n, bc * n


def tile_corners(tile: Tile, tiles_per_dim: int) -> set[tuple[int, int, int]]:
    """The four corners of ``tile`` as integer points of the cube ``[-T, T]^3`` (``T``
    tiles per face side), from ``FACE_AXES``: tiles of any faces touch where they share
    a corner. The equiangular grid puts a face's tile edges at the same angles on every
    face, so the integer lattice labels the shared edges alike."""
    face, ti, tj = tile
    t = tiles_per_dim
    normal, row, col = FACE_AXES[face]
    return {
        tuple(
            t * a + (2 * r - t) * b + (2 * c - t) * d
            for a, b, d in zip(normal, row, col)
        )
        for r in (ti, ti + 1)
        for c in (tj, tj + 1)
    }


def touching_tiles(tiles: list[Tile], tiles_per_dim: int) -> list[Tile]:
    """The tiles, not in ``tiles``, that share an edge or a corner with one of them, on
    any face (sorted)."""
    own = set(tiles)
    corners = set().union(*(tile_corners(t, tiles_per_dim) for t in tiles))
    return [
        t
        for t in itertools.product(range(6), range(tiles_per_dim), range(tiles_per_dim))
        if t not in own and tile_corners(t, tiles_per_dim) & corners
    ]


def region_plane_for(tiles: list[Tile], tiles_per_dim: int) -> list[PlaneBlock]:
    """The plane (``plane_blocks``) of a region made of ``tiles``.

    Tiles on two faces: the equatorial face joined to that neighbour. Tiles on one
    face: that face, unless the region is flush with an equatorial face's north, east or
    west edge, where its one-tile ring lies on the neighbour; the plane then joins that
    neighbour (the west neighbour as the base of an east join). The ring of a region
    flush with a south edge, with two edges (a cube corner) or with a polar face's edge
    is not on any plane; ``TileTopology.ring_tiles`` then takes it from every face it
    touches.
    """
    faces = sorted({f for f, _, _ in tiles})
    if len(faces) == 1:
        face, last = faces[0], tiles_per_dim - 1
        if face < 4:
            if any(i == last for _, i, _ in tiles):
                return plane_blocks(face, north=True)
            if any(j == last for _, _, j in tiles):
                return plane_blocks(face, east=True)
            if any(j == 0 for _, _, j in tiles):
                return plane_blocks((face - 1) % 4, east=True)
        return plane_blocks(face)
    if len(faces) == 2:
        a, b = faces
        if b == NORTH_POLAR_FACE and a < 4:
            return plane_blocks(a, north=True)
        if b == SOUTH_POLAR_FACE and a < 4:
            return plane_blocks(a, south=True)
        if b < 4 and (a + 1) % 4 == b:
            return plane_blocks(a, east=True)
        if b < 4 and (b + 1) % 4 == a:
            return plane_blocks(b, east=True)
    raise ValueError(
        f"active tiles span faces {faces}: need one face, or an equatorial face "
        "and its east neighbour or a polar face"
    )


def plane_shape(blocks: list[PlaneBlock], n: int) -> tuple[int, int]:
    """Rows and columns of the plane, ``n`` per face side."""
    return (
        n * (1 + max(br for _, br, _, _ in blocks)),
        n * (1 + max(bc for _, _, bc, _ in blocks)),
    )


def rot_position(p: int, q: int, n: int, k: int) -> tuple[int, int]:
    """Where element ``(p, q)`` of an ``n x n`` array lands in ``torch.rot90(a, k)``."""
    for _ in range(k % 4):
        p, q = n - 1 - q, p
    return p, q


def to_plane(
    blocks: list[PlaneBlock], face: int, p: int, q: int, n: int
) -> tuple[int, int]:
    """Plane position of ``(p, q)`` on ``face`` (``n`` per face side)."""
    for f, br, bc, k in blocks:
        if f == face:
            a, b = rot_position(p, q, n, k)
            return br * n + a, bc * n + b
    raise ValueError(f"face {face} is not in the plane {blocks}")


def from_plane(
    blocks: list[PlaneBlock], P: int, Q: int, n: int
) -> tuple[int, int, int]:
    """``(face, p, q)`` at plane position ``(P, Q)``."""
    for f, br, bc, k in blocks:
        if P // n == br and Q // n == bc and P >= 0 and Q >= 0:
            return (f, *rot_position(P - br * n, Q - bc * n, n, -k))
    raise ValueError(f"plane position {(P, Q)} lies outside the plane {blocks}")


def faces_to_plane(x: torch.Tensor, blocks: list[PlaneBlock]) -> torch.Tensor:
    """``(..., 6, n, n)`` face-major fields as the ``(..., rows, cols)`` plane."""
    n = x.shape[-1]
    out = x.new_zeros(*x.shape[:-3], *plane_shape(blocks, n))
    for f, br, bc, k in blocks:
        out[..., br * n : (br + 1) * n, bc * n : (bc + 1) * n] = torch.rot90(
            x[..., f, :, :], k, dims=(-2, -1)
        )
    return out


def plane_parts(
    blocks: list[PlaneBlock], box: tuple[int, int, int, int], n: int
) -> list[tuple[int, tuple[int, int, int, int], tuple[int, int, int, int], int]]:
    """The plane rectangle ``box = (r0, r1, c0, c1)`` split by face:
    ``(face, face rows/cols (half-open), plane rows/cols, k)``; the plane part is the
    face part turned ``k`` quarter turns (``torch.rot90(face part, k)``)."""
    r0, r1, c0, c1 = box
    rows, cols = plane_shape(blocks, n)
    if not (0 <= r0 < r1 <= rows and 0 <= c0 < c1 <= cols):
        raise ValueError(f"box {box} is not inside the plane ({rows} x {cols})")
    parts = []
    for f, br, bc, k in blocks:
        pr0, pr1 = max(r0, br * n), min(r1, (br + 1) * n)
        pc0, pc1 = max(c0, bc * n), min(c1, (bc + 1) * n)
        if pr0 >= pr1 or pc0 >= pc1:
            continue
        corners = [
            rot_position(a - br * n, b - bc * n, n, -k)
            for a in (pr0, pr1 - 1)
            for b in (pc0, pc1 - 1)
        ]
        fr = [p for p, _ in corners]
        fc = [q for _, q in corners]
        parts.append(
            (
                f,
                (min(fr), max(fr) + 1, min(fc), max(fc) + 1),
                (pr0, pr1, pc0, pc1),
                k,
            )
        )
    return parts


@dataclass(frozen=True)
class RingPiece:
    """A rectangle of tiles on one plane that the anchored ring is smoothed on: plane
    pixels ``origin`` to ``origin + size`` of ``blocks``. ``tiles`` are the ring tiles
    it supplies (in ``ring_tiles`` order)."""

    blocks: tuple[PlaneBlock, ...]
    origin: tuple[int, int]
    size: tuple[int, int]
    tiles: tuple[Tile, ...]


@dataclass(frozen=True, kw_only=True)
class RegionalTileTopology(TileTopology):
    """A ``TileTopology`` restricted to a region: only ``active_tiles`` are predicted
    and distributed over the ranks, in the given order; ``global_tiles``,
    ``total_tiles`` and ``local_tiles`` refer to them. The region must be a full
    rectangle of tiles on a region plane (one face, or an equatorial face joined to its
    east, north or south neighbour, see ``region_plane_for``). Its ``ring_tiles`` are
    the tiles that touch it, on the plane or, at a face edge the plane does not cross,
    on the faces beyond; the ring is not predicted, it only supplies the halo sources
    at the region boundary.
    """

    active_tiles: tuple[Tile, ...]

    def __post_init__(self) -> None:
        if self.face_size % self.tile_size != 0:
            raise ValueError(
                f"face_size={self.face_size} must be divisible by tile_size={self.tile_size}"
            )
        # region_box validates the rectangle.
        self.region_box  # noqa: B018
        super().__post_init__()

    @property
    def total_tiles(self) -> int:
        return len(self.active_tiles)

    @property
    def is_regional(self) -> bool:
        return True

    @property
    def global_tiles(self) -> list[Tile]:
        """Predicted tiles in rank order: the active tiles."""
        return list(self.active_tiles)

    @cached_property
    def region_plane(self) -> list[PlaneBlock]:
        """The plane (``plane_blocks``) the active tiles lie on."""
        return region_plane_for(list(self.active_tiles), self.tiles_per_dim)

    def tile_plane_position(
        self, tile: Tile, blocks: list[PlaneBlock] | None = None
    ) -> tuple[int, int, int]:
        """``(row, col, k)`` of ``tile`` on the plane ``blocks`` (default the region
        plane) in tile units; its data lies there turned ``k`` quarter turns."""
        face, ti, tj = tile
        if blocks is None:
            blocks = self.region_plane
        for f, _, _, k in blocks:
            if f == face:
                return (*to_plane(blocks, face, ti, tj, self.tiles_per_dim), k)
        raise ValueError(f"tile {tile} is not on the plane {blocks}")

    @cached_property
    def region_box(self) -> tuple[int, int, int, int, int]:
        """``(face, i0, i1, j0, j1)``: the active region in tile units (half-open) of
        the plane based on ``face`` (``i1`` or ``j1`` beyond the face's tiles reach into
        its north or east neighbour)."""
        tiles = self.active_tiles
        blocks = self.region_plane
        pos = [self.tile_plane_position(t)[:2] for t in tiles]
        i0 = min(i for i, _ in pos)
        i1 = max(i for i, _ in pos) + 1
        j0 = min(j for _, j in pos)
        j1 = max(j for _, j in pos) + 1
        if sorted(pos) != sorted(
            itertools.product(range(i0, i1), range(j0, j1))
        ) or len(set(tiles)) != len(tiles):
            raise ValueError("active tiles must be a full rectangle without repeats")
        return blocks[0][0], i0, i1, j0, j1

    @property
    def region_spec(self) -> str:
        """The region as a ``--region`` spec, ``face,i0,i1,j0,j1`` counted from the base
        face's ``(0, 0)`` (``base_offset``)."""
        face, i0, i1, j0, j1 = self.region_box
        di, dj = base_offset(self.region_plane, self.tiles_per_dim)
        return f"{face},{i0 - di},{i1 - di},{j0 - dj},{j1 - dj}"

    @cached_property
    def ring_on_plane(self) -> bool:
        """Whether the one-tile ring around the region lies on the region plane."""
        _, i0, i1, j0, j1 = self.region_box
        rows, cols = plane_shape(self.region_plane, self.tiles_per_dim)
        return i0 >= 1 and j0 >= 1 and i1 <= rows - 1 and j1 <= cols - 1

    @cached_property
    def ring_tiles(self) -> list[Tile]:
        """The tiles that touch the region: the one-tile ring around it, row-major on
        the plane, or, when that ring leaves the plane (a region flush with a south
        edge, a polar face's edge or at a cube corner), every tile of any face sharing
        an edge or corner with it (``touching_tiles``, sorted)."""
        if not self.ring_on_plane:
            return touching_tiles(list(self.active_tiles), self.tiles_per_dim)
        _, i0, i1, j0, j1 = self.region_box
        return [
            from_plane(self.region_plane, i, j, self.tiles_per_dim)
            for i in range(i0 - 1, i1 + 1)
            for j in range(j0 - 1, j1 + 1)
            if not (i0 <= i < i1 and j0 <= j < j1)
        ]

    @cached_property
    def ring_pieces(self) -> list[RingPiece]:
        """The rectangles the anchored ring is smoothed on: the region and its ring on
        the plane, or, for a ring off the plane, on each face it reaches the smallest
        rectangle of tiles holding the region's and the ring's tiles there (it may hold
        other tiles too, ``boundary_tiles``)."""
        ts = self.tile_size
        if self.ring_on_plane:
            _, i0, i1, j0, j1 = self.region_box
            return [
                RingPiece(
                    blocks=tuple(self.region_plane),
                    origin=((i0 - 1) * ts, (j0 - 1) * ts),
                    size=((i1 - i0 + 2) * ts, (j1 - j0 + 2) * ts),
                    tiles=tuple(self.ring_tiles),
                )
            ]
        everything = [*self.active_tiles, *self.ring_tiles]
        pieces = []
        for face in sorted({f for f, _, _ in self.ring_tiles}):
            rows = [i for f, i, _ in everything if f == face]
            cols = [j for f, _, j in everything if f == face]
            pieces.append(
                RingPiece(
                    blocks=((face, 0, 0, 0),),
                    origin=(min(rows) * ts, min(cols) * ts),
                    size=(
                        (max(rows) - min(rows) + 1) * ts,
                        (max(cols) - min(cols) + 1) * ts,
                    ),
                    tiles=tuple(t for t in self.ring_tiles if t[0] == face),
                )
            )
        return pieces

    @cached_property
    def boundary_tiles(self) -> list[Tile]:
        """``ring_tiles``, then the other tiles outside the region that a ring piece
        holds: the tiles an anchored ring needs the driver on."""
        if self.ring_on_plane:
            return list(self.ring_tiles)
        ts = self.tile_size
        known = {*self.active_tiles, *self.ring_tiles}
        extra = [
            (piece.blocks[0][0], i, j)
            for piece in self.ring_pieces
            for i in range(
                piece.origin[0] // ts, (piece.origin[0] + piece.size[0]) // ts
            )
            for j in range(
                piece.origin[1] // ts, (piece.origin[1] + piece.size[1]) // ts
            )
            if (piece.blocks[0][0], i, j) not in known
        ]
        return [*self.ring_tiles, *extra]

    def region_pixel_box(self) -> tuple[int, int, int, int, int]:
        """``(face, r0, r1, c0, c1)``: the region in plane pixels (half-open)."""
        face, i0, i1, j0, j1 = self.region_box
        ts = self.tile_size
        return face, i0 * ts, i1 * ts, j0 * ts, j1 * ts

    def tiles_to_box(
        self,
        x: torch.Tensor,
        tiles: list[Tile],
        origin: tuple[int, int],
        size: tuple[int, int],
        blocks: list[PlaneBlock] | None = None,
    ) -> torch.Tensor:
        """Place ``(..., len(tiles), ts, ts)`` tiles into a ``(..., *size)`` box whose
        pixel (0, 0) is pixel ``origin`` of the plane ``blocks`` (default the region
        plane); the parts of tiles outside are dropped."""
        ts = self.tile_size
        out = x.new_zeros(*x.shape[:-3], *size)
        for n, tile in enumerate(tiles):
            ti, tj, k = self.tile_plane_position(tile, blocks)
            r, c = ti * ts - origin[0], tj * ts - origin[1]
            rs, cs = max(r, 0), max(c, 0)
            re, ce = min(r + ts, size[0]), min(c + ts, size[1])
            if rs < re and cs < ce:
                data = x[..., n, :, :]
                if k:
                    data = torch.rot90(data, k, dims=(-2, -1))
                out[..., rs:re, cs:ce] = data[..., rs - r : re - r, cs - c : ce - c]
        return out

    def box_to_tiles(
        self,
        box: torch.Tensor,
        tiles: list[Tile],
        origin: tuple[int, int],
        blocks: list[PlaneBlock] | None = None,
    ) -> torch.Tensor:
        """Cut ``(..., len(tiles), ts, ts)`` tiles out of a ``(..., H, W)`` box whose
        pixel (0, 0) is pixel ``origin`` of the plane ``blocks`` (default the region
        plane); tile pixels outside the box are 0."""
        ts = self.tile_size
        H, W = box.shape[-2:]
        out = box.new_zeros(*box.shape[:-2], len(tiles), ts, ts)
        for n, tile in enumerate(tiles):
            ti, tj, k = self.tile_plane_position(tile, blocks)
            r, c = ti * ts - origin[0], tj * ts - origin[1]
            rs, cs = max(r, 0), max(c, 0)
            re, ce = min(r + ts, H), min(c + ts, W)
            if rs < re and cs < ce:
                if k:
                    # in the plane's orientation, then turned back to the tile's
                    data = box.new_zeros(*box.shape[:-2], ts, ts)
                    data[..., rs - r : re - r, cs - c : ce - c] = box[..., rs:re, cs:ce]
                    out[..., n, :, :] = torch.rot90(data, -k, dims=(-2, -1))
                else:
                    out[..., n, rs - r : re - r, cs - c : ce - c] = box[
                        ..., rs:re, cs:ce
                    ]
        return out
