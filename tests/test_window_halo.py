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
"""Regional window rollout: the window's position and its driver boundary.

The toy grid is a real gnomonic equiangular cube with its halo extension, so the KNN
halo copies intra-face points exactly as on ne1024pg2, in ne1024pg2's face layout
(equatorial faces: rows north, columns east; face 5 the north pole). Windows are
centered on face 3. The expectations are a closed-form blend of
the drivers and equality with a global run.
"""

import pytest
import torch

from screamcast.distributed_halo import (
    DistributedTileKNNHaloPadding_AllGather,
    NormalizedHaloAdjoint,
    TileTopology,
)
from screamcast.drivers import build_driver_boundary
from screamcast.window._halo import DriverBoundary, WindowHaloPadding, smooth
from screamcast.window._topology import (
    WINDOW_FACE,
    WindowTileTopology,
    centered_outer_box,
    centered_window,
)
from tests.toy_cube import cube_latlon

FACE, TILE, HALO, PAD = 192, 32, 4, 8  # 6 x 6 tiles per face
CPU = torch.device("cpu")
SIZES = [(4, 4), (3, 2), (1, 4)]


@pytest.fixture(params=SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def size(request):
    return request.param


@pytest.fixture(scope="module")
def grid():
    return cube_latlon(FACE, PAD)


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    def all_gather(tensor_list, x, group=None):
        tensor_list[0].copy_(x)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(torch.distributed, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **k: None)


def _topology(size: tuple[int, int] | None, world_size=1, rank=0) -> TileTopology:
    """The topology of an ``N x M``-tile window centered on face 3 (``None``:
    global)."""
    kw = dict(
        world_size=world_size,
        rank=rank,
        face_size=FACE,
        tile_size=TILE,
        halo_width=HALO,
    )
    if size:
        return WindowTileTopology(**kw, window=centered_window(*size, FACE // TILE))
    return TileTopology(**kw)


def _halo(topology, grid):
    """The window's halo exchange, or for a global topology the KNN halo with one
    neighbour, which copies the points of a tile's own face."""
    lat, lon = grid
    if isinstance(topology, WindowTileTopology):
        # the positions on the window and its boundary tiles, as a window grid has them
        interior = (..., slice(PAD, PAD + FACE), slice(PAD, PAD + FACE))
        return WindowHaloPadding.from_box(
            topology=topology,
            lat=_box(topology, lat[interior]),
            lon=_box(topology, lon[interior]),
            device=torch.device("cpu"),
        )
    return DistributedTileKNNHaloPadding_AllGather.from_padded_face_grid(
        topology=topology,
        k=1,
        lon=lon,
        lat=lat,
        pad_width_data=PAD,
        device=torch.device("cpu"),
    )


def _box(topology: WindowTileTopology, faces: torch.Tensor) -> torch.Tensor:
    """The window and its boundary tiles cut out of ``(..., 6, F, F)`` face-major
    fields: what a window's grid file and stores hold."""
    face, r0, r1, c0, c1 = topology.outer_pixel_box()
    return faces[..., face, r0:r1, c0:c1].clone()


def _tiles(field: torch.Tensor, tiles) -> torch.Tensor:
    """``(C, 6, F, F)`` -> ``(1, C, len(tiles), ts, ts)``."""
    return torch.stack(
        [
            field[:, f, i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE]
            for f, i, j in tiles
        ],
        dim=1,
    ).unsqueeze(0)


@pytest.mark.parametrize("world_size, rank", [(1, 0), (2, 0), (2, 1)])
def test_padded_window_tiles_are_cut_out_of_the_face(
    grid, size, world_size, rank, monkeypatch
):
    """On every rank, with the field in the boundary tiles, every padded local tile is
    the face's field around the tile, bit for bit, and its positions are the grid's.
    With zero boundary tiles the padding is ``regrid`` (the copy the adjoint
    transposes) of the window's pixels."""
    topo = _topology(size, world_size, rank)
    halo = _halo(topo, grid)
    field = torch.randn(3, 6, FACE, FACE)
    window = _tiles(field, topo.global_tiles)

    def all_gather(tensor_list, x, group=None):  # every rank's tiles, in rank order
        for t, part in zip(tensor_list, window.chunk(world_size, dim=-3)):
            t.copy_(part)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    x = _tiles(field, topo.local_tiles)
    halo.boundary_source = lambda gathered: _tiles(field, topo.boundary_tiles)
    padded = halo(x)
    for k, (f, i, j) in enumerate(topo.local_tiles):
        rows = slice(i * TILE - HALO, (i + 1) * TILE + HALO)
        cols = slice(j * TILE - HALO, (j + 1) * TILE + HALO)
        assert torch.equal(padded[0, :, k], field[:, f, rows, cols])
        on_grid = (
            f,
            slice(PAD + rows.start, PAD + rows.stop),
            slice(PAD + cols.start, PAD + cols.stop),
        )
        assert torch.equal(halo.lat_deg[k], grid[0][on_grid])
        assert torch.equal(halo.lon_deg[k], grid[1][on_grid])
    halo.boundary_source = lambda gathered: torch.zeros(
        1, 3, len(topo.boundary_tiles), TILE, TILE
    )
    regrid = halo.regrid(window.reshape(1, 3, -1)).reshape(padded.shape)
    assert torch.equal(halo(x), regrid)


@pytest.mark.parametrize("n", [2, 4])
def test_smooth_keeps_a_linear_ramp_between_the_edge_block_centers(n):
    """The block means of a linear ramp are its values at the block centers, and
    cell-centered bilinear upsampling gives the ramp back between the first and last
    block centers (pixels n // 2 to size - 1 - n // 2). A constant stays constant."""
    H, W = 4 * n, 6 * n
    rows = torch.arange(H, dtype=torch.float64)[:, None]
    cols = torch.arange(W, dtype=torch.float64)[None, :]
    ramp = (2.0 * rows - 0.5 * cols + 3.0).expand(2, H, W)
    inner = (..., slice(n // 2, H - n // 2), slice(n // 2, W - n // 2))
    torch.testing.assert_close(smooth(ramp, n)[inner], ramp[inner], rtol=0, atol=1e-12)
    const = torch.full((3, H, W), 1.25)
    torch.testing.assert_close(smooth(const, n), const, rtol=0, atol=1e-6)


def test_the_window_halo_adjoint_is_the_transpose_and_drops_the_boundary(grid, size):
    """<A x, y> = <x, A^T y> for the copy A of the window's pixels into the padded
    tiles; the normalized adjoint returns a constant unchanged, and returns nothing
    for what lies over the boundary tiles."""
    topo = _topology(size)
    halo = _halo(topo, grid)
    unpad = NormalizedHaloAdjoint(halo)
    p = topo.padded_tile_size
    x = torch.randn(1, 2, topo.tiles_per_rank, TILE, TILE, dtype=torch.float64)
    y = torch.randn(1, 2, topo.tiles_per_rank, p, p)
    ax = halo.regrid(x.reshape(1, 2, -1)).reshape(y.shape)
    aty = (unpad(y) * unpad.weights).double()
    torch.testing.assert_close((ax * y).sum(), (x * aty).sum(), rtol=1e-5, atol=0)
    out = unpad(torch.full_like(y, 7.25))
    torch.testing.assert_close(out, torch.full_like(out, 7.25), rtol=1e-6, atol=0)
    # padded tiles that are 1 over the boundary tiles and 0 over the window
    halo.boundary_source = lambda gathered: torch.ones(
        1, 2, len(topo.boundary_tiles), TILE, TILE
    )
    over_boundary = halo(torch.zeros(1, 2, topo.tiles_per_rank, TILE, TILE))
    assert over_boundary.sum() > 0
    assert torch.count_nonzero(unpad(over_boundary)) == 0


def test_window_tiles_center_the_window_on_face_3():
    assert centered_window(4, 4, 6) == (WINDOW_FACE, 1, 5, 1, 5)
    assert centered_window(2, 2, 6) == (WINDOW_FACE, 2, 4, 2, 4)  # exactly centered
    # odd counts on an even face: half a tile toward the lower index
    assert centered_window(3, 1, 6) == (WINDOW_FACE, 1, 4, 2, 3)
    assert centered_window(14, 14, 16) == (WINDOW_FACE, 1, 15, 1, 15)
    for n, m in ((5, 4), (4, 5), (0, 2), (2, 0), (15, 1)):
        with pytest.raises(ValueError, match="must\\s+fit"):
            centered_window(n, m, 6 if max(n, m) < 15 else 16)


def test_the_centered_topology_holds_the_centered_window():
    kw = dict(world_size=1, rank=0, face_size=FACE, tile_size=TILE, halo_width=HALO)
    topology = WindowTileTopology.centered(3, 1, **kw)
    assert topology.window == centered_window(3, 1, 6) == (WINDOW_FACE, 1, 4, 2, 3)


def test_the_outer_box_of_a_run_without_its_topology(size):
    kw = dict(world_size=1, rank=0, face_size=FACE, tile_size=TILE, halo_width=HALO)
    box = centered_outer_box(*size, tile_size=TILE, face_size=FACE)
    assert box == WindowTileTopology.centered(*size, **kw).outer_pixel_box()


class _StencilModel:
    """Deterministic local 'network': a fixed nonlinear 5-point stencil on the padded
    tile (edges replicated), so each tile's output depends on its whole halo."""

    def __call__(self, x):
        xp = torch.nn.functional.pad(
            x.reshape(-1, 1, *x.shape[-2:]), (1, 1, 1, 1), mode="replicate"
        ).reshape(*x.shape[:-2], x.shape[-2] + 2, x.shape[-1] + 2)
        c = xp[..., 1:-1, 1:-1]
        lap = (
            xp[..., :-2, 1:-1]
            + xp[..., 2:, 1:-1]
            + xp[..., 1:-1, :-2]
            + xp[..., 1:-1, 2:]
        )
        return c + 0.2 * (lap - 4 * c) + 0.05 * torch.tanh(xp[..., 2:, 2:]) - 0.01 * c


def _field(channels=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(channels, 6, FACE, FACE, generator=g)


def _boundary_slices(field, topo):
    """The boundary tiles of a face-major field ``(C, 6, F, F)``: ``(C, n_boundary, ts, ts)``."""
    return _tiles(field, topo.boundary_tiles)[0]


def _driver_boundary(size, ic, drivers, smooth_px):
    """The driver boundary with the IC and the drivers given as face-major fields."""
    topo = _topology(size)
    boundary = DriverBoundary(
        topology=topo,
        ic_box=_box(topo, ic),
        driver0=_box(topo, drivers[0.0]),
        smooth_px=smooth_px,
        device=torch.device("cpu"),
    )
    for h, field in drivers.items():
        if h:
            boundary.add(h, _box(topo, field))
    return topo, boundary


@pytest.mark.parametrize("world_size, rank", [(1, 0), (2, 1)])
def test_padded_tiles_cuts_a_box_field_around_each_local_tile(
    grid, size, world_size, rank
):
    """A field given on the box of the window and its boundary tiles (a static field
    of a grid file) comes back as the face's field around each local tile."""
    topo = _topology(size, world_size, rank)
    halo = _halo(topo, grid)
    field = torch.randn(6, FACE, FACE)
    padded = halo.padded_tiles(_box(topo, field))
    assert padded.shape == (topo.tiles_per_rank, TILE + 2 * HALO, TILE + 2 * HALO)
    for k, (f, i, j) in enumerate(topo.local_tiles):
        rows = slice(i * TILE - HALO, (i + 1) * TILE + HALO)
        cols = slice(j * TILE - HALO, (j + 1) * TILE + HALO)
        assert torch.equal(padded[k], field[f, rows, cols])
    with pytest.raises(ValueError, match="is not the"):
        halo.padded_tiles(_box(topo, field)[:-1])


def test_the_window_halo_refuses_positions_that_are_not_its_box(grid):
    topo = _topology((3, 2))
    lat, lon = grid
    interior = (..., slice(PAD, PAD + FACE), slice(PAD, PAD + FACE))
    box = _box(topo, lat[interior])
    kw = dict(topology=topo, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="is not the"):
        WindowHaloPadding.from_box(lat=box[1:], lon=box[1:], **kw)
    with pytest.raises(ValueError, match="is not the"):
        WindowHaloPadding.from_box(lat=box.T, lon=box.T, **kw)
    wide = WindowTileTopology(
        world_size=1,
        rank=0,
        face_size=FACE,
        tile_size=TILE,
        halo_width=TILE + 1,
        window=centered_window(3, 2, FACE // TILE),
    )
    with pytest.raises(ValueError, match="wider than the one-tile boundary"):
        WindowHaloPadding.from_box(
            topology=wide, lat=box, lon=box, device=torch.device("cpu")
        )


def test_a_halo_as_wide_as_a_tile_takes_whole_boundary_tiles(grid):
    """The widest halo: each padded tile is the tile with its eight neighbours."""
    topo = WindowTileTopology(
        world_size=1,
        rank=0,
        face_size=FACE,
        tile_size=TILE,
        halo_width=TILE,
        window=centered_window(3, 2, FACE // TILE),
    )
    lat = grid[0][..., PAD : PAD + FACE, PAD : PAD + FACE]
    halo = WindowHaloPadding.from_box(
        topology=topo, lat=_box(topo, lat), lon=_box(topo, lat), device=CPU
    )
    assert halo.lat_deg.shape == (topo.tiles_per_rank, 3 * TILE, 3 * TILE)
    for k, (f, i, j) in enumerate(topo.local_tiles):
        rows = slice((i - 1) * TILE, (i + 2) * TILE)
        cols = slice((j - 1) * TILE, (j + 2) * TILE)
        assert torch.equal(halo.lat_deg[k], lat[f, rows, cols])


def test_build_driver_boundary_loads_each_driver_once_and_shows_it_to_on_driver(size):
    """Drivers that are constant fields of their own hour: each is loaded once, in
    time order, and shown to ``on_driver``; the boundary is the IC plus the driver's
    change since the start."""
    topo = _topology(size)
    _, r0, r1, c0, c1 = topo.outer_pixel_box()
    shape = (1, r1 - r0, c1 - c0)
    ic = torch.full(shape, 100.0)
    drivers = [(h, f"source {h}", None, f"path {h}") for h in (0.0, 6.0, 12.0)]
    loaded, seen = [], []

    def load_box(driver):
        loaded.append(driver[1])
        return torch.full(shape, float(driver[0]))

    kw = dict(topology=topo, ic_box=ic, drivers=drivers, load_box=load_box)
    kw.update(smooth_px=1, device=torch.device("cpu"))
    boundary = build_driver_boundary(
        **kw,
        last_hours=12.0,
        on_driver=lambda hours, box: seen.append((hours, float(box.mean()))),
    )
    assert loaded == ["source 0.0", "source 6.0", "source 12.0"]
    assert seen == [(0.0, 0.0), (6.0, 6.0), (12.0, 12.0)]
    at_9h = boundary.boundary_at(9.0)
    torch.testing.assert_close(at_9h, torch.full_like(at_9h, 109.0))
    with pytest.raises(ValueError, match="boundary drivers end"):
        build_driver_boundary(**kw, last_hours=12.5)


def test_driver_boundary_blends_the_bracketing_drivers(size):
    """With drivers at 0, 6 and 12 h (added out of order), the boundary tiles at t are the IC plus
    the change to the linear blend of the two drivers around t."""
    ic = _field(seed=1)
    d = {h: _field(seed=2 + k) for k, h in enumerate((0.0, 12.0, 6.0))}
    topo, boundary = _driver_boundary(size, ic, d, smooth_px=1)
    for t, (a, b, w) in {
        3.0: (0.0, 6.0, 0.5),
        9.0: (6.0, 12.0, 0.5),
        10.5: (6.0, 12.0, 0.75),
        12.0: (6.0, 12.0, 1.0),
    }.items():
        blend = (1 - w) * d[a] + w * d[b]
        expect = _boundary_slices(ic + (blend - d[0.0]), topo)
        torch.testing.assert_close(boundary.boundary_at(t), expect, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="no boundary driver"):
        boundary.boundary_at(12.5)


def test_a_boundary_without_a_time_refuses_to_be_called():
    """The run loop sets the time before each step; a boundary it never set refuses
    to supply halo values instead of giving those of the initial time."""
    ic = _field(seed=1)
    topo, boundary = _driver_boundary((4, 4), ic, {0.0: ic}, smooth_px=1)
    gathered = torch.zeros(1, 2, len(topo.boundary_tiles), TILE, TILE)
    with pytest.raises(ValueError, match="set_time"):
        boundary(gathered)
    boundary.set_time(0.0)
    assert boundary(gathered).shape == gathered.shape


def test_a_perfect_boundary_reproduces_the_global_run(grid, size):
    """Drivers taken from the global run itself, unsmoothed: the driver boundary is the
    global state, so the window evolves exactly as the global run does."""
    g_topo, r_topo = _topology(None), _topology(size)
    g_halo, r_halo = _halo(g_topo, grid), _halo(r_topo, grid)
    model = _StencilModel()
    field = torch.randn(2, 6, FACE, FACE)
    state = _tiles(field, g_topo.global_tiles)
    states = [state]
    for _ in range(3):
        state = g_topo.crop(model(g_halo(state)))
        states.append(state)

    def box(tiles):
        return _box(r_topo, g_topo.gather_tiles_to_faces(tiles)[0])

    boundary = DriverBoundary(
        topology=r_topo,
        ic_box=box(states[0]),
        driver0=box(states[0]),
        smooth_px=1,
        device=torch.device("cpu"),
    )
    for h in range(1, 4):
        boundary.add(float(h), box(states[h]))
    r_halo.boundary_source = boundary
    index = [g_topo.global_tiles.index(t) for t in r_topo.global_tiles]
    x = states[0][:, :, index]
    for h in range(3):
        boundary.set_time(float(h))
        x = r_topo.crop(model(r_halo(x)))
        # to rounding: the boundary is IC + (driver - driver at t0), not the driver
        torch.testing.assert_close(x, states[h + 1][:, :, index], rtol=0, atol=1e-6)
