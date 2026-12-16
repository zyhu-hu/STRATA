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
"""Regional window rollout: invariants of the window topology, the halo and adjoint on
the window, the boundary sources and the writer.

The toy grid is a real gnomonic equiangular cube with its halo extension, so the KNN
halo copies intra-face points exactly as on ne1024pg2, in ne1024pg2's face layout
(equatorial faces: rows north, columns east; face 5 the north pole). Windows are
centred on face 3 (``--region-tiles``). No test restates the code's arithmetic; the
expectations are global-run equality, distances on the grid, constants and closed forms.
"""

import itertools
from collections import OrderedDict

import numpy as np
import pytest
import torch

from screamcast.distributed_halo import (
    DistributedTileKNNHaloPadding_AllGather,
    NormalizedHaloAdjoint,
    TileTopology,
)
from screamcast.regional import AnchoredBoundary, ReplicateBoundary, smooth
from screamcast.regional_topology import (
    WINDOW_FACE,
    RegionalTileTopology,
    centred_region,
    parse_region_tiles,
)
from screamcast.rotation import center_rotation, rotate_latlon
from screamcast.zarr_writer import FaceZarrWriteStep

FACE, TILE, HALO, PAD = 192, 32, 4, 8  # 6 x 6 tiles per face
SIZES = [(4, 4), (3, 2), (1, 4)]


@pytest.fixture(params=SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def size(request):
    return request.param


def _cube_latlon(n: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gnomonic equiangular cube, cell centres, each face extended by ``pad`` cells."""
    a = (np.arange(-pad, n + pad) + 0.5) * (np.pi / 2 / n) - np.pi / 4
    X, Y = np.meshgrid(np.tan(a), np.tan(a), indexing="ij")
    axes = [  # (normal, row direction, column direction) per face, as ne1024pg2
        ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (0, 0, 1), (-1, 0, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
        ((0, -1, 0), (0, 0, 1), (1, 0, 0)),
        ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
    ]
    lat, lon = [], []
    for nrm, u, v in axes:
        p = np.asarray(nrm)[:, None, None] + X * np.asarray(u)[:, None, None]
        p = p + Y * np.asarray(v)[:, None, None]
        p /= np.linalg.norm(p, axis=0)
        lat.append(np.degrees(np.arcsin(p[2])))
        lon.append(np.degrees(np.arctan2(p[1], p[0])))
    return (
        torch.tensor(np.stack(lat), dtype=torch.float32),
        torch.tensor(np.stack(lon), dtype=torch.float32),
    )


def _cube_area(n: int) -> np.ndarray:
    """Cell areas (sr) of the equiangular cube: the gnomonic Jacobian, total 4 pi."""
    a = (np.arange(n) + 0.5) * (np.pi / 2 / n) - np.pi / 4
    X, Y = np.meshgrid(np.tan(a), np.tan(a), indexing="ij")
    jac = (1 + X**2) * (1 + Y**2) / (1 + X**2 + Y**2) ** 1.5
    area = np.broadcast_to(jac, (6, n, n))
    return area * (4 * np.pi / area.sum())


@pytest.fixture(scope="module")
def grid():
    return _cube_latlon(FACE, PAD)


@pytest.fixture(autouse=True)
def _single_process(monkeypatch):
    def all_gather(tensor_list, x, group=None):
        tensor_list[0].copy_(x)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(torch.distributed, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **k: None)


def _topology(size: tuple[int, int] | None) -> TileTopology:
    """The topology of an ``N x M``-tile window centred on face 3 (``None``: global)."""
    kw = dict(world_size=1, rank=0, face_size=FACE, tile_size=TILE, halo_width=HALO)
    if size:
        return RegionalTileTopology(**kw, region=centred_region(*size, FACE // TILE))
    return TileTopology(**kw)


def _halo(topology, grid):
    lat, lon = grid
    return DistributedTileKNNHaloPadding_AllGather.from_padded_face_grid(
        topology=topology,
        lon=lon,
        lat=lat,
        pad_width_data=PAD,
        device=torch.device("cpu"),
    )


def _kbd_window(topology) -> torch.Tensor:
    w = torch.signal.windows.kaiser(topology.padded_tile_size, beta=10.0, sym=True)
    return (w[:, None] * w[None, :]).float()


def _boundary_from(field: torch.Tensor, topology: TileTopology):
    """Boundary source serving the boundary tiles of a full-cube field ``(C, 6, F, F)``."""

    def source(gathered):
        values = torch.stack(
            [
                field[:, f, i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE]
                for f, i, j in topology.boundary_tiles
            ],
            dim=1,
        )
        return values.expand(*gathered.shape[:-3], *values.shape[-3:])

    return source


def _tiles(field: torch.Tensor, tiles) -> torch.Tensor:
    """``(C, 6, F, F)`` -> ``(1, C, len(tiles), ts, ts)``."""
    return torch.stack(
        [
            field[:, f, i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE]
            for f, i, j in tiles
        ],
        dim=1,
    ).unsqueeze(0)


# ---------------------------------------------------------------- topology


def test_region_tiles_centre_the_window_on_face_3():
    assert parse_region_tiles("4,3") == (4, 3)
    assert centred_region(4, 4, 6) == (WINDOW_FACE, 1, 5, 1, 5)
    assert centred_region(2, 2, 6) == (WINDOW_FACE, 2, 4, 2, 4)  # exactly centred
    # odd counts on an even face: half a tile toward the lower index
    assert centred_region(3, 1, 6) == (WINDOW_FACE, 1, 4, 2, 3)
    assert centred_region(14, 14, 16) == (WINDOW_FACE, 1, 15, 1, 15)
    for n, m in ((5, 4), (4, 5), (0, 2), (2, 0), (15, 1)):
        with pytest.raises(ValueError, match="must\\s+fit"):
            centred_region(n, m, 6 if max(n, m) < 15 else 16)
    with pytest.raises(ValueError, match="N,M"):
        parse_region_tiles("4")


def test_an_odd_window_sits_half_a_tile_south_and_west_of_the_centre(grid):
    """On the grid (rows north, columns east on face 3), the centre of a 3 x 3 window
    lies south and west of the face centre."""
    lat, lon = (g[WINDOW_FACE, PAD : PAD + FACE, PAD : PAD + FACE] for g in grid)
    _, r0, r1, c0, c1 = _topology((3, 3)).region_pixel_box()
    c = FACE // 2
    assert float(lat[(r0 + r1) // 2, c]) < float(lat[c, c])
    assert float(lon[c, (c0 + c1) // 2]) < float(lon[c, c])


def _touching_by_distance(topo) -> set:
    """Tiles of any face whose centre lies within 1.6 tile widths (on the face grid's
    great circles) of a window tile centre: the tiles sharing an edge or a corner. From
    the toy grid's lat/lon, not from the tile indices ``boundary_tiles`` uses."""
    lat, lon = (torch.deg2rad(g).numpy() for g in _cube_latlon(FACE // TILE, 0))
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    step = np.arccos(np.clip((xyz[:, 3, 2, 2] * xyz[:, 3, 2, 3]).sum(), -1, 1))
    tiles = itertools.product(range(6), range(FACE // TILE), range(FACE // TILE))
    out = set()
    for t in tiles:
        if t in topo.global_tiles:
            continue
        a = xyz[:, t[0], t[1], t[2]]
        for w in topo.global_tiles:
            b = xyz[:, w[0], w[1], w[2]]
            if np.arccos(np.clip((a * b).sum(), -1, 1)) < 1.6 * step:
                out.add(t)
                break
    return out


def test_the_boundary_tiles_are_every_tile_touching_the_window_on_its_face(size):
    topo = _topology(size)
    n, m = size
    assert topo.total_tiles == n * m == len(set(topo.global_tiles))
    assert set(topo.boundary_tiles) == _touching_by_distance(topo)
    assert len(topo.boundary_tiles) == (n + 2) * (m + 2) - n * m
    assert {f for f, _, _ in topo.global_tiles + topo.boundary_tiles} == {WINDOW_FACE}


def test_a_window_whose_boundary_tiles_leave_the_face_is_refused():
    kw = dict(world_size=1, rank=0, face_size=FACE, tile_size=TILE, halo_width=HALO)
    for region in ((3, 0, 2, 1, 3), (3, 1, 3, 4, 6), (3, 2, 2, 1, 3), (6, 1, 2, 1, 2)):
        with pytest.raises(ValueError, match="inside"):
            RegionalTileTopology(**kw, region=region)


def test_boxes_and_tiles_round_trip(size):
    """Tiles placed into the window box equal the face's pixels there, and cut back
    out they are the tiles again; the outer box is the window and its boundary tiles."""
    topo = _topology(size)
    field = torch.randn(2, 6, FACE, FACE)
    face, r0, r1, c0, c1 = topo.region_pixel_box()
    box = topo.tiles_to_box(
        _tiles(field, topo.global_tiles)[0],
        topo.global_tiles,
        (r0, c0),
        (r1 - r0, c1 - c0),
    )
    assert torch.equal(box, field[:, face, r0:r1, c0:c1])
    back = topo.box_to_tiles(box, topo.global_tiles, (r0, c0))
    assert torch.equal(back, _tiles(field, topo.global_tiles)[0])
    outer = topo.outer_box(field)
    assert torch.equal(
        outer, field[:, face, r0 - TILE : r1 + TILE, c0 - TILE : c1 + TILE]
    )
    frame = topo.box_to_tiles(outer, topo.boundary_tiles, (r0 - TILE, c0 - TILE))
    assert torch.equal(frame, _tiles(field, topo.boundary_tiles)[0])
    with pytest.raises(ValueError, match="not on the window's face"):
        topo.box_to_tiles(outer, [(0, 1, 1)], (r0 - TILE, c0 - TILE))


# ---------------------------------------------------------------- halo + adjoint


def test_regional_halo_equals_global_halo(grid, size):
    """With the true field in the boundary tiles, every padded window tile is the global one, bit
    for bit."""
    g_topo, r_topo = _topology(None), _topology(size)
    g_halo, r_halo = _halo(g_topo, grid), _halo(r_topo, grid)
    field = torch.randn(3, 6, FACE, FACE)
    g_pad = g_halo(_tiles(field, g_topo.global_tiles))
    r_halo.boundary_source = _boundary_from(field, r_topo)
    r_pad = r_halo(_tiles(field, r_topo.global_tiles))
    index = [g_topo.global_tiles.index(t) for t in r_topo.global_tiles]
    assert torch.equal(r_pad, g_pad[:, :, index])


def test_a_rotated_grid_gives_the_window_the_same_halo(grid):
    """The halo is interpolated by distance on the sphere, so rotating every grid
    point leaves the padded window tiles as they are (up to the float32 positions)."""
    lat, lon = grid
    R = center_rotation(np.array([0.0, -1.0, 0.0]), 19.1417, -45.0)
    rlat, rlon = rotate_latlon(
        lat.double().numpy().ravel(), lon.double().numpy().ravel(), R, signed_lon=True
    )
    rotated = (
        torch.tensor(rlat.reshape(lat.shape), dtype=torch.float32),
        torch.tensor(rlon.reshape(lon.shape), dtype=torch.float32),
    )
    topo = _topology((4, 4))
    field = torch.randn(3, 6, FACE, FACE)
    pads = []
    for g in (grid, rotated):
        halo = _halo(topo, g)
        halo.boundary_source = _boundary_from(field, topo)
        pads.append(halo(_tiles(field, topo.global_tiles)))
    torch.testing.assert_close(pads[1], pads[0], rtol=0, atol=1e-4)


def test_regional_adjoint_round_trips_a_constant(grid, size):
    topo = _topology(size)
    unpad = NormalizedHaloAdjoint(_halo(topo, grid), window=_kbd_window(topo))
    p = topo.padded_tile_size
    out = unpad(torch.full((1, 2, topo.tiles_per_rank, p, p), 7.25))
    torch.testing.assert_close(out, torch.full_like(out, 7.25), rtol=1e-6, atol=0)


def test_regional_adjoint_matches_global_away_from_the_edge(grid, size):
    """Points >= halo from the window edge see only window-tile predictions."""
    g_topo, r_topo = _topology(None), _topology(size)
    w = _kbd_window(g_topo)
    g_unpad = NormalizedHaloAdjoint(_halo(g_topo, grid), window=w, own_face_only=True)
    r_unpad = NormalizedHaloAdjoint(_halo(r_topo, grid), window=w, own_face_only=True)
    p = g_topo.padded_tile_size
    y = torch.randn(1, 2, g_topo.total_tiles, p, p)
    index = [g_topo.global_tiles.index(t) for t in r_topo.global_tiles]
    g = g_unpad(y)[:, :, index]
    r = r_unpad(y[:, :, index])
    # distance (px) of each window pixel to the window edge, from the face pixel indices
    _, r0, r1, c0, c1 = r_topo.region_pixel_box()
    rows, cols = torch.arange(FACE)[:, None], torch.arange(FACE)[None, :]
    dist = torch.minimum(
        torch.minimum(rows - r0, r1 - 1 - rows), torch.minimum(cols - c0, c1 - 1 - cols)
    ).expand(1, 6, FACE, FACE)
    dist = _tiles(dist, r_topo.global_tiles)[0, 0]
    deep, strip = dist >= HALO, dist < HALO
    torch.testing.assert_close(r[..., deep], g[..., deep], rtol=1e-6, atol=1e-6)
    assert not torch.allclose(
        r[..., strip], g[..., strip]
    )  # the boundary tiles mattered there


# ---------------------------------------------------------------- boundary sources


def test_replicate_boundary_extends_the_edge_pixels(size):
    topo = _topology(size)
    face, r0, r1, c0, c1 = topo.region_pixel_box()
    rows = torch.arange(FACE, dtype=torch.float32)[:, None]
    cols = torch.arange(FACE, dtype=torch.float32)[None, :]
    inside = 1000 * rows + cols  # f = 1000 r + c on the face
    clamped = 1000 * rows.clamp(r0, r1 - 1) + cols.clamp(c0, c1 - 1)
    gathered = _tiles(inside.expand(2, 6, FACE, FACE), topo.global_tiles)[0]
    values = ReplicateBoundary(topo)(gathered)
    expect = _tiles(clamped.expand(2, 6, FACE, FACE), topo.boundary_tiles)[0]
    assert torch.equal(values, expect)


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


# ---------------------------------------------------------------- writer


def test_regional_writer_writes_only_the_window(size):
    topo = _topology(size)
    store = {
        "U": np.full((1, 1, 2, 6, FACE, FACE), -1.0, dtype=np.float32),
        "ps": np.full((1, 1, 6, FACE, FACE), -1.0, dtype=np.float32),
    }
    grouped = OrderedDict([("U", [(18, 0), (19, 1)]), ("ps", [(None, 2)])])
    writer = FaceZarrWriteStep(
        output_steps=1, topology=topo, grouped_variables=grouped, store=store
    )
    field = torch.randn(3, 6, FACE, FACE)
    writer(0, _tiles(field, topo.global_tiles))
    writer.close()
    for f, i, j in topo.global_tiles:
        rows, cols = slice(i * TILE, (i + 1) * TILE), slice(j * TILE, (j + 1) * TILE)
        np.testing.assert_array_equal(
            store["U"][0, 0, :, f, rows, cols], field[:2, f, rows, cols]
        )
        np.testing.assert_array_equal(
            store["ps"][0, 0, f, rows, cols], field[2, f, rows, cols]
        )
        store["U"][0, 0, :, f, rows, cols] = -1.0
        store["ps"][0, 0, f, rows, cols] = -1.0
    assert (store["U"] == -1.0).all() and (store["ps"] == -1.0).all()


# ---------------------------------------------------------------- anchored boundary


def _field(channels=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(channels, 6, FACE, FACE, generator=g)


def _boundary_slices(field, topo):
    """The boundary tiles of a face-major field ``(C, 6, F, F)``: ``(C, n_boundary, ts, ts)``."""
    return _tiles(field, topo.boundary_tiles)[0]


def _anchored(size, ic, drivers, block):
    """The anchored boundary with the IC and the drivers given as face-major fields."""
    topo = _topology(size)
    boundary = AnchoredBoundary(
        topology=topo,
        ic_box=topo.outer_box(ic),
        driver0=topo.outer_box(drivers[0.0]),
        block=block,
        device=torch.device("cpu"),
    )
    for h, field in drivers.items():
        if h:
            boundary.add(h, topo.outer_box(field))
    return topo, boundary


def test_anchored_boundary_starts_at_the_initial_state(size):
    ic = _field(seed=1)
    drivers = {0.0: _field(seed=2), 6.0: _field(seed=3)}
    topo, boundary = _anchored(size, ic, drivers, block=8)
    assert torch.equal(boundary.boundary_at(0.0), _boundary_slices(ic, topo))


def test_anchored_boundary_blends_the_bracketing_drivers(size):
    """With drivers at 0, 6 and 12 h (added out of order), the boundary tiles at t are the IC plus
    the change to the linear blend of the two drivers around t."""
    ic = _field(seed=1)
    d = {h: _field(seed=2 + k) for k, h in enumerate((0.0, 12.0, 6.0))}
    topo, boundary = _anchored(size, ic, d, block=1)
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


def test_a_uniform_driver_change_shifts_the_boundary_uniformly(size):
    """A spatially uniform change of +2.5 passes the smoothing unchanged."""
    ic = _field(seed=1)
    d0 = _field(seed=2)
    topo, boundary = _anchored(size, ic, {0.0: d0, 6.0: d0 + 2.5}, block=8)
    torch.testing.assert_close(
        boundary.boundary_at(6.0) - boundary.boundary_at(0.0),
        torch.full_like(boundary.boundary_at(0.0), 2.5),
        rtol=0,
        atol=1e-5,
    )


def test_a_driver_box_of_the_wrong_size_is_refused():
    topo = _topology((2, 2))
    ic = topo.outer_box(_field(seed=1))
    with pytest.raises(ValueError, match="window and boundary"):
        AnchoredBoundary(
            topology=topo, ic_box=ic[:, 1:], driver0=ic, block=8, device="cpu"
        )
    with pytest.raises(ValueError, match="differs"):
        AnchoredBoundary(
            topology=topo, ic_box=ic, driver0=ic[:, :, 1:], block=8, device="cpu"
        )


def test_smooth_keeps_constants_and_removes_grid_scale_noise():
    const = torch.full((2, 64, 96), 3.0)
    torch.testing.assert_close(smooth(const, 8), const)
    rows, cols = torch.meshgrid(torch.arange(64), torch.arange(96), indexing="ij")
    checker = ((rows + cols) % 2 * 2 - 1).float()  # every 8 x 8 block averages to 0
    torch.testing.assert_close(
        smooth(checker, 8), torch.zeros_like(checker), rtol=0, atol=1e-6
    )
    assert torch.equal(smooth(checker, 1), checker)
    # a linear ramp inside the box survives the block means and the bilinear upsampling
    ramp = (rows.double() * 0.5 + cols.double() * 0.25)[None]
    inner = (slice(None), slice(8, -8), slice(8, -8))
    torch.testing.assert_close(smooth(ramp, 8)[inner], ramp[inner])


def test_a_perfect_boundary_reproduces_the_global_run(grid, size):
    """Drivers taken from the global run itself, unsmoothed: the anchored boundary is the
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
        return r_topo.outer_box(g_topo.gather_tiles_to_faces(tiles)[0])

    boundary = AnchoredBoundary(
        topology=r_topo,
        ic_box=box(states[0]),
        driver0=box(states[0]),
        block=1,
        device=torch.device("cpu"),
    )
    for h in range(1, 4):
        boundary.add(float(h), box(states[h]))
    r_halo.boundary_source = boundary
    index = [g_topo.global_tiles.index(t) for t in r_topo.global_tiles]
    x = states[0][:, :, index]
    for h in range(3):
        boundary.time_h = float(h)
        x = r_topo.crop(model(r_halo(x)))
        torch.testing.assert_close(x, states[h + 1][:, :, index], rtol=0, atol=1e-5)
