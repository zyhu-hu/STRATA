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
"""Replay (incremental analysis update): the schedule, the increment and its execution.

The increment tests run on the gnomonic toy cube of ``test_regional`` and check closed
forms the code never sees: a uniform offset comes back whole, a single spherical
harmonic (evaluated with scipy) comes back scaled by the taper's gain at its degree, and
a run split over two ranks gets the same forcing as a single-rank run. The executor test
lists the calls of a 9 h run with one analysis.
"""

import threading

import numpy as np
import pytest
import scipy.special
import torch

from screamcast.distributed_halo import TileTopology
from screamcast.regional_topology import RegionalTileTopology, centered_window
from screamcast.replay import (
    Replay,
    ReplayStep,
    StepKind,
    analysis_hours,
    replay_plan,
)
from screamcast.sht_chunked import gaussian_gain, gaussian_lmax
from tests.test_regional import _cube_area, _cube_latlon

FACE, TILE = 96, 24  # 4 x 4 tiles per face: windows of up to 2 x 2 tiles
IN_VARS = ["U_8", "U_9", "omega_8", "T_2m", "coszr"]
ELL_HALF = 3.0


@pytest.mark.parametrize(
    "n_hours, drivers, analyses",
    [
        (24, {0, 6, 12, 18, 24}, [6, 12, 18]),  # 24 + 3 > 24
        (24, {6, 18}, [6, 18]),  # a missing driver leaves its window free
        (9, {6}, [6]),  # a window may end at the last hour
        (8, {6}, []),  # but not after it
        (24, set(), []),
    ],
)
def test_plan_covers_every_hour_once_with_analyses_where_a_driver_is(
    n_hours, drivers, analyses
):
    plan = replay_plan(n_hours, 6, drivers)
    main = [s.hour for s in plan if s.kind is StepKind.WINDOW and s.main]
    assert main == list(range(1, n_hours + 1))
    assert analysis_hours(plan) == analyses
    if not analyses:
        assert plan == [ReplayStep(StepKind.WINDOW, h) for h in range(1, n_hours + 1)]


def _topology(world_size=1, rank=0, window=None) -> TileTopology:
    kw = dict(
        world_size=world_size, rank=rank, face_size=FACE, tile_size=TILE, halo_width=4
    )
    if window:
        return RegionalTileTopology(**kw, window=centered_window(*window, FACE // TILE))
    return TileTopology(**kw)


def _replay(
    topology,
    omega_lmax=0,
    window_steps=36,
    n_hours=24,
    driver_hours=frozenset({6, 12, 18}),
    **kwargs,
) -> Replay:
    lat, lon = (a.numpy() for a in _cube_latlon(FACE, 0))
    return Replay(
        in_vars=IN_VARS,
        replay_vars=["U", "omega", "T_2m"],
        lat_face=lat,
        lon_face=lon,
        area_face=_cube_area(FACE),
        topology=topology,
        ell_half=ELL_HALF,
        window_steps=window_steps,
        n_hours=n_hours,
        every_hours=6,
        driver_hours=driver_hours,
        omega_lmax=omega_lmax,
        **kwargs,
    )


def _local(topology, faces: np.ndarray) -> torch.Tensor:
    """``(C, 6, n, n)`` -> ``(1, C, tiles, ts, ts)``."""
    return topology.faces_to_local_tiles(torch.from_numpy(faces).float())[None]


def _harmonic(ell: int, m: int) -> np.ndarray:
    """Real orthonormal Y_lm on the toy cube's pixels, from scipy (Condon-Shortley
    phase removed, the module's convention)."""
    lat, lon = (np.deg2rad(a.double().numpy()) for a in _cube_latlon(FACE, 0))
    y = scipy.special.sph_harm_y(ell, abs(m), np.pi / 2 - lat, lon)
    if m == 0:
        return y.real
    return (-1) ** m * np.sqrt(2.0) * (y.real if m > 0 else y.imag)


def _state(seed=0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(len(IN_VARS), 6, FACE, FACE))


def test_uniform_offset_is_added_whole_over_the_window():
    topo = _topology()
    rep = _replay(topo, window_steps=36)
    state = _state()
    driver = state.copy()
    driver[0] += 2.0  # U_8
    driver[3] -= 1.0  # T_2m
    driver[4] += 5.0  # coszr: not replayed
    x = _local(topo, state)
    rep.add_driver(6, _local(topo, driver))
    forcing, _ = rep.increment(x, 6)
    total = forcing * 36
    np.testing.assert_allclose(total[0, 0].numpy(), 2.0, atol=0.02)
    np.testing.assert_allclose(total[0, 3].numpy(), -1.0, atol=0.01)
    assert torch.count_nonzero(forcing[0, [1, 2, 4]]) == 0


@pytest.mark.parametrize("ell,m", [(1, 0), (2, -1), (3, 2), (6, 4)])
def test_single_harmonic_comes_back_scaled_by_its_gain(ell, m):
    topo = _topology()
    rep = _replay(topo, window_steps=1)
    state = _state()
    driver = state.copy()
    y = _harmonic(ell, m)
    driver[1] += y  # U_9
    rep.add_driver(6, _local(topo, driver))
    forcing, _ = rep.increment(_local(topo, state), 6)
    gain = float(gaussian_gain(gaussian_lmax(ELL_HALF), ELL_HALF)[ell * ell])
    expect = _local(topo, (gain * y)[None])[0, 0].numpy()
    got = forcing[0, 1].numpy()
    # 8 x 8 block means and cube quadrature: a few percent of the harmonic's amplitude
    assert np.abs(got - expect).max() < 0.03 * np.abs(y).max()
    assert np.abs(forcing[0, 0].numpy()).max() < 0.03 * np.abs(y).max()  # U_8 untouched


@pytest.mark.parametrize("window", [None, (2, 1)])
def test_two_ranks_get_the_single_rank_forcing(monkeypatch, window):
    """The analysis is a sum over blocks: each rank adds its own and the all-reduce
    completes it (also for the window indicator of a regional run). The two ranks run
    in threads; the all-reduce sums their tensors."""
    state = _state()
    driver = state + 0.5 * _harmonic(2, 1)[None] + 1.0
    single = _topology(window=window)
    rep = _replay(single, window_steps=1)
    rep.add_driver(6, _local(single, driver))
    want, want_stats = rep.increment(_local(single, state), 6)

    barrier = threading.Barrier(2)
    slots: list = [None, None]
    who = threading.local()

    def all_reduce(t):
        slots[who.rank] = t.clone()
        barrier.wait()
        total = slots[0] + slots[1]
        barrier.wait()
        t.copy_(total)

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    out: dict = {}

    def run(rank):
        who.rank = rank
        topo = _topology(world_size=2, rank=rank, window=window)
        r = _replay(topo, window_steps=1)
        r.add_driver(6, _local(topo, driver))
        out[rank] = r.increment(_local(topo, state), 6)

    threads = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    got = torch.cat([out[0][0], out[1][0]], dim=2)  # rank 0's tiles, then rank 1's
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    for name in rep.names:
        for rank in (0, 1):
            np.testing.assert_allclose(out[rank][1][name], want_stats[name], rtol=1e-6)


def test_window_brings_a_uniform_offset_back_whole():
    """A regional run analyses its window's blocks only and divides by the low-passed
    window indicator. K*(m c) / K*(m) = c for a constant c: the whole offset everywhere
    in the window, edge included, and the logged low-passed rms is the offset too."""
    topo = _topology(window=(2, 1))
    rep = _replay(topo, window_steps=1)
    state = _state()
    driver = state.copy()
    driver[0] += 4.0
    driver[3] -= 1.5
    rep.add_driver(6, _local(topo, driver))
    forcing, stats = rep.increment(_local(topo, state), 6)
    np.testing.assert_allclose(forcing[0, 0].numpy(), 4.0, rtol=1e-4)
    np.testing.assert_allclose(forcing[0, 3].numpy(), -1.5, rtol=1e-4)
    np.testing.assert_allclose(stats["U_8"], (4.0, 4.0), rtol=1e-4)
    # a second analysis reuses the indicator
    rep.add_driver(12, _local(topo, driver))
    again, _ = rep.increment(_local(topo, state), 12)
    torch.testing.assert_close(again, forcing, rtol=0, atol=0)


def test_replay_keeps_the_schedule_of_replay_plan():
    topo = _topology()
    rep = _replay(topo, n_hours=24, driver_hours={6, 18})  # no driver at 12
    assert rep.plan == replay_plan(24, 6, {6, 18})
    assert rep.analyses == [6, 18]
    with pytest.raises(ValueError, match="no analysis fits"):
        _replay(topo, n_hours=8, driver_hours={6})


def test_replay_run_executes_its_plan():
    """Run of 9 h, analysis at 6: hours 1-3 free, 4-6 predicted (not written), then
    4-9 forced by the increment of 6 from the snapshot at 3."""
    rep = _replay(_topology(), n_hours=9, driver_hours={6})
    calls = []

    def advance(state, hour, forcing, write):
        calls.append((hour, forcing, write))
        return state + 1.0 + (0.0 if forcing is None else forcing)

    final = rep.run(0.0, advance, lambda state, hour: 10.0 * hour, lambda s: s)
    free = [(h, None, True) for h in (1, 2, 3)]
    predicted = [(h, None, False) for h in (4, 5, 6)]
    forced = [(h, 60.0, True) for h in range(4, 10)]
    assert calls == free + predicted + forced
    assert final == 3.0 + 6 * 61.0
