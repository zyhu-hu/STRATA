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

The increment tests run on the gnomonic toy cube of ``tests/toy_cube.py`` and check closed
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
from screamcast.replay import (
    Replay,
    ReplayStep,
    StepKind,
    analysis_hours,
    level_ramp_weights,
    replay_plan,
)
from screamcast.window._topology import WindowTileTopology, centered_window
from tests.toy_cube import cube_area, cube_latlon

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
        return WindowTileTopology(**kw, window=centered_window(*window, FACE // TILE))
    return TileTopology(**kw)


def _replay(
    topology,
    omega_lmax=0,
    window_steps=36,
    n_hours=24,
    driver_hours=frozenset({6, 12, 18}),
    **kwargs,
) -> Replay:
    lat, lon = (a.numpy() for a in cube_latlon(FACE, 0))

    def tiles(faces: np.ndarray) -> np.ndarray:  # (6, n, n) -> (tiles, ts, ts)
        return topology.faces_to_local_tiles(torch.from_numpy(faces)).numpy()

    return Replay(
        in_vars=IN_VARS,
        replay_vars=["U", "omega", "T_2m"],
        lat_tiles=tiles(lat),
        lon_tiles=tiles(lon),
        area_tiles=tiles(cube_area(FACE)),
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
    lat, lon = (np.deg2rad(a.double().numpy()) for a in cube_latlon(FACE, 0))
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


@pytest.mark.parametrize("ell,m,gain", [(0, 0, 1.0), (3, 2, 0.5), (3, -3, 0.5)])
def test_single_harmonic_comes_back_scaled_by_its_gain(ell, m, gain):
    """The taper's gain is 1 at degree 0 and 1/2 at degree ELL_HALF (3)."""
    topo = _topology()
    rep = _replay(topo, window_steps=1)
    state = _state()
    driver = state.copy()
    y = _harmonic(ell, m)
    driver[1] += y  # U_9
    rep.add_driver(6, _local(topo, driver))
    forcing, _ = rep.increment(_local(topo, state), 6)
    expect = _local(topo, (gain * y)[None])[0, 0].numpy()
    got = forcing[0, 1].numpy()
    # 8 x 8 block means and cube quadrature: a few percent of the harmonic's amplitude
    assert np.abs(got - expect).max() < 0.03 * np.abs(y).max()
    assert np.abs(forcing[0, 0].numpy()).max() < 0.03 * np.abs(y).max()  # U_8 untouched


def test_omega_increment_drops_the_degrees_the_high_pass_removes():
    """With omega_lmax 3 the omega increment keeps no degree below 3, and degree 3 at
    gain 1/2."""
    topo = _topology()
    rep = _replay(topo, omega_lmax=3, window_steps=1)
    state = _state()
    driver = state.copy()
    low = 1.0 + _harmonic(1, 1) + _harmonic(2, -2)
    y3 = _harmonic(3, 1)
    driver[2] += low + y3  # omega_8
    rep.add_driver(6, _local(topo, driver))
    forcing, _ = rep.increment(_local(topo, state), 6)
    expect = _local(topo, (0.5 * y3)[None])[0, 0].numpy()
    assert np.abs(forcing[0, 2].numpy() - expect).max() < 0.03 * np.abs(y3).max()


def test_level_ramp_is_full_aloft_and_zero_near_the_surface():
    """Reference pressure (hyam + hybm) * 1000 hPa; ramp from 800 (1) to 900 hPa (0)."""
    p_hpa = np.array([100.0, 800.0, 825.0, 850.0, 900.0, 990.0])
    hyam = np.array([0.1, 0.3, 0.2, 0.05, 0.0, 0.0])
    weights = level_ramp_weights(hyam, p_hpa / 1e3 - hyam, 800.0, 900.0)
    np.testing.assert_allclose(weights, [1.0, 1.0, 0.75, 0.5, 0.0, 0.0], atol=1e-12)


def _on_two_ranks(monkeypatch, fn) -> dict:
    """``fn(rank)`` on two ranks in threads, the all-reduce summing their tensors; each
    rank's return value or exception. A rank that misses a collective makes the other
    fail at the barrier's timeout instead of hanging."""
    barrier = threading.Barrier(2, timeout=60)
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
        try:
            out[rank] = fn(rank)
        except Exception as e:
            out[rank] = e

    threads = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    return out


@pytest.mark.parametrize("window", [None, (2, 1)])
def test_two_ranks_get_the_single_rank_forcing(monkeypatch, window):
    """The analysis is a sum over blocks: each rank adds its own and the all-reduce
    completes it (also for the window indicator of a regional run)."""
    state = _state()
    driver = state + 0.5 * _harmonic(2, 1)[None] + 1.0
    single = _topology(window=window)
    rep = _replay(single, window_steps=1)
    rep.add_driver(6, _local(single, driver))
    want, want_stats = rep.increment(_local(single, state), 6)

    def run(rank):
        topo = _topology(world_size=2, rank=rank, window=window)
        r = _replay(topo, window_steps=1)
        r.add_driver(6, _local(topo, driver))
        return r.increment(_local(topo, state), 6)

    out = _on_two_ranks(monkeypatch, run)
    got = torch.cat([out[0][0], out[1][0]], dim=2)  # rank 0's tiles, then rank 1's
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    for name in rep.names:
        for rank in (0, 1):
            np.testing.assert_allclose(out[rank][1][name], want_stats[name], rtol=1e-6)


def test_a_non_finite_driver_on_one_rank_stops_both(monkeypatch):
    """Rank 1's tiles (faces 3-5) hold a NaN; rank 0's are finite. Both raise."""
    driver = _state()
    driver[0, 5, 0, 0] = np.nan  # U_8, replayed

    def run(rank):
        topo = _topology(world_size=2, rank=rank)
        _replay(topo).add_driver(6, _local(topo, driver))

    out = _on_two_ranks(monkeypatch, run)
    for rank in (0, 1):
        assert isinstance(out[rank], ValueError), out[rank]
        assert "non-finite" in str(out[rank])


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
