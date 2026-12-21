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
"""``run_scream`` of ``scripts/ace/run_screamcast_nudged.py``: the time a regional
run's driver boundary is set to before each step. Imports the runner (earth2studio,
physicsnemo)."""

import numpy as np
import torch

from screamcast.distributed_halo import TileTopology
from scripts.ace.run_screamcast_nudged import box_on_faces, run_scream


class _Identity:
    """A model of 30 min steps that returns its input."""

    dt = np.timedelta64(30, "m")

    def output_coords(self, coords):
        return coords

    def __call__(self, x, coords):
        return x, coords


class _Clock:
    """Records the times a ``DriverBoundary`` would be set to."""

    def __init__(self):
        self.hours = []

    def set_time(self, hours):
        self.hours.append(hours)


def test_step_k_reads_the_boundary_at_its_start_k_dt():
    """Steps 2, 3, 4 (from 1 h, 1.5 h, 2 h) read the boundary at 1, 1.5 and 2 h."""
    topo = TileTopology(world_size=1, rank=0, face_size=4, tile_size=4, halo_width=0)
    clock = _Clock()
    x = torch.zeros(1, 1, 6, 4, 4)
    coords = {"variable": np.array(["T_2m"])}
    run_scream(
        x,
        coords,
        3,
        _Identity(),
        lambda t: t,
        lambda t: t,
        topo,
        boundary=clock,
        start_step=2,
    )
    assert clock.hours == [1.0, 1.5, 2.0]


def test_a_window_field_sits_at_its_box_in_the_face_layout():
    """Rows and columns keep their order; every other pixel of the six faces is the
    fill value."""
    box = np.arange(6, dtype=np.float32).reshape(2, 3)
    faces = box_on_faces(box, (3, 640, 642, 1000, 1003), np.nan)
    assert faces.shape == (6, 2048, 2048) and faces.dtype == np.float32
    np.testing.assert_array_equal(faces[3, 640:642, 1000:1003], box)
    assert np.isnan(faces).sum() == faces.size - 6
    assert box_on_faces(box, (3, 640, 642, 1000, 1003), 0.0).sum() == box.sum()
