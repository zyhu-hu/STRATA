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
"""``JitteredModel``'s sub-patch offsets: a function of ``(seed, step)``."""

from screamcast.tile_jitter import JitteredModel


def test_random_offsets_change_with_the_step_and_repeat_after_a_rewind():
    jittered = JitteredModel(None, jitter=4, mode="random", seed=7)
    first = [jittered.next_shift() for _ in range(32)]
    assert all(0 <= o < 4 for shift in first for o in shift)
    assert len(set(first)) > 4  # of the 16 offsets
    jittered.step = 0  # a replay rewind
    assert [jittered.next_shift() for _ in range(32)] == first


def test_cycle16_visits_every_offset_in_16_steps():
    jittered = JitteredModel(None, jitter=4, mode="cycle16")
    shifts = {jittered.next_shift() for _ in range(16)}
    assert shifts == {(i, j) for i in range(4) for j in range(4)}
