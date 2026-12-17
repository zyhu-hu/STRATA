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
"""``run_screamcast_nudged.py`` on a rotated grid: a global run refuses it. (The
rotation of the stores and the rotated grid: ``tests/test_rotation.py``.)"""

import importlib.util
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import zarr

from screamcast.rotation import center_rotation, rotation_attrs


@pytest.fixture(scope="module")
def runner():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "ace"
        / "run_screamcast_nudged.py"
    )
    spec = importlib.util.spec_from_file_location("run_screamcast_nudged", path)
    module = importlib.util.module_from_spec(spec)
    # the script loads a .env at import; keep it out of the other tests' environment
    with mock.patch.dict(os.environ):
        spec.loader.exec_module(module)
    return module


def _xyz(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


KIRK = (19.1417, -45.0)


def test_a_rotated_store_needs_region_tiles(runner, tmp_path, monkeypatch):
    """``main`` refuses the store before it initialises anything distributed."""
    path = str(tmp_path / "ic.zarr")
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.attrs.update(
        grid="ne1024pg2",
        initial_time="2024-10-02T12:00:00",
        **rotation_attrs(KIRK, center_rotation(_xyz(0.0, -90.0), *KIRK)),
    )
    zarr.consolidate_metadata(path)
    argv = ["run_screamcast_nudged.py", "--ic-store", path, "--correction", "none"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="needs --region-tiles"):
        runner.main()
