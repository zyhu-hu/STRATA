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
"""The grid file of a window and the stores on it: written by
``scripts/ace/build_stores.py``, read back as a run reads them
(``screamcast.drivers``)."""

import numpy as np
import pytest
import torch
import zarr

from screamcast.drivers import load_window_box, load_window_grid
from screamcast.window import GRID_FIELDS, GridRotation, WindowGrid
from screamcast.window._grid import check_stores_native, check_stores_on_grid
from scripts.ace import build_stores

ROWS, COLS, TILE = 3, 2, 4  # tiles; the outer box is 20 x 16 pixels
SHAPE = ((ROWS + 2) * TILE, (COLS + 2) * TILE)


def _grid(center=(19.1417, -45.0)) -> WindowGrid:
    """A grid whose every field differs at every pixel."""
    rng = np.random.default_rng(3)
    matrix = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return WindowGrid(
        n_rows=ROWS,
        n_cols=COLS,
        tile_size=TILE,
        rotation=GridRotation(center=center, matrix=matrix),
        fields={n: rng.normal(size=SHAPE).astype(np.float32) for n in GRID_FIELDS},
    )


def test_a_grid_file_reads_back_as_the_grid_that_was_written(tmp_path):
    grid = _grid()
    path = str(tmp_path / "grid.zarr")
    build_stores.write_window_grid(path, grid, "the command")
    back = load_window_grid(path)
    assert (back.n_rows, back.n_cols, back.tile_size) == (ROWS, COLS, TILE)
    assert back.shape == SHAPE
    assert back.rotation.center == grid.rotation.center
    np.testing.assert_array_equal(back.rotation.matrix, grid.rotation.matrix)
    for name in GRID_FIELDS:
        np.testing.assert_array_equal(back.fields[name], grid.fields[name])
    assert zarr.open_group(path).attrs["history"] == "the command"


def test_a_grid_refuses_fields_of_another_shape_or_type():
    grid = _grid()
    for bad in (grid.fields["lat"][1:], grid.fields["lat"].astype(np.float64)):
        with pytest.raises(ValueError, match="grid field lat"):
            WindowGrid.from_fields(grid.to_attrs(), {**grid.fields, "lat": bad})
    with pytest.raises(ValueError, match="not a window grid"):
        WindowGrid.from_fields({"tile_size": TILE}, grid.fields)


def test_stores_must_repeat_the_attributes_of_the_grid():
    grid = _grid()
    attrs = grid.to_attrs()
    check_stores_on_grid(attrs, {"a": {**attrs, "initial_time": "t"}, "b": attrs})
    matrix = list(attrs["rotation_matrix"])
    matrix[4] += 1e-9
    others = [
        {**attrs, "window_tiles": [ROWS, COLS + 1]},
        {**attrs, "tile_size": 2 * TILE},
        _grid(center=(19.1417, -44.0)).to_attrs(),  # another center
        {**attrs, "rotation_matrix": matrix},  # the same center, another turn
        {"initial_time": "t"},  # a store on the native grid
    ]
    for store in others:
        with pytest.raises(ValueError, match="s is not on the window grid"):
            check_stores_on_grid(attrs, {"s": store})


def test_a_window_box_is_the_channels_of_the_store_row_major(tmp_path):
    """3D channels are ``<array>_<level index>``, 2D ones the array; each is the
    store's flat field as rows of the grid's shape."""
    n = SHAPE[0] * SHAPE[1]
    rng = np.random.default_rng(5)
    u = rng.normal(size=(1, 4, n)).astype(np.float32)
    ps = rng.normal(size=(1, n)).astype(np.float32)
    root = zarr.open_group(str(tmp_path / "s.zarr"), mode="w")
    root.create_array("U", data=u)
    root.create_array("ps", data=ps)
    box = load_window_box(root, ["U_3", "ps", "U_0"], SHAPE, torch.device("cpu"))
    assert box.shape == (3, *SHAPE) and box.dtype == torch.float32
    for channel, flat in zip(box, (u[0, 3], ps[0], u[0, 0])):
        np.testing.assert_array_equal(channel.numpy(), flat.reshape(SHAPE))
    assert box[0, 2, 5] == u[0, 3, 2 * SHAPE[1] + 5]  # row 2, column 5


def test_a_global_run_takes_native_stores_only():
    """A store that names a window, a rotation or the box of columns it holds is not
    the whole native grid."""
    check_stores_native({"a": {"initial_time": "t", "grid": "ne1024pg2"}, "b": {}})
    partial = [
        _grid().to_attrs(),
        {"rotation_center": [19.0, -45.0], "rotation_matrix": [1.0] * 9},
        {"valid_box": [3, 640, 1408, 640, 1408]},
    ]
    for attrs in partial:
        with pytest.raises(ValueError, match="s is a store of a regional window"):
            check_stores_native({"native": {}, "s": attrs})


def test_a_window_box_reads_a_level_of_an_array_with_an_underscore(tmp_path):
    n = SHAPE[0] * SHAPE[1]
    rng = np.random.default_rng(1)
    z = rng.normal(size=(1, 3, n)).astype(np.float32)
    t2m = rng.normal(size=(1, n)).astype(np.float32)
    root = zarr.open_group(str(tmp_path / "s.zarr"), mode="w")
    root.create_array("z_mid", data=z)
    root.create_array("T_2m", data=t2m)
    box = load_window_box(root, ["z_mid_2", "T_2m"], SHAPE, torch.device("cpu"))
    np.testing.assert_array_equal(box[0].numpy(), z[0, 2].reshape(SHAPE))
    np.testing.assert_array_equal(box[1].numpy(), t2m[0].reshape(SHAPE))
    for unknown in ("qv_1", "z_mid", "z_mid_x", "T_2m_0"):
        with pytest.raises(ValueError, match="no channel"):
            load_window_box(root, [unknown], SHAPE, torch.device("cpu"))


def test_a_store_is_not_a_grid_file(tmp_path):
    path = str(tmp_path / "s.zarr")
    root = zarr.open_group(path, mode="w")
    root.attrs.update(_grid().to_attrs())
    root.create_array("lat", data=np.zeros(SHAPE, np.float32))
    with pytest.raises(ValueError, match="not a window grid file"):
        load_window_grid(path)
