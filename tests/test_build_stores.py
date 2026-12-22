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
"""``scripts/ace/build_stores.py``: its command line, the grid file it writes from the
files of a toy cube, and the stores it writes on a grid, read back as a run reads them.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
import xarray as xr
import zarr

from screamcast.cubesphere_transforms import unstructured_to_6faces
from screamcast.drivers import load_window_box, load_window_grid
from screamcast.initial_conditions.layout import NLEV_SUBSET, VARS_3D
from screamcast.initial_conditions.target_grid import TargetGrid, window_target
from screamcast.window import check_stores_on_grid
from scripts.ace import build_stores
from tests.toy_cube import cube_native

FACE, TILE = 16, 2  # the toy cube: 8 x 8 tiles a face
NLAT, NLON = 7, 12
CPU = torch.device("cpu")
STORES = ["build_stores.py", "stores", "--init", "2024-10-02T12", "--leads", "0", "6"]
STORES += ["--tag-prefix", "kirk", "--out-dir", "DIR", "--vert", "L128"]
NATIVE = ["--phis", "PHIS", "--latlon", "LATLON", "--scream-ref", "REF"]


@pytest.mark.parametrize(
    "extra, ok",
    [
        (["--grid", "GRID"], True),
        (["--map", "MAP", *NATIVE], True),
        ([], False),  # neither
        (["--map", "MAP", "--grid", "GRID", *NATIVE], False),  # both
        (["--map", "MAP"], False),  # the native grid needs its inputs
        (["--map", "MAP", *NATIVE[:4]], False),  # all three of them
        # which a grid file replaces: none may come with it
        (["--grid", "GRID", "--phis", "PHIS"], False),
        (["--grid", "GRID", "--latlon", "LATLON"], False),
        (["--grid", "GRID", "--scream-ref", "REF"], False),
    ],
)
def test_stores_takes_a_map_or_a_grid(monkeypatch, extra, ok):
    monkeypatch.setattr(sys, "argv", [*STORES, *extra])
    if ok:
        args = build_stores.parse_args()
        assert args.command == "stores" and args.leads == [0, 6]
    else:
        with pytest.raises(SystemExit):
            build_stores.parse_args()


def test_stores_refuses_a_start_off_the_hour_and_abbreviated_options(monkeypatch):
    ok = [*STORES, "--grid", "GRID"]
    minutes = [a.replace("2024-10-02T12", "2024-10-02T12:30") for a in ok]
    seconds = [a.replace("2024-10-02T12", "2024-10-02T12:00:01") for a in ok]
    abbreviated = [a.replace("--out-dir", "--out") for a in ok]
    for argv in (minutes, seconds, abbreviated):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            build_stores.parse_args()


def test_the_grid_command_line(monkeypatch):
    grid = ["build_stores.py", "grid", "--center=-20,150", "--window-tiles", "4,2"]
    grid += ["--tile-size", "128", "--scrip", "SCRIP", "--out", "GRID", *NATIVE]
    monkeypatch.setattr(sys, "argv", grid)
    args = build_stores.parse_args()
    assert (args.command, args.center, args.tile_size) == ("grid", "-20,150", 128)
    refused = [
        [a.replace("--tile-size", "--tile") for a in grid],  # abbreviated
        [a.replace("--center=-20,150", "--center=-91,150") for a in grid],
        [a.replace("4,2", "4") for a in grid],
        [a.replace("128", "100") for a in grid],  # does not divide a face
    ]
    for argv in refused:
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            build_stores.parse_args()


def _toy_inputs(tmp_path):
    """The native files of the toy cube, as ``build_stores.py grid`` reads them."""
    statics, lat, lon, area = cube_native(FACE)
    xr.Dataset(
        {
            "lat": ("ncol", lat, {"units": "degrees_north"}),
            "lon": ("ncol", lon, {"units": "degrees_east"}),
        }
    ).to_netcdf(tmp_path / "latlon.nc")
    xr.Dataset({"grid_area": ("grid_size", area.astype(np.float64))}).to_netcdf(
        tmp_path / "scrip.nc"
    )
    zarr.create_array(str(tmp_path / "phis.zarr"), data=statics["phis"])
    (tmp_path / "ref").mkdir()
    for name in ("sgh30", "landfrac"):
        zarr.create_array(str(tmp_path / "ref" / f"{name}.zarr"), data=statics[name])
    return statics, lat, area


def _grid_args(tmp_path, out, window_tiles="3,1", center="0,0"):
    return argparse.Namespace(
        center=center,
        window_tiles=window_tiles,
        tile_size=TILE,
        latlon=str(tmp_path / "latlon.nc"),
        phis=str(tmp_path / "phis.zarr"),
        scream_ref=str(tmp_path / "ref"),
        scrip=str(tmp_path / "scrip.nc"),
        out=out,
        device="cpu",
    )


def _cut(flat, box):
    face, r0, r1, c0, c1 = box
    faces = unstructured_to_6faces(torch.from_numpy(flat), ne=FACE // 2, npg=2)
    return faces[face, r0:r1, c0:c1].numpy()


def test_the_grid_command_writes_the_grid_of_the_toy_cube(monkeypatch, tmp_path):
    """A quarter turn about the pole (center 0, 0) puts face 3 on face 0, pixel on
    pixel: the 3 x 1 window with its frame holds the statics of the same pixels of
    face 0, each from its own file, and its own areas."""
    statics, lat, area = _toy_inputs(tmp_path)
    monkeypatch.setattr(build_stores, "NCOL", lat.size)
    out = str(tmp_path / "grid.zarr")
    build_stores.build_grid(_grid_args(tmp_path, out))
    grid = load_window_grid(out)
    assert (grid.n_rows, grid.n_cols, grid.tile_size) == (3, 1, TILE)
    source = _cut(np.arange(lat.size, dtype=np.float32), (0, 2, 12, 4, 10))
    np.testing.assert_array_equal(grid.fields["phis"], source)
    np.testing.assert_array_equal(grid.fields["sgh30"], source + 0.5)
    np.testing.assert_array_equal(grid.fields["landfrac"], -source)
    np.testing.assert_array_equal(grid.fields["area"], _cut(area, (3, 2, 12, 4, 10)))
    history = zarr.open_group(out, mode="r").attrs["history"]
    assert history[:4].isdigit() and history[10] == "T"  # an absolute timestamp


def test_the_grid_command_replaces_a_grid_file_and_nothing_else(monkeypatch, tmp_path):
    """``--out`` pointed at a directory of stores must not delete them."""
    _, lat, _ = _toy_inputs(tmp_path)
    monkeypatch.setattr(build_stores, "NCOL", lat.size)
    stores = tmp_path / "ics"
    store = stores / "store.zarr"  # a store on a grid: its attributes, other arrays
    (store / "U").mkdir(parents=True)
    attrs = {"window_tiles": [3, 1], "tile_size": TILE}
    attrs.update(rotation_center=[0.0, 0.0], rotation_matrix=[0.0] * 9)
    metadata = json.dumps({"attributes": attrs})
    (store / "zarr.json").write_text(metadata)
    fields = tmp_path / "fields"  # a grid file's arrays without its attributes
    for name in ("lat", "lon", "phis", "sgh30", "landfrac", "area"):
        (fields / name).mkdir(parents=True)
    (fields / "zarr.json").write_text("{}")
    for target in (stores, store, fields):
        with pytest.raises(SystemExit, match="not a window grid file"):
            build_stores.build_grid(_grid_args(tmp_path, str(target)))
    assert (store / "zarr.json").read_text() == metadata and (store / "U").is_dir()
    assert (fields / "lat").is_dir()

    out = str(tmp_path / "grid.zarr")
    build_stores.build_grid(_grid_args(tmp_path, out, window_tiles="3,1"))
    build_stores.build_grid(_grid_args(tmp_path, out, window_tiles="2,2"))
    assert load_window_grid(out).shape == (8, 8)


def _fill(writer, ncol, bad=False):
    rng = np.random.default_rng(4)
    for name in ("phis", "lat", "lon", "sgh30", "landfrac", "T_2m", "ps", "coszr"):
        writer.submit(name, 0, rng.uniform(-1.0, 1.0, ncol).astype(np.float32))
    for name in VARS_3D:
        for j in range(NLEV_SUBSET):
            values = rng.uniform(-1.0, 1.0, ncol).astype(np.float32)
            if bad and name == "U" and j == 0:
                values[3] = np.inf
            writer.submit(name, j, values)


@pytest.mark.parametrize("bad", [False, True])
def test_a_store_records_its_provenance_and_refuses_a_non_finite_u(tmp_path, bad):
    out = str(tmp_path / "ic.zarr")
    with ThreadPoolExecutor(2) as pool:
        writer = build_stores.ChunkWriter(
            out, 10, "2016-03-20T12:00:00", "src", "h", pool
        )
        _fill(writer, 10, bad)
        if bad:
            with pytest.raises(SystemExit, match="non-finite"):
                writer.close()
            return
        writer.close()
    attrs = zarr.open_consolidated(out, mode="r").attrs
    assert attrs["history"] == "h" and attrs["ic_source"] == "src"


class _Recorder:
    """Stands in for ``ChunkWriter``: keeps what ``write_store`` submits."""

    written: dict = {}

    def __init__(self, out, ncol, *args):
        type(self).written = {"ncol": ncol}
        zarr.open_group(out, mode="w")

    def submit(self, name, j, data):
        self.written[name] = np.asarray(data)

    def close(self):
        pass


def test_write_store_writes_every_field_of_the_columns(monkeypatch, tmp_path):
    """The statics as given and what ``build_ic`` yields, for the grid's number of
    columns, with the grid's attributes on the store."""
    ncol = 64
    names = ("phis", "lat", "lon", "sgh30", "landfrac")
    statics = {
        n: np.arange(ncol, dtype=np.float32) % (9 + i) for i, n in enumerate(names)
    }
    remapped = torch.from_numpy(statics["sgh30"] + 0.5)

    def build_ic(state, remap, phis_dst, vert, p0):
        yield "T_2m", 0, remap(None)[0]
        yield "ps", 0, phis_dst

    monkeypatch.setattr(build_stores, "build_ic", build_ic)
    monkeypatch.setattr(build_stores, "ChunkWriter", _Recorder)
    attrs = {"window_tiles": [2, 2], "tile_size": 2}
    zeros = np.zeros(ncol)
    grid = TargetGrid(statics, zeros, zeros, lambda src: remapped[None], attrs)
    out = str(tmp_path / "s.zarr")
    kw = dict(source="", history="", writers=None, device=CPU)
    build_stores.write_store(out, None, "2024-10-02T12", grid, {}, 0.0, **kw)
    assert dict(zarr.open_group(out).attrs) == attrs
    written = _Recorder.written
    assert written["ncol"] == ncol
    want = {"T_2m": remapped.numpy(), "ps": statics["phis"], **statics}
    for name, values in want.items():
        np.testing.assert_array_equal(written[name], values, err_msg=name)


def test_write_store_computes_coszr_at_the_columns_and_the_valid_time(
    monkeypatch, tmp_path
):
    """At noon UTC on the June solstice (declination 23.44 deg): the sun is 36.56 deg
    from the zenith at 60 N on Greenwich, and four hours past noon on the equator at
    60 E. Latitude and longitude swapped would give the other value at each."""
    monkeypatch.setattr(build_stores, "build_ic", lambda *a: iter(()))
    monkeypatch.setattr(build_stores, "ChunkWriter", _Recorder)
    lat, lon = np.array([60.0, 0.0]), np.array([0.0, 60.0])
    names = ("phis", "lat", "lon", "sgh30", "landfrac")
    statics = {n: np.zeros(2, np.float32) for n in names}
    grid = TargetGrid(statics, lat, lon, lambda src: None, {})
    kw = dict(source="", history="", writers=None, device=CPU)
    out = str(tmp_path / "s.zarr")
    build_stores.write_store(out, None, "2024-06-21T12", grid, {}, 0.0, **kw)
    declination = np.radians(23.44)
    want = [
        np.cos(np.radians(60.0) - declination),
        np.cos(declination) * np.cos(np.radians(60.0)),
    ]
    np.testing.assert_allclose(_Recorder.written["coszr"], want, atol=0.02)


def test_a_store_built_on_a_grid_file_reads_back_as_its_box(monkeypatch, tmp_path):
    """Grid file, then a store on it through the real writer, then what a run reads:
    the store is on the grid, and a channel is the grid's box, row-major."""
    _, lat, _ = _toy_inputs(tmp_path)
    monkeypatch.setattr(build_stores, "NCOL", lat.size)
    path = str(tmp_path / "grid.zarr")
    build_stores.build_grid(_grid_args(tmp_path, path, center="19.1417,-45.0"))
    grid = load_window_grid(path)
    target = window_target(grid, NLAT, NLON, CPU)
    rows, cols = grid.shape
    marker = torch.arange(rows * cols, dtype=torch.float32)

    def build_ic(state, remap, phis_dst, vert, p0):
        yield "T_2m", 0, marker
        yield "ps", 0, phis_dst
        for name in VARS_3D:
            for j in range(NLEV_SUBSET):
                yield name, j, marker + j

    monkeypatch.setattr(build_stores, "build_ic", build_ic)
    out = str(tmp_path / "s.zarr")
    with ThreadPoolExecutor(2) as pool:
        kw = dict(source="src", history="h", writers=pool, device=CPU)
        build_stores.write_store(
            out, None, "2024-10-02T12:00:00", target, {}, 0.0, **kw
        )
    root = zarr.open_consolidated(out, mode="r")
    check_stores_on_grid(grid.to_attrs(), {out: root.attrs})
    box = load_window_box(root, ["U_5", "T_2m", "ps"], grid.shape, CPU)
    pixel = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    np.testing.assert_array_equal(box[0].numpy(), pixel + 5)
    np.testing.assert_array_equal(box[1].numpy(), pixel)
    np.testing.assert_array_equal(box[2].numpy(), grid.fields["phis"])
    stored_lon = np.asarray(root["lon"][:]).reshape(rows, cols)
    np.testing.assert_array_equal(stored_lon, grid.fields["lon"])
