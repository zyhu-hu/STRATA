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
"""The grid of a window: what depends on the region and not on a date.

A grid file (``scripts/ace/build_stores.py grid``) holds ``GRID_FIELDS`` on the window
and its boundary tiles and the attributes ``WindowGrid.to_attrs()``. The stores of a
window (``build_stores.py stores --grid``) hold their fields on the same points,
row-major, and carry the same attributes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from screamcast.window._grid_rotation import GridRotation

GRID_FIELDS = ("lat", "lon", "phis", "sgh30", "landfrac", "area")
WINDOW_ATTRS = ("window_tiles", "tile_size", "rotation_center", "rotation_matrix")


@dataclass(frozen=True, eq=False)
class WindowGrid:
    """A window of ``n_rows x n_cols`` tiles of ``tile_size`` pixels and the fields on
    its outer box, the window with its one-tile frame of boundary tiles.

    ``fields`` holds ``GRID_FIELDS``, each ``(rows, cols)`` float32, rows south to
    north: ``lat``/``lon`` the true positions in degrees, ``phis``, ``sgh30`` and
    ``landfrac`` the SCREAM statics there, ``area`` the cell areas in steradians.
    ``rotation`` is the rotation of the cubed sphere that put the window there."""

    n_rows: int
    n_cols: int
    tile_size: int
    rotation: GridRotation
    fields: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        if tuple(self.fields) != GRID_FIELDS:
            raise ValueError(
                f"grid fields {tuple(self.fields)}, expected {GRID_FIELDS}"
            )
        for name, field in self.fields.items():
            if field.shape != self.shape or field.dtype != np.float32:
                raise ValueError(
                    f"grid field {name} is {field.dtype} {field.shape}, expected "
                    f"float32 {self.shape}"
                )

    @property
    def shape(self) -> tuple[int, int]:
        """Pixels of the outer box, ``(rows, cols)``."""
        ts = self.tile_size
        return (self.n_rows + 2) * ts, (self.n_cols + 2) * ts

    def to_attrs(self) -> dict:
        """The attributes that a grid file and every store on it record."""
        return {
            "window_tiles": [self.n_rows, self.n_cols],
            "tile_size": self.tile_size,
            **self.rotation.to_attrs(),
        }

    @classmethod
    def from_fields(
        cls, attrs: Mapping, fields: Mapping[str, np.ndarray]
    ) -> WindowGrid:
        """The grid of a grid file: its attributes and its ``GRID_FIELDS`` arrays."""
        missing = [name for name in WINDOW_ATTRS if name not in attrs]
        if missing:
            raise ValueError(f"not a window grid: no attribute {missing}")
        n_rows, n_cols = (int(v) for v in attrs["window_tiles"])
        return cls(
            n_rows=n_rows,
            n_cols=n_cols,
            tile_size=int(attrs["tile_size"]),
            rotation=GridRotation.from_attrs(attrs),
            fields={name: np.asarray(fields[name]) for name in GRID_FIELDS},
        )


def check_stores_on_grid(grid_attrs: Mapping, stores: Mapping[str, Mapping]) -> None:
    """Refuse a store that is not on the grid: ``stores`` maps each store's path to its
    attributes, which must repeat the grid's ``WINDOW_ATTRS``."""
    want = {name: grid_attrs[name] for name in WINDOW_ATTRS}
    for path, attrs in stores.items():
        got = {name: attrs.get(name) for name in WINDOW_ATTRS}
        if _plain(got) != _plain(want):
            raise ValueError(
                f"{path} is not on the window grid: its attributes are {_plain(got)}, "
                f"the grid's {_plain(want)}. Build it with build_stores.py stores --grid on "
                "this grid file"
            )


def check_stores_native(stores: Mapping[str, Mapping]) -> None:
    """Refuse, for a global run, a store that is not the whole native grid: one whose
    attributes (``stores`` maps each path to them) name a window, a rotation or a
    ``valid_box`` of the columns it holds."""
    for path, attrs in stores.items():
        found = [name for name in (*WINDOW_ATTRS, "valid_box") if name in attrs]
        if found:
            raise ValueError(
                f"{path} is a store of a regional window (attributes {found}): a "
                "global run needs stores on the native grid (build_stores.py stores "
                "--map); a window run takes its grid file with --window-grid"
            )


def _plain(attrs: Mapping) -> dict:
    """Attribute values as lists of floats, to compare a file's with a grid's."""
    out = {}
    for name, value in attrs.items():
        if value is None:
            out[name] = None
        else:
            out[name] = [float(v) for v in np.atleast_1d(np.asarray(value)).ravel()]
    return out
