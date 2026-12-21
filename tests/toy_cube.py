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
"""The gnomonic equiangular toy cube of the regional and replay tests."""

import numpy as np
import torch

from screamcast.cubesphere_transforms import faces_to_unstructured


def cube_latlon(n: int, pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gnomonic equiangular cube, cell centers, each face extended by ``pad`` cells."""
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


def cube_area(n: int) -> np.ndarray:
    """Cell areas (sr) of the equiangular cube: the gnomonic Jacobian, total 4 pi."""
    a = (np.arange(n) + 0.5) * (np.pi / 2 / n) - np.pi / 4
    X, Y = np.meshgrid(np.tan(a), np.tan(a), indexing="ij")
    jac = (1 + X**2) * (1 + Y**2) / (1 + X**2 + Y**2) ** 1.5
    area = np.broadcast_to(jac, (6, n, n))
    return area * (4 * np.pi / area.sum())


def cube_columns(faces: np.ndarray) -> np.ndarray:
    """``(6, n, n)`` face fields as the flat grid of a pg2 cubed sphere: face by face,
    element by element, each element as its 2 x 2 points."""
    n = faces.shape[-1]
    return faces_to_unstructured(torch.from_numpy(faces), ne=n // 2, npg=2).numpy()


def cube_native(n: int, unsigned_lon: bool = False):
    """The toy cube as a native grid, each array flat (``cube_columns``): statics that
    carry the index of their column, positions in degrees (longitudes from -180, or
    from 0 with ``unsigned_lon``) and areas."""
    lat, lon = (cube_columns(a.double().numpy()) for a in cube_latlon(n, 0))
    if unsigned_lon:
        lon = np.mod(lon, 360.0)
    index = np.arange(lat.size, dtype=np.float32)
    statics = {"phis": index, "sgh30": index + 0.5, "landfrac": -index}
    return statics, lat, lon, cube_columns(cube_area(n).astype(np.float32))
