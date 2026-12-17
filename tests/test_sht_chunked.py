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
import numpy as np
import scipy.special
import torch

from screamcast.sht_chunked import (
    n_modes,
    real_sh_basis,
    sh_analysis,
    sh_synthesis,
)


def gauss_grid(lmax: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gauss-Legendre x uniform-longitude grid: exact quadrature up to degree 2*lmax."""
    nlat, nlon = lmax + 1, 2 * lmax + 2
    x, w = np.polynomial.legendre.leggauss(nlat)
    colat = np.repeat(np.arccos(x), nlon)
    lon = np.tile(2.0 * np.pi * np.arange(nlon) / nlon, nlat)
    weight = np.repeat(w, nlon) * (2.0 * np.pi / nlon)
    return torch.from_numpy(colat), torch.from_numpy(lon), torch.from_numpy(weight)


def scipy_real_harmonic(
    ell: int, m: int, colat: np.ndarray, lon: np.ndarray
) -> np.ndarray:
    """Real harmonic from scipy's complex one; scipy carries the Condon-Shortley phase
    (-1)^m, the module's basis does not."""
    y = scipy.special.sph_harm_y(ell, abs(m), colat, lon)
    if m == 0:
        return y.real
    return (-1) ** m * np.sqrt(2.0) * (y.real if m > 0 else y.imag)


def test_basis_matches_scipy_spherical_harmonics():
    rng = np.random.default_rng(0)
    colat = rng.uniform(0.0, np.pi, 64)
    lon = rng.uniform(-np.pi, np.pi, 64)
    lmax = 7
    basis = real_sh_basis(torch.from_numpy(colat), torch.from_numpy(lon), lmax).numpy()
    for ell in range(lmax + 1):
        for m in range(-ell, ell + 1):
            np.testing.assert_allclose(
                basis[:, ell * ell + ell + m],
                scipy_real_harmonic(ell, m, colat, lon),
                atol=2e-6,
                err_msg=f"degree {ell} order {m}",
            )


def test_analysis_inverts_synthesis_in_any_chunking():
    """882 points: one chunk by default, four of 256 (the smallest chunk) with a tiny
    ``max_basis_elems``."""
    lmax = 20
    colat, lon, weight = gauss_grid(lmax)
    gen = torch.Generator().manual_seed(1)
    coeffs = torch.randn(3, n_modes(lmax), dtype=torch.float64, generator=gen)
    field = sh_synthesis(coeffs, colat, lon, lmax)
    whole = sh_analysis(field, colat, lon, weight, lmax)
    chunked = sh_analysis(field, colat, lon, weight, lmax, max_basis_elems=1)
    for got in (whole, chunked):  # float32 bases: chunking changes the rounding
        np.testing.assert_allclose(got.numpy(), coeffs.numpy(), atol=2e-5)
