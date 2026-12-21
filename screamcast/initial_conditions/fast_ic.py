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
#
# Portions of this file are derived from HICCUP
# (https://github.com/E3SM-Project/HICCUP), released under the following license:
#
# HICCUP is released under the following 3-Clause BSD Open Source license.
#
# *******************************************************************************
# Copyright 2026, Lawrence Livermore National Security, LLC All Rights Reserved
#
# Software Name: Hindcast Initial Condition Creation Utility/Processor (HICCUP)
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# 3. Neither the names of Lawrence Livermore National Security, LLC or the
# Department of Energy nor the names of its contributors may be used to endorse
# or promote products derived from this software without specific prior written
# permission.
#
# THE SOFTWARE IS SUPPLIED "AS IS" WITHOUT WARRANTY OF ANY KIND.
#
# NEITHER THE UNITED STATES GOVERNMENT, NOR THE UNITED STATES DEPARTMENT OF
# ENERGY, NOR LAWRENCE LIVERMORE NATIONAL SECURITY, LLC, NOR ANY OF THEIR
# EMPLOYEES, MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR ASSUMES ANY LEGAL
# LIABILITY OR RESPONSIBILITY FOR THE ACCURACY, COMPLETENESS, OR USEFULNESS OF
# ANY INFORMATION, DATA, APPARATUS, PRODUCT, OR PROCESS DISCLOSED, OR REPRESENTS
# THAT ITS USE WOULD NOT INFRINGE PRIVATELY OWNED RIGHTS.
#
# *******************************************************************************
"""The HICCUP steps that take one pressure-level state (ERA5 or ECMWF HRES on the
0.25 deg grid) to the SCREAM ne1024pg2 L128 fields of an initial condition.

This is a torch port of the HICCUP EAMxx steps in HICCUP's NetCDF multifile
workflow (HICCUP commit 3dd04f3; these routines are the same at 0dec8bb, which
added the license above):

1. ``remap_horizontal_multifile``: apply the ncremap ``fv2fv_flx`` map file.
2. ``adjust_surface_pressure``: adjust ps from ERA5 to SCREAM PHIS.
3. ``remap_vertical_py``: log-pressure interpolation onto L128.
4. ``remove_supersaturation``: clip qv to saturation over liquid.

PotentialTemperature and hydrostatic z_mid (with virtual temperature) are then
computed on L128. Each kernel keeps the float32/float64 promotion and operation
order that HICCUP gets from numpy 2: on ten tropical-cyclone cases the output
matched the HICCUP pipeline bit for bit apart from rare last-bit differences in
transcendental functions.

The output is on the ne1024pg2 physics grid that STRATA is trained on. It is not
an initial condition EAMxx can start from: EAMxx reads its ICs on the np4 GLL
grid.

The vertical steps run one target level at a time over every column, bottom
up, so z_mid accumulates in HICCUP's order and ``build_ic`` yields each output
level as soon as it is final.

The functions here take and return arrays and tensors in memory.
``scripts/ace/build_stores.py`` reads the inputs, runs ``build_ic`` on one GPU and
writes the one-frame Zarr store.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import torch

from screamcast.initial_conditions.layout import NLEV

# PotentialTemperature and z_mid
RD = 287.05
CP = 1004.0
KAPPA = RD / CP
GRAV = 9.80616
RV_OVER_RD_M1 = 461.5 / RD - 1.0
# hiccup/hiccup_constants.py
STD_LAPSE = 0.0065
GRAVIT = 9.80616
R_GAS = 6.02214e26 * 1.38065e-23
RD_AIR = R_GAS / 28.966
R_VAPOR = R_GAS / 18.0
# hiccup/hiccup_state_adjustment.py and hiccup/hiccup_vertical_remap.py
PHIS_THRESHOLD = 1e-3
QV_MIN = 1.0e-9
T_LAPSE_PER_PA = 6.5e-4

# PressureLevelState key -> ARCO ERA5 variable
ATM_FIELDS = {
    "T_mid": "temperature",
    "qv": "specific_humidity",
    "U": "u_component_of_wind",
    "V": "v_component_of_wind",
    "omega": "vertical_velocity",
}
SFC_FIELDS = {
    "ps": "surface_pressure",
    "phis": "geopotential_at_surface",
    "T_2m": "2m_temperature",
}
# output level j is model level OUTPUT_LEVEL0 + OUTPUT_STRIDE * j (128[3::4])
OUTPUT_LEVEL0 = 3
OUTPUT_STRIDE = 4


@dataclass
class PressureLevelState:
    """One time of a pressure-level source (ERA5, HRES analysis or HRES forecast) on
    the 0.25 deg grid, north to south from Greenwich.

    ``atm`` fields are (nlev, nlat, nlon) with pressure increasing along nlev;
    ``sfc`` fields are (nlat, nlon); ``plev_pa`` is (nlev,) in Pa.
    """

    atm: dict[str, np.ndarray]
    sfc: dict[str, np.ndarray]
    plev_pa: np.ndarray


def csr_map(
    row: np.ndarray,
    col: np.ndarray,
    weights: np.ndarray,
    shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """The (n_b, n_a) float64 CSR matrix on device of an ncremap map's links:
    ``weights[i]`` takes source column ``col[i]`` to destination column ``row[i]``
    (both zero-based, int64), in any order."""
    # ncremap writes links sorted by (row, col); sort only if these are not
    if not np.all((np.diff(row) > 0) | ((np.diff(row) == 0) & (np.diff(col) > 0))):
        order = np.lexsort((col, row))
        row, col, weights = row[order], col[order], weights[order]
    crow = np.zeros(shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(row, minlength=shape[0]), out=crow[1:])
    return torch.sparse_csr_tensor(
        torch.from_numpy(crow).to(device),
        torch.from_numpy(col).to(device),
        torch.from_numpy(weights).to(device),
        size=shape,
    )


def remap_horizontal(
    remap: torch.Tensor, src: torch.Tensor, rows_per_chunk: int
) -> torch.Tensor:
    """Apply a (n_b, n_a) map to (n_a, F) float32 source fields.

    Returns (F, n_b) float32. Like ncremap, the sum is accumulated in float64
    and stored as float32.
    """
    n_b, n_a = remap.shape
    src64 = src.double()
    dst = torch.empty((src.shape[1], n_b), dtype=torch.float32, device=src.device)
    crow = remap.crow_indices()
    col = remap.col_indices()
    val = remap.values()
    for r0 in range(0, n_b, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, n_b)
        a, b = int(crow[r0]), int(crow[r1])
        block = torch.sparse_csr_tensor(
            crow[r0 : r1 + 1] - a, col[a:b], val[a:b], size=(r1 - r0, n_a)
        )
        dst[:, r0:r1] = (block @ src64).float().T
    return dst


def adjust_surface_pressure(
    ps: torch.Tensor,
    phis_src: torch.Tensor,
    t_bot: torch.Tensor,
    phis_dst: torch.Tensor,
    p_bot: float,
) -> torch.Tensor:
    """HICCUP ``adjust_surface_pressure`` for a pressure-level source.

    ``ps``, ``phis_src`` and ``t_bot`` (T on the lowest source level ``p_bot``)
    are the float32 remapped ERA5 fields; ``phis_dst`` is the float32 target
    PHIS. Returns float64 ps, unchanged where ``|phis_src - phis_dst|`` is
    within ``PHIS_THRESHOLD``.
    """
    alpha = STD_LAPSE * RD_AIR / GRAVIT
    ps64 = ps.double()
    t_star = t_bot.double() + (alpha * t_bot).double() * (ps64 / p_bot - 1.0)
    del_phis = phis_src - phis_dst
    ps_new = ps64 * torch.pow(
        1.0 + (alpha * del_phis).double() / (RD_AIR * t_star), 1.0 / alpha
    )
    return torch.where(del_phis.abs() > PHIS_THRESHOLD, ps_new, ps64)


def hybrid_pressure(a: float, b: float, p0: float, ps: torch.Tensor) -> torch.Tensor:
    """``a * p0 + b * ps`` in float64, as one element where ``b == 0``.

    On pure pressure levels every column has the same pressure, so the float64
    logs, divisions and powers that follow are evaluated once and broadcast.
    """
    if b == 0.0:
        return torch.full((1,), a * p0, dtype=torch.float64, device=ps.device)
    return a * p0 + b * ps


@dataclass
class Stencil:
    """Log-pressure interpolation weights for one target level.

    HICCUP's ``_interp_block`` weights depend only on pressure, so every field
    on a level shares them. ``i0``/``i1`` (1, m) bracket the target in the
    increasing source levels and ``w`` (m,) is the float64 weight, where m is
    the number of columns or 1 on a pure pressure level.
    """

    p: torch.Tensor
    log_p: torch.Tensor
    i0: torch.Tensor
    i1: torch.Tensor
    w: torch.Tensor


def log_pressure_stencil(p: torch.Tensor, log_p_source: torch.Tensor) -> Stencil:
    """Bracket float64 target pressures ``p`` (m,) in ``log_p_source`` (K,)."""
    log_p = torch.log(p)
    i1 = torch.searchsorted(log_p_source, log_p).clamp_(1, log_p_source.numel() - 1)
    i0 = i1 - 1
    x0 = log_p_source[i0]
    w = (log_p - x0) / (log_p_source[i1] - x0)
    return Stencil(p, log_p, i0[None], i1[None], w)


def interp_level(
    stencil: Stencil,
    f_source: torch.Tensor,
    p_source: torch.Tensor,
    log_p_source: torch.Tensor,
    lapse: bool,
) -> torch.Tensor:
    """HICCUP ``_interp_block`` (log pressure, shared source levels) on one level.

    ``f_source`` is (K, n) float32 on the increasing pressures ``p_source``
    (with logs ``log_p_source``). Targets outside the source range take the
    end values; with ``lapse`` (temperature), targets below the lowest source
    level follow ``T_LAPSE_PER_PA`` instead. Returns (n,) float32.
    """
    shape = (1, f_source.shape[1])
    y0 = torch.gather(f_source, 0, stencil.i0.expand(shape))[0]
    dy = torch.gather(f_source, 0, stencil.i1.expand(shape))[0] - y0
    y = y0.double() + stencil.w * dy.double()
    bottom = f_source[-1].double()
    y = torch.where(stencil.log_p < log_p_source[0], f_source[0].double(), y)
    y = torch.where(stencil.log_p > log_p_source[-1], bottom, y)
    if lapse:
        p_bot = p_source[-1]
        y = torch.where(
            stencil.p > p_bot, bottom + T_LAPSE_PER_PA * (stencil.p - p_bot), y
        )
    return y.float()


def remove_supersaturation(
    qv: torch.Tensor, t: torch.Tensor, p_hpa: torch.Tensor
) -> torch.Tensor:
    """HICCUP ``remove_supersaturation``: float32 qv and T, float64 p in hPa.

    Returns float64 qv clipped to Bolton saturation over liquid, with negative
    values set to ``QV_MIN``.
    """
    es = 6.112 * torch.exp(17.67 * (t - 273.0) / (t - 273.0 + 243.5))
    r_sat = ((RD_AIR / R_VAPOR) * es).double() / (p_hpa - es.double())
    qv_sat = r_sat / (1.0 + r_sat)
    qv_sat = torch.where(qv_sat >= 0.0, qv_sat, 1.0)
    qv64 = qv.double()
    rh = qv64 / qv_sat
    out = torch.where(rh > 1.0, qv_sat, qv64)
    return torch.where(rh < 0.0, QV_MIN, out)


def potential_temperature(t: torch.Tensor, p: torch.Tensor, p0: float):
    """``T (P0/p)^(Rd/cp)`` in float64."""
    return t * torch.pow(p0 / p.clamp(min=1.0), KAPPA)


def build_ic(
    era5: PressureLevelState,
    remap: Callable[[torch.Tensor], torch.Tensor],
    phis_dst: torch.Tensor,
    vert: dict[str, np.ndarray],
    p0: float,
) -> Iterator[tuple[str, int, torch.Tensor]]:
    """Run the HICCUP steps on device and yield each output as ``(name, j, field)``.

    ``remap`` takes the (n_a, F) float32 source fields to (F, ncol) float32:
    ``remap_horizontal`` with a map file, or another interpolation to the columns.
    3D outputs are yielded per output level ``j`` as (ncol,) float32; ``T_2m``
    and ``ps`` are yielded with ``j = 0``. ``phis_dst`` is the float32 SCREAM
    PHIS on device.
    """
    device = phis_dst.device
    nk = era5.plev_pa.size
    n_a = era5.sfc["ps"].size
    atm_names = list(ATM_FIELDS)
    src = torch.cat(
        [
            torch.from_numpy(era5.atm[name]).to(device).reshape(nk, n_a).T
            for name in atm_names
        ]
        + [
            torch.from_numpy(era5.sfc[name]).to(device).reshape(n_a, 1)
            for name in SFC_FIELDS
        ],
        dim=1,
    )
    dst = remap(src)
    del src
    fields = {name: dst[i * nk : (i + 1) * nk] for i, name in enumerate(atm_names)}
    ps_era5, phis_era5, t_2m = dst[len(atm_names) * nk :]
    p_source = torch.from_numpy(era5.plev_pa).to(device)
    log_p_source = torch.log(p_source)

    ps = adjust_surface_pressure(
        ps_era5, phis_era5, fields["T_mid"][-1], phis_dst, float(era5.plev_pa[-1])
    )
    yield "T_2m", 0, t_2m
    yield "ps", 0, ps.float()

    hyam, hybm, hyai, hybi = (
        vert[k].tolist() for k in ("hyam", "hybm", "hyai", "hybi")
    )
    z_int = phis_dst.double() / GRAV
    p_int_bot = hybrid_pressure(hyai[NLEV], hybi[NLEV], p0, ps).clamp(min=1.0e-6)
    for k in range(NLEV - 1, -1, -1):
        st = log_pressure_stencil(
            hybrid_pressure(hyam[k], hybm[k], p0, ps), log_p_source
        )
        t = interp_level(st, fields["T_mid"], p_source, log_p_source, lapse=True)
        qv_raw = interp_level(st, fields["qv"], p_source, log_p_source, lapse=False)
        qv = remove_supersaturation(qv_raw, t, st.p / 1e2)
        # hydrostatic heights, summed over the interfaces from the surface up
        tv = t.double() * (1.0 + RV_OVER_RD_M1 * qv.clamp(min=0.0))
        scale = RD * tv / GRAV
        p_int_top = hybrid_pressure(hyai[k], hybi[k], p0, ps).clamp(min=1.0e-6)
        if k % OUTPUT_STRIDE == OUTPUT_LEVEL0:
            j = (k - OUTPUT_LEVEL0) // OUTPUT_STRIDE
            z_mid = z_int + scale * torch.log(p_int_bot / st.p.clamp(min=1.0e-6))
            yield "z_mid", j, z_mid.float()
            theta = potential_temperature(t.double(), st.p, p0)
            yield "PotentialTemperature", j, theta.float()
            yield "qv", j, qv.float()
            for name in ("U", "V", "omega"):
                yield name, j, interp_level(
                    st, fields[name], p_source, log_p_source, False
                )
        z_int = z_int + scale * torch.log(p_int_bot / p_int_top)
        p_int_bot = p_int_top
