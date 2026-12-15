#!/usr/bin/env python3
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
"""Build the replay / anchored-ring driver targets of a run (``screamcast.replay_targets``).

``run_screamcast_nudged.py`` starts this script as its producer process
(``ProducerProcess``); run by hand it builds the targets ahead of a run, on a node
that can reach the source, say::

    python scripts/ace/replay_producer.py --spec SPEC.json --out-dir DIR \\
        --run-init 2024-09-25T12 --hours 6 12 18 \\
        [--region 3,10,14,7,11 --tile-size 128 [--ring]]
"""

from __future__ import annotations

import argparse
import sys

from screamcast.history import history_entry
from screamcast.replay_targets import MODES, produce


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--spec", required=True, help="source spec (JSON)")
    p.add_argument("--out-dir", required=True, help="the target directory")
    p.add_argument(
        "--run-dir",
        default=None,
        help="FAILED, DONE and the run's markers (default: --out-dir)",
    )
    p.add_argument("--run-init", required=True, help="run start, YYYY-MM-DDTHH (UTC)")
    p.add_argument("--hours", required=True, nargs="+", type=int, help="run hours")
    p.add_argument(
        "--gates",
        type=int,
        nargs="+",
        help="per target, the analysis hour a gated producer waits for (-1: none); "
        "default the previous target's",
    )
    p.add_argument("--mode", choices=MODES, default="ahead")
    p.add_argument(
        "--vars",
        default="U,V,PotentialTemperature,qv,z_mid,omega,T_2m",
        help="replayed variables (all levels of the 3D ones)",
    )
    p.add_argument("--region", default=None, help="build only this --region window")
    p.add_argument(
        "--ring",
        action="store_true",
        help="also the window's ring tiles (anchored ring)",
    )
    p.add_argument("--tile-size", type=int, default=128)
    p.add_argument("--face-size", type=int, default=2048)
    p.add_argument("--group-columns", type=int, default=1 << 21)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    produce(
        spec=args.spec,
        out_dir=args.out_dir,
        run_dir=args.run_dir,
        run_init=args.run_init,
        hours=args.hours,
        gates=None
        if args.gates is None
        else [None if g < 0 else g for g in args.gates],
        mode=args.mode,
        stems=args.vars.split(","),
        region=args.region,
        ring=args.ring,
        tile_size=args.tile_size,
        face_size=args.face_size,
        group_columns=args.group_columns,
        device=args.device,
        history=history_entry([sys.executable, *sys.argv]),
    )


if __name__ == "__main__":
    main()
