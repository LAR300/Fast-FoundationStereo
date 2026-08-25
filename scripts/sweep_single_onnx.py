# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
# SPDX-License-Identifier: Apache-2.0

"""
Export a matrix of single-ONNX Fast FoundationStereo models.

Sweeps (height, width, max_disp) so a downstream benchmark can trade latency
against the depth range each configuration can represent. Every config runs in
a FRESH subprocess: make_single_onnx.py monkey-patches module-level functions
in core.foundation_stereo before tracing, and it loads a model onto the GPU,
so reusing one process would leak both the patches and the allocator state
across configs.

RESOLUTION ORDER — resolutions here are HEIGHT x WIDTH, not the other way
round. That matches make_single_onnx.py's own --height/--width, the
`image_size: [H, W]` it writes into the sidecar .yaml, and the existing
20_30_48_iters_4_res_320x736.onnx (which is 320 tall by 736 wide). So the
config string for a 512-wide, 288-tall model is `288x512:256`.

max_disp must be a multiple of 32 and at most 416; make_single_onnx.py
explains why and rejects anything else.

Usage:
  python sweep_single_onnx.py \\
      --model_dir ../weights/20-30-48/model_best_bp2_serialize.pth \\
      --save_path ../weights/onnx/sweep --valid_iters 4

  python sweep_single_onnx.py --config 288x512:256 --config 256x448:224 ...
"""

import argparse
import logging
import os
import re
import subprocess
import sys
import time

code_dir = os.path.dirname(os.path.abspath(__file__))

# Defaults come from the depth range measured on a real mission bag
# (petro_data_validation characterize_stereo_range): camera Z is p50 1.31 m,
# p1 0.36 m, min 0.269 m, p99 2.48 m. The NEAR limit binds, so these pair each
# width with the max_disp that covers it.
#
#   288x512:256  16:9 exact, covers Z >= 0.263 m           <- primary target
#   256x448:224  -1.6% aspect, covers Z >= 0.263 m         <- aggressive
#   288x512:192  covers only Z >= 0.351 m                  <- price of the tail
#   320x576:256  +1.3% aspect, covers Z >= 0.296 m         <- safety margin
#   320x736:352  today's (wrong) aspect with max_disp sized properly, as an
#                apples-to-apples control against the deployed 320x736:192
DEFAULT_CONFIGS = [
    "288x512:256",
    "256x448:224",
    "288x512:192",
    "320x576:256",
    "320x736:352",
]

CONFIG_RE = re.compile(r"^(\d+)x(\d+):(\d+)$")


def parse_config(text):
    m = CONFIG_RE.match(text.strip())
    if not m:
        raise argparse.ArgumentTypeError(
            f"bad config {text!r}; expected HEIGHTxWIDTH:MAXDISP, e.g. 288x512:256")
    height, width, max_disp = (int(g) for g in m.groups())
    return height, width, max_disp


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model_dir", type=str,
        default=f"{code_dir}/../weights/20-30-48/model_best_bp2_serialize.pth",
        help="Serialized .pth checkpoint to export.")
    parser.add_argument(
        "--save_path", type=str, default=f"{code_dir}/../weights/onnx/sweep",
        help="Directory to write the ONNX/YAML pairs into.")
    parser.add_argument(
        "--config", type=parse_config, action="append", dest="configs",
        metavar="HxW:D",
        help="HEIGHTxWIDTH:MAXDISP. Repeatable. Overrides the default set.")
    parser.add_argument("--valid_iters", type=int, default=4,
                        help="GRU refinement iterations (default 4).")
    parser.add_argument("--prefix", type=str, default=None,
                        help="Name prefix; defaults to the checkpoint's parent "
                             "directory with dashes turned into underscores "
                             "(e.g. 20-30-48 -> 20_30_48).")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Leave configs whose .onnx already exists alone.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be exported, export nothing.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    configs = args.configs or [parse_config(c) for c in DEFAULT_CONFIGS]

    if not os.path.isfile(args.model_dir):
        sys.exit(f"ERROR: checkpoint not found: {args.model_dir}")

    prefix = args.prefix or os.path.basename(
        os.path.dirname(os.path.abspath(args.model_dir))).replace("-", "_")
    os.makedirs(args.save_path, exist_ok=True)

    exporter = os.path.join(code_dir, "make_single_onnx.py")
    results = []

    for height, width, max_disp in configs:
        name = f"{prefix}_iters{args.valid_iters}_res{height}x{width}_d{max_disp}"
        onnx_path = os.path.join(args.save_path, f"{name}.onnx")

        if args.skip_existing and os.path.isfile(onnx_path):
            logging.info("skip (exists): %s", name)
            results.append((name, "skipped", 0.0, os.path.getsize(onnx_path)))
            continue

        cmd = [
            sys.executable, exporter,
            "--model_dir", args.model_dir,
            "--save_path", args.save_path,
            "--height", str(height),
            "--width", str(width),
            "--max_disp", str(max_disp),
            "--valid_iters", str(args.valid_iters),
            "--onnx_name", name,
        ]

        if args.dry_run:
            print(" ".join(cmd))
            results.append((name, "dry-run", 0.0, 0))
            continue

        logging.info("exporting %s ...", name)
        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - started

        if proc.returncode != 0:
            # Surface the real cause rather than a bare non-zero exit: the
            # common failures here are the max_disp asserts and CUDA OOM, and
            # both say exactly what they are in the last few lines.
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
            logging.error("FAILED %s after %.0fs:\n%s", name, elapsed, tail)
            results.append((name, "FAILED", elapsed, 0))
            continue

        size = os.path.getsize(onnx_path) if os.path.isfile(onnx_path) else 0
        status = "ok" if size else "no output"
        results.append((name, status, elapsed, size))
        logging.info("%s -> %s (%.0fs, %.1f MB)", name, status, elapsed, size / 1e6)

    if args.dry_run:
        return 0

    # Validate before anyone spends an hour of trtexec on a malformed graph.
    try:
        import onnx
    except ImportError:
        onnx = None
        logging.warning("onnx not importable; skipping graph validation")

    print(f"\n{'model':<42} {'status':>9} {'export':>8} {'size':>9} {'check':>7}")
    print("-" * 82)
    failures = 0
    for name, status, elapsed, size in results:
        check = "-"
        if onnx is not None and status == "ok":
            try:
                onnx.checker.check_model(
                    os.path.join(args.save_path, f"{name}.onnx"), full_check=False)
                check = "pass"
            except Exception as exc:                      # noqa: BLE001
                check = "FAIL"
                logging.error("onnx.checker rejected %s: %s", name, exc)
        if status in ("FAILED", "no output") or check == "FAIL":
            failures += 1
        print(f"{name:<42} {status:>9} {elapsed:>7.0f}s {size / 1e6:>8.1f}M {check:>7}")

    print(f"\n{len(results) - failures}/{len(results)} usable -> {args.save_path}")
    if failures:
        print("Some configs failed; see the log above.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
