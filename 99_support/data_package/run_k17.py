# -*- coding: utf-8 -*-
"""Run the whole Kepler-17 chain: light curve -> N windows -> spots -> figures.

    python run_k17.py                       # full run
    python run_k17.py --skip-chain          # redraw figures from work/cases
    python run_k17.py --limit 2             # two windows, to see it work

Equivalent to running the three steps by hand::

    python step1_build_windows.py
    python step2_run_chain.py --mask-scale 2
    python step3_make_figures.py

Everything is plain ``.py``; there is no notebook anywhere in this pipeline.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import k17_common as K

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PY = sys.executable


def _run(script: str, extra: list[str], title: str) -> None:
    path = os.path.join(K.HERE, script)
    if not os.path.exists(path):
        raise SystemExit(f"missing script: {path}")
    print("\n" + "=" * 78)
    print(f"  {title}   ({script})")
    print("=" * 78, flush=True)
    t0 = time.time()
    rc = subprocess.call([PY, path, *extra], cwd=K.HERE)
    if rc != 0:
        raise SystemExit(f"{script} failed with exit code {rc}")
    print(f"-- {script} took {time.time() - t0:.0f}s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-windows", action="store_true",
                    help="reuse the npz already in work/dataset_kepler17")
    ap.add_argument("--skip-chain", action="store_true",
                    help="reuse work/cases and only redraw the figures")
    ap.add_argument("--n", type=int, default=0,
                    help="how many windows to build (0 = step1's TARGET_N, "
                         "which matches the shipped 20-window set)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N windows (probe run)")
    ap.add_argument("--mask-scale", type=float, default=2.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-max", type=int, default=0,
                    help="override PINN_N_MAX")
    ap.add_argument("--amp-scale", default="auto",
                    help="'auto' = put the windows inside the PINN calibration "
                         "domain, 1.0 = raw amplitude")
    ap.add_argument("--transit-mask", choices=("auto", "always", "never"),
                    default="auto",
                    help="auto = mask the planet only if it is measured to be "
                         "present in this curve")
    args = ap.parse_args(argv)

    K.ensure_dirs()

    if not args.skip_windows and not args.skip_chain:
        extra = ["--amp-scale", str(args.amp_scale),
                 "--transit-mask", args.transit_mask]
        if args.n:
            extra += ["--n", str(args.n)]
        _run("step1_build_windows.py", extra, "Step 1 - build windows")

    if not args.skip_chain:
        extra = ["--mask-scale", str(args.mask_scale), "--device", args.device]
        if args.n_max:
            extra += ["--n-max", str(args.n_max)]
        if args.limit:
            extra += ["--limit", str(args.limit)]
        _run("step2_run_chain.py", extra, "Step 2 - PINN + U-Net chain")

    _run("step3_make_figures.py", ["--out", K.FIG_DIR],
         "Step 3 - figures in the figures15_rising_s2 layout")

    _run("step4_three_row_figure.py", ["--out", K.FIG_DIR],
         "Step 4 - published Fig.9 vs ours, 20 columns")

    print("\n" + "=" * 78)
    print("done")
    print("=" * 78)
    if os.path.isdir(K.FIG_DIR):
        for f in sorted(os.listdir(K.FIG_DIR)):
            p = os.path.join(K.FIG_DIR, f)
            print(f"  {f:<34}{os.path.getsize(p) / 1e6:7.2f} MB")
    print(f"\n  windows: {K.WIN_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
