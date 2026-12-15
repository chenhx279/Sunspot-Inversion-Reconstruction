# -*- coding: utf-8 -*-
"""Run the whole comparison: inputs -> sunspot_Sora inference -> 5-column figure.

    python run_compare.py                 # full run
    python run_compare.py --skip-sora     # reuse work/sora_pred/*.npz
    python run_compare.py --steps 20 --seed-avg 1   # fast preview

Each step is also runnable on its own; see ``README.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import compare_common as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PY = sys.executable


def _run(script: str, extra: list[str], title: str) -> None:
    path = os.path.join(C.HERE, script)
    print("\n" + "=" * 78)
    print(f"  {title}   ({script})")
    print("=" * 78, flush=True)
    t0 = time.time()
    rc = subprocess.call([PY, path, *extra], cwd=C.HERE)
    if rc != 0:
        raise SystemExit(f"{script} failed with exit code {rc}")
    print(f"-- {script} took {time.time() - t0:.0f}s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-sora", action="store_true",
                    help="do not re-run inference; reuse work/sora_pred/*.npz")
    ap.add_argument("--force", action="store_true",
                    help="re-sample every window even if its npz exists")
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--seed-avg", type=int, default=4, help="noise draws averaged")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    C.ensure_dirs()
    _run("step1_make_inputs.py", [], "Step 1 - build sora prompt npz (15 windows)")

    if args.skip_sora:
        n = len([f for f in os.listdir(C.SORA_OUT) if f.endswith(".npz")]) \
            if os.path.isdir(C.SORA_OUT) else 0
        print(f"\n--skip-sora: reusing {n} existing predictions in {C.SORA_OUT}")
        if n == 0:
            raise SystemExit("no predictions to reuse; run without --skip-sora")
    else:
        extra = ["--num-steps", str(args.steps),
                 "--seed-avg", str(args.seed_avg),
                 "--seed", str(args.seed)]
        if args.force:
            extra.append("--force")
        _run("step2_run_sora.py", extra, "Step 2 - sunspot_Sora inference")

    _run("step3_add_column.py", [], "Step 3 - append the 5th column")

    print("\n" + "=" * 78)
    print("done")
    print("=" * 78)
    print(f"  {os.path.join(C.OUT_DIR, 'fig2_lightcurve_to_image__unet_only.png')}")
    print(f"  {os.path.join(C.OUT_DIR, 'fig2_lightcurve_to_image__unet_vs_sora.png')}")
    print(f"  {os.path.join(C.OUT_DIR, 'sora_spot_summary.csv')}")
    run = os.path.join(C.SORA_OUT, "run.json")
    if os.path.exists(run):
        with open(run, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        print(f"  cfg_scale {meta['cfg_scale']}  steps {meta['num_steps']}  "
              f"seed_avg {meta['seed_avg']}  decoded "
              f"{meta['decoded_frames']}/{meta['num_frames']} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
