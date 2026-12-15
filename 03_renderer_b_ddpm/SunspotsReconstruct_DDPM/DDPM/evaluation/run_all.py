# -*- coding: utf-8 -*-
"""Run the whole fix ladder in one process, in order.

Each stage is one ``train_v2`` / ``train_ddpm`` call, so a crash in stage N leaves
stages 1..N-1 on disk and the log says exactly where it stopped.

    0. baseline      original checkpoint, evaluated here (no training)
    1. v2_plain      new data pipeline only: per-frame flux, no augmentation,
                     no FiLM, no depth term.  This is the reference the three
                     fixes are measured against -- retraining the original recipe
                     on this machine would take hours and would confound the
                     comparison with a different epoch count anyway.
    2. v2_aug        + step 1 (mask augmentation)
    3. v2_aug_film   + step 2 (FiLM over the light curve)
    4. v2_aug_film_depth  + step 3 (depth loss)
    5. ddpm          + step 4 (pixel-space diffusion)

Usage::

    python run_all.py                  # everything (30 epochs, ~2 h on an 8 GiB GPU)
    python run_all.py --epochs 12      # shorter run

Notes
-----
``--batch`` defaults to 16 rather than 32 on purpose.  This machine has 15.7 GiB
of RAM and often only 1-3 GiB free; at ``--batch 32`` one run died mid-stage with
``numpy._exceptions._ArrayMemoryError`` while an unrelated process held memory.
Do not run ``viz_compare.py`` concurrently with training for the same reason.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import ddpm_paths as P                                     # noqa: E402

STAGES = [
    ("v2_plain", "unet", []),
    ("v2_aug", "unet", ["--augment"]),
    ("v2_aug_film", "unet", ["--augment", "--film"]),
    ("v2_aug_film_depth", "unet", ["--augment", "--film",
                                   "--depth-weight", "2.0"]),
    ("ddpm", "ddpm", ["--augment"]),
]

#: The shipped checkpoint was trained with these loss weights (its README 5.4
#: recipe).  Applying them to *every* ladder step keeps the four fixes as the
#: only difference between runs.  Without ``--bias-weight`` the model drifts to a
#: brighter conditional median, which is what made the first attempt of this
#: script score below the baseline.
LOSS = ["--spot-weight", "20", "--offdisc-weight", "3", "--bias-weight", "5"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ddpm-epochs", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ddpm-batch", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--only", default="", help="comma separated stage names")
    ap.add_argument("--skip-baseline-eval", action="store_true")
    args = ap.parse_args(argv)

    P.add_opensora()
    P.ensure_dirs()
    want = {s.strip() for s in args.only.split(",") if s.strip()} or None
    log = os.path.join(P.DATA_DIR, "run_all.log")
    t_all = time.time()

    def say(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    say(f"run_all start  epochs={args.epochs}  ddpm_epochs={args.ddpm_epochs}")

    if not args.skip_baseline_eval:
        import eval_variants

        say("stage 0: evaluating baseline_v1")
        eval_variants.main(["--ckpt", os.path.join(P.OUT_DIR, "baseline_v1.pt"),
                            "--json", "eval_baseline_v1.json"])

    import train_v2
    import train_ddpm

    for name, kind, flags in STAGES:
        if want and name not in want:
            continue
        say(f"stage {name}: start ({kind})")
        t0 = time.time()
        if kind == "unet":
            argv2 = (["--epochs", str(args.epochs), "--batch", str(args.batch),
                      "--tag", name, "--eval-every", str(args.eval_every)]
                     + LOSS + flags)
            train_v2.main(argv2)
        else:
            argv2 = (["--epochs", str(args.ddpm_epochs),
                      "--batch", str(args.ddpm_batch), "--tag", name,
                      "--eval-every", "8", "--eval-limit", "24",
                      "--ddim-steps", "50"] + flags)
            train_ddpm.main(argv2)
        say(f"stage {name}: done in {time.time() - t0:.0f}s")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    say(f"run_all done in {time.time() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
