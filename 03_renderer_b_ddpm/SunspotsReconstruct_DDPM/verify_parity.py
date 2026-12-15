# -*- coding: utf-8 -*-
"""Is ``sr_render.DDPMRenderer`` the same function as the DDPM project's own?

This is the check behind README section 4.  It takes the conditioning tensors
``data_v2.Split`` builds (``x`` = the five planes the denoiser sees, ``wflux`` =
the 16-point window) and pushes them through **two** samplers:

    (a) ``DDPM/evaluation/eval_variants.load_predictor`` -- the DDPM project's
        own evaluator, the code that produced its RESULTS.md table;
    (b) ``SunspotsReconstruct_DDPM.sr_render.DDPMRenderer.render`` -- this
        package's renderer.

If (a) and (b) agree pixel for pixel, then every difference between this
package and ``SunspotsReconstruct`` comes from the *renderer choice*, not from
a re-implementation drifting.  Nothing here is a tolerance-based comparison.

The first run has to build ``DDPM/evaluation/out/cache/`` (a few minutes,
~155 MB) because ``data_v2.Split`` caches the token/GT extraction.

Usage (from ``F:\\project_2026``)::

    python -m SunspotsReconstruct_DDPM.verify_parity
    python -m SunspotsReconstruct_DDPM.verify_parity --window 20240816_120000 --full
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np


def _bootstrap():
    """Import this package by name so relative imports work under ``-m``."""
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    from SunspotsReconstruct_DDPM import sr_paths       # noqa: F401
    sr_paths.setup()
    return pkg_dir


def main(argv=None) -> int:
    _bootstrap()
    from SunspotsReconstruct_DDPM import sr_config, sr_paths, sr_render

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", default="20240711_120000",
                    help="validation window stem to compare frame by frame")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--steps", type=int, default=sr_config.RENDER_STEPS)
    ap.add_argument("--full", action="store_true",
                    help="also score the whole split with the upstream evaluator")
    ap.add_argument("--seed-avg", type=int, default=1,
                    help="draws averaged by our renderer; must stay 1 for a "
                         "parity test, because the upstream evaluator is a "
                         "single sample (default %(default)s)")
    a = ap.parse_args(argv)

    import torch
    import data_v2
    import ddpm_metrics as M
    import eval_variants as EV

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    split = data_v2.Split(a.split)
    print(f"cache ready in {time.time() - t0:.0f}s   windows={split.n_win}   "
          f"t={split.t} frames/window   device={dev}")

    w = split.names.index(a.window)
    idx = w * split.t + np.arange(split.t)
    b = split.batch(idx)

    fn, kind, _ = EV.load_predictor(sr_paths.DDPM_CKPT, dev, ddim_steps=a.steps)
    print(f"upstream predictor: {kind}   ckpt={sr_paths.DDPM_CKPT}")
    with torch.no_grad():
        theirs = fn(torch.from_numpy(b["x"]), torch.from_numpy(b["wflux"]), dev)

    rend = sr_render.DDPMRenderer(device=dev, steps=a.steps, seed_avg=a.seed_avg)
    ours = rend.render(split.tokens[w], split.flux[w])

    diff = float(np.abs(ours["images_raw"] - theirs).max())
    print(f"\nwindow {a.window}   T={split.t}")
    print(f"  max |a - b| over the whole window = {diff:g}")
    print("  identical" if diff == 0.0 else "  *** NOT identical ***")

    gt = b["y"][:, 0]
    scorer = M.SpotScorer(split.res)
    for name, pred in (("upstream", theirs), ("ours", ours["images_raw"])):
        f = scorer.best_frame(gt, M.SPOT_THR)
        fr = scorer.frame(gt[f], pred[f], M.SPOT_THR)
        mse = float(((gt[f][scorer.inner] - pred[f][scorer.inner]) ** 2).mean())
        psnr = 10 * np.log10(4.0 / max(mse, 1e-12))
        print(f"  {name:8s} best frame {f}  psnr {psnr:5.2f}  "
              f"gt_px {fr['gt_px']:3d}  pred_px {fr['pred_px']:3d}  "
              f"iou_best {fr['iou_best']:.6f}  "
              f"contrast_matched {fr['contrast_matched']:+.4f}")

    if a.full:
        print(f"\nwhole {a.split} split with the upstream evaluator "
              f"(this is the DDPM project's own table) ...")
        res = EV.score_windows(fn, split, dev, M.SPOT_THR)
        for k, v in res["summary"].items():
            print(f"  {k:22s} "
                  + (f"{v:.4f}" if isinstance(v, float) else str(v)))

    print("\nOK" if diff == 0.0 else "\nMISMATCH")
    return 0 if diff == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
