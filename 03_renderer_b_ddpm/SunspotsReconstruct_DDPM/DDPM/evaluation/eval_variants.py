# -*- coding: utf-8 -*-
"""One evaluator for every variant, so the numbers are actually comparable.

Two things have burned this project before, and both are handled here.

**The threshold.**  ``-0.98`` matches only the deepest 73 pixels of a frame, so a
working model scores IoU ~0.  Everything here reports at ``-0.60`` *and* also
searches the threshold per frame (``iou_best``), which is the only way to tell
"wrong place" from "right place, too shallow".

**The limb ring.**  ``frame_metrics`` fills its disc with
``binary_fill_holes(gt > -0.98)``, keeping a ~300-1000 px ring at the limb.  The
ring is the only feature a smooth regression reliably darkens, so that IoU scores
the ring.  Measured: upstream IoU 0.19-0.33 while the model predicts zero spot
pixels on 14 of 15 windows.  Every number here erodes the disc by 8 px and uses
``contrast_matched`` (quiet reference from the spot's own annulus).

The scoring unit is **one window**, judged on the frame where a correct answer is
actually observable: the frame with the most rim-free ground-truth spot pixels.
That matches ``SunspotsReconstruct.viz_30``, so results line up across projects.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import data_v2
import ddpm_metrics as M
import ddpm_paths as P


# ---------------------------------------------------------------- predictors
def unet_predictor(model, flux_input: str = "window"):
    """Wrap a v2 U-Net as ``fn(x, wflux) -> pred``.

    ``flux_input`` is kept for documentation only: channel 4 is always the
    per-frame value in the v2 data pipeline.  ``window`` means the FiLM route
    receives all 16 points; ``none`` means the model has no FiLM at all.
    """
    def fn(x: torch.Tensor, wflux: torch.Tensor, device: str) -> np.ndarray:
        with torch.no_grad():
            out = model(x.to(device), wflux.to(device))
        return out.cpu().numpy()[:, 0]
    return fn


def ddpm_predictor(model, ab, steps: int = 50, seed: int = 0):
    def fn(x: torch.Tensor, wflux: torch.Tensor, device: str) -> np.ndarray:
        import ddpm_spot as D

        out = D.ddim_sample(model, x.to(device), wflux.to(device), ab,
                            steps=steps, seed=seed)
        return out.cpu().numpy()[:, 0]
    return fn


def v1_predictor(model):
    """Wrap the original ``unet_delivery`` checkpoint.

    That model was trained with ``flux.mean()`` broadcast into channel 4, so the
    evaluator has to rebuild that channel from the whole window before calling it.
    Feeding it the per-frame value would be a distribution shift the weights never
    saw.
    """
    def fn(x: torch.Tensor, wflux: torch.Tensor, device: str) -> np.ndarray:
        xin = x.clone()
        xin[:, 4] = wflux.mean(dim=1)[:, None, None]
        with torch.no_grad():
            out = model(xin.to(device))
        return out.cpu().numpy()[:, 0]
    return fn


# ------------------------------------------------------------------- scoring
def score_windows(predict, split: data_v2.Split, device: str,
                  thr: float = M.SPOT_THR, limit: int = 0) -> dict:
    """Score every window on its most spot-bearing frame."""
    scorer = M.SpotScorer(split.res)
    rows = []
    n_win = split.n_win if not limit else min(limit, split.n_win)
    for w in range(n_win):
        idx = w * split.t + np.arange(split.t)
        b = split.batch(idx)
        pred = predict(torch.from_numpy(b["x"]), torch.from_numpy(b["wflux"]),
                       device)
        gt = b["y"][:, 0]
        f = scorer.best_frame(gt, thr)
        fr = scorer.frame(gt[f], pred[f], thr)
        mse = float(((gt[f][scorer.inner] - pred[f][scorer.inner]) ** 2).mean())
        fr["psnr"] = 10 * np.log10(4.0 / max(mse, 1e-12))
        fr["window"] = split.names[w]
        fr["frame"] = int(f)
        rows.append(fr)
    return dict(summary=M.aggregate(rows), windows=rows)


def null_corr(rows: list[dict], scorer: M.SpotScorer, split: data_v2.Split,
              preds: dict[int, np.ndarray]) -> None:
    """Cross-window null for ``corr_flat`` -- see ``ddpm_metrics`` docstring.

    ``corr_flat`` correlates at r ~ 0.3 against *any* date's ground truth because
    every frame shares a residual azimuthal pattern.  Only ``corr_flat -
    corr_null`` is evidence of localisation.
    """
    for i, r in enumerate(rows):
        w = r["window"]
        if w not in split.names:
            r["corr_null"] = None
            continue
        k = split.names.index(w)
        pred = preds.get(k)
        if pred is None:
            r["corr_null"] = None
            continue
        vals = []
        for j in range(len(rows)):
            if j == i:
                continue
            gtj = np.asarray(split._gt[split.names.index(rows[j]["window"]),
                                       rows[j]["frame"]])
            v = scorer.corr_flat(gtj, pred)
            if v is not None:
                vals.append(v)
        r["corr_null"] = float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------------- load
def load_predictor(path: str, device: str, kind: str = "auto",
                   ddim_steps: int = 50):
    """Return ``(predict_fn, kind, meta)`` for any checkpoint this project writes."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    keys = set(sd)
    if kind == "auto":
        if any(k.startswith("time.") for k in keys):
            kind = "ddpm"
        elif any(k.startswith("film.") for k in keys):
            kind = "v2"
        elif int(sd["out.weight"].shape[0]) > 1 or "base_val" in keys and \
                tuple(sd["base_val"].shape)[1] > 1:
            kind = "v1"
        else:
            kind = "v2"
    if kind == "ddpm":
        import ddpm_spot as D

        model = D.load(path, device)
        ab = D.cosine_schedule()
        return ddpm_predictor(model, ab, steps=ddim_steps), "ddpm", ck.get("meta", {})
    if kind == "v2":
        import spot_unet_v2 as U2

        model = U2.load(path, device)
        return unet_predictor(model), "v2", ck.get("meta", {})
    if kind == "v1":
        import load_spot_unet

        model = load_spot_unet.load_any(path, device=device)
        return v1_predictor(model), "v1", {}
    raise SystemExit(f"cannot infer checkpoint kind for {path} ({kind})")


# ----------------------------------------------------------------------- cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", required=True,
                    help="checkpoint path; repeat for several")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--thr", type=float, default=M.SPOT_THR)
    ap.add_argument("--ddim-steps", type=int, default=50)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) \
        else ("cpu" if args.device == "cpu" else "cuda")
    split = data_v2.Split(args.split)
    out = {}
    print(f"{'variant':<26}{'iou_best':>10}{'contrast*':>11}{'iou@thr':>9}"
          f"{'pred_px':>9}{'gt_px':>8}{'corr_flat':>11}{'PSNR':>8}")
    for path in args.ckpt:
        name = os.path.splitext(os.path.basename(path))[0]
        fn, kind, _ = load_predictor(path, dev, ddim_steps=args.ddim_steps)
        r = score_windows(fn, split, dev, args.thr, args.limit)
        s = r["summary"]
        out[name] = dict(kind=kind, **{k: s[k] for k in s},
                         windows=[{k: v for k, v in w.items()}
                                  for w in r["windows"]])
        print(f"{name:<26}{_f(s['iou_best']):>10}{_f(s['contrast_matched']):>11}"
              f"{_f(s['iou']):>9}{_f(s['pred_px'], 1):>9}"
              f"{_f(s['gt_px'], 1):>8}{_f(s['corr_flat']):>11}"
              f"{_f(s['psnr'], 2):>8}")
    if args.json:
        P.ensure_dirs()
        p = args.json if os.path.isabs(args.json) else os.path.join(P.DATA_DIR,
                                                                   args.json)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\n-> {p}")
    return 0


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


if __name__ == "__main__":
    raise SystemExit(main())
