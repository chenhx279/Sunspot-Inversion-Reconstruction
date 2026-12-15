# -*- coding: utf-8 -*-
"""Ablation: how much of the end-to-end error is the PINN's fault?

Renders the *same* windows twice with the same U-Net and the same light curve:

``oracle``
    spot tokens taken from ``unet_delivery/spot_params/spot_params_tokens.csv``,
    i.e. the detected sunspot groups of each frame.  This is the best mask the
    U-Net can ever receive, so it isolates the renderer.
``pinn``
    spot tokens from the light curve alone, through ``sr_pinn``.

Both are scored against the same ground-truth frames.  The difference between
the two rows is the PINN's contribution to the error; a small difference means
the renderer dominates and improving the inversion would not help much.

Two metric families are printed, and they disagree on purpose:

``IoU`` / ``contrast``
    the upstream ``frame_metrics`` numbers.  Their disc is
    ``fill_holes(gt > -0.98)``, which includes the limb ring -- the only place
    the U-Net goes below ``SPOT_THR`` -- so both are limb-dominated.
``IoU*`` / ``contrast*`` / ``corr*``
    rim-free and annulus-matched (``SpotRenderer``).  ``corr*`` is also shown
    against its cross-window null, because every frame shares a residual
    azimuthal pattern that alone gives r ~ 0.3.

Usage::

    python -m SunspotsReconstruct.oracle_check --split validation --limit 10
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import sr_config, sr_paths, sr_report


def _load_oracle(folder_name, timestamps, csv_path):
    from opensora.datasets.spot_condition import SpotTokenTable

    table = SpotTokenTable(csv_path)
    flat = np.asarray(table.sequence(timestamps), dtype=np.float32).reshape(-1)
    return flat.reshape(len(timestamps), -1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="validation", choices=("training", "validation"))
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--preset", default=sr_config.DEFAULT_PRESET)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--refine-epochs", type=int, default=sr_config.PINN_REFINE_EPOCHS)
    ap.add_argument("--mask-scale", type=float, default=1.0,
                    help="must match what the checkpoint was trained with")
    ap.add_argument("--spot-csv", default=sr_config.UNET_SPOT_CSV)
    ap.add_argument("--thr", type=float, default=sr_config.SPOT_THR)
    ap.add_argument("--json", default="", help="write the per-window table here")
    args = ap.parse_args(argv)

    sr_paths.setup()
    from . import sr_pinn, sr_unet, sr_window

    root = sr_config.resolve_data_root(args.preset)
    stems = sr_window.list_windows(root, args.split)
    if not stems:
        raise SystemExit(f"no windows in {root}/{args.split}")
    stems = stems[args.offset:]
    if args.limit:
        stems = stems[:args.limit]

    pinn = sr_pinn.PinnInverter(refine_epochs=args.refine_epochs, device=args.device)
    renderer = sr_unet.SpotRenderer(device=args.device,
                                    mask_scale=args.mask_scale)

    rows = []
    for i, stem in enumerate(stems):
        path = os.path.join(root, args.split, "brightness", "L16-S8", stem + ".npz")
        w = sr_window.from_npz(path, preset=args.preset)
        gt = renderer.load_gt(w)
        if gt is None:
            print(f"[{i + 1}/{len(stems)}] {stem}: no ground truth, skipped")
            continue

        rec = pinn.run(w)
        out = {}
        keep = {}
        for tag, tokens in (("oracle", _load_oracle(stem, w.timestamps,
                                                    args.spot_csv)),
                            ("pinn", rec["_tokens"])):
            r = renderer.render(tokens, w.z)
            c = renderer.compare(gt, r["images_raw"], r["images"], thr=args.thr)
            # Score the frame with the most rim-free GT spot, so both tags are
            # judged on the same frame and on the one frame where a correct
            # answer is actually observable.
            f = int(np.argmax([int(renderer.spots(gt[i], args.thr).sum())
                               for i in range(gt.shape[0])]))
            fr = renderer.frame_spots(gt[f], r["images_raw"][f], args.thr)
            out[tag] = dict(
                mask_cells=r["mask_nonzero_cells"],
                iou=c["iou_mean"], contrast=c["contrast_mean"],
                mae=c["mae_disc"], psnr=c["psnr_disc"],
                sky=r["sky_raw"], disc_mean=r["disc_mean_pred"],
                frame=f,
                iou_inner=fr["iou"], contrast_inner=fr["contrast_matched"],
                corr_inner=fr["corr_flat"], iou_best=fr["iou_best"],
                gt_px_inner=fr["gt_px"],
            )
            keep[tag] = r["images_raw"][f]
        rows.append(dict(window=stem, n_pinn=rec["n"],
                         flux_r2=rec["flux_r2"], **out,
                         _gt=gt[out["oracle"]["frame"]],
                         _oracle_pred=keep["oracle"],
                         _pinn_pred=keep["pinn"]))
        print(f"[{i + 1}/{len(stems)}] {stem}  "
              f"oracle IoU* {_f(out['oracle']['iou_inner'])}  "
              f"pinn IoU* {_f(out['pinn']['iou_inner'])}", flush=True)

    _add_null(rows, renderer)

    def agg(tag, key):
        v = [r[tag][key] for r in rows
             if r[tag][key] is not None and np.isfinite(r[tag][key])]
        return (float(np.mean(v)), float(np.median(v))) if v else (None, None)

    print()
    print("=" * 78)
    print(f"windows scored: {len(rows)}   (split={args.split}, preset={args.preset})")
    print(f"{'metric':<18}{'oracle (truth tokens)':>26}{'pinn (light curve)':>26}")
    for key, label in (("iou", "IoU (upstream)"), ("contrast", "contrast (upstr)"),
                       ("iou_inner", "IoU* rim-free"),
                       ("contrast_inner", "contrast* matched"),
                       ("iou_best", "IoU* best-thr"),
                       ("corr_inner", "corr* flat"),
                       ("corr_null", "corr* null"),
                       ("mae", "disc MAE"), ("psnr", "disc PSNR"),
                       ("mask_cells", "mask cells")):
        a, _ = agg("oracle", key)
        b, _ = agg("pinn", key)
        print(f"{label:<18}{_fmt(a):>26}{_fmt(b):>26}")
    print("=" * 78)
    print("* = rim-free / annulus-matched.  corr* only counts as localisation to "
          "the extent that it exceeds corr* null.")
    print("A large drop from the oracle column means the PINN parameters are the "
          "bottleneck; a small one means the renderer is.")

    if args.json:
        payload = dict(split=args.split, preset=args.preset, threshold=args.thr,
                       mask_scale=args.mask_scale, spot_csv=args.spot_csv,
                       rows=[{k: v for k, v in r.items()
                              if not k.startswith("_")} for r in rows],
                       summary={f"{tag}_{k}": agg(tag, k)[0]
                                for tag in ("oracle", "pinn")
                                for k in ("iou", "contrast", "iou_inner",
                                          "contrast_inner", "iou_best",
                                          "corr_inner", "corr_null",
                                          "mae", "psnr")})
        sr_report.write_json(args.json, payload)
        print(f"\n-> {args.json}")
    return 0


def _add_null(rows, renderer):
    """Cross-window null for ``corr_inner``, as in ``viz_30._null_corr``."""
    for r in rows:
        for tag in ("oracle", "pinn"):
            pred = r["_%s_pred" % tag]
            vals = [renderer.corr_flat(o["_gt"], pred) for o in rows if o is not r]
            vals = [v for v in vals if v is not None]
            r[tag]["corr_null"] = float(np.mean(vals)) if vals else None


def _f(v):
    return "n/a" if v is None else f"{v:.3f}"


def _fmt(v):
    return "n/a" if v is None else f"{v:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
